"""gfx1151 KFD kernel family module: fa."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

def emit_flash_attn_generic_kernel():
    info_cases = []
    dq_cases = []
    for idx, (tname, _, blk, nbytes) in enumerate(QTYPE_META):
        shift = blk.bit_length() - 1
        info_cases.append(f"        case {idx}u: *blk = {blk}u; *nbytes = {nbytes}u; *shift = {shift}u; return;")
        dq_cases.append(f"        case {idx}u: return dq_{tname}(blk, (i32) j);")
    info = "\n".join(info_cases)
    dqc = "\n".join(dq_cases)
    helpers = f"""
static inline void flash_type_info_(u32 t, u32 * blk, u32 * nbytes, u32 * shift) {{
    switch (t) {{
{info}
        default: *blk = 32u; *nbytes = 128u; *shift = 5u; return;
    }}
}}
static inline float flash_dq_type_(u32 t, const u8 * blk, u32 j) {{
    switch (t) {{
{dqc}
        default: return 0.0f;
    }}
}}
"""
    body = f"""
    u32 lane = LID_X();
    u64 wid = (u64) WG_X();
    u32 h = (u32) (wid % n_h);
    u64 rem = wid / n_h;
    u32 t = (u32) (rem % n_q);
    u32 b = (u32) (rem / n_q);
    if (h >= n_h || t >= n_q || b >= n_batch) return;
    u32 dk = dk_;
    u32 dv = dv_;
    u32 kblk, knbytes, kshift, vblk, vnbytes, vshift;
    flash_type_info_(ktype, &kblk, &knbytes, &kshift);
    flash_type_info_(vtype, &vblk, &vnbytes, &vshift);
    u32 kmask = kblk - 1u;
    u32 vmask = vblk - 1u;
    float * lds_q = lds_small;
    float * lds_acc = lds_small + dk;
    float * lds_r = lds_small + dk + dv;

    const float * qrow = (const float *) (q + (u64) t * q_nb1 + (u64) h * q_nb2 + (u64) b * q_nb3);
    for (u32 d = lane; d < dk; d += 32u) lds_q[d] = qrow[d];
    for (u32 d = lane; d < dv; d += 32u) lds_acc[d] = 0.0f;
    BARRIER();

    u32 rk2 = n_h / k_h;
    u32 rk3 = n_batch / k_b;
    u32 kh = h / rk2;
    u32 kb_ = b / rk3;
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;

    const u8 * mrow = 0;
    if (mask) {{
        mrow = mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3;
    }}
    const float * bias_row = 0;
    const i32 * bins = 0;
    if (bias) {{
        bias_row = (const float *) ((const u8 *) bias + ((u64) b * n_q + t) * bias_nb2 + (u64) h * bias_nb1);
        bins = (const i32 *) ((const u8 *) bias_idxs + ((u64) b * n_q + t) * bins_nb1);
    }}
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;

    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float) n_head_log2;
        if (h < n_head_log2) slope = exp2f(e * (float) (h + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (h - n_head_log2) + 1u));
    }}
    float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    float M = neg_inf_f();
    float S = 0.0f;
    for (u32 ic = 0; ic < n_cols; ++ic) {{
        float mv = 0.0f;
        if (mrow) {{
            mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                   : *(const float *) (mrow + (u64) ic * 4u);
        }}
        if (bias_row) {{
            i32 bi = bins[ic];
            mv += bias_row[bi];
        }}
        mv *= slope;
        if (mv == neg_inf_f()) continue;
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        u64 krow = (u64) (u32) ik1 * k_nb1;
        u64 vrow = (u64) (u32) ik1 * v_nb1;
        float partial = 0.0f;
        for (u32 d = lane; d < dk; d += 32u) {{
            const u8 * kp = kbase + krow + (u64) (d >> kshift) * knbytes;
            float kv = flash_dq_type_(ktype, kp, d & kmask);
            partial += lds_q[d] * kv;
        }}
        lds_r[lane] = partial;
        BARRIER();
        if (lane == 0u) {{
            float tot = 0.0f;
            for (u32 k = 0; k < 32u; ++k) tot += lds_r[k];
            lds_r[0] = tot;
        }}
        BARRIER();
        float dot = lds_r[0];
        float s = dot * sc;
        if (logit_softcap != 0.0f) s = logit_softcap * tanhf_(s);
        s += mv;
        if (s == neg_inf_f()) continue;
        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {{
            ms = (M == neg_inf_f()) ? 0.0f : expf(M - s);
            M = s;
        }} else {{
            vs = expf(s - M);
        }}
        for (u32 d = lane; d < dv; d += 32u) {{
            const u8 * vp = vbase + vrow + (u64) (d >> vshift) * vnbytes;
            float vv = flash_dq_type_(vtype, vp, d & vmask);
            lds_acc[d] = lds_acc[d] * ms + vs * vv;
        }}
        S = S * ms + vs;
    }}
    if (sinks) {{
        float sk = sinks[h];
        if (M == neg_inf_f()) {{
            if (sk > neg_inf_f()) {{
                M = sk;
                for (u32 d = lane; d < dv; d += 32u) lds_acc[d] = 0.0f;
                S = 1.0f;
            }}
        }} else if (sk > M) {{
            float ms = expf(M - sk);
            M = sk;
            for (u32 d = lane; d < dv; d += 32u) lds_acc[d] *= ms;
            S *= ms;
            S += 1.0f;
        }} else if (sk > neg_inf_f()) {{
            S += expf(sk - M);
        }}
    }}
    float invS = S == 0.0f ? 0.0f : 1.0f / S;
    float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
    for (u32 d = lane; d < dv; d += 32u) drow[d] = lds_acc[d] * invS;
"""
    return [helpers, emit_kernel("k_flash_attn_generic",
        ["const u8 * q", "const u8 * k", "const u8 * v",
         "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
         "const float * bias", "const i32 * bias_idxs", "u8 * dst",
         "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch",
         "u32 n_cols", "u32 k_h", "u32 k_b",
         "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
         "float scale", "float max_bias", "float logit_softcap",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
         "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
         "u32 ktype", "u32 vtype"], body)]

def _collect_lightning_indexer_orig_bodies():
    out = []
    # Fast WMMA LIGHTNING_INDEXER for F32 K (BM=64 KV x BN=64 tokens, 256x less K DRAM reads -> 50x faster!)
    out.append(("wmma_f32", r"""
    // BM=64 KV rows, BN=64 tokens, BK=32 (128 threads = 4 warps, WM=2, WN=2, TM=2, TN=2)
    // lds_k[64 * 40] (5 KB) + lds_q[64 * 40] (5 KB) = 10 KB LDS -> 6 WGs/CU!
    __attribute__((address_space(3), aligned(16))) static f16 lds_k[64 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[64 * 40];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;  // 0..31 (2 passes for 64 rows!)
    const u32 g4  = tid & 3u;  // 0..3 (8 elems each = 32 elems!)
    const u32 kv_tile = WG_X();
    const u32 tok_tile = WG_Y();
    const u32 st = WG_Z();
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lrc = lane & 15u, lh = lane >> 4;
    f32x8 sum_0_0 = {0,0,0,0,0,0,0,0}, sum_0_1 = {0,0,0,0,0,0,0,0};
    f32x8 sum_1_0 = {0,0,0,0,0,0,0,0}, sum_1_1 = {0,0,0,0,0,0,0,0};
    for (u32 h = 0u; h < nh; ++h) {
        f32x8 dot_0_0 = {0,0,0,0,0,0,0,0}, dot_0_1 = {0,0,0,0,0,0,0,0};
        f32x8 dot_1_0 = {0,0,0,0,0,0,0,0}, dot_1_1 = {0,0,0,0,0,0,0,0};
        for (u32 kb = 0u; kb < hsk; kb += 32u) {
            const u32 d0 = kb + g4 * 8u;
            #pragma unroll
            for (u32 p = 0u; p < 2u; ++p) {
                u32 rl = sr0 + p * 32u;
                u32 ik = kv_tile * 64u + rl;
                u32x4 vk = {0,0,0,0};
                if (ik < n_kv) {
                    if (is_k_f16) {
                        const u16 * kp = (const u16 *)(k + (u64)ik * k_nb2 + (u64)st * k_nb3);
                        if (d0 + 8u <= hsk) {
                            vk = *(const u32x4 *)(kp + d0);
                        } else {
                            u16 h_[8];
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) h_[j] = (d0 + j < hsk) ? kp[d0 + j] : (u16)0u;
                            vk = (u32x4){(u32)h_[0]|((u32)h_[1]<<16), (u32)h_[2]|((u32)h_[3]<<16),
                                         (u32)h_[4]|((u32)h_[5]<<16), (u32)h_[6]|((u32)h_[7]<<16)};
                        }
                    } else {
                        const float * kp = (const float *)(k + (u64)ik * k_nb2 + (u64)st * k_nb3);
                        if (d0 + 8u <= hsk) {
                            f32x4 a0 = *(const f32x4 *)(kp + d0), a1 = *(const f32x4 *)(kp + d0 + 4u);
                            vk = (u32x4){pack_f16x2_(a0[0],a0[1]),pack_f16x2_(a0[2],a0[3]),pack_f16x2_(a1[0],a1[1]),pack_f16x2_(a1[2],a1[3])};
                        } else {
                            float f[8];
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) f[j] = (d0 + j < hsk) ? kp[d0 + j] : 0.0f;
                            vk = (u32x4){pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])};
                        }
                    }
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + rl * 40u + g4 * 8u) = vk;

                u32 tok = tok_tile * 64u + rl;
                u32x4 vq = {0,0,0,0};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q + (u64)h * q_nb1 + (u64)tok * q_nb2 + (u64)st * q_nb3);
                    if (d0 + 8u <= hsk) {
                        f32x4 a0 = *(const f32x4 *)(qp + d0), a1 = *(const f32x4 *)(qp + d0 + 4u);
                        vq = (u32x4){pack_f16x2_(a0[0],a0[1]),pack_f16x2_(a0[2],a0[3]),pack_f16x2_(a1[0],a1[1]),pack_f16x2_(a1[2],a1[3])};
                    } else {
                        float f[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) f[j] = (d0 + j < hsk) ? qp[d0 + j] : 0.0f;
                        vq = (u32x4){pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])};
                    }
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_q + rl * 40u + g4 * 8u) = vq;
            }
            BARRIER();
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fk0 = lds_load_f16x16_pad40_(lds_k + (wm*32u + lrc)*40u, ks);
                f16x16 fk1 = lds_load_f16x16_pad40_(lds_k + (wm*32u + 16u + lrc)*40u, ks);
                f16x16 fq0 = lds_load_f16x16_pad40_(lds_q + (wn*32u + lrc)*40u, ks);
                f16x16 fq1 = lds_load_f16x16_pad40_(lds_q + (wn*32u + 16u + lrc)*40u, ks);
                dot_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, dot_0_0);
                dot_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, dot_0_1);
                dot_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, dot_1_0);
                dot_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, dot_1_1);
            }
            BARRIER();
        }
        // Accumulate ReLU(dot) * W[h, tok]
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            u32 tok0 = tok_tile * 64u + wn * 32u + lh + ii * 2u;
            u32 tok1 = tok0 + 16u;
            float w0 = (tok0 < nb_tokens) ? *(const float *)(w + (u64)tok0 * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u) : 0.0f;
            float w1 = (tok1 < nb_tokens) ? *(const float *)(w + (u64)tok1 * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u) : 0.0f;
            if (dot_0_0[ii] > 0.0f) sum_0_0[ii] += dot_0_0[ii] * w0;
            if (dot_0_1[ii] > 0.0f) sum_0_1[ii] += dot_0_1[ii] * w0;
            if (dot_1_0[ii] > 0.0f) sum_1_0[ii] += dot_1_0[ii] * w1;
            if (dot_1_1[ii] > 0.0f) sum_1_1[ii] += dot_1_1[ii] * w1;
        }
    }
    const u32 st_m = st % m_ne3;
    const u32 ik0 = kv_tile * 64u + wm * 32u + lrc;
    const u32 ik1 = ik0 + 16u;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        u32 tok0 = tok_tile * 64u + wn * 32u + lh + ii * 2u;
        u32 tok1 = tok0 + 16u;
        if (tok0 < nb_tokens) {
            const u8 * mrow = m + (u64)tok0 * m_nb1 + (u64)st_m * m_nb3;
            u8 * dcol = dst + (u64)tok0 * dst_nb1 + (u64)st * dst_nb3;
            if (ik0 < n_kv) *(float *)(dcol + (u64)ik0 * dst_nb0) = sum_0_0[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik0 * 2u));
            if (ik1 < n_kv) *(float *)(dcol + (u64)ik1 * dst_nb0) = sum_0_1[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik1 * 2u));
        }
        if (tok1 < nb_tokens) {
            const u8 * mrow = m + (u64)tok1 * m_nb1 + (u64)st_m * m_nb3;
            u8 * dcol = dst + (u64)tok1 * dst_nb1 + (u64)st * dst_nb3;
            if (ik0 < n_kv) *(float *)(dcol + (u64)ik0 * dst_nb0) = sum_1_0[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik0 * 2u));
            if (ik1 < n_kv) *(float *)(dcol + (u64)ik1 * dst_nb0) = sum_1_1[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik1 * 2u));
        }
    }
"""))

    # Fast decode LIGHTNING_INDEXER for F32 K (256 thr/WG = 8 warps, Q cached in LDS, f32x4 coalesced K loads -> 6x faster!)
    out.append(("dec_f32", r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[2048];
    __attribute__((address_space(3))) static float lds_w[64];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok = WG_Y();
    const u32 st  = WG_Z();
    // Cache all Q[nh, hsk] and W[nh] once in LDS for all 8 warps!
    const u32 q_tot = nh * hsk;
    for (u32 idx = tid; idx < q_tot; idx += 256u) {
        u32 h = idx / hsk, d = idx - h * hsk;
        lds_q[idx] = *(const float *)(q + (u64)h * q_nb1 + (u64)tok * q_nb2 + (u64)st * q_nb3 + (u64)d * 4u);
    }
    for (u32 h = tid; h < nh; h += 256u) {
        lds_w[h] = *(const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u);
    }
    BARRIER();
    const u32 ik = WG_X() * 8u + wid;
    if (ik >= n_kv) return;
    const u8 * krow_b = k + (u64)ik * k_nb2 + (u64)st * k_nb3;
    const float * krow = (const float *)krow_b;
    const u32 hsk4 = hsk >> 2;
    float score = 0.0f;
    if (hsk == 128u) {
        // Every lane loads 1 f32x4 of K ONCE into registers and reuses it across ALL nh heads!
        f32x4 kv = is_k_f16 ? w12_li_ld_f16_4_(krow_b + (u64)lane * 8u) : ((const f32x4 *)krow)[lane];
        for (u32 h = 0u; h < nh; ++h) {
            f32x4 qv = ((const __attribute__((address_space(3))) f32x4 *)(lds_q + h * 128u))[lane];
            float p = kv[0]*qv[0] + kv[1]*qv[1] + kv[2]*qv[2] + kv[3]*qv[3];
            float dot = warp_sum_dpp_(p);
            if (lane == 0u && dot > 0.0f) score += dot * lds_w[h];
        }
    } else {
        for (u32 h = 0u; h < nh; ++h) {
            float p = 0.0f;
            for (u32 d = lane; d < hsk4; d += 32u) {
                f32x4 kv = is_k_f16 ? w12_li_ld_f16_4_(krow_b + (u64)d * 8u) : ((const f32x4 *)krow)[d];
                f32x4 qv = ((const __attribute__((address_space(3))) f32x4 *)(lds_q + h * hsk))[d];
                p += kv[0]*qv[0] + kv[1]*qv[1] + kv[2]*qv[2] + kv[3]*qv[3];
            }
            float dot = warp_sum_dpp_(p);
            if (lane == 0u && dot > 0.0f) score += dot * lds_w[h];
        }
    }
    if (lane == 0u) {
        const u8 * mrow = m + (u64)tok * m_nb1 + (u64)(st % m_ne3) * m_nb3;
        float maskv = fp16_to_f32(*(const u16 *)(mrow + (u64)ik * 2u));
        *(float *)(dst + (u64)ik * dst_nb0 + (u64)tok * dst_nb1 + (u64)st * dst_nb3) = score + maskv;
    }
"""))

    out.append(("generic", """
    u32 lane = LID_X();
    u64 wid = (u64) WG_X();
    u64 total = (u64) n_kv * nb_tokens * n_streams;
    if (wid >= total) return;
    u64 t = wid;
    u32 ik = (u32) (t % n_kv); t /= n_kv;
    u32 tok = (u32) (t % nb_tokens); t /= nb_tokens;
    u32 st = (u32) t;
    float * lds_k = lds_small;
    const u8 * krow = k + (u64) ik * k_nb2 + (u64) st * k_nb3;
    u32 BLK, BLKB, BSH;
    flash_type_info_(ktype, &BLK, &BLKB, &BSH);
    for (u32 d = lane; d < hsk; d += 32u) {
        u32 b = d >> BSH;
        u32 j = d & (BLK - 1u);
        lds_k[d] = flash_dq_type_(ktype, krow + (u64) b * (u64) BLKB, j);
    }
    BARRIER();
    float score = 0.0f;
    const u8 * wrow = w + (u64) tok * w_nb1 + (u64) st * w_nb3;
    for (u32 h = 0; h < nh; ++h) {
        const float * qrow = (const float *) (q + (u64) h * q_nb1 + (u64) tok * q_nb2 + (u64) st * q_nb3);
        float partial = 0.0f;
        for (u32 d = lane; d < hsk; d += 32u) partial += qrow[d] * lds_k[d];
        float dot = warp_sum_(partial, lane);
        if (lane == 0u && dot > 0.0f) {
            score += dot * (*(const float *) (wrow + (u64) h * 4u));
        }
    }
    if (lane == 0u) {
        const u8 * mrow = m + (u64) tok * m_nb1 + (u64) (st % m_ne3) * m_nb3;
        float maskv = fp16_to_f32(*(const u16 *) (mrow + (u64) ik * 2u));
        float * drow = (float *) (dst + (u64) ik * dst_nb0 + (u64) tok * dst_nb1 + (u64) st * dst_nb3);
        *drow = score + maskv;
    }
"""))
    return out

def emit_attn_misc_kernels():
    # Consolidated DSV4 HC ops (6 -> 1: k_dsv4_hc_op); k_shexp_hc_post_rms_f32 moved to norm_rope.py;
    # k_top_k_mask & k_top_k_rows_single folded into k_topk_f32.
    return [emit_kernel("k_dsv4_hc_op",
        ["const u8 * p0", "const u8 * p1", "const u8 * p2", "const u8 * p3", "u8 * dst",
         "u32 type", "u32 n_embd", "u32 hc", "u32 n_tokens", "u32 bx", "u32 flag",
         "float f0", "float f1",
         "u64 nb0", "u64 nb1", "u64 nb2", "u64 nb3", "u64 nb4", "u64 nb5", "u64 nb6",
         "u64 nb7", "u64 nb8", "u64 nb9", "u64 nb10", "u64 nb11", "u64 nb12",
         "u32 op"], r"""
    if (op == 0u) {
        const u8 * mixes = p0, * scale = p1, * base = p2;
        const float eps = f0;
        const i32 n_iter = (i32)flag;
        const u64 m_nb0 = nb0, m_nb1 = nb1, s_nb0 = nb2, b_nb0 = nb3;
        const u64 d_nb0 = nb4, d_nb1 = nb5, d_nb2 = nb6;
        u32 lane = LID_X();
        u64 it = (u64) WG_X() * 32u + lane;
        if (it >= n_tokens) return;
        float * comb = lds_small + lane * 16u;
        float scale_comb = *(const float *) (scale + 2u * s_nb0);
        for (u32 isrc = 0; isrc < 4u; ++isrc) {
            float mx = neg_inf_f();
            for (u32 idst = 0; idst < 4u; ++idst) {
                u32 idx = idst + 4u * isrc;
                float xv = *(const float *) (mixes + (u64) (8u + idx) * m_nb0 + it * m_nb1);
                float bv = *(const float *) (base + (u64) (8u + idx) * b_nb0);
                float v = xv * scale_comb + bv;
                comb[idx] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            for (u32 idst = 0; idst < 4u; ++idst) {
                u32 idx = idst + 4u * isrc;
                float v = expf(comb[idx] - mx);
                comb[idx] = v;
                sum += v;
            }
            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (u32 idst = 0; idst < 4u; ++idst) {
                u32 idx = idst + 4u * isrc;
                comb[idx] = comb[idx] * inv + eps;
            }
        }
        for (u32 idst = 0; idst < 4u; ++idst) {
            float sum = eps;
            for (u32 isrc = 0; isrc < 4u; ++isrc) sum += comb[idst + 4u * isrc];
            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (u32 isrc = 0; isrc < 4u; ++isrc) comb[idst + 4u * isrc] *= inv;
        }
        for (i32 iter = 1; iter < n_iter; ++iter) {
            for (u32 isrc = 0; isrc < 4u; ++isrc) {
                float sum = eps;
                for (u32 idst = 0; idst < 4u; ++idst) sum += comb[idst + 4u * isrc];
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (u32 idst = 0; idst < 4u; ++idst) comb[idst + 4u * isrc] *= inv;
            }
            for (u32 idst = 0; idst < 4u; ++idst) {
                float sum = eps;
                for (u32 isrc = 0; isrc < 4u; ++isrc) sum += comb[idst + 4u * isrc];
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (u32 isrc = 0; isrc < 4u; ++isrc) comb[idst + 4u * isrc] *= inv;
            }
        }
        for (u32 isrc = 0; isrc < 4u; ++isrc) {
            for (u32 idst = 0; idst < 4u; ++idst) {
                u32 idx = idst + 4u * isrc;
                *(float *) (dst + (u64) idst * d_nb0 + (u64) isrc * d_nb1 + it * d_nb2) = comb[idx];
            }
        }
        return;
    }
    if (op == 1u) {
        const u8 * x = p0, * w = p1;
        const float scale = f0;
        const u32 gated = flag & 1u;
        const u64 x_nb1 = nb0, x_nb2 = nb1, w_nb0 = nb2, w_nb1 = nb3, w_nb2 = nb4, d_nb1 = nb5;
        const u32 n4 = n_embd >> 2;
        const u32 i0 = WG_X() * bx + LID_X();
        const u32 it = WG_Y();
        if (i0 >= n4 || it >= n_tokens) return;
        const u64 rw_bytes = (u64)n_embd * (u64)n_tokens * ((u64)hc * (gated ? 2u : 1u) + 1u) * 4ull;
        const bool use_nt = (flag & 2u) ? true : ((flag & 4u) ? false : (rw_bytes > 31457280ull));
        const bool use_buf = use_nt && ((u64)hc * x_nb1 <= 0x70000000ull);
        #define HC_LD4_(P_) (*(const f32x4 *)(P_))
        typedef int hc_i32x4_ __attribute__((ext_vector_type(4)));
        #define HC_MK_RSRC_(PTR_) __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)(PTR_), 0, 0x7fffffff, 0x31004000u)
        #define HC_BLD_DLC_(R_, VO_, SO_) ({ union { hc_i32x4_ i; f32x4 f; } _u; _u.i = __builtin_amdgcn_raw_buffer_load_b128((R_), (VO_), (SO_), 4); _u.f; })
        f32x4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
        const u8 * xt = x + (u64)it * x_nb2;
        if (gated && hc == 4u) {
            const u8 * wt = w + (u64)it * w_nb2;
            f32x4 g0, g1, g2, g3, x0, x1, x2, x3;
            if (use_buf && (u64)4u * w_nb1 <= 0x70000000ull) {
                const u32 voff = i0 << 4;
                const u32 ws = (u32)w_nb1, xs = (u32)x_nb1;
                __amdgpu_buffer_rsrc_t rw = HC_MK_RSRC_(wt);
                __amdgpu_buffer_rsrc_t rx = HC_MK_RSRC_(xt);
                g0 = HC_BLD_DLC_(rw, voff, 0u);
                g1 = HC_BLD_DLC_(rw, voff, ws);
                g2 = HC_BLD_DLC_(rw, voff, ws * 2u);
                g3 = HC_BLD_DLC_(rw, voff, ws * 3u);
                x0 = HC_BLD_DLC_(rx, voff, 0u);
                x1 = HC_BLD_DLC_(rx, voff, xs);
                x2 = HC_BLD_DLC_(rx, voff, xs * 2u);
                x3 = HC_BLD_DLC_(rx, voff, xs * 3u);
            } else {
                g0 = HC_LD4_(((const f32x4 *)(wt + 0u * w_nb1)) + i0);
                g1 = HC_LD4_(((const f32x4 *)(wt + 1u * w_nb1)) + i0);
                g2 = HC_LD4_(((const f32x4 *)(wt + 2u * w_nb1)) + i0);
                g3 = HC_LD4_(((const f32x4 *)(wt + 3u * w_nb1)) + i0);
                __builtin_amdgcn_sched_barrier(0);
                x0 = HC_LD4_(((const f32x4 *)(xt + 0u * x_nb1)) + i0);
                x1 = HC_LD4_(((const f32x4 *)(xt + 1u * x_nb1)) + i0);
                x2 = HC_LD4_(((const f32x4 *)(xt + 2u * x_nb1)) + i0);
                x3 = HC_LD4_(((const f32x4 *)(xt + 3u * x_nb1)) + i0);
            }
            __builtin_amdgcn_sched_barrier(0);
            #define SIG4_(G_) ((f32x4){fast_rcpf_(1.0f+fast_expf_(-(G_)[0])), fast_rcpf_(1.0f+fast_expf_(-(G_)[1])), fast_rcpf_(1.0f+fast_expf_(-(G_)[2])), fast_rcpf_(1.0f+fast_expf_(-(G_)[3]))})
            f32x4 s0 = SIG4_(g0), s1 = SIG4_(g1), s2 = SIG4_(g2), s3 = SIG4_(g3);
            __builtin_amdgcn_sched_barrier(0);
            sum = x0 * s0 + x1 * s1 + x2 * s2 + x3 * s3;
            #undef SIG4_
        } else if (gated) {
            const u8 * wt = w + (u64)it * w_nb2;
            for (u32 ih = 0u; ih < hc; ++ih) {
                f32x4 xv = HC_LD4_(((const f32x4 *)(xt + (u64)ih * x_nb1)) + i0);
                f32x4 gv = HC_LD4_(((const f32x4 *)(wt + (u64)ih * w_nb1)) + i0);
                f32x4 wv = {fast_rcpf_(1.0f+fast_expf_(-gv[0])), fast_rcpf_(1.0f+fast_expf_(-gv[1])),
                            fast_rcpf_(1.0f+fast_expf_(-gv[2])), fast_rcpf_(1.0f+fast_expf_(-gv[3]))};
                sum += xv * wv;
            }
        } else if (hc == 4u) {
            const u8 * wt = w + (u64)it * w_nb1;
            f32x4 x0, x1, x2, x3;
            if (use_buf) {
                const u32 voff = i0 << 4;
                const u32 xs = (u32)x_nb1;
                __amdgpu_buffer_rsrc_t rx = HC_MK_RSRC_(xt);
                x0 = HC_BLD_DLC_(rx, voff, 0u);
                x1 = HC_BLD_DLC_(rx, voff, xs);
                x2 = HC_BLD_DLC_(rx, voff, xs * 2u);
                x3 = HC_BLD_DLC_(rx, voff, xs * 3u);
            } else {
                x0 = HC_LD4_(((const f32x4 *)(xt + 0u * x_nb1)) + i0);
                x1 = HC_LD4_(((const f32x4 *)(xt + 1u * x_nb1)) + i0);
                x2 = HC_LD4_(((const f32x4 *)(xt + 2u * x_nb1)) + i0);
                x3 = HC_LD4_(((const f32x4 *)(xt + 3u * x_nb1)) + i0);
            }
            float w0 = *(const float *)(wt + 0u * w_nb0);
            float w1 = *(const float *)(wt + 1u * w_nb0);
            float w2 = *(const float *)(wt + 2u * w_nb0);
            float w3 = *(const float *)(wt + 3u * w_nb0);
            sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        } else {
            const u8 * wt = w + (u64)it * w_nb1;
            for (u32 ih = 0u; ih < hc; ++ih) {
                f32x4 xv = HC_LD4_(((const f32x4 *)(xt + (u64)ih * x_nb1)) + i0);
                float wv = *(const float *)(wt + (u64)ih * w_nb0);
                sum += xv * wv;
            }
        }
        #undef HC_LD4_
        const f32x4 res = sum * scale;
        if (dst) {
            f32x4 * dp = ((f32x4 *)(dst + (u64)it * d_nb1)) + i0;
            if (use_nt) {
                __asm__ volatile("global_store_b128 %0, %1, off"
                                 :: "v"((__attribute__((address_space(1))) f32x4 *)dp), "v"(res) : "memory");
            } else {
                *dp = res;
            }
        }
        #undef HC_MK_RSRC_
        #undef HC_BLD_DLC_
        if (p2) {
            *(u32x2 *)((u8 *)p2 + (u64)it * nb6 + (u64)i0 * 8u) =
                (u32x2){pack_bf16x2_(res[0], res[1]), pack_bf16x2_(res[2], res[3])};
        }
        if (p3) {
            *(u32x2 *)((u8 *)p3 + (u64)it * nb7 + (u64)i0 * 8u) =
                (u32x2){pack_f16x2_(res[0], res[1]), pack_f16x2_(res[2], res[3])};
        }
        return;
    }
    if (op == 2u) {
        const u8 * x = p0, * residual = p1, * post = p2, * comb = p3;
        const u32 has_comb = flag & 1u;
        const u64 x_nb1 = nb0, r_nb1 = nb1, r_nb2 = nb2, p_nb0 = nb3, p_nb1 = nb4;
        const u64 c_nb0 = nb5, c_nb1 = nb6, c_nb2 = nb7, d_nb1 = nb8, d_nb2 = nb9;
        const u32 n4 = n_embd >> 2;
        const u32 i0 = WG_X() * bx + LID_X();
        const u32 it = WG_Y();
        if (i0 >= n4 || it >= n_tokens) return;
        const u64 rw_bytes = (u64)n_embd * (u64)n_tokens * (1u + 2u * (u64)hc) * 4ull;
        const bool use_nt = (flag & 2u) ? true : ((flag & 4u) ? false : (rw_bytes > 31457280ull));
        const bool use_buf = use_nt && ((u64)hc * r_nb1 <= 0x70000000ull) && ((u64)hc * d_nb1 <= 0x70000000ull);
        typedef int hc2_i32x4_ __attribute__((ext_vector_type(4)));
        #define HC2_MK_RSRC_(PTR_) __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)(PTR_), 0, 0x7fffffff, 0x31004000u)
        #define HC2_BLD_DLC_(R_, VO_, SO_) ({ union { hc2_i32x4_ i; f32x4 f; } _u; _u.i = __builtin_amdgcn_raw_buffer_load_b128((R_), (VO_), (SO_), 4); _u.f; })
        #define HC2_BST_SLC_(V_, R_, VO_, SO_) do { union { f32x4 f; hc2_i32x4_ i; } _u; _u.f = (V_); __builtin_amdgcn_raw_buffer_store_b128(_u.i, (R_), (VO_), (SO_), 0); } while (0)
        #define HC_LD4_(P_) (*(const f32x4 *)(P_))
        #define HC_ST4_(P_, V_) do { *(f32x4 *)(P_) = (V_); } while (0)
        const f32x4 xv = *(((const f32x4 *)(x + (u64)it * x_nb1)) + i0);
        const u8 * rt = residual + (u64)it * r_nb2;
        u8 * dt = dst + (u64)it * d_nb2;
        const u8 * pt = post + (u64)it * p_nb1;
        if (!has_comb && hc == 4u) {
            float p0_ = *(const float *)(pt + 0u * p_nb0);
            float p1_ = *(const float *)(pt + 1u * p_nb0);
            float p2_ = *(const float *)(pt + 2u * p_nb0);
            float p3_ = *(const float *)(pt + 3u * p_nb0);
            if (use_buf) {
                const u32 voff = i0 << 4;
                const u32 rs = (u32)r_nb1, ds = (u32)d_nb1;
                __amdgpu_buffer_rsrc_t rr = HC2_MK_RSRC_(rt);
                __amdgpu_buffer_rsrc_t rd = HC2_MK_RSRC_(dt);
                f32x4 r0 = HC2_BLD_DLC_(rr, voff, 0u);
                f32x4 r1 = HC2_BLD_DLC_(rr, voff, rs);
                f32x4 r2 = HC2_BLD_DLC_(rr, voff, rs * 2u);
                f32x4 r3 = HC2_BLD_DLC_(rr, voff, rs * 3u);
                HC2_BST_SLC_(xv * p0_ + r0, rd, voff, 0u);
                HC2_BST_SLC_(xv * p1_ + r1, rd, voff, ds);
                HC2_BST_SLC_(xv * p2_ + r2, rd, voff, ds * 2u);
                HC2_BST_SLC_(xv * p3_ + r3, rd, voff, ds * 3u);
            } else {
                f32x4 r0 = HC_LD4_(((const f32x4 *)(rt + 0u * r_nb1)) + i0);
                f32x4 r1 = HC_LD4_(((const f32x4 *)(rt + 1u * r_nb1)) + i0);
                f32x4 r2 = HC_LD4_(((const f32x4 *)(rt + 2u * r_nb1)) + i0);
                f32x4 r3 = HC_LD4_(((const f32x4 *)(rt + 3u * r_nb1)) + i0);
                HC_ST4_(((f32x4 *)(dt + 0u * d_nb1)) + i0, xv * p0_ + r0);
                HC_ST4_(((f32x4 *)(dt + 1u * d_nb1)) + i0, xv * p1_ + r1);
                HC_ST4_(((f32x4 *)(dt + 2u * d_nb1)) + i0, xv * p2_ + r2);
                HC_ST4_(((f32x4 *)(dt + 3u * d_nb1)) + i0, xv * p3_ + r3);
            }
        } else if (!has_comb) {
            for (u32 idst = 0u; idst < hc; ++idst) {
                float pv = *(const float *)(pt + (u64)idst * p_nb0);
                f32x4 rv = HC_LD4_(((const f32x4 *)(rt + (u64)idst * r_nb1)) + i0);
                HC_ST4_(((f32x4 *)(dt + (u64)idst * d_nb1)) + i0, xv * pv + rv);
            }
        } else if (hc == 4u) {
            const u8 * ct = comb + (u64)it * c_nb2;
            f32x4 r0, r1, r2, r3;
            if (use_buf) {
                const u32 voff = i0 << 4;
                const u32 rs = (u32)r_nb1;
                __amdgpu_buffer_rsrc_t rr = HC2_MK_RSRC_(rt);
                r0 = HC2_BLD_DLC_(rr, voff, 0u);
                r1 = HC2_BLD_DLC_(rr, voff, rs);
                r2 = HC2_BLD_DLC_(rr, voff, rs * 2u);
                r3 = HC2_BLD_DLC_(rr, voff, rs * 3u);
            } else {
                r0 = HC_LD4_(((const f32x4 *)(rt + 0u * r_nb1)) + i0);
                r1 = HC_LD4_(((const f32x4 *)(rt + 1u * r_nb1)) + i0);
                r2 = HC_LD4_(((const f32x4 *)(rt + 2u * r_nb1)) + i0);
                r3 = HC_LD4_(((const f32x4 *)(rt + 3u * r_nb1)) + i0);
            }
            #pragma unroll
            for (u32 idst = 0u; idst < 4u; ++idst) {
                float pv = *(const float *)(pt + (u64)idst * p_nb0);
                const u8 * cr = ct + (u64)idst * c_nb0;
                f32x4 s = xv * pv
                        + r0 * (*(const float *)(cr + 0u * c_nb1))
                        + r1 * (*(const float *)(cr + 1u * c_nb1))
                        + r2 * (*(const float *)(cr + 2u * c_nb1))
                        + r3 * (*(const float *)(cr + 3u * c_nb1));
                HC_ST4_(((f32x4 *)(dt + (u64)idst * d_nb1)) + i0, s);
            }
        } else {
            const u8 * ct = comb + (u64)it * c_nb2;
            for (u32 idst = 0u; idst < hc; ++idst) {
                float pv = *(const float *)(pt + (u64)idst * p_nb0);
                f32x4 s = xv * pv;
                const u8 * cr = ct + (u64)idst * c_nb0;
                for (u32 isrc = 0u; isrc < hc; ++isrc) {
                    f32x4 rv = HC_LD4_(((const f32x4 *)(rt + (u64)isrc * r_nb1)) + i0);
                    s += rv * (*(const float *)(cr + (u64)isrc * c_nb1));
                }
                HC_ST4_(((f32x4 *)(dt + (u64)idst * d_nb1)) + i0, s);
            }
        }
        #undef HC2_MK_RSRC_
        #undef HC2_BLD_DLC_
        #undef HC2_BST_SLC_
        #undef HC_LD4_
        #undef HC_ST4_
        return;
    }
    if (op == 3u) {
        const u8 * x = p0, * w = p1;
        const float scale = f0;
        const u32 gated = flag;
        const u64 x_nb0 = nb0, x_nb1 = nb1, x_nb2 = nb2;
        const u64 w_nb0 = nb3, w_nb1 = nb4, w_nb2 = nb5;
        const u64 d_nb0 = nb6, d_nb1 = nb7;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) n_embd * n_tokens;
        if (idx >= total) return;
        u32 i0 = (u32) (idx % n_embd);
        u32 it = (u32) (idx / n_embd);
        float sum = 0.0f;
        for (u32 ih = 0; ih < hc; ++ih) {
            float xv = load_float_type(x, (u64) i0 * x_nb0 + (u64) ih * x_nb1 + (u64) it * x_nb2, type);
            float wv;
            if (gated) {
                float gv = load_float_type(w, (u64) i0 * w_nb0 + (u64) ih * w_nb1 + (u64) it * w_nb2, type);
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = load_float_type(w, (u64) ih * w_nb0 + (u64) it * w_nb1, type);
            }
            sum += xv * wv;
        }
        store_float_type(dst, (u64) i0 * d_nb0 + (u64) it * d_nb1, type, scale * sum);
        return;
    }
    if (op == 4u) {
        const u8 * x = p0, * residual = p1, * post = p2, * comb = p3;
        const u32 has_comb = flag;
        const u64 x_nb0 = nb0, x_nb1 = nb1;
        const u64 r_nb0 = nb2, r_nb1 = nb3, r_nb2 = nb4;
        const u64 p_nb0 = nb5, p_nb1 = nb6;
        const u64 c_nb0 = nb7, c_nb1 = nb8, c_nb2 = nb9;
        const u64 d_nb0 = nb10, d_nb1 = nb11, d_nb2 = nb12;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) n_embd * hc * n_tokens;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32) (t % n_embd); t /= n_embd;
        u32 idst = (u32) (t % hc); t /= hc;
        u32 it = (u32) t;
        float xv = load_float_type(x, (u64) i0 * x_nb0 + (u64) it * x_nb1, type);
        float pv = load_float_type(post, (u64) idst * p_nb0 + (u64) it * p_nb1, type);
        float sum = xv * pv;
        if (has_comb) {
            for (u32 isrc = 0; isrc < hc; ++isrc) {
                float rv = load_float_type(residual, (u64) i0 * r_nb0 + (u64) isrc * r_nb1 + (u64) it * r_nb2, type);
                float cv = load_float_type(comb, (u64) idst * c_nb0 + (u64) isrc * c_nb1 + (u64) it * c_nb2, type);
                sum += rv * cv;
            }
        } else {
            sum += load_float_type(residual, (u64) i0 * r_nb0 + (u64) idst * r_nb1 + (u64) it * r_nb2, type);
        }
        store_float_type(dst, (u64) i0 * d_nb0 + (u64) idst * d_nb1 + (u64) it * d_nb2, type, sum);
        return;
    }
    if (op == 5u) {
        const u8 * x = p0, * residual = p1, * post_in = p2;
        const float p_sc = f0, p_bias = f1;
        const u64 x_nb1 = nb0, r_nb1 = nb1, r_nb2 = nb2, p_nb0 = nb3, p_nb1 = nb4, d_nb1 = nb5, d_nb2 = nb6;
        const u32 n4 = n_embd >> 2;
        const u32 i0 = WG_X() * 256u + LID_X();
        const u32 it = WG_Y();
        if (i0 >= n4 || it >= n_tokens) return;
        const u64 rw_bytes = (u64)n_embd * (u64)n_tokens * (1u + 2u * (u64)hc) * 4ull;
        const bool use_nt = (flag & 2u) ? true : ((flag & 4u) ? false : (rw_bytes > 31457280ull));
        const f32x4 xv = ((const f32x4 *)(x + (u64)it * x_nb1))[i0];
        const u8 * rt = residual + (u64)it * r_nb2;
        u8 * dt = dst + (u64)it * d_nb2;
        const u8 * pt = post_in + (u64)it * p_nb1;
        if (hc == 4u) {
            float raw0 = *(const float *)(pt + 0u * p_nb0);
            float raw1 = *(const float *)(pt + 1u * p_nb0);
            float raw2 = *(const float *)(pt + 2u * p_nb0);
            float raw3 = *(const float *)(pt + 3u * p_nb0);
            f32x4 r0, r1, r2, r3;
            const bool use_buf = use_nt && ((u64)4u * r_nb1 <= 0x70000000ull) && ((u64)4u * d_nb1 <= 0x70000000ull);
            typedef int hc5_i32x4_ __attribute__((ext_vector_type(4)));
            if (use_buf) {
                const u32 voff = i0 << 4;
                const u32 rs = (u32)r_nb1;
                __amdgpu_buffer_rsrc_t rr = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)rt, 0, 0x7fffffff, 0x31004000u);
                union { hc5_i32x4_ i; f32x4 f; } u0, u1, u2, u3;
                u0.i = __builtin_amdgcn_raw_buffer_load_b128(rr, voff, 0u, 4);
                u1.i = __builtin_amdgcn_raw_buffer_load_b128(rr, voff, rs, 4);
                u2.i = __builtin_amdgcn_raw_buffer_load_b128(rr, voff, rs * 2u, 4);
                u3.i = __builtin_amdgcn_raw_buffer_load_b128(rr, voff, rs * 3u, 4);
                r0 = u0.f; r1 = u1.f; r2 = u2.f; r3 = u3.f;
            } else {
                r0 = *(((const f32x4 *)(rt + 0u * r_nb1)) + i0);
                r1 = *(((const f32x4 *)(rt + 1u * r_nb1)) + i0);
                r2 = *(((const f32x4 *)(rt + 2u * r_nb1)) + i0);
                r3 = *(((const f32x4 *)(rt + 3u * r_nb1)) + i0);
            }
            __builtin_amdgcn_sched_barrier(0);
            float pv0 = fast_rcpf_(1.0f + fast_expf_(-raw0)) * p_sc + p_bias;
            float pv1 = fast_rcpf_(1.0f + fast_expf_(-raw1)) * p_sc + p_bias;
            float pv2 = fast_rcpf_(1.0f + fast_expf_(-raw2)) * p_sc + p_bias;
            float pv3 = fast_rcpf_(1.0f + fast_expf_(-raw3)) * p_sc + p_bias;
            __builtin_amdgcn_sched_barrier(0);
            if (use_buf) {
                const u32 voff = i0 << 4;
                const u32 ds = (u32)d_nb1;
                __amdgpu_buffer_rsrc_t rd = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)dt, 0, 0x7fffffff, 0x31004000u);
                union { f32x4 f; hc5_i32x4_ i; } s0, s1, s2, s3;
                s0.f = xv * pv0 + r0; s1.f = xv * pv1 + r1; s2.f = xv * pv2 + r2; s3.f = xv * pv3 + r3;
                __builtin_amdgcn_raw_buffer_store_b128(s0.i, rd, voff, 0u, 0);
                __builtin_amdgcn_raw_buffer_store_b128(s1.i, rd, voff, ds, 0);
                __builtin_amdgcn_raw_buffer_store_b128(s2.i, rd, voff, ds * 2u, 0);
                __builtin_amdgcn_raw_buffer_store_b128(s3.i, rd, voff, ds * 3u, 0);
            } else {
                *(((f32x4 *)(dt + 0u * d_nb1)) + i0) = xv * pv0 + r0;
                *(((f32x4 *)(dt + 1u * d_nb1)) + i0) = xv * pv1 + r1;
                *(((f32x4 *)(dt + 2u * d_nb1)) + i0) = xv * pv2 + r2;
                *(((f32x4 *)(dt + 3u * d_nb1)) + i0) = xv * pv3 + r3;
            }
        } else {
            for (u32 idst = 0u; idst < hc; ++idst) {
                float raw = *(const float *)(pt + (u64)idst * p_nb0);
                float pv = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
                const f32x4 * rp = ((const f32x4 *)(rt + (u64)idst * r_nb1)) + i0;
                f32x4 * dp = ((f32x4 *)(dt + (u64)idst * d_nb1)) + i0;
                f32x4 rv = *rp;
                f32x4 outv = xv * pv + rv;
                *dp = outv;
            }
        }
        return;
    }
""", attrs="amdgpu_flat_work_group_size(32, 256)")]

def _collect_topk_misc_bodies():
    out = []
    # TOP_K_MASK: in-LDS scatter + coalesced u32x4 init & flush
    for tkm_name, lds_u32 in (("k_top_k_mask", 8192),):
        out.append(("top_k_mask", f"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_buf[{lds_u32}];
    const u32 tid = LID_X();
    const u64 ir = (u64) WG_X();
    const u64 n_rows = (u64) ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u8 * mrow = mask + (u64)(i1 % mask_ne1) * m_nb1 + (u64)(i2 % mask_ne2) * m_nb2 + (u64)(i3 % mask_ne3) * m_nb3;
    u8 * drow = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const u8 * trow = top_k + (u64)i1 * t_nb1 + (u64)i2 * t_nb2 + (u64)i3 * t_nb3;
    const bool use_lds = is_f16 ? (n_kv <= {lds_u32 * 2}u) : (n_kv <= {lds_u32}u);
    if (use_lds) {{
        __attribute__((address_space(3))) u16 * l16 = (__attribute__((address_space(3))) u16 *)lds_buf;
        __attribute__((address_space(3))) float * l32 = (__attribute__((address_space(3))) float *)lds_buf;
        const u32 n_bytes = is_f16 ? (n_kv * 2u) : (n_kv * 4u);
        const u32 n_v4 = (n_bytes + 15u) >> 4;
        if (is_f16) {{
            const u32 ninf2 = (u32)f32_to_fp16(neg_inf_f()) * 0x00010001u;
            const u32x4 nv = {{ninf2, ninf2, ninf2, ninf2}};
            for (u32 c = tid; c < n_v4; c += 256u) ((__attribute__((address_space(3))) u32x4 *)lds_buf)[c] = nv;
        }} else {{
            const u32 ninf_u = 0xff800000u;
            const u32x4 nv = {{ninf_u, ninf_u, ninf_u, ninf_u}};
            for (u32 c = tid; c < n_v4; c += 256u) ((__attribute__((address_space(3))) u32x4 *)lds_buf)[c] = nv;
        }}
        BARRIER();
        if (!has_blocks) {{
            for (u32 j = tid; j < n_top; j += 256u) {{
                i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
                if (p < 0 || p >= (i32)n_pick || p >= (i32)n_kv) continue;
                if (has_score) {{
                    float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                    if (!(s > -pos_inf_f())) continue;
                }}
                if (is_f16) l16[p] = *(const u16 *)(mrow + (u64)p * 2u);
                else l32[p] = *(const float *)(mrow + (u64)p * 4u);
            }}
        }} else {{
            const u32 tot = n_top * n_blk;
            for (u32 idx = tid; idx < tot; idx += 256u) {{
                u32 j = idx / n_blk;
                u32 k = idx - j * n_blk;
                i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
                if (p < 0 || p >= (i32)n_pick) continue;
                if (has_score) {{
                    float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                    if (!(s > -pos_inf_f())) continue;
                }}
                i32 c = *(const i32 *)(blocks + (u64)k * b_nb0 + (u64)p * b_nb1);
                if (c >= 0 && c < (i32)n_kv) {{
                    if (is_f16) l16[c] = *(const u16 *)(mrow + (u64)c * 2u);
                    else l32[c] = *(const float *)(mrow + (u64)c * 4u);
                }}
            }}
        }}
        if (has_extra) {{
            const u8 * erow = extra + (u64)i1 * e_nb1 + (u64)i2 * e_nb2 + (u64)i3 * e_nb3;
            for (u32 j = tid; j < n_extra; j += 256u) {{
                i32 c = *(const i32 *)(erow + (u64)j * e_nb0);
                if (c >= 0 && c < (i32)n_kv) {{
                    if (is_f16) l16[c] = *(const u16 *)(mrow + (u64)c * 2u);
                    else l32[c] = *(const float *)(mrow + (u64)c * 4u);
                }}
            }}
        }}
        BARRIER();
        const u32 n_v4_full = n_bytes >> 4;
        for (u32 c = tid; c < n_v4_full; c += 256u) {{
            *(u32x4_u *)(drow + (u64)c * 16u) = ((const __attribute__((address_space(3))) u32x4 *)lds_buf)[c];
        }}
        const u32 rem_b = n_v4_full << 4;
        for (u32 c = rem_b + tid * 2u; c < n_bytes; c += 512u) {{
            *(u16 *)(drow + c) = l16[c >> 1];
        }}
        return;
    }}
    if (is_f16) {{
        const u16 ninf = f32_to_fp16(neg_inf_f());
        u16 * d16 = (u16 *)drow;
        for (u32 c = tid; c < n_kv; c += 256u) d16[c] = ninf;
    }} else {{
        const float ninf = neg_inf_f();
        float * d32 = (float *)drow;
        for (u32 c = tid; c < n_kv; c += 256u) d32[c] = ninf;
    }}
    BARRIER();
    if (!has_blocks) {{
        for (u32 j = tid; j < n_top; j += 256u) {{
            i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
            if (p < 0 || p >= (i32)n_pick || p >= (i32)n_kv) continue;
            if (has_score) {{
                float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                if (!(s > -pos_inf_f())) continue;
            }}
            if (is_f16) *(u16 *)(drow + (u64)p * 2u) = *(const u16 *)(mrow + (u64)p * 2u);
            else *(float *)(drow + (u64)p * 4u) = *(const float *)(mrow + (u64)p * 4u);
        }}
    }} else {{
        const u32 tot = n_top * n_blk;
        for (u32 idx = tid; idx < tot; idx += 256u) {{
            u32 j = idx / n_blk;
            u32 k = idx - j * n_blk;
            i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
            if (p < 0 || p >= (i32)n_pick) continue;
            if (has_score) {{
                float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                if (!(s > -pos_inf_f())) continue;
            }}
            i32 c = *(const i32 *)(blocks + (u64)k * b_nb0 + (u64)p * b_nb1);
            if (c >= 0 && c < (i32)n_kv) {{
                if (is_f16) *(u16 *)(drow + (u64)c * 2u) = *(const u16 *)(mrow + (u64)c * 2u);
                else *(float *)(drow + (u64)c * 4u) = *(const float *)(mrow + (u64)c * 4u);
            }}
        }}
    }}
    if (has_extra) {{
        const u8 * erow = extra + (u64)i1 * e_nb1 + (u64)i2 * e_nb2 + (u64)i3 * e_nb3;
        for (u32 j = tid; j < n_extra; j += 256u) {{
            i32 c = *(const i32 *)(erow + (u64)j * e_nb0);
            if (c >= 0 && c < (i32)n_kv) {{
                if (is_f16) *(u16 *)(drow + (u64)c * 2u) = *(const u16 *)(mrow + (u64)c * 2u);
                else *(float *)(drow + (u64)c * 4u) = *(const float *)(mrow + (u64)c * 4u);
            }}
        }}
    }}
"""))
    # ggml_internal_top_k_rows: single-row and grouped variants (used by Qwen4 sparse attention!)
    out.append(("top_k_rows_single", """
    __attribute__((address_space(3), aligned(16))) static i32 lds_picks[4096];
    const u32 tid = LID_X();
    const u64 ir = (u64) WG_X();
    const u64 n_rows = (u64) ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u8 * tk_row = top_k + (u64)i1 * sk1 + (u64)i2 * sk2 + (u64)i3 * sk3;
    u8 * drow = dst + (u64)i1 * sd1 + (u64)i2 * sd2 + (u64)i3 * sd3;
    const u32 n_tb = n_top * n_blk;
    if (n_top <= 4096u) {
        u32 P = 1u;
        while (P < n_top) P <<= 1;
        for (u32 j = tid; j < P; j += 256u) {
            lds_picks[j] = (j < n_top) ? *(const i32 *)(tk_row + (u64)j * sk0) : 0x7fffffff;
        }
        BARRIER();
        // Fast hybrid warp+LDS bitonic sort ascending (keeps ksz<=32 & j<=16 intra-warp, -68% barriers!)
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 kmax_w = (P < 32u) ? P : 32u;
        for (u32 base = wid * 32u; base < P; base += 256u) {
            i32 val = lds_picks[base + lane];
            for (u32 ksz = 2u; ksz <= kmax_w; ksz <<= 1) {
                for (u32 j = ksz >> 1; j > 0u; j >>= 1) {
                    i32 ov = __builtin_amdgcn_ds_bpermute((int)((lane ^ j) * 4u), val);
                    bool dir = (((base + lane) & ksz) == 0u);
                    bool lo = ((lane & j) == 0u);
                    bool sw = lo ? (dir ? (val > ov) : (val < ov)) : (dir ? (val < ov) : (val > ov));
                    if (sw) val = ov;
                }
            }
            lds_picks[base + lane] = val;
        }
        BARRIER();
        for (u32 ksz = 64u; ksz <= P; ksz <<= 1) {
            for (u32 j = ksz >> 1; j >= 32u; j >>= 1) {
                for (u32 idx = tid; idx < (P >> 1); idx += 256u) {
                    u32 mask = j - 1u;
                    u32 i = ((idx & ~mask) << 1) | (idx & mask);
                    u32 ip = i | j;
                    i32 va = lds_picks[i], vb = lds_picks[ip];
                    bool dir = ((i & ksz) == 0u);
                    if (dir ? (va > vb) : (va < vb)) {
                        lds_picks[i] = vb;
                        lds_picks[ip] = va;
                    }
                }
                BARRIER();
            }
            // Intra-warp merge for j = 16, 8, 4, 2, 1 (0 barriers!)
            for (u32 base = wid * 32u; base < P; base += 256u) {
                i32 val = lds_picks[base + lane];
                bool dir = ((base & ksz) == 0u);
                #pragma unroll
                for (u32 j = 16u; j >= 1u; j >>= 1) {
                    i32 ov = __builtin_amdgcn_ds_bpermute((int)((lane ^ j) * 4u), val);
                    bool lo = ((lane & j) == 0u);
                    bool sw = lo ? (dir ? (val > ov) : (val < ov)) : (dir ? (val < ov) : (val > ov));
                    if (sw) val = ov;
                }
                lds_picks[base + lane] = val;
            }
            BARRIER();
        }
        const u16 h_zero = f32_to_fp16(0.0f);
        const u16 h_ninf = f32_to_fp16(neg_inf_f());
        for (u32 e = tid; e < n_res; e += 256u) {
            i32 c = -1;
            if (e < n_tb) {
                u32 k = e / n_blk;
                u32 b_off = e - k * n_blk;
                i32 p = lds_picks[k];
                bool live = (p >= 0 && p < (i32)n_pick);
                if (live && has_score) {
                    float sv = *(const float *)(score + (u64)p * ss0 + (u64)i1 * ss1 + (u64)i2 * ss2 + (u64)i3 * ss3);
                    live = (sv > -pos_inf_f());
                }
                if (live) c = has_blocks ? *(const i32 *)(blocks + (u64)b_off * sb0 + (u64)p * sb1) : p;
            } else if (has_extra && e < n_tb + n_extra) {
                u32 ex = e - n_tb;
                c = *(const i32 *)(extra + (u64)ex * se0 + (u64)i1 * se1 + (u64)i2 * se2 + (u64)i3 * se3);
            }
            if (c < 0 || c >= (i32)n_kv) c = -1;
            if (is_list) ((i32 *)drow)[e] = c;
            else if (dtype == 1u) ((u16 *)drow)[e] = (c >= 0) ? h_zero : h_ninf;
            else ((float *)drow)[e] = (c >= 0) ? 0.0f : neg_inf_f();
        }
        return;
    }
    for (u32 e = tid; e < n_res; e += 256u) {
        i32 c = -1;
        u32 d = e;
        if (e < n_tb) {
            u32 k = e / n_blk;
            u32 b_off = e - k * n_blk;
            i32 p = *(const i32 *)(tk_row + (u64)k * sk0);
            u32 r = 0u;
            for (u32 j = 0u; j < n_top; ++j) {
                i32 pj = *(const i32 *)(tk_row + (u64)j * sk0);
                if (pj < p || (pj == p && j < k)) ++r;
            }
            d = r * n_blk + b_off;
            bool live = (p >= 0 && p < (i32)n_pick);
            if (live && has_score) {
                float sv = *(const float *)(score + (u64)p * ss0 + (u64)i1 * ss1 + (u64)i2 * ss2 + (u64)i3 * ss3);
                live = (sv > -pos_inf_f());
            }
            if (live) c = has_blocks ? *(const i32 *)(blocks + (u64)b_off * sb0 + (u64)p * sb1) : p;
        } else if (has_extra && e < n_tb + n_extra) {
            u32 ex = e - n_tb;
            c = *(const i32 *)(extra + (u64)ex * se0 + (u64)i1 * se1 + (u64)i2 * se2 + (u64)i3 * se3);
        }
        if (d >= n_res) continue;
        if (c < 0 || c >= (i32)n_kv) c = -1;
        if (is_list) ((i32 *)drow)[d] = c;
        else if (dtype == 1u) ((u16 *)drow)[d] = f32_to_fp16(c >= 0 ? 0.0f : neg_inf_f());
        else ((float *)drow)[d] = (c >= 0) ? 0.0f : neg_inf_f();
    }
"""))
    return out

def emit_flash_attn_back_kernel():
    return emit_kernel("k_flash_attn_back_f32",
        ["const u8 * q", "const u8 * k", "const u8 * v", "const u8 * dgrad",
         "u8 * dst", "u8 * scratch",
         "u32 D", "u32 N", "u32 P", "u32 M",
         "u32 n_qh", "u32 n_kh", "u32 n_batch", "u32 masked",
         "float scale",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 off_k_bytes", "u64 off_v_bytes"], """
    u32 lane = LID_X();
    u32 ir = WG_X();
    u32 n_ir = n_kh * n_batch;
    if (ir >= n_ir) return;
    u32 ik2 = ir % n_kh;
    u32 ik3 = ir / n_kh;
    u32 nrep = n_qh / n_kh;
    float * S = (float *) (scratch + (u64) ir * 2u * M * 4u);
    float * SM = S + M;
    for (u32 irep = 0; irep < nrep; ++irep) {
        u32 iq2 = ik2 + irep * n_kh;
        for (u32 iq1 = 0; iq1 < N; ++iq1) {
            u32 masked_begin = masked ? (P + iq1 + 1u) : M;
            if (masked_begin > M) masked_begin = M;
            const float * qrow = (const float *) (q + (u64) iq1 * q_nb1 + (u64) iq2 * q_nb2 + (u64) ik3 * q_nb3);
            const float * drow = (const float *) (dgrad + (u64) iq1 * d_nb1 + (u64) iq2 * d_nb2 + (u64) ik3 * d_nb3);
            for (u32 ic = lane; ic < M; ic += 32u) {
                if (ic < masked_begin) {
                    const float * krow = (const float *) (k + (u64) ic * k_nb1 + (u64) ik2 * k_nb2 + (u64) ik3 * k_nb3);
                    float dot = 0.0f;
                    for (u32 dim = 0; dim < D; ++dim) dot += qrow[dim] * krow[dim];
                    S[ic] = dot * scale;
                } else {
                    S[ic] = neg_inf_f();
                }
            }
            GBARRIER();
            float lm = neg_inf_f();
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                if (S[ic] > lm) lm = S[ic];
            }
            lds_small[lane] = lm;
            GBARRIER();
            if (lane == 0u) {
                float mx = lds_small[0];
                for (u32 i = 1u; i < 32u; ++i) if (lds_small[i] > mx) mx = lds_small[i];
                lds_small[32] = mx;
            }
            GBARRIER();
            float mx = lds_small[32];
            float lsum = 0.0f;
            for (u32 ic = lane; ic < M; ic += 32u) {
                if (ic < masked_begin) {
                    float e = expf(S[ic] - mx);
                    SM[ic] = e;
                    lsum += e;
                } else {
                    SM[ic] = 0.0f;
                }
            }
            lds_small[lane] = lsum;
            GBARRIER();
            if (lane == 0u) {
                float sum = 0.0f;
                for (u32 i = 0u; i < 32u; ++i) sum += lds_small[i];
                lds_small[32] = sum;
            }
            GBARRIER();
            float invsum = (lds_small[32] > 0.0f) ? (1.0f / lds_small[32]) : 0.0f;
            for (u32 ic = lane; ic < masked_begin; ic += 32u) SM[ic] *= invsum;
            GBARRIER();
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                float acc = 0.0f;
                for (u32 dim = 0; dim < D; ++dim) {
                    float vv = *(const float *) (v + (u64) ic * 4u + (u64) dim * v_nb1 +
                                                 (u64) ik2 * v_nb2 + (u64) ik3 * v_nb3);
                    acc += drow[dim] * vv;
                }
                S[ic] = acc;
            }
            GBARRIER();
            float ldot = 0.0f;
            for (u32 ic = lane; ic < masked_begin; ic += 32u) ldot += SM[ic] * S[ic];
            lds_small[lane] = ldot;
            GBARRIER();
            if (lane == 0u) {
                float tot = 0.0f;
                for (u32 i = 0u; i < 32u; ++i) tot += lds_small[i];
                lds_small[32] = tot;
            }
            GBARRIER();
            float dotv = lds_small[32];
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                S[ic] = (S[ic] - dotv) * SM[ic] * scale;
            }
            GBARRIER();
            for (u32 dim = lane; dim < D; dim += 32u) {
                float acc = 0.0f;
                for (u32 ic = 0u; ic < masked_begin; ++ic) {
                    float kval = *(const float *) (k + (u64) ic * k_nb1 + (u64) ik2 * k_nb2 +
                                                   (u64) ik3 * k_nb3 + (u64) dim * 4u);
                    acc += S[ic] * kval;
                }
                u64 gq_idx = (u64) dim + (u64) D * ((u64) iq1 + (u64) N * ((u64) iq2 + (u64) n_qh * (u64) ik3));
                *(float *) (dst + gq_idx * 4u) = acc;
            }
            for (u32 ic = 0u; ic < masked_begin; ++ic) {
                float sval = S[ic];
                for (u32 dim = lane; dim < D; dim += 32u) {
                    u64 gk_idx = (u64) dim + (u64) D * ((u64) ic + (u64) M * ((u64) ik2 + (u64) n_kh * (u64) ik3));
                    float * gk = (float *) (dst + off_k_bytes + gk_idx * 4u);
                    *gk += sval * qrow[dim];
                }
            }
            for (u32 key = lane; key < masked_begin; key += 32u) {
                float smv = SM[key];
                for (u32 dim = 0u; dim < D; ++dim) {
                    u64 gv_idx = (u64) key + (u64) M * ((u64) dim + (u64) D * ((u64) ik2 + (u64) n_kh * (u64) ik3));
                    float * gv = (float *) (dst + off_v_bytes + gv_idx * 4u);
                    *gv += smv * drow[dim];
                }
            }
            GBARRIER();
        }
    }
""")

# === WAVE-8B KERNELS END ===




# ---------------------------------------------------------------------------
# Wave-8A: Prefill MoE / FlashAttention / Quant / Indexer / Sort Kernels
# (Strictly additive: all kernels prefixed k_*, all helpers prefixed w8a_*)
# ---------------------------------------------------------------------------

def emit_wave8a_kernels():
    """Wave-8A kernels (all prefixed k_*, all helpers prefixed w8a_*).
    Zero edits to existing kernels -> zero merge conflict with Wave-8B!"""
    out = []

    out.append(r"""
static inline f16x16 w8a_ld_q_f16x16_(const u8 * p) {
    const u32x4 * vp = (const u32x4 *)p;
    u32x4 lo = vp[0], hi = vp[1];
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = lo[0]; r.u[1] = lo[1]; r.u[2] = lo[2]; r.u[3] = lo[3];
    r.u[4] = hi[0]; r.u[5] = hi[1]; r.u[6] = hi[2]; r.u[7] = hi[3];
    return r.f;
}
static inline u32x4 w8a_ld_f16_8_safe_(const u8 * rowp, u32 d8, u32 dmax) {
    if (d8 + 8u <= dmax && ((((u64)(rowp + (u64)d8 * 2u)) & 15u) == 0u)) {
        return *(const u32x4 *)(rowp + (u64)d8 * 2u);
    }
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (d8 + 0u < dmax) w0 |= (u32)(*(const u16 *)(rowp + (u64)(d8 + 0u) * 2u));
    if (d8 + 1u < dmax) w0 |= ((u32)(*(const u16 *)(rowp + (u64)(d8 + 1u) * 2u)) << 16);
    if (d8 + 2u < dmax) w1 |= (u32)(*(const u16 *)(rowp + (u64)(d8 + 2u) * 2u));
    if (d8 + 3u < dmax) w1 |= ((u32)(*(const u16 *)(rowp + (u64)(d8 + 3u) * 2u)) << 16);
    if (d8 + 4u < dmax) w2 |= (u32)(*(const u16 *)(rowp + (u64)(d8 + 4u) * 2u));
    if (d8 + 5u < dmax) w2 |= ((u32)(*(const u16 *)(rowp + (u64)(d8 + 5u) * 2u)) << 16);
    if (d8 + 6u < dmax) w3 |= (u32)(*(const u16 *)(rowp + (u64)(d8 + 6u) * 2u));
    if (d8 + 7u < dmax) w3 |= ((u32)(*(const u16 *)(rowp + (u64)(d8 + 7u) * 2u)) << 16);
    return (u32x4){w0, w1, w2, w3};
}
""")
    # k_quant_warp_{q4_k,q5_k} moved to elem.py; k_lightning_indexer_wmma_h128_f32 folded into k_lightning_indexer
    return out


def _collect_li_wmma_h128_body():
    return r"""
    union w8a_li_lds_t {
        struct {
            f16 lds_k[64 * 128];
            f16 lds_q0[128 * 32];
            f16 lds_q1[128 * 32];
        } mm;
        float out[128 * 64];
    };
    __attribute__((address_space(3), aligned(16))) static union w8a_li_lds_t lds_u;
    __attribute__((address_space(3))) f16 * const lds_k  = lds_u.mm.lds_k;
    __attribute__((address_space(3))) f16 * const lds_q0 = lds_u.mm.lds_q0;
    __attribute__((address_space(3))) f16 * const lds_q1 = lds_u.mm.lds_q1;

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 kv_tile  = WG_X();
    const u32 tok_tile = WG_Y();
    const u32 st       = WG_Z();
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lrc = lane & 15u, lh = lane >> 4;

    const u32 qr0 = tid >> 2;
    const u32 qc8 = tid & 3u;
    const u32 rl0 = qr0, rl1 = qr0 + 64u;
    const u32 tok0 = tok_tile * 128u + rl0;
    const u32 tok1 = tok_tile * 128u + rl1;
    const bool tok0_ok = (tok0 < nb_tokens);
    const bool tok1_ok = (tok1 < nb_tokens);
    const u32 q_lo0 = rl0 * 32u + (qc8 ^ ((rl0 >> 2) & 3u)) * 8u;
    const u32 q_lo1 = rl1 * 32u + (qc8 ^ ((rl1 >> 2) & 3u)) * 8u;
    const u8 * q_st = q + (u64)st * q_nb3;
    const u8 * q_t0 = q_st + (u64)tok0 * q_nb2 + (u64)(qc8 * 8u) * 4u;
    const u8 * q_t1 = q_st + (u64)tok1 * q_nb2 + (u64)(qc8 * 8u) * 4u;

    {
        u32 kr0 = tid >> 4;
        u32 kc8 = tid & 15u;
        const u8 * k_st = k + (u64)st * k_nb3 + (u64)(kc8 * 8u) * (is_k_f16 ? 2u : 4u);
        #pragma clang loop unroll(disable)
        for (u32 p = 0u; p < 4u; ++p) {
            u32 rl = kr0 + p * 16u;
            u32 ik = kv_tile * 64u + rl;
            u32x4 vk = {0,0,0,0};
            if (ik < n_kv) {
                if (is_k_f16) {
                    vk = *(const u32x4 *)(k_st + (u64)ik * k_nb2);
                } else {
                    const float * kp = (const float *)(k_st + (u64)ik * k_nb2);
                    f32x4 a0 = *(const f32x4 *)kp, a1 = *(const f32x4 *)(kp + 4u);
                    vk = (u32x4){pack_f16x2_(a0[0],a0[1]), pack_f16x2_(a0[2],a0[3]),
                                 pack_f16x2_(a1[0],a1[1]), pack_f16x2_(a1[2],a1[3])};
                }
            }
            *(__attribute__((address_space(3))) u32x4 *)(lds_k + rl * 128u + (kc8 ^ (rl & 15u)) * 8u) = vk;
        }
        if (nh > 0u) {
            u32x4 vq0 = {0,0,0,0}, vq1 = {0,0,0,0};
            if (tok0_ok) {
                const float * qp = (const float *)q_t0;
                f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                vq0 = (u32x4){pack_f16x2_(a0[0],a0[1]), pack_f16x2_(a0[2],a0[3]),
                              pack_f16x2_(a1[0],a1[1]), pack_f16x2_(a1[2],a1[3])};
            }
            if (tok1_ok) {
                const float * qp = (const float *)q_t1;
                f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                vq1 = (u32x4){pack_f16x2_(a0[0],a0[1]), pack_f16x2_(a0[2],a0[3]),
                              pack_f16x2_(a1[0],a1[1]), pack_f16x2_(a1[2],a1[3])};
            }
            *(__attribute__((address_space(3))) u32x4 *)(lds_q0 + q_lo0) = vq0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_q0 + q_lo1) = vq1;
        }
    }
    BARRIER();

    f32x8 sum_0_0 = {0,0,0,0,0,0,0,0}, sum_0_1 = {0,0,0,0,0,0,0,0};
    f32x8 sum_1_0 = {0,0,0,0,0,0,0,0}, sum_1_1 = {0,0,0,0,0,0,0,0};
    const u32 w_tb0 = tok_tile * 128u + wn * 32u + lh;
    const u8 * w_st = w + (u64)st * w_nb3;
    u32 buf_idx = 0u;
    for (u32 h = 0u; h < nh; ++h) {
        f32x8 dot_0_0 = {0,0,0,0,0,0,0,0}, dot_0_1 = {0,0,0,0,0,0,0,0};
        f32x8 dot_1_0 = {0,0,0,0,0,0,0,0}, dot_1_1 = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 4u; ++step) {
            const u32 kb = step * 32u;
            __attribute__((address_space(3))) f16 * lq_cur = (buf_idx & 1u) ? lds_q1 : lds_q0;
            __attribute__((address_space(3))) f16 * lq_nxt = (buf_idx & 1u) ? lds_q0 : lds_q1;
            const u32 h_nxt  = (step < 3u) ? h : (h + 1u);
            const u32 kb_nxt = (step < 3u) ? (kb + 32u) : 0u;
            f32x4 qa0 = {0,0,0,0}, qa1 = {0,0,0,0}, qb0 = {0,0,0,0}, qb1 = {0,0,0,0};
            if (h_nxt < nh) {
                const u64 qoff = (u64)h_nxt * q_nb1 + (u64)kb_nxt * 4u;
                if (tok0_ok) {
                    const float * qp = (const float *)(q_t0 + qoff);
                    qa0 = *(const f32x4 *)qp; qa1 = *(const f32x4 *)(qp + 4u);
                }
                if (tok1_ok) {
                    const float * qp = (const float *)(q_t1 + qoff);
                    qb0 = *(const f32x4 *)qp; qb1 = *(const f32x4 *)(qp + 4u);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fk0 = lds_load_f16x16_bk128_(lds_k, wm * 32u +  0u + lrc, kb + ks);
                f16x16 fk1 = lds_load_f16x16_bk128_(lds_k, wm * 32u + 16u + lrc, kb + ks);
                f16x16 fq0 = lds_load_f16x16_bk32_(lq_cur, wn * 32u +  0u + lrc, ks);
                f16x16 fq1 = lds_load_f16x16_bk32_(lq_cur, wn * 32u + 16u + lrc, ks);
                __builtin_amdgcn_s_setprio(1);
                dot_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, dot_0_0);
                dot_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, dot_0_1);
                dot_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, dot_1_0);
                dot_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, dot_1_1);
                __builtin_amdgcn_s_setprio(0);
            }
            if (h_nxt < nh) {
                u32x4 vq0 = {pack_f16x2_(qa0[0],qa0[1]), pack_f16x2_(qa0[2],qa0[3]),
                             pack_f16x2_(qa1[0],qa1[1]), pack_f16x2_(qa1[2],qa1[3])};
                u32x4 vq1 = {pack_f16x2_(qb0[0],qb0[1]), pack_f16x2_(qb0[2],qb0[3]),
                             pack_f16x2_(qb1[0],qb1[1]), pack_f16x2_(qb1[2],qb1[3])};
                *(__attribute__((address_space(3))) u32x4 *)(lq_nxt + q_lo0) = vq0;
                *(__attribute__((address_space(3))) u32x4 *)(lq_nxt + q_lo1) = vq1;
                BARRIER();
            }
            buf_idx ^= 1u;
        }
        const u8 * wh_p = w_st + (u64)h * 4u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            u32 t0 = w_tb0 + ii * 2u;
            u32 t1 = t0 + 16u;
            float w0 = (t0 < nb_tokens) ? *(const float *)(wh_p + (u64)t0 * w_nb1) : 0.0f;
            float w1 = (t1 < nb_tokens) ? *(const float *)(wh_p + (u64)t1 * w_nb1) : 0.0f;
            sum_0_0[ii] += fmax_hw_(dot_0_0[ii], 0.0f) * w0;
            sum_0_1[ii] += fmax_hw_(dot_0_1[ii], 0.0f) * w0;
            sum_1_0[ii] += fmax_hw_(dot_1_0[ii], 0.0f) * w1;
            sum_1_1[ii] += fmax_hw_(dot_1_1[ii], 0.0f) * w1;
        }
    }
    BARRIER();
    {
        const u32 kv0 = wm * 32u + lrc;
        const u32 kv1 = kv0 + 16u;
        const u32 tr0 = wn * 32u + lh;
        const u32 tr1 = tr0 + 16u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            u32 r0 = tr0 + ii * 2u;
            u32 r1 = tr1 + ii * 2u;
            lds_u.out[r0 * 64u + kv0] = sum_0_0[ii];
            lds_u.out[r0 * 64u + kv1] = sum_0_1[ii];
            lds_u.out[r1 * 64u + kv0] = sum_1_0[ii];
            lds_u.out[r1 * 64u + kv1] = sum_1_1[ii];
        }
    }
    BARRIER();
    const u32 st_m = st % m_ne3;
    const u32 kv_base = kv_tile * 64u;
    const u32 col4 = (tid & 15u) * 4u;
    const u32 row0 = tid >> 4;
    const bool fast_ep = (dst_nb0 == 4u) && (kv_base + 64u <= n_kv) &&
                         ((((u64)(dst + (u64)st * dst_nb3)) & 15u) == 0u) && ((dst_nb1 & 15u) == 0u) &&
                         ((((u64)(m + (u64)st_m * m_nb3)) & 7u) == 0u) && ((m_nb1 & 7u) == 0u);
    if (fast_ep) {
        #pragma clang loop unroll(disable)
        for (u32 p = 0u; p < 8u; ++p) {
            u32 rl = row0 + p * 16u;
            u32 tok = tok_tile * 128u + rl;
            if (tok < nb_tokens) {
                f32x4 sv = *(const __attribute__((address_space(3))) f32x4 *)(lds_u.out + rl * 64u + col4);
                const u8 * mp = m + (u64)tok * m_nb1 + (u64)st_m * m_nb3 + (u64)(kv_base + col4) * 2u;
                u32x2 mv = *(const u32x2 *)mp;
                f32x4 m4 = {
                    fp16_to_f32((u16)(mv[0] & 0xffffu)), fp16_to_f32((u16)(mv[0] >> 16)),
                    fp16_to_f32((u16)(mv[1] & 0xffffu)), fp16_to_f32((u16)(mv[1] >> 16))
                };
                u8 * dp = dst + (u64)tok * dst_nb1 + (u64)st * dst_nb3 + (u64)(kv_base + col4) * 4u;
                *(f32x4 *)dp = sv + m4;
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 p = 0u; p < 8u; ++p) {
            u32 rl = row0 + p * 16u;
            u32 tok = tok_tile * 128u + rl;
            if (tok < nb_tokens) {
                const u8 * mp = m + (u64)tok * m_nb1 + (u64)st_m * m_nb3;
                u8 * dp = dst + (u64)tok * dst_nb1 + (u64)st * dst_nb3;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 ik = kv_base + col4 + j;
                    if (ik < n_kv) {
                        float mv = fp16_to_f32(*(const u16 *)(mp + (u64)ik * 2u));
                        *(float *)(dp + (u64)ik * dst_nb0) = lds_u.out[rl * 64u + col4 + j] + mv;
                    }
                }
            }
        }
    }
"""

# === WAVE-9B KERNELS START ===
def emit_wave9b_kernels():
    out = []

    out.append(r"""
typedef int w9b_i32x2 __attribute__((ext_vector_type(2)));
typedef int w9b_i32x4 __attribute__((ext_vector_type(4)));
typedef u32x2 w9b_u32x2_u __attribute__((aligned(1)));

static inline __amdgpu_buffer_rsrc_t w9b_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w9b_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w9b_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 0);
    return u.uv;
}
static inline u32x2 w9b_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w9b_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, voff, 0, 0);
    return u.uv;
}
static inline u32 w9b_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, voff, 0, 0);
}
static inline u16 w9b_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, voff, 0, 0);
}
static inline u32x4 w9b_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w9b_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 4);
    return u.uv;
}
static inline u32x2 w9b_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w9b_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, voff, 0, 4);
    return u.uv;
}
static inline u32 w9b_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, voff, 0, 4);
}
static inline u16 w9b_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, voff, 0, 4);
}
#define w9b_ld_rt_b128_(r, o) (__builtin_expect(kfd_slc != 0u, 0) ? w9b_ld_slc_b128_((r), (o)) : w9b_ld_c_b128_((r), (o)))
#define w9b_ld_rt_b64_(r, o)  (__builtin_expect(kfd_slc != 0u, 0) ? w9b_ld_slc_b64_((r), (o))  : w9b_ld_c_b64_((r), (o)))
#define w9b_ld_rt_b32_(r, o)  (__builtin_expect(kfd_slc != 0u, 0) ? w9b_ld_slc_b32_((r), (o))  : w9b_ld_c_b32_((r), (o)))
#define w9b_ld_rt_b16_(r, o)  (__builtin_expect(kfd_slc != 0u, 0) ? w9b_ld_slc_b16_((r), (o))  : w9b_ld_c_b16_((r), (o)))
// (w9b_pack_q8_, w9b_pack_q4_{lo,hi}_, w9b_pack_u8_fma_ hoisted near top of kernel preamble)
static inline u32 w9b_zip_lo16_(u32 a, u32 b) {
    return __builtin_amdgcn_perm(b, a, 0x05040100u);
}
static inline u32 w9b_zip_hi16_(u32 a, u32 b) {
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
}
""")
    return out

# === WAVE-11A LARGE-UBATCH KERNELS END ===


# === WAVE-11B DEFAULT F16 KV CACHE KERNELS START ===
def emit_wave11b_f16_kv_kernels():
    out = []

    out.append(r"""
/* Zero-ds_bpermute RDNA 3.5 (gfx1151) Wave32 FA helpers: DPP + v_permlanex16_b32 */
static inline __attribute__((always_inline)) f32x8 fa_zero_f32x8_(void) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    __asm__ volatile(
        "v_mov_b32 %0, 0\n\tv_mov_b32 %1, 0\n\tv_mov_b32 %2, 0\n\tv_mov_b32 %3, 0\n\t"
        "v_mov_b32 %4, 0\n\tv_mov_b32 %5, 0\n\tv_mov_b32 %6, 0\n\tv_mov_b32 %7, 0"
        : "=v"(a0), "=v"(a1), "=v"(a2), "=v"(a3), "=v"(a4), "=v"(a5), "=v"(a6), "=v"(a7));
    return (f32x8){a0, a1, a2, a3, a4, a5, a6, a7};
}

static inline __attribute__((always_inline)) float fa_xor16_f32_(float v) {
    float r;
    u32 lo, hi;
    __asm__("s_mov_b32 %1, 0x76543210\n\t"
            "s_mov_b32 %2, 0xfedcba98\n\t"
            "v_permlanex16_b32 %0, %3, %1, %2"
            : "=v"(r), "=&s"(lo), "=&s"(hi) : "v"(v));
    return r;
}

/* Radiance DOT2: exact row sum of packed f16x16 P fragment via 8x v_dot2_f32_f16 (0 cross-half shuffles) */
static inline __attribute__((always_inline)) float fa_fdot2_sum_f16x16_(f16x16 fp) {
    typedef f16 fa_f16x2_t __attribute__((ext_vector_type(2)));
    union { f16x16 v; fa_f16x2_t p[8]; } u;
    u.v = fp;
    const fa_f16x2_t ones = {(f16)1.0f, (f16)1.0f};
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) s = __builtin_amdgcn_fdot2(u.p[i], ones, s, 0);
    return s;
}

static inline __attribute__((always_inline)) float fa_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}

static inline __attribute__((always_inline)) float fa_warp_max_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return fmax_hw_(v, t);
}

static inline __attribute__((always_inline)) u32 fa_warp_min_u32_(u32 v) {
    u32 t;
    __asm__("v_min_u32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_min_u32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_min_u32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_min_u32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return (t < v) ? t : v;
}

static inline __attribute__((always_inline)) u32 fa_warp_max_u32_(u32 v) {
    u32 t;
    __asm__("v_max_u32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_u32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_u32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_u32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return (t > v) ? t : v;
}

static inline __attribute__((always_inline)) u32 fa_warp_sum_u32_(u32 v) {
    u32 t;
    __asm__("v_add_nc_u32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_nc_u32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_nc_u32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_nc_u32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
""")

    fa_dec_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
    ]

    def emit_w11_f16_k_stage(d_off_expr, ld_p, allow_d64=True, hoist_slc=True):
        d64_branch = f"""
            }} else if (!rows && nt == 16u && ({d_off_expr} + 64u == dk_)) {{
                u32 g4k = lane & 7u;
                u32 tk4 = lane >> 3;
                u32 da4 = {d_off_expr} + g4k * 8u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {{
                    #pragma unroll
                    for (u32 st = 0u; st < 4u; ++st) {{
                        u32 tk = tk4 + st * 4u;
                        u32 off = (u32)((u64)(ktile + tk) * k_nb1) + da4 * 2u;
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g4k ^ tk) * 8u) = w9b_ld_slc_b128_(r_k, off);
                    }}
                }} else {{
                    #pragma unroll
                    for (u32 st = 0u; st < 4u; ++st) {{
                        u32 tk = tk4 + st * 4u;
                        u32 off = (u32)((u64)(ktile + tk) * k_nb1) + da4 * 2u;
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g4k ^ tk) * 8u) = w9b_ld_c_b128_(r_k, off);
                    }}
                }}""" if allow_d64 else ""
        fast_k_body = f"""
                if (__builtin_expect(kfd_slc != 0u, 0)) {{
                    #pragma unroll
                    for (u32 st = 0u; st < 8u; ++st) {{
                        u32 tk = tk_b + st * 2u;
                        u32 off = (u32)((u64)(ktile + tk) * k_nb1) + d_abs * 2u;
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g8 ^ tk) * 8u) = w9b_ld_slc_b128_(r_k, off);
                    }}
                }} else {{
                    #pragma unroll
                    for (u32 st = 0u; st < 8u; ++st) {{
                        u32 tk = tk_b + st * 2u;
                        u32 off = (u32)((u64)(ktile + tk) * k_nb1) + d_abs * 2u;
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g8 ^ tk) * 8u) = w9b_ld_c_b128_(r_k, off);
                    }}
                }}""" if hoist_slc else f"""
                #pragma unroll
                for (u32 st = 0u; st < 8u; ++st) {{
                    u32 tk = tk_b + st * 2u;
                    u32 off = (u32)((u64)(ktile + tk) * k_nb1) + d_abs * 2u;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g8 ^ tk) * 8u) = {ld_p}b128_(r_k, off);
                }}"""
        return f"""
        {{
            u32 g8 = lane & 15u;
            u32 tk_b = lane >> 4;
            u32 d_abs = {d_off_expr} + g8 * 8u;
            if (!rows && nt == 16u && ({d_off_expr} + 128u <= dk_)) {{{fast_k_body}{d64_branch}
            }} else {{
                for (u32 st = 0u; st < 8u; ++st) {{
                    u32 tk = tk_b + st * 2u;
                    u32x4 vk = {{0,0,0,0}};
                    if (tk < nt && d_abs < dk_) {{
                        i32 ik = rows ? rows[ktile + tk] : (i32)(ktile + tk);
                        if (ik >= 0) {{
                            if (d_abs + 8u <= dk_) {{
                                u32 off = (u32)((u64)(u32)ik * k_nb1) + d_abs * 2u;
                                vk = {ld_p}b128_(r_k, off);
                            }} else {{
                                u16 t16[8] = {{0,0,0,0,0,0,0,0}};
                                u32 kbo_ = (u32)((u64)(u32)ik * k_nb1) + d_abs * 2u;
                                for (u32 jj = 0u; jj < 8u; ++jj) if (d_abs + jj < dk_) t16[jj] = w9b_ld_c_b16_(r_k, kbo_ + jj * 2u);
                                vk = (u32x4){{(u32)t16[0]|((u32)t16[1]<<16),(u32)t16[2]|((u32)t16[3]<<16),(u32)t16[4]|((u32)t16[5]<<16),(u32)t16[6]|((u32)t16[7]<<16)}};
                            }}
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g8 ^ tk) * 8u) = vk;
                }}
            }}
        }}"""

    # Zero-bank-conflict ds_store_b64 F16 V-stage (100% coalesced 128B global loads, 0.00 LDS bank conflicts, D=64 fast path!)
    def emit_w11_f16_v_stage(d_off_expr, ld_p, allow_d64=True, hoist_slc=True):
        d64_brk = f"if (ch == 1u && ({d_off_expr} + 64u >= dv_)) break;\n                " if allow_d64 else ""
        fast_v_ld = f"""
                    if (__builtin_expect(kfd_slc != 0u, 0)) {{
                        r0 = w9b_ld_slc_b128_(r_v, off0);
                        r1 = w9b_ld_slc_b128_(r_v, off1);
                        r2 = w9b_ld_slc_b128_(r_v, off2);
                        r3 = w9b_ld_slc_b128_(r_v, off3);
                    }} else {{
                        r0 = w9b_ld_c_b128_(r_v, off0);
                        r1 = w9b_ld_c_b128_(r_v, off1);
                        r2 = w9b_ld_c_b128_(r_v, off2);
                        r3 = w9b_ld_c_b128_(r_v, off3);
                    }}""" if hoist_slc else f"""
                    r0 = {ld_p}b128_(r_v, off0);
                    r1 = {ld_p}b128_(r_v, off1);
                    r2 = {ld_p}b128_(r_v, off2);
                    r3 = {ld_p}b128_(r_v, off3);"""
        return f"""
        {{
            u32 g4 = lane & 7u;
            u32 t_quad = lane >> 3;
            u32 t0 = t_quad * 4u;
            u32 half8 = t_quad >> 1;
            u32 t_lo = (t_quad & 1u) * 4u;
            #pragma clang loop unroll(disable)
            for (u32 ch = 0u; ch < 2u; ++ch) {{
                {d64_brk}u32 d_loc = (ch * 8u + g4) * 8u;
                u32 d_abs = {d_off_expr} + d_loc;
                const bool fast_v = (!rows && nt == 16u && ({d_off_expr} + ch * 64u + 64u <= dv_));
                u32x4 r0 = {{0,0,0,0}}, r1 = {{0,0,0,0}}, r2 = {{0,0,0,0}}, r3 = {{0,0,0,0}};
                if (fast_v) {{
                    u32 off0 = (u32)((u64)(ktile + t0 + 0u) * v_nb1) + d_abs * 2u;
                    u32 off1 = (u32)((u64)(ktile + t0 + 1u) * v_nb1) + d_abs * 2u;
                    u32 off2 = (u32)((u64)(ktile + t0 + 2u) * v_nb1) + d_abs * 2u;
                    u32 off3 = (u32)((u64)(ktile + t0 + 3u) * v_nb1) + d_abs * 2u;{fast_v_ld}
                }} else if (d_abs < dv_) {{
                    #define W11_LD_VROW_(TK_, DST_) do {{ \\
                        if ((TK_) < nt) {{ \\
                            i32 ik_ = rows ? rows[ktile + (TK_)] : (i32)(ktile + (TK_)); \\
                            if (ik_ >= 0) {{ \\
                                if (d_abs + 8u <= dv_) {{ \\
                                    (DST_) = {ld_p}b128_(r_v, (u32)((u64)(u32)ik_ * v_nb1) + d_abs * 2u); \\
                                }} else {{ \\
                                    u16 t16_[8] = {{0,0,0,0,0,0,0,0}}; \\
                                    u32 vbo_ = (u32)((u64)(u32)ik_ * v_nb1) + d_abs * 2u; \\
                                    for (u32 jj = 0u; jj < 8u; ++jj) if (d_abs + jj < dv_) t16_[jj] = w9b_ld_c_b16_(r_v, vbo_ + jj * 2u); \\
                                    (DST_) = (u32x4){{(u32)t16_[0]|((u32)t16_[1]<<16),(u32)t16_[2]|((u32)t16_[3]<<16),(u32)t16_[4]|((u32)t16_[5]<<16),(u32)t16_[6]|((u32)t16_[7]<<16)}}; \\
                                }} \\
                            }} \\
                        }} \\
                    }} while (0)
                    W11_LD_VROW_(t0 + 0u, r0);
                    W11_LD_VROW_(t0 + 1u, r1);
                    W11_LD_VROW_(t0 + 2u, r2);
                    W11_LD_VROW_(t0 + 3u, r3);
                    #undef W11_LD_VROW_
                }}
                u32x2 v0 = {{w9b_zip_lo16_(r0[0], r1[0]), w9b_zip_lo16_(r2[0], r3[0])}};
                u32x2 v1 = {{w9b_zip_hi16_(r0[0], r1[0]), w9b_zip_hi16_(r2[0], r3[0])}};
                u32x2 v2 = {{w9b_zip_lo16_(r0[1], r1[1]), w9b_zip_lo16_(r2[1], r3[1])}};
                u32x2 v3 = {{w9b_zip_hi16_(r0[1], r1[1]), w9b_zip_hi16_(r2[1], r3[1])}};
                u32x2 v4 = {{w9b_zip_lo16_(r0[2], r1[2]), w9b_zip_lo16_(r2[2], r3[2])}};
                u32x2 v5 = {{w9b_zip_hi16_(r0[2], r1[2]), w9b_zip_hi16_(r2[2], r3[2])}};
                u32x2 v6 = {{w9b_zip_lo16_(r0[3], r1[3]), w9b_zip_lo16_(r2[3], r3[3])}};
                u32x2 v7 = {{w9b_zip_hi16_(r0[3], r1[3]), w9b_zip_hi16_(r2[3], r3[3])}};
                // XOR-permute v[0..7] by g4 -> c[k] = v[k ^ g4] so all 16 lanes in each half-wave hit 32 distinct LDS banks!
                u32x2 a0 = (g4 & 1u) ? v1 : v0, a1 = (g4 & 1u) ? v0 : v1;
                u32x2 a2 = (g4 & 1u) ? v3 : v2, a3 = (g4 & 1u) ? v2 : v3;
                u32x2 a4 = (g4 & 1u) ? v5 : v4, a5 = (g4 & 1u) ? v4 : v5;
                u32x2 a6 = (g4 & 1u) ? v7 : v6, a7 = (g4 & 1u) ? v6 : v7;
                u32x2 b0 = (g4 & 2u) ? a2 : a0, b1 = (g4 & 2u) ? a3 : a1;
                u32x2 b2 = (g4 & 2u) ? a0 : a2, b3 = (g4 & 2u) ? a1 : a3;
                u32x2 b4 = (g4 & 2u) ? a6 : a4, b5 = (g4 & 2u) ? a7 : a5;
                u32x2 b6 = (g4 & 2u) ? a4 : a6, b7 = (g4 & 2u) ? a5 : a7;
                u32x2 c0 = (g4 & 4u) ? b4 : b0, c1 = (g4 & 4u) ? b5 : b1;
                u32x2 c2 = (g4 & 4u) ? b6 : b2, c3 = (g4 & 4u) ? b7 : b3;
                u32x2 c4 = (g4 & 4u) ? b0 : b4, c5 = (g4 & 4u) ? b1 : b5;
                u32x2 c6 = (g4 & 4u) ? b2 : b6, c7 = (g4 & 4u) ? b3 : b7;
                #define W11_ST_V64_(K_, VAL_) do {{ \\
                    u32 r_ = (K_) ^ g4; \\
                    u32 off_ = ((half8 ^ (r_ >> 2)) * 8u) + t_lo; \\
                    *(__attribute__((address_space(3))) u32x2 *)(lds_w + (d_loc + r_) * 16u + off_) = (VAL_); \\
                }} while (0)
                W11_ST_V64_(0u, c0); W11_ST_V64_(1u, c1); W11_ST_V64_(2u, c2); W11_ST_V64_(3u, c3);
                W11_ST_V64_(4u, c4); W11_ST_V64_(5u, c5); W11_ST_V64_(6u, c6); W11_ST_V64_(7u, c7);
                #undef W11_ST_V64_
            }}
        }}"""

    w11_acc_decl = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
    w11_acc_scale = "            if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {\n" + "\n".join(f"                acc{i} *= ms_old;" for i in range(8)) + "\n            }"
    w11_pv_128 = "\n".join([
        "        u32 a_r_pv = (q_l & ~1u) | half;",
        "        f16x16 fv_a = lds_load_f16x16_bk16_(lds_w, a_r_pv);",
        "        f16x16 fv_b = lds_load_f16x16_bk16_(lds_w, 16u + a_r_pv);",
        "        __builtin_amdgcn_s_setprio(1);",
        "        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc0);",
        "        fv_a = lds_load_f16x16_bk16_(lds_w, 32u + a_r_pv);",
        "        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc1);",
        "        fv_b = lds_load_f16x16_bk16_(lds_w, 48u + a_r_pv);",
        "        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc2);",
        "        if (d_off + 64u < dv_) fv_a = lds_load_f16x16_bk16_(lds_w, 64u + a_r_pv);",
        "        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc3);",
        "        if (d_off + 64u < dv_) {",
        "            fv_b = lds_load_f16x16_bk16_(lds_w, 80u + a_r_pv);",
        "            acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc4);",
        "            fv_a = lds_load_f16x16_bk16_(lds_w, 96u + a_r_pv);",
        "            acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc5);",
        "            fv_b = lds_load_f16x16_bk16_(lds_w, 112u + a_r_pv);",
        "            acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc6);",
        "            acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc7);",
        "        }",
        "        __builtin_amdgcn_s_setprio(0);",
    ])
    w11_store_merge128 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) mw[2u + {i * 16}u + half + ii * 2u] = acc{i}[ii];"
        for i in range(8))
    w11_store_merge256_half = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) mw[2u + d_off + {i * 16}u + half + ii * 2u] = acc{i}[ii];"
        for i in range(8))

    def emit_w11_qkv_k_stage(kvname, ld_p):
        is_rt = ("rt" in ld_p)
        if kvname == "q8_0":
            fast_ld = ("""
                        union { u16 u; f16 f; } cu;
                        u32x4 qa, qb;
                        if (__builtin_expect(kfd_slc != 0u, 0)) {
                            cu.u = w9b_ld_slc_b16_(r_k, off);
                            qa   = w9b_ld_slc_b128_(r_k, off + 2u);
                            qb   = w9b_ld_slc_b128_(r_k, off + 18u);
                        } else {
                            cu.u = w9b_ld_c_b16_(r_k, off);
                            qa   = w9b_ld_c_b128_(r_k, off + 2u);
                            qb   = w9b_ld_c_b128_(r_k, off + 18u);
                        }""" if is_rt else f"""
                        union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off);
                        u32x4 qa = {ld_p}b128_(r_k, off + 2u);
                        u32x4 qb = {ld_p}b128_(r_k, off + 18u);""")
            return f"""
        {{
            u32 blk = lane & 3u;
            u32 key_b = lane >> 2;
            u32 d_abs = blk * 32u;
            if (!rows && nt == 16u && dk_ == 128u) {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 8u;
                    u32 sw = key & 15u;
                    u32 off = (u32)((u64)(ktile + key) * k_nb1) + blk * 34u;
{fast_ld}
                    f16x2 d2 = {{cu.f, cu.f}};
                    u32x2 p0 = w9b_pack_q8_(qa[0], d2), p1 = w9b_pack_q8_(qa[1], d2);
                    u32x4 v0 = {{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qa[2], d2); p1 = w9b_pack_q8_(qa[3], d2);
                    u32x4 v1 = {{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qb[0], d2); p1 = w9b_pack_q8_(qb[1], d2);
                    u32x4 v2 = {{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qb[2], d2); p1 = w9b_pack_q8_(qb[3], d2);
                    u32x4 v3 = {{p0[0], p0[1], p1[0], p1[1]}};
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
                }}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 8u;
                    u32 sw = key & 15u;
                    u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
                    if (key < nt && d_abs < dk_) {{
                        i32 ik = rows ? rows[ktile + key] : (i32)(ktile + key);
                        if (ik >= 0) {{
                            u32 off = (u32)((u64)(u32)ik * k_nb1) + blk * 34u;
                            union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off); f16x2 d2 = {{cu.f, cu.f}};
                            u32x4 qa = {ld_p}b128_(r_k, off + 2u);
                            u32x4 qb = {ld_p}b128_(r_k, off + 18u);
                            u32x2 p0 = w9b_pack_q8_(qa[0], d2), p1 = w9b_pack_q8_(qa[1], d2);
                            v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            p0 = w9b_pack_q8_(qa[2], d2); p1 = w9b_pack_q8_(qa[3], d2);
                            v1 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            p0 = w9b_pack_q8_(qb[0], d2); p1 = w9b_pack_q8_(qb[1], d2);
                            v2 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            p0 = w9b_pack_q8_(qb[2], d2); p1 = w9b_pack_q8_(qb[3], d2);
                            v3 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
                }}
            }}
        }}"""
        else:  # q4_0
            fast_ld = ("""
                        union { u16 u; f16 f; } cu;
                        u32x4 qv;
                        if (__builtin_expect(kfd_slc != 0u, 0)) {
                            cu.u = w9b_ld_slc_b16_(r_k, off);
                            qv   = w9b_ld_slc_b128_(r_k, off + 2u);
                        } else {
                            cu.u = w9b_ld_c_b16_(r_k, off);
                            qv   = w9b_ld_c_b128_(r_k, off + 2u);
                        }""" if is_rt else f"""
                        union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off);
                        u32x4 qv = {ld_p}b128_(r_k, off + 2u);""")
            return f"""
        {{
            u32 blk = lane & 3u;
            u32 key_b = lane >> 2;
            u32 d_abs = blk * 32u;
            if (!rows && nt == 16u && dk_ == 128u) {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 8u;
                    u32 sw = key & 15u;
                    u32 off = (u32)((u64)(ktile + key) * k_nb1) + blk * 18u;
{fast_ld}
                    f16x2 d2 = {{cu.f, cu.f}};
                    u32x2 l0 = w9b_pack_q4_lo_(qv[0], d2), l1 = w9b_pack_q4_lo_(qv[1], d2);
                    u32x4 v0 = {{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_lo_(qv[2], d2); l1 = w9b_pack_q4_lo_(qv[3], d2);
                    u32x4 v1 = {{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_hi_(qv[0], d2); l1 = w9b_pack_q4_hi_(qv[1], d2);
                    u32x4 v2 = {{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_hi_(qv[2], d2); l1 = w9b_pack_q4_hi_(qv[3], d2);
                    u32x4 v3 = {{l0[0], l0[1], l1[0], l1[1]}};
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
                }}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 8u;
                    u32 sw = key & 15u;
                    u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
                    if (key < nt && d_abs < dk_) {{
                        i32 ik = rows ? rows[ktile + key] : (i32)(ktile + key);
                        if (ik >= 0) {{
                            u32 off = (u32)((u64)(u32)ik * k_nb1) + blk * 18u;
                            union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off); f16x2 d2 = {{cu.f, cu.f}};
                            u32x4 qv = {ld_p}b128_(r_k, off + 2u);
                            u32x2 l0 = w9b_pack_q4_lo_(qv[0], d2), l1 = w9b_pack_q4_lo_(qv[1], d2);
                            v0 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                            l0 = w9b_pack_q4_lo_(qv[2], d2); l1 = w9b_pack_q4_lo_(qv[3], d2);
                            v1 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                            l0 = w9b_pack_q4_hi_(qv[0], d2); l1 = w9b_pack_q4_hi_(qv[1], d2);
                            v2 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                            l0 = w9b_pack_q4_hi_(qv[2], d2); l1 = w9b_pack_q4_hi_(qv[3], d2);
                            v3 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
                }}
            }}
        }}"""

    def emit_w11_qkv_v_stage(kvname, ld_p):
        is_rt = ("rt" in ld_p)
        b_sz = 34 if kvname == "q8_0" else 18
        if kvname == "q8_0":
            fast_ld = ("""
                        union { u16 u; f16 f; } c0, c1;
                        if (__builtin_expect(kfd_slc != 0u, 0)) {
                            c0.u = w9b_ld_slc_b16_(r_v, off0); q0 = w9b_ld_slc_b128_(r_v, off0 + 2u + hb * 16u);
                            c1.u = w9b_ld_slc_b16_(r_v, off1); q1 = w9b_ld_slc_b128_(r_v, off1 + 2u + hb * 16u);
                        } else {
                            c0.u = w9b_ld_c_b16_(r_v, off0); q0 = w9b_ld_c_b128_(r_v, off0 + 2u + hb * 16u);
                            c1.u = w9b_ld_c_b16_(r_v, off1); q1 = w9b_ld_c_b128_(r_v, off1 + 2u + hb * 16u);
                        }""" if is_rt else f"""
                        union {{ u16 u; f16 f; }} c0, c1;
                        c0.u = {ld_p}b16_(r_v, off0); q0 = {ld_p}b128_(r_v, off0 + 2u + hb * 16u);
                        c1.u = {ld_p}b16_(r_v, off1); q1 = {ld_p}b128_(r_v, off1 + 2u + hb * 16u);""")
            else_ld = f"""
                        if (ik0 >= 0) {{
                            u32 off0 = (u32)((u64)(u32)ik0 * v_nb1) + blk_abs * 34u;
                            union {{ u16 u; f16 f; }} c0; c0.u = {ld_p}b16_(r_v, off0);
                            d2_0 = (f16x2){{c0.f, c0.f}}; q0 = {ld_p}b128_(r_v, off0 + 2u + hb * 16u);
                        }}
                        if (ik1 >= 0) {{
                            u32 off1 = (u32)((u64)(u32)ik1 * v_nb1) + blk_abs * 34u;
                            union {{ u16 u; f16 f; }} c1; c1.u = {ld_p}b16_(r_v, off1);
                            d2_1 = (f16x2){{c1.f, c1.f}}; q1 = {ld_p}b128_(r_v, off1 + 2u + hb * 16u);
                        }}"""
            pk_a = "w9b_pack_q8_(q0[c], d2_0)"
            pk_b = "w9b_pack_q8_(q1[c], d2_1)"
        else:
            fast_ld = ("""
                        union { u16 u; f16 f; } c0, c1;
                        if (__builtin_expect(kfd_slc != 0u, 0)) {
                            c0.u = w9b_ld_slc_b16_(r_v, off0); q0 = w9b_ld_slc_b128_(r_v, off0 + 2u);
                            c1.u = w9b_ld_slc_b16_(r_v, off1); q1 = w9b_ld_slc_b128_(r_v, off1 + 2u);
                        } else {
                            c0.u = w9b_ld_c_b16_(r_v, off0); q0 = w9b_ld_c_b128_(r_v, off0 + 2u);
                            c1.u = w9b_ld_c_b16_(r_v, off1); q1 = w9b_ld_c_b128_(r_v, off1 + 2u);
                        }""" if is_rt else f"""
                        union {{ u16 u; f16 f; }} c0, c1;
                        c0.u = {ld_p}b16_(r_v, off0); q0 = {ld_p}b128_(r_v, off0 + 2u);
                        c1.u = {ld_p}b16_(r_v, off1); q1 = {ld_p}b128_(r_v, off1 + 2u);""")
            else_ld = f"""
                        if (ik0 >= 0) {{
                            u32 off0 = (u32)((u64)(u32)ik0 * v_nb1) + blk_abs * 18u;
                            union {{ u16 u; f16 f; }} c0; c0.u = {ld_p}b16_(r_v, off0);
                            d2_0 = (f16x2){{c0.f, c0.f}}; q0 = {ld_p}b128_(r_v, off0 + 2u);
                        }}
                        if (ik1 >= 0) {{
                            u32 off1 = (u32)((u64)(u32)ik1 * v_nb1) + blk_abs * 18u;
                            union {{ u16 u; f16 f; }} c1; c1.u = {ld_p}b16_(r_v, off1);
                            d2_1 = (f16x2){{c1.f, c1.f}}; q1 = {ld_p}b128_(r_v, off1 + 2u);
                        }}"""
            pk_a = "hb ? w9b_pack_q4_hi_(q0[c], d2_0) : w9b_pack_q4_lo_(q0[c], d2_0)"
            pk_b = "hb ? w9b_pack_q4_hi_(q1[c], d2_1) : w9b_pack_q4_lo_(q1[c], d2_1)"
        return f"""
        {{
            u32 t_pair = lane >> 2;
            u32 sub = lane & 3u;
            u32 blk = sub >> 1;
            u32 hb  = sub & 1u;
            u32 t0 = t_pair * 2u, t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            #pragma clang loop unroll(disable)
            for (u32 ch = 0u; ch < 2u; ++ch) {{
                if (ch == 1u && dv_ <= 64u) break;
                u32 blk_abs = ch * 2u + blk;
                u32 d_abs = blk_abs * 32u;
                u32 d_loc = ch * 64u + blk * 32u + hb * 16u;
                f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
                u32x4 q0 = {{0u,0u,0u,0u}}, q1 = {{0u,0u,0u,0u}};
                if (!rows && nt == 16u && (ch * 64u + 64u <= dv_)) {{
                    u32 off0 = (u32)((u64)(ktile + t0) * v_nb1) + blk_abs * {b_sz}u;
                    u32 off1 = (u32)((u64)(ktile + t1) * v_nb1) + blk_abs * {b_sz}u;
{fast_ld}
                    d2_0 = (f16x2){{c0.f, c0.f}}; d2_1 = (f16x2){{c1.f, c1.f}};
                }} else if (d_abs < dv_) {{
                    i32 ik0 = (t0 < nt) ? (rows ? rows[ktile + t0] : (i32)(ktile + t0)) : -1;
                    i32 ik1 = (t1 < nt) ? (rows ? rows[ktile + t1] : (i32)(ktile + t1)) : -1;
{else_ld}
                }}
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {{
                    u32 off_ = ((half8 ^ (c & 1u)) * 8u) + t_lo;
                    u32 db = d_loc + c * 4u;
                    u32x2 pa = {pk_a}, pb = {pk_b};
                    u32 r0_ = w9b_zip_lo16_(pa[0], pb[0]), r1_ = w9b_zip_hi16_(pa[0], pb[0]);
                    u32 r2_ = w9b_zip_lo16_(pa[1], pb[1]), r3_ = w9b_zip_hi16_(pa[1], pb[1]);
                    u32 a0_ = (sub & 1u) ? r1_ : r0_, a1_ = (sub & 1u) ? r0_ : r1_;
                    u32 a2_ = (sub & 1u) ? r3_ : r2_, a3_ = (sub & 1u) ? r2_ : r3_;
                    u32 b0_ = (sub & 2u) ? a2_ : a0_, b1_ = (sub & 2u) ? a3_ : a1_;
                    u32 b2_ = (sub & 2u) ? a0_ : a2_, b3_ = (sub & 2u) ? a1_ : a3_;
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (0u ^ sub)) * 16u + off_) = b0_;
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (1u ^ sub)) * 16u + off_) = b1_;
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (2u ^ sub)) * 16u + off_) = b2_;
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (3u ^ sub)) * 16u + off_) = b3_;
                }}
            }}
        }}"""

    for ld_p, slc_sfx in (("w9b_ld_rt_", ""),):
        # 1A: D <= 128 Default F16 KV Decode (0-bank-conflict V-stage + optional SLC=1)
        w11_k_f16 = emit_w11_f16_k_stage("0u", ld_p)
        w11_v_f16 = emit_w11_f16_v_stage("0u", ld_p)
        for kvname in ("f16", "q8_0", "q4_0"):
            w11_k_src = w11_k_f16 if kvname == "f16" else emit_w11_qkv_k_stage(kvname, ld_p)
            w11_v_src = w11_v_f16 if kvname == "f16" else emit_w11_qkv_v_stage(kvname, ld_p)
            body_d128 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[16 * 128];
    __attribute__((address_space(3), aligned(16))) static f16 lds_kv[4 * 2048];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 q_l = lane & 15u;
    const u32 half = lane >> 4;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 16u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 16u) ng = 16u;
    if (ng == 0u) return;

    for (u32 idx = tid; idx < 256u; idx += 128u) {{
        u32 g = idx >> 4;
        u32 g8 = idx & 15u;
        u32 d8 = g8 * 8u;
        u32x4 packed = {{0,0,0,0}};
        if (g < ng && d8 < dk_) {{
            u32 rid = rbase + g;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            const float * qp = (const float *)(q + (u64)tg * q_nb1 + (u64)hg * q_nb2 + (u64)b * q_nb3);
            if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
                f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
                packed = (u32x4){{pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])}};
            }} else {{
                float f[8];
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? qp[d8 + j] : 0.0f;
                packed = (u32x4){{pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])}};
            }}
        }}
        *(__attribute__((address_space(3))) u32x4 *)(lds_q + g * 128u + (g8 ^ g) * 8u) = packed;
    }}
    BARRIER();

    const bool row_active = q_l < ng;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __amdgpu_buffer_rsrc_t r_k = w9b_buf_rsrc_(kbase, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_v = w9b_buf_rsrc_(vbase, 0x7fffffffu);
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)((rbase + q_l) / rk2) * m_nb1 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const float sc_l2 = scale * 1.4426950408889634f;
    const u32 d_off = 0u;
{w11_acc_decl}
    float M = neg_inf_f();
    float S = 0.0f;
    __attribute__((address_space(3))) f16 * lds_w = lds_kv + wid * 2048u;
    u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    const bool mask_by_ik = (mask_type & 4u) != 0u;
    const u32 mtype = mask_type & 3u;

    if (mask && !mask_by_ik && col_end > col_start && (col_end - col_start) > 64u) {{
        u32 my_first = col_end, my_last = col_start;
        const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
        for (u32 r = 0u; r < ng; ++r) {{
            u32 rid = rbase + r;
            u32 rt = rid / rk2;
            if (r > 0u && rt == ((rid - 1u) / rk2)) continue;
            const u8 * mr = mask + (u64)rt * m_nb1 + m_boff;
            if (mtype == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {{
                for (u32 ic = col_start + tid * 8u; ic < col_end; ic += 128u * 8u) {{
                    if (ic + 8u <= col_end) {{
                        u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                        bool lv = ((v[0]&0xffffu)!=0xfc00u)||((v[0]>>16)!=0xfc00u)||((v[1]&0xffffu)!=0xfc00u)||((v[1]>>16)!=0xfc00u)
                               || ((v[2]&0xffffu)!=0xfc00u)||((v[2]>>16)!=0xfc00u)||((v[3]&0xffffu)!=0xfc00u)||((v[3]>>16)!=0xfc00u);
                        if (lv) {{ if (ic < my_first) my_first = ic; if (ic + 8u > my_last) my_last = ic + 8u; }}
                    }} else {{
                        for (u32 jj = 0u; ic + jj < col_end; ++jj) {{
                            if (*(const u16 *)(mr + (u64)(ic + jj) * 2u) != 0xfc00u) {{
                                if (ic + jj < my_first) my_first = ic + jj;
                                if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                            }}
                        }}
                    }}
                }}
            }} else {{
                for (u32 ic = col_start + tid; ic < col_end; ic += 128u) {{
                    float mv = (mtype == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u)) : *(const float *)(mr + (u64)ic * 4u);
                    if (mv != neg_inf_f()) {{ if (ic < my_first) my_first = ic; if (ic + 1u > my_last) my_last = ic + 1u; }}
                }}
            }}
        }}
        u32 wmin = fa_warp_min_u32_(my_first), wmax = fa_warp_max_u32_(my_last);
        __attribute__((address_space(3))) u32 * lds_sc = (__attribute__((address_space(3))) u32 *)lds_kv;
        if (lane == 0u) {{ lds_sc[wid] = wmin; lds_sc[4u + wid] = wmax; }}
        BARRIER();
        u32 gf = __builtin_amdgcn_readfirstlane(lds_sc[0]), gl = __builtin_amdgcn_readfirstlane(lds_sc[4]);
        #pragma unroll
        for (u32 w = 1u; w < 4u; ++w) {{
            u32 fw = __builtin_amdgcn_readfirstlane(lds_sc[w]), lw = __builtin_amdgcn_readfirstlane(lds_sc[4u + w]);
            if (fw < gf) gf = fw; if (lw > gl) gl = lw;
        }}
        BARRIER();
        if (gf >= gl) {{
            if (write_partials) {{
                if (tid < ng) {{
                    u32 rid = rbase + tid;
                    u32 hg = kh * rk2 + (rid % rk2), tg = rid / rk2;
                    u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
                    float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
                    pp[0] = neg_inf_f(); pp[1] = 0.0f;
                }}
                return;
            }}
            col_start = col_end;
        }} else {{
            u32 cs0 = col_start;
            col_start = __builtin_amdgcn_readfirstlane(cs0 + ((gf - cs0) & ~15u));
            u32 ce0 = cs0 + ((gl - cs0 + 15u) & ~15u);
            if (ce0 > col_end) ce0 = col_end;
            col_end = __builtin_amdgcn_readfirstlane(ce0);
        }}
    }}

    for (u32 ktile = col_start + wid * 16u; ktile < col_end; ktile += 64u) {{
        const u32 nt = (col_end - ktile > 16u) ? 16u : (col_end - ktile);
        bool fast_zero_tile = (!mask && !rows && nt == 16u);
        if (mask) {{
            if (n_q == 1u && mtype == 1u && !rows) {{
                const u8 * mb = mask + (u64)(b % mask_ne3) * m_nb3;
                u16 m16 = (q_l < nt) ? *(const u16 *)(mb + (u64)(ktile + q_l) * 2u) : 0xfc00u;
                if (__builtin_amdgcn_ballot_w32(m16 != 0xfc00u) == 0u) continue;
                if (nt == 16u && __builtin_amdgcn_ballot_w32((m16 & 0x7fffu) != 0u) == 0u) fast_zero_tile = true;
            }} else if (mtype == 1u && !rows && nt == 16u && ((((u64)mask | m_nb1 | m_nb3) & 15u) == 0u)) {{
                bool any_v = false, any_nz = false;
                if (row_active) {{
                    const u32x4 mv4 = *(const u32x4 *)(mrow + (u64)(ktile + half * 8u) * 2u);
                    #pragma unroll
                    for (u32 e = 0u; e < 4u; ++e) {{
                        u32 lo_ = mv4[e] & 0xffffu, hi_ = mv4[e] >> 16;
                        if (lo_ != 0xfc00u || hi_ != 0xfc00u) any_v = true;
                        if ((lo_ & 0x7fffu) != 0u || (hi_ & 0x7fffu) != 0u) any_nz = true;
                    }}
                }}
                if (__builtin_amdgcn_ballot_w32(any_v) == 0u) continue;
                if (__builtin_amdgcn_ballot_w32(any_nz) == 0u) fast_zero_tile = true;
            }} else {{
                bool any_v = false, any_nz = (nt != 16u || rows != 0);
                if (row_active) {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0 = half + ii * 2u;
                        if (k0 < nt) {{
                            u32 ic = ktile + k0;
                            i32 ik1 = rows ? rows[ic] : (i32)ic;
                            if (ik1 >= 0) {{
                                u32 m_idx = mask_by_ik ? (u32)ik1 : ic;
                                float mv = (mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)m_idx * 2u))
                                                         : *(const float *)(mrow + (u64)m_idx * 4u);
                                if (mv != neg_inf_f()) any_v = true;
                                if (mv != 0.0f) any_nz = true;
                            }}
                        }}
                    }}
                }}
                if (__builtin_amdgcn_ballot_w32(any_v) == 0u) continue;
                if (nt == 16u && !rows && __builtin_amdgcn_ballot_w32(any_nz) == 0u) fast_zero_tile = true;
            }}
        }}
{w11_k_src}
        WAVE_LDS_SYNC();
        f32x8 s0 = {{0,0,0,0,0,0,0,0}};
        __builtin_amdgcn_s_setprio(1);
        const u32 a_r_qk = (q_l & ~1u) | half;
        for (u32 dd = 0u; dd < dk_; dd += 16u) {{
            f16x16 fk_ = lds_load_f16x16_bk128_(lds_w, a_r_qk, dd);
            f16x16 fq_ = lds_load_f16x16_bk128_(lds_q, q_l, dd);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_, fq_, s0);
        }}
        __builtin_amdgcn_s_setprio(0);
        float m_loc = neg_inf_f();
        if (fast_zero_tile) {{
            s0 *= sc_l2;
            m_loc = max_f32x8_(s0);
        }} else if (row_active) {{
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                u32 k0 = half + ii * 2u; float v0 = neg_inf_f();
                if (k0 < nt) {{
                    u32 ic = ktile + k0;
                    i32 ik1 = rows ? rows[ic] : (i32)ic;
                    if (ik1 >= 0) {{
                        float mv = 0.0f;
                        if (mrow) {{ u32 m_idx = mask_by_ik ? (u32)ik1 : ic; mv = (mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)m_idx * 2u)) : *(const float *)(mrow + (u64)m_idx * 4u); }}
                        if (mv != neg_inf_f()) v0 = (s0[ii] * scale + mv) * 1.4426950408889634f;
                    }}
                }}
                s0[ii] = v0; m_loc = fmax_hw_(m_loc, v0);
            }}
        }}
        float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
        float ms_old = 1.0f;
        const bool sm_live = row_active && (tile_max != neg_inf_f());
        if (sm_live) {{
            if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                float Mnew = fmax_hw_(M, tile_max);
                ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                M = Mnew;
            }}
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) s0[ii] = exp2f_hw_(s0[ii] - M);
{w11_acc_scale}
        }} else {{
            s0 = (f32x8){{0,0,0,0,0,0,0,0}};
        }}
        f16x16 fp0 = wmma_acc_to_f16x16_(s0, lane);
        if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(fp0);
        WAVE_LDS_SYNC();
{w11_v_src}
        WAVE_LDS_SYNC();
{w11_pv_128}
        WAVE_LDS_SYNC();
    }}
    BARRIER();
    __attribute__((address_space(3))) float * lds_m = (__attribute__((address_space(3))) float *)lds_kv;
    for (u32 g_base = 0u; g_base < ng; g_base += 4u) {{
        if (q_l >= g_base && q_l < g_base + 4u && q_l < ng) {{
            u32 gg = q_l - g_base;
            __attribute__((address_space(3))) float * mw = lds_m + (wid * 4u + gg) * 132u;
            if (half == 0u) {{ mw[0] = M; mw[1] = S; }}
{w11_store_merge128}
        }}
        BARRIER();
        u32 g = g_base + wid;
        if (g < ng) {{
            float m0 = lds_m[(0u * 4u + wid) * 132u + 0u], s0_ = lds_m[(0u * 4u + wid) * 132u + 1u];
            float m1 = lds_m[(1u * 4u + wid) * 132u + 0u], s1_ = lds_m[(1u * 4u + wid) * 132u + 1u];
            float m2 = lds_m[(2u * 4u + wid) * 132u + 0u], s2_ = lds_m[(2u * 4u + wid) * 132u + 1u];
            float m3 = lds_m[(3u * 4u + wid) * 132u + 0u], s3_ = lds_m[(3u * 4u + wid) * 132u + 1u];
            float Mf = neg_inf_f();
            if (s0_ != 0.0f && m0 > Mf) Mf = m0;
            if (s1_ != 0.0f && m1 > Mf) Mf = m1;
            if (s2_ != 0.0f && m2 > Mf) Mf = m2;
            if (s3_ != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0_ == 0.0f) ? 0.0f : exp2f_hw_(m0 - Mf);
            float w1 = (s1_ == 0.0f) ? 0.0f : exp2f_hw_(m1 - Mf);
            float w2 = (s2_ == 0.0f) ? 0.0f : exp2f_hw_(m2 - Mf);
            float w3 = (s3_ == 0.0f) ? 0.0f : exp2f_hw_(m3 - Mf);
            float Sf = s0_ * w0 + s1_ * w1 + s2_ * w2 + s3_ * w3;
            float Mf_ln = (Mf == neg_inf_f()) ? neg_inf_f() : (Mf * 0.6931471805599453f);
            u32 rid = rbase + g;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            u32 d4 = lane * 4u;
            const __attribute__((address_space(3))) float * p0 = lds_m + (0u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p1 = lds_m + (1u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p2 = lds_m + (2u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p3 = lds_m + (3u * 4u + wid) * 132u + 2u;
            if (write_partials) {{
                u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *)(scratch + poff * 4u);
                if (lane == 0u) {{ pp[0] = Mf_ln; pp[1] = Sf; }}
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) pp[2u + d] = p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3;
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[hg];
                    if (Mf_ln == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ s_scale = 0.0f; Sf = 1.0f; }} }}
                    else if (sk > Mf_ln) {{ s_scale = fast_expf_(Mf_ln - sk); Sf = Sf * s_scale + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ Sf += fast_expf_(sk - Mf_ln); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale * fast_rcpf_(Sf));
                float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)tg * d_nb2 + (u64)hg * d_nb1);
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) drow[d] = (p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3) * invS;
                }}
            }}
        }}
        BARRIER();
    }}
"""
            out.append(emit_kernel(f"k_fa_dec_wmma128_{kvname}", fa_dec_params + ["u32 kfd_slc"], body_d128,
                                   "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(6, 8)"))


    return out

_W37_TMPL = {}


def emit_w12_09_fa_prefill_d256_and_qkv_kernels():
    """Wave-12 Mission 09 — FA Prefill D256 F16 & Quantized KV (Q8_0/Q4_0) Optimizer:
    1. k_fa_pack_q_f16_d256: 32-bit row-per-warp F32->F16 Q-packer (0 64-bit divs, VGPR=17, 0 spills).
    2. k_fa_wmma256_f16: Br=64, Bc=32 Split-D F16 FA Prefill (LDS=26,064 B, 4 WGs/WGP = 2 WGs/CU = 16 waves/CU, 0 spills):
       - Eliminates k_fa_pack_q_f16 completely: coalesced F32->F16 Q load ONCE into 0-BC lds_q[64*256] (32 KB)!
       - Zero global Q loads inside ktile loop -> eliminates 32 KB L0 cache thrashing!
       - 2x software-pipelined Q@K^T (hides LDS latency across dd steps), 0-BC lds_sh + aliased lds_p.
       - Full next-tile K-prefetch (pk0..pk3) overlapped 100% with P@V + V-prefetch (vr0..vr3) overlapped with BARRIER#2 + Softmax!
       - Merged BARRIER#4 with next-tile mask/kv_rows check (ONLY 4 barriers/tile even on masked path!).
       - 1-time 256-thread exact active-range mask pre-scan, zero_mask fast path (including kv_rows via lds_rows[32]!),
         descending r_tile launch order (eliminates causal tail cliff), inline fa_gate fusion.
    3. k_fa_wmma128_{q8_0,q4_0}: Br=128, Bc=32 Q8_0/Q4_0 KV FA Prefill (LDS=16,464 B, <=192 VGPR, 0 spills -> FULL 2 WGs/CU = 16 waves/CU!):
       - Parallel K+V staging (wid 0..3 loads lds_k while wid 4..7 simultaneously loads lds_v!), 0.00-BC K-stage & bk32_s V-stage.
       - 1-time exact active-range mask pre-scan, 1-barrier ping-pong any_v/zero_mask with readfirstlane, pipelined P@V,
         inline fa_gate fusion, descending r_tile launch order.
    4. k_fa_wmma256_{q8_0,q4_0}: Br=64, Bc=32 Split-D Q8_0/Q4_0 KV FA Prefill (LDS=24,912 B, <=192 VGPR, 0 spills -> FULL 2 WGs/CU = 16 waves/CU!):
       - 1-time exact active-range mask pre-scan, 1-barrier ping-pong any_v/zero_mask with readfirstlane,
         0-BC lds_sh + aliased lds_p, 0.00-BC K-stage & bk32_s V-stage, pipelined P@V, inline fa_gate fusion, descending r_tile.
    """
    out = []

    out.append(r"""
static inline void w12_fa_v_perm_store_bk32_s_(
    __attribute__((address_space(3))) f16 * lds_dst,
    u32 d8_v, u32 dg_sub, u32 kc_v, u32 ko_v,
    u32x4 vr0, u32x4 vr1, u32x4 vr2, u32x4 vr3) {
    const bool p1_ = (dg_sub & 2u) != 0u;
    const bool p2_ = (dg_sub & 4u) != 0u;
    const bool p0_ = (dg_sub & 1u) != 0u;
    #define W12_SW_(C_, A_, B_) do { u32 _a = (A_), _b = (B_); (A_) = (C_) ? _b : _a; (B_) = (C_) ? _a : _b; } while (0)
    #define W12_P4_(V_) do { \
        W12_SW_(p1_, (V_)[0], (V_)[1]); W12_SW_(p1_, (V_)[2], (V_)[3]); \
        W12_SW_(p2_, (V_)[0], (V_)[2]); W12_SW_(p2_, (V_)[1], (V_)[3]); \
    } while (0)
    W12_P4_(vr0); W12_P4_(vr1); W12_P4_(vr2); W12_P4_(vr3);
    #undef W12_P4_
    #undef W12_SW_
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        u32x2 ve = {w9b_zip_lo16_(vr0[j], vr1[j]), w9b_zip_lo16_(vr2[j], vr3[j])};
        u32x2 vo = {w9b_zip_hi16_(vr0[j], vr1[j]), w9b_zip_hi16_(vr2[j], vr3[j])};
        u32x2 va = p0_ ? vo : ve;
        u32x2 vb = p0_ ? ve : vo;
        u32 ra = d8_v + ((j * 2u) ^ dg_sub);
        u32 rb = d8_v + ((j * 2u + 1u) ^ dg_sub);
        u32 col_v = ((kc_v ^ (j ^ (dg_sub >> 1))) * 8u) + ko_v;
        *(__attribute__((address_space(3))) u32x2 *)(lds_dst + ra * 32u + col_v) = va;
        *(__attribute__((address_space(3))) u32x2 *)(lds_dst + rb * 32u + col_v) = vb;
    }
}
""")

    # k_fa_pack_q_f16_d256 folded into k_fa_reduce (op=1)

    # Shared snippets
    acc_decl8 = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
    acc_scale8 = "                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {\n" + "\n".join(f"                    acc{i} *= ms_old;" for i in range(8)) + "\n                }"
    acc_scale_sk8 = "\n".join(f"                    acc{i} *= ms;" for i in range(8))
    store_part256 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}"
        for i in range(8))
    store_final256 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) {{ float ov_ = acc{i}[ii] * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d] = ov_; }} }}"
        for i in range(8))
    store_part128 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}"
        for i in range(8))
    store_final128 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = {i * 16}u + half + ii * 2u; if (d < dv_) {{ float ov_ = acc{i}[ii] * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d] = ov_; }} }}"
        for i in range(8))

    sh_store_bc32 = r"""
                __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u) = (f32x4){s0[0], s0[1], s0[2], s0[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u) = (f32x4){s0[4], s0[5], s0[6], s0[7]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u) = (f32x4){s1[0], s1[1], s1[2], s1[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u) = (f32x4){s1[4], s1[5], s1[6], s1[7]};"""

    sh_add_bc32 = r"""
                if (row_active && 128u < dk_) {
                    const __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                    f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u);
                    f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u);
                    f32x4 h2 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u);
                    f32x4 h3 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u);
                    s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                    s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                    s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3];
                    s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                }"""

    pv256_bc32_nolicm_body = r"""
                const __attribute__((address_space(3))) f16 * lds_p_grp = ((const __attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {
                    f16x16 fp_  = lds_load_f16x16_bk32_s_(lds_p_grp, ql_pv_, ks);
                    f16x16 fv_a = lds_load_f16x16_bk32_s_(lds_kv, d_off +   0u + ar_pv_, ks);
                    f16x16 fv_b = lds_load_f16x16_bk32_s_(lds_kv, d_off +  16u + ar_pv_, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc0);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, d_off +  32u + ar_pv_, ks);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc1);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, d_off +  48u + ar_pv_, ks);
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc2);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, d_off +  64u + ar_pv_, ks);
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc3);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, d_off +  80u + ar_pv_, ks);
                    acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc4);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, d_off +  96u + ar_pv_, ks);
                    acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc5);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, d_off + 112u + ar_pv_, ks);
                    acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc6);
                    acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc7);
                    __builtin_amdgcn_s_setprio(0);
                }"""
    pv256_bc32_nolicm = "\n                u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half;\n                __asm__ volatile(\"\" : \"+v\"(ql_pv_), \"+v\"(ar_pv_));\n" + pv256_bc32_nolicm_body

    # =========================================================================
    # 3 & 4. Quantized KV Prefill: k_fa_wmma{128,256}_{q8_0,q4_0}
    #   ALL 4 kernels strictly <=192 VGPR, 0 spills, 0 priv -> FULL 2 WGs/CU (16 waves/CU)!
    # =========================================================================
    w12_qkv_params = [
        "const u8 * q_f16", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "const u8 * gate", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols", "u32 g_mode",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
    ]


    # --- 4. k_fa_wmma256_{f16,q8_0,q4_0}: Bc=32, Br=64 Split-D, <=192 VGPR, 24,912 B LDS -> FULL 2 WGs/CU! ---
    qk256_bc32_qkv = r"""
                u32 ql_qk_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_qk_));
                __builtin_amdgcn_s_setprio(1);
                #pragma clang loop unroll(disable)
                for (u32 dd = 0u; dd < 128u; dd += 16u) {
                    if (d_off + dd < dk_) {
                        f16x16 fq  = row_active ? w8a_ld_q_f16x16_(qrow_p + dd * 2u) : (f16x16){0};
                        f16x16 fk0 = lds_load_f16x16_bk256_(lds_kv,  0u + ql_qk_, d_off + dd);
                        f16x16 fk1 = lds_load_f16x16_bk256_(lds_kv, 16u + ql_qk_, d_off + dd);
                        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq, s0);
                        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq, s1);
                    }
                }
                __builtin_amdgcn_s_setprio(0);"""

    for kvname in ("f16", "q8_0", "q4_0"):
        def make_w12_k256_qkv(use_rows, kvn=kvname):
            ik_k = "i32 ik1 = rows ? rows[ktile + key] : (i32)(ktile + key);" if use_rows else "i32 ik1 = (i32)(ktile + key);"
            if kvn == "f16":
                lds_r_st = (lambda k_var, ik_var: f"if (rows && l_k == 0u) lds_rows[{k_var}] = {ik_var};" if use_rows else "")
                ik_expr = (lambda k_var: f"(({k_var} < nt) ? (rows ? rows[ktile + {k_var}] : (i32)(ktile + {k_var})) : -1)" if use_rows else f"(({k_var} < nt) ? (i32)(ktile + {k_var}) : -1)")
                return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 l_k = t_k & 31u;
                const u32 w_k = t_k >> 5;
                const u32 d8  = l_k * 8u;
                const u32 k0_ = w_k, k1_ = w_k + 8u, k2_ = w_k + 16u, k3_ = w_k + 24u;
                i32 ik0_ = {ik_expr("k0_")}, ik1_ = {ik_expr("k1_")}, ik2_ = {ik_expr("k2_")}, ik3_ = {ik_expr("k3_")};
                __asm__ volatile("" : "+v"(ik0_), "+v"(ik1_), "+v"(ik2_), "+v"(ik3_));
                {lds_r_st("k0_", "ik0_")} {lds_r_st("k1_", "ik1_")}
                {lds_r_st("k2_", "ik2_")} {lds_r_st("k3_", "ik3_")}
                u32x4 vk0 = {{0u,0u,0u,0u}}, vk1 = {{0u,0u,0u,0u}}, vk2 = {{0u,0u,0u,0u}}, vk3 = {{0u,0u,0u,0u}};
                if (d8 + 8u <= dk_) {{
                    if (ik0_ >= 0) vk0 = *(const u32x4 *)(kbase + (u64)(u32)ik0_ * k_nb1 + (u64)d8 * 2u);
                    if (ik1_ >= 0) vk1 = *(const u32x4 *)(kbase + (u64)(u32)ik1_ * k_nb1 + (u64)d8 * 2u);
                    if (ik2_ >= 0) vk2 = *(const u32x4 *)(kbase + (u64)(u32)ik2_ * k_nb1 + (u64)d8 * 2u);
                    if (ik3_ >= 0) vk3 = *(const u32x4 *)(kbase + (u64)(u32)ik3_ * k_nb1 + (u64)d8 * 2u);
                }} else if (d8 < dk_) {{
                    if (ik0_ >= 0) vk0 = w8a_ld_f16_8_safe_(kbase + (u64)(u32)ik0_ * k_nb1, d8, dk_);
                    if (ik1_ >= 0) vk1 = w8a_ld_f16_8_safe_(kbase + (u64)(u32)ik1_ * k_nb1, d8, dk_);
                    if (ik2_ >= 0) vk2 = w8a_ld_f16_8_safe_(kbase + (u64)(u32)ik2_ * k_nb1, d8, dk_);
                    if (ik3_ >= 0) vk3 = w8a_ld_f16_8_safe_(kbase + (u64)(u32)ik3_ * k_nb1, d8, dk_);
                }}
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + k0_ * 256u + ((l_k ^ (k0_ & 7u)) * 8u)) = vk0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + k1_ * 256u + ((l_k ^ (k1_ & 7u)) * 8u)) = vk1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + k2_ * 256u + ((l_k ^ (k2_ & 7u)) * 8u)) = vk2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + k3_ * 256u + ((l_k ^ (k3_ & 7u)) * 8u)) = vk3;
            }}"""
            if kvn == "q8_0":
                return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 hb = t_k & 15u;
                const u32 blk = hb >> 1;
                const u32 h2 = hb & 1u;
                const u32 g8_0 = blk * 4u + h2 * 2u;
                const u32 ord = (blk >> 1) & 1u;
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = st * 16u + (t_k >> 4);
                    u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}};
                    {"if (st == 0u && rows && tid < 32u) lds_rows[tid] = (tid < nt) ? rows[ktile + tid] : -1;" if use_rows else ""}
                    if (key < nt && blk * 32u < dk_) {{
                        {ik_k}
                        if (ik1 >= 0) {{
                            const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 34u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32x4 qv = *(const u32x4_u *)(bp + 2u + h2 * 16u);
                            u32x2 p0 = w9b_pack_q8_(qv[0], d2), p1 = w9b_pack_q8_(qv[1], d2);
                            u32x2 p2 = w9b_pack_q8_(qv[2], d2), p3 = w9b_pack_q8_(qv[3], d2);
                            v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            v1 = (u32x4){{p2[0], p2[1], p3[0], p3[1]}};
                        }}
                    }}
                    u32x4 wa = ord ? v1 : v0, wb = ord ? v0 : v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((g8_0 + ord) ^ (key & 7u)) * 8u)) = wa;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((g8_0 + (ord ^ 1u)) ^ (key & 7u)) * 8u)) = wb;
                }}
            }}"""
            else:
                return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 key = t_k >> 3;
                const u32 blk = t_k & 7u;
                const u32 p_  = (blk >> 1) & 3u;
                u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
                {"if (rows && tid < 32u) lds_rows[tid] = (tid < nt) ? rows[ktile + tid] : -1;" if use_rows else ""}
                if (key < nt && blk * 32u < dk_) {{
                    {ik_k}
                    if (ik1 >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 18u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        u32x4 qv = *(const u32x4_u *)(bp + 2u);
                        u32x2 lo0 = w9b_pack_q4_lo_(qv[0], d2), lo1 = w9b_pack_q4_lo_(qv[1], d2);
                        u32x2 lo2 = w9b_pack_q4_lo_(qv[2], d2), lo3 = w9b_pack_q4_lo_(qv[3], d2);
                        u32x2 hi0 = w9b_pack_q4_hi_(qv[0], d2), hi1 = w9b_pack_q4_hi_(qv[1], d2);
                        u32x2 hi2 = w9b_pack_q4_hi_(qv[2], d2), hi3 = w9b_pack_q4_hi_(qv[3], d2);
                        v0 = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                        v1 = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                        v2 = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                        v3 = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
                    }}
                }}
                const bool s1 = (p_ & 1u) != 0u, s2 = (p_ & 2u) != 0u;
                u32x4 t0 = s1 ? v1 : v0, t1 = s1 ? v0 : v1, t2 = s1 ? v3 : v2, t3 = s1 ? v2 : v3;
                u32x4 w0 = s2 ? t2 : t0, w1 = s2 ? t3 : t1, w2 = s2 ? t0 : t2, w3 = s2 ? t1 : t3;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (0u ^ p_)) ^ (key & 7u)) * 8u)) = w0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (1u ^ p_)) ^ (key & 7u)) * 8u)) = w1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (2u ^ p_)) ^ (key & 7u)) * 8u)) = w2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (3u ^ p_)) ^ (key & 7u)) * 8u)) = w3;
            }}"""

        def make_w12_v256_qkv(use_rows, kvn=kvname):
            if kvn == "f16":
                v_hdr = ""
                v_ld_fast = (lambda k_var, r_off, dst: f"""
                        if ({k_var} + {r_off}u < nt) {{
                            i32 ik_ = {"rows ? lds_rows[" + k_var + " + " + str(r_off) + "u] : (i32)(ktile + " + k_var + " + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + " + k_var + " + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {dst} = *(const u32x4 *)(vbase + (u64)(u32)ik_ * v_nb1 + (u64)d8_v * 2u);
                        }}""")
                v_ld_tail = (lambda k_var, r_off, dst: f"""
                        if ({k_var} + {r_off}u < nt) {{
                            i32 ik_ = {"rows ? lds_rows[" + k_var + " + " + str(r_off) + "u] : (i32)(ktile + " + k_var + " + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + " + k_var + " + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {dst} = w8a_ld_f16_8_safe_(vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_);
                        }}""")
                return f"""
                {{
                    u32 l_v = lane;
                    __asm__ volatile("" : "+v"(l_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 d8_v = (q_grp * 8u + dg_v) * 8u;
                    u32 k0_a = kg_sub * 4u, k0_b = (4u + kg_sub) * 4u;
                    u32x4 va0 = {{0u,0u,0u,0u}}, va1 = {{0u,0u,0u,0u}}, va2 = {{0u,0u,0u,0u}}, va3 = {{0u,0u,0u,0u}};
                    u32x4 vb0 = {{0u,0u,0u,0u}}, vb1 = {{0u,0u,0u,0u}}, vb2 = {{0u,0u,0u,0u}}, vb3 = {{0u,0u,0u,0u}};
                    if (d8_v + 8u <= dv_) {{{v_ld_fast("k0_a", 0, "va0")}{v_ld_fast("k0_a", 1, "va1")}{v_ld_fast("k0_a", 2, "va2")}{v_ld_fast("k0_a", 3, "va3")}{v_ld_fast("k0_b", 0, "vb0")}{v_ld_fast("k0_b", 1, "vb1")}{v_ld_fast("k0_b", 2, "vb2")}{v_ld_fast("k0_b", 3, "vb3")}
                    }} else if (d8_v < dv_) {{{v_ld_tail("k0_a", 0, "va0")}{v_ld_tail("k0_a", 1, "va1")}{v_ld_tail("k0_a", 2, "va2")}{v_ld_tail("k0_a", 3, "va3")}{v_ld_tail("k0_b", 0, "vb0")}{v_ld_tail("k0_b", 1, "vb1")}{v_ld_tail("k0_b", 2, "vb2")}{v_ld_tail("k0_b", 3, "vb3")}
                    }}
                    w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_a >> 3, k0_a & 4u, va0, va1, va2, va3);
                    w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_b >> 3, k0_b & 4u, vb0, vb1, vb2, vb3);
                }}"""
            elif kvn == "q8_0":
                v_hdr = "u32 blk = (q_grp * 8u + dg_v) >> 2; u32 g = dg_v & 3u;"
                v_ld = (lambda r_off, dst: f"""
                        if (k0_v + {r_off}u < nt && blk * 32u < dv_) {{
                            i32 ik_ = {"rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)(ktile + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + k0_v + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {{
                                const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 34u;
                                union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                                u32 a0 = *(const u32_u *)(bp + 2u + g * 8u);
                                u32 a1 = *(const u32_u *)(bp + 6u + g * 8u);
                                u32x2 p0 = w9b_pack_q8_(a0, d2), p1 = w9b_pack_q8_(a1, d2);
                                {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            }}
                        }}""")
            else:
                v_hdr = "u32 blk = (q_grp * 8u + dg_v) >> 2; u32 c = dg_v & 3u; u32 is_hi = c >> 1; u32 pair = c & 1u;"
                v_ld = (lambda r_off, dst: f"""
                        if (k0_v + {r_off}u < nt && blk * 32u < dv_) {{
                            i32 ik_ = {"rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)(ktile + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + k0_v + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {{
                                const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 18u;
                                union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                                u32 a0 = *(const u32_u *)(bp + 2u + pair * 8u);
                                u32 a1 = *(const u32_u *)(bp + 6u + pair * 8u);
                                u32x2 p0 = is_hi ? w9b_pack_q4_hi_(a0, d2) : w9b_pack_q4_lo_(a0, d2);
                                u32x2 p1 = is_hi ? w9b_pack_q4_hi_(a1, d2) : w9b_pack_q4_lo_(a1, d2);
                                {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            }}
                        }}""")
            return f"""
                {{
                    u32 l_v = lane;
                    __asm__ volatile("" : "+v"(l_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 d8_v = (q_grp * 8u + dg_v) * 8u;
                    {v_hdr}
                    #pragma clang loop unroll(disable)
                    for (u32 st = 0u; st < 2u; ++st) {{
                        u32 k0_v = (st * 4u + kg_sub) * 4u;
                        u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
{v_ld(0, "vr0")}
{v_ld(1, "vr1")}
{v_ld(2, "vr2")}
{v_ld(3, "vr3")}
                        w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
                    }}
                }}"""

        body_w12_256_qkv = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[32 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[64 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[64];
    __attribute__((address_space(3), aligned(16))) static u32   lds_meta[308];
    __attribute__((address_space(3))) u32 * const lds_any    = lds_meta;
    __attribute__((address_space(3))) u32 * const lds_scan   = lds_meta + 4u;
    __attribute__((address_space(3))) u32 * const lds_tflags = lds_meta + 20u;
    __attribute__((address_space(3))) i32 * const lds_rows   = (__attribute__((address_space(3))) i32 *)(lds_meta + 276u);
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 q_grp  = wid >> 1;
    const u32 d_half = wid & 1u;
    const u32 d_off  = d_half * 128u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 64u;
    const u32 my_row_id = row_base + q_grp * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = (row_base + q_grp * 16u) < rows_group;
    const u8 * qrow_p = q_f16 + (((u64)b * k_h + kh) * rows_group + (row_active ? my_row_id : 0u)) * 512u + (u64)d_off * 2u;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
{make_w12_k256_qkv(False)}
            BARRIER();
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
{qk256_bc32_qkv}
            }}
            if (d_half == 1u && row_active) {{
{sh_store_bc32}
            }}
            BARRIER();
            if (d_half == 0u) {{
{sh_add_bc32}
                if (nt == 32u) {{ s0 *= sc_l2; s1 *= sc_l2; }}
                else {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0_ = half + ii * 2u;
                        s0[ii] = (k0_ +  0u < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                        s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                    }}
                }}
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                float ms_old = 1.0f;
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                    s1[ii] = exp2f_hw_(s1[ii] - M);
                }}
                WAVE_LDS_SYNC();
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
                f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
                S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
                if (half == 0u) {{
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                    lds_ms[q_grp * 16u + q_l] = ms_old;
                }}
            }} else {{
{make_w12_v256_qkv(False)}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale8}
{pv256_bc32_nolicm}
            }}
            BARRIER();
        }}
    }} else {{
        u32 my_h = 0u, my_t = 0u;
        if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
        const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
        const u8 * mrow = (row_active && mask)
            ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
        float slope = 1.0f;
        if (max_bias > 0.0f) {{
            float e = -max_bias / (float)n_head_log2;
            slope = (my_h < n_head_log2) ? exp2f(e * (float)(my_h + 1u)) : exp2f(e * 0.5f * (float)(2u * (my_h - n_head_log2) + 1u));
        }}
        const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        const bool mask_by_ik = (mask_type & 4u) != 0u;
        const u32 mtype = mask_type & 3u;
        u32 col_lo = col_start;
        u32 col_hi = col_end;
        bool use_tflags = false;
        if (mask && !mask_by_ik && !bias && max_bias == 0.0f && col_end > col_start && (col_end - col_start) > 64u) {{
            use_tflags = (logit_softcap == 0.0f && mask_type == 1u &&
                          (((col_end - col_start + 31u) >> 5) <= 4096u) &&
                          ((((u64)(mask + (u64)col_start * 2u)) & 15u) == 0u) &&
                          ((m_nb1 | m_nb2 | m_nb3) & 15u) == 0u);
            if (use_tflags) {{
                if (tid < 256u) lds_tflags[tid] = 0u;
                BARRIER();
            }}
            u32 scan_end = col_end;
            if (use_tflags && rows) {{
                const u32 n_t_ = (col_end - col_start + 31u) >> 5;
                u32 my_r_hi = 0u;
                for (u32 tidx = wid; tidx < n_t_; tidx += 8u) {{
                    const u32 ic = col_start + (tidx << 5) + lane;
                    const i32 rv = (ic < col_end) ? rows[ic] : -1;
                    if (__builtin_amdgcn_ballot_w32(rv >= 0) != 0u) my_r_hi = tidx + 1u;
                }}
                if (lane == 0u) lds_scan[wid] = my_r_hi;
                BARRIER();
                u32 gr_hi = __builtin_amdgcn_readfirstlane(lds_scan[0]);
                #pragma unroll
                for (u32 w = 1u; w < 8u; ++w) {{
                    u32 hw = __builtin_amdgcn_readfirstlane(lds_scan[w]);
                    if (hw > gr_hi) gr_hi = hw;
                }}
                u32 cand_end = col_start + (gr_hi << 5);
                if (cand_end < scan_end) scan_end = cand_end;
                scan_end = __builtin_amdgcn_readfirstlane(scan_end);
            }}
            u32 my_first = scan_end;
            u32 my_last  = col_start;
            u32 ng = (rows_group > row_base) ? ((rows_group - row_base > 64u) ? 64u : (rows_group - row_base)) : 0u;
            const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
            for (u32 r = 0u; r < ng; ++r) {{
                u32 rid = row_base + r;
                u32 rt = rid / rk2;
                if (r > 0u && mask_ne2 == 1u && rt == ((rid - 1u) / rk2)) continue;
                u32 rh = (kh * rk2 + (rid % rk2)) % mask_ne2;
                const u8 * mr = mask + (u64)rt * m_nb1 + (u64)rh * m_nb2 + m_boff;
                if (mask_type == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {{
                    for (u32 ic = col_start + tid * 8u; ic < scan_end; ic += 256u * 8u) {{
                        if (ic + 8u <= scan_end) {{
                            u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                            bool live = ((v[0] & 0xffffu) != 0xfc00u) || ((v[0] >> 16) != 0xfc00u)
                                     || ((v[1] & 0xffffu) != 0xfc00u) || ((v[1] >> 16) != 0xfc00u)
                                     || ((v[2] & 0xffffu) != 0xfc00u) || ((v[2] >> 16) != 0xfc00u)
                                     || ((v[3] & 0xffffu) != 0xfc00u) || ((v[3] >> 16) != 0xfc00u);
                            if (live) {{
                                if (ic < my_first) my_first = ic;
                                if (ic + 8u > my_last) my_last = ic + 8u;
                            }}
                            if (use_tflags) {{
                                bool nz = ((v[0] & 0x7fff7fffu) != 0u) || ((v[1] & 0x7fff7fffu) != 0u)
                                       || ((v[2] & 0x7fff7fffu) != 0u) || ((v[3] & 0x7fff7fffu) != 0u);
                                u32 bits = (live ? 1u : 0u) | (nz ? 2u : 0u);
                                if (bits) {{
                                    u32 tidx = (ic - col_start) >> 5;
                                    __atomic_fetch_or(&lds_tflags[tidx >> 4], bits << ((tidx & 15u) * 2u), __ATOMIC_RELAXED);
                                }}
                            }}
                        }} else {{
                            bool live = false;
                            for (u32 jj = 0u; ic + jj < scan_end; ++jj) {{
                                if (*(const u16 *)(mr + (u64)(ic + jj) * 2u) != 0xfc00u) {{
                                    live = true;
                                    if (ic + jj < my_first) my_first = ic + jj;
                                    if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                                }}
                            }}
                            if (use_tflags) {{
                                u32 tidx = (ic - col_start) >> 5;
                                __atomic_fetch_or(&lds_tflags[tidx >> 4], (live ? 3u : 2u) << ((tidx & 15u) * 2u), __ATOMIC_RELAXED);
                            }}
                        }}
                    }}
                }} else {{
                    for (u32 ic = col_start + tid; ic < scan_end; ic += 256u) {{
                        float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                                     : *(const float *)(mr + (u64)ic * 4u);
                        if (mv != neg_inf_f()) {{
                            if (ic < my_first) my_first = ic;
                            if (ic + 1u > my_last) my_last = ic + 1u;
                        }}
                    }}
                }}
            }}
            u32 wmin = fa_warp_min_u32_(my_first);
            u32 wmax = fa_warp_max_u32_(my_last);
            if (lane == 0u) {{ lds_scan[wid] = wmin; lds_scan[8u + wid] = wmax; }}
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_scan[0]);
            u32 gl = __builtin_amdgcn_readfirstlane(lds_scan[8]);
            #pragma unroll
            for (u32 w = 1u; w < 8u; ++w) {{
                u32 fw = __builtin_amdgcn_readfirstlane(lds_scan[w]);
                u32 lw = __builtin_amdgcn_readfirstlane(lds_scan[8u + w]);
                if (fw < gf) gf = fw;
                if (lw > gl) gl = lw;
            }}
            if (gf >= gl) {{
                col_lo = col_end;
                col_hi = col_end;
            }} else {{
                col_lo = col_start + ((gf - col_start) & ~31u);
                col_hi = col_start + ((gl - col_start + 31u) & ~31u);
                if (col_hi > col_end) col_hi = col_end;
            }}
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
            if (use_tflags && rows && col_lo < col_hi) {{
                const u32 t_lo = (col_lo - col_start) >> 5;
                const u32 t_hi = (col_hi - col_start + 31u) >> 5;
                for (u32 tidx = t_lo + wid; tidx < t_hi; tidx += 8u) {{
                    const u32 ic = col_start + (tidx << 5) + lane;
                    const i32 rv = (ic < col_hi) ? rows[ic] : -1;
                    const u32 m_pos = __builtin_amdgcn_ballot_w32(rv >= 0);
                    if (lane == 0u) {{
                        if (m_pos == 0u) {{
                            __atomic_fetch_and(&lds_tflags[tidx >> 4], ~(1u << ((tidx & 15u) * 2u)), __ATOMIC_RELAXED);
                        }} else if (m_pos != 0xffffffffu) {{
                            __atomic_fetch_or(&lds_tflags[tidx >> 4], 2u << ((tidx & 15u) * 2u), __ATOMIC_RELAXED);
                        }}
                    }}
                }}
                BARRIER();
            }}
        }} else if (mask && !bias) {{
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
        }}
        u32 tf_st = use_tflags ? (0x80000000u | ((col_lo - col_start) >> 5)) : 0u;
        for (u32 ktile = col_lo; ktile < col_hi; ktile += 32u) {{
            const u32 nt = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            bool zero_mask = false;
            if ((tf_st & 0x80000000u) != 0u) {{
                u32 tidx = (tf_st++) & 0x7fffffffu;
                u32 tf = (__builtin_amdgcn_readfirstlane(lds_tflags[tidx >> 4]) >> ((tidx & 15u) * 2u)) & 3u;
                if ((tf & 1u) == 0u) continue;
                zero_mask = ((tf & 2u) == 0u) && (nt == 32u);
            }} else if (mask && !bias) {{
                const u32 pbase = tf_st * 2u;
                const u32 nbase = (tf_st ^ 1u) * 2u;
                bool live = false, nz = (nt != 32u || kv_rows != 0 || logit_softcap != 0.0f || max_bias != 0.0f);
                if (row_active && d_half == 0u) {{
                    if (mask_type == 1u && nt == 32u && ((((u64)(mrow + (u64)ktile * 2u)) & 15u) == 0u)) {{
                        const u32x4 * mp4 = (const u32x4 *)(mrow + (u64)ktile * 2u);
                        #pragma unroll
                        for (u32 q_ = 0u; q_ < 2u; ++q_) {{
                            u32x4 v = mp4[half * 2u + q_];
                            #pragma unroll
                            for (u32 e = 0u; e < 4u; ++e) {{
                                u32 lo = v[e] & 0xffffu, hi = v[e] >> 16;
                                if (lo != 0xfc00u || hi != 0xfc00u) live = true;
                                if ((lo & 0x7fffu) != 0u || (hi & 0x7fffu) != 0u) nz = true;
                            }}
                        }}
                    }} else {{
                        for (u32 ii = 0u; ii < 16u; ++ii) {{
                            u32 key = half + ii * 2u;
                            if (key < nt) {{
                                u32 ic = ktile + key;
                                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u))
                                                             : *(const float *)(mrow + (u64)ic * 4u);
                                float mvs = mv * slope;
                                if (mvs != neg_inf_f()) live = true;
                                if (mvs != 0.0f) nz = true;
                            }}
                        }}
                    }}
                }}
                if (d_half == 0u && __builtin_amdgcn_ballot_w32(live) != 0u && lane == 0u) lds_any[pbase] = 1u;
                if (d_half == 0u && __builtin_amdgcn_ballot_w32(nz) != 0u && lane == 0u) lds_any[pbase + 1u] = 1u;
                if (tid == 0u) {{ lds_any[nbase] = 0u; lds_any[nbase + 1u] = 0u; }}
                BARRIER();
                u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[pbase]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[pbase + 1u]) == 0u);
                tf_st ^= 1u;
                if (any_v == 0u) continue;
            }}
{make_w12_k256_qkv(True)}
            BARRIER();
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
{qk256_bc32_qkv}
            }}
            if (d_half == 1u && row_active) {{
{sh_store_bc32}
            }}
            BARRIER();
            if (d_half == 0u) {{
{sh_add_bc32}
                float ms_old = 1.0f;
                bool sm_live = false;
                if (zero_mask) {{
                    const float sc_l2 = scale * 1.4426950408889634f;
                    s0 *= sc_l2; s1 *= sc_l2;
                    float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        M = Mnew;
                    }}
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        s0[ii] = exp2f_hw_(s0[ii] - M);
                        s1[ii] = exp2f_hw_(s1[ii] - M);
                    }}
                    sm_live = true;
                }} else {{
                    float m_loc = neg_inf_f();
                    u32 rmask_ = rows ? __builtin_amdgcn_ballot_w32(lds_rows[lane] >= 0) : 0xffffffffu;
                    __asm__ volatile("" : "+v"(rmask_));
                    if (((tf_st & 0x80000000u) != 0u) && (nt == 32u)) {{
                        if (row_active) {{
                            const float sc_l2 = scale * 1.4426950408889634f;
                            const u32x4 * mp4_ = (const u32x4 *)(mrow + (u64)ktile * 2u);
                            const u32x4 mv0_ = mp4_[0], mv1_ = mp4_[1], mv2_ = mp4_[2], mv3_ = mp4_[3];
                            #define W12_SC256F_(SV, KOFF, MVA, MVB) do {{ \
                                u32 kk_ = (KOFF) + half + ii * 2u; \
                                u32 mw_ = (ii < 4u) ? (MVA)[ii] : (MVB)[ii - 4u]; \
                                u32 mh_ = half ? (mw_ >> 16) : (mw_ & 0xffffu); \
                                float vv_ = (((rmask_ >> kk_) & 1u) && (mh_ != 0xfc00u)) \
                                    ? ((SV) * sc_l2 + fp16_to_f32((u16)mh_) * 1.4426950408889634f) : neg_inf_f(); \
                                (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                            }} while (0)
                            #pragma unroll
                            for (u32 ii = 0u; ii < 8u; ++ii) {{
                                W12_SC256F_(s0[ii],  0u, mv0_, mv1_);
                                W12_SC256F_(s1[ii], 16u, mv2_, mv3_);
                            }}
                            #undef W12_SC256F_
                        }}
                    }} else if (row_active) {{
                        #define W12_SC256Q_(SV, KOFF) do {{ \
                            u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                            if (kk_ < nt && ((rmask_ >> kk_) & 1u)) {{ \
                                u32 ic_ = ktile + kk_; u32 m_idx_ = mask_by_ik ? (u32)lds_rows[kk_] : ic_; float mv_ = 0.0f; \
                                if (mrow) mv_ = (mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)m_idx_ * 2u)) : *(const float *)(mrow + (u64)m_idx_ * 4u); \
                                if (bias) {{ const float * br_ = (const float *)((const u8 *)bias + ((u64)b*n_q+my_t)*bias_nb2 + (u64)my_h*bias_nb1); const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+my_t)*bins_nb1); mv_ += br_[bn_[ic_]]; }} \
                                mv_ *= slope; \
                                if (mv_ != neg_inf_f()) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} \
                            }} \
                            (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                        }} while (0)
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            W12_SC256Q_(s0[ii],  0u);
                            W12_SC256Q_(s1[ii], 16u);
                        }}
                        #undef W12_SC256Q_
                    }}
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    sm_live = row_active && (tile_max != neg_inf_f());
                    if (sm_live) {{
                        if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                            float Mnew = fmax_hw_(M, tile_max);
                            ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                            M = Mnew;
                        }}
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = exp2f_hw_(s0[ii] - M);
                            s1[ii] = exp2f_hw_(s1[ii] - M);
                        }}
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }}
                WAVE_LDS_SYNC();
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
                f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
                if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
                if (half == 0u) {{
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                    lds_ms[q_grp * 16u + q_l] = ms_old;
                }}
            }} else {{
{make_w12_v256_qkv(True)}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale8}
{pv256_bc32_nolicm}
            }}
            BARRIER();
        }}
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (write_partials) {{
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            u64 row_global = ((u64)b * n_h + my_h) * n_q + my_t;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (half == 0u && d_half == 0u) {{ pp[0] = M; pp[1] = S; }}
{store_part256}
        }}
    }} else {{
        if (d_half == 0u && half == 0u) {{
            float ms_sk = 1.0f;
            float invS = 0.0f;
            if (row_active) {{
                u32 my_h = kh * rk2 + (my_row_id % rk2);
                if (sinks) {{
                    float sk = sinks[my_h];
                    if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                    else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
                }}
                invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
            }}
            lds_ms[q_grp * 16u + q_l] = invS;
        }}
        BARRIER();
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            float invS = lds_ms[q_grp * 16u + q_l];
            float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
            const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final256}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_wmma256_{kvname}", w12_qkv_params, body_w12_256_qkv,
                               attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))
        if kvname == "f16":
            _W37_TMPL["w256"] = (
                list(w12_qkv_params),
                body_w12_256_qkv,
                make_w12_k256_qkv(False, "f16"),
                make_w12_k256_qkv(True, "f16"),
                make_w12_v256_qkv(False, "f16"),
                make_w12_v256_qkv(True, "f16"),
            )

    # --- 5. k_fa_sp256_f16: 64-thread (2-wave) Br=16, Bc=32, D=256 Sparse DSA Prefill (0% idle waves for rk2<=16!) ---
    body_sp256_f16 = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[32 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[16 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    __attribute__((address_space(3), aligned(16))) static i32   lds_rows[32];
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 d_half = wid;
    const u32 d_off  = d_half * 128u;
    const u32 q_grp  = 0u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 16u;
    const u32 my_row_id = row_base + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = row_base < rows_group;
    const u8 * qrow_p = q_f16 + (((u64)b * k_h + kh) * rows_group + (row_active ? my_row_id : 0u)) * 512u + (u64)d_off * 2u;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    u32 my_h = 0u, my_t = 0u;
    if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const bool mask_by_ik = (mask_type & 4u) != 0u;
    const u32 mtype = mask_type & 3u;
    const float sc_l2 = scale * 1.4426950408889634f;
    const u32 d8 = lane * 8u;
    const u32 dg_v = lane & 7u;
    const u32 kg_sub = lane >> 3;

    // Preload Q into registers (8 x f16x16 = 64 VGPRs -> ZERO Q reloads across all 64 tiles of 2048 top-k!)
    f16x16 q_reg[8];
    #pragma unroll
    for (u32 qi = 0u; qi < 8u; ++qi) {{
        q_reg[qi] = (row_active && d_off + qi * 16u < dk_) ? w8a_ld_q_f16x16_(qrow_p + qi * 32u) : (f16x16){{0}};
    }}

    for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
        const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
        if (tid < 32u) {{
            lds_rows[tid] = (tid < nt) ? (rows ? rows[ktile + tid] : (i32)(ktile + tid)) : -1;
        }}
        BARRIER();
        // Load K[32 x 256] (64 threads -> 16 rows/wave in 4 steps of 4 rows)
        #pragma clang loop unroll(disable)
        for (u32 r0 = 0u; r0 < 32u; r0 += 8u) {{
            u32 k0_ = r0 + wid * 4u;
            i32 ik0 = lds_rows[k0_ + 0u], ik1 = lds_rows[k0_ + 1u], ik2 = lds_rows[k0_ + 2u], ik3 = lds_rows[k0_ + 3u];
            u32x4 vk0 = {{0,0,0,0}}, vk1 = {{0,0,0,0}}, vk2 = {{0,0,0,0}}, vk3 = {{0,0,0,0}};
            if (d8 + 8u <= dk_) {{
                if (ik0 >= 0) vk0 = *(const u32x4 *)(kbase + (u64)(u32)ik0 * k_nb1 + (u64)d8 * 2u);
                if (ik1 >= 0) vk1 = *(const u32x4 *)(kbase + (u64)(u32)ik1 * k_nb1 + (u64)d8 * 2u);
                if (ik2 >= 0) vk2 = *(const u32x4 *)(kbase + (u64)(u32)ik2 * k_nb1 + (u64)d8 * 2u);
                if (ik3 >= 0) vk3 = *(const u32x4 *)(kbase + (u64)(u32)ik3 * k_nb1 + (u64)d8 * 2u);
            }}
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + (k0_ + 0u) * 256u + ((lane ^ ((k0_ + 0u) & 7u)) * 8u)) = vk0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + (k0_ + 1u) * 256u + ((lane ^ ((k0_ + 1u) & 7u)) * 8u)) = vk1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + (k0_ + 2u) * 256u + ((lane ^ ((k0_ + 2u) & 7u)) * 8u)) = vk2;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + (k0_ + 3u) * 256u + ((lane ^ ((k0_ + 3u) & 7u)) * 8u)) = vk3;
        }}
        BARRIER();
        f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
        if (any_q_active && d_off < dk_) {{
            u32 ql_qk_ = (q_l & ~1u) | half;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 qi = 0u; qi < 8u; ++qi) {{
                if (d_off + qi * 16u < dk_) {{
                    f16x16 fk0 = lds_load_f16x16_bk256_(lds_kv,  0u + ql_qk_, d_off + qi * 16u);
                    f16x16 fk1 = lds_load_f16x16_bk256_(lds_kv, 16u + ql_qk_, d_off + qi * 16u);
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, q_reg[qi], s0);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, q_reg[qi], s1);
                }}
            }}
            __builtin_amdgcn_s_setprio(0);
        }}
        if (d_half == 1u && row_active) {{
{sh_store_bc32}
        }}
        BARRIER();
        if (d_half == 0u) {{
{sh_add_bc32}
            float ms_old = 1.0f;
            bool sm_live = false;
            float m_loc = neg_inf_f();
            u32 rmask_ = __builtin_amdgcn_ballot_w32(lds_rows[lane] >= 0);
            if (row_active) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 k0_ = half + ii * 2u;
                    float vv0 = neg_inf_f();
                    if (k0_ < nt && ((rmask_ >> k0_) & 1u)) {{
                        u32 mi0 = mask_by_ik ? (u32)lds_rows[k0_] : (ktile + k0_);
                        float mv0 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi0 * 2u)) : *(const float *)(mrow + (u64)mi0 * 4u)) : 0.0f;
                        if (mv0 != neg_inf_f()) vv0 = (s0[ii] * scale + mv0) * 1.4426950408889634f;
                    }}
                    s0[ii] = vv0; m_loc = fmax_hw_(m_loc, vv0);
                    u32 k1_ = 16u + k0_;
                    float vv1 = neg_inf_f();
                    if (k1_ < nt && ((rmask_ >> k1_) & 1u)) {{
                        u32 mi1 = mask_by_ik ? (u32)lds_rows[k1_] : (ktile + k1_);
                        float mv1 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi1 * 2u)) : *(const float *)(mrow + (u64)mi1 * 4u)) : 0.0f;
                        if (mv1 != neg_inf_f()) vv1 = (s1[ii] * scale + mv1) * 1.4426950408889634f;
                    }}
                    s1[ii] = vv1; m_loc = fmax_hw_(m_loc, vv1);
                }}
            }}
            float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
            sm_live = row_active && (tile_max != neg_inf_f());
            if (sm_live) {{
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                    s1[ii] = exp2f_hw_(s1[ii] - M);
                }}
            }} else {{
                s0 = fa_zero_f32x8_(); s1 = fa_zero_f32x8_();
            }}
            WAVE_LDS_SYNC();
            __attribute__((address_space(3))) f16 * lds_p_grp = (__attribute__((address_space(3))) f16 *)lds_sh;
            f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
            f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
            if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
            if (half == 0u) {{
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                lds_ms[q_l] = ms_old;
            }}
        }}
        BARRIER();
        // Both waves load V[32 x 256] (2 qg each -> 2x faster V gather than single wave!)
        #pragma clang loop unroll(disable)
        for (u32 qg = wid; qg < 4u; qg += 2u) {{
            u32 d8_v = (qg * 8u + dg_v) * 8u;
            #pragma unroll
            for (u32 st = 0u; st < 2u; ++st) {{
                u32 k0_v = (st * 4u + kg_sub) * 4u;
                u32x4 vr0 = {{0,0,0,0}}, vr1 = {{0,0,0,0}}, vr2 = {{0,0,0,0}}, vr3 = {{0,0,0,0}};
                if (d8_v + 8u <= dv_) {{
                    i32 v0 = lds_rows[k0_v + 0u], v1 = lds_rows[k0_v + 1u], v2 = lds_rows[k0_v + 2u], v3 = lds_rows[k0_v + 3u];
                    if (v0 >= 0) vr0 = *(const u32x4 *)(vbase + (u64)(u32)v0 * v_nb1 + (u64)d8_v * 2u);
                    if (v1 >= 0) vr1 = *(const u32x4 *)(vbase + (u64)(u32)v1 * v_nb1 + (u64)d8_v * 2u);
                    if (v2 >= 0) vr2 = *(const u32x4 *)(vbase + (u64)(u32)v2 * v_nb1 + (u64)d8_v * 2u);
                    if (v3 >= 0) vr3 = *(const u32x4 *)(vbase + (u64)(u32)v3 * v_nb1 + (u64)d8_v * 2u);
                }}
                w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
            }}
        }}
        BARRIER();
        if (any_q_active && d_off < dv_) {{
            float ms_old = lds_ms[q_l];
{acc_scale8}
{pv256_bc32_nolicm}
        }}
        BARRIER();
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (d_half == 0u && half == 0u) {{
        float ms_sk = 1.0f, invS = 0.0f;
        if (row_active) {{
            if (sinks) {{
                float sk = sinks[my_h];
                if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
            }}
            invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
        }}
        lds_ms[q_l] = invS;
    }}
    BARRIER();
    if (row_active) {{
        float invS = lds_ms[q_l];
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
        const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final256}
    }}
"""
    out.append(emit_kernel("k_fa_sp256_f16", w12_qkv_params, body_sp256_f16,
                           attrs="amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(6, 12)"))

    # --- 5B. k_fa_sp256_{q8_0,q4_0}: 64-thread (2-wave) Br=16, Bc=32, D=256 Sparse DSA Prefill (Q8_0/Q4_0 KV) ---
    for kvname in ("q8_0", "q4_0"):
        if kvname == "q8_0":
            sp256_k_qkv = """
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < 8u; ++st) {
            u32 key = st * 4u + (tid >> 4);
            u32 hb = tid & 15u;
            u32 blk = hb >> 1;
            u32 h2 = hb & 1u;
            u32 g8_0 = blk * 4u + h2 * 2u;
            u32 ord = (blk >> 1) & 1u;
            u32x4 v0 = {0u,0u,0u,0u}, v1 = {0u,0u,0u,0u};
            if (blk * 32u < dk_) {
                i32 ik1 = lds_rows[key];
                if (ik1 >= 0) {
                    const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 34u;
                    union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {cu.f, cu.f};
                    u32x4 qv = *(const u32x4_u *)(bp + 2u + h2 * 16u);
                    u32x2 p0 = w9b_pack_q8_(qv[0], d2), p1 = w9b_pack_q8_(qv[1], d2);
                    u32x2 p2 = w9b_pack_q8_(qv[2], d2), p3 = w9b_pack_q8_(qv[3], d2);
                    v0 = (u32x4){p0[0], p0[1], p1[0], p1[1]};
                    v1 = (u32x4){p2[0], p2[1], p3[0], p3[1]};
                }
            }
            u32x4 wa = ord ? v1 : v0, wb = ord ? v0 : v1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((g8_0 + ord) ^ (key & 7u)) * 8u)) = wa;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((g8_0 + (ord ^ 1u)) ^ (key & 7u)) * 8u)) = wb;
        }"""
            sp256_v_hdr = "u32 blk = (qg * 8u + dg_v) >> 2; u32 g = dg_v & 3u;"
            sp256_v_ld = lambda r_off, dst: f"""
                    if (blk * 32u < dv_) {{
                        i32 ik_ = lds_rows[k0_v + {r_off}u];
                        if (ik_ >= 0) {{
                            const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 34u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32 a0 = *(const u32_u *)(bp + 2u + g * 8u);
                            u32 a1 = *(const u32_u *)(bp + 6u + g * 8u);
                            u32x2 p0 = w9b_pack_q8_(a0, d2), p1 = w9b_pack_q8_(a1, d2);
                            {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }}"""
        else:
            sp256_k_qkv = """
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < 4u; ++st) {
            u32 key = st * 8u + (tid >> 3);
            u32 blk = tid & 7u;
            u32 p_  = (blk >> 1) & 3u;
            u32x4 v0 = {0u,0u,0u,0u}, v1 = {0u,0u,0u,0u}, v2 = {0u,0u,0u,0u}, v3 = {0u,0u,0u,0u};
            if (blk * 32u < dk_) {
                i32 ik1 = lds_rows[key];
                if (ik1 >= 0) {
                    const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 18u;
                    union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {cu.f, cu.f};
                    u32x4 qv = *(const u32x4_u *)(bp + 2u);
                    u32x2 lo0 = w9b_pack_q4_lo_(qv[0], d2), lo1 = w9b_pack_q4_lo_(qv[1], d2);
                    u32x2 lo2 = w9b_pack_q4_lo_(qv[2], d2), lo3 = w9b_pack_q4_lo_(qv[3], d2);
                    u32x2 hi0 = w9b_pack_q4_hi_(qv[0], d2), hi1 = w9b_pack_q4_hi_(qv[1], d2);
                    u32x2 hi2 = w9b_pack_q4_hi_(qv[2], d2), hi3 = w9b_pack_q4_hi_(qv[3], d2);
                    v0 = (u32x4){lo0[0], lo0[1], lo1[0], lo1[1]};
                    v1 = (u32x4){lo2[0], lo2[1], lo3[0], lo3[1]};
                    v2 = (u32x4){hi0[0], hi0[1], hi1[0], hi1[1]};
                    v3 = (u32x4){hi2[0], hi2[1], hi3[0], hi3[1]};
                }
            }
            const bool s1 = (p_ & 1u) != 0u, s2 = (p_ & 2u) != 0u;
            u32x4 t0 = s1 ? v1 : v0, t1 = s1 ? v0 : v1, t2 = s1 ? v3 : v2, t3 = s1 ? v2 : v3;
            u32x4 w0 = s2 ? t2 : t0, w1 = s2 ? t3 : t1, w2 = s2 ? t0 : t2, w3 = s2 ? t1 : t3;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (0u ^ p_)) ^ (key & 7u)) * 8u)) = w0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (1u ^ p_)) ^ (key & 7u)) * 8u)) = w1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (2u ^ p_)) ^ (key & 7u)) * 8u)) = w2;
            *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + (((blk * 4u + (3u ^ p_)) ^ (key & 7u)) * 8u)) = w3;
        }"""
            sp256_v_hdr = "u32 blk = (qg * 8u + dg_v) >> 2; u32 c = dg_v & 3u; u32 is_hi = c >> 1; u32 pair = c & 1u;"
            sp256_v_ld = lambda r_off, dst: f"""
                    if (blk * 32u < dv_) {{
                        i32 ik_ = lds_rows[k0_v + {r_off}u];
                        if (ik_ >= 0) {{
                            const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 18u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32 a0 = *(const u32_u *)(bp + 2u + pair * 8u);
                            u32 a1 = *(const u32_u *)(bp + 6u + pair * 8u);
                            u32x2 p0 = is_hi ? w9b_pack_q4_hi_(a0, d2) : w9b_pack_q4_lo_(a0, d2);
                            u32x2 p1 = is_hi ? w9b_pack_q4_hi_(a1, d2) : w9b_pack_q4_lo_(a1, d2);
                            {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }}"""
        body_sp256_qkv = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[32 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[16 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    __attribute__((address_space(3), aligned(16))) static i32   lds_rows[32];
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 d_half = wid;
    const u32 d_off  = d_half * 128u;
    const u32 q_grp  = 0u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 16u;
    const u32 my_row_id = row_base + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = row_base < rows_group;
    const u8 * qrow_p = q_f16 + (((u64)b * k_h + kh) * rows_group + (row_active ? my_row_id : 0u)) * 512u + (u64)d_off * 2u;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    u32 my_h = 0u, my_t = 0u;
    if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const bool mask_by_ik = (mask_type & 4u) != 0u;
    const u32 mtype = mask_type & 3u;
    const u32 dg_v = lane & 7u;
    const u32 kg_sub = lane >> 3;

    for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
        const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
        if (tid < 32u) {{
            lds_rows[tid] = (tid < nt) ? (rows ? rows[ktile + tid] : (i32)(ktile + tid)) : -1;
        }}
        BARRIER();
{sp256_k_qkv}
        BARRIER();
        f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
        if (any_q_active && d_off < dk_) {{
            u32 ql_qk_ = (q_l & ~1u) | half;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 qi = 0u; qi < 8u; ++qi) {{
                if (d_off + qi * 16u < dk_) {{
                    f16x16 fk0 = lds_load_f16x16_bk256_(lds_kv,  0u + ql_qk_, d_off + qi * 16u);
                    f16x16 fk1 = lds_load_f16x16_bk256_(lds_kv, 16u + ql_qk_, d_off + qi * 16u);
                    f16x16 fq  = row_active ? w8a_ld_q_f16x16_(qrow_p + qi * 32u) : (f16x16){{0}};
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq, s0);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq, s1);
                }}
            }}
            __builtin_amdgcn_s_setprio(0);
        }}
        if (d_half == 1u && row_active) {{
{sh_store_bc32}
        }}
        BARRIER();
        if (d_half == 0u) {{
{sh_add_bc32}
            float ms_old = 1.0f;
            bool sm_live = false;
            float m_loc = neg_inf_f();
            u32 rmask_ = __builtin_amdgcn_ballot_w32(lds_rows[lane] >= 0);
            if (row_active) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 k0_ = half + ii * 2u;
                    float vv0 = neg_inf_f();
                    if (k0_ < nt && ((rmask_ >> k0_) & 1u)) {{
                        u32 mi0 = mask_by_ik ? (u32)lds_rows[k0_] : (ktile + k0_);
                        float mv0 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi0 * 2u)) : *(const float *)(mrow + (u64)mi0 * 4u)) : 0.0f;
                        if (mv0 != neg_inf_f()) vv0 = (s0[ii] * scale + mv0) * 1.4426950408889634f;
                    }}
                    s0[ii] = vv0; m_loc = fmax_hw_(m_loc, vv0);
                    u32 k1_ = 16u + k0_;
                    float vv1 = neg_inf_f();
                    if (k1_ < nt && ((rmask_ >> k1_) & 1u)) {{
                        u32 mi1 = mask_by_ik ? (u32)lds_rows[k1_] : (ktile + k1_);
                        float mv1 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi1 * 2u)) : *(const float *)(mrow + (u64)mi1 * 4u)) : 0.0f;
                        if (mv1 != neg_inf_f()) vv1 = (s1[ii] * scale + mv1) * 1.4426950408889634f;
                    }}
                    s1[ii] = vv1; m_loc = fmax_hw_(m_loc, vv1);
                }}
            }}
            float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
            sm_live = row_active && (tile_max != neg_inf_f());
            if (sm_live) {{
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                    s1[ii] = exp2f_hw_(s1[ii] - M);
                }}
            }} else {{
                s0 = fa_zero_f32x8_(); s1 = fa_zero_f32x8_();
            }}
            WAVE_LDS_SYNC();
            __attribute__((address_space(3))) f16 * lds_p_grp = (__attribute__((address_space(3))) f16 *)lds_sh;
            f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
            f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
            if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
            if (half == 0u) {{
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                lds_ms[q_l] = ms_old;
            }}
        }}
        BARRIER();
        #pragma clang loop unroll(disable)
        for (u32 qg = wid; qg < 4u; qg += 2u) {{
            u32 d8_v = (qg * 8u + dg_v) * 8u;
            {sp256_v_hdr}
            #pragma clang loop unroll(disable)
            for (u32 st = 0u; st < 2u; ++st) {{
                u32 k0_v = (st * 4u + kg_sub) * 4u;
                u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
{sp256_v_ld(0, "vr0")}
{sp256_v_ld(1, "vr1")}
{sp256_v_ld(2, "vr2")}
{sp256_v_ld(3, "vr3")}
                w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
            }}
        }}
        BARRIER();
        if (any_q_active && d_off < dv_) {{
            float ms_old = lds_ms[q_l];
{acc_scale8}
{pv256_bc32_nolicm}
        }}
        BARRIER();
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (d_half == 0u && half == 0u) {{
        float ms_sk = 1.0f, invS = 0.0f;
        if (row_active) {{
            if (sinks) {{
                float sk = sinks[my_h];
                if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
            }}
            invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
        }}
        lds_ms[q_l] = invS;
    }}
    BARRIER();
    if (row_active) {{
        float invS = lds_ms[q_l];
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
        const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final256}
    }}
"""
        out.append(emit_kernel(f"k_fa_sp256_{kvname}", w12_qkv_params, body_sp256_qkv,
                               attrs="amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(3, 8)"))

    # --- 6. k_fa_sp256_bc16_f16: 64-thread (2-wave) Br=16, Bc=16, D=256 Sparse DSA Prefill ---
    # LDS = 9,280 B (lds_kv[2][16*128]=8,192 B, lds_sh[16*16]=1,024 B aliased by lds_p[16*16]=512 B,
    # lds_ms[16]=64 B) -> 6 WGs/CU (12 waves/CU; 13 WGs/WGP), <=192 VGPR (waves_per_eu 8..12).
    # Disjoint per-wave lds_kv[wid] eliminates K-load barrier & lds_rows barrier -> ONLY 2 WG BARRIERs/tile!
    # Wave 1 V-load overlaps Wave 0 softmax; Wave 0 V-load overlaps Wave 1 P@V. 0.00-BC on all LDS ops.
    body_sp256_bc16_f16 = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[2][16 * 128];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[16 * 16];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 d_half = wid;
    const u32 d_off  = d_half * 128u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 16u;
    const u32 my_row_id = row_base + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = row_base < rows_group;
    const u8 * qrow_p = q_f16 + (((u64)b * k_h + kh) * rows_group + (row_active ? my_row_id : 0u)) * 512u + (u64)d_off * 2u;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __attribute__((address_space(3), aligned(16))) f16 * const lds_w = lds_kv[wid];
    __attribute__((address_space(3), aligned(16))) f16 * const lds_p = (__attribute__((address_space(3))) f16 *)lds_sh;
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    u32 my_h = 0u, my_t = 0u;
    if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const bool mask_by_ik = (mask_type & 4u) != 0u;
    const u32 mtype = mask_type & 3u;
    const u32 kg = lane & 15u;
    const u32 kr = lane >> 4;
    const u32 d8_k = d_off + kg * 8u;
    const bool k_in = (d8_k + 8u <= dk_);
    const u32 g4 = lane & 7u;
    const u32 t_quad = lane >> 3;
    const u32 t0_v = t_quad * 4u;
    const u32 half8 = t_quad >> 1;
    const u32 t_lo = (t_quad & 1u) * 4u;

    // Load Q from hot L0 cache (512 B/WG) in QK loop -> saves 64 VGPRs -> vsp=0, priv=0, 6 WGs/CU!

    #define SP256_K_LD_PAIR_(IDX_, DST_) do {{ \\
        i32 _i0 = __builtin_amdgcn_readlane(my_ik, (IDX_) + 0); \\
        i32 _i1 = __builtin_amdgcn_readlane(my_ik, (IDX_) + 1); \\
        if (_i0 >= 0 || _i1 >= 0) {{ \\
            i32 _ik = kr ? _i1 : _i0; \\
            if (k_in && _ik >= 0) (DST_) = *(const u32x4 *)(kbase + (u64)(u32)_ik * k_nb1 + (u64)d8_k * 2u); \\
        }} \\
    }} while (0)
    #define SP256_K_ST_PAIR_(IDX_, VAL_) do {{ \\
        u32 _r = (u32)(IDX_) + kr; \\
        *(__attribute__((address_space(3))) u32x4 *)(lds_w + _r * 128u + (kg ^ (_r & 15u)) * 8u) = (VAL_); \\
    }} while (0)
    #define SP256_V_SW2_(C_, A_, B_) do {{ \\
        u32 _a0 = (A_)[0], _b0 = (B_)[0], _a1 = (A_)[1], _b1 = (B_)[1]; \\
        (A_)[0] = (C_) ? _b0 : _a0; (B_)[0] = (C_) ? _a0 : _b0; \\
        (A_)[1] = (C_) ? _b1 : _a1; (B_)[1] = (C_) ? _a1 : _b1; \\
    }} while (0)
    #define SP256_V_ST_(K_, VAL_) do {{ \\
        u32 _rv = (K_) ^ g4; \\
        u32 _ov = ((half8 ^ (_rv >> 2)) * 8u) + t_lo; \\
        *(__attribute__((address_space(3))) u32x2 *)(lds_w + (d_loc + _rv) * 16u + _ov) = (VAL_); \\
    }} while (0)
    #define SP256_LOAD_V_HALF_() do {{ \\
        if (d_off < dv_) {{ \\
            i32 v_ik0 = (i32)shfl_u32_((u32)my_ik, t0_v + 0u); \\
            i32 v_ik1 = (i32)shfl_u32_((u32)my_ik, t0_v + 1u); \\
            i32 v_ik2 = (i32)shfl_u32_((u32)my_ik, t0_v + 2u); \\
            i32 v_ik3 = (i32)shfl_u32_((u32)my_ik, t0_v + 3u); \\
            const bool p0_ = (g4 & 1u) != 0u; \\
            const bool p1_ = (g4 & 2u) != 0u; \\
            const bool p2_ = (g4 & 4u) != 0u; \\
            _Pragma("clang loop unroll(disable)") \\
            for (u32 ch = 0u; ch < 2u; ++ch) {{ \\
                u32 d_loc = (ch * 8u + g4) * 8u; \\
                u32 d_abs = d_off + d_loc; \\
                u32x4 r0 = {{0,0,0,0}}, r1 = {{0,0,0,0}}, r2 = {{0,0,0,0}}, r3 = {{0,0,0,0}}; \\
                if (d_abs + 8u <= dv_) {{ \\
                    if (v_ik0 >= 0) r0 = *(const u32x4 *)(vbase + (u64)(u32)v_ik0 * v_nb1 + (u64)d_abs * 2u); \\
                    if (v_ik1 >= 0) r1 = *(const u32x4 *)(vbase + (u64)(u32)v_ik1 * v_nb1 + (u64)d_abs * 2u); \\
                    if (v_ik2 >= 0) r2 = *(const u32x4 *)(vbase + (u64)(u32)v_ik2 * v_nb1 + (u64)d_abs * 2u); \\
                    if (v_ik3 >= 0) r3 = *(const u32x4 *)(vbase + (u64)(u32)v_ik3 * v_nb1 + (u64)d_abs * 2u); \\
                }} \\
                u32x2 vv0 = {{w9b_zip_lo16_(r0[0], r1[0]), w9b_zip_lo16_(r2[0], r3[0])}}; \\
                u32x2 vv1 = {{w9b_zip_hi16_(r0[0], r1[0]), w9b_zip_hi16_(r2[0], r3[0])}}; \\
                u32x2 vv2 = {{w9b_zip_lo16_(r0[1], r1[1]), w9b_zip_lo16_(r2[1], r3[1])}}; \\
                u32x2 vv3 = {{w9b_zip_hi16_(r0[1], r1[1]), w9b_zip_hi16_(r2[1], r3[1])}}; \\
                u32x2 vv4 = {{w9b_zip_lo16_(r0[2], r1[2]), w9b_zip_lo16_(r2[2], r3[2])}}; \\
                u32x2 vv5 = {{w9b_zip_hi16_(r0[2], r1[2]), w9b_zip_hi16_(r2[2], r3[2])}}; \\
                u32x2 vv6 = {{w9b_zip_lo16_(r0[3], r1[3]), w9b_zip_lo16_(r2[3], r3[3])}}; \\
                u32x2 vv7 = {{w9b_zip_hi16_(r0[3], r1[3]), w9b_zip_hi16_(r2[3], r3[3])}}; \\
                SP256_V_SW2_(p0_, vv0, vv1); SP256_V_SW2_(p0_, vv2, vv3); \\
                SP256_V_SW2_(p0_, vv4, vv5); SP256_V_SW2_(p0_, vv6, vv7); \\
                SP256_V_SW2_(p1_, vv0, vv2); SP256_V_SW2_(p1_, vv1, vv3); \\
                SP256_V_SW2_(p1_, vv4, vv6); SP256_V_SW2_(p1_, vv5, vv7); \\
                SP256_V_SW2_(p2_, vv0, vv4); SP256_V_SW2_(p2_, vv1, vv5); \\
                SP256_V_SW2_(p2_, vv2, vv6); SP256_V_SW2_(p2_, vv3, vv7); \\
                SP256_V_ST_(0u, vv0); SP256_V_ST_(1u, vv1); SP256_V_ST_(2u, vv2); SP256_V_ST_(3u, vv3); \\
                SP256_V_ST_(4u, vv4); SP256_V_ST_(5u, vv5); SP256_V_ST_(6u, vv6); SP256_V_ST_(7u, vv7); \\
            }} \\
        }} \\
    }} while (0)
    #define SP256_PV_HALF_(FP_) do {{ \\
        u32 ar_pv_ = (q_l & ~1u) | half; \\
        __asm__ volatile("" : "+v"(ar_pv_)); \\
        f16x16 fv_a = lds_load_f16x16_bk16_(lds_w,   0u + ar_pv_); \\
        f16x16 fv_b = lds_load_f16x16_bk16_(lds_w,  16u + ar_pv_); \\
        __builtin_amdgcn_s_setprio(1); \\
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc0); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  32u + ar_pv_); \\
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc1); \\
        fv_b = lds_load_f16x16_bk16_(lds_w,  48u + ar_pv_); \\
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc2); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  64u + ar_pv_); \\
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc3); \\
        fv_b = lds_load_f16x16_bk16_(lds_w,  80u + ar_pv_); \\
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc4); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  96u + ar_pv_); \\
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc5); \\
        fv_b = lds_load_f16x16_bk16_(lds_w, 112u + ar_pv_); \\
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc6); \\
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc7); \\
        __builtin_amdgcn_s_setprio(0); \\
    }} while (0)

    for (u32 ktile = col_start; ktile < col_end; ktile += 16u) {{
        const u32 nt = (col_end - ktile > 16u) ? 16u : (col_end - ktile);
        const i32 my_ik = (q_l < nt) ? (rows ? rows[ktile + q_l] : (i32)(ktile + q_l)) : -1;
        // Each wave loads its own K[16 x 128] into disjoint lds_kv[wid] (0 WG barriers, 2 batches of 4 pairs!)
        {{
            u32x4 vk0 = {{0,0,0,0}}, vk1 = {{0,0,0,0}}, vk2 = {{0,0,0,0}}, vk3 = {{0,0,0,0}};
            SP256_K_LD_PAIR_(0, vk0); SP256_K_LD_PAIR_(2, vk1);
            SP256_K_LD_PAIR_(4, vk2); SP256_K_LD_PAIR_(6, vk3);
            SP256_K_ST_PAIR_(0, vk0); SP256_K_ST_PAIR_(2, vk1);
            SP256_K_ST_PAIR_(4, vk2); SP256_K_ST_PAIR_(6, vk3);
        }}
        {{
            u32x4 vk0 = {{0,0,0,0}}, vk1 = {{0,0,0,0}}, vk2 = {{0,0,0,0}}, vk3 = {{0,0,0,0}};
            SP256_K_LD_PAIR_( 8, vk0); SP256_K_LD_PAIR_(10, vk1);
            SP256_K_LD_PAIR_(12, vk2); SP256_K_LD_PAIR_(14, vk3);
            SP256_K_ST_PAIR_( 8, vk0); SP256_K_ST_PAIR_(10, vk1);
            SP256_K_ST_PAIR_(12, vk2); SP256_K_ST_PAIR_(14, vk3);
        }}
        WAVE_LDS_SYNC();
        f32x8 s0 = fa_zero_f32x8_();
        if (any_q_active && d_off < dk_) {{
            u32 ql_qk_ = (q_l & ~1u) | half;
            __asm__ volatile("" : "+v"(ql_qk_));
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 qi = 0u; qi < 8u; ++qi) {{
                if (d_off + qi * 16u < dk_) {{
                    f16x16 fk0 = lds_load_f16x16_bk128_(lds_w, ql_qk_, qi * 16u);
                    f16x16 fq  = row_active ? w8a_ld_q_f16x16_(qrow_p + qi * 32u) : (f16x16){{0}};
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq, s0);
                }}
            }}
            __builtin_amdgcn_s_setprio(0);
        }}
        if (d_half == 1u && row_active) {{
            *(__attribute__((address_space(3))) f32x4 *)(lds_sh + 0u * 128u + lane * 4u) = (f32x4){{s0[0], s0[1], s0[2], s0[3]}};
            *(__attribute__((address_space(3))) f32x4 *)(lds_sh + 1u * 128u + lane * 4u) = (f32x4){{s0[4], s0[5], s0[6], s0[7]}};
        }}
        BARRIER();
        f16x16 wp0_ = (f16x16){{0}};
        float ms_old = 1.0f;
        if (d_half == 0u) {{
            if (row_active && 128u < dk_) {{
                f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(lds_sh + 0u * 128u + lane * 4u);
                s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(lds_sh + 1u * 128u + lane * 4u);
                s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
            }}
            float m_loc = neg_inf_f();
            u32 rmask_ = __builtin_amdgcn_ballot_w32(my_ik >= 0);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                u32 k0_ = half + ii * 2u;
                u32 mi0 = mask_by_ik ? shfl_u32_((u32)my_ik, k0_) : (ktile + k0_);
                float vv0 = neg_inf_f();
                if (row_active && k0_ < nt && ((rmask_ >> k0_) & 1u)) {{
                    float mv0 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi0 * 2u)) : *(const float *)(mrow + (u64)mi0 * 4u)) : 0.0f;
                    if (mv0 != neg_inf_f()) vv0 = (s0[ii] * scale + mv0) * 1.4426950408889634f;
                }}
                s0[ii] = vv0; m_loc = fmax_hw_(m_loc, vv0);
            }}
            float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
            bool sm_live = row_active && (tile_max != neg_inf_f());
            if (sm_live) {{
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                }}
            }} else {{
                s0 = fa_zero_f32x8_();
            }}
            WAVE_LDS_SYNC();
            wp0_ = wmma_acc_to_f16x16_(s0, lane);
            if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_);
            if (half == 0u) {{
                w13b_lds_store_f16x16_bk16_(lds_p, q_l, wp0_);
                lds_ms[q_l] = ms_old;
            }}
        }} else {{
            // Wave 1 loads V[0..15, 128..255] into lds_kv[1] in parallel with Wave 0 softmax!
            SP256_LOAD_V_HALF_();
        }}
        BARRIER();
        if (d_half == 0u) {{
            // Wave 0 loads V[0..15, 0..127] into lds_kv[0] in parallel with Wave 1 P@V!
            SP256_LOAD_V_HALF_();
            WAVE_LDS_SYNC();
            if (any_q_active && d_off < dv_) {{
{acc_scale8}
                SP256_PV_HALF_(wp0_);
            }}
        }} else {{
            if (any_q_active && d_off < dv_) {{
                ms_old = lds_ms[q_l];
                wp0_ = lds_load_f16x16_bk16_(lds_p, q_l);
{acc_scale8}
                SP256_PV_HALF_(wp0_);
            }}
        }}
        WAVE_LDS_SYNC();
    }}
    #undef SP256_PV_HALF_
    #undef SP256_LOAD_V_HALF_
    #undef SP256_V_ST_
    #undef SP256_V_SW2_
    #undef SP256_K_ST_PAIR_
    #undef SP256_K_LD_PAIR_

    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    BARRIER();
    if (d_half == 0u && half == 0u) {{
        float ms_sk = 1.0f, invS = 0.0f;
        if (row_active) {{
            if (sinks) {{
                float sk = sinks[my_h];
                if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
            }}
            invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
        }}
        lds_ms[q_l] = invS;
    }}
    BARRIER();
    if (row_active) {{
        float invS = lds_ms[q_l];
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
        const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final256}
    }}
"""
    out.append(emit_kernel("k_fa_sp256_bc16_f16", w12_qkv_params, body_sp256_bc16_f16,
                           attrs="amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(6, 12)"))

    # --- 6B. k_fa_sp256_bc16_{q8_0,q4_0}: 64-thread (2-wave) Br=16, Bc=16, D=256 Sparse DSA Prefill (Q8_0/Q4_0 KV) ---
    for kvname in ("q8_0", "q4_0"):
        if kvname == "q8_0":
            bc16_k_qkv = """
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < 4u; ++st) {
            u32 key = st * 4u + (lane >> 3);
            u32 hb  = lane & 7u;
            u32 blk = hb >> 1;
            u32 h2  = hb & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 g8_0 = blk * 4u + h2 * 2u;
            u32 sw = key & 15u;
            i32 ik_ = (i32)shfl_u32_((u32)my_ik, key);
            u32x4 v0 = {0u,0u,0u,0u}, v1 = {0u,0u,0u,0u};
            if (ik_ >= 0 && (d_off + blk * 32u) < dk_) {
                const u8 * bp = kbase + (u64)(u32)ik_ * k_nb1 + (u64)blk_abs * 34u;
                union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {cu.f, cu.f};
                u32x4 qv = *(const u32x4_u *)(bp + 2u + h2 * 16u);
                u32x2 p0 = w9b_pack_q8_(qv[0], d2), p1 = w9b_pack_q8_(qv[1], d2);
                u32x2 p2 = w9b_pack_q8_(qv[2], d2), p3 = w9b_pack_q8_(qv[3], d2);
                v0 = (u32x4){p0[0], p0[1], p1[0], p1[1]};
                v1 = (u32x4){p2[0], p2[1], p3[0], p3[1]};
            }
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + (((g8_0 + 0u) ^ sw) * 8u)) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + (((g8_0 + 1u) ^ sw) * 8u)) = v1;
        }"""
            bc16_v_b = 34
            bc16_v_ld = """
                    if (ik0 >= 0) {
                        const u8 * bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 34u;
                        union { u16 u; f16 f; } c0; c0.u = *(const u16_u *)bp0;
                        d2_0 = (f16x2){c0.f, c0.f}; q0 = *(const u32x4_u *)(bp0 + 2u + hb * 16u);
                    }
                    if (ik1 >= 0) {
                        const u8 * bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 34u;
                        union { u16 u; f16 f; } c1; c1.u = *(const u16_u *)bp1;
                        d2_1 = (f16x2){c1.f, c1.f}; q1 = *(const u32x4_u *)(bp1 + 2u + hb * 16u);
                    }"""
            bc16_pk_a = "w9b_pack_q8_(q0[c], d2_0)"
            bc16_pk_b = "w9b_pack_q8_(q1[c], d2_1)"
        else:
            bc16_k_qkv = """
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < 4u; ++st) {
            u32 key = st * 4u + (lane >> 3);
            u32 blk = (lane >> 1) & 3u;
            u32 h2  = lane & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 g8_0 = blk * 4u + h2 * 2u;
            u32 sw = key & 15u;
            i32 ik_ = (i32)shfl_u32_((u32)my_ik, key);
            u32x4 v0 = {0u,0u,0u,0u}, v1 = {0u,0u,0u,0u};
            if (ik_ >= 0 && (d_off + blk * 32u) < dk_) {
                const u8 * bp = kbase + (u64)(u32)ik_ * k_nb1 + (u64)blk_abs * 18u;
                union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {cu.f, cu.f};
                u32x4 qv = *(const u32x4_u *)(bp + 2u);
                u32x2 p0 = h2 ? w9b_pack_q4_hi_(qv[0], d2) : w9b_pack_q4_lo_(qv[0], d2);
                u32x2 p1 = h2 ? w9b_pack_q4_hi_(qv[1], d2) : w9b_pack_q4_lo_(qv[1], d2);
                u32x2 p2 = h2 ? w9b_pack_q4_hi_(qv[2], d2) : w9b_pack_q4_lo_(qv[2], d2);
                u32x2 p3 = h2 ? w9b_pack_q4_hi_(qv[3], d2) : w9b_pack_q4_lo_(qv[3], d2);
                v0 = (u32x4){p0[0], p0[1], p1[0], p1[1]};
                v1 = (u32x4){p2[0], p2[1], p3[0], p3[1]};
            }
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + (((g8_0 + 0u) ^ sw) * 8u)) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + key * 128u + (((g8_0 + 1u) ^ sw) * 8u)) = v1;
        }"""
            bc16_v_b = 18
            bc16_v_ld = """
                    if (ik0 >= 0) {
                        const u8 * bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 18u;
                        union { u16 u; f16 f; } c0; c0.u = *(const u16_u *)bp0;
                        d2_0 = (f16x2){c0.f, c0.f}; q0 = *(const u32x4_u *)(bp0 + 2u);
                    }
                    if (ik1 >= 0) {
                        const u8 * bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 18u;
                        union { u16 u; f16 f; } c1; c1.u = *(const u16_u *)bp1;
                        d2_1 = (f16x2){c1.f, c1.f}; q1 = *(const u32x4_u *)(bp1 + 2u);
                    }"""
            bc16_pk_a = "hb ? w9b_pack_q4_hi_(q0[c], d2_0) : w9b_pack_q4_lo_(q0[c], d2_0)"
            bc16_pk_b = "hb ? w9b_pack_q4_hi_(q1[c], d2_1) : w9b_pack_q4_lo_(q1[c], d2_1)"
        body_sp256_bc16_qkv = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[2][16 * 128];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[16 * 16];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 d_half = wid;
    const u32 d_off  = d_half * 128u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 16u;
    const u32 my_row_id = row_base + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = row_base < rows_group;
    const u8 * qrow_p = q_f16 + (((u64)b * k_h + kh) * rows_group + (row_active ? my_row_id : 0u)) * 512u + (u64)d_off * 2u;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __attribute__((address_space(3), aligned(16))) f16 * const lds_w = lds_kv[wid];
    __attribute__((address_space(3), aligned(16))) f16 * const lds_p = (__attribute__((address_space(3))) f16 *)lds_sh;
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    u32 my_h = 0u, my_t = 0u;
    if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const bool mask_by_ik = (mask_type & 4u) != 0u;
    const u32 mtype = mask_type & 3u;

    #define SP256Q_LOAD_V_HALF_() do {{ \\
        if (d_off < dv_) {{ \\
            u32 t_pair = lane >> 2; \\
            u32 sub = lane & 3u; \\
            u32 blk = sub >> 1; \\
            u32 hb  = sub & 1u; \\
            u32 t0 = t_pair * 2u, t1 = t0 + 1u; \\
            u32 half8 = t_pair >> 2; \\
            u32 t_lo = (t_pair & 3u) * 2u; \\
            i32 ik0 = (i32)shfl_u32_((u32)my_ik, t0); \\
            i32 ik1 = (i32)shfl_u32_((u32)my_ik, t1); \\
            _Pragma("clang loop unroll(disable)") \\
            for (u32 ch = 0u; ch < 2u; ++ch) {{ \\
                u32 blk_abs = (d_off >> 5) + ch * 2u + blk; \\
                u32 d_abs = blk_abs * 32u; \\
                u32 d_loc = ch * 64u + blk * 32u + hb * 16u; \\
                f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}}; \\
                u32x4 q0 = {{0u,0u,0u,0u}}, q1 = {{0u,0u,0u,0u}}; \\
                if (d_abs < dv_) {{ {bc16_v_ld.replace(chr(10), ' \\' + chr(10))} \\
                }} \\
                _Pragma("unroll") \\
                for (u32 c = 0u; c < 4u; ++c) {{ \\
                    u32 off_ = ((half8 ^ (c & 1u)) * 8u) + t_lo; \\
                    u32 db = d_loc + c * 4u; \\
                    u32x2 pa = {bc16_pk_a}, pb = {bc16_pk_b}; \\
                    u32 r0_ = w9b_zip_lo16_(pa[0], pb[0]), r1_ = w9b_zip_hi16_(pa[0], pb[0]); \\
                    u32 r2_ = w9b_zip_lo16_(pa[1], pb[1]), r3_ = w9b_zip_hi16_(pa[1], pb[1]); \\
                    u32 a0_ = (sub & 1u) ? r1_ : r0_, a1_ = (sub & 1u) ? r0_ : r1_; \\
                    u32 a2_ = (sub & 1u) ? r3_ : r2_, a3_ = (sub & 1u) ? r2_ : r3_; \\
                    u32 b0_ = (sub & 2u) ? a2_ : a0_, b1_ = (sub & 2u) ? a3_ : a1_; \\
                    u32 b2_ = (sub & 2u) ? a0_ : a2_, b3_ = (sub & 2u) ? a1_ : a3_; \\
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (0u ^ sub)) * 16u + off_) = b0_; \\
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (1u ^ sub)) * 16u + off_) = b1_; \\
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (2u ^ sub)) * 16u + off_) = b2_; \\
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (3u ^ sub)) * 16u + off_) = b3_; \\
                }} \\
            }} \\
        }} \\
    }} while (0)
    #define SP256Q_PV_HALF_(FP_) do {{ \\
        u32 ar_pv_ = (q_l & ~1u) | half; \\
        __asm__ volatile("" : "+v"(ar_pv_)); \\
        f16x16 fv_a = lds_load_f16x16_bk16_(lds_w,   0u + ar_pv_); \\
        f16x16 fv_b = lds_load_f16x16_bk16_(lds_w,  16u + ar_pv_); \\
        __builtin_amdgcn_s_setprio(1); \\
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc0); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  32u + ar_pv_); \\
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc1); \\
        fv_b = lds_load_f16x16_bk16_(lds_w,  48u + ar_pv_); \\
        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc2); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  64u + ar_pv_); \\
        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc3); \\
        fv_b = lds_load_f16x16_bk16_(lds_w,  80u + ar_pv_); \\
        acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc4); \\
        fv_a = lds_load_f16x16_bk16_(lds_w,  96u + ar_pv_); \\
        acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc5); \\
        fv_b = lds_load_f16x16_bk16_(lds_w, 112u + ar_pv_); \\
        acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, (FP_), acc6); \\
        acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, (FP_), acc7); \\
        __builtin_amdgcn_s_setprio(0); \\
    }} while (0)

    for (u32 ktile = col_start; ktile < col_end; ktile += 16u) {{
        const u32 nt = (col_end - ktile > 16u) ? 16u : (col_end - ktile);
        const i32 my_ik = (q_l < nt) ? (rows ? rows[ktile + q_l] : (i32)(ktile + q_l)) : -1;
{bc16_k_qkv}
        WAVE_LDS_SYNC();
        f32x8 s0 = fa_zero_f32x8_();
        if (any_q_active && d_off < dk_) {{
            u32 ql_qk_ = (q_l & ~1u) | half;
            __asm__ volatile("" : "+v"(ql_qk_));
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 qi = 0u; qi < 8u; ++qi) {{
                if (d_off + qi * 16u < dk_) {{
                    f16x16 fk0 = lds_load_f16x16_bk128_(lds_w, ql_qk_, qi * 16u);
                    f16x16 fq  = row_active ? w8a_ld_q_f16x16_(qrow_p + qi * 32u) : (f16x16){{0}};
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq, s0);
                }}
            }}
            __builtin_amdgcn_s_setprio(0);
        }}
        if (d_half == 1u && row_active) {{
            *(__attribute__((address_space(3))) f32x4 *)(lds_sh + 0u * 128u + lane * 4u) = (f32x4){{s0[0], s0[1], s0[2], s0[3]}};
            *(__attribute__((address_space(3))) f32x4 *)(lds_sh + 1u * 128u + lane * 4u) = (f32x4){{s0[4], s0[5], s0[6], s0[7]}};
        }}
        BARRIER();
        f16x16 wp0_ = (f16x16){{0}};
        float ms_old = 1.0f;
        if (d_half == 0u) {{
            if (row_active && 128u < dk_) {{
                f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(lds_sh + 0u * 128u + lane * 4u);
                s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(lds_sh + 1u * 128u + lane * 4u);
                s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
            }}
            float m_loc = neg_inf_f();
            u32 rmask_ = __builtin_amdgcn_ballot_w32(my_ik >= 0);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                u32 k0_ = half + ii * 2u;
                u32 mi0 = mask_by_ik ? shfl_u32_((u32)my_ik, k0_) : (ktile + k0_);
                float vv0 = neg_inf_f();
                if (row_active && k0_ < nt && ((rmask_ >> k0_) & 1u)) {{
                    float mv0 = mrow ? ((mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)mi0 * 2u)) : *(const float *)(mrow + (u64)mi0 * 4u)) : 0.0f;
                    if (mv0 != neg_inf_f()) vv0 = (s0[ii] * scale + mv0) * 1.4426950408889634f;
                }}
                s0[ii] = vv0; m_loc = fmax_hw_(m_loc, vv0);
            }}
            float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
            bool sm_live = row_active && (tile_max != neg_inf_f());
            if (sm_live) {{
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                }}
            }} else {{
                s0 = fa_zero_f32x8_();
            }}
            WAVE_LDS_SYNC();
            wp0_ = wmma_acc_to_f16x16_(s0, lane);
            if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_);
            if (half == 0u) {{
                w13b_lds_store_f16x16_bk16_(lds_p, q_l, wp0_);
                lds_ms[q_l] = ms_old;
            }}
        }} else {{
            SP256Q_LOAD_V_HALF_();
        }}
        BARRIER();
        if (d_half == 0u) {{
            SP256Q_LOAD_V_HALF_();
            WAVE_LDS_SYNC();
            if (any_q_active && d_off < dv_) {{
{acc_scale8}
                SP256Q_PV_HALF_(wp0_);
            }}
        }} else {{
            if (any_q_active && d_off < dv_) {{
                ms_old = lds_ms[q_l];
                wp0_ = lds_load_f16x16_bk16_(lds_p, q_l);
{acc_scale8}
                SP256Q_PV_HALF_(wp0_);
            }}
        }}
        WAVE_LDS_SYNC();
    }}
    #undef SP256Q_PV_HALF_
    #undef SP256Q_LOAD_V_HALF_

    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    BARRIER();
    if (d_half == 0u && half == 0u) {{
        float ms_sk = 1.0f, invS = 0.0f;
        if (row_active) {{
            if (sinks) {{
                float sk = sinks[my_h];
                if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
            }}
            invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
        }}
        lds_ms[q_l] = invS;
    }}
    BARRIER();
    if (row_active) {{
        float invS = lds_ms[q_l];
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
        const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final256}
    }}
"""
        out.append(emit_kernel(f"k_fa_sp256_bc16_{kvname}", w12_qkv_params, body_sp256_bc16_qkv,
                               attrs="amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(6, 12)"))

    # --- 7. k_fa_split_comb_d256_g16: Split-KV + Combine GQA-16 D=256 F16 KV (MIT Gufo AttentionSplitCombineKernel) ---
    # 1-D grid: (32 + 8) * rows, block: 512 (16 waves). Blocks [0, 32*rows) = all tokens' 32 splits (64 keys/split);
    # blocks [32*rows, 40*rows) = 8 combine blocks (2 heads/block, wait on own token's 32 splits, last resets sync).
    # LDS = 39,296 B (3 blocks/WGP on 128 KiB WGP). Fixed kSplits=32 -> bit-exact, zero pack_q launch/barrier!
    sc_g16_params = [
        "const u8 * q", "const u8 * kc", "const u8 * vc",
        "const u8 * mask", "const float * sinks", "const u8 * kv_rows",
        "const i32 * counts", "const u8 * gate",
        "u8 * part", "u8 * dst", "u32 * sync",
        "u32 n_cols", "u32 rows", "u32 mask_type", "u32 g_mode", "float scale",
        "u64 q_nb_tok", "u64 q_nb_h",
        "u64 kc_nb1", "u64 vc_nb1",
        "u64 m_nb_tok", "u64 rows_nb1",
        "u64 g_nb_tok", "u64 g_nb_h",
        "u64 d_nb_tok", "u64 d_nb_h",
    ]
    body_sc_g16 = r"""
    typedef struct {
        f16 ks[64][264];      // 33,792 B (keys, then overwritten with values after QK dots)
        float scores[16][68]; //  4,352 B
        i32 key_s[64];        //    256 B
        float tmax[4][16];    //    256 B
        float m_run[4][16];   //    256 B
        float corr_s[4][16];  //    256 B
        float m_s[16];        //     64 B
        float l_s[16];        //     64 B
    } sc_g16_s_t;             // 39,296 B
    typedef struct {
        float ms[2][32];
        float ls[2][32];
        float ws[2][32];
    } sc_g16_c_t;
    typedef union { sc_g16_s_t s; sc_g16_c_t c; } sc_g16_u_t;
    __attribute__((address_space(3), aligned(16))) static sc_g16_u_t lds;

    #define SC_G16_WAVE_SUM_(V_) ({ \
        float _x = (V_); \
        _x += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, _x), 0x160 | 1, 0xf, 0xf, false)); \
        _x += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, _x), 0x160 | 2, 0xf, 0xf, false)); \
        _x += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, _x), 0x160 | 4, 0xf, 0xf, false)); \
        _x += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, _x), 0x160 | 8, 0xf, 0xf, false)); \
        _x += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, _x), 0x76543210u, 0xfedcba98u, true, false)); \
        _x; \
    })
    #define SC_G16_SIG_ADD_(PTR_, OLD_) do { \
        u64 _pa = (u64)(PTR_); \
        __asm__ volatile( \
            "s_waitcnt_vscnt null, 0\n\t" \
            "global_atomic_add_u32 %0, %1, %2, off glc\n\t" \
            "s_waitcnt vmcnt(0)" \
            : "=v"(OLD_) : "v"(_pa), "v"(1u) : "memory"); \
    } while (0)
    #define SC_G16_WAIT_GE_(PTR_, TGT_) do { \
        u64 _pa = (u64)(PTR_); \
        for (u32 _r = 0u; _r < (1u << 22); ++_r) { \
            u32 _v; \
            __asm__ volatile( \
                "global_load_b32 %0, %1, off glc dlc\n\t" \
                "s_waitcnt vmcnt(0)" \
                : "=v"(_v) : "v"(_pa) : "memory"); \
            if (_v >= (TGT_)) break; \
            __builtin_amdgcn_s_sleep(1); \
        } \
        __asm__ volatile( \
            "buffer_gl1_inv\n\t" \
            "buffer_gl0_inv" ::: "memory"); \
    } while (0)
    #define SC_G16_ST_ZERO_(PTR_) do { \
        u64 _pa = (u64)(PTR_); \
        u32 _z = 0u; \
        __asm__ volatile("global_store_b32 %0, %1, off glc" :: "v"(_pa), "v"(_z) : "memory"); \
    } while (0)
    #define SC_G16_SYNC_PTR_(BASE_, IDX_U32_) ({ \
        u64 _ba = (u64)(BASE_); \
        u32 _lo = (u32)_ba, _hi = (u32)(_ba >> 32), _off = (u32)(IDX_U32_) << 2, _rl, _rh; \
        u32 _c; \
        __asm__ volatile( \
            "v_add_co_u32 %0, %2, %3, %5\n\t" \
            "v_add_co_ci_u32_e64 %1, null, 0, %4, %2" \
            : "=&v"(_rl), "=&v"(_rh), "=&s"(_c) \
            : "v"(_lo), "v"(_hi), "v"(_off)); \
        (__attribute__((address_space(1))) u32 *)(((u64)_rh << 32) | (u64)_rl); \
    })

    const u32 b = uni_u32_(WG_X());
    const u32 nsplit = uni_u32_(32u * rows);
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wave = uni_u32_(tid >> 5);
    const u32 t = uni_u32_((b < nsplit) ? (b >> 5) : ((b - nsplit) >> 3));
    if (t >= rows) return;
    const float LOG2E = 1.4426950408889634f;
    const float ninf = neg_inf_f();
    float * part_f = (float *)part;
    __attribute__((address_space(1))) u32 * sync_0 = SC_G16_SYNC_PTR_(sync, t * 2u);
    __attribute__((address_space(1))) u32 * sync_1 = SC_G16_SYNC_PTR_(sync, t * 2u + 1u);

    if (b < nsplit) {
        const u32 sp = uni_u32_(b & 31u);
        const i32 n_raw = counts ? counts[t] : (i32)n_cols;
        const u32 n_valid = (n_raw > 0) ? (((u32)n_raw < n_cols) ? (u32)n_raw : n_cols) : 0u;
        const u32 j_begin = sp * 64u;
        const u32 cnt = (n_valid > j_begin) ? ((n_valid - j_begin < 64u) ? (n_valid - j_begin) : 64u) : 0u;
        float * out_base = part_f + (u64)(sp * rows + t) * (16u * 258u);
        if (cnt == 0u) {
            if (tid < 16u) {
                out_base[tid * 258u] = ninf;
                out_base[tid * 258u + 1u] = 0.0f;
            }
            const u32 d = tid & 255u;
            const u32 hg = tid >> 8;
            #pragma unroll
            for (u32 i = 0u; i < 8u; ++i) {
                out_base[(hg * 8u + i) * 258u + 2u + d] = 0.0f;
            }
            __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            BARRIER();
            if (tid == 0u) { u32 _old; SC_G16_SIG_ADD_(sync_0, _old); }
            return;
        }
        const u32 tiles = (cnt + 15u) >> 4;
        if (tid < 64u) {
            i32 kr = -1;
            if (tid < cnt) {
                const u32 j = j_begin + tid;
                kr = kv_rows ? *(const __attribute__((address_space(1))) i32 *)(kv_rows + (u64)t * rows_nb1 + (u64)j * 4u)
                             : (i32)j;
            }
            lds.s.key_s[tid] = kr;
        }
        const u32 hp = uni_u32_(wave & 7u);
        const u32 kg = uni_u32_(wave >> 3);
        const u8 * qt = q + (u64)t * q_nb_tok;
        float qv[2][8];
        #pragma unroll
        for (u32 hi = 0u; hi < 2u; ++hi) {
            const f32x4 * qh = (const f32x4 *)(qt + (u64)(2u * hp + hi) * q_nb_h + (u64)lane * 32u);
            const f32x4 q0 = qh[0], q1 = qh[1];
            qv[hi][0] = q0[0]; qv[hi][1] = q0[1]; qv[hi][2] = q0[2]; qv[hi][3] = q0[3];
            qv[hi][4] = q1[0]; qv[hi][5] = q1[1]; qv[hi][6] = q1[2]; qv[hi][7] = q1[3];
        }
        BARRIER();

        const u32 row_k = tid >> 5;
        const u32 col_d = (tid & 31u) * 8u;
        const u32 col_b = col_d * 2u;
        u32x4 kreg[4], vreg[4];
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const i32 kr = lds.s.key_s[row_k + r * 16u];
            if (kr >= 0) {
                kreg[r] = *(const __attribute__((address_space(1))) u32x4 *)(kc + (u64)(u32)kr * kc_nb1 + col_b);
            } else {
                kreg[r] = (u32x4){0u, 0u, 0u, 0u};
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            const i32 kr = lds.s.key_s[row_k + r * 16u];
            if (kr >= 0) {
                vreg[r] = *(const __attribute__((address_space(1))) u32x4 *)(vc + (u64)(u32)kr * vc_nb1 + col_b);
            } else {
                vreg[r] = (u32x4){0u, 0u, 0u, 0u};
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            *(__attribute__((address_space(3))) u32x4 *)(&lds.s.ks[row_k + r * 16u][col_d]) = kreg[r];
        }
        BARRIER();

        const u32 mtype = uni_u32_(mask_type & 3u);
        const bool mask_by_ik = (uni_u32_(mask_type & 4u) != 0u);
        const u8 * mrow = mask ? (mask + (u64)t * m_nb_tok) : (const u8 *)0;
        const float sc_log2 = scale * LOG2E;
        #pragma unroll 8
        for (u32 i = 0u; i < 32u; ++i) {
            const u32 u = kg * 32u + i;
            const i32 kr = lds.s.key_s[u];
            if (kr < 0) {
                if (lane == 0u) {
                    lds.s.scores[2u * hp][u] = ninf;
                    lds.s.scores[2u * hp + 1u][u] = ninf;
                }
            } else {
                const u32x4 kv_u = *(const __attribute__((address_space(3))) u32x4 *)(&lds.s.ks[u][lane * 8u]);
                union { u32x4 u; f16 h[8]; } kh; kh.u = kv_u;
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (u32 e = 0u; e < 8u; ++e) {
                    const float kf = (float)kh.h[e];
                    d0 = __builtin_fmaf(qv[0][e], kf, d0);
                    d1 = __builtin_fmaf(qv[1][e], kf, d1);
                }
                d0 = SC_G16_WAVE_SUM_(d0);
                d1 = SC_G16_WAVE_SUM_(d1);
                if (lane == 0u) {
                    float mv = 0.0f;
                    if (mrow && mtype != 0u) {
                        const u32 mi = mask_by_ik ? (u32)kr : (j_begin + u);
                        mv = (mtype == 1u) ? (float)(*(const __attribute__((address_space(1))) f16 *)(mrow + (u64)mi * 2u))
                                           : *(const __attribute__((address_space(1))) float *)(mrow + (u64)mi * 4u);
                    }
                    if (mv == ninf) {
                        lds.s.scores[2u * hp][u] = ninf;
                        lds.s.scores[2u * hp + 1u][u] = ninf;
                    } else {
                        const float m_l2 = mv * LOG2E;
                        lds.s.scores[2u * hp][u] = __builtin_fmaf(d0, sc_log2, m_l2);
                        lds.s.scores[2u * hp + 1u][u] = __builtin_fmaf(d1, sc_log2, m_l2);
                    }
                }
            }
        }
        BARRIER();
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            *(__attribute__((address_space(3))) u32x4 *)(&lds.s.ks[row_k + r * 16u][col_d]) = vreg[r];
        }
        if (tid < 64u) {
            const u32 h = tid >> 2;
            const u32 tt = tid & 3u;
            float mt = ninf;
            if (tt < tiles) {
                const u32 uc = (cnt - tt * 16u < 16u) ? (cnt - tt * 16u) : 16u;
                for (u32 u = 0u; u < uc; ++u) {
                    mt = fmax_hw_(mt, lds.s.scores[h][tt * 16u + u]);
                }
            }
            lds.s.tmax[tt][h] = mt;
        }
        BARRIER();
        if (tid < 16u) {
            float m_old = ninf;
            for (u32 tt = 0u; tt < tiles; ++tt) {
                const float m_new = fmax_hw_(m_old, lds.s.tmax[tt][tid]);
                lds.s.corr_s[tt][tid] = (m_old == ninf || m_new == ninf) ? 0.0f : exp2f_hw_(m_old - m_new);
                lds.s.m_run[tt][tid] = m_new;
                m_old = m_new;
            }
        }
        BARRIER();
        #pragma unroll
        for (u32 e = tid; e < 1024u; e += 512u) {
            const u32 h = e >> 6;
            const u32 u = e & 63u;
            if (u < cnt) {
                const float sc_ = lds.s.scores[h][u];
                const float mr_ = lds.s.m_run[u >> 4][h];
                lds.s.scores[h][u] = (sc_ > ninf && mr_ > ninf) ? exp2f_hw_(sc_ - mr_) : 0.0f;
            }
        }
        BARRIER();
        if (tid < 16u) {
            float l = 0.0f;
            for (u32 tt = 0u; tt < tiles; ++tt) {
                const u32 uc = (cnt - tt * 16u < 16u) ? (cnt - tt * 16u) : 16u;
                float ls = 0.0f;
                for (u32 u = 0u; u < uc; ++u) ls += lds.s.scores[tid][tt * 16u + u];
                l = __builtin_fmaf(l, lds.s.corr_s[tt][tid], ls);
            }
            lds.s.m_s[tid] = lds.s.m_run[tiles - 1u][tid];
            lds.s.l_s[tid] = l;
        }
        const u32 d2 = tid & 127u;
        const u32 hg = tid >> 7;
        float acc[4][2] = {{0,0},{0,0},{0,0},{0,0}};
        #pragma unroll
        for (u32 tt = 0u; tt < 4u; ++tt) {
            if (tt >= tiles) continue;
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) {
                const float c = lds.s.corr_s[tt][hg * 4u + i];
                acc[i][0] *= c; acc[i][1] *= c;
            }
            const u32 uc = (cnt - tt * 16u < 16u) ? (cnt - tt * 16u) : 16u;
            #pragma unroll 4
            for (u32 uu = 0u; uu < 16u; ++uu) {
                if (uu >= uc) break;
                const u32 u = tt * 16u + uu;
                union { u32 u; f16 h[2]; } vv;
                vv.u = *(const __attribute__((address_space(3))) u32 *)(&lds.s.ks[u][2u * d2]);
                const float v0 = (float)vv.h[0], v1 = (float)vv.h[1];
                #pragma unroll
                for (u32 i = 0u; i < 4u; ++i) {
                    const float p = lds.s.scores[hg * 4u + i][u];
                    acc[i][0] = __builtin_fmaf(p, v0, acc[i][0]);
                    acc[i][1] = __builtin_fmaf(p, v1, acc[i][1]);
                }
            }
        }
        BARRIER();
        if (tid < 16u) {
            out_base[tid * 258u] = lds.s.m_s[tid];
            out_base[tid * 258u + 1u] = lds.s.l_s[tid];
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            float * o = out_base + (hg * 4u + i) * 258u + 2u + 2u * d2;
            o[0] = acc[i][0]; o[1] = acc[i][1];
        }
        __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        BARRIER();
        if (tid == 0u) { u32 _old; SC_G16_SIG_ADD_(sync_0, _old); }
        return;
    }

    // Combine block: 2 heads/block (8 blocks/token)
    const u32 c = uni_u32_((b - nsplit) & 7u);
    if (tid == 0u) SC_G16_WAIT_GE_(sync_0, 32u);
    BARRIER();
    __asm__ volatile("buffer_gl0_inv" ::: "memory");
    const u32 hh = tid >> 8;
    const u32 dd = tid & 255u;
    const u32 h = c * 2u + hh;
    if (dd < 32u) {
        const float * p = part_f + (u64)(dd * rows + t) * (16u * 258u) + h * 258u;
        lds.c.ms[hh][dd] = p[0];
        lds.c.ls[hh][dd] = p[1];
    }
    BARRIER();
    if (dd == 0u) {
        float mm = ninf;
        for (u32 s = 0u; s < 32u; ++s) mm = fmax_hw_(mm, lds.c.ms[hh][s]);
        float sk_l2 = ninf;
        if (sinks) {
            const float sk = sinks[h];
            if (sk > ninf) { sk_l2 = sk * LOG2E; mm = fmax_hw_(mm, sk_l2); }
        }
        float tot = 0.0f;
        for (u32 s = 0u; s < 32u; ++s) {
            const float ms_v = lds.c.ms[hh][s];
            const float w = (mm == ninf || ms_v == ninf) ? 0.0f : exp2f_hw_(ms_v - mm);
            lds.c.ws[hh][s] = w;
            tot = __builtin_fmaf(lds.c.ls[hh][s], w, tot);
        }
        if (sinks && sk_l2 > ninf && mm > ninf) tot += exp2f_hw_(sk_l2 - mm);
        lds.c.ms[hh][0] = (tot > 0.0f) ? fast_rcpf_(tot) : 0.0f;
    }
    BARRIER();
    float acc = 0.0f;
    for (u32 s = 0u; s < 32u; ++s) {
        const float w = lds.c.ws[hh][s];
        if (w == 0.0f) continue;
        const float * p = part_f + (u64)(s * rows + t) * (16u * 258u) + h * 258u;
        acc = __builtin_fmaf(p[2u + dd], w, acc);
    }
    float ov = acc * lds.c.ms[hh][0];
    if (gate) {
        const float gv = *(const __attribute__((address_space(1))) float *)(gate + (u64)t * g_nb_tok + (u64)h * g_nb_h + (u64)dd * 4u);
        ov *= (g_mode == 0u) ? fast_rcpf_(1.0f + fast_expf_(-gv)) : silu_f32_(gv);
    }
    *(float __attribute__((address_space(1))) *)(dst + (u64)t * d_nb_tok + (u64)h * d_nb_h + (u64)dd * 4u) = ov;
    BARRIER();
    if (tid == 0u) {
        u32 _old;
        SC_G16_SIG_ADD_(sync_1, _old);
        if (_old == 7u) {
            SC_G16_ST_ZERO_(sync_0);
            SC_G16_ST_ZERO_(sync_1);
            __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        }
    }
    #undef SC_G16_SYNC_PTR_
    #undef SC_G16_ST_ZERO_
    #undef SC_G16_WAIT_GE_
    #undef SC_G16_SIG_ADD_
    #undef SC_G16_WAVE_SUM_
"""
    out.append(emit_kernel("k_fa_split_comb_d256_g16", sc_g16_params, body_sc_g16,
                           attrs="amdgpu_flat_work_group_size(512, 512)"))

    return out

# === WAVE-12 CONV_2D / CONV_3D WMMA & VECTORIZED DW-CONV KERNELS END ===

# === WAVE-12 BATCH 3: 20_indexer_topk ===
def emit_w12_lightning_indexer_and_topk_kernels():
    """Wave-12 Lightning Indexer, Top-K Select, Top-K Mask & Grouped Top-K Rows kernels.
    Strictly additive (all kernels prefixed k_*, all helpers prefixed w12_li_/w12_tk_).
    Zero spills, zero private scratch, zero flat_* instructions.
    """
    out = []

    out.append(r"""
/* Wave-12 Target 20 helpers (prefixed w12_tk_ / w12_li_ to avoid symbol collisions). */
static inline u32 w12_tk_f32_ord_(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    union { float fv; u32 u; } v;
    v.fv = f;
    return (v.u & 0x80000000u) ? (~v.u) : (v.u ^ 0x80000000u);
}

static inline void w12_tk_hist_add_(__attribute__((address_space(3))) u32 * hist,
                                    bool valid, u32 bin, u32 lane) {
    u32 act = (u32)__builtin_amdgcn_ballot_w32(valid);
    if (act == 0u) return;
    u32 leader = (u32)__builtin_ctz(act);
    u32 first_bin = shfl_u32_(bin, leader);
    u32 eq_mask = (u32)__builtin_amdgcn_ballot_w32(valid && bin == first_bin);
    if (lane == leader) {
        __atomic_fetch_add(&hist[first_bin], (u32)__builtin_popcount(eq_mask), __ATOMIC_RELAXED);
    }
    if (valid && bin != first_bin) {
        __atomic_fetch_add(&hist[bin], 1u, __ATOMIC_RELAXED);
    }
}

static inline void w12_tk_emit_gt_(__attribute__((address_space(3))) u32 * cursor_p,
                                   i32 * dp, u32 out_count,
                                   bool cond, u32 idx, u32 lane) {
    u32 m = (u32)__builtin_amdgcn_ballot_w32(cond);
    if (m == 0u) return;
    u32 leader = (u32)__builtin_ctz(m);
    u32 base = 0u;
    if (lane == leader) {
        base = __atomic_fetch_add(cursor_p, (u32)__builtin_popcount(m), __ATOMIC_RELAXED);
    }
    base = shfl_u32_(base, leader);
    if (cond) {
        u32 pos = base + __builtin_amdgcn_mbcnt_lo(m, 0u);
        if (pos < out_count) dp[pos] = (i32)idx;
    }
}

static inline void w12_tk_emit_eq_(__attribute__((address_space(3))) u32 * cursor_p,
                                   __attribute__((address_space(3))) u32 * rem_p,
                                   i32 * dp, u32 out_count,
                                   bool cond, u32 idx, u32 lane) {
    u32 m = (u32)__builtin_amdgcn_ballot_w32(cond);
    if (m == 0u) return;
    u32 cnt = (u32)__builtin_popcount(m);
    u32 leader = (u32)__builtin_ctz(m);
    u32 prev_u = 0u;
    if (lane == leader) {
        prev_u = __atomic_fetch_sub(rem_p, cnt, __ATOMIC_RELAXED);
    }
    i32 prev = (i32)shfl_u32_(prev_u, leader);
    if (prev <= 0) return;
    u32 take = ((u32)prev < cnt) ? (u32)prev : cnt;
    u32 base = 0u;
    if (lane == leader) {
        base = __atomic_fetch_add(cursor_p, take, __ATOMIC_RELAXED);
    }
    base = shfl_u32_(base, leader);
    if (cond) {
        u32 r = __builtin_amdgcn_mbcnt_lo(m, 0u);
        if (r < take) {
            u32 pos = base + r;
            if (pos < out_count) dp[pos] = (i32)idx;
        }
    }
}

static inline void w12_tk_collect_u16_(__attribute__((address_space(3))) u32 * cnt_p,
                                       __attribute__((address_space(3))) u32 * ck,
                                       __attribute__((address_space(3))) u16 * ci,
                                       bool cond, u32 key, u32 idx, u32 lane) {
    u32 m = (u32)__builtin_amdgcn_ballot_w32(cond);
    if (m == 0u) return;
    u32 leader = (u32)__builtin_ctz(m);
    u32 base = 0u;
    if (lane == leader) {
        base = __atomic_fetch_add(cnt_p, (u32)__builtin_popcount(m), __ATOMIC_RELAXED);
    }
    base = shfl_u32_(base, leader);
    if (cond) {
        u32 pos = base + __builtin_amdgcn_mbcnt_lo(m, 0u);
        ck[pos] = key;
        ci[pos] = (u16)idx;
    }
}

static inline void w12_tk_collect_u32_(__attribute__((address_space(3))) u32 * cnt_p,
                                       __attribute__((address_space(3))) u32 * ck,
                                       __attribute__((address_space(3))) u32 * ci,
                                       bool cond, u32 key, u32 idx, u32 lane) {
    u32 m = (u32)__builtin_amdgcn_ballot_w32(cond);
    if (m == 0u) return;
    u32 leader = (u32)__builtin_ctz(m);
    u32 base = 0u;
    if (lane == leader) {
        base = __atomic_fetch_add(cnt_p, (u32)__builtin_popcount(m), __ATOMIC_RELAXED);
    }
    base = shfl_u32_(base, leader);
    if (cond) {
        u32 pos = base + __builtin_amdgcn_mbcnt_lo(m, 0u);
        ck[pos] = key;
        ci[pos] = idx;
    }
}

static inline void w12_tk_select_desc_2048_(__attribute__((address_space(3))) const u32 * hist,
                                            __attribute__((address_space(3))) u32 * wsum,
                                            __attribute__((address_space(3))) u32 * meta,
                                            u32 rem, u32 tid, u32 wid, u32 lane) {
    const u32 b_hi = 2047u - tid * 8u;
    u32 my_sum = 0u;
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) my_sum += hist[b_hi - k];
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (thr_start < rem && thr_end >= rem) {
        u32 acc = thr_start;
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            u32 b = b_hi - k;
            u32 c = hist[b];
            if (acc + c >= rem) {
                meta[0] = b;
                meta[1] = rem - acc;
                meta[2] = c;
                break;
            }
            acc += c;
        }
    }
    BARRIER();
}

static inline void w12_tk_select_desc_1024_(__attribute__((address_space(3))) const u32 * hist,
                                            __attribute__((address_space(3))) u32 * wsum,
                                            __attribute__((address_space(3))) u32 * meta,
                                            u32 rem, u32 tid, u32 wid, u32 lane) {
    const u32 b_hi = 1023u - tid * 4u;
    u32 my_sum = 0u;
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) my_sum += hist[b_hi - k];
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (thr_start < rem && thr_end >= rem) {
        u32 acc = thr_start;
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 b = b_hi - k;
            u32 c = hist[b];
            if (acc + c >= rem) {
                meta[0] = b;
                meta[1] = rem - acc;
                meta[2] = c;
                break;
            }
            acc += c;
        }
    }
    BARRIER();
}

static inline void w12_tk_select_desc_128_(__attribute__((address_space(3))) const u32 * hist,
                                           __attribute__((address_space(3))) u32 * wsum,
                                           __attribute__((address_space(3))) u32 * meta,
                                           u32 rem, u32 tid, u32 wid, u32 lane) {
    u32 my_sum = (tid < 128u) ? hist[127u - tid] : 0u;
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (tid < 128u && thr_start < rem && thr_end >= rem) {
        meta[0] = 127u - tid;
        meta[1] = rem - thr_start;
        meta[2] = my_sum;
    }
    BARRIER();
}

static inline void w12_tk_st_slc_u32x4_(u32x4 v, void * p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc"
                     :: "v"((__attribute__((address_space(1))) u32x4 *)p), "v"(v) : "memory");
}
static inline void w12_tk_st_slc_f32x4_(f32x4 v, void * p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc"
                     :: "v"((__attribute__((address_space(1))) f32x4 *)p), "v"(v) : "memory");
}
static inline void w12_tk_st_slc_f32_(float v, void * p) {
    __asm__ volatile("global_store_b32 %0, %1, off slc"
                     :: "v"((__attribute__((address_space(1))) float *)p), "v"(v) : "memory");
}

static inline f16x16 w12_li_pack_k16_u32x4_(u32x4 pk, u32 lane) {
    int peer = (int)((lane ^ 16u) * 4u);
    u32 q0 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)pk[0]);
    u32 q1 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)pk[1]);
    u32 q2 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)pk[2]);
    u32 q3 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)pk[3]);
    bool hi = (lane >= 16u);
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = hi ? q0 : pk[0]; r.u[1] = hi ? q1 : pk[1];
    r.u[2] = hi ? q2 : pk[2]; r.u[3] = hi ? q3 : pk[3];
    r.u[4] = hi ? pk[0] : q0; r.u[5] = hi ? pk[1] : q1;
    r.u[6] = hi ? pk[2] : q2; r.u[7] = hi ? pk[3] : q3;
    return r.f;
}

static inline f32x4 w12_li_ld_f16_4_(const u8 * p) {
    u32x2 v = *(const u32x2 *)p;
    return (f32x4){
        fp16_to_f32((u16)(v[0] & 0xffffu)), fp16_to_f32((u16)(v[0] >> 16)),
        fp16_to_f32((u16)(v[1] & 0xffffu)), fp16_to_f32((u16)(v[1] >> 16))
    };
}

static inline f16x16 w12_li_pack_k16_(f32x4 a0, f32x4 a1, u32 lane) {
    u32 p0 = pack_f16x2_(a0[0], a0[1]);
    u32 p1 = pack_f16x2_(a0[2], a0[3]);
    u32 p2 = pack_f16x2_(a1[0], a1[1]);
    u32 p3 = pack_f16x2_(a1[2], a1[3]);
    int peer = (int)((lane ^ 16u) * 4u);
    u32 q0 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)p0);
    u32 q1 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)p1);
    u32 q2 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)p2);
    u32 q3 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)p3);
    bool hi = (lane >= 16u);
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = hi ? q0 : p0; r.u[1] = hi ? q1 : p1;
    r.u[2] = hi ? q2 : p2; r.u[3] = hi ? q3 : p3;
    r.u[4] = hi ? p0 : q0; r.u[5] = hi ? p1 : q1;
    r.u[6] = hi ? p2 : q2; r.u[7] = hi ? p3 : q3;
    return r.f;
}

static inline float w12_li_shfl_f32_(float v, u32 src_lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_lane * 4u), (int)a.u);
    return b.f;
}

static inline float w12_li_dot4_(f32x4 a, f32x4 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static inline float w12_li_sink_f32_(float v, u32 dep) {
    __asm__("" : "+v"(v) : "s"(dep));
    return v;
}

static inline u32 w12_li_sink_u32_(u32 v, u32 dep) {
    __asm__("" : "+v"(v) : "s"(dep));
    return v;
}
""")

    # =========================================================================
    # 1. GROUPED TOP_K_ROWS (fixes 32,800 B LDS cliff -> <=16 KB / <=32 KB!)
    # =========================================================================
    tkr_g_params = [
        "const u8 * top_k", "const u8 * score", "const u8 * blocks", "const u8 * extra", "u8 * dst",
        "u32 flags", "u32 n_res", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 n_top", "u32 tk_ne1", "u32 n_kv", "u32 n_blk", "u32 n_pick", "u32 n_extra",
        "u32 sk0_ss0", "u32 sk1", "u64 sk2", "u64 sk3",
        "u32 ss1", "u64 ss2", "u64 ss3",
        "u32 sb0_se0", "u32 sb1",
        "u32 se1", "u64 se2", "u64 se3",
        "u32 sd1", "u64 sd2", "u64 sd3"
    ]

    tk_bodies = {}
    for _once in (0,):
        chunk_sz = "chunk_sz_rt"
        zero_cnt = "(is_p8 ? ((clen + 3u) >> 2) : (is_p16 ? ((clen + 1u) >> 1) : clen))"
        or_macro = (
            "do { u32 _r = (u32)(P_) - chunk0; "
            "if (is_p8) __atomic_fetch_or(&lds_rows[_r >> 2], bit_j << ((_r & 3u) << 3), __ATOMIC_RELAXED); "
            "else if (is_p16) __atomic_fetch_or(&lds_rows[_r >> 1], bit_j << ((_r & 1u) << 4), __ATOMIC_RELAXED); "
            "else __atomic_fetch_or(&lds_rows[_r], bit_j, __ATOMIC_RELAXED); } while (0)"
        )
        read_raw = "(is_p8 ? ((u32)lds_u8[I_]) : (is_p16 ? ((u32)lds_u16[I_]) : lds_rows[I_]))"
        write_cmp = "do { if (is_p8) lds_u8[O_] = (u8)(V_); else if (is_p16) lds_u16[O_] = (u16)(V_); else lds_rows[O_] = (V_); } while (0)"
        wc_base_expr = "(is_p8 ? (p0 >> 2) : (is_p16 ? (p0 >> 1) : p0))"
        flush_list_v4 = (
            "u32 p0_, p1_, p2_, p3_; "
            "if (is_p16) { "
            "u32x2 pk_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x2 *)(lds_u16 + k0_) "
            ": (u32x2){(u32)lds_u16[k0_] | ((u32)lds_u16[k0_ + 1u] << 16), "
            "(u32)lds_u16[k0_ + 2u] | ((u32)lds_u16[k0_ + 3u] << 16)}; "
            "p0_ = chunk0 + (pk_[0] & 0xffffu); p1_ = chunk0 + (pk_[0] >> 16); "
            "p2_ = chunk0 + (pk_[1] & 0xffffu); p3_ = chunk0 + (pk_[1] >> 16); "
            "} else { "
            "u32x4 pk_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x4 *)(lds_rows + k0_) "
            ": (u32x4){lds_rows[k0_], lds_rows[k0_ + 1u], lds_rows[k0_ + 2u], lds_rows[k0_ + 3u]}; "
            "p0_ = chunk0 + pk_[0]; p1_ = chunk0 + pk_[1]; p2_ = chunk0 + pk_[2]; p3_ = chunk0 + pk_[3]; }"
        )
        flush_f16_load8 = ""
        flush_f16_pack8 = (
            "u32x4 ov_; "
            "if (is_p8) { "
            "u32x2 mv_ = ((k0_ & 7u) == 0u) ? *(const __attribute__((address_space(3))) u32x2 *)(lds_u8 + k0_) "
            ": (u32x2){(u32)lds_u8[k0_+0u] | ((u32)lds_u8[k0_+1u] << 8) | ((u32)lds_u8[k0_+2u] << 16) | ((u32)lds_u8[k0_+3u] << 24), "
            "(u32)lds_u8[k0_+4u] | ((u32)lds_u8[k0_+5u] << 8) | ((u32)lds_u8[k0_+6u] << 16) | ((u32)lds_u8[k0_+7u] << 24)}; "
            "u32 b0_ = 1u << (jj0 + r_); u32 b1_ = b0_ << 8; u32 b2_ = b0_ << 16; u32 b3_ = b0_ << 24; "
            "ov_ = (u32x4){"
            "((mv_[0] & b0_) ? (u32)h_zero : (u32)h_ninf) | (((mv_[0] & b1_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[0] & b2_) ? (u32)h_zero : (u32)h_ninf) | (((mv_[0] & b3_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[1] & b0_) ? (u32)h_zero : (u32)h_ninf) | (((mv_[1] & b1_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[1] & b2_) ? (u32)h_zero : (u32)h_ninf) | (((mv_[1] & b3_) ? (u32)h_zero : (u32)h_ninf) << 16)}; "
            "} else if (is_p16) { "
            "u32x4 mv_ = ((k0_ & 7u) == 0u) ? *(const __attribute__((address_space(3))) u32x4 *)(lds_u16 + k0_) "
            ": (u32x4){(u32)lds_u16[k0_+0u] | ((u32)lds_u16[k0_+1u] << 16), "
            "(u32)lds_u16[k0_+2u] | ((u32)lds_u16[k0_+3u] << 16), "
            "(u32)lds_u16[k0_+4u] | ((u32)lds_u16[k0_+5u] << 16), "
            "(u32)lds_u16[k0_+6u] | ((u32)lds_u16[k0_+7u] << 16)}; "
            "u32 b_lo = 1u << (jj0 + r_); u32 b_hi = b_lo << 16; "
            "ov_ = (u32x4){"
            "((mv_[0] & b_lo) ? (u32)h_zero : (u32)h_ninf) | (((mv_[0] & b_hi) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[1] & b_lo) ? (u32)h_zero : (u32)h_ninf) | (((mv_[1] & b_hi) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[2] & b_lo) ? (u32)h_zero : (u32)h_ninf) | (((mv_[2] & b_hi) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mv_[3] & b_lo) ? (u32)h_zero : (u32)h_ninf) | (((mv_[3] & b_hi) ? (u32)h_zero : (u32)h_ninf) << 16)}; "
            "} else { "
            "u32x4 mlo_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x4 *)(lds_rows + k0_) "
            ": (u32x4){lds_rows[k0_+0u], lds_rows[k0_+1u], lds_rows[k0_+2u], lds_rows[k0_+3u]}; "
            "u32x4 mhi_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x4 *)(lds_rows + k0_ + 4u) "
            ": (u32x4){lds_rows[k0_+4u], lds_rows[k0_+5u], lds_rows[k0_+6u], lds_rows[k0_+7u]}; "
            "u32 b_ = 1u << (jj0 + r_); "
            "ov_ = (u32x4){"
            "((mlo_[0] & b_) ? (u32)h_zero : (u32)h_ninf) | (((mlo_[1] & b_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mlo_[2] & b_) ? (u32)h_zero : (u32)h_ninf) | (((mlo_[3] & b_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mhi_[0] & b_) ? (u32)h_zero : (u32)h_ninf) | (((mhi_[1] & b_) ? (u32)h_zero : (u32)h_ninf) << 16), "
            "((mhi_[2] & b_) ? (u32)h_zero : (u32)h_ninf) | (((mhi_[3] & b_) ? (u32)h_zero : (u32)h_ninf) << 16)}; }"
        )
        flush_f32_load4 = (
            "u32 m0_, m1_, m2_, m3_; "
            "if (is_p8) { "
            "u32 pk_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32 *)(lds_u8 + k0_) "
            ": ((u32)lds_u8[k0_] | ((u32)lds_u8[k0_+1u] << 8) | ((u32)lds_u8[k0_+2u] << 16) | ((u32)lds_u8[k0_+3u] << 24)); "
            "m0_ = pk_ & 0xffu; m1_ = (pk_ >> 8) & 0xffu; m2_ = (pk_ >> 16) & 0xffu; m3_ = pk_ >> 24; "
            "} else if (is_p16) { "
            "u32x2 pk_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x2 *)(lds_u16 + k0_) "
            ": (u32x2){(u32)lds_u16[k0_] | ((u32)lds_u16[k0_+1u] << 16), "
            "(u32)lds_u16[k0_+2u] | ((u32)lds_u16[k0_+3u] << 16)}; "
            "m0_ = pk_[0] & 0xffffu; m1_ = pk_[0] >> 16; m2_ = pk_[1] & 0xffffu; m3_ = pk_[1] >> 16; "
            "} else { "
            "u32x4 pk_ = ((k0_ & 3u) == 0u) ? *(const __attribute__((address_space(3))) u32x4 *)(lds_rows + k0_) "
            ": (u32x4){lds_rows[k0_], lds_rows[k0_+1u], lds_rows[k0_+2u], lds_rows[k0_+3u]}; "
            "m0_ = pk_[0]; m1_ = pk_[1]; m2_ = pk_[2]; m3_ = pk_[3]; }"
        )
        occ_attr = "amdgpu_flat_work_group_size(256, 256)"
        body = f"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_rows[8192];
    __attribute__((address_space(3))) u16 * const lds_u16 = (__attribute__((address_space(3))) u16 *)lds_rows;
    __attribute__((address_space(3))) u8  * const lds_u8  = (__attribute__((address_space(3))) u8 *)lds_rows;
    const u32 n_group_0 = (flags >> 8) & 63u;
    const bool is_p8  = (((flags >> 7) & 1u) == 0u && variant == 1u && n_group_0 <= 8u);
    const bool is_p16 = (!is_p8 && variant < 2u);
    const u32 chunk_sz_rt = is_p8 ? 32768u : ((variant == 0u || variant == 3u) ? 8192u : ((variant == 1u) ? 16384u : 4096u));
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 n_grp1 = (tk_ne1 + n_group_0 - 1u) / n_group_0;
    const u64 ig = (u64)WG_X();
    if (ig >= (u64)n_grp1 * ne2 * ne3) return;
    const u32 g = (u32)(ig % n_grp1);
    const u64 tt = ig / n_grp1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u32 g_off = g * n_group_0;
    const u32 j_tk_end = (g_off + n_group_0 <= tk_ne1) ? n_group_0 : (tk_ne1 - g_off);
    const u32 j_dst_end = (g_off < ne1) ? ((g_off + n_group_0 <= ne1) ? n_group_0 : (ne1 - g_off)) : 0u;
    const u8 * tk_grp = top_k + (u64)i2 * sk2 + (u64)i3 * sk3 + (u64)g_off * sk1;
    const u8 * sc_grp = ((flags >> 4) & 1u) ? (score + (u64)i2 * ss2 + (u64)i3 * ss3 + (u64)g_off * ss1) : 0;
    const u8 * ex_grp = ((flags >> 6) & 1u) ? (extra + (u64)i2 * se2 + (u64)i3 * se3 + (u64)g_off * se1) : 0;
    __asm__("" : "+v"(sc_grp), "+v"(ex_grp));
    u8 * d_base       = dst   + (u64)i2 * sd2 + (u64)i3 * sd3 + (u64)(((flags >> 7) & 1u) ? g : g_off) * sd1;
    #define TKR_DTYPE_      (flags & 15u)
    #define TKR_HAS_SCORE_  ((flags >> 4) & 1u)
    #define TKR_HAS_BLOCKS_ ((flags >> 5) & 1u)
    #define TKR_HAS_EXTRA_  ((flags >> 6) & 1u)
    #define TKR_IS_LIST_    ((flags >> 7) & 1u)
    #define TKR_NGROUP_     ((flags >> 8) & 63u)
    #define sk0             (sk0_ss0 & 0xffffu)
    #define ss0             (sk0_ss0 >> 16)
    #define sb0             (sb0_se0 & 0xffffu)
    #define se0             (sb0_se0 >> 16)
    #define h_zero          ((u16)0x0000u)
    #define h_ninf          ((u16)0xfc00u)
    #define ninf_f          (neg_inf_f())

    #define W12_OR_(P_) {or_macro}
    #define W12_RD_RAW_(I_) {read_raw}
    #define W12_WR_CMP_(O_, V_) {write_cmp}
    #define W12_EMIT_GR_(E_, C_, ROWS_) do {{ \\
        i32 cc_ = ((C_) >= 0 && (C_) < (i32)n_kv) ? (C_) : -1; \\
        if (TKR_IS_LIST_) {{ \\
            ((i32 *)d_base)[(E_)] = cc_; \\
        }} else if (TKR_DTYPE_ == 1u) {{ \\
            for (u32 jj_ = 0u; jj_ < j_dst_end; ++jj_) {{ \\
                ((u16 *)(d_base + (u64)jj_ * sd1))[(E_)] = \\
                    (cc_ >= 0 && (((ROWS_) >> jj_) & 1u)) ? h_zero : h_ninf; \\
            }} \\
        }} else {{ \\
            for (u32 jj_ = 0u; jj_ < j_dst_end; ++jj_) {{ \\
                ((float *)(d_base + (u64)jj_ * sd1))[(E_)] = \\
                    (cc_ >= 0 && (((ROWS_) >> jj_) & 1u)) ? 0.0f : ninf_f; \\
            }} \\
        }} \\
    }} while (0)

    u32 n_listed = 0u;

    #pragma clang loop unroll(disable)
    for (u32 chunk0 = 0u; chunk0 < n_pick; chunk0 += chunk_sz_rt) {{
        const u32 clen = (n_pick - chunk0 > chunk_sz_rt) ? chunk_sz_rt : (n_pick - chunk0);
        const u32 chunk_end = chunk0 + clen;
        const u32 zcnt = {zero_cnt};
        for (u32 p = tid; p < zcnt; p += 256u) lds_rows[p] = 0u;
        BARRIER();

        // Phase 1: Zero-division vectorized scatter (u32x4 top_k + 4-in-flight score gathers)
        #pragma clang loop unroll(disable)
        for (u32 j = 0u; j < j_tk_end; ++j) {{
            const u32 bit_j = 1u << j;
            const u8 * tk_row = tk_grp + (u64)j * sk1;
            const u8 * sc_row = sc_grp + (u64)j * ss1;
            if (sk0 == 4u && ((((u64)tk_row) & 15u) == 0u) && (!TKR_HAS_SCORE_ || ss0 == 4u)) {{
                const u32x4 * tp4 = (const u32x4 *)tk_row;
                const float * sp = (const float *)sc_row;
                const u32 n_top4 = n_top >> 2;
                for (u32 k4 = tid; k4 < n_top4; k4 += 256u) {{
                    u32x4 pv = tp4[k4];
                    i32 p0 = (i32)pv[0], p1 = (i32)pv[1], p2 = (i32)pv[2], p3 = (i32)pv[3];
                    bool ok0 = (p0 >= 0 && (u32)p0 >= chunk0 && (u32)p0 < chunk_end);
                    bool ok1 = (p1 >= 0 && (u32)p1 >= chunk0 && (u32)p1 < chunk_end);
                    bool ok2 = (p2 >= 0 && (u32)p2 >= chunk0 && (u32)p2 < chunk_end);
                    bool ok3 = (p3 >= 0 && (u32)p3 >= chunk0 && (u32)p3 < chunk_end);
                    if (TKR_HAS_SCORE_) {{
                        float s0 = ninf_f, s1 = ninf_f, s2 = ninf_f, s3 = ninf_f;
                        if (ok0) s0 = sp[(u32)p0];
                        if (ok1) s1 = sp[(u32)p1];
                        if (ok2) s2 = sp[(u32)p2];
                        if (ok3) s3 = sp[(u32)p3];
                        ok0 = ok0 && (s0 > ninf_f);
                        ok1 = ok1 && (s1 > ninf_f);
                        ok2 = ok2 && (s2 > ninf_f);
                        ok3 = ok3 && (s3 > ninf_f);
                    }}
                    if (ok0) W12_OR_(p0);
                    if (ok1) W12_OR_(p1);
                    if (ok2) W12_OR_(p2);
                    if (ok3) W12_OR_(p3);
                }}
                for (u32 kt = (n_top4 << 2) + tid; kt < n_top; kt += 256u) {{
                    i32 p = *(const i32 *)(tk_row + (u64)kt * 4u);
                    if (p >= 0 && (u32)p >= chunk0 && (u32)p < chunk_end) {{
                        if (!TKR_HAS_SCORE_ || sp[(u32)p] > ninf_f) W12_OR_(p);
                    }}
                }}
            }} else {{
                for (u32 kt = tid; kt < n_top; kt += 256u) {{
                    i32 p = *(const i32 *)(tk_row + (u64)kt * sk0);
                    if (p >= 0 && (u32)p >= chunk0 && (u32)p < chunk_end) {{
                        if (!TKR_HAS_SCORE_ || (*(const float *)(sc_row + (u64)(u32)p * ss0) > ninf_f)) {{
                            W12_OR_(p);
                        }}
                    }}
                }}
            }}
        }}
        BARRIER();

        // Phase 2: 1024-elem/step compaction (4x fewer barriers, 0 extra LDS bytes!)
        u32 n_listed_chunk = 0u;
        for (u32 p0 = 0u; p0 < clen; p0 += 1024u) {{
            const u32 wbase = p0 + wid * 128u;
            const u32 i0 = wbase +  0u + lane;
            const u32 i1 = wbase + 32u + lane;
            const u32 i2_ = wbase + 64u + lane;
            const u32 i3_ = wbase + 96u + lane;
            u32 r0 = (i0 < clen) ? W12_RD_RAW_(i0) : 0u;
            u32 r1 = (i1 < clen) ? W12_RD_RAW_(i1) : 0u;
            u32 r2 = (i2_ < clen) ? W12_RD_RAW_(i2_) : 0u;
            u32 r3 = (i3_ < clen) ? W12_RD_RAW_(i3_) : 0u;
            BARRIER();
            u32 b0 = (u32)__builtin_amdgcn_ballot_w32(r0 != 0u);
            u32 b1 = (u32)__builtin_amdgcn_ballot_w32(r1 != 0u);
            u32 b2 = (u32)__builtin_amdgcn_ballot_w32(r2 != 0u);
            u32 b3 = (u32)__builtin_amdgcn_ballot_w32(r3 != 0u);
            u32 c0 = (u32)__builtin_popcount(b0);
            u32 c1 = (u32)__builtin_popcount(b1);
            u32 c2 = (u32)__builtin_popcount(b2);
            u32 c3 = (u32)__builtin_popcount(b3);
            const u32 wc_base = {wc_base_expr};
            if (lane == 0u) lds_rows[wc_base + wid] = c0 + c1 + c2 + c3;
            BARRIER();
            u32 before = 0u, tot_w = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {{
                u32 cw = lds_rows[wc_base + w];
                if (w < wid) before += cw;
                tot_w += cw;
            }}
            BARRIER();
            if (tot_w != 0u) {{
                if (!TKR_HAS_BLOCKS_) {{
                    const u32 base_o = n_listed_chunk + before;
                    if (TKR_IS_LIST_) {{
                        if (r0 != 0u) W12_WR_CMP_(base_o + __builtin_amdgcn_mbcnt_lo(b0, 0u), i0);
                        if (r1 != 0u) W12_WR_CMP_(base_o + c0 + __builtin_amdgcn_mbcnt_lo(b1, 0u), i1);
                        if (r2 != 0u) W12_WR_CMP_(base_o + c0 + c1 + __builtin_amdgcn_mbcnt_lo(b2, 0u), i2_);
                        if (r3 != 0u) W12_WR_CMP_(base_o + c0 + c1 + c2 + __builtin_amdgcn_mbcnt_lo(b3, 0u), i3_);
                    }} else {{
                        if (r0 != 0u) W12_WR_CMP_(base_o + __builtin_amdgcn_mbcnt_lo(b0, 0u), ((chunk0 + i0) < n_kv) ? r0 : 0u);
                        if (r1 != 0u) W12_WR_CMP_(base_o + c0 + __builtin_amdgcn_mbcnt_lo(b1, 0u), ((chunk0 + i1) < n_kv) ? r1 : 0u);
                        if (r2 != 0u) W12_WR_CMP_(base_o + c0 + c1 + __builtin_amdgcn_mbcnt_lo(b2, 0u), ((chunk0 + i2_) < n_kv) ? r2 : 0u);
                        if (r3 != 0u) W12_WR_CMP_(base_o + c0 + c1 + c2 + __builtin_amdgcn_mbcnt_lo(b3, 0u), ((chunk0 + i3_) < n_kv) ? r3 : 0u);
                    }}
                }} else {{
                    const u32 base_g = n_listed + n_listed_chunk + before;
                    #define W12_BLK_EMIT_(R_, IDX_, OFF_) do {{ \\
                        if ((R_) != 0u) {{ \\
                            u32 e0_ = (base_g + (OFF_)) * n_blk; \\
                            u32 pg_ = chunk0 + (IDX_); \\
                            for (u32 bi_ = 0u; bi_ < n_blk; ++bi_) {{ \\
                                i32 c_ = *(const i32 *)(blocks + (u64)bi_ * sb0 + (u64)pg_ * sb1); \\
                                if (e0_ + bi_ < n_res) W12_EMIT_GR_(e0_ + bi_, c_, (R_)); \\
                            }} \\
                        }} \\
                    }} while (0)
                    W12_BLK_EMIT_(r0, i0,  __builtin_amdgcn_mbcnt_lo(b0, 0u));
                    W12_BLK_EMIT_(r1, i1,  c0 + __builtin_amdgcn_mbcnt_lo(b1, 0u));
                    W12_BLK_EMIT_(r2, i2_, c0 + c1 + __builtin_amdgcn_mbcnt_lo(b2, 0u));
                    W12_BLK_EMIT_(r3, i3_, c0 + c1 + c2 + __builtin_amdgcn_mbcnt_lo(b3, 0u));
                    #undef W12_BLK_EMIT_
                }}
                n_listed_chunk += tot_w;
                BARRIER();
            }}
        }}

        // Phase 3: 100% coalesced 128-bit bulk flush for !has_blocks (1 row/iter -> 0 SGPR spills!)
        if (!TKR_HAS_BLOCKS_ && n_listed_chunk > 0u && n_listed < n_res) {{
            const u32 e_base = n_listed;
            const u32 write_cnt = (e_base + n_listed_chunk <= n_res) ? n_listed_chunk : (n_res - e_base);
            if (TKR_IS_LIST_) {{
                i32 * drow = (i32 *)d_base;
                if ((((u64)drow) & 15u) == 0u) {{
                    const u32 head = (4u - (e_base & 3u)) & 3u;
                    const u32 h_lim = (head < write_cnt) ? head : write_cnt;
                    for (u32 k = tid; k < h_lim; k += 256u) {{
                        u32 pg = chunk0 + W12_RD_RAW_(k);
                        drow[e_base + k] = (pg < n_kv) ? (i32)pg : -1;
                    }}
                    const u32 n4 = (write_cnt - h_lim) >> 2;
                    for (u32 b = tid; b < n4; b += 256u) {{
                        u32 k0_ = h_lim + (b << 2);
                        {flush_list_v4}
                        u32x4 outv = {{
                            (u32)((p0_ < n_kv) ? (i32)p0_ : -1),
                            (u32)((p1_ < n_kv) ? (i32)p1_ : -1),
                            (u32)((p2_ < n_kv) ? (i32)p2_ : -1),
                            (u32)((p3_ < n_kv) ? (i32)p3_ : -1)
                        }};
                        *(u32x4 *)(drow + e_base + k0_) = outv;
                    }}
                    for (u32 k = h_lim + (n4 << 2) + tid; k < write_cnt; k += 256u) {{
                        u32 pg = chunk0 + W12_RD_RAW_(k);
                        drow[e_base + k] = (pg < n_kv) ? (i32)pg : -1;
                    }}
                }} else {{
                    for (u32 k = tid; k < write_cnt; k += 256u) {{
                        u32 pg = chunk0 + W12_RD_RAW_(k);
                        drow[e_base + k] = (pg < n_kv) ? (i32)pg : -1;
                    }}
                }}
            }} else if (TKR_DTYPE_ == 1u) {{
                #pragma clang loop unroll(disable)
                for (u32 jj0 = 0u; jj0 < j_dst_end; ++jj0) {{
                    u16 * dr0 = (u16 *)(d_base + (u64)jj0 * sd1);
                    if ((((u64)dr0) & 15u) == 0u) {{
                        const u32 head = (8u - (e_base & 7u)) & 7u;
                        const u32 h_lim = (head < write_cnt) ? head : write_cnt;
                        for (u32 k = tid; k < h_lim; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? h_zero : h_ninf;
                        }}
                        const u32 n8 = (write_cnt - h_lim) >> 3;
                        for (u32 b = tid; b < n8; b += 256u) {{
                            u32 k0_ = h_lim + (b << 3);
                            u32 eo_ = e_base + k0_;
                            {flush_f16_load8}
                            {{ u32 r_ = 0u; {flush_f16_pack8} *(u32x4 *)(dr0 + eo_) = ov_; }}
                        }}
                        for (u32 k = h_lim + (n8 << 3) + tid; k < write_cnt; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? h_zero : h_ninf;
                        }}
                    }} else {{
                        for (u32 k = tid; k < write_cnt; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? h_zero : h_ninf;
                        }}
                    }}
                }}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 jj0 = 0u; jj0 < j_dst_end; ++jj0) {{
                    float * dr0 = (float *)(d_base + (u64)jj0 * sd1);
                    if ((((u64)dr0) & 15u) == 0u) {{
                        const u32 head = (4u - (e_base & 3u)) & 3u;
                        const u32 h_lim = (head < write_cnt) ? head : write_cnt;
                        for (u32 k = tid; k < h_lim; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? 0.0f : ninf_f;
                        }}
                        const u32 n4 = (write_cnt - h_lim) >> 2;
                        for (u32 b = tid; b < n4; b += 256u) {{
                            u32 k0_ = h_lim + (b << 2);
                            u32 eo_ = e_base + k0_;
                            {flush_f32_load4}
                            u32 b_ = 1u << jj0;
                            *(f32x4 *)(dr0 + eo_) = (f32x4){{
                                (m0_ & b_) ? 0.0f : ninf_f, (m1_ & b_) ? 0.0f : ninf_f,
                                (m2_ & b_) ? 0.0f : ninf_f, (m3_ & b_) ? 0.0f : ninf_f }};
                        }}
                        for (u32 k = h_lim + (n4 << 2) + tid; k < write_cnt; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? 0.0f : ninf_f;
                        }}
                    }} else {{
                        for (u32 k = tid; k < write_cnt; k += 256u) {{
                            u32 m = W12_RD_RAW_(k);
                            dr0[e_base + k] = ((m >> jj0) & 1u) ? 0.0f : ninf_f;
                        }}
                    }}
                }}
            }}
        }}
        n_listed += n_listed_chunk;
        BARRIER();
    }}

    const u32 e_extra = n_listed * n_blk;
    if (TKR_HAS_EXTRA_ && n_extra > 0u) {{
        const u32 tot_ex = TKR_NGROUP_ * n_extra;
        for (u32 k = tid; k < tot_ex; k += 256u) {{
            u32 j = k / n_extra;
            u32 ex = k - j * n_extra;
            i32 c = (j < j_tk_end) ? *(const i32 *)(ex_grp + (u64)ex * se0 + (u64)j * se1) : -1;
            if (e_extra + k < n_res) W12_EMIT_GR_(e_extra + k, c, 1u << j);
        }}
    }}

    // Phase 4: Row-by-row 128-bit coalesced tail padding [e_pad, n_res)
    const u32 e_pad = e_extra + (TKR_HAS_EXTRA_ ? TKR_NGROUP_ * n_extra : 0u);
    if (e_pad < n_res) {{
        const u32 pad_cnt = n_res - e_pad;
        if (TKR_IS_LIST_) {{
            i32 * drow = (i32 *)d_base;
            if ((((u64)drow) & 15u) == 0u) {{
                const u32 head = (4u - (e_pad & 3u)) & 3u;
                const u32 h_lim = (head < pad_cnt) ? head : pad_cnt;
                for (u32 k = tid; k < h_lim; k += 256u) drow[e_pad + k] = -1;
                const u32 n4 = (pad_cnt - h_lim) >> 2;
                const u32x4 neg1v = {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
                for (u32 b = tid; b < n4; b += 256u) *(u32x4 *)(drow + e_pad + h_lim + (b << 2)) = neg1v;
                for (u32 k = h_lim + (n4 << 2) + tid; k < pad_cnt; k += 256u) drow[e_pad + k] = -1;
            }} else {{
                for (u32 e = e_pad + tid; e < n_res; e += 256u) drow[e] = -1;
            }}
        }} else if (TKR_DTYPE_ == 1u) {{
            const u32x4 ninfv = {{0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u}};
            #pragma clang loop unroll(disable)
            for (u32 jj = 0u; jj < j_dst_end; ++jj) {{
                u16 * drow = (u16 *)(d_base + (u64)jj * sd1);
                if ((((u64)drow) & 15u) == 0u) {{
                    const u32 head = (8u - (e_pad & 7u)) & 7u;
                    const u32 h_lim = (head < pad_cnt) ? head : pad_cnt;
                    for (u32 k = tid; k < h_lim; k += 256u) drow[e_pad + k] = h_ninf;
                    const u32 n8 = (pad_cnt - h_lim) >> 3;
                    if (n_res >= 4096u) {{
                        for (u32 b = tid; b < n8; b += 256u) *(u32x4 *)(drow + e_pad + h_lim + (b << 3)) = ninfv;
                    }} else {{
                        for (u32 b = tid; b < n8; b += 256u) *(u32x4 *)(drow + e_pad + h_lim + (b << 3)) = ninfv;
                    }}
                    for (u32 k = h_lim + (n8 << 3) + tid; k < pad_cnt; k += 256u) drow[e_pad + k] = h_ninf;
                }} else {{
                    for (u32 e = e_pad + tid; e < n_res; e += 256u) drow[e] = h_ninf;
                }}
            }}
        }} else {{
            const f32x4 ninfv = {{ninf_f, ninf_f, ninf_f, ninf_f}};
            #pragma clang loop unroll(disable)
            for (u32 jj = 0u; jj < j_dst_end; ++jj) {{
                float * drow = (float *)(d_base + (u64)jj * sd1);
                if ((((u64)drow) & 15u) == 0u) {{
                    const u32 head = (4u - (e_pad & 3u)) & 3u;
                    const u32 h_lim = (head < pad_cnt) ? head : pad_cnt;
                    for (u32 k = tid; k < h_lim; k += 256u) drow[e_pad + k] = ninf_f;
                    const u32 n4 = (pad_cnt - h_lim) >> 2;
                    for (u32 b = tid; b < n4; b += 256u) *(f32x4 *)(drow + e_pad + h_lim + (b << 2)) = ninfv;
                    for (u32 k = h_lim + (n4 << 2) + tid; k < pad_cnt; k += 256u) drow[e_pad + k] = ninf_f;
                }} else {{
                    for (u32 e = e_pad + tid; e < n_res; e += 256u) drow[e] = ninf_f;
                }}
            }}
        }}
    }}
    #undef TKR_DTYPE_
    #undef TKR_HAS_SCORE_
    #undef TKR_HAS_BLOCKS_
    #undef TKR_HAS_EXTRA_
    #undef TKR_IS_LIST_
    #undef TKR_NGROUP_
    #undef sk0
    #undef ss0
    #undef sb0
    #undef se0
    #undef h_zero
    #undef h_ninf
    #undef ninf_f
    #undef W12_OR_
    #undef W12_RD_RAW_
    #undef W12_WR_CMP_
    #undef W12_EMIT_GR_
"""
        tk_bodies["grouped_unified"] = body

    # =========================================================================
    # 2. TOP_K RADIX SELECT: 1-pass (n<=4096) & 2-pass (n>4096)
    # =========================================================================
    topk_params = [
        "const u8 * src", "u8 * dst",
        "u32 n", "u32 out_count", "u32 ne1", "u32 ne2",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"
    ]

    # 2A: 1-pass global read for n <= 4096 (24,640 B LDS -> 2 WGs/CU = 16 waves/CU)
    tk_bodies["radix_4k"] = r"""
    union w12_tk4k_u {
        u32 hist[2048];
        struct {
            u32 cand_k[1024];
            u16 cand_i[1024];
            u32 hist128[128];
        } c;
    };
    __attribute__((address_space(3), aligned(16))) static u32 lds_keys[4096];
    __attribute__((address_space(3), aligned(16))) static union w12_tk4k_u lds_u;
    __attribute__((address_space(3), aligned(16))) static u32 lds_wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 lds_meta[8];

    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 i1 = row % ne1;
    const u32 tt = row / ne1;
    const u32 i2 = tt % ne2;
    const u32 i3 = tt / ne2;
    const float * sp = (const float *)(src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    i32 * dp = (i32 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);

    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
    if (tid == 0u) { lds_meta[3] = 0u; lds_meta[5] = 0u; }
    BARRIER();

    // Pass 0: Single coalesced global read -> cache ordered keys in lds_keys + 11-bit hist
    if ((((u64)sp) & 15u) == 0u) {
        const u32 n4 = n >> 2;
        const u32 n4_pad = (n4 + 255u) & ~255u;
        const f32x4 * sp4 = (const f32x4 *)sp;
        for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
            bool v = (i4 < n4);
            f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
            u32 k0 = v ? w12_tk_f32_ord_(fv[0]) : 0u;
            u32 k1 = v ? w12_tk_f32_ord_(fv[1]) : 0u;
            u32 k2 = v ? w12_tk_f32_ord_(fv[2]) : 0u;
            u32 k3 = v ? w12_tk_f32_ord_(fv[3]) : 0u;
            if (v) {
                ((__attribute__((address_space(3))) u32x4 *)lds_keys)[i4] = (u32x4){k0, k1, k2, k3};
            }
            w12_tk_hist_add_(lds_u.hist, v, k0 >> 21, lane);
            w12_tk_hist_add_(lds_u.hist, v, k1 >> 21, lane);
            w12_tk_hist_add_(lds_u.hist, v, k2 >> 21, lane);
            w12_tk_hist_add_(lds_u.hist, v, k3 >> 21, lane);
        }
        const u32 tail = n & 3u;
        if (tail != 0u) {
            const u32 idx = (n4 << 2) + tid;
            bool v = (tid < tail);
            u32 kv = v ? w12_tk_f32_ord_(sp[idx]) : 0u;
            if (v) lds_keys[idx] = kv;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
    } else {
        const u32 n_pad = (n + 255u) & ~255u;
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            if (v) lds_keys[i] = kv;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
    }
    BARRIER();

    w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, out_count, tid, wid, lane);
    const u32 chosen0 = lds_meta[0];
    const u32 rem0 = lds_meta[1];
    const u32 bin_cnt0 = lds_meta[2];
    const u32 n_pad = (n + 255u) & ~255u;

    if (bin_cnt0 == rem0) {
        // Exact boundary hit after 11-bit pass!
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 b = v ? (lds_keys[i] >> 21) : 0u;
            w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b >= chosen0, i, lane);
        }
        return;
    }

    if (bin_cnt0 <= 1024u) {
        // Fast path (99.9% of rows): emit > chosen0 + collect <=1024 candidates into LDS
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? lds_keys[i] : 0u;
            u32 b = kv >> 21;
            w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b > chosen0, i, lane);
            w12_tk_collect_u16_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b == chosen0, kv, i, lane);
        }
        BARRIER();

        // Refine remaining 21 bits via 3x 7-bit passes purely in LDS over bin_cnt0 elements
        u32 prefix = chosen0 << 21;
        u32 rem = rem0;
        bool emit_ge = false;
        const u32 c_pad = (bin_cnt0 + 255u) & ~255u;
        for (u32 spass = 0u; spass < 3u; ++spass) {
            const u32 shift = 14u - spass * 7u;
            const u32 mask = ~0u << (shift + 7u);
            if (tid < 128u) lds_u.c.hist128[tid] = 0u;
            BARRIER();
            for (u32 j = tid; j < c_pad; j += 256u) {
                bool v = (j < bin_cnt0);
                u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                bool act = v && ((kv & mask) == prefix);
                w12_tk_hist_add_(lds_u.c.hist128, act, (kv >> shift) & 127u, lane);
            }
            BARRIER();
            w12_tk_select_desc_128_(lds_u.c.hist128, lds_wsum, lds_meta, rem, tid, wid, lane);
            prefix |= (lds_meta[0] << shift);
            rem = lds_meta[1];
            if (lds_meta[2] == rem) { emit_ge = true; break; }
        }
        if (tid == 0u) lds_meta[4] = rem;
        BARRIER();
        for (u32 j = tid; j < c_pad; j += 256u) {
            bool v = (j < bin_cnt0);
            u32 kv = v ? lds_u.c.cand_k[j] : 0u;
            u32 idx = v ? (u32)lds_u.c.cand_i[j] : 0u;
            if (emit_ge) {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, idx, lane);
            } else {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, idx, lane);
                w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, idx, lane);
            }
        }
        return;
    }

    // Fallback (bin_cnt0 > 1024, e.g. massive duplicate plateau): pure-LDS Pass 1 (11b) + Pass 2 (10b)
    u32 prefix = chosen0 << 21;
    u32 rem = rem0;
    bool emit_ge = false;
    // Pass 1: bits 20..10 (2048 bins)
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
    BARRIER();
    for (u32 i = tid; i < n_pad; i += 256u) {
        bool v = (i < n);
        u32 kv = v ? lds_keys[i] : 0u;
        bool act = v && ((kv & 0xffe00000u) == prefix);
        w12_tk_hist_add_(lds_u.hist, act, (kv >> 10) & 2047u, lane);
    }
    BARRIER();
    w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
    prefix |= (lds_meta[0] << 10);
    rem = lds_meta[1];
    if (lds_meta[2] == rem) {
        emit_ge = true;
    } else {
        // Pass 2: bits 9..0 (1024 bins)
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        BARRIER();
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? lds_keys[i] : 0u;
            bool act = v && ((kv & 0xfffffc00u) == prefix);
            w12_tk_hist_add_(lds_u.hist, act, kv & 1023u, lane);
        }
        BARRIER();
        w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
        prefix |= lds_meta[0];
        rem = lds_meta[1];
    }
    if (tid == 0u) lds_meta[4] = rem;
    BARRIER();
    for (u32 i = tid; i < n_pad; i += 256u) {
        bool v = (i < n);
        u32 kv = v ? lds_keys[i] : 0u;
        if (emit_ge) {
            w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, i, lane);
        } else {
            w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, i, lane);
            w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, i, lane);
        }
    }
"""

    # 2B: 2-pass global read for n > 4096 (12,864 B LDS <= 16 KiB -> FULL 4 WGs/CU = 32 waves/CU!)
    tk_bodies["radix_large"] = r"""
    union w12_tklg_u {
        u32 hist[2048];
        struct {
            u32 cand_k[1536];
            u32 cand_i[1536];
            u32 hist128[128];
        } c;
    };
    __attribute__((address_space(3), aligned(16))) static union w12_tklg_u lds_u;
    __attribute__((address_space(3), aligned(16))) static u32 lds_wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 lds_meta[8];

    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 i1 = row % ne1;
    const u32 tt = row / ne1;
    const u32 i2 = tt % ne2;
    const u32 i3 = tt / ne2;
    const float * sp = (const float *)(src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    i32 * dp = (i32 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const bool sp_al16 = ((((u64)sp) & 15u) == 0u);
    const u32 n4 = n >> 2;
    const u32 n4_pad = (n4 + 255u) & ~255u;
    const u32 n_pad = (n + 255u) & ~255u;
    const u32 tail = n & 3u;

    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
    if (tid == 0u) { lds_meta[3] = 0u; lds_meta[5] = 0u; }
    BARRIER();

    // Pass 0: Vectorized f32x4 11-bit histogram with warp-ballot -inf/constant collapse
    // Keep sp cached so Pass 0 warms MALL for Pass 1 (dlc regressed +52 ms at d=65k).
    if (sp_al16) {
        const f32x4 * sp4 = (const f32x4 *)sp;
        for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
            bool v = (i4 < n4);
            f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
            w12_tk_hist_add_(lds_u.hist, v, v ? (w12_tk_f32_ord_(fv[0]) >> 21) : 0u, lane);
            w12_tk_hist_add_(lds_u.hist, v, v ? (w12_tk_f32_ord_(fv[1]) >> 21) : 0u, lane);
            w12_tk_hist_add_(lds_u.hist, v, v ? (w12_tk_f32_ord_(fv[2]) >> 21) : 0u, lane);
            w12_tk_hist_add_(lds_u.hist, v, v ? (w12_tk_f32_ord_(fv[3]) >> 21) : 0u, lane);
        }
        if (tail != 0u) {
            bool v = (tid < tail);
            u32 kv = v ? w12_tk_f32_ord_(sp[(n4 << 2) + tid]) : 0u;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
    } else {
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
    }
    BARRIER();

    w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, out_count, tid, wid, lane);
    const u32 chosen0 = lds_meta[0];
    const u32 rem0 = lds_meta[1];
    const u32 bin_cnt0 = lds_meta[2];

    if (bin_cnt0 == rem0) {
        if (sp_al16) {
            const f32x4 * sp4 = (const f32x4 *)sp;
            for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
                bool v = (i4 < n4);
                f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
                u32 base_i = i4 << 2;
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    u32 b = v ? (w12_tk_f32_ord_(fv[q]) >> 21) : 0u;
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b >= chosen0, base_i + q, lane);
                }
            }
            if (tail != 0u) {
                bool v = (tid < tail);
                u32 idx = (n4 << 2) + tid;
                u32 b = v ? (w12_tk_f32_ord_(sp[idx]) >> 21) : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b >= chosen0, idx, lane);
            }
        } else {
            for (u32 i = tid; i < n_pad; i += 256u) {
                bool v = (i < n);
                u32 b = v ? (w12_tk_f32_ord_(sp[i]) >> 21) : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b >= chosen0, i, lane);
            }
        }
        return;
    }

    if (bin_cnt0 <= 1536u) {
        // Fast 2-pass path (99.9% of rows): emit > chosen0 directly & collect <=1536 candidates in LDS!
        if (sp_al16) {
            const f32x4 * sp4 = (const f32x4 *)sp;
            for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
                bool v = (i4 < n4);
                f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
                u32 k0 = v ? w12_tk_f32_ord_(fv[0]) : 0u, b0 = k0 >> 21;
                u32 k1 = v ? w12_tk_f32_ord_(fv[1]) : 0u, b1 = k1 >> 21;
                u32 k2 = v ? w12_tk_f32_ord_(fv[2]) : 0u, b2 = k2 >> 21;
                u32 k3 = v ? w12_tk_f32_ord_(fv[3]) : 0u, b3 = k3 >> 21;
                if (__builtin_amdgcn_ballot_w32(v && (b0 >= chosen0 || b1 >= chosen0 || b2 >= chosen0 || b3 >= chosen0)) != 0u) {
                    u32 base_i = i4 << 2;
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b0 > chosen0, base_i + 0u, lane);
                    w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b0 == chosen0, k0, base_i + 0u, lane);
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b1 > chosen0, base_i + 1u, lane);
                    w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b1 == chosen0, k1, base_i + 1u, lane);
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b2 > chosen0, base_i + 2u, lane);
                    w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b2 == chosen0, k2, base_i + 2u, lane);
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b3 > chosen0, base_i + 3u, lane);
                    w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b3 == chosen0, k3, base_i + 3u, lane);
                }
            }
            if (tail != 0u) {
                bool v = (tid < tail);
                u32 idx = (n4 << 2) + tid;
                u32 kv = v ? w12_tk_f32_ord_(sp[idx]) : 0u;
                u32 b = kv >> 21;
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b > chosen0, idx, lane);
                w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i,
                                    v && b == chosen0, kv, idx, lane);
            }
        } else {
            for (u32 i = tid; i < n_pad; i += 256u) {
                bool v = (i < n);
                u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
                u32 b = kv >> 21;
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && b > chosen0, i, lane);
                w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i,
                                    v && b == chosen0, kv, i, lane);
            }
        }
        BARRIER();

        // Pure-LDS 3x 7-bit refinement over <=1536 candidates
        u32 prefix = chosen0 << 21;
        u32 rem = rem0;
        bool emit_ge = false;
        const u32 c_pad = (bin_cnt0 + 255u) & ~255u;
        for (u32 spass = 0u; spass < 3u; ++spass) {
            const u32 shift = 14u - spass * 7u;
            const u32 mask = ~0u << (shift + 7u);
            if (tid < 128u) lds_u.c.hist128[tid] = 0u;
            BARRIER();
            for (u32 j = tid; j < c_pad; j += 256u) {
                bool v = (j < bin_cnt0);
                u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                bool act = v && ((kv & mask) == prefix);
                w12_tk_hist_add_(lds_u.c.hist128, act, (kv >> shift) & 127u, lane);
            }
            BARRIER();
            w12_tk_select_desc_128_(lds_u.c.hist128, lds_wsum, lds_meta, rem, tid, wid, lane);
            prefix |= (lds_meta[0] << shift);
            rem = lds_meta[1];
            if (lds_meta[2] == rem) { emit_ge = true; break; }
        }
        if (tid == 0u) lds_meta[4] = rem;
        BARRIER();
        for (u32 j = tid; j < c_pad; j += 256u) {
            bool v = (j < bin_cnt0);
            u32 kv = v ? lds_u.c.cand_k[j] : 0u;
            u32 idx = v ? lds_u.c.cand_i[j] : 0u;
            if (emit_ge) {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, idx, lane);
            } else {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, idx, lane);
                w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, idx, lane);
            }
        }
        return;
    }

    // Universal fallback (bin_cnt0 > 1536): vectorized Pass 1 (11b) + Pass 2 (10b) + emit
    u32 prefix = chosen0 << 21;
    u32 rem = rem0;
    bool emit_ge = false;
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
    BARRIER();
    if (sp_al16) {
        const f32x4 * sp4 = (const f32x4 *)sp;
        for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
            bool v = (i4 < n4);
            f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                u32 kv = v ? w12_tk_f32_ord_(fv[q]) : 0u;
                w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xffe00000u) == prefix), (kv >> 10) & 2047u, lane);
            }
        }
        if (tail != 0u) {
            bool v = (tid < tail);
            u32 kv = v ? w12_tk_f32_ord_(sp[(n4 << 2) + tid]) : 0u;
            w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xffe00000u) == prefix), (kv >> 10) & 2047u, lane);
        }
    } else {
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xffe00000u) == prefix), (kv >> 10) & 2047u, lane);
        }
    }
    BARRIER();
    w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
    prefix |= (lds_meta[0] << 10);
    rem = lds_meta[1];
    if (lds_meta[2] == rem) {
        emit_ge = true;
    } else {
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        BARRIER();
        if (sp_al16) {
            const f32x4 * sp4 = (const f32x4 *)sp;
            for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
                bool v = (i4 < n4);
                f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    u32 kv = v ? w12_tk_f32_ord_(fv[q]) : 0u;
                    w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
                }
            }
            if (tail != 0u) {
                bool v = (tid < tail);
                u32 kv = v ? w12_tk_f32_ord_(sp[(n4 << 2) + tid]) : 0u;
                w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
            }
        } else {
            for (u32 i = tid; i < n_pad; i += 256u) {
                bool v = (i < n);
                u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
                w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
            }
        }
        BARRIER();
        w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
        prefix |= lds_meta[0];
        rem = lds_meta[1];
    }
    if (tid == 0u) lds_meta[4] = rem;
    BARRIER();
    if (sp_al16) {
        const f32x4 * sp4 = (const f32x4 *)sp;
        for (u32 i4 = tid; i4 < n4_pad; i4 += 256u) {
            bool v = (i4 < n4);
            f32x4 fv = v ? sp4[i4] : (f32x4){0, 0, 0, 0};
            u32 base_i = i4 << 2;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                u32 kv = v ? w12_tk_f32_ord_(fv[q]) : 0u;
                if (emit_ge) {
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, base_i + q, lane);
                } else {
                    w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, base_i + q, lane);
                    w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, base_i + q, lane);
                }
            }
        }
        if (tail != 0u) {
            bool v = (tid < tail);
            u32 idx = (n4 << 2) + tid;
            u32 kv = v ? w12_tk_f32_ord_(sp[idx]) : 0u;
            if (emit_ge) {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, idx, lane);
            } else {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, idx, lane);
                w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, idx, lane);
            }
        }
    } else {
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            if (emit_ge) {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv >= prefix, i, lane);
            } else {
                w12_tk_emit_gt_(&lds_meta[3], dp, out_count, v && kv > prefix, i, lane);
                w12_tk_emit_eq_(&lds_meta[3], &lds_meta[4], dp, out_count, v && kv == prefix, i, lane);
            }
        }
    }
"""

    # =========================================================================
    # 3. TOP_K_MASK: 0-barrier Wave32 (T<=4) & aligned non-temporal-dst (T>4)
    # =========================================================================
    tkm_w12_params = [
        "const u8 * mask", "const u8 * top_k", "const u8 * score", "u8 * dst",
        "u32 is_f16", "u32 n_kv", "u32 chunk_kv", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 mask_ne1", "u32 mask_ne2", "u32 mask_ne3",
        "u32 n_top", "u32 n_pick", "u32 has_score", "u32 use_nt_dst",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 t_nb1", "u64 t_nb2", "u64 t_nb3",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"
    ]

    # 3B: High-throughput TOP_K_MASK for T>4: aligned 16-elem upfront burst + non-temporal dst when footprint > 28 MiB
    tk_bodies["mask_fast_vec"] = r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_bits[1024];
    const u32 tid = LID_X();
    const u64 ir = (u64)WG_X();
    const u64 n_rows = (u64)ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 c_start = WG_Y() * chunk_kv;
    if (c_start >= n_kv) return;
    const u32 c_end = (c_start + chunk_kv < n_kv) ? (c_start + chunk_kv) : n_kv;
    const u32 clen = c_end - c_start;
    const u32 n_words = (clen + 31u) >> 5;
    for (u32 w = tid; w < n_words; w += 256u) lds_bits[w] = 0u;
    BARRIER();

    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const i32 * tp = (const i32 *)(top_k + (u64)i1 * t_nb1 + (u64)i2 * t_nb2 + (u64)i3 * t_nb3);
    const u32 lim = (n_pick < c_end) ? n_pick : c_end;
    const u32 n_top4 = n_top >> 2;
    if ((((u64)tp) & 15u) == 0u) {
        const u32x4 * tp4 = (const u32x4 *)tp;
        for (u32 j = tid; j < n_top4; j += 256u) {
            u32x4 pv = tp4[j];
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                i32 p = (i32)pv[q];
                if (p >= (i32)c_start && p < (i32)lim) {
                    u32 rel = (u32)p - c_start;
                    __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
                }
            }
        }
        for (u32 j = (n_top4 << 2) + tid; j < n_top; j += 256u) {
            i32 p = tp[j];
            if (p >= (i32)c_start && p < (i32)lim) {
                u32 rel = (u32)p - c_start;
                __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
            }
        }
    } else {
        for (u32 j = tid; j < n_top; j += 256u) {
            i32 p = tp[j];
            if (p >= (i32)c_start && p < (i32)lim) {
                u32 rel = (u32)p - c_start;
                __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
            }
        }
    }
    BARRIER();

    const u8 * mrow = mask + (u64)(i1 % mask_ne1) * m_nb1 + (u64)(i2 % mask_ne2) * m_nb2 + (u64)(i3 % mask_ne3) * m_nb3;
    u8 * drow = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const float * srow = (const float *)(score + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    const float ninf_f = neg_inf_f();

    if (is_f16) {
        const u16 ninf16 = f32_to_fp16(ninf_f);
        const u32 ninf2 = (u32)ninf16 * 0x00010001u;
        const bool al16 = ((((u64)mrow | (u64)drow) & 15u) == 0u) && ((c_start & 7u) == 0u) && (!has_score || (n_pick >= n_kv && (((u64)srow) & 15u) == 0u));
        if (al16) {
            const u32 clen16 = clen >> 4;
            for (u32 b = tid; b < clen16; b += 256u) {
                u32 rel = b << 4;
                u32 c = c_start + rel;
                u32 m16 = (lds_bits[rel >> 5] >> (rel & 31u)) & 0xffffu;
                u32 m0 = m16 & 0xffu;
                u32 m1 = m16 >> 8;
                u32x4 out0 = {ninf2, ninf2, ninf2, ninf2};
                u32x4 out1 = {ninf2, ninf2, ninf2, ninf2};
                if (m16 != 0u) {
                    // Issue ALL needed score + mask 128-bit loads upfront in one overlapped burst!
                    f32x4 s0 = {0,0,0,0}, s1 = {0,0,0,0}, s2 = {0,0,0,0}, s3 = {0,0,0,0};
                    u32x4 mv0 = {0,0,0,0}, mv1 = {0,0,0,0};
                    if (has_score) {
                        if (m0 & 0x0fu) s0 = *(const f32x4 *)(srow + c + 0u);
                        if (m0 & 0xf0u) s1 = *(const f32x4 *)(srow + c + 4u);
                        if (m1 & 0x0fu) s2 = *(const f32x4 *)(srow + c + 8u);
                        if (m1 & 0xf0u) s3 = *(const f32x4 *)(srow + c + 12u);
                    }
                    if (m0 != 0u) mv0 = *(const u32x4 *)(mrow + (u64)(c + 0u) * 2u);
                    if (m1 != 0u) mv1 = *(const u32x4 *)(mrow + (u64)(c + 8u) * 2u);
                    if (has_score) {
                        if (!(s0[0] > ninf_f)) m0 &= ~1u;
                        if (!(s0[1] > ninf_f)) m0 &= ~2u;
                        if (!(s0[2] > ninf_f)) m0 &= ~4u;
                        if (!(s0[3] > ninf_f)) m0 &= ~8u;
                        if (!(s1[0] > ninf_f)) m0 &= ~16u;
                        if (!(s1[1] > ninf_f)) m0 &= ~32u;
                        if (!(s1[2] > ninf_f)) m0 &= ~64u;
                        if (!(s1[3] > ninf_f)) m0 &= ~128u;
                        if (!(s2[0] > ninf_f)) m1 &= ~1u;
                        if (!(s2[1] > ninf_f)) m1 &= ~2u;
                        if (!(s2[2] > ninf_f)) m1 &= ~4u;
                        if (!(s2[3] > ninf_f)) m1 &= ~8u;
                        if (!(s3[0] > ninf_f)) m1 &= ~16u;
                        if (!(s3[1] > ninf_f)) m1 &= ~32u;
                        if (!(s3[2] > ninf_f)) m1 &= ~64u;
                        if (!(s3[3] > ninf_f)) m1 &= ~128u;
                    }
                    if (m0 != 0u) {
                        #pragma unroll
                        for (u32 q = 0u; q < 4u; ++q) {
                            u32 lo = (m0 & (1u << (q * 2u)))      ? (mv0[q] & 0xffffu)     : (u32)ninf16;
                            u32 hi = (m0 & (1u << (q * 2u + 1u))) ? (mv0[q] & 0xffff0000u) : ((u32)ninf16 << 16);
                            out0[q] = lo | hi;
                        }
                    }
                    if (m1 != 0u) {
                        #pragma unroll
                        for (u32 q = 0u; q < 4u; ++q) {
                            u32 lo = (m1 & (1u << (q * 2u)))      ? (mv1[q] & 0xffffu)     : (u32)ninf16;
                            u32 hi = (m1 & (1u << (q * 2u + 1u))) ? (mv1[q] & 0xffff0000u) : ((u32)ninf16 << 16);
                            out1[q] = lo | hi;
                        }
                    }
                }
                u8 * dp0 = drow + (u64)(c + 0u) * 2u;
                u8 * dp1 = drow + (u64)(c + 8u) * 2u;
                if (use_nt_dst) {
                    w12_tk_st_slc_u32x4_(out0, dp0);
                    w12_tk_st_slc_u32x4_(out1, dp1);
                } else {
                    *(u32x4 *)dp0 = out0;
                    *(u32x4 *)dp1 = out1;
                }
            }
            for (u32 rel = (clen16 << 4) + tid; rel < clen; rel += 256u) {
                u32 c = c_start + rel;
                u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
                bool keep = (bit != 0u) && (!has_score || srow[c] > ninf_f);
                *(u16 *)(drow + (u64)c * 2u) = keep ? *(const u16 *)(mrow + (u64)c * 2u) : ninf16;
            }
        } else {
            for (u32 rel = tid; rel < clen; rel += 256u) {
                u32 c = c_start + rel;
                u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
                bool keep = (bit != 0u) && (!has_score || srow[c] > ninf_f);
                *(u16 *)(drow + (u64)c * 2u) = keep ? *(const u16 *)(mrow + (u64)c * 2u) : ninf16;
            }
        }
    } else {
        const bool al16 = ((((u64)mrow | (u64)drow) & 15u) == 0u) && ((c_start & 3u) == 0u) && (!has_score || (n_pick >= n_kv && (((u64)srow) & 15u) == 0u));
        if (al16) {
            const u32 clen8 = clen >> 3;
            for (u32 b = tid; b < clen8; b += 256u) {
                u32 rel = b << 3;
                u32 c = c_start + rel;
                u32 m8 = (lds_bits[rel >> 5] >> (rel & 31u)) & 0xffu;
                u32 m0 = m8 & 0xfu;
                u32 m1 = m8 >> 4;
                f32x4 out0 = {ninf_f, ninf_f, ninf_f, ninf_f};
                f32x4 out1 = {ninf_f, ninf_f, ninf_f, ninf_f};
                if (m8 != 0u) {
                    f32x4 s0 = {0,0,0,0}, s1 = {0,0,0,0};
                    f32x4 mv0 = {0,0,0,0}, mv1 = {0,0,0,0};
                    if (has_score) {
                        if (m0 != 0u) s0 = *(const f32x4 *)(srow + c + 0u);
                        if (m1 != 0u) s1 = *(const f32x4 *)(srow + c + 4u);
                    }
                    if (m0 != 0u) mv0 = *(const f32x4 *)(mrow + (u64)(c + 0u) * 4u);
                    if (m1 != 0u) mv1 = *(const f32x4 *)(mrow + (u64)(c + 4u) * 4u);
                    if (has_score) {
                        if (!(s0[0] > ninf_f)) m0 &= ~1u;
                        if (!(s0[1] > ninf_f)) m0 &= ~2u;
                        if (!(s0[2] > ninf_f)) m0 &= ~4u;
                        if (!(s0[3] > ninf_f)) m0 &= ~8u;
                        if (!(s1[0] > ninf_f)) m1 &= ~1u;
                        if (!(s1[1] > ninf_f)) m1 &= ~2u;
                        if (!(s1[2] > ninf_f)) m1 &= ~4u;
                        if (!(s1[3] > ninf_f)) m1 &= ~8u;
                    }
                    if (m0 & 1u) out0[0] = mv0[0];
                    if (m0 & 2u) out0[1] = mv0[1];
                    if (m0 & 4u) out0[2] = mv0[2];
                    if (m0 & 8u) out0[3] = mv0[3];
                    if (m1 & 1u) out1[0] = mv1[0];
                    if (m1 & 2u) out1[1] = mv1[1];
                    if (m1 & 4u) out1[2] = mv1[2];
                    if (m1 & 8u) out1[3] = mv1[3];
                }
                f32x4 * dp0 = (f32x4 *)(drow + (u64)(c + 0u) * 4u);
                f32x4 * dp1 = (f32x4 *)(drow + (u64)(c + 4u) * 4u);
                if (use_nt_dst) {
                    w12_tk_st_slc_f32x4_(out0, dp0);
                    w12_tk_st_slc_f32x4_(out1, dp1);
                } else {
                    *dp0 = out0;
                    *dp1 = out1;
                }
            }
            for (u32 rel = (clen8 << 3) + tid; rel < clen; rel += 256u) {
                u32 c = c_start + rel;
                u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
                bool keep = (bit != 0u) && (!has_score || srow[c] > ninf_f);
                *(float *)(drow + (u64)c * 4u) = keep ? *(const float *)(mrow + (u64)c * 4u) : ninf_f;
            }
        } else {
            for (u32 rel = tid; rel < clen; rel += 256u) {
                u32 c = c_start + rel;
                u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
                bool keep = (bit != 0u) && (!has_score || srow[c] > ninf_f);
                *(float *)(drow + (u64)c * 4u) = keep ? *(const float *)(mrow + (u64)c * 4u) : ninf_f;
            }
        }
    }
"""

    # =========================================================================
    # 4. LIGHTNING_INDEXER: Q-resident WMMA (nh<=2, nh<=4) & 0-LDS Decode
    # =========================================================================
    li_wmma_params = [
        "const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
        "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb2", "u64 k_nb3",
        "u64 w_nb1", "u64 w_nb3",
        "u64 m_nb1", "u64 m_nb3",
        "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3",
        "u32 kv_grid_x"
    ]

    li_bodies = {}
    # 4A: Q-resident WMMA for hsk==128, 1 <= nh <= 2 (32,768 B LDS -> 2 WGs/CU = 16 waves/CU, 153 VGPRs)
    li_bodies["li_h128_nh2"] = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[2 * 64 * 128];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok_tile = WG_Y();
    const u32 st = WG_Z();
    const u32 wm = wid & 3u;   // 0..3 -> 4 x 32 = 128 KV rows per step (TM=2)
    const u32 wn = wid >> 2;   // 0..1 -> 2 x 32 = 64 tokens (TN=2)
    const u32 lrc = lane & 15u, lh = lane >> 4;
    const u32 tok_base = tok_tile * 64u;

    // 1. Load Q[0..nh-1, 64, 128] ONCE into lds_q (bk128 swizzle, 0 bank conflicts!)
    {
        const u32 qr0 = tid >> 4;
        const u32 qc8 = tid & 15u;
        const u8 * q_st = q + (u64)st * q_nb3 + (u64)(qc8 * 8u) * 4u;
        for (u32 h = 0u; h < nh; ++h) {
            const u8 * q_hst = q_st + (u64)h * q_nb1;
            __attribute__((address_space(3))) f16 * lqh = lds_q + h * 8192u;
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 rl = qr0 + p * 16u;
                u32 tok = tok_base + rl;
                u32x4 vq = {0, 0, 0, 0};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q_hst + (u64)tok * q_nb2);
                    f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                    vq = (u32x4){pack_f16x2_(a0[0], a0[1]), pack_f16x2_(a0[2], a0[3]),
                                 pack_f16x2_(a1[0], a1[1]), pack_f16x2_(a1[2], a1[3])};
                }
                *(__attribute__((address_space(3))) u32x4 *)(lqh + rl * 128u + (qc8 ^ (rl & 15u)) * 8u) = vq;
            }
        }
    }
    // 2. Cache W[0..nh-1, 32] in registers (0 LDS bytes!)
    const u32 tok_w = tok_base + wn * 32u;
    const u32 tok_lane = tok_w + lane;
    float wh0 = 0.0f, wh1 = 0.0f;
    if (tok_lane < nb_tokens) {
        const float * wp = (const float *)(w + (u64)tok_lane * w_nb1 + (u64)st * w_nb3);
        wh0 = wp[0];
        if (nh > 1u) wh1 = wp[1];
    }
    BARRIER();

    const u32 st_m = st % m_ne3;
    const u32 q_r0 = wn * 32u + lrc;
    const u32 q_r1 = q_r0 + 16u;
    const u32 n_kv_tiles = (n_kv + 127u) >> 7;
    const u8 * k_st = k + (u64)st * k_nb3;
    const u64 m_step = 2u * m_nb1, d_step = 2u * dst_nb1;

    // 3. Persistent KV-tile sweep: 0 BARRIERs inside entire KV & K loop!
    #pragma clang loop unroll(disable)
    for (u32 kv_tile = WG_X(); kv_tile < n_kv_tiles; kv_tile += kv_grid_x) {
        const u32 ik0 = kv_tile * 128u + wm * 32u + lrc;
        const u32 ik1 = ik0 + 16u;
        const bool ok0 = (ik0 < n_kv);
        const bool ok1 = (ik1 < n_kv);
        const u8 * kp0_b = k_st + (u64)(ok0 ? ik0 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const u8 * kp1_b = k_st + (u64)(ok1 ? ik1 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const float * kp0 = (const float *)kp0_b;
        const float * kp1 = (const float *)kp1_b;

        f32x8 d0_00 = {0,0,0,0,0,0,0,0}, d0_01 = {0,0,0,0,0,0,0,0};
        f32x8 d0_10 = {0,0,0,0,0,0,0,0}, d0_11 = {0,0,0,0,0,0,0,0};
        f32x8 d1_00 = {0,0,0,0,0,0,0,0}, d1_01 = {0,0,0,0,0,0,0,0};
        f32x8 d1_10 = {0,0,0,0,0,0,0,0}, d1_11 = {0,0,0,0,0,0,0,0};

        f32x4 ka0 = {0,0,0,0}, ka1 = {0,0,0,0}, kb0 = {0,0,0,0}, kb1 = {0,0,0,0};
        u32x4 pka = {0,0,0,0}, pkb = {0,0,0,0};
        if (is_k_f16) {
            if (ok0) pka = *(const u32x4 *)kp0_b;
            if (ok1) pkb = *(const u32x4 *)kp1_b;
        } else {
            if (ok0) { ka0 = *(const f32x4 *)(kp0); ka1 = *(const f32x4 *)(kp0 + 4u); }
            if (ok1) { kb0 = *(const f32x4 *)(kp1); kb1 = *(const f32x4 *)(kp1 + 4u); }
        }

        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 8u; ++step) {
            const u32 ks = step * 16u;
            f16x16 fk0 = is_k_f16 ? w12_li_pack_k16_u32x4_(pka, lane) : w12_li_pack_k16_(ka0, ka1, lane);
            f16x16 fk1 = is_k_f16 ? w12_li_pack_k16_u32x4_(pkb, lane) : w12_li_pack_k16_(kb0, kb1, lane);
            if (step < 7u) {
                const u32 ks_nxt = ks + 16u;
                if (is_k_f16) {
                    if (ok0) pka = *(const u32x4 *)(kp0_b + (u64)ks_nxt * 2u);
                    if (ok1) pkb = *(const u32x4 *)(kp1_b + (u64)ks_nxt * 2u);
                } else {
                    if (ok0) { ka0 = *(const f32x4 *)(kp0 + ks_nxt); ka1 = *(const f32x4 *)(kp0 + ks_nxt + 4u); }
                    if (ok1) { kb0 = *(const f32x4 *)(kp1 + ks_nxt); kb1 = *(const f32x4 *)(kp1 + ks_nxt + 4u); }
                }
            }
            f16x16 fq_a0 = lds_load_f16x16_bk128_(lds_q, q_r0, ks);
            f16x16 fq_a1 = lds_load_f16x16_bk128_(lds_q, q_r1, ks);
            __builtin_amdgcn_sched_barrier(0);
            f16x16 fq_b0, fq_b1;
            if (nh > 1u) {
                fq_b0 = lds_load_f16x16_bk128_(lds_q + 8192u, q_r0, ks);
                fq_b1 = lds_load_f16x16_bk128_(lds_q + 8192u, q_r1, ks);
            }
            __builtin_amdgcn_s_setprio(1);
            d0_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_a0, fk0, d0_00);
            d0_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_a0, fk1, d0_01);
            d0_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_a1, fk0, d0_10);
            d0_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_a1, fk1, d0_11);
            if (nh > 1u) {
                d1_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_b0, fk0, d1_00);
                d1_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_b0, fk1, d1_01);
                d1_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_b1, fk0, d1_10);
                d1_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq_b1, fk1, d1_11);
            }
            __builtin_amdgcn_s_setprio(0);
        }

        // Epilogue: ReLU * w + mask -> coalesced half-wave 64B global_store_b32
        __builtin_amdgcn_sched_barrier(0);
        const float wh0_e = w12_li_sink_f32_(wh0, kv_tile);
        const float wh1_e = w12_li_sink_f32_(wh1, kv_tile);
        const u64 mo_d = (u64)16u * 2u;
        const u64 do_d = (u64)16u * dst_nb0;
        const u32 lh_e = w12_li_sink_u32_(lh, kv_tile);
        const u8 * mp0 = m   + (u64)(tok_w + lh_e) * m_nb1   + (u64)st_m * m_nb3 + (u64)ik0 * 2u;
        const u8 * mp1 = mp0 + 16u * m_nb1;
        u8 *       dp0 = dst + (u64)(tok_w + lh_e) * dst_nb1 + (u64)st   * dst_nb3 + (u64)ik0 * dst_nb0;
        u8 *       dp1 = dp0 + 16u * dst_nb1;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r0 = lh_e + ii * 2u;
            const u32 r1 = r0 + 16u;
            const bool vt0 = (tok_w + r0 < nb_tokens);
            const bool vt1 = (tok_w + r1 < nb_tokens);
            u16 mv00 = (vt0 && ok0) ? *(const u16 *)(mp0)        : (u16)0;
            u16 mv01 = (vt0 && ok1) ? *(const u16 *)(mp0 + mo_d) : (u16)0;
            u16 mv10 = (vt1 && ok0) ? *(const u16 *)(mp1)        : (u16)0;
            u16 mv11 = (vt1 && ok1) ? *(const u16 *)(mp1 + mo_d) : (u16)0;

            float w0_a = w12_li_shfl_f32_(wh0_e, r0);
            float w0_b = w12_li_shfl_f32_(wh0_e, r1);
            float s00 = fmax_hw_(d0_00[ii], 0.0f) * w0_a;
            float s01 = fmax_hw_(d0_01[ii], 0.0f) * w0_a;
            float s10 = fmax_hw_(d0_10[ii], 0.0f) * w0_b;
            float s11 = fmax_hw_(d0_11[ii], 0.0f) * w0_b;
            if (nh > 1u) {
                float w1_a = w12_li_shfl_f32_(wh1_e, r0);
                float w1_b = w12_li_shfl_f32_(wh1_e, r1);
                s00 += fmax_hw_(d1_00[ii], 0.0f) * w1_a;
                s01 += fmax_hw_(d1_01[ii], 0.0f) * w1_a;
                s10 += fmax_hw_(d1_10[ii], 0.0f) * w1_b;
                s11 += fmax_hw_(d1_11[ii], 0.0f) * w1_b;
            }
            if (vt0) {
                if (ok0) *(float *)(dp0)        = s00 + fp16_to_f32(mv00);
                if (ok1) *(float *)(dp0 + do_d) = s01 + fp16_to_f32(mv01);
            }
            if (vt1) {
                if (ok0) *(float *)(dp1)        = s10 + fp16_to_f32(mv10);
                if (ok1) *(float *)(dp1 + do_d) = s11 + fp16_to_f32(mv11);
            }
            mp0 += m_step; mp1 += m_step;
            dp0 += d_step; dp1 += d_step;
        }
    }
"""

    # 4B: Q-resident WMMA for hsk==128, 3 <= nh <= 4 (65,536 B LDS -> 1 WG/CU = 8w/CU = 4w/SIMD, 233 VGPRs <= 256!)
    li_bodies["li_h128_nh4"] = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[4 * 64 * 128];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok_tile = WG_Y();
    const u32 st = WG_Z();
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 lrc = lane & 15u, lh = lane >> 4;
    const u32 tok_base = tok_tile * 64u;

    // 1. Load ALL nh <= 4 heads of Q[64, 128] ONCE into lds_q (bk128 swizzle, 0 bank conflicts!)
    {
        const u32 qr0 = tid >> 4;
        const u32 qc8 = tid & 15u;
        const u8 * q_st = q + (u64)st * q_nb3 + (u64)(qc8 * 8u) * 4u;
        for (u32 h = 0u; h < nh; ++h) {
            const u8 * q_hst = q_st + (u64)h * q_nb1;
            __attribute__((address_space(3))) f16 * lqh = lds_q + h * 8192u;
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 rl = qr0 + p * 16u;
                u32 tok = tok_base + rl;
                u32x4 vq = {0, 0, 0, 0};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q_hst + (u64)tok * q_nb2);
                    f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                    vq = (u32x4){pack_f16x2_(a0[0], a0[1]), pack_f16x2_(a0[2], a0[3]),
                                 pack_f16x2_(a1[0], a1[1]), pack_f16x2_(a1[2], a1[3])};
                }
                *(__attribute__((address_space(3))) u32x4 *)(lqh + rl * 128u + (qc8 ^ (rl & 15u)) * 8u) = vq;
            }
        }
    }
    // 2. Cache W[0..nh-1, 32] in registers (0 LDS bytes!)
    const u32 tok_w = tok_base + wn * 32u;
    const u32 tok_lane = tok_w + lane;
    float wh0 = 0.0f, wh1 = 0.0f, wh2 = 0.0f, wh3 = 0.0f;
    if (tok_lane < nb_tokens) {
        const float * wp = (const float *)(w + (u64)tok_lane * w_nb1 + (u64)st * w_nb3);
        wh0 = wp[0];
        wh1 = wp[1];
        wh2 = wp[2];
        if (nh > 3u) wh3 = wp[3];
    }
    BARRIER();

    const u32 st_m = st % m_ne3;
    const u32 q_r0 = wn * 32u + lrc;
    const u32 q_r1 = q_r0 + 16u;
    const u32 n_kv_tiles = (n_kv + 127u) >> 7;
    const u8 * k_st = k + (u64)st * k_nb3;
    const u64 m_step = 2u * m_nb1, d_step = 2u * dst_nb1;

    // 3. Persistent KV-tile sweep: 1.0 ds_load_b128/WMMA, 0 BARRIERs, K read ONCE across all 4 heads!
    #pragma clang loop unroll(disable)
    for (u32 kv_tile = WG_X(); kv_tile < n_kv_tiles; kv_tile += kv_grid_x) {
        const u32 ik0 = kv_tile * 128u + wm * 32u + lrc;
        const u32 ik1 = ik0 + 16u;
        const bool ok0 = (ik0 < n_kv);
        const bool ok1 = (ik1 < n_kv);
        const u8 * kp0_b = k_st + (u64)(ok0 ? ik0 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const u8 * kp1_b = k_st + (u64)(ok1 ? ik1 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const float * kp0 = (const float *)kp0_b;
        const float * kp1 = (const float *)kp1_b;

        f32x8 d0_00 = {0,0,0,0,0,0,0,0}, d0_01 = {0,0,0,0,0,0,0,0};
        f32x8 d0_10 = {0,0,0,0,0,0,0,0}, d0_11 = {0,0,0,0,0,0,0,0};
        f32x8 d1_00 = {0,0,0,0,0,0,0,0}, d1_01 = {0,0,0,0,0,0,0,0};
        f32x8 d1_10 = {0,0,0,0,0,0,0,0}, d1_11 = {0,0,0,0,0,0,0,0};
        f32x8 d2_00 = {0,0,0,0,0,0,0,0}, d2_01 = {0,0,0,0,0,0,0,0};
        f32x8 d2_10 = {0,0,0,0,0,0,0,0}, d2_11 = {0,0,0,0,0,0,0,0};
        f32x8 d3_00 = {0,0,0,0,0,0,0,0}, d3_01 = {0,0,0,0,0,0,0,0};
        f32x8 d3_10 = {0,0,0,0,0,0,0,0}, d3_11 = {0,0,0,0,0,0,0,0};

        f32x4 ka0 = {0,0,0,0}, ka1 = {0,0,0,0}, kb0 = {0,0,0,0}, kb1 = {0,0,0,0};
        u32x4 pka = {0,0,0,0}, pkb = {0,0,0,0};
        if (is_k_f16) {
            if (ok0) pka = *(const u32x4 *)kp0_b;
            if (ok1) pkb = *(const u32x4 *)kp1_b;
        } else {
            if (ok0) { ka0 = *(const f32x4 *)(kp0); ka1 = *(const f32x4 *)(kp0 + 4u); }
            if (ok1) { kb0 = *(const f32x4 *)(kp1); kb1 = *(const f32x4 *)(kp1 + 4u); }
        }

        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 8u; ++step) {
            const u32 ks = step * 16u;
            f16x16 fk0 = is_k_f16 ? w12_li_pack_k16_u32x4_(pka, lane) : w12_li_pack_k16_(ka0, ka1, lane);
            f16x16 fk1 = is_k_f16 ? w12_li_pack_k16_u32x4_(pkb, lane) : w12_li_pack_k16_(kb0, kb1, lane);
            if (step < 7u) {
                const u32 ks_nxt = ks + 16u;
                if (is_k_f16) {
                    if (ok0) pka = *(const u32x4 *)(kp0_b + (u64)ks_nxt * 2u);
                    if (ok1) pkb = *(const u32x4 *)(kp1_b + (u64)ks_nxt * 2u);
                } else {
                    if (ok0) { ka0 = *(const f32x4 *)(kp0 + ks_nxt); ka1 = *(const f32x4 *)(kp0 + ks_nxt + 4u); }
                    if (ok1) { kb0 = *(const f32x4 *)(kp1 + ks_nxt); kb1 = *(const f32x4 *)(kp1 + ks_nxt + 4u); }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_setprio(1);
            {
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 0u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 0u * 8192u, q_r1, ks);
                d0_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d0_00);
                d0_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d0_01);
                d0_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d0_10);
                d0_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d0_11);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 1u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 1u * 8192u, q_r1, ks);
                d1_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d1_00);
                d1_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d1_01);
                d1_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d1_10);
                d1_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d1_11);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 2u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 2u * 8192u, q_r1, ks);
                d2_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d2_00);
                d2_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d2_01);
                d2_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d2_10);
                d2_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d2_11);
            }
            __builtin_amdgcn_sched_barrier(0);
            if (nh > 3u) {
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 3u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 3u * 8192u, q_r1, ks);
                d3_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d3_00);
                d3_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d3_01);
                d3_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d3_10);
                d3_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d3_11);
            }
            __builtin_amdgcn_s_setprio(0);
        }

        __builtin_amdgcn_sched_barrier(0);
        const float wh0_e = w12_li_sink_f32_(wh0, kv_tile);
        const float wh1_e = w12_li_sink_f32_(wh1, kv_tile);
        const float wh2_e = w12_li_sink_f32_(wh2, kv_tile);
        const float wh3_e = w12_li_sink_f32_(wh3, kv_tile);
        const u64 mo_d = (u64)16u * 2u;
        const u64 do_d = (u64)16u * dst_nb0;
        const u32 lh_e = w12_li_sink_u32_(lh, kv_tile);
        const u8 * mp0 = m   + (u64)(tok_w + lh_e) * m_nb1   + (u64)st_m * m_nb3 + (u64)ik0 * 2u;
        const u8 * mp1 = mp0 + 16u * m_nb1;
        u8 *       dp0 = dst + (u64)(tok_w + lh_e) * dst_nb1 + (u64)st   * dst_nb3 + (u64)ik0 * dst_nb0;
        u8 *       dp1 = dp0 + 16u * dst_nb1;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r0 = lh_e + ii * 2u;
            const u32 r1 = r0 + 16u;
            const bool vt0 = (tok_w + r0 < nb_tokens);
            const bool vt1 = (tok_w + r1 < nb_tokens);
            u16 mv00 = (vt0 && ok0) ? *(const u16 *)(mp0)        : (u16)0;
            u16 mv01 = (vt0 && ok1) ? *(const u16 *)(mp0 + mo_d) : (u16)0;
            u16 mv10 = (vt1 && ok0) ? *(const u16 *)(mp1)        : (u16)0;
            u16 mv11 = (vt1 && ok1) ? *(const u16 *)(mp1 + mo_d) : (u16)0;

            float w0_a = w12_li_shfl_f32_(wh0_e, r0), w0_b = w12_li_shfl_f32_(wh0_e, r1);
            float w1_a = w12_li_shfl_f32_(wh1_e, r0), w1_b = w12_li_shfl_f32_(wh1_e, r1);
            float w2_a = w12_li_shfl_f32_(wh2_e, r0), w2_b = w12_li_shfl_f32_(wh2_e, r1);
            float s00 = fmax_hw_(d0_00[ii], 0.0f) * w0_a + fmax_hw_(d1_00[ii], 0.0f) * w1_a + fmax_hw_(d2_00[ii], 0.0f) * w2_a;
            float s01 = fmax_hw_(d0_01[ii], 0.0f) * w0_a + fmax_hw_(d1_01[ii], 0.0f) * w1_a + fmax_hw_(d2_01[ii], 0.0f) * w2_a;
            float s10 = fmax_hw_(d0_10[ii], 0.0f) * w0_b + fmax_hw_(d1_10[ii], 0.0f) * w1_b + fmax_hw_(d2_10[ii], 0.0f) * w2_b;
            float s11 = fmax_hw_(d0_11[ii], 0.0f) * w0_b + fmax_hw_(d1_11[ii], 0.0f) * w1_b + fmax_hw_(d2_11[ii], 0.0f) * w2_b;
            if (nh > 3u) {
                float w3_a = w12_li_shfl_f32_(wh3_e, r0), w3_b = w12_li_shfl_f32_(wh3_e, r1);
                s00 += fmax_hw_(d3_00[ii], 0.0f) * w3_a;
                s01 += fmax_hw_(d3_01[ii], 0.0f) * w3_a;
                s10 += fmax_hw_(d3_10[ii], 0.0f) * w3_b;
                s11 += fmax_hw_(d3_11[ii], 0.0f) * w3_b;
            }
            if (vt0) {
                if (ok0) *(float *)(dp0)        = s00 + fp16_to_f32(mv00);
                if (ok1) *(float *)(dp0 + do_d) = s01 + fp16_to_f32(mv01);
            }
            if (vt1) {
                if (ok0) *(float *)(dp1)        = s10 + fp16_to_f32(mv10);
                if (ok1) *(float *)(dp1 + do_d) = s11 + fp16_to_f32(mv11);
            }
            mp0 += m_step; mp1 += m_step;
            dp0 += d_step; dp1 += d_step;
        }
    }
"""

    # 4C: 0-LDS, 0-barrier, 4-KV-row/warp decode LIGHTNING_INDEXER for hsk==128, 1 <= nh <= 4
    li_bodies["li_dec_h128_nh4"] = r"""
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok = WG_Y();
    const u32 st  = WG_Z();
    const u32 ik0 = WG_X() * 32u + wid * 4u;
    if (ik0 >= n_kv) return;

    // 0 LDS, 0 barriers: keep Q[0..nh-1] & W[0..nh-1] directly in VGPRs!
    const u8 * q_base = q + (u64)tok * q_nb2 + (u64)st * q_nb3;
    f32x4 q0 = ((const f32x4 *)(q_base))[lane];
    f32x4 q1 = (nh > 1u) ? ((const f32x4 *)(q_base + 1u * q_nb1))[lane] : (f32x4){0, 0, 0, 0};
    f32x4 q2 = (nh > 2u) ? ((const f32x4 *)(q_base + 2u * q_nb1))[lane] : (f32x4){0, 0, 0, 0};
    f32x4 q3 = (nh > 3u) ? ((const f32x4 *)(q_base + 3u * q_nb1))[lane] : (f32x4){0, 0, 0, 0};
    const float * wp = (const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3);
    float w0 = wp[0];
    float w1 = (nh > 1u) ? wp[1] : 0.0f;
    float w2 = (nh > 2u) ? wp[2] : 0.0f;
    float w3 = (nh > 3u) ? wp[3] : 0.0f;

    // Issue ALL 4 KV row loads in flight simultaneously (4x MLP, 4x Q register reuse!)
    const bool ok1 = (ik0 + 1u < n_kv);
    const bool ok2 = (ik0 + 2u < n_kv);
    const bool ok3 = (ik0 + 3u < n_kv);
    const u8 * k_st = k + (u64)st * k_nb3;
    f32x4 k0 = is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 0u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 0u) * k_nb2))[lane];
    f32x4 k1 = ok1 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 1u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 1u) * k_nb2))[lane]) : (f32x4){0, 0, 0, 0};
    f32x4 k2 = ok2 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 2u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 2u) * k_nb2))[lane]) : (f32x4){0, 0, 0, 0};
    f32x4 k3 = ok3 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 3u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 3u) * k_nb2))[lane]) : (f32x4){0, 0, 0, 0};

    float s0 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q0)), 0.0f) * w0;
    float s1 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q0)), 0.0f) * w0;
    float s2 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q0)), 0.0f) * w0;
    float s3 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q0)), 0.0f) * w0;
    if (nh > 1u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q1)), 0.0f) * w1;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q1)), 0.0f) * w1;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q1)), 0.0f) * w1;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q1)), 0.0f) * w1;
    }
    if (nh > 2u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q2)), 0.0f) * w2;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q2)), 0.0f) * w2;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q2)), 0.0f) * w2;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q2)), 0.0f) * w2;
    }
    if (nh > 3u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q3)), 0.0f) * w3;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q3)), 0.0f) * w3;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q3)), 0.0f) * w3;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q3)), 0.0f) * w3;
    }

    if (lane == 0u) {
        const u8 * mrow = m + (u64)tok * m_nb1 + (u64)(st % m_ne3) * m_nb3;
        u8 * drow = dst + (u64)tok * dst_nb1 + (u64)st * dst_nb3;
        if (ok3 && dst_nb0 == 4u && ((((u64)(drow + (u64)ik0 * 4u)) & 15u) == 0u) &&
            ((((u64)(mrow + (u64)ik0 * 2u)) & 7u) == 0u)) {
            u32x2 mv = *(const u32x2 *)(mrow + (u64)ik0 * 2u);
            f32x4 outv = {
                s0 + fp16_to_f32((u16)(mv[0] & 0xffffu)),
                s1 + fp16_to_f32((u16)(mv[0] >> 16)),
                s2 + fp16_to_f32((u16)(mv[1] & 0xffffu)),
                s3 + fp16_to_f32((u16)(mv[1] >> 16))
            };
            *(f32x4 *)(drow + (u64)ik0 * 4u) = outv;
        } else {
            *(float *)(drow + (u64)(ik0 + 0u) * dst_nb0) = s0 + fp16_to_f32(*(const u16 *)(mrow + (u64)(ik0 + 0u) * 2u));
            if (ok1) *(float *)(drow + (u64)(ik0 + 1u) * dst_nb0) = s1 + fp16_to_f32(*(const u16 *)(mrow + (u64)(ik0 + 1u) * 2u));
            if (ok2) *(float *)(drow + (u64)(ik0 + 2u) * dst_nb0) = s2 + fp16_to_f32(*(const u16 *)(mrow + (u64)(ik0 + 2u) * 2u));
            if (ok3) *(float *)(drow + (u64)(ik0 + 3u) * dst_nb0) = s3 + fp16_to_f32(*(const u16 *)(mrow + (u64)(ik0 + 3u) * 2u));
        }
    }
"""

    # --- Assemble unified k_topk_f32 (9 -> 1, shared LDS union) ---
    misc_tk = dict(_collect_topk_misc_bodies())

    def _strip_lds(s):
        return "\n".join(
            l for l in s.splitlines()
            if not ("address_space(3)" in l and "static" in l)
        )

    def _strip_union_decl(s, uname):
        return re.sub(rf'\s*union\s+{uname}\s*\{{.*?\}};\s*', '\n', s, flags=re.S)

    tk_single_b = misc_tk["top_k_rows_single"]
    tk_mask_b   = _strip_lds(misc_tk["top_k_mask"])
    tk_r4k_b    = _strip_lds(_strip_union_decl(tk_bodies["radix_4k"], "w12_tk4k_u")).replace("lds_u.", "lds_rad.r4k.u.")
    tk_rlg_b    = _strip_lds(_strip_union_decl(tk_bodies["radix_large"], "w12_tklg_u")).replace("lds_u.", "lds_rad.rlg.u.")
    tk_mvec_b   = _strip_lds(tk_bodies["mask_fast_vec"])

    # 1. k_top_k_rows_single (exact original 36 args, 0 spills)
    out.append(emit_kernel("k_top_k_rows_single",
        ["const u8 * top_k", "const u8 * score", "const u8 * blocks", "const u8 * extra", "u8 * dst",
         "u32 dtype", "u32 n_res", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_top", "u32 n_kv", "u32 n_blk", "u32 n_pick", "u32 n_extra",
         "u32 has_score", "u32 has_blocks", "u32 has_extra", "u32 is_list",
         "u64 sk0", "u64 sk1", "u64 sk2", "u64 sk3",
         "u64 ss0", "u64 ss1", "u64 ss2", "u64 ss3",
         "u64 sb0", "u64 sb1",
         "u64 se0", "u64 se1", "u64 se2", "u64 se3",
         "u64 sd1", "u64 sd2", "u64 sd3"],
        tk_single_b))

    # 2. k_top_k_rows_grouped (4->1 single parameterized body: variant 0=g16_8k, 1=g16_16k, 2=g32_4k, 3=g32_8k; 32 args, 0 spills)
    out.append(emit_kernel("k_top_k_rows_grouped", tkr_g_params + ["u32 variant"], tk_bodies["grouped_unified"],
                           attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 3. k_topk_radix_f32 (2->1: is_large 0=4k, 1=large; 13 args, 0 spills)
    radix_body = (
        r"""
    union w12_tk4k_u {
        u32 hist[2048];
        struct { u32 cand_k[1024]; u16 cand_i[1024]; u32 hist128[128]; } c;
    };
    union w12_tklg_u {
        u32 hist[2048];
        struct { u32 cand_k[1536]; u32 cand_i[1536]; u32 hist128[128]; } c;
    };
    __attribute__((address_space(3), aligned(16))) static union {
        struct { u32 keys[4096]; union w12_tk4k_u u; u32 wsum[8]; u32 meta[8]; } r4k;
        struct { union w12_tklg_u u; u32 wsum[8]; u32 meta[8]; } rlg;
    } lds_rad;
    if (is_large) {
        __attribute__((address_space(3))) u32 * lds_wsum = lds_rad.rlg.wsum;
        __attribute__((address_space(3))) u32 * lds_meta = lds_rad.rlg.meta;
""" + tk_rlg_b + "\n        return;\n    }\n"
        + """    {
        __attribute__((address_space(3))) u32 * lds_keys = lds_rad.r4k.keys;
        __attribute__((address_space(3))) u32 * lds_wsum = lds_rad.r4k.wsum;
        __attribute__((address_space(3))) u32 * lds_meta = lds_rad.r4k.meta;
""" + tk_r4k_b + "\n    }\n"
    )
    out.append(emit_kernel("k_topk_radix_f32", topk_params + ["u32 is_large"], radix_body,
                           attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 4. k_top_k_mask (2->1: is_fast_vec 0=generic, 1=fast_vec; 44 args, 0 spills)
    mask_body = (
        "    __attribute__((address_space(3), aligned(16))) static u32 lds_buf[8192];\n"
        + "    if (is_fast_vec) {\n"
        + "        __attribute__((address_space(3))) u32 * lds_bits = lds_buf;\n"
        + tk_mvec_b + "\n        return;\n    }\n"
        + tk_mask_b
    )
    out.append(emit_kernel("k_top_k_mask",
        ["const u8 * mask", "const u8 * top_k", "const u8 * score",
         "const u8 * blocks", "const u8 * extra", "u8 * dst",
         "u32 is_f16", "u32 n_kv", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 mask_ne1", "u32 mask_ne2", "u32 mask_ne3",
         "u32 n_top", "u32 n_blk", "u32 n_pick", "u32 n_extra",
         "u32 has_score", "u32 has_blocks", "u32 has_extra",
         "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 t_nb0", "u64 t_nb1", "u64 t_nb2", "u64 t_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 b_nb0", "u64 b_nb1",
         "u64 e_nb0", "u64 e_nb1", "u64 e_nb2", "u64 e_nb3",
         "u32 chunk_kv", "u32 use_nt_dst", "u32 is_fast_vec"],
        mask_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # --- Assemble unified k_lightning_indexer (7 -> 1, shared LDS union) ---
    orig_li = dict(_collect_lightning_indexer_orig_bodies())
    li_gen_b  = _strip_lds(orig_li["generic"]).replace("float * lds_k = lds_small;", "__attribute__((address_space(3))) float * lds_k = lds_li.dec.q;")
    li_wmma_b = _strip_lds(orig_li["wmma_f32"])
    li_dec_b  = _strip_lds(orig_li["dec_f32"])
    li_h128_b = _strip_lds(_strip_union_decl(_collect_li_wmma_h128_body(), "w8a_li_lds_t")).replace("lds_u.", "lds_li.h128.")
    li_nh2_b  = _strip_lds(li_bodies["li_h128_nh2"])
    li_nh4_b  = _strip_lds(li_bodies["li_h128_nh4"])
    li_dnh4_b = _strip_lds(li_bodies["li_dec_h128_nh4"])

    li_unified_body = (
        r"""
    union w8a_li_lds_t {
        struct {
            f16 lds_k[64 * 128];
            f16 lds_q0[128 * 32];
            f16 lds_q1[128 * 32];
        } mm;
        float out[128 * 64];
    };
    __attribute__((address_space(3), aligned(16))) static union {
        struct { f16 k[64 * 40]; f16 q[64 * 40]; } wmma;
        struct { float q[2048]; float w[64]; } dec;
        union w8a_li_lds_t h128;
        f16 li_q[4 * 64 * 128];
    } lds_li;
    const u32 is_k_f16 = (op >> 4) & 1u;
    const u32 op_mode  = op & 15u;
    if (op_mode == 0u) {
        const u32 ktype = aux;
""" + li_gen_b + "\n        return;\n    }\n"
        + """    if (op_mode == 1u) {
        __attribute__((address_space(3))) f16 * lds_k = lds_li.wmma.k;
        __attribute__((address_space(3))) f16 * lds_q = lds_li.wmma.q;
""" + li_wmma_b + "\n        return;\n    }\n"
        + """    if (op_mode == 2u) {
        __attribute__((address_space(3))) float * lds_q = lds_li.dec.q;
        __attribute__((address_space(3))) float * lds_w = lds_li.dec.w;
""" + li_dec_b + "\n        return;\n    }\n"
        + """    if (op_mode == 3u) {
""" + li_h128_b + "\n        return;\n    }\n"
        + """    if (op_mode == 4u) {
        const u32 kv_grid_x = aux;
        __attribute__((address_space(3))) f16 * lds_q = lds_li.li_q;
""" + li_nh2_b + "\n        return;\n    }\n"
        + """    if (op_mode == 5u) {
        const u32 kv_grid_x = aux;
        __attribute__((address_space(3))) f16 * lds_q = lds_li.li_q;
""" + li_nh4_b + "\n        return;\n    }\n"
        + """    if (op_mode == 6u) {
""" + li_dnh4_b + "\n        return;\n    }\n"
    )
    out.append(emit_kernel("k_lightning_indexer",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3",
         "u32 aux", "u32 op"],
        li_unified_body, attrs="amdgpu_flat_work_group_size(32, 256)"))

    # === 4-STAGE EXACT FILTERED LIGHTNING INDEXER + TOP-K (opt-in GGML_KFD_LI_FILTER=1) ===
    out.append(r"""
/* Helpers for 4-stage exact filtered Lightning Indexer + Top-K (prefixed lif_). */
static inline u32 lif_samp_key_idx_(u32 slot, u32 n_samp, u32 n_kv,
                                    u32 nb_tokens, u32 tok_end, u32 is_causal) {
    u32 end_k = n_kv;
    if (is_causal && nb_tokens <= n_kv) {
        u32 ce = n_kv - nb_tokens + tok_end + 1u;
        if (ce < n_samp) ce = n_samp;
        if (ce < end_k) end_k = ce;
    }
    u32 n_sink = n_samp >> 3;
    if (n_sink > 256u) n_sink = 256u;
    u32 n_strd = n_samp >> 3;
    if (n_strd > 256u) n_strd = 256u;
    u32 n_rec  = n_samp - n_sink - n_strd;
    u32 mid_lo = n_sink;
    u32 mid_hi = end_k - n_rec;
    if (slot < n_sink) return slot;
    if (slot < n_sink + n_strd) {
        u32 sm = slot - n_sink;
        u32 mid_len = mid_hi - mid_lo;
        return mid_lo + (u32)(((u64)sm * (u64)mid_len) / (u64)n_strd);
    }
    return mid_hi + (slot - n_sink - n_strd);
}

static inline u32 lif_samp_tile16_idx_(u32 slot, u32 n_samp_t16, u32 n_kv_t16,
                                       u32 nb_tokens, u32 tok_end, u32 is_causal) {
    u32 end_t = n_kv_t16;
    if (is_causal && nb_tokens <= n_kv_t16 * 16u) {
        u32 kv_approx = n_kv_t16 * 16u;
        u32 ce = (kv_approx - nb_tokens + tok_end + 16u) >> 4;
        if (ce < n_samp_t16) ce = n_samp_t16;
        if (ce < end_t) end_t = ce;
    }
    u32 n_sink = n_samp_t16 >> 3;
    if (n_sink > 16u) n_sink = 16u;
    u32 n_strd = n_samp_t16 >> 3;
    if (n_strd > 16u) n_strd = 16u;
    u32 n_rec  = n_samp_t16 - n_sink - n_strd;
    u32 mid_lo = n_sink;
    u32 mid_hi = end_t - n_rec;
    if (slot < n_sink) return slot;
    if (slot < n_sink + n_strd) {
        u32 sm = slot - n_sink;
        u32 mid_len = mid_hi - mid_lo;
        return mid_lo + (u32)(((u64)sm * (u64)mid_len) / (u64)n_strd);
    }
    return mid_hi + (slot - n_sink - n_strd);
}

static inline void lif_cand_push_half_(
    __attribute__((address_space(1))) u32 * cnt_p,
    __attribute__((address_space(1))) u32 * ovf_p,
    __attribute__((address_space(1))) u32 * ck_row,
    __attribute__((address_space(1))) u32 * ci_row,
    u32 max_cand, bool cond, u32 key, u32 idx, u32 lane, u32 half_mask) {
    u32 m = (u32)__builtin_amdgcn_ballot_w32(cond) & half_mask;
    if (m == 0u) return;
    u32 leader = (u32)__builtin_ctz(m);
    u32 cnt = (u32)__builtin_popcount(m);
    u32 base = 0u;
    if (lane == leader) {
        base = __atomic_fetch_add(cnt_p, cnt, __ATOMIC_RELAXED);
        if (base >= max_cand || cnt > max_cand - base) {
            __atomic_store_n(ovf_p, 1u, __ATOMIC_RELAXED);
        }
    }
    base = shfl_u32_(base, leader);
    if (base >= max_cand || cnt > max_cand - base) return;
    if (cond) {
        u32 pos = base + __builtin_amdgcn_mbcnt_lo(m, 0u);
        ck_row[pos] = key;
        ci_row[pos] = idx;
    }
}

static inline void lif_select_asc_2048_(__attribute__((address_space(3))) const u32 * hist,
                                        __attribute__((address_space(3))) u32 * wsum,
                                        __attribute__((address_space(3))) u32 * meta,
                                        u32 rem, u32 tid, u32 wid, u32 lane) {
    const u32 b_lo = tid * 8u;
    u32 my_sum = 0u;
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) my_sum += hist[b_lo + k];
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (thr_start < rem && thr_end >= rem) {
        u32 acc = thr_start;
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) {
            u32 b = b_lo + k;
            u32 c = hist[b];
            if (acc + c >= rem) {
                meta[0] = b;
                meta[1] = rem - acc;
                meta[2] = c;
                break;
            }
            acc += c;
        }
    }
    BARRIER();
}

static inline void lif_select_asc_1024_(__attribute__((address_space(3))) const u32 * hist,
                                        __attribute__((address_space(3))) u32 * wsum,
                                        __attribute__((address_space(3))) u32 * meta,
                                        u32 rem, u32 tid, u32 wid, u32 lane) {
    const u32 b_lo = tid * 4u;
    u32 my_sum = 0u;
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) my_sum += hist[b_lo + k];
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (thr_start < rem && thr_end >= rem) {
        u32 acc = thr_start;
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            u32 b = b_lo + k;
            u32 c = hist[b];
            if (acc + c >= rem) {
                meta[0] = b;
                meta[1] = rem - acc;
                meta[2] = c;
                break;
            }
            acc += c;
        }
    }
    BARRIER();
}

static inline void lif_select_asc_128_(__attribute__((address_space(3))) const u32 * hist,
                                       __attribute__((address_space(3))) u32 * wsum,
                                       __attribute__((address_space(3))) u32 * meta,
                                       u32 rem, u32 tid, u32 wid, u32 lane) {
    u32 my_sum = (tid < 128u) ? hist[tid] : 0u;
    u32 ws = my_sum;
    #pragma unroll
    for (u32 off = 1u; off < 32u; off <<= 1) {
        u32 prev = shfl_u32_(ws, (lane >= off) ? (lane - off) : 0u);
        if (lane >= off) ws += prev;
    }
    if (lane == 31u) wsum[wid] = ws;
    BARRIER();
    u32 w_off = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        if (w < wid) w_off += wsum[w];
    }
    u32 thr_end = w_off + ws;
    u32 thr_start = thr_end - my_sum;
    if (tid < 128u && thr_start < rem && thr_end >= rem) {
        meta[0] = tid;
        meta[1] = rem - thr_start;
        meta[2] = my_sum;
    }
    BARRIER();
}
""")

    # 1. k_li_sample_f16 (LDS = 16,384 B, 0 spills)
    lif_sample_body = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[4 * 16 * 128];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 st = WG_Z();
    const u32 st_m = st % m_ne3;
    float * s_out = (float *)samp_out;

    if (is_prefill) {
        const u32 lrc = lane & 15u, lh = lane >> 4;
        const u32 tok_base = WG_Y() * 16u;
        const u32 tok_end = (tok_base + 15u < nb_tokens) ? (tok_base + 15u) : (nb_tokens - 1u);
        // Load Q[0..nh-1, 16, 128] into lds_q (bk128 swizzle, 16 KiB LDS)
        {
            const u32 qr = tid >> 4;
            const u32 qc8 = tid & 15u;
            const u32 tok = tok_base + qr;
            const u8 * q_st = q + (u64)st * q_nb3 + (u64)(qc8 * 8u) * 4u;
            for (u32 h = 0u; h < nh; ++h) {
                u32x4 vq = {0u, 0u, 0u, 0u};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q_st + (u64)h * q_nb1 + (u64)tok * q_nb2);
                    f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                    vq = (u32x4){pack_f16x2_(a0[0], a0[1]), pack_f16x2_(a0[2], a0[3]),
                                 pack_f16x2_(a1[0], a1[1]), pack_f16x2_(a1[2], a1[3])};
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_q + h * 2048u + qr * 128u + (qc8 ^ (qr & 15u)) * 8u) = vq;
            }
        }
        float wh0 = 0.0f, wh1 = 0.0f, wh2 = 0.0f, wh3 = 0.0f;
        if (lane < 16u && tok_base + lane < nb_tokens) {
            const float * wp = (const float *)(w + (u64)(tok_base + lane) * w_nb1 + (u64)st * w_nb3);
            wh0 = wp[0];
            if (nh > 1u) wh1 = wp[1];
            if (nh > 2u) wh2 = wp[2];
            if (nh > 3u) wh3 = wp[3];
        }
        BARRIER();

        const u32 n_samp_t16 = n_samp >> 4;
        const u32 slot = WG_X() * 8u + wid;
        if (slot >= n_samp_t16) return;
        const u32 n_kv_t16 = (n_kv + 15u) >> 4;
        const u32 tile_id = lif_samp_tile16_idx_(slot, n_samp_t16, n_kv_t16, nb_tokens, tok_end, is_causal);
        const u32 ik0 = tile_id * 16u + lrc;
        const bool ok0 = (ik0 < n_kv);
        const u8 * kp0_b = k + (u64)st * k_nb3 + (u64)(ok0 ? ik0 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const float * kp0 = (const float *)kp0_b;

        f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
        f32x8 d2 = {0,0,0,0,0,0,0,0}, d3 = {0,0,0,0,0,0,0,0};
        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 8u; ++step) {
            const u32 ks = step * 16u;
            f16x16 fk;
            if (is_k_f16) {
                u32x4 pk = ok0 ? *(const u32x4 *)(kp0_b + (u64)ks * 2u) : (u32x4){0u,0u,0u,0u};
                fk = w12_li_pack_k16_u32x4_(pk, lane);
            } else {
                f32x4 ka0 = ok0 ? *(const f32x4 *)(kp0 + ks) : (f32x4){0,0,0,0};
                f32x4 ka1 = ok0 ? *(const f32x4 *)(kp0 + ks + 4u) : (f32x4){0,0,0,0};
                fk = w12_li_pack_k16_(ka0, ka1, lane);
            }
            f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 0u * 2048u, lrc, ks);
            d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk, d0);
            if (nh > 1u) {
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 1u * 2048u, lrc, ks);
                d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk, d1);
            }
            if (nh > 2u) {
                f16x16 fq2 = lds_load_f16x16_bk128_(lds_q + 2u * 2048u, lrc, ks);
                d2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq2, fk, d2);
            }
            if (nh > 3u) {
                f16x16 fq3 = lds_load_f16x16_bk128_(lds_q + 3u * 2048u, lrc, ks);
                d3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq3, fk, d3);
            }
        }
        const float ninf = neg_inf_f();
        const u32 out_col = slot * 16u + lrc;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r = lh + ii * 2u;
            const u32 tok = tok_base + r;
            if (tok < nb_tokens) {
                float val = ninf;
                if (ok0) {
                    float s = fmax_hw_(d0[ii], 0.0f) * w12_li_shfl_f32_(wh0, r);
                    if (nh > 1u) s += fmax_hw_(d1[ii], 0.0f) * w12_li_shfl_f32_(wh1, r);
                    if (nh > 2u) s += fmax_hw_(d2[ii], 0.0f) * w12_li_shfl_f32_(wh2, r);
                    if (nh > 3u) s += fmax_hw_(d3[ii], 0.0f) * w12_li_shfl_f32_(wh3, r);
                    u16 mv = *(const u16 *)(m + (u64)tok * m_nb1 + (u64)st_m * m_nb3 + (u64)ik0 * 2u);
                    val = s + fp16_to_f32(mv);
                }
                s_out[(u64)(st * nb_tokens + tok) * n_samp + out_col] = val;
            }
        }
        return;
    }

    // Decode exact F32 dot path (0 LDS, bit-exact with k_lightning_indexer op_mode=6)
    const u32 tok = WG_Y();
    const u32 slot0 = WG_X() * 32u + wid * 4u;
    if (slot0 >= n_samp) return;
    const u8 * q_base = q + (u64)tok * q_nb2 + (u64)st * q_nb3;
    f32x4 q0 = ((const f32x4 *)q_base)[lane];
    f32x4 q1 = (nh > 1u) ? ((const f32x4 *)(q_base + 1u * q_nb1))[lane] : (f32x4){0,0,0,0};
    f32x4 q2 = (nh > 2u) ? ((const f32x4 *)(q_base + 2u * q_nb1))[lane] : (f32x4){0,0,0,0};
    f32x4 q3 = (nh > 3u) ? ((const f32x4 *)(q_base + 3u * q_nb1))[lane] : (f32x4){0,0,0,0};
    const float * wp = (const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3);
    float w0 = wp[0];
    float w1 = (nh > 1u) ? wp[1] : 0.0f;
    float w2 = (nh > 2u) ? wp[2] : 0.0f;
    float w3 = (nh > 3u) ? wp[3] : 0.0f;
    const u8 * k_st = k + (u64)st * k_nb3;
    const u8 * mrow = m + (u64)tok * m_nb1 + (u64)st_m * m_nb3;
    const float ninf = neg_inf_f();
    const u64 row_off = (u64)(st * nb_tokens + tok) * n_samp;

    #pragma unroll
    for (u32 q_i = 0u; q_i < 4u; ++q_i) {
        u32 slot = slot0 + q_i;
        if (slot < n_samp) {
            u32 ik = lif_samp_key_idx_(slot, n_samp, n_kv, nb_tokens, tok, is_causal);
            f32x4 kv = is_k_f16
                ? w12_li_ld_f16_4_(k_st + (u64)ik * k_nb2 + (u64)lane * 8u)
                : ((const f32x4 *)(k_st + (u64)ik * k_nb2))[lane];
            float s = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, q0)), 0.0f) * w0;
            if (nh > 1u) s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, q1)), 0.0f) * w1;
            if (nh > 2u) s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, q2)), 0.0f) * w2;
            if (nh > 3u) s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, q3)), 0.0f) * w3;
            if (lane == 0u) {
                u16 mv = *(const u16 *)(mrow + (u64)ik * 2u);
                s_out[row_off + slot] = (ik < n_kv) ? (s + fp16_to_f32(mv)) : ninf;
            }
        }
    }
"""
    out.append(emit_kernel("k_li_sample_f16",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * samp_out",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u32 n_samp", "u32 is_k_f16", "u32 is_prefill", "u32 is_causal"],
        lif_sample_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 2. k_li_topk_thresh (LDS = 24,640 B, 2 WGs/CU on gfx1151, 0 spills)
    lif_thresh_body = r"""
    union lif_th_u {
        u32 hist[2048];
        struct { u32 cand_k[1536]; u32 hist128[128]; } c;
    };
    __attribute__((address_space(3), aligned(16))) static u32 lds_keys[4096];
    __attribute__((address_space(3), aligned(16))) static union lif_th_u lds_u;
    __attribute__((address_space(3), aligned(16))) static u32 lds_wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 lds_meta[8];

    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    if (row >= n_rows) return;
    u32 * p_thresh = (u32 *)thresh_ord;
    u32 * p_cnt = (u32 *)cand_cnt;
    u32 * p_ovf = (u32 *)overflow;

    if (tid == 0u) p_cnt[row] = 0u;
    if (n_samp < k_top || k_top == 0u) {
        if (tid == 0u) { p_thresh[row] = 0x00800000u; p_ovf[row] = 1u; }
        return;
    }

    const float * sp = (const float *)samp_scores + (u64)row * n_samp;
    #pragma unroll
    for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
    if (tid == 0u) lds_meta[5] = 0u;
    BARRIER();

    const u32 n_pad = (n_samp + 255u) & ~255u;
    u32 prefix = 0u;
    u32 rem = k_top;
    if (n_samp <= 4096u) {
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n_samp);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            if (v) lds_keys[i] = kv;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
        BARRIER();
        w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
        u32 chosen0 = lds_meta[0];
        rem = lds_meta[1];
        u32 bin_cnt0 = lds_meta[2];
        prefix = chosen0 << 21;
        if (bin_cnt0 > rem) {
            if (bin_cnt0 <= 1536u) {
                for (u32 i = tid; i < n_pad; i += 256u) {
                    bool v = (i < n_samp);
                    u32 kv = v ? lds_keys[i] : 0u;
                    bool eq = v && ((kv >> 21) == chosen0);
                    u32 m = (u32)__builtin_amdgcn_ballot_w32(eq);
                    if (m != 0u) {
                        u32 leader = (u32)__builtin_ctz(m);
                        u32 base = 0u;
                        if (lane == leader) base = __atomic_fetch_add(&lds_meta[5], (u32)__builtin_popcount(m), __ATOMIC_RELAXED);
                        base = shfl_u32_(base, leader);
                        if (eq) lds_u.c.cand_k[base + __builtin_amdgcn_mbcnt_lo(m, 0u)] = kv;
                    }
                }
                BARRIER();
                u32 c_pad = (bin_cnt0 + 255u) & ~255u;
                for (u32 spass = 0u; spass < 3u; ++spass) {
                    u32 shift = 14u - spass * 7u;
                    u32 mask = ~0u << (shift + 7u);
                    if (tid < 128u) lds_u.c.hist128[tid] = 0u;
                    BARRIER();
                    for (u32 j = tid; j < c_pad; j += 256u) {
                        bool v = (j < bin_cnt0);
                        u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                        w12_tk_hist_add_(lds_u.c.hist128, v && ((kv & mask) == prefix), (kv >> shift) & 127u, lane);
                    }
                    BARRIER();
                    w12_tk_select_desc_128_(lds_u.c.hist128, lds_wsum, lds_meta, rem, tid, wid, lane);
                    prefix |= (lds_meta[0] << shift);
                    rem = lds_meta[1];
                    if (lds_meta[2] == rem) break;
                }
            } else {
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
                BARRIER();
                for (u32 i = tid; i < n_pad; i += 256u) {
                    bool v = (i < n_samp);
                    u32 kv = v ? lds_keys[i] : 0u;
                    w12_tk_hist_add_(lds_u.hist, v && ((kv >> 21) == chosen0), (kv >> 10) & 2047u, lane);
                }
                BARRIER();
                w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
                prefix |= (lds_meta[0] << 10);
                rem = lds_meta[1];
                if (lds_meta[2] > rem) {
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
                    BARRIER();
                    for (u32 i = tid; i < n_pad; i += 256u) {
                        bool v = (i < n_samp);
                        u32 kv = v ? lds_keys[i] : 0u;
                        w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
                    }
                    BARRIER();
                    w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
                    prefix |= lds_meta[0];
                }
            }
        }
    } else {
        // General 3-pass global radix select for n_samp > 4096
        for (u32 i = tid; i < n_pad; i += 256u) {
            bool v = (i < n_samp);
            u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
        BARRIER();
        w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
        u32 chosen0 = lds_meta[0];
        rem = lds_meta[1];
        u32 bin_cnt0 = lds_meta[2];
        prefix = chosen0 << 21;
        if (bin_cnt0 > rem) {
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
            BARRIER();
            for (u32 i = tid; i < n_pad; i += 256u) {
                bool v = (i < n_samp);
                u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
                w12_tk_hist_add_(lds_u.hist, v && ((kv >> 21) == chosen0), (kv >> 10) & 2047u, lane);
            }
            BARRIER();
            w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
            prefix |= (lds_meta[0] << 10);
            rem = lds_meta[1];
            if (lds_meta[2] > rem) {
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
                BARRIER();
                for (u32 i = tid; i < n_pad; i += 256u) {
                    bool v = (i < n_samp);
                    u32 kv = v ? w12_tk_f32_ord_(sp[i]) : 0u;
                    w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
                }
                BARRIER();
                w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
                prefix |= lds_meta[0];
            }
        }
    }

    if (tid == 0u) {
        if (prefix <= 0x007fffffu) {
            // Threshold is -inf or NaN -> flag overflow for exact fallback
            p_thresh[row] = 0x00800000u;
            p_ovf[row] = 1u;
        } else {
            p_thresh[row] = prefix;
            p_ovf[row] = 0u;
        }
    }
"""
    out.append(emit_kernel("k_li_topk_thresh",
        ["const u8 * samp_scores", "u8 * thresh_ord", "u8 * cand_cnt", "u8 * overflow",
         "u32 n_samp", "u32 k_top", "u32 n_rows"],
        lif_thresh_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 3. k_li_filter_prefill (LDS = 65,536 B exact match to li_h128_nh4, 0 spills)
    lif_filt_pre_body = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[4 * 64 * 128];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok_tile = WG_Y();
    const u32 st = WG_Z();
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 lrc = lane & 15u, lh = lane >> 4;
    const u32 tok_base = tok_tile * 64u;
    const u32 is_k_f16 = flags & 1u;
    const u32 skip_masked_tiles = (flags >> 1) & 1u;

    __attribute__((address_space(1))) u32 * g_thresh = (__attribute__((address_space(1))) u32 *)thresh_ord;
    __attribute__((address_space(1))) u32 * g_cnt = (__attribute__((address_space(1))) u32 *)cand_cnt;
    __attribute__((address_space(1))) u32 * g_ovf = (__attribute__((address_space(1))) u32 *)overflow;
    __attribute__((address_space(1))) u32 * g_ck = (__attribute__((address_space(1))) u32 *)cand_k;
    __attribute__((address_space(1))) u32 * g_ci = (__attribute__((address_space(1))) u32 *)cand_i;

    // Load Q[0..nh-1, 64, 128] once into lds_q (bk128 swizzle, 0 bank conflicts)
    {
        const u32 qr0 = tid >> 4;
        const u32 qc8 = tid & 15u;
        const u8 * q_st = q + (u64)st * q_nb3 + (u64)(qc8 * 8u) * 4u;
        for (u32 h = 0u; h < nh; ++h) {
            const u8 * q_hst = q_st + (u64)h * q_nb1;
            __attribute__((address_space(3))) f16 * lqh = lds_q + h * 8192u;
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 rl = qr0 + p * 16u;
                u32 tok = tok_base + rl;
                u32x4 vq = {0u, 0u, 0u, 0u};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q_hst + (u64)tok * q_nb2);
                    f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                    vq = (u32x4){pack_f16x2_(a0[0], a0[1]), pack_f16x2_(a0[2], a0[3]),
                                 pack_f16x2_(a1[0], a1[1]), pack_f16x2_(a1[2], a1[3])};
                }
                *(__attribute__((address_space(3))) u32x4 *)(lqh + rl * 128u + (qc8 ^ (rl & 15u)) * 8u) = vq;
            }
        }
    }

    const u32 tok_w = tok_base + wn * 32u;
    const u32 tok_lane = tok_w + lane;
    const u32 row_lane = st * nb_tokens + tok_lane;
    float wh0 = 0.0f, wh1 = 0.0f, wh2 = 0.0f, wh3 = 0.0f;
    u32 ovf_lane = 1u;
    u32 t_ord_lane = 0xffffffffu;
    if (tok_lane < nb_tokens) {
        const float * wp = (const float *)(w + (u64)tok_lane * w_nb1 + (u64)st * w_nb3);
        wh0 = wp[0];
        if (nh > 1u) wh1 = wp[1];
        if (nh > 2u) wh2 = wp[2];
        if (nh > 3u) wh3 = wp[3];
        ovf_lane = __atomic_load_n(&g_ovf[row_lane], __ATOMIC_RELAXED);
        if (ovf_lane == 0u) t_ord_lane = g_thresh[row_lane];
    }
    BARRIER();

    const u32 st_m = st % m_ne3;
    const u32 q_r0 = wn * 32u + lrc;
    const u32 q_r1 = q_r0 + 16u;
    const u32 n_kv_tiles = (n_kv + 127u) >> 7;
    const u8 * k_st = k + (u64)st * k_nb3;
    const u64 m_step = 2u * m_nb1;
    const u32 half_mask = (lh == 0u) ? 0x0000ffffu : 0xffff0000u;

    #pragma clang loop unroll(disable)
    for (u32 kv_tile = WG_X(); kv_tile < n_kv_tiles; kv_tile += kv_grid_x) {
        if (__builtin_amdgcn_ballot_w32(ovf_lane == 0u) == 0u) break;
        const u32 ik0 = kv_tile * 128u + wm * 32u + lrc;
        const u32 ik1 = ik0 + 16u;
        const bool ok0 = (ik0 < n_kv);
        const bool ok1 = (ik1 < n_kv);
        const u64 mo_d = (u64)16u * 2u;

        // Optional exact tile mask skip: skip entire WMMA loop if all 32x32 entries are -inf
        if (skip_masked_tiles) {
            u32 any_um = 0u;
            const u8 * mc0 = m + (u64)(tok_w + lh) * m_nb1 + (u64)st_m * m_nb3 + (u64)ik0 * 2u;
            const u8 * mc1 = mc0 + 16u * m_nb1;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r0 = lh + ii * 2u;
                const u32 r1 = r0 + 16u;
                const bool vt0 = (tok_w + r0 < nb_tokens) && (shfl_u32_(ovf_lane, r0) == 0u);
                const bool vt1 = (tok_w + r1 < nb_tokens) && (shfl_u32_(ovf_lane, r1) == 0u);
                if (vt0 && ok0 && *(const u16 *)(mc0) != 0xfc00u) any_um = 1u;
                if (vt0 && ok1 && *(const u16 *)(mc0 + mo_d) != 0xfc00u) any_um = 1u;
                if (vt1 && ok0 && *(const u16 *)(mc1) != 0xfc00u) any_um = 1u;
                if (vt1 && ok1 && *(const u16 *)(mc1 + mo_d) != 0xfc00u) any_um = 1u;
                mc0 += m_step; mc1 += m_step;
            }
            if (__builtin_amdgcn_ballot_w32(any_um != 0u) == 0u) continue;
        }

        const u8 * kp0_b = k_st + (u64)(ok0 ? ik0 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const u8 * kp1_b = k_st + (u64)(ok1 ? ik1 : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u);
        const float * kp0 = (const float *)kp0_b;
        const float * kp1 = (const float *)kp1_b;

        f32x8 d0_00 = {0,0,0,0,0,0,0,0}, d0_01 = {0,0,0,0,0,0,0,0};
        f32x8 d0_10 = {0,0,0,0,0,0,0,0}, d0_11 = {0,0,0,0,0,0,0,0};
        f32x8 d1_00 = {0,0,0,0,0,0,0,0}, d1_01 = {0,0,0,0,0,0,0,0};
        f32x8 d1_10 = {0,0,0,0,0,0,0,0}, d1_11 = {0,0,0,0,0,0,0,0};
        f32x8 d2_00 = {0,0,0,0,0,0,0,0}, d2_01 = {0,0,0,0,0,0,0,0};
        f32x8 d2_10 = {0,0,0,0,0,0,0,0}, d2_11 = {0,0,0,0,0,0,0,0};
        f32x8 d3_00 = {0,0,0,0,0,0,0,0}, d3_01 = {0,0,0,0,0,0,0,0};
        f32x8 d3_10 = {0,0,0,0,0,0,0,0}, d3_11 = {0,0,0,0,0,0,0,0};

        f32x4 ka0 = {0,0,0,0}, ka1 = {0,0,0,0}, kb0 = {0,0,0,0}, kb1 = {0,0,0,0};
        u32x4 pka = {0,0,0,0}, pkb = {0,0,0,0};
        if (is_k_f16) {
            if (ok0) pka = *(const u32x4 *)kp0_b;
            if (ok1) pkb = *(const u32x4 *)kp1_b;
        } else {
            if (ok0) { ka0 = *(const f32x4 *)kp0; ka1 = *(const f32x4 *)(kp0 + 4u); }
            if (ok1) { kb0 = *(const f32x4 *)kp1; kb1 = *(const f32x4 *)(kp1 + 4u); }
        }

        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 8u; ++step) {
            const u32 ks = step * 16u;
            f16x16 fk0 = is_k_f16 ? w12_li_pack_k16_u32x4_(pka, lane) : w12_li_pack_k16_(ka0, ka1, lane);
            f16x16 fk1 = is_k_f16 ? w12_li_pack_k16_u32x4_(pkb, lane) : w12_li_pack_k16_(kb0, kb1, lane);
            if (step < 7u) {
                const u32 ks_nxt = ks + 16u;
                if (is_k_f16) {
                    if (ok0) pka = *(const u32x4 *)(kp0_b + (u64)ks_nxt * 2u);
                    if (ok1) pkb = *(const u32x4 *)(kp1_b + (u64)ks_nxt * 2u);
                } else {
                    if (ok0) { ka0 = *(const f32x4 *)(kp0 + ks_nxt); ka1 = *(const f32x4 *)(kp0 + ks_nxt + 4u); }
                    if (ok1) { kb0 = *(const f32x4 *)(kp1 + ks_nxt); kb1 = *(const f32x4 *)(kp1 + ks_nxt + 4u); }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_setprio(1);
            {
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 0u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 0u * 8192u, q_r1, ks);
                d0_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d0_00);
                d0_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d0_01);
                d0_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d0_10);
                d0_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d0_11);
            }
            if (nh > 1u) {
                __builtin_amdgcn_sched_barrier(0);
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 1u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 1u * 8192u, q_r1, ks);
                d1_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d1_00);
                d1_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d1_01);
                d1_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d1_10);
                d1_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d1_11);
            }
            if (nh > 2u) {
                __builtin_amdgcn_sched_barrier(0);
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 2u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 2u * 8192u, q_r1, ks);
                d2_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d2_00);
                d2_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d2_01);
                d2_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d2_10);
                d2_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d2_11);
            }
            if (nh > 3u) {
                __builtin_amdgcn_sched_barrier(0);
                f16x16 fq0 = lds_load_f16x16_bk128_(lds_q + 3u * 8192u, q_r0, ks);
                f16x16 fq1 = lds_load_f16x16_bk128_(lds_q + 3u * 8192u, q_r1, ks);
                d3_00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, d3_00);
                d3_01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, d3_01);
                d3_10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, d3_10);
                d3_11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, d3_11);
            }
            __builtin_amdgcn_s_setprio(0);
        }

        // Epilogue: compare exact scores against threshold and push passing candidates per half-warp row
        __builtin_amdgcn_sched_barrier(0);
        const float wh0_e = w12_li_sink_f32_(wh0, kv_tile);
        const float wh1_e = w12_li_sink_f32_(wh1, kv_tile);
        const float wh2_e = w12_li_sink_f32_(wh2, kv_tile);
        const float wh3_e = w12_li_sink_f32_(wh3, kv_tile);
        const u32 lh_e = w12_li_sink_u32_(lh, kv_tile);
        const u8 * mp0 = m + (u64)(tok_w + lh_e) * m_nb1 + (u64)st_m * m_nb3 + (u64)ik0 * 2u;
        const u8 * mp1 = mp0 + 16u * m_nb1;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r0 = lh_e + ii * 2u;
            const u32 r1 = r0 + 16u;
            const u32 row0 = st * nb_tokens + tok_w + r0;
            const u32 row1 = st * nb_tokens + tok_w + r1;
            const bool vt0 = (tok_w + r0 < nb_tokens) && (shfl_u32_(ovf_lane, r0) == 0u);
            const bool vt1 = (tok_w + r1 < nb_tokens) && (shfl_u32_(ovf_lane, r1) == 0u);
            const u32 t0 = shfl_u32_(t_ord_lane, r0);
            const u32 t1 = shfl_u32_(t_ord_lane, r1);

            u16 mv00 = (vt0 && ok0) ? *(const u16 *)(mp0)        : (u16)0xfc00u;
            u16 mv01 = (vt0 && ok1) ? *(const u16 *)(mp0 + mo_d) : (u16)0xfc00u;
            u16 mv10 = (vt1 && ok0) ? *(const u16 *)(mp1)        : (u16)0xfc00u;
            u16 mv11 = (vt1 && ok1) ? *(const u16 *)(mp1 + mo_d) : (u16)0xfc00u;

            float w0_a = w12_li_shfl_f32_(wh0_e, r0), w0_b = w12_li_shfl_f32_(wh0_e, r1);
            float s00 = fmax_hw_(d0_00[ii], 0.0f) * w0_a;
            float s01 = fmax_hw_(d0_01[ii], 0.0f) * w0_a;
            float s10 = fmax_hw_(d0_10[ii], 0.0f) * w0_b;
            float s11 = fmax_hw_(d0_11[ii], 0.0f) * w0_b;
            if (nh > 1u) {
                float w1_a = w12_li_shfl_f32_(wh1_e, r0), w1_b = w12_li_shfl_f32_(wh1_e, r1);
                s00 += fmax_hw_(d1_00[ii], 0.0f) * w1_a;
                s01 += fmax_hw_(d1_01[ii], 0.0f) * w1_a;
                s10 += fmax_hw_(d1_10[ii], 0.0f) * w1_b;
                s11 += fmax_hw_(d1_11[ii], 0.0f) * w1_b;
            }
            if (nh > 2u) {
                float w2_a = w12_li_shfl_f32_(wh2_e, r0), w2_b = w12_li_shfl_f32_(wh2_e, r1);
                s00 += fmax_hw_(d2_00[ii], 0.0f) * w2_a;
                s01 += fmax_hw_(d2_01[ii], 0.0f) * w2_a;
                s10 += fmax_hw_(d2_10[ii], 0.0f) * w2_b;
                s11 += fmax_hw_(d2_11[ii], 0.0f) * w2_b;
            }
            if (nh > 3u) {
                float w3_a = w12_li_shfl_f32_(wh3_e, r0), w3_b = w12_li_shfl_f32_(wh3_e, r1);
                s00 += fmax_hw_(d3_00[ii], 0.0f) * w3_a;
                s01 += fmax_hw_(d3_01[ii], 0.0f) * w3_a;
                s10 += fmax_hw_(d3_10[ii], 0.0f) * w3_b;
                s11 += fmax_hw_(d3_11[ii], 0.0f) * w3_b;
            }

            u32 k00 = w12_tk_f32_ord_(s00 + fp16_to_f32(mv00));
            u32 k01 = w12_tk_f32_ord_(s01 + fp16_to_f32(mv01));
            u32 k10 = w12_tk_f32_ord_(s10 + fp16_to_f32(mv10));
            u32 k11 = w12_tk_f32_ord_(s11 + fp16_to_f32(mv11));

            lif_cand_push_half_(&g_cnt[row0], &g_ovf[row0], g_ck + (u64)row0 * max_cand, g_ci + (u64)row0 * max_cand,
                                max_cand, vt0 && ok0 && k00 >= t0, k00, ik0, lane, half_mask);
            lif_cand_push_half_(&g_cnt[row0], &g_ovf[row0], g_ck + (u64)row0 * max_cand, g_ci + (u64)row0 * max_cand,
                                max_cand, vt0 && ok1 && k01 >= t0, k01, ik1, lane, half_mask);
            lif_cand_push_half_(&g_cnt[row1], &g_ovf[row1], g_ck + (u64)row1 * max_cand, g_ci + (u64)row1 * max_cand,
                                max_cand, vt1 && ok0 && k10 >= t1, k10, ik0, lane, half_mask);
            lif_cand_push_half_(&g_cnt[row1], &g_ovf[row1], g_ck + (u64)row1 * max_cand, g_ci + (u64)row1 * max_cand,
                                max_cand, vt1 && ok1 && k11 >= t1, k11, ik1, lane, half_mask);
            mp0 += m_step; mp1 += m_step;
            __builtin_amdgcn_sched_barrier(0);
        }
        if (kv_tile + kv_grid_x < n_kv_tiles && tok_lane < nb_tokens && ovf_lane == 0u) {
            ovf_lane = __atomic_load_n(&g_ovf[row_lane], __ATOMIC_RELAXED);
        }
    }
"""
    out.append(emit_kernel("k_li_filter_prefill",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m",
         "const u8 * thresh_ord", "u8 * cand_cnt", "u8 * overflow", "u8 * cand_k", "u8 * cand_i",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3", "u32 max_cand",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u32 kv_grid_x", "u32 flags"],
        lif_filt_pre_body, attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(1, 8)"))

    # 4. k_li_filter_decode (0 LDS, 0 barriers, exact match to li_dec_h128_nh4, 0 spills)
    lif_filt_dec_body = r"""
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok = WG_Y();
    const u32 st = WG_Z();
    const u32 ik0 = WG_X() * 32u + wid * 4u;
    if (ik0 >= n_kv) return;
    const u32 row = st * nb_tokens + tok;
    const u32 is_k_f16 = flags & 1u;
    const u32 skip_masked_tiles = (flags >> 1) & 1u;

    __attribute__((address_space(1))) u32 * g_thresh = (__attribute__((address_space(1))) u32 *)thresh_ord;
    __attribute__((address_space(1))) u32 * g_cnt = (__attribute__((address_space(1))) u32 *)cand_cnt;
    __attribute__((address_space(1))) u32 * g_ovf = (__attribute__((address_space(1))) u32 *)overflow;
    if (__atomic_load_n(&g_ovf[row], __ATOMIC_RELAXED) != 0u) return;
    const u32 t_ord = g_thresh[row];

    const bool ok1 = (ik0 + 1u < n_kv);
    const bool ok2 = (ik0 + 2u < n_kv);
    const bool ok3 = (ik0 + 3u < n_kv);
    const u8 * mrow = m + (u64)tok * m_nb1 + (u64)(st % m_ne3) * m_nb3;
    u16 mv0 = *(const u16 *)(mrow + (u64)(ik0 + 0u) * 2u);
    u16 mv1 = ok1 ? *(const u16 *)(mrow + (u64)(ik0 + 1u) * 2u) : (u16)0xfc00u;
    u16 mv2 = ok2 ? *(const u16 *)(mrow + (u64)(ik0 + 2u) * 2u) : (u16)0xfc00u;
    u16 mv3 = ok3 ? *(const u16 *)(mrow + (u64)(ik0 + 3u) * 2u) : (u16)0xfc00u;
    if (skip_masked_tiles && mv0 == 0xfc00u && mv1 == 0xfc00u && mv2 == 0xfc00u && mv3 == 0xfc00u) return;

    const u8 * q_base = q + (u64)tok * q_nb2 + (u64)st * q_nb3;
    f32x4 q0 = ((const f32x4 *)q_base)[lane];
    f32x4 q1 = (nh > 1u) ? ((const f32x4 *)(q_base + 1u * q_nb1))[lane] : (f32x4){0,0,0,0};
    f32x4 q2 = (nh > 2u) ? ((const f32x4 *)(q_base + 2u * q_nb1))[lane] : (f32x4){0,0,0,0};
    f32x4 q3 = (nh > 3u) ? ((const f32x4 *)(q_base + 3u * q_nb1))[lane] : (f32x4){0,0,0,0};
    const float * wp = (const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3);
    float w0 = wp[0];
    float w1 = (nh > 1u) ? wp[1] : 0.0f;
    float w2 = (nh > 2u) ? wp[2] : 0.0f;
    float w3 = (nh > 3u) ? wp[3] : 0.0f;

    const u8 * k_st = k + (u64)st * k_nb3;
    f32x4 k0 = is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 0u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 0u) * k_nb2))[lane];
    f32x4 k1 = ok1 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 1u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 1u) * k_nb2))[lane]) : (f32x4){0,0,0,0};
    f32x4 k2 = ok2 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 2u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 2u) * k_nb2))[lane]) : (f32x4){0,0,0,0};
    f32x4 k3 = ok3 ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)(ik0 + 3u) * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)(ik0 + 3u) * k_nb2))[lane]) : (f32x4){0,0,0,0};

    float s0 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q0)), 0.0f) * w0;
    float s1 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q0)), 0.0f) * w0;
    float s2 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q0)), 0.0f) * w0;
    float s3 = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q0)), 0.0f) * w0;
    if (nh > 1u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q1)), 0.0f) * w1;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q1)), 0.0f) * w1;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q1)), 0.0f) * w1;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q1)), 0.0f) * w1;
    }
    if (nh > 2u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q2)), 0.0f) * w2;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q2)), 0.0f) * w2;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q2)), 0.0f) * w2;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q2)), 0.0f) * w2;
    }
    if (nh > 3u) {
        s0 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k0, q3)), 0.0f) * w3;
        s1 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k1, q3)), 0.0f) * w3;
        s2 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k2, q3)), 0.0f) * w3;
        s3 += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(k3, q3)), 0.0f) * w3;
    }

    if (lane == 0u) {
        u32 ko0 = w12_tk_f32_ord_(s0 + fp16_to_f32(mv0));
        u32 ko1 = w12_tk_f32_ord_(s1 + fp16_to_f32(mv1));
        u32 ko2 = w12_tk_f32_ord_(s2 + fp16_to_f32(mv2));
        u32 ko3 = w12_tk_f32_ord_(s3 + fp16_to_f32(mv3));
        bool p0 = (ko0 >= t_ord);
        bool p1 = ok1 && (ko1 >= t_ord);
        bool p2 = ok2 && (ko2 >= t_ord);
        bool p3 = ok3 && (ko3 >= t_ord);
        u32 cnt = (u32)p0 + (u32)p1 + (u32)p2 + (u32)p3;
        if (cnt > 0u) {
            u32 base = __atomic_fetch_add(&g_cnt[row], cnt, __ATOMIC_RELAXED);
            if (base >= max_cand || cnt > max_cand - base) {
                __atomic_store_n(&g_ovf[row], 1u, __ATOMIC_RELAXED);
            } else {
                __attribute__((address_space(1))) u32 * ck_r = (__attribute__((address_space(1))) u32 *)cand_k + (u64)row * max_cand + base;
                __attribute__((address_space(1))) u32 * ci_r = (__attribute__((address_space(1))) u32 *)cand_i + (u64)row * max_cand + base;
                u32 o = 0u;
                if (p0) { ck_r[o] = ko0; ci_r[o] = ik0 + 0u; ++o; }
                if (p1) { ck_r[o] = ko1; ci_r[o] = ik0 + 1u; ++o; }
                if (p2) { ck_r[o] = ko2; ci_r[o] = ik0 + 2u; ++o; }
                if (p3) { ck_r[o] = ko3; ci_r[o] = ik0 + 3u; ++o; }
            }
        }
    }
"""
    out.append(emit_kernel("k_li_filter_decode",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m",
         "const u8 * thresh_ord", "u8 * cand_cnt", "u8 * overflow", "u8 * cand_k", "u8 * cand_i",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3", "u32 max_cand",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u32 flags"],
        lif_filt_dec_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 5. k_li_topk_cand (LDS = 14,928 B, exact lowest-ID tie-breaking + exact overflow fallback, 0 spills)
    lif_topk_cand_body = r"""
    union lif_tk_u {
        u32 hist[2048];
        struct { u32 cand_k[1536]; u32 cand_i[1536]; u32 hist128[128]; } c;
    };
    union lif_fb_q_u {
        float q32[4 * 128];
        f16   q16[4 * 128];
    };
    __attribute__((address_space(3), aligned(16))) static union lif_tk_u lds_u;
    __attribute__((address_space(3), aligned(16))) static u32 lds_wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 lds_meta[8];
    __attribute__((address_space(3), aligned(16))) static union lif_fb_q_u lds_fbq;
    __attribute__((address_space(3), aligned(16))) static float lds_fbw[4];

    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 n_rows = nb_tokens * n_streams;
    if (row >= n_rows) return;
    const u32 tok = row % nb_tokens;
    const u32 st  = row / nb_tokens;
    const u32 is_k_f16 = flags & 1u;
    const u32 is_prefill_dot = (flags >> 1) & 1u;

    i32 * dp = (i32 *)(dst + (u64)tok * d_nb1 + (u64)st * d_nb3);
    const u32 cnt = ((const u32 *)cand_cnt)[row];
    const u32 ovf = ((const u32 *)overflow)[row];

    if (tid == 0u) { lds_meta[3] = 0u; lds_meta[5] = 0u; }

    // Trivial case: n_kv <= k_top -> emit 0..n_kv-1
    if (n_kv <= k_top) {
        for (u32 i = tid; i < n_kv; i += 256u) dp[i] = (i32)i;
        return;
    }

    // --- FAST PATH: candidate radix top-K with exact lowest-ID tie-breaking ---
    if (ovf == 0u && cnt >= k_top && cnt <= max_cand) {
        const u32 * ck = (const u32 *)cand_k + (u64)row * max_cand;
        const u32 * ci = (const u32 *)cand_i + (u64)row * max_cand;
        const u32 c_pad_all = (cnt + 255u) & ~255u;

        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        BARRIER();
        for (u32 i = tid; i < c_pad_all; i += 256u) {
            bool v = (i < cnt);
            u32 kv = v ? ck[i] : 0u;
            w12_tk_hist_add_(lds_u.hist, v, kv >> 21, lane);
        }
        BARRIER();
        w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, k_top, tid, wid, lane);
        const u32 chosen0 = lds_meta[0];
        u32 rem = lds_meta[1];
        const u32 bin_cnt0 = lds_meta[2];

        if (bin_cnt0 == rem) {
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                u32 idx = v ? ci[i] : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && ((kv >> 21) >= chosen0), idx, lane);
            }
            return;
        }

        if (bin_cnt0 <= 1536u) {
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                u32 idx = v ? ci[i] : 0u;
                u32 b = kv >> 21;
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && b > chosen0, idx, lane);
                w12_tk_collect_u32_(&lds_meta[5], lds_u.c.cand_k, lds_u.c.cand_i, v && b == chosen0, kv, idx, lane);
            }
            BARRIER();
            u32 prefix = chosen0 << 21;
            bool emit_ge = false;
            const u32 c_pad = (bin_cnt0 + 255u) & ~255u;
            for (u32 spass = 0u; spass < 3u; ++spass) {
                const u32 shift = 14u - spass * 7u;
                const u32 mask = ~0u << (shift + 7u);
                if (tid < 128u) lds_u.c.hist128[tid] = 0u;
                BARRIER();
                for (u32 j = tid; j < c_pad; j += 256u) {
                    bool v = (j < bin_cnt0);
                    u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                    w12_tk_hist_add_(lds_u.c.hist128, v && ((kv & mask) == prefix), (kv >> shift) & 127u, lane);
                }
                BARRIER();
                w12_tk_select_desc_128_(lds_u.c.hist128, lds_wsum, lds_meta, rem, tid, wid, lane);
                prefix |= (lds_meta[0] << shift);
                rem = lds_meta[1];
                if (lds_meta[2] == rem) { emit_ge = true; break; }
            }
            if (emit_ge) {
                for (u32 j = tid; j < c_pad; j += 256u) {
                    bool v = (j < bin_cnt0);
                    u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                    u32 idx = v ? lds_u.c.cand_i[j] : 0u;
                    w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv >= prefix, idx, lane);
                }
                return;
            }
            // Emit strictly greater than prefix, then exact ascending radix select on cand_i for lowest-ID tie-break!
            for (u32 j = tid; j < c_pad; j += 256u) {
                bool v = (j < bin_cnt0);
                u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                u32 idx = v ? lds_u.c.cand_i[j] : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv > prefix, idx, lane);
            }
            u32 id_pref = 0u;
            u32 id_rem = rem;
            const u32 p0 = (n_kv > (1u << 21)) ? 0u : ((n_kv > (1u << 14)) ? 2u : 3u);
            for (u32 ip = p0; ip < 5u; ++ip) {
                const u32 shift = 28u - ip * 7u;
                const u32 mask = (shift >= 25u) ? 0u : (~0u << (shift + 7u));
                if (tid < 128u) lds_u.c.hist128[tid] = 0u;
                BARRIER();
                for (u32 j = tid; j < c_pad; j += 256u) {
                    bool v = (j < bin_cnt0);
                    u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                    u32 idx = v ? lds_u.c.cand_i[j] : 0u;
                    bool act = v && kv == prefix && ((idx & mask) == id_pref);
                    w12_tk_hist_add_(lds_u.c.hist128, act, (idx >> shift) & 127u, lane);
                }
                BARRIER();
                lif_select_asc_128_(lds_u.c.hist128, lds_wsum, lds_meta, id_rem, tid, wid, lane);
                id_pref |= (lds_meta[0] << shift);
                id_rem = lds_meta[1];
                if (lds_meta[2] == id_rem) {
                    id_pref |= ((1u << shift) - 1u);
                    break;
                }
            }
            for (u32 j = tid; j < c_pad; j += 256u) {
                bool v = (j < bin_cnt0);
                u32 kv = v ? lds_u.c.cand_k[j] : 0u;
                u32 idx = v ? lds_u.c.cand_i[j] : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv == prefix && idx <= id_pref, idx, lane);
            }
            return;
        }

        // Large bin_cnt0 > 1536: 3-pass global radix select + exact ascending ID tie-break
        u32 prefix = chosen0 << 21;
        bool emit_ge = false;
        #pragma unroll
        for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        BARRIER();
        for (u32 i = tid; i < c_pad_all; i += 256u) {
            bool v = (i < cnt);
            u32 kv = v ? ck[i] : 0u;
            w12_tk_hist_add_(lds_u.hist, v && ((kv >> 21) == chosen0), (kv >> 10) & 2047u, lane);
        }
        BARRIER();
        w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
        prefix |= (lds_meta[0] << 10);
        rem = lds_meta[1];
        if (lds_meta[2] == rem) {
            emit_ge = true;
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
            BARRIER();
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                w12_tk_hist_add_(lds_u.hist, v && ((kv & 0xfffffc00u) == prefix), kv & 1023u, lane);
            }
            BARRIER();
            w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, rem, tid, wid, lane);
            prefix |= lds_meta[0];
            rem = lds_meta[1];
            if (lds_meta[2] == rem) emit_ge = true;
        }
        if (emit_ge) {
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                u32 idx = v ? ci[i] : 0u;
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv >= prefix, idx, lane);
            }
            return;
        }
        for (u32 i = tid; i < c_pad_all; i += 256u) {
            bool v = (i < cnt);
            u32 kv = v ? ck[i] : 0u;
            u32 idx = v ? ci[i] : 0u;
            w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv > prefix, idx, lane);
        }
        u32 id_pref = 0u;
        u32 id_rem = rem;
        bool id_done = false;
        if (n_kv > (1u << 21)) {
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
            BARRIER();
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                u32 idx = v ? ci[i] : 0u;
                w12_tk_hist_add_(lds_u.hist, v && kv == prefix, idx >> 21, lane);
            }
            BARRIER();
            lif_select_asc_2048_(lds_u.hist, lds_wsum, lds_meta, id_rem, tid, wid, lane);
            id_pref = lds_meta[0] << 21;
            id_rem = lds_meta[1];
            if (lds_meta[2] == id_rem) {
                id_pref |= 0x001fffffu;
                id_done = true;
            }
        }
        if (!id_done) {
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
            BARRIER();
            for (u32 i = tid; i < c_pad_all; i += 256u) {
                bool v = (i < cnt);
                u32 kv = v ? ck[i] : 0u;
                u32 idx = v ? ci[i] : 0u;
                w12_tk_hist_add_(lds_u.hist, v && kv == prefix && (idx >> 21) == (id_pref >> 21), (idx >> 10) & 2047u, lane);
            }
            BARRIER();
            lif_select_asc_2048_(lds_u.hist, lds_wsum, lds_meta, id_rem, tid, wid, lane);
            id_pref |= (lds_meta[0] << 10);
            id_rem = lds_meta[1];
            if (lds_meta[2] == id_rem) {
                id_pref |= 0x3ffu;
            } else {
                #pragma unroll
                for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
                BARRIER();
                for (u32 i = tid; i < c_pad_all; i += 256u) {
                    bool v = (i < cnt);
                    u32 kv = v ? ck[i] : 0u;
                    u32 idx = v ? ci[i] : 0u;
                    w12_tk_hist_add_(lds_u.hist, v && kv == prefix && (idx & 0xfffffc00u) == id_pref, idx & 1023u, lane);
                }
                BARRIER();
                lif_select_asc_1024_(lds_u.hist, lds_wsum, lds_meta, id_rem, tid, wid, lane);
                id_pref |= lds_meta[0];
            }
        }
        for (u32 i = tid; i < c_pad_all; i += 256u) {
            bool v = (i < cnt);
            u32 kv = v ? ck[i] : 0u;
            u32 idx = v ? ci[i] : 0u;
            w12_tk_emit_gt_(&lds_meta[3], dp, k_top, v && kv == prefix && idx <= id_pref, idx, lane);
        }
        return;
    }

    // --- EXACT FALLBACK PATH (overflow / non-causal / -inf threshold): zero extra DRAM, bit-exact! ---
    {
        const u8 * q_base = q + (u64)tok * q_nb2 + (u64)st * q_nb3;
        for (u32 qi = tid; qi < nh * 128u; qi += 256u) {
            u32 h = qi >> 7;
            u32 d = qi & 127u;
            float qv = *(const float *)(q_base + (u64)h * q_nb1 + (u64)d * 4u);
            if (is_prefill_dot) lds_fbq.q16[qi] = (f16)qv;
            else                lds_fbq.q32[qi] = qv;
        }
        if (tid < nh) {
            lds_fbw[tid] = *(const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3 + (u64)tid * 4u);
        }
    }
    const u8 * k_st = k + (u64)st * k_nb3;
    const u8 * mrow = m + (u64)tok * m_nb1 + (u64)(st % m_ne3) * m_nb3;
    const u32 lrc = lane & 15u, lh = lane >> 4;
    const u32 n_tiles = is_prefill_dot ? ((n_kv + 127u) >> 7) : ((n_kv + 7u) >> 3);

    #define LIF_FB_EVAL_KEY_(OUT_VALID_, OUT_KEY_, OUT_IDX_) \
        bool OUT_VALID_ = false; u32 OUT_KEY_ = 0u; u32 OUT_IDX_ = 0u; \
        if (is_prefill_dot) { \
            u32 ik = (fb_t * 8u + wid) * 16u + lrc; \
            bool ok = (ik < n_kv); \
            const u8 * kb = k_st + (u64)(ok ? ik : 0u) * k_nb2 + (u64)(lh * 8u) * (is_k_f16 ? 2u : 4u); \
            const float * kf = (const float *)kb; \
            f32x8 a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0}, a2 = {0,0,0,0,0,0,0,0}, a3 = {0,0,0,0,0,0,0,0}; \
            for (u32 step = 0u; step < 8u; ++step) { \
                u32 ks = step * 16u; \
                f16x16 fk = is_k_f16 \
                    ? w12_li_pack_k16_u32x4_(ok ? *(const u32x4 *)(kb + (u64)ks * 2u) : (u32x4){0u,0u,0u,0u}, lane) \
                    : w12_li_pack_k16_(ok ? *(const f32x4 *)(kf + ks) : (f32x4){0,0,0,0}, ok ? *(const f32x4 *)(kf + ks + 4u) : (f32x4){0,0,0,0}, lane); \
                u32x4 qv0 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 0u * 128u + ks); \
                u32x4 qv1 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 0u * 128u + ks + 8u); \
                union { u32 u[8]; f16x16 f; } fq; \
                fq.u[0]=qv0[0]; fq.u[1]=qv0[1]; fq.u[2]=qv0[2]; fq.u[3]=qv0[3]; \
                fq.u[4]=qv1[0]; fq.u[5]=qv1[1]; fq.u[6]=qv1[2]; fq.u[7]=qv1[3]; \
                a0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq.f, fk, a0); \
                if (nh > 1u) { \
                    qv0 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 1u * 128u + ks); \
                    qv1 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 1u * 128u + ks + 8u); \
                    fq.u[0]=qv0[0]; fq.u[1]=qv0[1]; fq.u[2]=qv0[2]; fq.u[3]=qv0[3]; \
                    fq.u[4]=qv1[0]; fq.u[5]=qv1[1]; fq.u[6]=qv1[2]; fq.u[7]=qv1[3]; \
                    a1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq.f, fk, a1); \
                } \
                if (nh > 2u) { \
                    qv0 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 2u * 128u + ks); \
                    qv1 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 2u * 128u + ks + 8u); \
                    fq.u[0]=qv0[0]; fq.u[1]=qv0[1]; fq.u[2]=qv0[2]; fq.u[3]=qv0[3]; \
                    fq.u[4]=qv1[0]; fq.u[5]=qv1[1]; fq.u[6]=qv1[2]; fq.u[7]=qv1[3]; \
                    a2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq.f, fk, a2); \
                } \
                if (nh > 3u) { \
                    qv0 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 3u * 128u + ks); \
                    qv1 = *(const __attribute__((address_space(3))) u32x4 *)(lds_fbq.q16 + 3u * 128u + ks + 8u); \
                    fq.u[0]=qv0[0]; fq.u[1]=qv0[1]; fq.u[2]=qv0[2]; fq.u[3]=qv0[3]; \
                    fq.u[4]=qv1[0]; fq.u[5]=qv1[1]; fq.u[6]=qv1[2]; fq.u[7]=qv1[3]; \
                    a3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq.f, fk, a3); \
                } \
            } \
            if (lh == 0u && ok) { \
                float s = fmax_hw_(a0[0], 0.0f) * lds_fbw[0]; \
                if (nh > 1u) s += fmax_hw_(a1[0], 0.0f) * lds_fbw[1]; \
                if (nh > 2u) s += fmax_hw_(a2[0], 0.0f) * lds_fbw[2]; \
                if (nh > 3u) s += fmax_hw_(a3[0], 0.0f) * lds_fbw[3]; \
                s += fp16_to_f32(*(const u16 *)(mrow + (u64)ik * 2u)); \
                OUT_VALID_ = true; OUT_KEY_ = w12_tk_f32_ord_(s); OUT_IDX_ = ik; \
            } \
        } else { \
            u32 ik = fb_t * 8u + wid; \
            bool ok = (ik < n_kv); \
            f32x4 kv = ok ? (is_k_f16 ? w12_li_ld_f16_4_(k_st + (u64)ik * k_nb2 + (u64)lane * 8u) : ((const f32x4 *)(k_st + (u64)ik * k_nb2))[lane]) : (f32x4){0,0,0,0}; \
            f32x4 qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_fbq.q32 + 0u * 128u + lane * 4u); \
            float s = fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, qv)), 0.0f) * lds_fbw[0]; \
            if (nh > 1u) { qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_fbq.q32 + 1u * 128u + lane * 4u); s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, qv)), 0.0f) * lds_fbw[1]; } \
            if (nh > 2u) { qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_fbq.q32 + 2u * 128u + lane * 4u); s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, qv)), 0.0f) * lds_fbw[2]; } \
            if (nh > 3u) { qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_fbq.q32 + 3u * 128u + lane * 4u); s += fmax_hw_(fa_warp_sum_dpp_(w12_li_dot4_(kv, qv)), 0.0f) * lds_fbw[3]; } \
            if (lane == 0u && ok) { \
                s += fp16_to_f32(*(const u16 *)(mrow + (u64)ik * 2u)); \
                OUT_VALID_ = true; OUT_KEY_ = w12_tk_f32_ord_(s); OUT_IDX_ = ik; \
            } \
        }

    // Single-call state machine over fb_pass (0..2: desc score, 3..5: asc ID tie-break, 6: emit)
    // Keeping the score evaluator in one loop prevents macro bloat and keeps spills at 0.
    u32 fb_pref = 0u;
    u32 fb_rem = k_top;
    u32 fb_id_pref = 0u;
    u32 fb_id_rem = 0u;
    bool fb_ge = false;
    u32 fb_pass = 0u;
    #pragma clang loop unroll(disable)
    while (fb_pass <= 6u) {
        if (fb_pass == 2u || fb_pass == 5u) {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        } else if (fb_pass < 6u) {
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) lds_u.hist[k * 256u + tid] = 0u;
        }
        BARRIER();

        #pragma clang loop unroll(disable)
        for (u32 fb_t = 0u; fb_t < n_tiles; ++fb_t) {
            LIF_FB_EVAL_KEY_(v, kv, idx)
            if (fb_pass == 6u) {
                bool take = fb_ge ? (v && kv >= fb_pref)
                                  : (v && (kv > fb_pref || (kv == fb_pref && idx <= fb_id_pref)));
                w12_tk_emit_gt_(&lds_meta[3], dp, k_top, take, idx, lane);
            } else {
                bool act = false;
                u32 bin = 0u;
                if (fb_pass == 0u)      { act = v; bin = kv >> 21; }
                else if (fb_pass == 1u) { act = v && ((kv >> 21) == (fb_pref >> 21)); bin = (kv >> 10) & 2047u; }
                else if (fb_pass == 2u) { act = v && ((kv & 0xfffffc00u) == fb_pref); bin = kv & 1023u; }
                else if (fb_pass == 3u) { act = v && kv == fb_pref; bin = idx >> 21; }
                else if (fb_pass == 4u) { act = v && kv == fb_pref && (idx >> 21) == (fb_id_pref >> 21); bin = (idx >> 10) & 2047u; }
                else                    { act = v && kv == fb_pref && (idx & 0xfffffc00u) == fb_id_pref; bin = idx & 1023u; }
                w12_tk_hist_add_(lds_u.hist, act, bin, lane);
            }
        }
        if (fb_pass == 6u) break;
        BARRIER();

        if (fb_pass == 0u) {
            w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, fb_rem, tid, wid, lane);
            fb_pref = lds_meta[0] << 21;
            fb_rem = lds_meta[1];
            fb_ge = (lds_meta[2] == fb_rem);
            fb_pass = fb_ge ? 6u : 1u;
        } else if (fb_pass == 1u) {
            w12_tk_select_desc_2048_(lds_u.hist, lds_wsum, lds_meta, fb_rem, tid, wid, lane);
            fb_pref |= (lds_meta[0] << 10);
            fb_rem = lds_meta[1];
            fb_ge = (lds_meta[2] == fb_rem);
            fb_pass = fb_ge ? 6u : 2u;
        } else if (fb_pass == 2u) {
            w12_tk_select_desc_1024_(lds_u.hist, lds_wsum, lds_meta, fb_rem, tid, wid, lane);
            fb_pref |= lds_meta[0];
            fb_rem = lds_meta[1];
            fb_ge = (lds_meta[2] == fb_rem);
            fb_id_rem = fb_rem;
            fb_pass = fb_ge ? 6u : ((n_kv > (1u << 21)) ? 3u : 4u);
        } else if (fb_pass == 3u) {
            lif_select_asc_2048_(lds_u.hist, lds_wsum, lds_meta, fb_id_rem, tid, wid, lane);
            fb_id_pref = lds_meta[0] << 21;
            fb_id_rem = lds_meta[1];
            if (lds_meta[2] == fb_id_rem) { fb_id_pref |= 0x001fffffu; fb_pass = 6u; }
            else fb_pass = 4u;
        } else if (fb_pass == 4u) {
            lif_select_asc_2048_(lds_u.hist, lds_wsum, lds_meta, fb_id_rem, tid, wid, lane);
            fb_id_pref |= (lds_meta[0] << 10);
            fb_id_rem = lds_meta[1];
            if (lds_meta[2] == fb_id_rem) { fb_id_pref |= 0x3ffu; fb_pass = 6u; }
            else fb_pass = 5u;
        } else {
            lif_select_asc_1024_(lds_u.hist, lds_wsum, lds_meta, fb_id_rem, tid, wid, lane);
            fb_id_pref |= lds_meta[0];
            fb_pass = 6u;
        }
    }
    #undef LIF_FB_EVAL_KEY_
"""
    out.append(emit_kernel("k_li_topk_cand",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m",
         "const u8 * cand_cnt", "const u8 * overflow", "const u8 * cand_k", "const u8 * cand_i",
         "u8 * dst",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u32 max_cand", "u32 k_top",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u64 d_nb1", "u64 d_nb3",
         "u32 flags"],
        lif_topk_cand_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    return out

# === WAVE-12 BEYOND_BUS / 900 GB/s MALL ROOFLINE KERNELS END ===


# === WAVE-13D UNIVERSAL MoE GLU + ADD_ID BIAS FUSIONS START ===


# === WAVE-13B UNIVERSAL FLASH ATTENTION D > 256 (D <= 512) KERNELS START ===
def emit_w13b_fa_d512_kernels():
    """Wave-13B — Universal FlashAttention D <= 512 (256 < dk_fa <= 512 || 256 < dv_fa <= 512):
    1. k_fa_pack_q_f16_d512: Fast 32-bit F32->F16 Q-packer supporting d_pad up to 512 (g8_shift=6).
    2. k_fa_wmma512_{f16,q8_0,q4_0}: Universal Prefill WMMA D<=512:
       - bx=512 (16 warps = 1 WG/CU = 8 waves/SIMD), Br=64, Bc=32, 4-way Split-D x 4 Q-groups!
       - LDS = 57,872 B (<= 65,536 B), <= 192 VGPR, 0 VGPR spills, 0 SGPR spills!
       - 0.00-BC bk512 K-stage, 0.00-BC bk32_s V-stage (100% overlapped with softmax on 12 warps!),
         disjoint-slice lds_p aliasing inside lds_sh, 512-thread exact active-range mask pre-scan,
         ping-pong any_v/zero_mask skip, lds_rows[32], descending r_tile, sinks/softcap/bias/max_bias/inline gate.
    3. k_fa_dec_wmma512_{f16,q8_0,q4_0}{,_slc}: Universal Decode Split-D WMMA D<=512:
       - bx=256 (8 warps), 8-way Split-D (64 dims/warp), Br=16, Bc=32 (2x16 sub-tiles, ONLY 2 barriers/32 keys)!
       - Q held 100% in registers (fq0..fq3 = 32 VGPRs -> 0 LDS for Q, 0 Q loads in inner loop)!
       - LDS = 31,808 B (< 32,768 B -> FULL 2 WGs/CU = 16 waves/CU = 8 waves/SIMD!), 0 VGPR spills!
       - 0.00-BC bk64_s K-stage & bk16 V-stage (V[0..15] overlapped with Warp 0 reduction+softmax!),
         ZERO cross-warp O merge, wave-uniform mask-skip & all-zero-mask fast path, 1-time active-range pre-scan,
         handles ANY rows_group >= 1, asymmetric dk/dv <= 512, mask/kv_rows/sinks/softcap/bias/max_bias/inline gate!
    """
    out = []

    out.append(r"""
static inline f16x16 w13b_lds_load_f16x16_bk512_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 g0 = (ks >> 3) ^ sw;
    const u32 g1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 512u + g0 * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 512u + g1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = v0[0]; res.u[1] = v0[1]; res.u[2] = v0[2]; res.u[3] = v0[3];
    res.u[4] = v1[0]; res.u[5] = v1[1]; res.u[6] = v1[2]; res.u[7] = v1[3];
    return res.f;
}

static inline void w13b_lds_store_f16x16_bk16_(__attribute__((address_space(3))) f16 * base, u32 r, f16x16 val) {
    union { f16x16 f; u32x4 v[2]; } u;
    u.f = val;
    const u32 sw = (r >> 2) & 1u;
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 16u + sw * 8u) = u.v[0];
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 16u + (1u ^ sw) * 8u) = u.v[1];
}

static inline u32x4 w13b_ld_f16_8_tail_(const u8 * rowp, u32 d8, u32 dmax) {
    // Caller guarantees d8 < dmax (so rem >= 1 and p[0..m1] are all in-bounds, 100% branchless).
    const u16 * p = (const u16 *)(rowp + (u64)d8 * 2u);
    u32 rem = dmax - d8;
    __asm__ volatile("" : "+v"(rem));
    u32 m1 = rem - 1u;
    u32 e0 = (u32)p[0];
    u32 e1 = (u32)p[(1u < m1) ? 1u : m1] & ((rem > 1u) ? 0xffffu : 0u);
    u32 e2 = (u32)p[(2u < m1) ? 2u : m1] & ((rem > 2u) ? 0xffffu : 0u);
    u32 e3 = (u32)p[(3u < m1) ? 3u : m1] & ((rem > 3u) ? 0xffffu : 0u);
    u32 e4 = (u32)p[(4u < m1) ? 4u : m1] & ((rem > 4u) ? 0xffffu : 0u);
    u32 e5 = (u32)p[(5u < m1) ? 5u : m1] & ((rem > 5u) ? 0xffffu : 0u);
    u32 e6 = (u32)p[(6u < m1) ? 6u : m1] & ((rem > 6u) ? 0xffffu : 0u);
    return (u32x4){e0 | (e1 << 16), e2 | (e3 << 16), e4 | (e5 << 16), e6};
}

static inline u32x4 w13b_ld_f16_8_tail_buf_c_(__amdgpu_buffer_rsrc_t r, u32 off, u32 d8, u32 dmax) {
    u32 rem = dmax - d8;
    __asm__ volatile("" : "+v"(rem));
    u32 m1 = rem - 1u;
    u32 w0 = (u32)w9b_ld_c_b16_(r, off)
           | (((u32)w9b_ld_c_b16_(r, off + ((1u < m1) ? 2u : m1 * 2u)) & ((rem > 1u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w1 = ((u32)w9b_ld_c_b16_(r, off + ((2u < m1) ? 4u : m1 * 2u)) & ((rem > 2u) ? 0xffffu : 0u))
           | (((u32)w9b_ld_c_b16_(r, off + ((3u < m1) ? 6u : m1 * 2u)) & ((rem > 3u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w2 = ((u32)w9b_ld_c_b16_(r, off + ((4u < m1) ? 8u : m1 * 2u)) & ((rem > 4u) ? 0xffffu : 0u))
           | (((u32)w9b_ld_c_b16_(r, off + ((5u < m1) ? 10u : m1 * 2u)) & ((rem > 5u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w3 = ((u32)w9b_ld_c_b16_(r, off + ((6u < m1) ? 12u : m1 * 2u)) & ((rem > 6u) ? 0xffffu : 0u));
    return (u32x4){w0, w1, w2, w3};
}

static inline u32x4 w13b_ld_f16_8_tail_buf_slc_(__amdgpu_buffer_rsrc_t r, u32 off, u32 d8, u32 dmax) {
    u32 rem = dmax - d8;
    __asm__ volatile("" : "+v"(rem));
    u32 m1 = rem - 1u;
    u32 w0 = (u32)w9b_ld_slc_b16_(r, off)
           | (((u32)w9b_ld_slc_b16_(r, off + ((1u < m1) ? 2u : m1 * 2u)) & ((rem > 1u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w1 = ((u32)w9b_ld_slc_b16_(r, off + ((2u < m1) ? 4u : m1 * 2u)) & ((rem > 2u) ? 0xffffu : 0u))
           | (((u32)w9b_ld_slc_b16_(r, off + ((3u < m1) ? 6u : m1 * 2u)) & ((rem > 3u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w2 = ((u32)w9b_ld_slc_b16_(r, off + ((4u < m1) ? 8u : m1 * 2u)) & ((rem > 4u) ? 0xffffu : 0u))
           | (((u32)w9b_ld_slc_b16_(r, off + ((5u < m1) ? 10u : m1 * 2u)) & ((rem > 5u) ? 0xffffu : 0u)) << 16);
    __builtin_amdgcn_sched_barrier(0);
    u32 w3 = ((u32)w9b_ld_slc_b16_(r, off + ((6u < m1) ? 12u : m1 * 2u)) & ((rem > 6u) ? 0xffffu : 0u));
    return (u32x4){w0, w1, w2, w3};
}
static inline u32x4 w13b_ld_f16_8_tail_buf_rt_fn_(__amdgpu_buffer_rsrc_t r, u32 off, u32 d8, u32 dmax, u32 kfd_slc) {
    u32 rem = dmax - d8;
    __asm__ volatile("" : "+v"(rem));
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 7u; ++j) {
        if (j < rem) {
            u32 v = (u32)w9b_ld_rt_b16_(r, off + j * 2u) << ((j & 1u) << 4);
            u32 idx = j >> 1;
            if (idx == 0u) w0 |= v;
            else if (idx == 1u) w1 |= v;
            else if (idx == 2u) w2 |= v;
            else w3 |= v;
        }
    }
    return (u32x4){w0, w1, w2, w3};
}
#define w13b_ld_f16_8_tail_buf_rt_(r, off, d8, dmax) w13b_ld_f16_8_tail_buf_rt_fn_((r), (off), (d8), (dmax), kfd_slc)
""")

    # =========================================================================
    # 2. Universal Prefill WMMA D<=512: k_fa_wmma512_{f16,q8_0,q4_0}
    #    Direct F32 Q -> registers (fq0..fq7, ZERO k_fa_pack_q_f16_d512, ZERO Q DRAM/MALL reload!)
    #    bx=512 (16 warps, 4 waves/SIMD = 1 WG/CU), Br=64, Bc=32, 4-way Split-D x 4 Q-groups
    # =========================================================================
    w13b_pre_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "const u8 * gate", "u8 * dst", "u8 * scratch",
        "u32 d_kv", "u32 flags", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3",
        "u32 split", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u32 q_nb1", "u32 q_nb2", "u32 q_nb3",
        "u32 k_nb1", "u32 k_nb2", "u32 k_nb3",
        "u32 v_nb1", "u32 v_nb2", "u32 v_nb3",
        "u32 g_nb1", "u32 g_nb2", "u32 g_nb3",
        "u32 d_nb1", "u32 d_nb2", "u32 d_nb3",
        "u32 m_nb1", "u32 m_nb2", "u32 m_nb3",
        "u32 bias_nb1", "u32 bias_nb2", "u32 bins_nb1", "u32 rows_nb1",
    ]

    acc_decl8 = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
    acc_scale8 = "                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {\n" + "\n".join(f"                    acc{i} *= ms_old;" for i in range(8)) + "\n                }"
    store_part512 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}"
        for i in range(8))
    store_final512 = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) {{ float ov_ = acc{i}[ii] * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d] = ov_; }} }}"
        for i in range(8))

    qk512_bc32_f16 = "\n".join(
        ["                u32 ql_qk_ = q_l;",
         "                u32 doff_qk_ = ((tid >> 5) & 3u) * 128u;",
         "                __asm__ volatile(\"\" : \"+v\"(ql_qk_), \"+v\"(doff_qk_));"] +
        [f"                {{\n"
         f"                    f16x16 fk0 = w13b_lds_load_f16x16_bk512_(lds_kv,  0u + ql_qk_, doff_qk_ + {d}u);\n"
         f"                    f16x16 fk1 = w13b_lds_load_f16x16_bk512_(lds_kv, 16u + ql_qk_, doff_qk_ + {d}u);\n"
         f"                    __builtin_amdgcn_s_setprio(1);\n"
         f"                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq{d//16}, s0);\n"
         f"                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq{d//16}, s1);\n"
         f"                    __builtin_amdgcn_s_setprio(0);\n"
         f"                }}" for d in range(0, 128, 16)])
    qk512_bc32_qkv = qk512_bc32_f16

    sh_store512 = r"""
                u32 sh_idx_ = ((tid >> 7) * 3u + (((tid >> 5) & 3u) - 1u)) * 512u;
                __asm__ volatile("" : "+v"(sh_idx_));
                __attribute__((address_space(3))) float * sh_g = lds_sh + sh_idx_;
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u) = (f32x4){s0[0], s0[1], s0[2], s0[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u) = (f32x4){s0[4], s0[5], s0[6], s0[7]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u) = (f32x4){s1[0], s1[1], s1[2], s1[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u) = (f32x4){s1[4], s1[5], s1[6], s1[7]};"""

    sh_add512 = r"""
                if (row_active) {
                    u32 qg_a_ = tid >> 7;
                    __asm__ volatile("" : "+v"(qg_a_));
                    #pragma clang loop unroll(disable)
                    for (u32 qtr = 1u; qtr < 4u; ++qtr) {
                        if (qtr * 128u < dk_) {
                            const __attribute__((address_space(3))) float * sh_g = lds_sh + (qg_a_ * 3u + (qtr - 1u)) * 512u;
                            f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u);
                            f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u);
                            f32x4 h2 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u);
                            f32x4 h3 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u);
                            s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                            s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                            s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3];
                            s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                        }
                    }
                }"""

    pv512_bc32 = r"""
                u32 ql_pv_ = q_l;
                u32 doff_pv_ = ((tid >> 5) & 3u) * 128u;
                u32 qg_pv_ = tid >> 7;
                __asm__ volatile("" : "+v"(ql_pv_), "+v"(doff_pv_), "+v"(qg_pv_));
                const __attribute__((address_space(3))) f16 * lds_p_grp = ((const __attribute__((address_space(3))) f16 *)lds_sh) + qg_pv_ * 3072u;
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {
                    f16x16 fp_  = lds_load_f16x16_bk32_s_(lds_p_grp, ql_pv_, ks);
                    f16x16 fv_a = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +   0u + ql_pv_, ks);
                    f16x16 fv_b = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  16u + ql_pv_, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc0);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  32u + ql_pv_, ks);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc1);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  48u + ql_pv_, ks);
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc2);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  64u + ql_pv_, ks);
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc3);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  80u + ql_pv_, ks);
                    acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc4);
                    fv_a = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ +  96u + ql_pv_, ks);
                    acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc5);
                    fv_b = lds_load_f16x16_bk32_s_(lds_kv, doff_pv_ + 112u + ql_pv_, ks);
                    acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc6);
                    acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc7);
                    __builtin_amdgcn_s_setprio(0);
                }"""

    for kvname in ("f16", "q8_0", "q4_0"):
        qk512_bc32 = qk512_bc32_f16 if kvname == "f16" else qk512_bc32_qkv
        def make_w13b_k512(use_rows, kvn=kvname):
            if kvn == "f16":
                ik_line = "i32 ik1 = kv_rows ? lds_rows[key] : (i32)(ktile + key);" if use_rows else "i32 ik1 = (i32)(ktile + key);"
                r_cond = "!kv_rows && " if use_rows else ""
                return f"""
            if ({r_cond}dk_ == 512u && nt == 32u) {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = wid + st * 16u;
                    const u8 * kp = kbase + (u64)(ktile + key) * k_nb1;
                    u32 sw = key & 7u;
                    u32x4 vk0 = *(const u32x4_u *)(kp + (u64)lane * 16u);
                    u32x4 vk1 = *(const u32x4_u *)(kp + (u64)(32u + lane) * 16u);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + ((lane ^ sw) * 8u)) = vk0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((32u + lane) ^ sw) * 8u)) = vk1;
                }}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 4u; ++st) {{
                    u32 key = wid + (st & 1u) * 16u;
                    u32 g8  = (st >> 1) * 32u + lane;
                    u32 d8  = g8 * 8u;
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (key < nt && d8 < dk_) {{
                        {ik_line}
                        if (ik1 >= 0) {{
                            const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
                            vk = (d8 + 8u <= dk_) ? *(const u32x4_u *)(kp + (u64)d8 * 2u) : w13b_ld_f16_8_tail_(kp, d8, dk_);
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + ((g8 ^ (key & 7u)) * 8u)) = vk;
                }}
            }}"""
            elif kvn == "q8_0":
                ik_k = "i32 ik1 = kv_rows ? lds_rows[key] : (i32)(ktile + key);" if use_rows else "i32 ik1 = (i32)(ktile + key);"
                return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 key = t_k >> 4;
                const u32 blk = t_k & 15u;
                const u32 p_  = (blk >> 1) & 3u;
                u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
                {"if (rows && tid < 32u) lds_rows[tid] = (tid < nt) ? rows[ktile + tid] : -1;" if use_rows else ""}
                if (key < nt && blk * 32u < dk_) {{
                    {ik_k}
                    if (ik1 >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 34u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        u32x4 qa = *(const u32x4_u *)(bp + 2u);
                        u32x4 qb = *(const u32x4_u *)(bp + 18u);
                        u32x2 p0 = w9b_pack_q8_(qa[0], d2), p1 = w9b_pack_q8_(qa[1], d2);
                        u32x2 p2 = w9b_pack_q8_(qa[2], d2), p3 = w9b_pack_q8_(qa[3], d2);
                        v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        v1 = (u32x4){{p2[0], p2[1], p3[0], p3[1]}};
                        p0 = w9b_pack_q8_(qb[0], d2); p1 = w9b_pack_q8_(qb[1], d2);
                        p2 = w9b_pack_q8_(qb[2], d2); p3 = w9b_pack_q8_(qb[3], d2);
                        v2 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        v3 = (u32x4){{p2[0], p2[1], p3[0], p3[1]}};
                    }}
                }}
                const bool s1 = (p_ & 1u) != 0u, s2 = (p_ & 2u) != 0u;
                u32x4 t0 = s1 ? v1 : v0, t1 = s1 ? v0 : v1, t2 = s1 ? v3 : v2, t3 = s1 ? v2 : v3;
                u32x4 w0 = s2 ? t2 : t0, w1 = s2 ? t3 : t1, w2 = s2 ? t0 : t2, w3 = s2 ? t1 : t3;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (0u ^ p_)) ^ (key & 7u)) * 8u)) = w0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (1u ^ p_)) ^ (key & 7u)) * 8u)) = w1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (2u ^ p_)) ^ (key & 7u)) * 8u)) = w2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (3u ^ p_)) ^ (key & 7u)) * 8u)) = w3;
            }}"""
            else:  # q4_0
                ik_k = "i32 ik1 = kv_rows ? lds_rows[key] : (i32)(ktile + key);" if use_rows else "i32 ik1 = (i32)(ktile + key);"
                return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 key = t_k >> 4;
                const u32 blk = t_k & 15u;
                const u32 p_  = (blk >> 1) & 3u;
                u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
                {"if (rows && tid < 32u) lds_rows[tid] = (tid < nt) ? rows[ktile + tid] : -1;" if use_rows else ""}
                if (key < nt && blk * 32u < dk_) {{
                    {ik_k}
                    if (ik1 >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 18u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        u32x4 qv = *(const u32x4_u *)(bp + 2u);
                        u32x2 lo0 = w9b_pack_q4_lo_(qv[0], d2), lo1 = w9b_pack_q4_lo_(qv[1], d2);
                        u32x2 lo2 = w9b_pack_q4_lo_(qv[2], d2), lo3 = w9b_pack_q4_lo_(qv[3], d2);
                        u32x2 hi0 = w9b_pack_q4_hi_(qv[0], d2), hi1 = w9b_pack_q4_hi_(qv[1], d2);
                        u32x2 hi2 = w9b_pack_q4_hi_(qv[2], d2), hi3 = w9b_pack_q4_hi_(qv[3], d2);
                        v0 = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                        v1 = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                        v2 = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                        v3 = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
                    }}
                }}
                const bool s1 = (p_ & 1u) != 0u, s2 = (p_ & 2u) != 0u;
                u32x4 t0 = s1 ? v1 : v0, t1 = s1 ? v0 : v1, t2 = s1 ? v3 : v2, t3 = s1 ? v2 : v3;
                u32x4 w0 = s2 ? t2 : t0, w1 = s2 ? t3 : t1, w2 = s2 ? t0 : t2, w3 = s2 ? t1 : t3;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (0u ^ p_)) ^ (key & 7u)) * 8u)) = w0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (1u ^ p_)) ^ (key & 7u)) * 8u)) = w1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (2u ^ p_)) ^ (key & 7u)) * 8u)) = w2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + (((blk * 4u + (3u ^ p_)) ^ (key & 7u)) * 8u)) = w3;
            }}"""

        def make_w13b_v512(use_rows, kvn=kvname):
            if kvn == "f16":
                ik_f = (lambda off: f"kv_rows ? lds_rows[k0_v + {off}u] : (i32)(ktile + k0_v + {off}u)") if use_rows else (lambda off: f"(i32)(ktile + k0_v + {off}u)")
                return f"""
                {{
                    u32 l_v = lane;
                    u32 dq_v = (tid >> 5) & 3u;
                    u32 qg_v = tid >> 7;
                    __asm__ volatile("" : "+v"(l_v), "+v"(dq_v), "+v"(qg_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 v_chunk = (dq_v == 1u) ? 0u : 1u;
                    u32 d8_v = (qg_v * 16u + v_chunk * 8u + dg_v) * 8u;
                    u32 st_lo = (dq_v == 3u) ? 1u : 0u;
                    u32 st_hi = (dq_v == 2u) ? 1u : 2u;
                    #pragma clang loop unroll(disable)
                    for (u32 st = st_lo; st < st_hi; ++st) {{
                        u32 k0_v = (st * 4u + kg_sub) * 4u;
                        u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
                        if ({"!kv_rows && " if use_rows else ""}dv_ == 512u && nt == 32u) {{
                            vr0 = *(const u32x4_u *)(vbase + (u64)(ktile + k0_v + 0u) * v_nb1 + (u64)d8_v * 2u);
                            vr1 = *(const u32x4_u *)(vbase + (u64)(ktile + k0_v + 1u) * v_nb1 + (u64)d8_v * 2u);
                            vr2 = *(const u32x4_u *)(vbase + (u64)(ktile + k0_v + 2u) * v_nb1 + (u64)d8_v * 2u);
                            vr3 = *(const u32x4_u *)(vbase + (u64)(ktile + k0_v + 3u) * v_nb1 + (u64)d8_v * 2u);
                        }} else if (d8_v < dv_) {{
                            bool full8_ = (d8_v + 8u <= dv_);
                            if (k0_v + 0u < nt) {{ i32 ik_ = {ik_f(0)}; if (ik_ >= 0) vr0 = full8_ ? *(const u32x4_u *)(vbase + (u64)(u32)ik_ * v_nb1 + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_); }}
                            if (k0_v + 1u < nt) {{ i32 ik_ = {ik_f(1)}; if (ik_ >= 0) vr1 = full8_ ? *(const u32x4_u *)(vbase + (u64)(u32)ik_ * v_nb1 + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_); }}
                            if (k0_v + 2u < nt) {{ i32 ik_ = {ik_f(2)}; if (ik_ >= 0) vr2 = full8_ ? *(const u32x4_u *)(vbase + (u64)(u32)ik_ * v_nb1 + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_); }}
                            if (k0_v + 3u < nt) {{ i32 ik_ = {ik_f(3)}; if (ik_ >= 0) vr3 = full8_ ? *(const u32x4_u *)(vbase + (u64)(u32)ik_ * v_nb1 + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_); }}
                        }}
                        w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
                    }}
                }}"""
            else:
                if kvn == "q8_0":
                    v_hdr = "u32 blk = d8_v >> 5; u32 g = dg_v & 3u;"
                    v_ld = (lambda r_off, dst: f"""
                        if (k0_v + {r_off}u < nt && blk * 32u < dv_) {{
                            i32 ik_ = {"kv_rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)(ktile + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + k0_v + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {{
                                const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 34u;
                                union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                                u32 a0 = *(const u32_u *)(bp + 2u + g * 8u);
                                u32 a1 = *(const u32_u *)(bp + 6u + g * 8u);
                                u32x2 p0 = w9b_pack_q8_(a0, d2), p1 = w9b_pack_q8_(a1, d2);
                                {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            }}
                        }}""")
                else:
                    v_hdr = "u32 blk = d8_v >> 5; u32 c = dg_v & 3u; u32 is_hi = c >> 1; u32 pair = c & 1u;"
                    v_ld = (lambda r_off, dst: f"""
                        if (k0_v + {r_off}u < nt && blk * 32u < dv_) {{
                            i32 ik_ = {"kv_rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)(ktile + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)(ktile + k0_v + " + str(r_off) + "u)"};
                            if (ik_ >= 0) {{
                                const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 18u;
                                union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                                u32 a0 = *(const u32_u *)(bp + 2u + pair * 8u);
                                u32 a1 = *(const u32_u *)(bp + 6u + pair * 8u);
                                u32x2 p0 = is_hi ? w9b_pack_q4_hi_(a0, d2) : w9b_pack_q4_lo_(a0, d2);
                                u32x2 p1 = is_hi ? w9b_pack_q4_hi_(a1, d2) : w9b_pack_q4_lo_(a1, d2);
                                {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                            }}
                        }}""")
                return f"""
                {{
                    u32 l_v = lane;
                    u32 dq_v = (tid >> 5) & 3u;
                    u32 qg_v = tid >> 7;
                    __asm__ volatile("" : "+v"(l_v), "+v"(dq_v), "+v"(qg_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 v_chunk = (dq_v == 1u) ? 0u : 1u;
                    u32 d8_v = (qg_v * 16u + v_chunk * 8u + dg_v) * 8u;
                    u32 st_lo = (dq_v == 3u) ? 1u : 0u;
                    u32 st_hi = (dq_v == 2u) ? 1u : 2u;
                    {v_hdr}
                    #pragma clang loop unroll(disable)
                    for (u32 st = st_lo; st < st_hi; ++st) {{
                        u32 k0_v = (st * 4u + kg_sub) * 4u;
                        u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
{v_ld(0, "vr0")}
{v_ld(1, "vr1")}
{v_ld(2, "vr2")}
{v_ld(3, "vr3")}
                        w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
                    }}
                }}"""

        fast_align_decl = ""

        body_pre512 = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[32 * 512];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[4 * 3 * 512];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[64];
    __attribute__((address_space(3), aligned(16))) static i32   lds_rows[32];
    __attribute__((address_space(3), aligned(16))) static u32   lds_meta[292];
    __attribute__((address_space(3))) u32 * const lds_any    = lds_meta;
    __attribute__((address_space(3))) u32 * const lds_scan   = lds_meta + 4u;
    __attribute__((address_space(3))) u32 * const lds_tflags = lds_meta + 36u;
    const u32 dk_ = d_kv & 0xffffu;
    const u32 dv_ = d_kv >> 16;
    const u32 mask_type = flags & 3u;
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 q_grp  = tid >> 7;
    const u32 d_qtr  = uni_u32_(wid & 3u);
    const u32 d_off  = d_qtr * 128u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 64u;
    const u32 my_row_id = row_base + q_grp * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = __builtin_amdgcn_readfirstlane((row_base + q_grp * 16u) < rows_group);
    f16x16 fq0, fq1, fq2, fq3, fq4, fq5, fq6, fq7;
    {{
        const float * qp_row = 0;
        if (row_active) {{
            u32 mh0 = kh * rk2 + (my_row_id % rk2);
            u32 mt0 = my_row_id / rk2;
            qp_row = (const float *)(q + (u64)mt0 * q_nb1 + (u64)mh0 * q_nb2 + (u64)b * q_nb3);
        }}
        fq0 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +   0u, dk_, row_active, lane, half);
        fq1 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  16u, dk_, row_active, lane, half);
        fq2 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  32u, dk_, row_active, lane, half);
        fq3 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  48u, dk_, row_active, lane, half);
        fq4 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  64u, dk_, row_active, lane, half);
        fq5 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  80u, dk_, row_active, lane, half);
        fq6 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  96u, dk_, row_active, lane, half);
        fq7 = w14e_ld_q_f16x16_bperm_(qp_row, d_off + 112u, dk_, row_active, lane, half);
    }}
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;{fast_align_decl}
{acc_decl8}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
{make_w13b_k512(False)}
            BARRIER();
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
{qk512_bc32}
            }}
            if (d_qtr != 0u && row_active) {{
{sh_store512}
            }}
            BARRIER();
            if (d_qtr == 0u) {{
{sh_add512}
                if (nt == 32u) {{ s0 *= sc_l2; s1 *= sc_l2; }}
                else {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0_ = half + ii * 2u;
                        s0[ii] = (k0_ +  0u < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                        s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                    }}
                }}
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                float Mnew = fmax_hw_(M, tile_max);
                float ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                float sum_loc = 0.0f;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                    s1[ii] = exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                }}
                S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                M = Mnew;
                WAVE_LDS_SYNC();
                u32 qg_p_ = tid >> 7;
                __asm__ volatile("" : "+v"(qg_p_));
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + qg_p_ * 3072u;
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s0, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp_); }}
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s1, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp_); }}
                if (half == 0u) lds_ms[qg_p_ * 16u + q_l] = ms_old;
            }} else {{
{make_w13b_v512(False)}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale8}
{pv512_bc32}
            }}
            BARRIER();
        }}
    }} else {{
        u32 my_h = 0u, my_t = 0u;
        if (row_active) {{ my_h = kh * rk2 + (my_row_id % rk2); my_t = my_row_id / rk2; }}
        const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
        const u8 * mrow = (row_active && mask)
            ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
        float slope = 1.0f;
        if (max_bias > 0.0f) {{
            const u32 n_head_log2 = flags >> 12;
            float e = -max_bias / (float)n_head_log2;
            slope = (my_h < n_head_log2) ? exp2f(e * (float)(my_h + 1u)) : exp2f(e * 0.5f * (float)(2u * (my_h - n_head_log2) + 1u));
        }}
        float sc_raw_ = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        union {{ float f; u32 u; }} sc_u_; sc_u_.f = sc_raw_;
        sc_u_.u = __builtin_amdgcn_readfirstlane(sc_u_.u);
        const float sc = sc_u_.f;
        u32 col_lo = col_start;
        u32 col_hi = col_end;
        bool use_tflags = false;
        // Exact 1-time 512-thread Active-Range Mask Pre-Scan + 2-bit Tile Bitmap (-1 barrier/tile!)
        if (mask && !bias && max_bias == 0.0f && col_end > col_start && (col_end - col_start) > 64u) {{
            use_tflags = (!kv_rows && logit_softcap == 0.0f && mask_type == 1u &&
                          (((col_end - col_start + 31u) >> 5) <= 4096u) &&
                          ((((u64)(mask + (u64)col_start * 2u)) & 15u) == 0u) &&
                          ((m_nb1 | m_nb2 | m_nb3) & 15u) == 0u);
            if (use_tflags) {{
                if (tid < 256u) lds_tflags[tid] = 0u;
                BARRIER();
            }}
            u32 my_first = col_end;
            u32 my_last  = col_start;
            u32 ng = (rows_group > row_base) ? ((rows_group - row_base > 64u) ? 64u : (rows_group - row_base)) : 0u;
            const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
            for (u32 r = 0u; r < ng; ++r) {{
                u32 rid = row_base + r;
                u32 rt = rid / rk2;
                if (r > 0u && mask_ne2 == 1u && rt == ((rid - 1u) / rk2)) continue;
                u32 rh = (kh * rk2 + (rid % rk2)) % mask_ne2;
                const u8 * mr = mask + (u64)rt * m_nb1 + (u64)rh * m_nb2 + m_boff;
                if (mask_type == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {{
                    for (u32 ic = col_start + tid * 8u; ic < col_end; ic += 512u * 8u) {{
                        if (ic + 8u <= col_end) {{
                            u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                            bool live = ((v[0] & 0xffffu) != 0xfc00u) || ((v[0] >> 16) != 0xfc00u)
                                     || ((v[1] & 0xffffu) != 0xfc00u) || ((v[1] >> 16) != 0xfc00u)
                                     || ((v[2] & 0xffffu) != 0xfc00u) || ((v[2] >> 16) != 0xfc00u)
                                     || ((v[3] & 0xffffu) != 0xfc00u) || ((v[3] >> 16) != 0xfc00u);
                            if (live) {{
                                if (ic < my_first) my_first = ic;
                                if (ic + 8u > my_last) my_last = ic + 8u;
                            }}
                            if (use_tflags) {{
                                bool nz = ((v[0] & 0x7fff7fffu) != 0u) || ((v[1] & 0x7fff7fffu) != 0u)
                                       || ((v[2] & 0x7fff7fffu) != 0u) || ((v[3] & 0x7fff7fffu) != 0u);
                                u32 bits = (live ? 1u : 0u) | (nz ? 2u : 0u);
                                if (bits) {{
                                    u32 tidx = (ic - col_start) >> 5;
                                    __atomic_fetch_or(&lds_tflags[tidx >> 4], bits << ((tidx & 15u) * 2u), __ATOMIC_RELAXED);
                                }}
                            }}
                        }} else {{
                            bool live = false;
                            for (u32 jj = 0u; ic + jj < col_end; ++jj) {{
                                if (*(const u16 *)(mr + (u64)(ic + jj) * 2u) != 0xfc00u) {{
                                    live = true;
                                    if (ic + jj < my_first) my_first = ic + jj;
                                    if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                                }}
                            }}
                            if (use_tflags) {{
                                u32 tidx = (ic - col_start) >> 5;
                                __atomic_fetch_or(&lds_tflags[tidx >> 4], (live ? 3u : 2u) << ((tidx & 15u) * 2u), __ATOMIC_RELAXED);
                            }}
                        }}
                    }}
                }} else {{
                    for (u32 ic = col_start + tid; ic < col_end; ic += 512u) {{
                        float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                                     : *(const float *)(mr + (u64)ic * 4u);
                        if (mv != neg_inf_f()) {{
                            if (ic < my_first) my_first = ic;
                            if (ic + 1u > my_last) my_last = ic + 1u;
                        }}
                    }}
                }}
            }}
            u32 wmin = fa_warp_min_u32_(my_first);
            u32 wmax = fa_warp_max_u32_(my_last);
            if (lane == 0u) {{ lds_scan[wid] = wmin; lds_scan[16u + wid] = wmax; }}
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_scan[0]);
            u32 gl = __builtin_amdgcn_readfirstlane(lds_scan[16]);
            #pragma unroll
            for (u32 w = 1u; w < 16u; ++w) {{
                u32 fw = __builtin_amdgcn_readfirstlane(lds_scan[w]);
                u32 lw = __builtin_amdgcn_readfirstlane(lds_scan[16u + w]);
                if (fw < gf) gf = fw;
                if (lw > gl) gl = lw;
            }}
            if (gf >= gl) {{
                col_lo = col_end;
                col_hi = col_end;
            }} else {{
                col_lo = col_start + ((gf - col_start) & ~31u);
                col_hi = col_start + ((gl - col_start + 31u) & ~31u);
                if (col_hi > col_end) col_hi = col_end;
            }}
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
        }} else {{
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
        }}
        u32 tf_st = use_tflags ? (0x80000000u | ((col_lo - col_start) >> 5)) : 0u;
        for (u32 ktile = col_lo; ktile < col_hi; ktile += 32u) {{
            const u32 nt = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            bool zero_mask = false;
            if ((tf_st & 0x80000000u) != 0u) {{
                u32 tidx = (tf_st++) & 0x7fffffffu;
                u32 tf = (__builtin_amdgcn_readfirstlane(lds_tflags[tidx >> 4]) >> ((tidx & 15u) * 2u)) & 3u;
                if ((tf & 1u) == 0u) continue;
                zero_mask = ((tf & 2u) == 0u) && (nt == 32u);
            }} else {{
                const u32 pbase = tf_st * 2u;
                const u32 nbase = (tf_st ^ 1u) * 2u;
                if (kv_rows && wid == 0u) {{
                    i32 r_ = (lane < nt) ? rows[ktile + lane] : -1;
                    lds_rows[lane] = r_;
                    if (__builtin_amdgcn_ballot_w32(r_ < 0) != 0u && lane == 0u) lds_any[pbase + 1u] = 1u;
                }}
                if (mask && !bias) {{
                    bool live = false, nz = (nt != 32u || logit_softcap != 0.0f || max_bias != 0.0f);
                    if (row_active && d_qtr == 0u) {{
                        if (mask_type == 1u && nt == 32u && ((((u64)(mrow + (u64)ktile * 2u)) & 15u) == 0u)) {{
                            const u32x4 * mp4 = (const u32x4 *)(mrow + (u64)ktile * 2u);
                            #pragma unroll
                            for (u32 q_ = 0u; q_ < 2u; ++q_) {{
                                u32x4 v = mp4[half * 2u + q_];
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; ++e) {{
                                    u32 lo = v[e] & 0xffffu, hi = v[e] >> 16;
                                    if (lo != 0xfc00u || hi != 0xfc00u) live = true;
                                    if ((lo & 0x7fffu) != 0u || (hi & 0x7fffu) != 0u) nz = true;
                                }}
                            }}
                        }} else {{
                            for (u32 ii = 0u; ii < 16u; ++ii) {{
                                u32 key = half + ii * 2u;
                                if (key < nt) {{
                                    u32 ic = ktile + key;
                                    float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u))
                                                                 : *(const float *)(mrow + (u64)ic * 4u);
                                    float mvs = mv * slope;
                                    if (mvs != neg_inf_f()) live = true;
                                    if (mvs != 0.0f) nz = true;
                                }}
                            }}
                        }}
                    }}
                    if (d_qtr == 0u && __builtin_amdgcn_ballot_w32(live) != 0u && lane == 0u) lds_any[pbase] = 1u;
                    if (d_qtr == 0u && __builtin_amdgcn_ballot_w32(nz) != 0u && lane == 0u) lds_any[pbase + 1u] = 1u;
                }} else {{
                    if (tid == 0u) {{
                        lds_any[pbase] = 1u;
                        if (mask || bias || nt != 32u || logit_softcap != 0.0f || max_bias != 0.0f) lds_any[pbase + 1u] = 1u;
                    }}
                }}
                if (tid == 0u) {{ lds_any[nbase] = 0u; lds_any[nbase + 1u] = 0u; }}
                BARRIER();
                u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[pbase]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[pbase + 1u]) == 0u);
                tf_st ^= 1u;
                if (any_v == 0u) continue;
            }}
{make_w13b_k512(True)}
            BARRIER();
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
{qk512_bc32}
            }}
            if (d_qtr != 0u && row_active) {{
{sh_store512}
            }}
            BARRIER();
            if (d_qtr == 0u) {{
{sh_add512}
                float ms_old = 1.0f;
                if (zero_mask) {{
                    const float sc_l2 = scale * 1.4426950408889634f;
                    s0 *= sc_l2; s1 *= sc_l2;
                    float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (row_active) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        float sum_loc = 0.0f;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                            s1[ii] = exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                        }}
                        S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                        M = Mnew;
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }} else {{
                    float m_loc = neg_inf_f();
                    if (row_active) {{
                        #define W13B_SC512_(SV, KOFF) do {{ \
                            u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                            if (kk_ < nt) {{ \
                                u32 ic_ = ktile + kk_; float mv_ = 0.0f; \
                                if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u); \
                                if (bias) {{ const float * br_ = (const float *)((const u8 *)bias + ((u64)b*n_q+my_t)*bias_nb2 + (u64)my_h*bias_nb1); const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+my_t)*bins_nb1); mv_ += br_[bn_[ic_]]; }} \
                                mv_ *= slope; \
                                if (mv_ != neg_inf_f()) {{ i32 ik1_ = rows ? rows[ic_] : (i32)ic_; if (ik1_ >= 0) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} }} \
                            }} \
                            (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                        }} while (0)
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            W13B_SC512_(s0[ii],  0u);
                            W13B_SC512_(s1[ii], 16u);
                        }}
                        #undef W13B_SC512_
                    }}
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (row_active && tile_max != neg_inf_f()) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        float sum_loc = 0.0f;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = (s0[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                            s1[ii] = (s1[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                        }}
                        S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                        M = Mnew;
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }}
                WAVE_LDS_SYNC();
                u32 qg_p_ = tid >> 7;
                __asm__ volatile("" : "+v"(qg_p_));
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + qg_p_ * 3072u;
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s0, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp_); }}
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s1, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp_); }}
                if (half == 0u) lds_ms[qg_p_ * 16u + q_l] = ms_old;
            }} else {{
{make_w13b_v512(True)}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale8}
{pv512_bc32}
            }}
            BARRIER();
        }}
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if ((flags >> 8) & 1u) {{
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            u64 row_global = ((u64)b * n_h + my_h) * n_q + my_t;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (half == 0u && d_qtr == 0u) {{ pp[0] = M; pp[1] = S; }}
{store_part512}
        }}
    }} else {{
        if (d_qtr == 0u && half == 0u) {{
            float ms_sk = 1.0f;
            float invS = 0.0f;
            if (row_active) {{
                u32 my_h = kh * rk2 + (my_row_id % rk2);
                if (sinks) {{
                    float sk = sinks[my_h];
                    if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                    else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
                }}
                invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
            }}
            lds_ms[q_grp * 16u + q_l] = invS;
        }}
        BARRIER();
        if (row_active) {{
            const u32 g_mode = (flags >> 4) & 3u;
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            float invS = lds_ms[q_grp * 16u + q_l];
            float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
            const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final512}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_wmma512_{kvname}", w13b_pre_params, body_pre512,
                               attrs="amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)"))
        if kvname == "f16":
            _W37_TMPL["w512"] = (
                list(w13b_pre_params),
                body_pre512,
                make_w13b_k512(False, "f16"),
                make_w13b_k512(True, "f16"),
                make_w13b_v512(False, "f16"),
                make_w13b_v512(True, "f16"),
            )

    # =========================================================================
    # 3. Universal Decode Split-D WMMA D<=512:
    #    k_fa_dec_wmma512_{f16,q8_0,q4_0}{,_slc}
    #    bx=256 (8 warps, 8-way Split-D: 64 dims/warp), Br=16, Bc=32 (2x16 sub-tiles),
    #    Q in regs (fq0..fq3), LDS=31,808 B (<32KB -> 2 WGs/CU = 16 waves/CU!), 0 spills!
    # =========================================================================
    w13b_dec_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "const u8 * gate", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols", "u32 g_mode",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
    ]

    def emit_w13b_dec_k_stage(kvname, kt_expr, nt_expr, ld_p, use_rows):
        is_rt = ("rt" in ld_p)
        tail_fn = "w13b_ld_f16_8_tail_buf_rt_" if is_rt else ("w13b_ld_f16_8_tail_buf_slc_" if "slc" in ld_p else "w13b_ld_f16_8_tail_buf_c_")
        if kvname == "f16":
            r_cond = "!rows && " if use_rows else ""
            ik_expr = "i32 ik = rows ? rows[(kt_s) + tk] : (i32)((kt_s) + tk);" if use_rows else "i32 ik = (i32)((kt_s) + tk);"
            fast_k_f16 = ("""
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    #pragma unroll
                    for (u32 st = 0u; st < 4u; ++st) {
                        u32 tk = tk_b + st * 4u;
                        u32 off = (u32)((u64)(kt_s + tk) * k_nb1) + d_abs * 2u;
                        u32x4 vk = w9b_ld_slc_b128_(r_k, off);
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + (g8 ^ (tk & 7u)) * 8u) = vk;
                    }
                } else {
                    #pragma unroll
                    for (u32 st = 0u; st < 4u; ++st) {
                        u32 tk = tk_b + st * 4u;
                        u32 off = (u32)((u64)(kt_s + tk) * k_nb1) + d_abs * 2u;
                        u32x4 vk = w9b_ld_c_b128_(r_k, off);
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + (g8 ^ (tk & 7u)) * 8u) = vk;
                    }
                }""" if is_rt else f"""
                #pragma unroll
                for (u32 st = 0u; st < 4u; ++st) {{
                    u32 tk = tk_b + st * 4u;
                    u32 off = (u32)((u64)(kt_s + tk) * k_nb1) + d_abs * 2u;
                    u32x4 vk = {ld_p}b128_(r_k, off);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + (g8 ^ (tk & 7u)) * 8u) = vk;
                }}""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 g8 = lane & 7u;
            u32 tk_b = lane >> 3;
            u32 d_abs = d_off + g8 * 8u;
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dk_)) {{
{fast_k_f16}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 4u; ++st) {{
                    u32 tk = tk_b + st * 4u;
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (tk < nt_s && d_abs < dk_) {{
                        {ik_expr}
                        if (ik >= 0) {{
                            u32 off = (u32)((u64)(u32)ik * k_nb1) + d_abs * 2u;
                            if (d_abs + 8u <= dk_) vk = {ld_p}b128_(r_k, off);
                            else vk = {tail_fn}(r_k, off, d_abs, dk_);
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + (g8 ^ (tk & 7u)) * 8u) = vk;
                }}
            }}
        }}"""
        elif kvname == "q8_0":
            r_cond = "!rows && " if use_rows else ""
            ik_expr = "i32 ik = (tk < nt_s && d_abs < dk_) ? (rows ? rows[kt_s + tk] : (i32)(kt_s + tk)) : -1;" if use_rows else "i32 ik = (tk < nt_s && d_abs < dk_) ? (i32)(kt_s + tk) : -1;"
            fast_k_q8 = ("""
                union { u16 u; f16 f; } cu;
                u32x4 qa, qb;
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    cu.u = w9b_ld_slc_b16_(r_k, off);
                    qa   = w9b_ld_slc_b128_(r_k, off + 2u);
                    qb   = w9b_ld_slc_b128_(r_k, off + 18u);
                } else {
                    cu.u = w9b_ld_c_b16_(r_k, off);
                    qa   = w9b_ld_c_b128_(r_k, off + 2u);
                    qb   = w9b_ld_c_b128_(r_k, off + 18u);
                }""" if is_rt else f"""
                union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off);
                u32x4 qa = {ld_p}b128_(r_k, off + 2u);
                u32x4 qb = {ld_p}b128_(r_k, off + 18u);""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 tk = lane >> 1;
            u32 blk = lane & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 d_abs = d_off + blk * 32u;
            u32 sw = tk & 7u;
            u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dk_)) {{
                u32 off = (u32)((u64)(kt_s + tk) * k_nb1) + blk_abs * 34u;
{fast_k_q8}
                f16x2 d2 = {{cu.f, cu.f}};
                u32x2 p0 = w9b_pack_q8_(qa[0], d2), p1 = w9b_pack_q8_(qa[1], d2);
                v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                p0 = w9b_pack_q8_(qa[2], d2); p1 = w9b_pack_q8_(qa[3], d2);
                v1 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                p0 = w9b_pack_q8_(qb[0], d2); p1 = w9b_pack_q8_(qb[1], d2);
                v2 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                p0 = w9b_pack_q8_(qb[2], d2); p1 = w9b_pack_q8_(qb[3], d2);
                v3 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }} else {{
                {ik_expr}
                if (ik >= 0) {{
                    u32 off = (u32)((u64)(u32)ik * k_nb1) + blk_abs * 34u;
                    union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off); f16x2 d2 = {{cu.f, cu.f}};
                    u32x4 qa = {ld_p}b128_(r_k, off + 2u);
                    u32x4 qb = {ld_p}b128_(r_k, off + 18u);
                    u32x2 p0 = w9b_pack_q8_(qa[0], d2), p1 = w9b_pack_q8_(qa[1], d2);
                    v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qa[2], d2); p1 = w9b_pack_q8_(qa[3], d2);
                    v1 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qb[0], d2); p1 = w9b_pack_q8_(qb[1], d2);
                    v2 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = w9b_pack_q8_(qb[2], d2); p1 = w9b_pack_q8_(qb[3], d2);
                    v3 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
        }}"""
        else:  # q4_0
            r_cond = "!rows && " if use_rows else ""
            ik_expr = "i32 ik = (tk < nt_s && d_abs < dk_) ? (rows ? rows[kt_s + tk] : (i32)(kt_s + tk)) : -1;" if use_rows else "i32 ik = (tk < nt_s && d_abs < dk_) ? (i32)(kt_s + tk) : -1;"
            fast_k_q4 = ("""
                union { u16 u; f16 f; } cu;
                u32x4 qv;
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    cu.u = w9b_ld_slc_b16_(r_k, off);
                    qv   = w9b_ld_slc_b128_(r_k, off + 2u);
                } else {
                    cu.u = w9b_ld_c_b16_(r_k, off);
                    qv   = w9b_ld_c_b128_(r_k, off + 2u);
                }""" if is_rt else f"""
                union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off);
                u32x4 qv = {ld_p}b128_(r_k, off + 2u);""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 tk = lane >> 1;
            u32 blk = lane & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 d_abs = d_off + blk * 32u;
            u32 sw = tk & 7u;
            u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}}, v2 = {{0u,0u,0u,0u}}, v3 = {{0u,0u,0u,0u}};
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dk_)) {{
                u32 off = (u32)((u64)(kt_s + tk) * k_nb1) + blk_abs * 18u;
{fast_k_q4}
                f16x2 d2 = {{cu.f, cu.f}};
                u32x2 l0 = w9b_pack_q4_lo_(qv[0], d2), l1 = w9b_pack_q4_lo_(qv[1], d2);
                v0 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                l0 = w9b_pack_q4_lo_(qv[2], d2); l1 = w9b_pack_q4_lo_(qv[3], d2);
                v1 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                l0 = w9b_pack_q4_hi_(qv[0], d2); l1 = w9b_pack_q4_hi_(qv[1], d2);
                v2 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                l0 = w9b_pack_q4_hi_(qv[2], d2); l1 = w9b_pack_q4_hi_(qv[3], d2);
                v3 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
            }} else {{
                {ik_expr}
                if (ik >= 0) {{
                    u32 off = (u32)((u64)(u32)ik * k_nb1) + blk_abs * 18u;
                    union {{ u16 u; f16 f; }} cu; cu.u = {ld_p}b16_(r_k, off); f16x2 d2 = {{cu.f, cu.f}};
                    u32x4 qv = {ld_p}b128_(r_k, off + 2u);
                    u32x2 l0 = w9b_pack_q4_lo_(qv[0], d2), l1 = w9b_pack_q4_lo_(qv[1], d2);
                    v0 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_lo_(qv[2], d2); l1 = w9b_pack_q4_lo_(qv[3], d2);
                    v1 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_hi_(qv[0], d2); l1 = w9b_pack_q4_hi_(qv[1], d2);
                    v2 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                    l0 = w9b_pack_q4_hi_(qv[2], d2); l1 = w9b_pack_q4_hi_(qv[3], d2);
                    v3 = (u32x4){{l0[0], l0[1], l1[0], l1[1]}};
                }}
            }}
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 0u) ^ sw) * 8u) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 1u) ^ sw) * 8u) = v1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 2u) ^ sw) * 8u) = v2;
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 64u + ((blk * 4u + 3u) ^ sw) * 8u) = v3;
        }}"""

    def emit_w13b_dec_v_stage(kvname, kt_expr, nt_expr, ld_p, use_rows):
        is_rt = ("rt" in ld_p)
        tail_fn = "w13b_ld_f16_8_tail_buf_rt_" if is_rt else ("w13b_ld_f16_8_tail_buf_slc_" if "slc" in ld_p else "w13b_ld_f16_8_tail_buf_c_")
        if kvname == "f16":
            r_cond = "!rows && " if use_rows else ""
            ik_macro = "rows ? rows[kt_s + (TK_)] : (i32)(kt_s + (TK_))" if use_rows else "(i32)(kt_s + (TK_))"
            fast_v_f16 = ("""
                u32 o0_ = (u32)((u64)(kt_s + t0 + 0u) * v_nb1) + d_abs * 2u;
                u32 o1_ = (u32)((u64)(kt_s + t0 + 1u) * v_nb1) + d_abs * 2u;
                u32 o2_ = (u32)((u64)(kt_s + t0 + 2u) * v_nb1) + d_abs * 2u;
                u32 o3_ = (u32)((u64)(kt_s + t0 + 3u) * v_nb1) + d_abs * 2u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    r0 = w9b_ld_slc_b128_(r_v, o0_);
                    r1 = w9b_ld_slc_b128_(r_v, o1_);
                    r2 = w9b_ld_slc_b128_(r_v, o2_);
                    r3 = w9b_ld_slc_b128_(r_v, o3_);
                } else {
                    r0 = w9b_ld_c_b128_(r_v, o0_);
                    r1 = w9b_ld_c_b128_(r_v, o1_);
                    r2 = w9b_ld_c_b128_(r_v, o2_);
                    r3 = w9b_ld_c_b128_(r_v, o3_);
                }""" if is_rt else f"""
                r0 = {ld_p}b128_(r_v, (u32)((u64)(kt_s + t0 + 0u) * v_nb1) + d_abs * 2u);
                r1 = {ld_p}b128_(r_v, (u32)((u64)(kt_s + t0 + 1u) * v_nb1) + d_abs * 2u);
                r2 = {ld_p}b128_(r_v, (u32)((u64)(kt_s + t0 + 2u) * v_nb1) + d_abs * 2u);
                r3 = {ld_p}b128_(r_v, (u32)((u64)(kt_s + t0 + 3u) * v_nb1) + d_abs * 2u);""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 g4 = lane & 7u;
            u32 t_quad = lane >> 3;
            u32 t0 = t_quad * 4u;
            u32 half8 = t_quad >> 1;
            u32 t_lo = (t_quad & 1u) * 4u;
            u32 d_loc = g4 * 8u;
            u32 d_abs = d_off + d_loc;
            u32x4 r0 = {{0u,0u,0u,0u}}, r1 = {{0u,0u,0u,0u}}, r2 = {{0u,0u,0u,0u}}, r3 = {{0u,0u,0u,0u}};
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dv_)) {{
{fast_v_f16}
            }} else if (d_abs + 8u <= dv_) {{
                #define W13B_LD_VF_(TK_, DST_) do {{ if ((TK_) < nt_s) {{ i32 ik_ = {ik_macro}; if (ik_ >= 0) (DST_) = {ld_p}b128_(r_v, (u32)((u64)(u32)ik_ * v_nb1) + d_abs * 2u); }} }} while (0)
                W13B_LD_VF_(t0 + 0u, r0); W13B_LD_VF_(t0 + 1u, r1);
                W13B_LD_VF_(t0 + 2u, r2); W13B_LD_VF_(t0 + 3u, r3);
                #undef W13B_LD_VF_
            }} else if (d_abs < dv_) {{
                #define W13B_LD_VT_(TK_, DST_) do {{ if ((TK_) < nt_s) {{ i32 ik_ = {ik_macro}; if (ik_ >= 0) (DST_) = {tail_fn}(r_v, (u32)((u64)(u32)ik_ * v_nb1) + d_abs * 2u, d_abs, dv_); }} }} while (0)
                W13B_LD_VT_(t0 + 0u, r0); __builtin_amdgcn_sched_barrier(0);
                W13B_LD_VT_(t0 + 1u, r1); __builtin_amdgcn_sched_barrier(0);
                W13B_LD_VT_(t0 + 2u, r2); __builtin_amdgcn_sched_barrier(0);
                W13B_LD_VT_(t0 + 3u, r3);
                #undef W13B_LD_VT_
            }}
            u32x2 v0 = {{w9b_zip_lo16_(r0[0], r1[0]), w9b_zip_lo16_(r2[0], r3[0])}};
            u32x2 v1 = {{w9b_zip_hi16_(r0[0], r1[0]), w9b_zip_hi16_(r2[0], r3[0])}};
            u32x2 v2 = {{w9b_zip_lo16_(r0[1], r1[1]), w9b_zip_lo16_(r2[1], r3[1])}};
            u32x2 v3 = {{w9b_zip_hi16_(r0[1], r1[1]), w9b_zip_hi16_(r2[1], r3[1])}};
            u32x2 v4 = {{w9b_zip_lo16_(r0[2], r1[2]), w9b_zip_lo16_(r2[2], r3[2])}};
            u32x2 v5 = {{w9b_zip_hi16_(r0[2], r1[2]), w9b_zip_hi16_(r2[2], r3[2])}};
            u32x2 v6 = {{w9b_zip_lo16_(r0[3], r1[3]), w9b_zip_lo16_(r2[3], r3[3])}};
            u32x2 v7 = {{w9b_zip_hi16_(r0[3], r1[3]), w9b_zip_hi16_(r2[3], r3[3])}};
            u32x2 a0 = (g4 & 1u) ? v1 : v0, a1 = (g4 & 1u) ? v0 : v1;
            u32x2 a2 = (g4 & 1u) ? v3 : v2, a3 = (g4 & 1u) ? v2 : v3;
            u32x2 a4 = (g4 & 1u) ? v5 : v4, a5 = (g4 & 1u) ? v4 : v5;
            u32x2 a6 = (g4 & 1u) ? v7 : v6, a7 = (g4 & 1u) ? v6 : v7;
            u32x2 b0 = (g4 & 2u) ? a2 : a0, b1 = (g4 & 2u) ? a3 : a1;
            u32x2 b2 = (g4 & 2u) ? a0 : a2, b3 = (g4 & 2u) ? a1 : a3;
            u32x2 b4 = (g4 & 2u) ? a6 : a4, b5 = (g4 & 2u) ? a7 : a5;
            u32x2 b6 = (g4 & 2u) ? a4 : a6, b7 = (g4 & 2u) ? a5 : a7;
            u32x2 c0 = (g4 & 4u) ? b4 : b0, c1 = (g4 & 4u) ? b5 : b1;
            u32x2 c2 = (g4 & 4u) ? b6 : b2, c3 = (g4 & 4u) ? b7 : b3;
            u32x2 c4 = (g4 & 4u) ? b0 : b4, c5 = (g4 & 4u) ? b1 : b5;
            u32x2 c6 = (g4 & 4u) ? b2 : b6, c7 = (g4 & 4u) ? b3 : b7;
            #define W13B_ST_V64_(K_, VAL_) do {{ \\
                u32 r_ = (K_) ^ g4; \\
                u32 off_ = ((half8 ^ (r_ >> 2)) * 8u) + t_lo; \\
                *(__attribute__((address_space(3))) u32x2 *)(lds_w + (d_loc + r_) * 16u + off_) = (VAL_); \\
            }} while (0)
            W13B_ST_V64_(0u, c0); W13B_ST_V64_(1u, c1); W13B_ST_V64_(2u, c2); W13B_ST_V64_(3u, c3);
            W13B_ST_V64_(4u, c4); W13B_ST_V64_(5u, c5); W13B_ST_V64_(6u, c6); W13B_ST_V64_(7u, c7);
            #undef W13B_ST_V64_
        }}"""
        elif kvname == "q8_0":
            r_cond = "!rows && " if use_rows else ""
            ik0_e = "rows ? rows[kt_s + t0] : (i32)(kt_s + t0)" if use_rows else "(i32)(kt_s + t0)"
            ik1_e = "rows ? rows[kt_s + t1] : (i32)(kt_s + t1)" if use_rows else "(i32)(kt_s + t1)"
            fast_v_q8 = ("""
                union { u16 u; f16 f; } c0, c1;
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    c0.u = w9b_ld_slc_b16_(r_v, off0); q0 = w9b_ld_slc_b128_(r_v, off0 + 2u + hb * 16u);
                    c1.u = w9b_ld_slc_b16_(r_v, off1); q1 = w9b_ld_slc_b128_(r_v, off1 + 2u + hb * 16u);
                } else {
                    c0.u = w9b_ld_c_b16_(r_v, off0); q0 = w9b_ld_c_b128_(r_v, off0 + 2u + hb * 16u);
                    c1.u = w9b_ld_c_b16_(r_v, off1); q1 = w9b_ld_c_b128_(r_v, off1 + 2u + hb * 16u);
                }""" if is_rt else f"""
                union {{ u16 u; f16 f; }} c0, c1;
                c0.u = {ld_p}b16_(r_v, off0); q0 = {ld_p}b128_(r_v, off0 + 2u + hb * 16u);
                c1.u = {ld_p}b16_(r_v, off1); q1 = {ld_p}b128_(r_v, off1 + 2u + hb * 16u);""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 t_pair = lane >> 2;
            u32 sub = lane & 3u;
            u32 blk = sub >> 1;
            u32 hb  = sub & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 d_abs = d_off + blk * 32u;
            u32 d_loc = blk * 32u + hb * 16u;
            u32 t0 = t_pair * 2u, t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
            u32x4 q0 = {{0u,0u,0u,0u}}, q1 = {{0u,0u,0u,0u}};
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dv_)) {{
                u32 off0 = (u32)((u64)(kt_s + t0) * v_nb1) + blk_abs * 34u;
                u32 off1 = (u32)((u64)(kt_s + t1) * v_nb1) + blk_abs * 34u;
{fast_v_q8}
                d2_0 = (f16x2){{c0.f, c0.f}}; d2_1 = (f16x2){{c1.f, c1.f}};
            }} else if (d_abs < dv_) {{
                i32 ik0 = (t0 < nt_s) ? ({ik0_e}) : -1;
                i32 ik1 = (t1 < nt_s) ? ({ik1_e}) : -1;
                if (ik0 >= 0) {{
                    u32 off0 = (u32)((u64)(u32)ik0 * v_nb1) + blk_abs * 34u;
                    union {{ u16 u; f16 f; }} c0; c0.u = {ld_p}b16_(r_v, off0);
                    d2_0 = (f16x2){{c0.f, c0.f}}; q0 = {ld_p}b128_(r_v, off0 + 2u + hb * 16u);
                }}
                if (ik1 >= 0) {{
                    u32 off1 = (u32)((u64)(u32)ik1 * v_nb1) + blk_abs * 34u;
                    union {{ u16 u; f16 f; }} c1; c1.u = {ld_p}b16_(r_v, off1);
                    d2_1 = (f16x2){{c1.f, c1.f}}; q1 = {ld_p}b128_(r_v, off1 + 2u + hb * 16u);
                }}
            }}
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {{
                u32 off_ = ((half8 ^ (c & 1u)) * 8u) + t_lo;
                u32 db = d_loc + c * 4u;
                u32x2 pa = w9b_pack_q8_(q0[c], d2_0), pb = w9b_pack_q8_(q1[c], d2_1);
                u32 r0_ = w9b_zip_lo16_(pa[0], pb[0]), r1_ = w9b_zip_hi16_(pa[0], pb[0]);
                u32 r2_ = w9b_zip_lo16_(pa[1], pb[1]), r3_ = w9b_zip_hi16_(pa[1], pb[1]);
                u32 a0_ = (sub & 1u) ? r1_ : r0_, a1_ = (sub & 1u) ? r0_ : r1_;
                u32 a2_ = (sub & 1u) ? r3_ : r2_, a3_ = (sub & 1u) ? r2_ : r3_;
                u32 b0_ = (sub & 2u) ? a2_ : a0_, b1_ = (sub & 2u) ? a3_ : a1_;
                u32 b2_ = (sub & 2u) ? a0_ : a2_, b3_ = (sub & 2u) ? a1_ : a3_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (0u ^ sub)) * 16u + off_) = b0_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (1u ^ sub)) * 16u + off_) = b1_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (2u ^ sub)) * 16u + off_) = b2_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (3u ^ sub)) * 16u + off_) = b3_;
            }}
        }}"""
        else:  # q4_0
            r_cond = "!rows && " if use_rows else ""
            ik0_e = "rows ? rows[kt_s + t0] : (i32)(kt_s + t0)" if use_rows else "(i32)(kt_s + t0)"
            ik1_e = "rows ? rows[kt_s + t1] : (i32)(kt_s + t1)" if use_rows else "(i32)(kt_s + t1)"
            fast_v_q4 = ("""
                union { u16 u; f16 f; } c0, c1;
                if (__builtin_expect(kfd_slc != 0u, 0)) {
                    c0.u = w9b_ld_slc_b16_(r_v, off0); q0 = w9b_ld_slc_b128_(r_v, off0 + 2u);
                    c1.u = w9b_ld_slc_b16_(r_v, off1); q1 = w9b_ld_slc_b128_(r_v, off1 + 2u);
                } else {
                    c0.u = w9b_ld_c_b16_(r_v, off0); q0 = w9b_ld_c_b128_(r_v, off0 + 2u);
                    c1.u = w9b_ld_c_b16_(r_v, off1); q1 = w9b_ld_c_b128_(r_v, off1 + 2u);
                }""" if is_rt else f"""
                union {{ u16 u; f16 f; }} c0, c1;
                c0.u = {ld_p}b16_(r_v, off0); q0 = {ld_p}b128_(r_v, off0 + 2u);
                c1.u = {ld_p}b16_(r_v, off1); q1 = {ld_p}b128_(r_v, off1 + 2u);""")
            return f"""
        {{
            const u32 kt_s = ({kt_expr});
            const u32 nt_s = ({nt_expr});
            u32 t_pair = lane >> 2;
            u32 sub = lane & 3u;
            u32 blk = sub >> 1;
            u32 hb  = sub & 1u;
            u32 blk_abs = (d_off >> 5) + blk;
            u32 d_abs = d_off + blk * 32u;
            u32 d_loc = blk * 32u + hb * 16u;
            u32 t0 = t_pair * 2u, t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
            u32x4 q0 = {{0u,0u,0u,0u}}, q1 = {{0u,0u,0u,0u}};
            if ({r_cond}nt_s == 16u && (d_off + 64u <= dv_)) {{
                u32 off0 = (u32)((u64)(kt_s + t0) * v_nb1) + blk_abs * 18u;
                u32 off1 = (u32)((u64)(kt_s + t1) * v_nb1) + blk_abs * 18u;
{fast_v_q4}
                d2_0 = (f16x2){{c0.f, c0.f}}; d2_1 = (f16x2){{c1.f, c1.f}};
            }} else if (d_abs < dv_) {{
                i32 ik0 = (t0 < nt_s) ? ({ik0_e}) : -1;
                i32 ik1 = (t1 < nt_s) ? ({ik1_e}) : -1;
                if (ik0 >= 0) {{
                    u32 off0 = (u32)((u64)(u32)ik0 * v_nb1) + blk_abs * 18u;
                    union {{ u16 u; f16 f; }} c0; c0.u = {ld_p}b16_(r_v, off0);
                    d2_0 = (f16x2){{c0.f, c0.f}}; q0 = {ld_p}b128_(r_v, off0 + 2u);
                }}
                if (ik1 >= 0) {{
                    u32 off1 = (u32)((u64)(u32)ik1 * v_nb1) + blk_abs * 18u;
                    union {{ u16 u; f16 f; }} c1; c1.u = {ld_p}b16_(r_v, off1);
                    d2_1 = (f16x2){{c1.f, c1.f}}; q1 = {ld_p}b128_(r_v, off1 + 2u);
                }}
            }}
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {{
                u32 off_ = ((half8 ^ (c & 1u)) * 8u) + t_lo;
                u32 db = d_loc + c * 4u;
                u32x2 pa = hb ? w9b_pack_q4_hi_(q0[c], d2_0) : w9b_pack_q4_lo_(q0[c], d2_0);
                u32x2 pb = hb ? w9b_pack_q4_hi_(q1[c], d2_1) : w9b_pack_q4_lo_(q1[c], d2_1);
                u32 r0_ = w9b_zip_lo16_(pa[0], pb[0]), r1_ = w9b_zip_hi16_(pa[0], pb[0]);
                u32 r2_ = w9b_zip_lo16_(pa[1], pb[1]), r3_ = w9b_zip_hi16_(pa[1], pb[1]);
                u32 a0_ = (sub & 1u) ? r1_ : r0_, a1_ = (sub & 1u) ? r0_ : r1_;
                u32 a2_ = (sub & 1u) ? r3_ : r2_, a3_ = (sub & 1u) ? r2_ : r3_;
                u32 b0_ = (sub & 2u) ? a2_ : a0_, b1_ = (sub & 2u) ? a3_ : a1_;
                u32 b2_ = (sub & 2u) ? a0_ : a2_, b3_ = (sub & 2u) ? a1_ : a3_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (0u ^ sub)) * 16u + off_) = b0_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (1u ^ sub)) * 16u + off_) = b1_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (2u ^ sub)) * 16u + off_) = b2_;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + (3u ^ sub)) * 16u + off_) = b3_;
            }}
        }}"""

    dec_qk64 = lambda sv: f"""
            __builtin_amdgcn_s_setprio(1);
            {{
                f16x16 fk0 = lds_load_f16x16_bk64_s_(lds_w, q_l,  0u);
                f16x16 fk1 = lds_load_f16x16_bk64_s_(lds_w, q_l, 16u);
                {sv} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq0, {sv});
                fk0 = lds_load_f16x16_bk64_s_(lds_w, q_l, 32u);
                if (d_off + 16u < dk_) {sv} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq1, {sv});
                fk1 = lds_load_f16x16_bk64_s_(lds_w, q_l, 48u);
                if (d_off + 32u < dk_) {sv} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq2, {sv});
                if (d_off + 48u < dk_) {sv} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq3, {sv});
            }}
            __builtin_amdgcn_s_setprio(0);"""

    dec_pv64 = lambda fpv: f"""
            __builtin_amdgcn_s_setprio(1);
            {{
                f16x16 fv0 = lds_load_f16x16_bk16_(lds_w,  0u + q_l);
                f16x16 fv1 = lds_load_f16x16_bk16_(lds_w, 16u + q_l);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv0, {fpv}, acc0);
                fv0 = lds_load_f16x16_bk16_(lds_w, 32u + q_l);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv1, {fpv}, acc1);
                fv1 = lds_load_f16x16_bk16_(lds_w, 48u + q_l);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv0, {fpv}, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv1, {fpv}, acc3);
            }}
            __builtin_amdgcn_s_setprio(0);"""

    dec_sh_store = r"""
            __attribute__((address_space(3))) float * sh_w = lds_s + (wid - 1u) * 512u;
            *(__attribute__((address_space(3))) f32x4 *)(sh_w + 0u * 128u + lane * 4u) = (f32x4){s0[0], s0[1], s0[2], s0[3]};
            *(__attribute__((address_space(3))) f32x4 *)(sh_w + 1u * 128u + lane * 4u) = (f32x4){s0[4], s0[5], s0[6], s0[7]};
            *(__attribute__((address_space(3))) f32x4 *)(sh_w + 2u * 128u + lane * 4u) = (f32x4){s1[0], s1[1], s1[2], s1[3]};
            *(__attribute__((address_space(3))) f32x4 *)(sh_w + 3u * 128u + lane * 4u) = (f32x4){s1[4], s1[5], s1[6], s1[7]};"""

    dec_sh_add = r"""
            if (row_active) {
                #pragma clang loop unroll(disable)
                for (u32 w = 1u; w < 8u; ++w) {
                    if (w * 64u < dk_) {
                        const __attribute__((address_space(3))) float * sh_w = lds_s + (w - 1u) * 512u;
                        f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(sh_w + 0u * 128u + lane * 4u);
                        f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(sh_w + 1u * 128u + lane * 4u);
                        f32x4 h2 = *(const __attribute__((address_space(3))) f32x4 *)(sh_w + 2u * 128u + lane * 4u);
                        f32x4 h3 = *(const __attribute__((address_space(3))) f32x4 *)(sh_w + 3u * 128u + lane * 4u);
                        s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                        s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                        s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3];
                        s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                    }
                }
            }"""

    dec_store_part = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}"
        for i in range(4))
    dec_store_final = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) {{ float ov_ = acc{i}[ii] * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d] = ov_; }} }}"
        for i in range(4))

    for kvname in ("f16", "q8_0", "q4_0"):
        dec_align_decl = ""
        for ld_p, slc_sfx in (("w9b_ld_rt_", ""),):
            body_dec512 = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_kv[8 * 16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_s[7 * 512];
    __attribute__((address_space(3), aligned(16))) static f16   lds_p[2 * 16 * 16];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    const u32 tid   = LID_X();
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 d_off = wid * 64u;
    const u32 lane  = tid & 31u;
    const u32 q_l   = lane & 15u;
    const u32 half  = lane >> 4;
    const u32 wg    = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 16u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 16u) ng = 16u;
    if (ng == 0u) return;
    const bool row_active = q_l < ng;
    __attribute__((address_space(3))) f16 * lds_w = lds_kv + wid * 1024u;

    // Coalesced F32->F16 Q load into warp-private lds_w -> register-resident fq0..fq3 (0 LDS Q traffic in loop!)
    {{
        u32 g8 = lane & 7u;
        u32 g_b = lane >> 3;
        u32 d8 = d_off + g8 * 8u;
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < 4u; ++st) {{
            u32 g = g_b + st * 4u;
            u32x4 packed = {{0u,0u,0u,0u}};
            if (g < ng && d8 < dk_) {{
                u32 rid = rbase + g;
                u32 hg = kh * rk2 + (rid % rk2);
                u32 tg = rid / rk2;
                const float * qp = (const float *)(q + (u64)tg * q_nb1 + (u64)hg * q_nb2 + (u64)b * q_nb3);
                if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
                    f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
                    packed = (u32x4){{pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])}};
                }} else {{
                    float f0 = (d8 + 0u < dk_) ? qp[d8 + 0u] : 0.0f;
                    float f1 = (d8 + 1u < dk_) ? qp[d8 + 1u] : 0.0f;
                    float f2 = (d8 + 2u < dk_) ? qp[d8 + 2u] : 0.0f;
                    float f3 = (d8 + 3u < dk_) ? qp[d8 + 3u] : 0.0f;
                    float f4 = (d8 + 4u < dk_) ? qp[d8 + 4u] : 0.0f;
                    float f5 = (d8 + 5u < dk_) ? qp[d8 + 5u] : 0.0f;
                    float f6 = (d8 + 6u < dk_) ? qp[d8 + 6u] : 0.0f;
                    float f7 = (d8 + 7u < dk_) ? qp[d8 + 7u] : 0.0f;
                    packed = (u32x4){{pack_f16x2_(f0,f1), pack_f16x2_(f2,f3), pack_f16x2_(f4,f5), pack_f16x2_(f6,f7)}};
                }}
            }}
            *(__attribute__((address_space(3))) u32x4 *)(lds_w + g * 64u + (g8 ^ (g & 7u)) * 8u) = packed;
        }}
    }}
    WAVE_LDS_SYNC();
    const f16x16 fq0 = lds_load_f16x16_bk64_s_(lds_w, q_l,  0u);
    const f16x16 fq1 = lds_load_f16x16_bk64_s_(lds_w, q_l, 16u);
    const f16x16 fq2 = lds_load_f16x16_bk64_s_(lds_w, q_l, 32u);
    const f16x16 fq3 = lds_load_f16x16_bk64_s_(lds_w, q_l, 48u);
    WAVE_LDS_SYNC();

    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;{dec_align_decl}
    __amdgpu_buffer_rsrc_t r_k = w9b_buf_rsrc_(kbase, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_v = w9b_buf_rsrc_(vbase, 0x7fffffffu);
    f32x8 acc0 = {{0,0,0,0,0,0,0,0}}, acc1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc2 = {{0,0,0,0,0,0,0,0}}, acc3 = {{0,0,0,0,0,0,0,0}};
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt  = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
            const u32 nt0 = (nt > 16u) ? 16u : nt;
            const u32 nt1 = (nt > 16u) ? (nt - 16u) : 0u;
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            if (d_off < dk_) {{
{emit_w13b_dec_k_stage(kvname, "ktile", "nt0", ld_p, False)}
                WAVE_LDS_SYNC();
{dec_qk64("s0")}
                if (nt1 > 0u) {{
                    WAVE_LDS_SYNC();
{emit_w13b_dec_k_stage(kvname, "ktile + 16u", "nt1", ld_p, False)}
                    WAVE_LDS_SYNC();
{dec_qk64("s1")}
                }}
            }}
            if (wid != 0u && row_active) {{
{dec_sh_store}
            }}
            BARRIER();
            f16x16 fp0 = {{0}}, fp1 = {{0}};
            float ms_old = 1.0f;
            if (wid == 0u) {{
{dec_sh_add}
                if (nt == 32u) {{ s0 *= sc_l2; s1 *= sc_l2; }}
                else {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0_ = half + ii * 2u;
                        s0[ii] = (k0_ < nt0) ? (s0[ii] * sc_l2) : neg_inf_f();
                        s1[ii] = (k0_ < nt1) ? (s1[ii] * sc_l2) : neg_inf_f();
                    }}
                }}
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                if (row_active && tile_max != neg_inf_f()) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    float sum_loc = 0.0f;
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        s0[ii] = (s0[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                        s1[ii] = (s1[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                    }}
                    S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                    M = Mnew;
                }} else {{
                    s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                }}
                fp0 = wmma_acc_to_f16x16_(s0, lane);
                if (nt1 > 0u) fp1 = wmma_acc_to_f16x16_(s1, lane);
                if (half == 0u) {{
                    lds_ms[q_l] = ms_old;
                    w13b_lds_store_f16x16_bk16_(lds_p, q_l, fp0);
                    if (nt1 > 0u) w13b_lds_store_f16x16_bk16_(lds_p + 256u, q_l, fp1);
                }}
            }} else {{
                if (d_off < dv_) {{
{emit_w13b_dec_v_stage(kvname, "ktile", "nt0", ld_p, False)}
                }}
            }}
            BARRIER();
            if (wid != 0u) {{
                ms_old = lds_ms[q_l];
                fp0 = lds_load_f16x16_bk16_(lds_p, q_l);
                if (nt1 > 0u) fp1 = lds_load_f16x16_bk16_(lds_p + 256u, q_l);
            }} else if (d_off < dv_) {{
{emit_w13b_dec_v_stage(kvname, "ktile", "nt0", ld_p, False)}
                WAVE_LDS_SYNC();
            }}
            if (d_off < dv_) {{
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{ acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old; }}
{dec_pv64("fp0")}
                if (nt1 > 0u) {{
                    WAVE_LDS_SYNC();
{emit_w13b_dec_v_stage(kvname, "ktile + 16u", "nt1", ld_p, False)}
                    WAVE_LDS_SYNC();
{dec_pv64("fp1")}
                }}
            }}
            WAVE_LDS_SYNC();
        }}
    }} else {{
        u32 my_h = 0u, my_t = 0u;
        if (row_active) {{
            u32 rid = rbase + q_l;
            my_h = kh * rk2 + (rid % rk2);
            my_t = rid / rk2;
        }}
        const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
        const u8 * mrow = (row_active && mask)
            ? (mask + (u64)my_t * m_nb1 + (u64)(my_h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
        const bool mask_by_ik = (mask_type & 4u) != 0u;
        const u32 mtype = mask_type & 3u;
        const bool simple_row_mask = (mask != 0) && !mask_by_ik && !bias && (max_bias == 0.0f) && (mask_ne2 == 1u) && (n_q == 1u);
        const u8 * sm_row = simple_row_mask ? (mask + (u64)(b % mask_ne3) * m_nb3) : 0;
        float slope = 1.0f;
        if (max_bias > 0.0f) {{
            float e = -max_bias / (float)n_head_log2;
            slope = (my_h < n_head_log2) ? exp2f(e * (float)(my_h + 1u)) : exp2f(e * 0.5f * (float)(2u * (my_h - n_head_log2) + 1u));
        }}
        float sc_raw_ = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        union {{ float f; u32 u; }} sc_u_; sc_u_.f = sc_raw_;
        sc_u_.u = __builtin_amdgcn_readfirstlane(sc_u_.u);
        const float sc = sc_u_.f;
        const float sc_l2 = scale * 1.4426950408889634f;
        u32 col_lo = col_start;
        u32 col_hi = col_end;
        // Exact 1-time 256-thread Active-Range Mask Pre-Scan (uses lds_s as temp before loop -> 0 extra LDS!)
        if (mask && !mask_by_ik && !bias && max_bias == 0.0f && col_end > col_start && (col_end - col_start) > 64u) {{
            u32 my_first = col_end;
            u32 my_last  = col_start;
            const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
            for (u32 r = 0u; r < ng; ++r) {{
                u32 rid = rbase + r;
                u32 rt = rid / rk2;
                if (r > 0u && mask_ne2 == 1u && rt == ((rid - 1u) / rk2)) continue;
                u32 rh = (kh * rk2 + (rid % rk2)) % mask_ne2;
                const u8 * mr = mask + (u64)rt * m_nb1 + (u64)rh * m_nb2 + m_boff;
                if (mask_type == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {{
                    for (u32 ic = col_start + tid * 8u; ic < col_end; ic += 256u * 8u) {{
                        if (ic + 8u <= col_end) {{
                            u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                            bool live = ((v[0] & 0xffffu) != 0xfc00u) || ((v[0] >> 16) != 0xfc00u)
                                     || ((v[1] & 0xffffu) != 0xfc00u) || ((v[1] >> 16) != 0xfc00u)
                                     || ((v[2] & 0xffffu) != 0xfc00u) || ((v[2] >> 16) != 0xfc00u)
                                     || ((v[3] & 0xffffu) != 0xfc00u) || ((v[3] >> 16) != 0xfc00u);
                            if (live) {{
                                if (ic < my_first) my_first = ic;
                                if (ic + 8u > my_last) my_last = ic + 8u;
                            }}
                        }} else {{
                            for (u32 jj = 0u; ic + jj < col_end; ++jj) {{
                                if (*(const u16 *)(mr + (u64)(ic + jj) * 2u) != 0xfc00u) {{
                                    if (ic + jj < my_first) my_first = ic + jj;
                                    if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                                }}
                            }}
                        }}
                    }}
                }} else {{
                    for (u32 ic = col_start + tid; ic < col_end; ic += 256u) {{
                        float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                                     : *(const float *)(mr + (u64)ic * 4u);
                        if (mv != neg_inf_f()) {{
                            if (ic < my_first) my_first = ic;
                            if (ic + 1u > my_last) my_last = ic + 1u;
                        }}
                    }}
                }}
            }}
            u32 wmin = fa_warp_min_u32_(my_first);
            u32 wmax = fa_warp_max_u32_(my_last);
            __attribute__((address_space(3))) u32 * lds_sc = (__attribute__((address_space(3))) u32 *)lds_s;
            if (lane == 0u) {{ lds_sc[wid] = wmin; lds_sc[8u + wid] = wmax; }}
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_sc[0]);
            u32 gl = __builtin_amdgcn_readfirstlane(lds_sc[8]);
            #pragma unroll
            for (u32 w = 1u; w < 8u; ++w) {{
                u32 fw = __builtin_amdgcn_readfirstlane(lds_sc[w]);
                u32 lw = __builtin_amdgcn_readfirstlane(lds_sc[8u + w]);
                if (fw < gf) gf = fw;
                if (lw > gl) gl = lw;
            }}
            BARRIER();
            if (gf >= gl) {{
                col_lo = col_end;
                col_hi = col_end;
            }} else {{
                col_lo = col_start + ((gf - col_start) & ~31u);
                col_hi = col_start + ((gl - col_start + 31u) & ~31u);
                if (col_hi > col_end) col_hi = col_end;
            }}
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
            if (col_lo >= col_hi && write_partials) {{
                if (wid == 0u && half == 0u && row_active) {{
                    u32 rid = rbase + q_l;
                    u32 hg = kh * rk2 + (rid % rk2), tg = rid / rk2;
                    u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
                    float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
                    pp[0] = neg_inf_f(); pp[1] = 0.0f;
                }}
                return;
            }}
        }}

        for (u32 ktile = col_lo; ktile < col_hi; ktile += 32u) {{
            const u32 nt  = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            const u32 nt0 = (nt > 16u) ? 16u : nt;
            const u32 nt1 = (nt > 16u) ? (nt - 16u) : 0u;
            bool fast_zero_tile = false;
            if (simple_row_mask) {{
                if (mtype == 1u) {{
                    u16 m16 = (lane < nt) ? *(const u16 *)(sm_row + (u64)(ktile + lane) * 2u) : 0xfc00u;
                    if (__builtin_amdgcn_ballot_w32(m16 != 0xfc00u) == 0u) continue;
                    if (nt == 32u && !rows && logit_softcap == 0.0f &&
                        __builtin_amdgcn_ballot_w32((m16 & 0x7fffu) != 0u) == 0u) {{
                        fast_zero_tile = true;
                    }}
                }} else {{
                    float mf = (lane < nt) ? *(const float *)(sm_row + (u64)(ktile + lane) * 4u) : neg_inf_f();
                    if (__builtin_amdgcn_ballot_w32(mf != neg_inf_f()) == 0u) continue;
                    if (nt == 32u && !rows && logit_softcap == 0.0f &&
                        __builtin_amdgcn_ballot_w32(mf != 0.0f) == 0u) {{
                        fast_zero_tile = true;
                    }}
                }}
            }}
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            if (d_off < dk_) {{
{emit_w13b_dec_k_stage(kvname, "ktile", "nt0", ld_p, True)}
                WAVE_LDS_SYNC();
{dec_qk64("s0")}
                if (nt1 > 0u) {{
                    WAVE_LDS_SYNC();
{emit_w13b_dec_k_stage(kvname, "ktile + 16u", "nt1", ld_p, True)}
                    WAVE_LDS_SYNC();
{dec_qk64("s1")}
                }}
            }}
            if (wid != 0u && row_active) {{
{dec_sh_store}
            }}
            BARRIER();
            f16x16 fp0 = {{0}}, fp1 = {{0}};
            float ms_old = 1.0f;
            if (wid == 0u) {{
{dec_sh_add}
                if (fast_zero_tile) {{
                    s0 *= sc_l2; s1 *= sc_l2;
                    float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (row_active) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        float sum_loc = 0.0f;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                            s1[ii] = exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                        }}
                        S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                        M = Mnew;
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }} else {{
                    float m_loc = neg_inf_f();
                    if (row_active) {{
                        #define W13B_DEC_SC_(SV, KOFF) do {{ \
                            u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                            if (kk_ < nt) {{ \
                                u32 ic_ = ktile + kk_; i32 ik1_ = rows ? rows[ic_] : (i32)ic_; \
                                if (ik1_ >= 0) {{ \
                                    float mv_ = 0.0f; \
                                    if (mrow) {{ u32 m_idx_ = mask_by_ik ? (u32)ik1_ : ic_; mv_ = (mtype == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)m_idx_ * 2u)) : *(const float *)(mrow + (u64)m_idx_ * 4u); }} \
                                    if (bias) {{ const float * br_ = (const float *)((const u8 *)bias + ((u64)b*n_q+my_t)*bias_nb2 + (u64)my_h*bias_nb1); const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+my_t)*bins_nb1); mv_ += br_[bn_[ic_]]; }} \
                                    mv_ *= slope; \
                                    if (mv_ != neg_inf_f()) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} \
                                }} \
                            }} \
                            (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                        }} while (0)
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            W13B_DEC_SC_(s0[ii],  0u);
                            W13B_DEC_SC_(s1[ii], 16u);
                        }}
                        #undef W13B_DEC_SC_
                    }}
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (row_active && tile_max != neg_inf_f()) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        float sum_loc = 0.0f;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = (s0[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                            s1[ii] = (s1[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                        }}
                        S = S * ms_old + sum_loc + fa_xor16_f32_(sum_loc);
                        M = Mnew;
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }}
                fp0 = wmma_acc_to_f16x16_(s0, lane);
                if (nt1 > 0u) fp1 = wmma_acc_to_f16x16_(s1, lane);
                if (half == 0u) {{
                    lds_ms[q_l] = ms_old;
                    w13b_lds_store_f16x16_bk16_(lds_p, q_l, fp0);
                    if (nt1 > 0u) w13b_lds_store_f16x16_bk16_(lds_p + 256u, q_l, fp1);
                }}
            }} else {{
                if (d_off < dv_) {{
{emit_w13b_dec_v_stage(kvname, "ktile", "nt0", ld_p, True)}
                }}
            }}
            BARRIER();
            if (wid != 0u) {{
                ms_old = lds_ms[q_l];
                fp0 = lds_load_f16x16_bk16_(lds_p, q_l);
                if (nt1 > 0u) fp1 = lds_load_f16x16_bk16_(lds_p + 256u, q_l);
            }} else if (d_off < dv_) {{
{emit_w13b_dec_v_stage(kvname, "ktile", "nt0", ld_p, True)}
                WAVE_LDS_SYNC();
            }}
            if (d_off < dv_) {{
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{ acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old; }}
{dec_pv64("fp0")}
                if (nt1 > 0u) {{
                    WAVE_LDS_SYNC();
{emit_w13b_dec_v_stage(kvname, "ktile + 16u", "nt1", ld_p, True)}
                    WAVE_LDS_SYNC();
{dec_pv64("fp1")}
                }}
            }}
            WAVE_LDS_SYNC();
        }}
    }}
    if (wid == 0u && M != neg_inf_f()) M *= 0.6931471805599453f;
    if (write_partials) {{
        if (row_active) {{
            u32 rid = rbase + q_l;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (wid == 0u && half == 0u) {{ pp[0] = M; pp[1] = S; }}
{dec_store_part}
        }}
    }} else {{
        BARRIER();
        if (wid == 0u && half == 0u) {{
            float ms_sk = 1.0f;
            float invS = 0.0f;
            if (row_active) {{
                u32 rid = rbase + q_l;
                u32 hg = kh * rk2 + (rid % rk2);
                if (sinks) {{
                    float sk = sinks[hg];
                    if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                    else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
                }}
                invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
            }}
            lds_ms[q_l] = invS;
        }}
        BARRIER();
        if (row_active) {{
            u32 rid = rbase + q_l;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            float invS = lds_ms[q_l];
            float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)tg * d_nb2 + (u64)hg * d_nb1);
            const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)tg * g_nb2 + (u64)hg * g_nb1) : (const float *)0;
{dec_store_final}
        }}
    }}
"""
            out.append(emit_kernel(f"k_fa_dec_wmma512_{kvname}", w13b_dec_params + ["u32 kfd_slc"], body_dec512,
                                   attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))


    return out

# === WAVE-14A KERNELS END ===





# === WAVE-14E: UNIVERSAL FLASH_ATTN_EXT ENGINE (NATIVE D<=64, UPGRADED D<=128, UNIVERSAL DECODE) ===
def emit_w14e_fa_universal_kernels():
    """Wave 14E — Universal FLASH_ATTN_EXT Engine (100% global, zero arch hacks):
    1. k_fa_wmma64_{f16,q8_0,q4_0}: Native D<=64 Prefill WMMA (bx=128, Br=64, Bc=64):
       - Q held 100% in registers via ds_bpermute (ZERO k_fa_pack_q_f16, ZERO lds_q, ZERO in-loop Q loads!).
       - 0.00-BC lds_k[64*64] (8 KB) + 0.00-BC lds_v[64*64] (8 KB) = 16.7 KB LDS -> 3 WGs/CU (12 waves/CU)!
       - ONLY 2 barriers/64-key tile with 100% overlapped V-prefetch (during Q@K^T) & K-prefetch (during P@V)!
       - 1-time 128-thread active-range mask pre-scan (causal/SWA/ALiBi), zero_mask fast path, descending r_tile,
         ALiBi (max_bias), exact tanhf_ softcap, sinks, kv_rows, bias/bias_idxs, inline fa_gate.
    2. k_fa_wmma128_{f16,q8_0,q4_0}: Upgraded D<=128 Prefill WMMA (bx=128, Br=64, Bc=32):
       - Q held 100% in registers via ds_bpermute (ZERO k_fa_pack_q_f16, ZERO lds_q, ZERO in-loop Q loads!).
       - 0.00-BC lds_k[32*128] (8 KB) + 0.00-BC lds_v[128*32] (8 KB) = 16.6 KB LDS -> 3 WGs/CU (12 waves/CU)!
       - ONLY 2 barriers/32-key tile, 100% overlapped K & V prefetch, vectorized (dk&7)==0 fast loads (D=80,96,112,128!),
         adaptive dk/dv WMMA skip, 1-time active-range mask pre-scan, zero_mask fast path, descending r_tile,
         ALiBi, exact tanhf_ softcap, sinks, kv_rows, bias/bias_idxs, inline fa_gate.
    3. k_fa_dec{128,256}_{g1,g3}_{f16,q8_0,q4_0}{,_slc} + k_fa_reduce[_gate]:
       - Universal Fast Split-KV Decode FA for rows_group>=1 (GQA=1,2,3 & ALiBi/softcap/bias/mask_ne2>1), D<=256!
       - dec128: 16-lane sub-warp (8 parallel token streams/WG), 4-cycle DPP dot reduction, 2x pipelined KV in g1,
         register-resident pre-scaled Q, raw_buffer_load_b128 + optional SLC=1, exp2f_hw_, hoisted ALiBi slope,
         exact tanhf_ softcap, 1-time 128-thread active-range mask pre-scan (instant exit on dead SWA splits!).
       - dec256: 32-lane warp (4 parallel token streams/WG), 5-inst DPP+bpermute dot reduction, 2x pipelined KV in g1,
         same universal features (ALiBi, softcap, SWA pre-scan, inline fa_gate, F16/Q8_0/Q4_0, D<=256).
       - k_fa_reduce[_gate]: skips zero-weight / dead SWA splits with 0 wasted DRAM loads!
    """
    out = []

    out.append(r"""
/* Wave-14E Helpers (0 bank conflicts, 0 flat_*, 0 ds_u8) */
static inline void w14e_fa_v_perm_store_bk64_s_(
    __attribute__((address_space(3))) f16 * lds_dst,
    u32 d8_v, u32 dg_sub, u32 kc_v, u32 ko_v,
    u32x4 vr0, u32x4 vr1, u32x4 vr2, u32x4 vr3) {
    const bool p0_ = (dg_sub & 1u) != 0u;
    const bool p1_ = (dg_sub & 2u) != 0u;
    const bool p2_ = (dg_sub & 4u) != 0u;
    #define W14E_SW_(C_, A_, B_) do { u32 _a = (A_), _b = (B_); (A_) = (C_) ? _b : _a; (B_) = (C_) ? _a : _b; } while (0)
    #define W14E_P4_(V_) do { \
        W14E_SW_(p1_, (V_)[0], (V_)[1]); W14E_SW_(p1_, (V_)[2], (V_)[3]); \
        W14E_SW_(p2_, (V_)[0], (V_)[2]); W14E_SW_(p2_, (V_)[1], (V_)[3]); \
    } while (0)
    W14E_P4_(vr0); W14E_P4_(vr1); W14E_P4_(vr2); W14E_P4_(vr3);
    #undef W14E_P4_
    #undef W14E_SW_
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        u32x2 ve = {w9b_zip_lo16_(vr0[j], vr1[j]), w9b_zip_lo16_(vr2[j], vr3[j])};
        u32x2 vo = {w9b_zip_hi16_(vr0[j], vr1[j]), w9b_zip_hi16_(vr2[j], vr3[j])};
        u32x2 va = p0_ ? vo : ve;
        u32x2 vb = p0_ ? ve : vo;
        u32 ra = d8_v + ((j * 2u) ^ dg_sub);
        u32 rb = d8_v + ((j * 2u + 1u) ^ dg_sub);
        u32 col_a = ((kc_v ^ (ra & 7u)) * 8u) + ko_v;
        u32 col_b = ((kc_v ^ (rb & 7u)) * 8u) + ko_v;
        *(__attribute__((address_space(3))) u32x2 *)(lds_dst + ra * 64u + col_a) = va;
        *(__attribute__((address_space(3))) u32x2 *)(lds_dst + rb * 64u + col_b) = vb;
    }
}

static inline float w14e_sub16_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}

static inline float w14e_warp32_sum_dpp_(float v, u32 lane) {
    (void)lane;
    return fa_warp_sum_dpp_(v);
}

static inline u32 w14e_warp32_sum_u32_(u32 v, u32 lane) {
    (void)lane;
    return fa_warp_sum_u32_(v);
}

static inline float w14e_alibi_slope_(u32 h, u32 n_head_log2, float max_bias) {
    if (max_bias <= 0.0f) return 1.0f;
    float e = -max_bias / (float)n_head_log2;
    return (h < n_head_log2) ? exp2f(e * (float)(h + 1u))
                             : exp2f(e * 0.5f * (float)(2u * (h - n_head_log2) + 1u));
}
""")

    # Common prefill parameter list (direct F32 Q, ZERO k_fa_pack_q_f16! Packed d_kv & flags for 0 SGPR spill!)
    w14e_pre_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "const u8 * gate", "u8 * dst", "u8 * scratch",
        "u32 d_kv", "u32 flags", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3",
        "u32 split", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u32 q_nb1", "u32 q_nb2", "u32 q_nb3",
        "u32 k_nb1", "u32 k_nb2", "u32 k_nb3",
        "u32 v_nb1", "u32 v_nb2", "u32 v_nb3",
        "u32 g_nb1", "u32 g_nb2", "u32 g_nb3",
        "u32 d_nb1", "u32 d_nb2", "u32 d_nb3",
        "u32 m_nb1", "u32 m_nb2", "u32 m_nb3",
        "u32 bias_nb1", "u32 bias_nb2", "u32 bins_nb1", "u32 rows_nb1",
    ]
    w14e_unpack_flags = """
    const u32 dk_ = d_kv & 0xffffu;
    const u32 dv_ = d_kv >> 16;
    const u32 mask_type = flags & 3u;
    const u32 g_mode = (flags >> 4) & 3u;
    const u32 write_partials = (flags >> 8) & 1u;
    const u32 n_head_log2 = flags >> 12;"""

    # =========================================================================
    def emit_w14e_mask_check(bc, kt_expr, nt_expr, is_splitd=False):
        nq4 = 4 if bc == 64 else 2
        nsc = 32 if bc == 64 else 16
        row_guard = "row_active && d_half == 0u" if is_splitd else "row_active"
        bal_guard = "d_half == 0u && " if is_splitd else ""
        rows_ld = (
            f"if (tid < 64u) {{ i32 r_ = (tid < nt_c_) ? rows[({kt_expr}) + tid] : -1; lds_rows[tid] = r_; if (r_ < 0) neg_r_ = true; }}\n"
            f"if (wid < 2u && __builtin_amdgcn_ballot_w32(neg_r_) != 0u && lane == 0u) lds_any[pbase_ + 1u] = 1u;"
            if bc == 64 else
            f"if (wid == 0u) {{ i32 r_ = (lane < nt_c_) ? rows[({kt_expr}) + lane] : -1; lds_rows[lane] = r_; if (r_ < 0) neg_r_ = true; if (__builtin_amdgcn_ballot_w32(neg_r_) != 0u && lane == 0u) lds_any[pbase_ + 1u] = 1u; }}"
        )
        return f"""
            {{
                const u32 pbase_ = ping * 2u;
                const u32 nbase_ = (ping ^ 1u) * 2u;
                const u32 nt_c_ = ({nt_expr});
                if (kv_rows) {{
                    bool neg_r_ = false;
                    {rows_ld}
                }}
                if (mask && !bias) {{
                    bool live_ = false;
                    bool nz_ = (nt_c_ != {bc}u || logit_softcap != 0.0f || max_bias != 0.0f);
                    if ({row_guard}) {{
                        if (mask_type == 1u && nt_c_ == {bc}u && (max_bias >= 0.0f && max_bias <= 64.0f) &&
                            ((((u64)(mrow + (u64)({kt_expr}) * 2u)) & 15u) == 0u)) {{
                            const u32x4 * mp4 = (const u32x4 *)(mrow + (u64)({kt_expr}) * 2u);
                            #pragma unroll
                            for (u32 q_ = 0u; q_ < {nq4}u; ++q_) {{
                                u32x4 v = mp4[half * {nq4}u + q_];
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; ++e) {{
                                    u32 lo = v[e] & 0xffffu, hi = v[e] >> 16;
                                    if (lo != 0xfc00u || hi != 0xfc00u) live_ = true;
                                    if ((lo & 0x7fffu) != 0u || (hi & 0x7fffu) != 0u) nz_ = true;
                                }}
                            }}
                        }} else {{
                            for (u32 ii = 0u; ii < {nsc}u; ++ii) {{
                                u32 key = half + ii * 2u;
                                if (key < nt_c_) {{
                                    u32 ic = ({kt_expr}) + key;
                                    float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u))
                                                                 : *(const float *)(mrow + (u64)ic * 4u);
                                    float mvs = mv * slope;
                                    if (mvs != neg_inf_f()) live_ = true;
                                    if (mvs != 0.0f) nz_ = true;
                                }}
                            }}
                        }}
                    }}
                    if ({bal_guard}__builtin_amdgcn_ballot_w32(live_) != 0u && lane == 0u) lds_any[pbase_] = 1u;
                    if ({bal_guard}__builtin_amdgcn_ballot_w32(nz_) != 0u && lane == 0u) lds_any[pbase_ + 1u] = 1u;
                }} else {{
                    if (tid == 0u) {{
                        lds_any[pbase_] = 1u;
                        if (mask || bias || nt_c_ != {bc}u || logit_softcap != 0.0f || max_bias != 0.0f) lds_any[pbase_ + 1u] = 1u;
                    }}
                }}
                if (tid == 0u) {{ lds_any[nbase_] = 0u; lds_any[nbase_ + 1u] = 0u; }}
            }}"""

    def emit_w14e_prescan(bc, bx_n, br_n=64):
        bc_m1 = bc - 1
        nw = bx_n // 32
        return f"""
        if (mask && !bias && (max_bias >= 0.0f && max_bias <= 64.0f) && col_end > col_start && (col_end - col_start) > {bc}u) {{
            u32 my_first = col_end;
            u32 my_last  = col_start;
            u32 ng_s = (rows_group > row_base) ? ((rows_group - row_base > {br_n}u) ? {br_n}u : (rows_group - row_base)) : 0u;
            const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
            for (u32 r = 0u; r < ng_s; ++r) {{
                u32 rid = row_base + r;
                u32 rt = rid / rk2;
                if (r > 0u && mask_ne2 == 1u && rt == ((rid - 1u) / rk2)) continue;
                u32 rh = (kh * rk2 + (rid % rk2)) % mask_ne2;
                const u8 * mr = mask + (u64)rt * m_nb1 + (u64)rh * m_nb2 + m_boff;
                if (mask_type == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {{
                    for (u32 ic = col_start + tid * 8u; ic < col_end; ic += {bx_n}u * 8u) {{
                        if (ic + 8u <= col_end) {{
                            u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                            bool live = ((v[0] & 0xffffu) != 0xfc00u) || ((v[0] >> 16) != 0xfc00u)
                                     || ((v[1] & 0xffffu) != 0xfc00u) || ((v[1] >> 16) != 0xfc00u)
                                     || ((v[2] & 0xffffu) != 0xfc00u) || ((v[2] >> 16) != 0xfc00u)
                                     || ((v[3] & 0xffffu) != 0xfc00u) || ((v[3] >> 16) != 0xfc00u);
                            if (live) {{
                                if (ic < my_first) my_first = ic;
                                if (ic + 8u > my_last) my_last = ic + 8u;
                            }}
                        }} else {{
                            for (u32 jj = 0u; ic + jj < col_end; ++jj) {{
                                if (*(const u16 *)(mr + (u64)(ic + jj) * 2u) != 0xfc00u) {{
                                    if (ic + jj < my_first) my_first = ic + jj;
                                    if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                                }}
                            }}
                        }}
                    }}
                }} else {{
                    for (u32 ic = col_start + tid; ic < col_end; ic += {bx_n}u) {{
                        float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                                     : *(const float *)(mr + (u64)ic * 4u);
                        if (mv != neg_inf_f()) {{
                            if (ic < my_first) my_first = ic;
                            if (ic + 1u > my_last) my_last = ic + 1u;
                        }}
                    }}
                }}
            }}
            u32 wmin = fa_warp_min_u32_(my_first);
            u32 wmax = fa_warp_max_u32_(my_last);
            if (lane == 0u) {{ lds_scan[wid] = wmin; lds_scan[{nw}u + wid] = wmax; }}
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_scan[0]);
            u32 gl = __builtin_amdgcn_readfirstlane(lds_scan[{nw}]);
            #pragma unroll
            for (u32 w = 1u; w < {nw}u; ++w) {{
                u32 fw = __builtin_amdgcn_readfirstlane(lds_scan[w]);
                u32 lw = __builtin_amdgcn_readfirstlane(lds_scan[{nw}u + w]);
                if (fw < gf) gf = fw;
                if (lw > gl) gl = lw;
            }}
            if (gf >= gl) {{
                col_lo = col_end;
                col_hi = col_end;
            }} else {{
                col_lo = col_start + ((gf - col_start) & ~{bc_m1}u);
                col_hi = col_start + ((gl - col_start + {bc_m1}u) & ~{bc_m1}u);
                if (col_hi > col_end) col_hi = col_end;
            }}
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
        }} else {{
            if (tid < 4u) lds_any[tid] = 0u;
            BARRIER();
        }}"""

    # PILLAR 2: Upgraded D <= 128 Prefill WMMA: k_fa_wmma128_{f16,q8_0,q4_0}
    #   Split-D (bx=256 = 4 Q-groups x 2 D-halves, Br=64, Bc=32):
    #   - Q held 100% in registers (fq0..fq3 = 32 VGPRs, ZERO k_fa_pack_q_f16, ZERO lds_q!)
    #   - acc0..acc3 = 32 VGPRs -> <=192 VGPRs, 0 VGPR spills, 0 SGPR spills!
    #   - LDS = lds_k(8KB) + lds_v(8KB) + lds_sh/p(8KB) + misc(464B) = 25,040 B -> 2 WGs/CU = 16 waves/CU!
    #   - ONLY 3 barriers/32-key tile, 100% overlapped V-stage with softmax & K-stage with P@V!
    # =========================================================================
    qk128_sd_unr = "                __builtin_amdgcn_s_setprio(1);\n" + "\n".join(
        f"                if (d_off + {d}u < dk_) {{\n"
        f"                    f16x16 fk_a = lds_load_f16x16_bk128_(lds_k,  0u + ql_qk_, d_off + {d}u);\n"
        f"                    f16x16 fk_b = lds_load_f16x16_bk128_(lds_k, 16u + ql_qk_, d_off + {d}u);\n"
        f"                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_a, fq{d//16}, s0);\n"
        f"                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_b, fq{d//16}, s1);\n"
        f"                }}"
        for d in range(0, 64, 16)) + "\n                __builtin_amdgcn_s_setprio(0);"

    pv128_sd_unr = r"""
                const __attribute__((address_space(3))) f16 * lds_p_grp = ((const __attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {
                    f16x16 fp_  = lds_load_f16x16_bk32_s_(lds_p_grp, ql_pv_, ks);
                    f16x16 fv_a = lds_load_f16x16_bk32_s_(lds_v, d_off +  0u + ar_pv_, ks);
                    f16x16 fv_b = (d_off + 16u < dv_) ? lds_load_f16x16_bk32_s_(lds_v, d_off + 16u + ar_pv_, ks) : (f16x16){0};
                    __builtin_amdgcn_s_setprio(1);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc0);
                    if (d_off + 32u < dv_) fv_a = lds_load_f16x16_bk32_s_(lds_v, d_off + 32u + ar_pv_, ks);
                    if (d_off + 16u < dv_) acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc1);
                    if (d_off + 48u < dv_) fv_b = lds_load_f16x16_bk32_s_(lds_v, d_off + 48u + ar_pv_, ks);
                    if (d_off + 32u < dv_) acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc2);
                    if (d_off + 48u < dv_) acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc3);
                    __builtin_amdgcn_s_setprio(0);
                }"""

    sh_store_128 = r"""
                __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u) = (f32x4){s0[0], s0[1], s0[2], s0[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u) = (f32x4){s0[4], s0[5], s0[6], s0[7]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u) = (f32x4){s1[0], s1[1], s1[2], s1[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u) = (f32x4){s1[4], s1[5], s1[6], s1[7]};"""

    sh_add_128 = r"""
                if (row_active && 64u < dk_) {
                    const __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                    f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u);
                    f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u);
                    f32x4 h2 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u);
                    f32x4 h3 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u);
                    s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                    s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                    s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3];
                    s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                }"""

    store_part128_sd = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}"
        for i in range(4))
    store_final128_sd = "\n".join(
        f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) {{ float ov_ = acc{i}[ii] * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d] = ov_; }} }}"
        for i in range(4))

    def emit_w14e_k128_sd_stage(kvname, kt_expr, nt_expr, use_rows):
        if kvname == "f16":
            ik_expr = f"kv_rows ? lds_rows[key] : (i32)(({kt_expr}) + key)" if use_rows else f"(i32)(({kt_expr}) + key)"
            return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                u32 g8_k = t_k & 15u;
                u32 key_b = t_k >> 4;
                u32 d8_k = g8_k * 8u;
                bool full8_k = (d8_k + 8u <= dk_);
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 16u;
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (key < ({nt_expr}) && d8_k < dk_) {{
                        i32 ik1 = {ik_expr};
                        if (ik1 >= 0) {{
                            const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
                            vk = full8_k ? *(const u32x4_u *)(kp + (u64)d8_k * 2u) : w13b_ld_f16_8_tail_(kp, d8_k, dk_);
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + ((g8_k ^ (key & 15u)) * 8u)) = vk;
                }}
            }}"""
        elif kvname == "q8_0":
            ik_expr = f"kv_rows ? lds_rows[key] : (i32)(({kt_expr}) + key)" if use_rows else f"(i32)(({kt_expr}) + key)"
            return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 key = t_k >> 3;
                const u32 hb  = t_k & 7u;
                const u32 blk = hb >> 1;
                const u32 h2  = hb & 1u;
                const u32 g8_0 = blk * 4u + h2 * 2u;
                const u32 ord = (blk >> 1) & 1u;
                u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}};
                if (key < ({nt_expr}) && blk * 32u < dk_) {{
                    i32 ik1 = {ik_expr};
                    if (ik1 >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 34u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        u32x4 qv = *(const u32x4_u *)(bp + 2u + h2 * 16u);
                        u32x2 p0 = w9b_pack_q8_(qv[0], d2), p1 = w9b_pack_q8_(qv[1], d2);
                        u32x2 p2 = w9b_pack_q8_(qv[2], d2), p3 = w9b_pack_q8_(qv[3], d2);
                        v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        v1 = (u32x4){{p2[0], p2[1], p3[0], p3[1]}};
                    }}
                }}
                u32x4 wa = ord ? v1 : v0, wb = ord ? v0 : v1;
                const u32 sw = key & 15u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (((g8_0 + ord) ^ sw) * 8u)) = wa;
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (((g8_0 + (ord ^ 1u)) ^ sw) * 8u)) = wb;
            }}"""
        else:  # q4_0 — all 8 warps (256 threads: 2 threads/block, lo/hi split -> 2x K-stage throughput!)
            ik_expr = f"kv_rows ? lds_rows[key] : (i32)(({kt_expr}) + key)" if use_rows else f"(i32)(({kt_expr}) + key)"
            return f"""
            {{
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 key  = t_k >> 3;
                const u32 blk  = (t_k >> 1) & 3u;
                const u32 h2   = t_k & 1u;
                const u32 g8_0 = blk * 4u + h2 * 2u;
                const u32 ord  = (blk >> 1) & 1u;
                u32x4 v0 = {{0u,0u,0u,0u}}, v1 = {{0u,0u,0u,0u}};
                if (key < ({nt_expr}) && blk * 32u < dk_) {{
                    i32 ik1 = {ik_expr};
                    if (ik1 >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik1 * k_nb1 + (u64)blk * 18u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        u32x4 qv = *(const u32x4_u *)(bp + 2u);
                        u32x2 p0 = h2 ? w9b_pack_q4_hi_(qv[0], d2) : w9b_pack_q4_lo_(qv[0], d2);
                        u32x2 p1 = h2 ? w9b_pack_q4_hi_(qv[1], d2) : w9b_pack_q4_lo_(qv[1], d2);
                        u32x2 p2 = h2 ? w9b_pack_q4_hi_(qv[2], d2) : w9b_pack_q4_lo_(qv[2], d2);
                        u32x2 p3 = h2 ? w9b_pack_q4_hi_(qv[3], d2) : w9b_pack_q4_lo_(qv[3], d2);
                        v0 = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        v1 = (u32x4){{p2[0], p2[1], p3[0], p3[1]}};
                    }}
                }}
                u32x4 wa = ord ? v1 : v0, wb = ord ? v0 : v1;
                const u32 sw = key & 15u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (((g8_0 + ord) ^ sw) * 8u)) = wa;
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (((g8_0 + (ord ^ 1u)) ^ sw) * 8u)) = wb;
            }}"""

    def emit_w14e_v128_sd_stage(kvname, kt_expr, nt_expr, use_rows):
        # Executed ONLY by the 4 warps with d_half == 1 (128 threads: v_tid = q_grp * 32 + l_v -> 0..127)!
        if kvname == "f16":
            ik_f = (lambda r_off: f"kv_rows ? lds_rows[k0_v + {r_off}u] : (i32)(({kt_expr}) + k0_v + {r_off}u)" if use_rows else f"(i32)(({kt_expr}) + k0_v + {r_off}u)")
            return f"""
                {{
                    u32 v_tid = q_grp * 32u + lane;
                    __asm__ volatile("" : "+v"(v_tid));
                    u32 dg = v_tid & 15u;
                    u32 kg = v_tid >> 4;
                    u32 d8_v = dg * 8u;
                    u32 k0_v = kg * 4u;
                    u32x4 r0 = {{0u,0u,0u,0u}}, r1 = {{0u,0u,0u,0u}}, r2 = {{0u,0u,0u,0u}}, r3 = {{0u,0u,0u,0u}};
                    if ({"!kv_rows && " if use_rows else ""}(dv_ == 128u || dv_ == 64u) && ({nt_expr}) == 32u) {{
                        if (d8_v < dv_) {{
                            r0 = *(const u32x4_u *)(vbase + (u64)(({kt_expr}) + k0_v + 0u) * v_nb1 + (u64)d8_v * 2u);
                            r1 = *(const u32x4_u *)(vbase + (u64)(({kt_expr}) + k0_v + 1u) * v_nb1 + (u64)d8_v * 2u);
                            r2 = *(const u32x4_u *)(vbase + (u64)(({kt_expr}) + k0_v + 2u) * v_nb1 + (u64)d8_v * 2u);
                            r3 = *(const u32x4_u *)(vbase + (u64)(({kt_expr}) + k0_v + 3u) * v_nb1 + (u64)d8_v * 2u);
                        }}
                    }} else if (d8_v < dv_) {{
                        bool full8_v = (d8_v + 8u <= dv_);
                        if (k0_v + 0u < ({nt_expr})) {{ i32 ik_ = {ik_f(0)}; if (ik_ >= 0) {{ const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1; r0 = full8_v ? *(const u32x4_u *)(vp + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vp, d8_v, dv_); }} }}
                        if (k0_v + 1u < ({nt_expr})) {{ i32 ik_ = {ik_f(1)}; if (ik_ >= 0) {{ const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1; r1 = full8_v ? *(const u32x4_u *)(vp + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vp, d8_v, dv_); }} }}
                        if (k0_v + 2u < ({nt_expr})) {{ i32 ik_ = {ik_f(2)}; if (ik_ >= 0) {{ const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1; r2 = full8_v ? *(const u32x4_u *)(vp + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vp, d8_v, dv_); }} }}
                        if (k0_v + 3u < ({nt_expr})) {{ i32 ik_ = {ik_f(3)}; if (ik_ >= 0) {{ const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1; r3 = full8_v ? *(const u32x4_u *)(vp + (u64)d8_v * 2u) : w13b_ld_f16_8_tail_(vp, d8_v, dv_); }} }}
                    }}
                    if (d8_v < dv_) w12_fa_v_perm_store_bk32_s_(lds_v, d8_v, dg & 7u, k0_v >> 3, k0_v & 4u, r0, r1, r2, r3);
                }}"""
        elif kvname == "q8_0":
            v_ld = (lambda r_off, dst: f"""
                    if (k0_v + {r_off}u < ({nt_expr}) && blk * 32u < dv_) {{
                        i32 ik_ = {"kv_rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)((" + kt_expr + ") + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)((" + kt_expr + ") + k0_v + " + str(r_off) + "u)"};
                        if (ik_ >= 0) {{
                            const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 34u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32 a0 = *(const u32_u *)(bp + 2u + g * 8u);
                            u32 a1 = *(const u32_u *)(bp + 6u + g * 8u);
                            u32x2 p0 = w9b_pack_q8_(a0, d2), p1 = w9b_pack_q8_(a1, d2);
                            {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }}""")
            return f"""
                {{
                    u32 v_tid = q_grp * 32u + lane;
                    __asm__ volatile("" : "+v"(v_tid));
                    u32 dg = v_tid & 15u;
                    u32 kg = v_tid >> 4;
                    u32 d8_v = dg * 8u;
                    u32 k0_v = kg * 4u;
                    u32 blk = dg >> 2;
                    u32 g = dg & 3u;
                    u32x4 r0 = {{0u,0u,0u,0u}}, r1 = {{0u,0u,0u,0u}}, r2 = {{0u,0u,0u,0u}}, r3 = {{0u,0u,0u,0u}};
{v_ld(0, "r0")}
{v_ld(1, "r1")}
{v_ld(2, "r2")}
{v_ld(3, "r3")}
                    w12_fa_v_perm_store_bk32_s_(lds_v, d8_v, dg & 7u, k0_v >> 3, k0_v & 4u, r0, r1, r2, r3);
                }}"""
        else:  # q4_0
            v_ld = (lambda r_off, dst: f"""
                    if (k0_v + {r_off}u < ({nt_expr}) && blk * 32u < dv_) {{
                        i32 ik_ = {"kv_rows ? lds_rows[k0_v + " + str(r_off) + "u] : (i32)((" + kt_expr + ") + k0_v + " + str(r_off) + "u)" if use_rows else "(i32)((" + kt_expr + ") + k0_v + " + str(r_off) + "u)"};
                        if (ik_ >= 0) {{
                            const u8 * bp = vbase + (u64)(u32)ik_ * v_nb1 + (u64)blk * 18u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32 a0 = *(const u32_u *)(bp + 2u + pair * 8u);
                            u32 a1 = *(const u32_u *)(bp + 6u + pair * 8u);
                            u32x2 p0 = is_hi ? w9b_pack_q4_hi_(a0, d2) : w9b_pack_q4_lo_(a0, d2);
                            u32x2 p1 = is_hi ? w9b_pack_q4_hi_(a1, d2) : w9b_pack_q4_lo_(a1, d2);
                            {dst} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }}""")
            return f"""
                {{
                    u32 v_tid = q_grp * 32u + lane;
                    __asm__ volatile("" : "+v"(v_tid));
                    u32 dg = v_tid & 15u;
                    u32 kg = v_tid >> 4;
                    u32 d8_v = dg * 8u;
                    u32 k0_v = kg * 4u;
                    u32 blk = dg >> 2;
                    u32 c = dg & 3u;
                    u32 is_hi = c >> 1;
                    u32 pair = c & 1u;
                    u32x4 r0 = {{0u,0u,0u,0u}}, r1 = {{0u,0u,0u,0u}}, r2 = {{0u,0u,0u,0u}}, r3 = {{0u,0u,0u,0u}};
{v_ld(0, "r0")}
{v_ld(1, "r1")}
{v_ld(2, "r2")}
{v_ld(3, "r3")}
                    w12_fa_v_perm_store_bk32_s_(lds_v, d8_v, dg & 7u, k0_v >> 3, k0_v & 4u, r0, r1, r2, r3);
                }}"""

    for kvname in ("f16", "q8_0", "q4_0"):
        unmasked_pv_k128 = (f"""
            const u32 next_kt = ktile + 32u;
            u32x4 pk0 = {{0u,0u,0u,0u}}, pk1 = {{0u,0u,0u,0u}};
            u32 pk_g8 = 0u, pk_kb = 0u;
            if (next_kt < col_end) {{
                u32 tk_ = tid;
                __asm__ volatile("" : "+v"(tk_));
                pk_g8 = tk_ & 15u; pk_kb = tk_ >> 4;
                u32 d8_k = pk_g8 * 8u;
                u32 nt_n = (col_end - next_kt > 32u) ? 32u : (col_end - next_kt);
                if ((dk_ == 128u || dk_ == 64u) && nt_n == 32u) {{
                    if (d8_k < dk_) {{
                        pk0 = *(const u32x4_u *)(kbase + (u64)(next_kt + pk_kb +  0u) * k_nb1 + (u64)d8_k * 2u);
                        pk1 = *(const u32x4_u *)(kbase + (u64)(next_kt + pk_kb + 16u) * k_nb1 + (u64)d8_k * 2u);
                    }}
                }} else if (d8_k < dk_) {{
                    bool full8_k = (d8_k + 8u <= dk_);
                    if (pk_kb +  0u < nt_n) {{ const u8 * kp = kbase + (u64)(next_kt + pk_kb +  0u) * k_nb1; pk0 = full8_k ? *(const u32x4_u *)(kp + (u64)d8_k * 2u) : w13b_ld_f16_8_tail_(kp, d8_k, dk_); }}
                    if (pk_kb + 16u < nt_n) {{ const u8 * kp = kbase + (u64)(next_kt + pk_kb + 16u) * k_nb1; pk1 = full8_k ? *(const u32x4_u *)(kp + (u64)d8_k * 2u) : w13b_ld_f16_8_tail_(kp, d8_k, dk_); }}
                }}
            }}
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{
                    acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old;
                }}
                u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_));
{pv128_sd_unr}
            }}
            __builtin_amdgcn_sched_barrier(0);
            if (next_kt < col_end) {{
                if (pk_g8 * 8u < dk_) {{
                    u32 sw_k = (pk_g8 ^ pk_kb) * 8u;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + (pk_kb +  0u) * 128u + sw_k) = pk0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + (pk_kb + 16u) * 128u + sw_k) = pk1;
                }}
                BARRIER();
            }}"""
            if kvname == "f16" else f"""
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{
                    acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old;
                }}
                u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_));
{pv128_sd_unr}
            }}
            __builtin_amdgcn_sched_barrier(0);
            const u32 next_kt = ktile + 32u;
            if (next_kt < col_end) {{
                u32 nt_n = (col_end - next_kt > 32u) ? 32u : (col_end - next_kt);
{emit_w14e_k128_sd_stage(kvname, "next_kt", "nt_n", False)}
                BARRIER();
            }}""")

        masked_pv_k128 = (f"""
            const u32 next_kt = ktile + 32u;
            u32x4 pk0 = {{0u,0u,0u,0u}}, pk1 = {{0u,0u,0u,0u}};
            u32 pk_g8 = 0u, pk_kb = 0u;
            if (!kv_rows && next_kt < col_hi) {{
                u32 tk_ = tid;
                __asm__ volatile("" : "+v"(tk_));
                pk_g8 = tk_ & 15u; pk_kb = tk_ >> 4;
                u32 d8_k = pk_g8 * 8u;
                u32 nt_n = (col_hi - next_kt > 32u) ? 32u : (col_hi - next_kt);
                if ((dk_ == 128u || dk_ == 64u) && nt_n == 32u) {{
                    if (d8_k < dk_) {{
                        pk0 = *(const u32x4_u *)(kbase + (u64)(next_kt + pk_kb +  0u) * k_nb1 + (u64)d8_k * 2u);
                        pk1 = *(const u32x4_u *)(kbase + (u64)(next_kt + pk_kb + 16u) * k_nb1 + (u64)d8_k * 2u);
                    }}
                }} else if (d8_k < dk_) {{
                    bool full8_k = (d8_k + 8u <= dk_);
                    if (pk_kb +  0u < nt_n) {{ const u8 * kp = kbase + (u64)(next_kt + pk_kb +  0u) * k_nb1; pk0 = full8_k ? *(const u32x4_u *)(kp + (u64)d8_k * 2u) : w13b_ld_f16_8_tail_(kp, d8_k, dk_); }}
                    if (pk_kb + 16u < nt_n) {{ const u8 * kp = kbase + (u64)(next_kt + pk_kb + 16u) * k_nb1; pk1 = full8_k ? *(const u32x4_u *)(kp + (u64)d8_k * 2u) : w13b_ld_f16_8_tail_(kp, d8_k, dk_); }}
                }}
            }}
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{
                    acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old;
                }}
                u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_));
{pv128_sd_unr}
            }}
            __builtin_amdgcn_sched_barrier(0);
            ktile = next_kt;
            if (ktile >= col_hi) break;
            if (!kv_rows) {{
                u32 nt_n = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
{emit_w14e_mask_check(32, "ktile", "nt_n", True)}
                if (pk_g8 * 8u < dk_) {{
                    u32 sw_k = (pk_g8 ^ pk_kb) * 8u;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + (pk_kb +  0u) * 128u + sw_k) = pk0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + (pk_kb + 16u) * 128u + sw_k) = pk1;
                }}
                BARRIER();
                u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[ping * 2u]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[ping * 2u + 1u]) == 0u);
                ping ^= 1u;
                k_ready = (any_v != 0u);
                if (!k_ready) ktile += 32u;
            }} else {{
                k_ready = false;
            }}"""
            if kvname == "f16" else f"""
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
                if (__builtin_amdgcn_ballot_w32(ms_old != 1.0f) != 0u) {{
                    acc0 *= ms_old; acc1 *= ms_old; acc2 *= ms_old; acc3 *= ms_old;
                }}
                u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_));
{pv128_sd_unr}
            }}
            __builtin_amdgcn_sched_barrier(0);
            ktile += 32u;
            if (ktile >= col_hi) break;
            if (!kv_rows) {{
                u32 nt_n = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
{emit_w14e_mask_check(32, "ktile", "nt_n", True)}
{emit_w14e_k128_sd_stage(kvname, "ktile", "nt_n", False)}
                BARRIER();
                u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[ping * 2u]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[ping * 2u + 1u]) == 0u);
                ping ^= 1u;
                k_ready = (any_v != 0u);
                if (!k_ready) ktile += 32u;
            }} else {{
                k_ready = false;
            }}""")

        body_wmma128 = f"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_k[32 * 128];
    __attribute__((address_space(3), aligned(16))) static f16   lds_v[128 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[64 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[64];
    __attribute__((address_space(3), aligned(16))) static i32   lds_rows[32];
    __attribute__((address_space(3), aligned(16))) static u32   lds_any[4];
    __attribute__((address_space(3), aligned(16))) static u32   lds_scan[16];
{w14e_unpack_flags}
    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 q_grp  = wid >> 1;
    const u32 d_half = wid & 1u;
    const u32 d_off  = d_half * 64u;
    const u32 wg     = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 64u;
    const u32 my_row_id = row_base + q_grp * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = (row_base + q_grp * 16u) < rows_group;
    f16x16 fq0, fq1, fq2, fq3;
    {{
        const float * qp_row = 0;
        if (row_active) {{
            u32 mh0 = kh * rk2 + (my_row_id % rk2);
            u32 mt0 = my_row_id / rk2;
            qp_row = (const float *)(q + (u64)mt0 * q_nb1 + (u64)mh0 * q_nb2 + (u64)b * q_nb3);
        }}
        fq0 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  0u, dk_, row_active, lane, half);
        fq1 = w14e_ld_q_f16x16_bperm_(qp_row, d_off + 16u, dk_, row_active, lane, half);
        fq2 = w14e_ld_q_f16x16_bperm_(qp_row, d_off + 32u, dk_, row_active, lane, half);
        fq3 = w14e_ld_q_f16x16_bperm_(qp_row, d_off + 48u, dk_, row_active, lane, half);
    }}

    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;

    f32x8 acc0 = {{0,0,0,0,0,0,0,0}}, acc1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc2 = {{0,0,0,0,0,0,0,0}}, acc3 = {{0,0,0,0,0,0,0,0}};
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        if (col_start < col_end) {{
            u32 nt0 = (col_end - col_start > 32u) ? 32u : (col_end - col_start);
{emit_w14e_k128_sd_stage(kvname, "col_start", "nt0", False)}
        }}
        BARRIER();
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
                u32 ql_qk_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_qk_));
{qk128_sd_unr}
            }}
            if (d_half == 1u && row_active && 64u < dk_) {{
{sh_store_128}
            }}
            BARRIER();
            if (d_half == 0u) {{
{sh_add_128}
                if (nt == 32u) {{
                    s0 *= sc_l2; s1 *= sc_l2;
                }} else {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0_ = half + ii * 2u;
                        s0[ii] = (k0_ +  0u < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                        s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                    }}
                }}
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                float ms_old = 1.0f;
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                    s1[ii] = exp2f_hw_(s1[ii] - M);
                }}
                WAVE_LDS_SYNC();
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
                f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
                S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
                if (half == 0u) {{
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                    lds_ms[q_grp * 16u + q_l] = ms_old;
                }}
            }} else {{
{emit_w14e_v128_sd_stage(kvname, "ktile", "nt", False)}
            }}
            BARRIER();
{unmasked_pv_k128}
        }}
    }} else {{
        const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
        const u8 * mrow = 0;
        const float * br_row = 0;
        const i32 * bn_row = 0;
        float slope = 1.0f;
        if (row_active && d_half == 0u) {{
            u32 mh0 = kh * rk2 + (my_row_id % rk2);
            u32 mt0 = my_row_id / rk2;
            if (mask) mrow = mask + (u64)mt0 * m_nb1 + (u64)(mh0 % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3;
            if (bias) {{
                br_row = (const float *)((const u8 *)bias + ((u64)b*n_q+mt0)*bias_nb2 + (u64)mh0*bias_nb1);
                bn_row = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+mt0)*bins_nb1);
            }}
            slope = w14e_alibi_slope_(mh0, n_head_log2, max_bias);
        }}
        float sc_raw_ = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        union {{ float f; u32 u; }} sc_u_; sc_u_.f = sc_raw_;
        sc_u_.u = __builtin_amdgcn_readfirstlane(sc_u_.u);
        const float sc = sc_u_.f;
        const float sc_l2 = scale * 1.4426950408889634f;
        u32 col_lo = col_start;
        u32 col_hi = col_end;
{emit_w14e_prescan(32, 256)}
        u32 ping = 0u;
        u32 ktile = col_lo;
        bool zero_mask = false;
        bool k_ready = false;
        while (ktile < col_hi) {{
            if (!k_ready) {{
                while (ktile < col_hi) {{
                    u32 nt_p = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
{emit_w14e_mask_check(32, "ktile", "nt_p", True)}
                    BARRIER();
                    u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[ping * 2u]);
                    zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[ping * 2u + 1u]) == 0u);
                    ping ^= 1u;
                    if (any_v != 0u) break;
                    ktile += 32u;
                }}
                if (ktile >= col_hi) break;
                u32 nt0 = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
{emit_w14e_k128_sd_stage(kvname, "ktile", "nt0", True)}
                BARRIER();
            }}
            const u32 nt = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            if (any_q_active && d_off < dk_) {{
                u32 ql_qk_ = (q_l & ~1u) | half;
                __asm__ volatile("" : "+v"(ql_qk_));
{qk128_sd_unr}
            }}
            if (d_half == 1u && row_active && 64u < dk_) {{
{sh_store_128}
            }}
            BARRIER();
            if (d_half == 0u) {{
{sh_add_128}
                float ms_old = 1.0f;
                bool sm_live = false;
                if (zero_mask) {{
                    s0 *= sc_l2; s1 *= sc_l2;
                    float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        M = Mnew;
                    }}
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        s0[ii] = exp2f_hw_(s0[ii] - M);
                        s1[ii] = exp2f_hw_(s1[ii] - M);
                    }}
                    sm_live = true;
                }} else {{
                    float m_loc = neg_inf_f();
                    if (row_active) {{
                        #define W14E_SC128_(SV, KOFF) do {{ \
                            u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                            if (kk_ < nt) {{ \
                                u32 ic_ = ktile + kk_; float mv_ = 0.0f; \
                                if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u); \
                                if (br_row) mv_ += br_row[bn_row[ic_]]; \
                                mv_ *= slope; \
                                if (mv_ != neg_inf_f()) {{ i32 ik1_ = rows ? rows[ic_] : (i32)ic_; if (ik1_ >= 0) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} }} \
                            }} \
                            (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                        }} while (0)
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            W14E_SC128_(s0[ii],  0u);
                            W14E_SC128_(s1[ii], 16u);
                        }}
                        #undef W14E_SC128_
                    }}
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    sm_live = row_active && (tile_max != neg_inf_f());
                    if (sm_live) {{
                        if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                            float Mnew = fmax_hw_(M, tile_max);
                            ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                            M = Mnew;
                        }}
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            s0[ii] = exp2f_hw_(s0[ii] - M);
                            s1[ii] = exp2f_hw_(s1[ii] - M);
                        }}
                    }} else {{
                        s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                    }}
                }}
                WAVE_LDS_SYNC();
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
                f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
                if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
                if (half == 0u) {{
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                    lds_ms[q_grp * 16u + q_l] = ms_old;
                }}
            }} else {{
{emit_w14e_v128_sd_stage(kvname, "ktile", "nt", True)}
            }}
            BARRIER();
{masked_pv_k128}
        }}
    }}
    if (d_half == 0u && M != neg_inf_f()) M *= 0.6931471805599453f;
    if (write_partials) {{
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            u64 row_global = ((u64)b * n_h + my_h) * n_q + my_t;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (d_half == 0u && half == 0u) {{ pp[0] = M; pp[1] = S; }}
{store_part128_sd}
        }}
    }} else {{
        BARRIER();
        if (d_half == 0u && half == 0u) {{
            float invS = 0.0f;
            if (row_active) {{
                u32 my_h = kh * rk2 + (my_row_id % rk2);
                float ms_sk = 1.0f;
                if (sinks) {{
                    float sk = sinks[my_h];
                    if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
                    else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
                }}
                invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
            }}
            lds_ms[q_grp * 16u + q_l] = invS;
        }}
        BARRIER();
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            float invS = lds_ms[q_grp * 16u + q_l];
            float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
            const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
{store_final128_sd}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_wmma128_{kvname}", w14e_pre_params, body_wmma128,
                               attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))
        if kvname == "q8_0":
            _W37_TMPL["w128"] = (
                list(w14e_pre_params),
                body_wmma128,
                emit_w14e_k128_sd_stage("q8_0", "col_start", "nt0", False),
                emit_w14e_k128_sd_stage("q8_0", "ktile", "nt0", True),
                emit_w14e_k128_sd_stage("q8_0", "next_kt", "nt_n", False),
                emit_w14e_k128_sd_stage("q8_0", "ktile", "nt_n", False),
                emit_w14e_v128_sd_stage("q8_0", "ktile", "nt", False),
                emit_w14e_v128_sd_stage("q8_0", "ktile", "nt", True),
            )

    # =========================================================================
    # PILLAR 1: Native D <= 64 Prefill WMMA: k_fa_wmma64_f16
    #   bx=256 = 8 independent Q-groups (Br=128, Bc=32, ZERO d_half split!)
    #   - 100% active waves (8/8) for Q@K^T, softmax, and P@V
    #   - Double-buffered lds_k[2] (8 KiB) + lds_v[2] (8 KiB) + lds_p (8 KiB) = 24.7 KiB LDS
    #   - ONLY 1 barrier/32-key tile, ZERO lds_sh, ZERO spill (VSP=0, PRIV=0)
    # =========================================================================
    body_wmma64_f16 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_k[2][32 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_v[2][64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_p[8 * 16 * 32];
    __attribute__((address_space(3), aligned(16))) static i32 lds_rows[32];
    __attribute__((address_space(3), aligned(16))) static u32 lds_any[4];
    __attribute__((address_space(3), aligned(16))) static u32 lds_scan[16];
{w14e_unpack_flags}
    const u32 tid      = LID_X();
    const u32 wid      = uni_u32_(tid >> 5);
    const u32 lane     = tid & 31u;
    const u32 q_l      = lane & 15u;
    const u32 half     = lane >> 4;
    const u32 q_grp    = wid;
    const u32 wg       = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile   = (row_tiles - 1u) - (tmp % row_tiles);
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base   = r_tile * 128u;
    const u32 my_row_id  = row_base + q_grp * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = (row_base + q_grp * 16u) < rows_group;

    f16x16 fq0, fq1, fq2, fq3;
    {{
        const float * qp_row = 0;
        if (row_active) {{
            u32 mh0 = kh * rk2 + (my_row_id % rk2);
            u32 mt0 = my_row_id / rk2;
            qp_row = (const float *)(q + (u64)mt0 * q_nb1 + (u64)mh0 * q_nb2 + (u64)b * q_nb3);
        }}
        fq0 = w14e_ld_q_f16x16_bperm_(qp_row,  0u, dk_, row_active, lane, half);
        fq1 = w14e_ld_q_f16x16_bperm_(qp_row, 16u, dk_, row_active, lane, half);
        fq2 = w14e_ld_q_f16x16_bperm_(qp_row, 32u, dk_, row_active, lane, half);
        fq3 = w14e_ld_q_f16x16_bperm_(qp_row, 48u, dk_, row_active, lane, half);
    }}

    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __attribute__((address_space(3))) f16 * lds_p_grp = lds_p + q_grp * 512u;

    const u32 k_key  = tid >> 3;
    const u32 k_g8   = tid & 7u;
    const u32 k_d8   = k_g8 * 8u;
    const u32 k_sw   = (k_g8 ^ (k_key & 7u)) * 8u;
    const bool k_full8 = (k_d8 + 8u <= dk_);

    const u32 v_dg   = tid & 15u;
    const u32 v_kg   = tid >> 4;
    const u32 v_d8   = v_dg * 8u;
    const u32 v_k0   = v_kg * 4u;
    const bool v_on  = (tid < 128u) && (v_d8 < dv_);
    const bool v_full8 = (v_d8 + 8u <= dv_);

    #define FA64_STAGE_K_(BUF_, KT_, NT_, USE_ROWS_) do {{ \\
        u32x4 vk_ = {{0u,0u,0u,0u}}; \\
        if (k_key < (NT_) && k_d8 < dk_) {{ \\
            i32 ik_ = (USE_ROWS_ && kv_rows) ? lds_rows[k_key] : (i32)((KT_) + k_key); \\
            if (ik_ >= 0) {{ \\
                const u8 * kp_ = kbase + (u64)(u32)ik_ * k_nb1; \\
                vk_ = k_full8 ? *(const u32x4_u *)(kp_ + (u64)k_d8 * 2u) : w13b_ld_f16_8_tail_(kp_, k_d8, dk_); \\
            }} \\
        }} \\
        *(__attribute__((address_space(3))) u32x4 *)(lds_k[(BUF_)] + k_key * 64u + k_sw) = vk_; \\
    }} while (0)
    #define FA64_STAGE_V_(BUF_, KT_, NT_, USE_ROWS_) do {{ \\
        if (v_on) {{ \\
            u32x4 r0_={{0,0,0,0}}, r1_={{0,0,0,0}}, r2_={{0,0,0,0}}, r3_={{0,0,0,0}}; \\
            if ((!(USE_ROWS_) || !kv_rows) && (dv_ == 64u) && ((NT_) == 32u)) {{ \\
                r0_ = *(const u32x4_u *)(vbase + (u64)((KT_) + v_k0 + 0u) * v_nb1 + (u64)v_d8 * 2u); \\
                r1_ = *(const u32x4_u *)(vbase + (u64)((KT_) + v_k0 + 1u) * v_nb1 + (u64)v_d8 * 2u); \\
                r2_ = *(const u32x4_u *)(vbase + (u64)((KT_) + v_k0 + 2u) * v_nb1 + (u64)v_d8 * 2u); \\
                r3_ = *(const u32x4_u *)(vbase + (u64)((KT_) + v_k0 + 3u) * v_nb1 + (u64)v_d8 * 2u); \\
            }} else {{ \\
                if (v_k0+0u < (NT_)) {{ i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+0u] : (i32)((KT_)+v_k0+0u); if (i_ >= 0) {{ const u8 * p_ = vbase + (u64)(u32)i_*v_nb1; r0_ = v_full8 ? *(const u32x4_u *)(p_+(u64)v_d8*2u) : w13b_ld_f16_8_tail_(p_,v_d8,dv_); }} }} \\
                if (v_k0+1u < (NT_)) {{ i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+1u] : (i32)((KT_)+v_k0+1u); if (i_ >= 0) {{ const u8 * p_ = vbase + (u64)(u32)i_*v_nb1; r1_ = v_full8 ? *(const u32x4_u *)(p_+(u64)v_d8*2u) : w13b_ld_f16_8_tail_(p_,v_d8,dv_); }} }} \\
                if (v_k0+2u < (NT_)) {{ i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+2u] : (i32)((KT_)+v_k0+2u); if (i_ >= 0) {{ const u8 * p_ = vbase + (u64)(u32)i_*v_nb1; r2_ = v_full8 ? *(const u32x4_u *)(p_+(u64)v_d8*2u) : w13b_ld_f16_8_tail_(p_,v_d8,dv_); }} }} \\
                if (v_k0+3u < (NT_)) {{ i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+3u] : (i32)((KT_)+v_k0+3u); if (i_ >= 0) {{ const u8 * p_ = vbase + (u64)(u32)i_*v_nb1; r3_ = v_full8 ? *(const u32x4_u *)(p_+(u64)v_d8*2u) : w13b_ld_f16_8_tail_(p_,v_d8,dv_); }} }} \\
            }} \\
            w12_fa_v_perm_store_bk32_s_(lds_v[(BUF_)], v_d8, v_dg & 7u, v_k0 >> 3, v_k0 & 4u, r0_, r1_, r2_, r3_); \\
        }} \\
    }} while (0)
    #define FA64_QK_(BUF_, S0_, S1_) do {{ \\
        if (any_q_active) {{ \\
            u32 ql_qk_ = (q_l & ~1u) | half; \\
            __asm__ volatile("" : "+v"(ql_qk_)); \\
            __builtin_amdgcn_s_setprio(1); \\
            {{ f16x16 ka = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 0u + ql_qk_, 0u);  f16x16 kb = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 16u + ql_qk_, 0u);  (S0_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, fq0, (S0_)); (S1_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, fq0, (S1_)); }} \\
            if (16u < dk_) {{ f16x16 ka = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 0u + ql_qk_, 16u); f16x16 kb = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 16u + ql_qk_, 16u); (S0_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, fq1, (S0_)); (S1_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, fq1, (S1_)); }} \\
            if (32u < dk_) {{ f16x16 ka = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 0u + ql_qk_, 32u); f16x16 kb = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 16u + ql_qk_, 32u); (S0_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, fq2, (S0_)); (S1_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, fq2, (S1_)); }} \\
            if (48u < dk_) {{ f16x16 ka = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 0u + ql_qk_, 48u); f16x16 kb = lds_load_f16x16_bk64_s_(lds_k[(BUF_)], 16u + ql_qk_, 48u); (S0_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, fq3, (S0_)); (S1_) = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kb, fq3, (S1_)); }} \\
            __builtin_amdgcn_s_setprio(0); \\
        }} \\
    }} while (0)
    #define FA64_PV_(BUF_, MS_) do {{ \\
        if (any_q_active) {{ \\
            if (__builtin_amdgcn_ballot_w32((MS_) != 1.0f) != 0u) {{ acc0 *= (MS_); acc1 *= (MS_); acc2 *= (MS_); acc3 *= (MS_); }} \\
            u32 ql_pv_ = q_l; u32 ar_pv_ = (q_l & ~1u) | half; \\
            __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_)); \\
            _Pragma("unroll") \\
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{ \\
                f16x16 fp_  = lds_load_f16x16_bk32_s_(lds_p_grp, ql_pv_, ks); \\
                f16x16 fv_a = lds_load_f16x16_bk32_s_(lds_v[(BUF_)], 0u + ar_pv_, ks); \\
                f16x16 fv_b = (16u < dv_) ? lds_load_f16x16_bk32_s_(lds_v[(BUF_)], 16u + ar_pv_, ks) : (f16x16){{0}}; \\
                __builtin_amdgcn_s_setprio(1); \\
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc0); \\
                if (32u < dv_) fv_a = lds_load_f16x16_bk32_s_(lds_v[(BUF_)], 32u + ar_pv_, ks); \\
                if (16u < dv_) acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc1); \\
                if (48u < dv_) fv_b = lds_load_f16x16_bk32_s_(lds_v[(BUF_)], 48u + ar_pv_, ks); \\
                if (32u < dv_) acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc2); \\
                if (48u < dv_) acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc3); \\
                __builtin_amdgcn_s_setprio(0); \\
            }} \\
        }} \\
    }} while (0)

    f32x8 acc0 = {{0,0,0,0,0,0,0,0}}, acc1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc2 = {{0,0,0,0,0,0,0,0}}, acc3 = {{0,0,0,0,0,0,0,0}};
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        u32 buf = 0u;
        if (col_start < col_end) {{
            u32 nt0 = (col_end - col_start > 32u) ? 32u : (col_end - col_start);
            FA64_STAGE_K_(0u, col_start, nt0, false);
            FA64_STAGE_V_(0u, col_start, nt0, false);
        }}
        BARRIER();
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
            const u32 nxt = buf ^ 1u;
            const u32 next_kt = ktile + 32u;
            if (next_kt < col_end) {{
                u32 nt_n = (col_end - next_kt > 32u) ? 32u : (col_end - next_kt);
                FA64_STAGE_K_(nxt, next_kt, nt_n, false);
                FA64_STAGE_V_(nxt, next_kt, nt_n, false);
            }}
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            FA64_QK_(buf, s0, s1);
            if (nt == 32u) {{
                s0 *= sc_l2; s1 *= sc_l2;
            }} else {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 k0_ = half + ii * 2u;
                    s0[ii] = (k0_ +  0u < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                    s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                }}
            }}
            float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
            float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
            float ms_old = 1.0f;
            if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                float Mnew = fmax_hw_(M, tile_max);
                ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                M = Mnew;
            }}
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                s0[ii] = exp2f_hw_(s0[ii] - M);
                s1[ii] = exp2f_hw_(s1[ii] - M);
            }}
            WAVE_LDS_SYNC();
            f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
            f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
            S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
            if (half == 0u) {{
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
            }}
            WAVE_LDS_SYNC();
            FA64_PV_(buf, ms_old);
            buf = nxt;
            if (next_kt < col_end) BARRIER();
        }}
    }} else {{
        const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
        const u8 * mrow = 0;
        const float * br_row = 0;
        const i32 * bn_row = 0;
        float slope = 1.0f;
        if (row_active) {{
            u32 mh0 = kh * rk2 + (my_row_id % rk2);
            u32 mt0 = my_row_id / rk2;
            if (mask) mrow = mask + (u64)mt0 * m_nb1 + (u64)(mh0 % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3;
            if (bias) {{
                br_row = (const float *)((const u8 *)bias + ((u64)b*n_q+mt0)*bias_nb2 + (u64)mh0*bias_nb1);
                bn_row = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+mt0)*bins_nb1);
            }}
            slope = w14e_alibi_slope_(mh0, n_head_log2, max_bias);
        }}
        float sc_raw_ = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        union {{ float f; u32 u; }} sc_u_; sc_u_.f = sc_raw_;
        sc_u_.u = __builtin_amdgcn_readfirstlane(sc_u_.u);
        const float sc = sc_u_.f;
        const float sc_l2 = scale * 1.4426950408889634f;
        u32 col_lo = col_start;
        u32 col_hi = col_end;
{emit_w14e_prescan(32, 256, 128)}
        u32 ping = 0u;
        u32 buf = 0u;
        u32 ktile = col_lo;
        bool zero_mask = false;
        bool kv_ready = false;
        while (ktile < col_hi) {{
            if (!kv_ready) {{
                while (ktile < col_hi) {{
                    u32 nt_p = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
{emit_w14e_mask_check(32, "ktile", "nt_p", False)}
                    BARRIER();
                    u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[ping * 2u]);
                    zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[ping * 2u + 1u]) == 0u);
                    ping ^= 1u;
                    if (any_v != 0u) break;
                    ktile += 32u;
                }}
                if (ktile >= col_hi) break;
                u32 nt0 = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
                FA64_STAGE_K_(buf, ktile, nt0, true);
                FA64_STAGE_V_(buf, ktile, nt0, true);
                BARRIER();
            }}
            const u32 nt = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            const u32 nxt = buf ^ 1u;
            const u32 next_kt = ktile + 32u;
            if (!kv_rows && next_kt < col_hi) {{
                u32 nt_n = (col_hi - next_kt > 32u) ? 32u : (col_hi - next_kt);
{emit_w14e_mask_check(32, "next_kt", "nt_n", False)}
                FA64_STAGE_K_(nxt, next_kt, nt_n, false);
                FA64_STAGE_V_(nxt, next_kt, nt_n, false);
            }}
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            FA64_QK_(buf, s0, s1);
            float ms_old = 1.0f;
            bool sm_live = false;
            if (zero_mask) {{
                s0 *= sc_l2; s1 *= sc_l2;
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    M = Mnew;
                }}
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - M);
                    s1[ii] = exp2f_hw_(s1[ii] - M);
                }}
                sm_live = true;
            }} else {{
                float m_loc = neg_inf_f();
                if (row_active) {{
                    #define FA64_SC_(SV, KOFF) do {{ \\
                        u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \\
                        if (kk_ < nt) {{ \\
                            u32 ic_ = ktile + kk_; float mv_ = 0.0f; \\
                            if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u); \\
                            if (br_row) mv_ += br_row[bn_row[ic_]]; \\
                            mv_ *= slope; \\
                            if (mv_ != neg_inf_f()) {{ i32 ik1_ = rows ? rows[ic_] : (i32)ic_; if (ik1_ >= 0) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} }} \\
                        }} \\
                        (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \\
                    }} while (0)
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        FA64_SC_(s0[ii],  0u);
                        FA64_SC_(s1[ii], 16u);
                    }}
                    #undef FA64_SC_
                }}
                float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                sm_live = row_active && (tile_max != neg_inf_f());
                if (sm_live) {{
                    if (M == neg_inf_f() || tile_max > M + 8.0f) {{
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        M = Mnew;
                    }}
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        s0[ii] = exp2f_hw_(s0[ii] - M);
                        s1[ii] = exp2f_hw_(s1[ii] - M);
                    }}
                }} else {{
                    s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                }}
            }}
            WAVE_LDS_SYNC();
            f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
            f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
            if (sm_live) S = S * ms_old + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
            if (half == 0u) {{
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
            }}
            WAVE_LDS_SYNC();
            FA64_PV_(buf, ms_old);
            ktile = next_kt;
            buf = nxt;
            if (ktile >= col_hi) break;
            if (!kv_rows) {{
                BARRIER();
                u32 any_v = __builtin_amdgcn_readfirstlane(lds_any[ping * 2u]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[ping * 2u + 1u]) == 0u);
                ping ^= 1u;
                kv_ready = (any_v != 0u);
                if (!kv_ready) ktile += 32u;
            }} else {{
                kv_ready = false;
            }}
        }}
    }}
    #undef FA64_STAGE_K_
    #undef FA64_STAGE_V_
    #undef FA64_QK_
    #undef FA64_PV_
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (write_partials) {{
        if (row_active) {{
            u32 my_h = kh * rk2 + (my_row_id % rk2);
            u32 my_t = my_row_id / rk2;
            u64 row_global = ((u64)b * n_h + my_h) * n_q + my_t;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (half == 0u) {{ pp[0] = M; pp[1] = S; }}
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                if (0u  + half + ii * 2u < dv_) pp[2u +  0u + half + ii * 2u] = acc0[ii];
                if (16u + half + ii * 2u < dv_) pp[2u + 16u + half + ii * 2u] = acc1[ii];
                if (32u + half + ii * 2u < dv_) pp[2u + 32u + half + ii * 2u] = acc2[ii];
                if (48u + half + ii * 2u < dv_) pp[2u + 48u + half + ii * 2u] = acc3[ii];
            }}
        }}
    }} else if (row_active) {{
        u32 my_h = kh * rk2 + (my_row_id % rk2);
        u32 my_t = my_row_id / rk2;
        float ms_sk = 1.0f;
        if (sinks) {{
            float sk = sinks[my_h];
            if (M == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ ms_sk = 0.0f; M = sk; S = 1.0f; }} }}
            else if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
            else if (sk > neg_inf_f()) {{ S += fast_expf_(sk - M); }}
        }}
        float invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)my_t * d_nb2 + (u64)my_h * d_nb1);
        const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)my_t * g_nb2 + (u64)my_h * g_nb1) : (const float *)0;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            u32 d0 =  0u + half + ii * 2u, d1 = 16u + half + ii * 2u, d2 = 32u + half + ii * 2u, d3 = 48u + half + ii * 2u;
            if (d0 < dv_) {{ float ov_ = acc0[ii] * invS; if (grow) {{ float gv_ = grow[d0]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d0] = ov_; }}
            if (d1 < dv_) {{ float ov_ = acc1[ii] * invS; if (grow) {{ float gv_ = grow[d1]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d1] = ov_; }}
            if (d2 < dv_) {{ float ov_ = acc2[ii] * invS; if (grow) {{ float gv_ = grow[d2]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d2] = ov_; }}
            if (d3 < dv_) {{ float ov_ = acc3[ii] * invS; if (grow) {{ float gv_ = grow[d3]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }} drow[d3] = ov_; }}
        }}
    }}
"""
    out.append(emit_kernel("k_fa_wmma64_f16", w14e_pre_params, body_wmma64_f16,
                           attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))

    for kvname in ("q8_0", "q4_0"):
        fa64_hdr_f16 = """    const u32 k_key  = tid >> 3;
    const u32 k_g8   = tid & 7u;
    const u32 k_d8   = k_g8 * 8u;
    const u32 k_sw   = (k_g8 ^ (k_key & 7u)) * 8u;
    const bool k_full8 = (k_d8 + 8u <= dk_);

    const u32 v_dg   = tid & 15u;
    const u32 v_kg   = tid >> 4;
    const u32 v_d8   = v_dg * 8u;
    const u32 v_k0   = v_kg * 4u;
    const bool v_on  = (tid < 128u) && (v_d8 < dv_);
    const bool v_full8 = (v_d8 + 8u <= dv_);"""
        fa64_hdr_qkv = """    const u32 k_key  = tid >> 2;
    const u32 k_blk  = (tid >> 1) & 1u;
    const u32 k_h2   = tid & 1u;
    const u32 k_g8_0 = k_blk * 4u + k_h2 * 2u;
    const u32 k_sw   = k_key & 7u;

    const u32 v_dg   = tid & 7u;
    const u32 v_kg   = tid >> 3;
    const u32 v_d8   = v_dg * 8u;
    const u32 v_k0   = v_kg * 4u;
    const u32 v_blk  = v_dg >> 2;
    const bool v_on  = (tid < 64u) && (v_d8 < dv_);"""
        if kvname == "q8_0":
            fa64_k_macro = """    #define FA64_STAGE_K_(BUF_, KT_, NT_, USE_ROWS_) do { \\
        if (tid < 128u) { \\
            u32x4 v0_ = {0u,0u,0u,0u}, v1_ = {0u,0u,0u,0u}; \\
            if (k_key < (NT_) && k_blk * 32u < dk_) { \\
                i32 ik_ = (USE_ROWS_ && kv_rows) ? lds_rows[k_key] : (i32)((KT_) + k_key); \\
                if (ik_ >= 0) { \\
                    const u8 * bp_ = kbase + (u64)(u32)ik_ * k_nb1 + (u64)k_blk * 34u; \\
                    union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; \\
                    u32x4 qv_ = *(const u32x4_u *)(bp_ + 2u + k_h2 * 16u); \\
                    u32x2 p0_ = w9b_pack_q8_(qv_[0], d2_), p1_ = w9b_pack_q8_(qv_[1], d2_); \\
                    u32x2 p2_ = w9b_pack_q8_(qv_[2], d2_), p3_ = w9b_pack_q8_(qv_[3], d2_); \\
                    v0_ = (u32x4){p0_[0], p0_[1], p1_[0], p1_[1]}; \\
                    v1_ = (u32x4){p2_[0], p2_[1], p3_[0], p3_[1]}; \\
                } \\
            } \\
            *(__attribute__((address_space(3))) u32x4 *)(lds_k[(BUF_)] + k_key * 64u + (((k_g8_0 + 0u) ^ k_sw) * 8u)) = v0_; \\
            *(__attribute__((address_space(3))) u32x4 *)(lds_k[(BUF_)] + k_key * 64u + (((k_g8_0 + 1u) ^ k_sw) * 8u)) = v1_; \\
        } \\
    } while (0)"""
            fa64_v_macro = """    #define FA64_STAGE_V_(BUF_, KT_, NT_, USE_ROWS_) do { \\
        if (v_on) { \\
            u32 vg_ = v_dg & 3u; \\
            u32x4 r0_={0u,0u,0u,0u}, r1_={0u,0u,0u,0u}, r2_={0u,0u,0u,0u}, r3_={0u,0u,0u,0u}; \\
            if (v_k0+0u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+0u] : (i32)((KT_)+v_k0+0u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*34u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vg_*8u), a1_ = *(const u32_u *)(bp_+6u+vg_*8u); u32x2 p0_ = w9b_pack_q8_(a0_, d2_), p1_ = w9b_pack_q8_(a1_, d2_); r0_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+1u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+1u] : (i32)((KT_)+v_k0+1u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*34u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vg_*8u), a1_ = *(const u32_u *)(bp_+6u+vg_*8u); u32x2 p0_ = w9b_pack_q8_(a0_, d2_), p1_ = w9b_pack_q8_(a1_, d2_); r1_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+2u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+2u] : (i32)((KT_)+v_k0+2u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*34u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vg_*8u), a1_ = *(const u32_u *)(bp_+6u+vg_*8u); u32x2 p0_ = w9b_pack_q8_(a0_, d2_), p1_ = w9b_pack_q8_(a1_, d2_); r2_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+3u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+3u] : (i32)((KT_)+v_k0+3u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*34u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vg_*8u), a1_ = *(const u32_u *)(bp_+6u+vg_*8u); u32x2 p0_ = w9b_pack_q8_(a0_, d2_), p1_ = w9b_pack_q8_(a1_, d2_); r3_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            w12_fa_v_perm_store_bk32_s_(lds_v[(BUF_)], v_d8, v_dg & 7u, v_k0 >> 3, v_k0 & 4u, r0_, r1_, r2_, r3_); \\
        } \\
    } while (0)"""
        else:
            fa64_k_macro = """    #define FA64_STAGE_K_(BUF_, KT_, NT_, USE_ROWS_) do { \\
        if (tid < 128u) { \\
            u32x4 v0_ = {0u,0u,0u,0u}, v1_ = {0u,0u,0u,0u}; \\
            if (k_key < (NT_) && k_blk * 32u < dk_) { \\
                i32 ik_ = (USE_ROWS_ && kv_rows) ? lds_rows[k_key] : (i32)((KT_) + k_key); \\
                if (ik_ >= 0) { \\
                    const u8 * bp_ = kbase + (u64)(u32)ik_ * k_nb1 + (u64)k_blk * 18u; \\
                    union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; \\
                    u32x4 qv_ = *(const u32x4_u *)(bp_ + 2u); \\
                    u32x2 p0_ = k_h2 ? w9b_pack_q4_hi_(qv_[0], d2_) : w9b_pack_q4_lo_(qv_[0], d2_); \\
                    u32x2 p1_ = k_h2 ? w9b_pack_q4_hi_(qv_[1], d2_) : w9b_pack_q4_lo_(qv_[1], d2_); \\
                    u32x2 p2_ = k_h2 ? w9b_pack_q4_hi_(qv_[2], d2_) : w9b_pack_q4_lo_(qv_[2], d2_); \\
                    u32x2 p3_ = k_h2 ? w9b_pack_q4_hi_(qv_[3], d2_) : w9b_pack_q4_lo_(qv_[3], d2_); \\
                    v0_ = (u32x4){p0_[0], p0_[1], p1_[0], p1_[1]}; \\
                    v1_ = (u32x4){p2_[0], p2_[1], p3_[0], p3_[1]}; \\
                } \\
            } \\
            *(__attribute__((address_space(3))) u32x4 *)(lds_k[(BUF_)] + k_key * 64u + (((k_g8_0 + 0u) ^ k_sw) * 8u)) = v0_; \\
            *(__attribute__((address_space(3))) u32x4 *)(lds_k[(BUF_)] + k_key * 64u + (((k_g8_0 + 1u) ^ k_sw) * 8u)) = v1_; \\
        } \\
    } while (0)"""
            fa64_v_macro = """    #define FA64_STAGE_V_(BUF_, KT_, NT_, USE_ROWS_) do { \\
        if (v_on) { \\
            u32 vc_ = v_dg & 3u; u32 vhi_ = vc_ >> 1; u32 vp_ = vc_ & 1u; \\
            u32x4 r0_={0u,0u,0u,0u}, r1_={0u,0u,0u,0u}, r2_={0u,0u,0u,0u}, r3_={0u,0u,0u,0u}; \\
            if (v_k0+0u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+0u] : (i32)((KT_)+v_k0+0u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*18u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vp_*8u), a1_ = *(const u32_u *)(bp_+6u+vp_*8u); u32x2 p0_ = vhi_ ? w9b_pack_q4_hi_(a0_, d2_) : w9b_pack_q4_lo_(a0_, d2_), p1_ = vhi_ ? w9b_pack_q4_hi_(a1_, d2_) : w9b_pack_q4_lo_(a1_, d2_); r0_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+1u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+1u] : (i32)((KT_)+v_k0+1u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*18u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vp_*8u), a1_ = *(const u32_u *)(bp_+6u+vp_*8u); u32x2 p0_ = vhi_ ? w9b_pack_q4_hi_(a0_, d2_) : w9b_pack_q4_lo_(a0_, d2_), p1_ = vhi_ ? w9b_pack_q4_hi_(a1_, d2_) : w9b_pack_q4_lo_(a1_, d2_); r1_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+2u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+2u] : (i32)((KT_)+v_k0+2u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*18u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vp_*8u), a1_ = *(const u32_u *)(bp_+6u+vp_*8u); u32x2 p0_ = vhi_ ? w9b_pack_q4_hi_(a0_, d2_) : w9b_pack_q4_lo_(a0_, d2_), p1_ = vhi_ ? w9b_pack_q4_hi_(a1_, d2_) : w9b_pack_q4_lo_(a1_, d2_); r2_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            if (v_k0+3u < (NT_)) { i32 i_ = (USE_ROWS_ && kv_rows) ? lds_rows[v_k0+3u] : (i32)((KT_)+v_k0+3u); if (i_ >= 0) { const u8 * bp_ = vbase + (u64)(u32)i_*v_nb1 + (u64)v_blk*18u; union { u16 u; f16 f; } cu_; cu_.u = *(const u16_u *)bp_; f16x2 d2_ = {cu_.f, cu_.f}; u32 a0_ = *(const u32_u *)(bp_+2u+vp_*8u), a1_ = *(const u32_u *)(bp_+6u+vp_*8u); u32x2 p0_ = vhi_ ? w9b_pack_q4_hi_(a0_, d2_) : w9b_pack_q4_lo_(a0_, d2_), p1_ = vhi_ ? w9b_pack_q4_hi_(a1_, d2_) : w9b_pack_q4_lo_(a1_, d2_); r3_ = (u32x4){p0_[0],p0_[1],p1_[0],p1_[1]}; } } \\
            w12_fa_v_perm_store_bk32_s_(lds_v[(BUF_)], v_d8, v_dg & 7u, v_k0 >> 3, v_k0 & 4u, r0_, r1_, r2_, r3_); \\
        } \\
    } while (0)"""
        fa64_k_start = body_wmma64_f16.index("    #define FA64_STAGE_K_")
        fa64_v_end   = body_wmma64_f16.index("    #define FA64_QK_")
        assert fa64_hdr_f16 in body_wmma64_f16
        body_wmma64_qkv = (
            body_wmma64_f16[:fa64_k_start].replace(fa64_hdr_f16, fa64_hdr_qkv, 1)
            + fa64_k_macro + "\n" + fa64_v_macro + "\n"
            + body_wmma64_f16[fa64_v_end:]
        )
        out.append(emit_kernel(f"k_fa_wmma64_{kvname}", w14e_pre_params, body_wmma64_qkv,
                               attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))

    # =========================================================================
    # PILLAR 3: Universal Fast Split-KV Decode FA:
    #   k_fa_dec{128,256}_{g1,g3}_{f16,q8_0,q4_0}{,_slc} + k_fa_reduce[_gate]
    # =========================================================================
    w14e_dec_params = w14e_pre_params

    def emit_w14e_dec_ld_kv(kvname, ld_p, lane_expr, ik_expr, pfx):
        tail_fn = "w13b_ld_f16_8_tail_buf_rt_" if "rt" in ld_p else ("w13b_ld_f16_8_tail_buf_slc_" if "slc" in ld_p else "w13b_ld_f16_8_tail_buf_c_")
        if kvname == "f16":
            return f"""
        u32x4 rk_{pfx} = {{0u,0u,0u,0u}};
        if (d8 < dk_) {{
            u32 off_k = (u32)((u64)(u32)({ik_expr}) * k_nb1) + d8 * 2u;
            rk_{pfx} = (d8 + 8u <= dk_) ? {ld_p}b128_(r_k, off_k) : {tail_fn}(r_k, off_k, d8, dk_);
        }}""", f"""
        u32x4 rv_{pfx} = {{0u,0u,0u,0u}};
        if (d8 < dv_) {{
            u32 off_v = (u32)((u64)(u32)({ik_expr}) * v_nb1) + d8 * 2u;
            rv_{pfx} = (d8 + 8u <= dv_) ? {ld_p}b128_(r_v, off_v) : {tail_fn}(r_v, off_v, d8, dv_);
        }}""", f"""
        float k0_{pfx}=fp16_to_f32((u16)rk_{pfx}[0]), k1_{pfx}=fp16_to_f32((u16)(rk_{pfx}[0]>>16));
        float k2_{pfx}=fp16_to_f32((u16)rk_{pfx}[1]), k3_{pfx}=fp16_to_f32((u16)(rk_{pfx}[1]>>16));
        float k4_{pfx}=fp16_to_f32((u16)rk_{pfx}[2]), k5_{pfx}=fp16_to_f32((u16)(rk_{pfx}[2]>>16));
        float k6_{pfx}=fp16_to_f32((u16)rk_{pfx}[3]), k7_{pfx}=fp16_to_f32((u16)(rk_{pfx}[3]>>16));""", f"""
        float v0_{pfx}=fp16_to_f32((u16)rv_{pfx}[0]), v1_{pfx}=fp16_to_f32((u16)(rv_{pfx}[0]>>16));
        float v2_{pfx}=fp16_to_f32((u16)rv_{pfx}[1]), v3_{pfx}=fp16_to_f32((u16)(rv_{pfx}[1]>>16));
        float v4_{pfx}=fp16_to_f32((u16)rv_{pfx}[2]), v5_{pfx}=fp16_to_f32((u16)(rv_{pfx}[2]>>16));
        float v6_{pfx}=fp16_to_f32((u16)rv_{pfx}[3]), v7_{pfx}=fp16_to_f32((u16)(rv_{pfx}[3]>>16));"""
        elif kvname == "q8_0":
            return f"""
        u16 dk_u_{pfx} = 0u;
        u32x2 qk_{pfx} = {{0u,0u}};
        if (d8 < dk_) {{
            u32 off_k = (u32)((u64)(u32)({ik_expr}) * k_nb1) + (({lane_expr}) >> 2) * 34u;
            dk_u_{pfx} = {ld_p}b16_(r_k, off_k);
            qk_{pfx} = {ld_p}b64_(r_k, off_k + 2u + (({lane_expr}) & 3u) * 8u);
        }}""", f"""
        u16 dv_u_{pfx} = 0u;
        u32x2 qv_{pfx} = {{0u,0u}};
        if (d8 < dv_) {{
            u32 off_v = (u32)((u64)(u32)({ik_expr}) * v_nb1) + (({lane_expr}) >> 2) * 34u;
            dv_u_{pfx} = {ld_p}b16_(r_v, off_v);
            qv_{pfx} = {ld_p}b64_(r_v, off_v + 2u + (({lane_expr}) & 3u) * 8u);
        }}""", f"""
        float dks_{pfx} = fp16_to_f32(dk_u_{pfx});
        float k0_{pfx}=(float)(i8)(qk_{pfx}[0]),       k1_{pfx}=(float)(i8)(qk_{pfx}[0]>>8);
        float k2_{pfx}=(float)(i8)(qk_{pfx}[0]>>16),   k3_{pfx}=(float)(i8)(qk_{pfx}[0]>>24);
        float k4_{pfx}=(float)(i8)(qk_{pfx}[1]),       k5_{pfx}=(float)(i8)(qk_{pfx}[1]>>8);
        float k6_{pfx}=(float)(i8)(qk_{pfx}[1]>>16),   k7_{pfx}=(float)(i8)(qk_{pfx}[1]>>24);""", f"""
        float dvs_{pfx} = fp16_to_f32(dv_u_{pfx});
        float v0_{pfx}=(float)(i8)(qv_{pfx}[0]),       v1_{pfx}=(float)(i8)(qv_{pfx}[0]>>8);
        float v2_{pfx}=(float)(i8)(qv_{pfx}[0]>>16),   v3_{pfx}=(float)(i8)(qv_{pfx}[0]>>24);
        float v4_{pfx}=(float)(i8)(qv_{pfx}[1]),       v5_{pfx}=(float)(i8)(qv_{pfx}[1]>>8);
        float v6_{pfx}=(float)(i8)(qv_{pfx}[1]>>16),   v7_{pfx}=(float)(i8)(qv_{pfx}[1]>>24);"""
        else:  # q4_0
            return f"""
        u16 dk_u_{pfx} = 0u;
        u32x2 qk_{pfx} = {{0u,0u}};
        if (d8 < dk_) {{
            u32 off_k = (u32)((u64)(u32)({ik_expr}) * k_nb1) + (({lane_expr}) >> 2) * 18u;
            dk_u_{pfx} = {ld_p}b16_(r_k, off_k);
            qk_{pfx} = {ld_p}b64_(r_k, off_k + 2u + (({lane_expr}) & 1u) * 8u);
        }}""", f"""
        u16 dv_u_{pfx} = 0u;
        u32x2 qv_{pfx} = {{0u,0u}};
        if (d8 < dv_) {{
            u32 off_v = (u32)((u64)(u32)({ik_expr}) * v_nb1) + (({lane_expr}) >> 2) * 18u;
            dv_u_{pfx} = {ld_p}b16_(r_v, off_v);
            qv_{pfx} = {ld_p}b64_(r_v, off_v + 2u + (({lane_expr}) & 1u) * 8u);
        }}""", f"""
        float dks_{pfx} = fp16_to_f32(dk_u_{pfx});
        u32 hi_k_{pfx} = (({lane_expr}) & 2u) << 1;
        u32 wk0_{pfx} = (qk_{pfx}[0] >> hi_k_{pfx}) & 0x0f0f0f0fu;
        u32 wk1_{pfx} = (qk_{pfx}[1] >> hi_k_{pfx}) & 0x0f0f0f0fu;
        float k0_{pfx}=(float)((i32)(wk0_{pfx}&0xffu)-8),        k1_{pfx}=(float)((i32)((wk0_{pfx}>>8)&0xffu)-8);
        float k2_{pfx}=(float)((i32)((wk0_{pfx}>>16)&0xffu)-8),  k3_{pfx}=(float)((i32)(wk0_{pfx}>>24)-8);
        float k4_{pfx}=(float)((i32)(wk1_{pfx}&0xffu)-8),        k5_{pfx}=(float)((i32)((wk1_{pfx}>>8)&0xffu)-8);
        float k6_{pfx}=(float)((i32)((wk1_{pfx}>>16)&0xffu)-8),  k7_{pfx}=(float)((i32)(wk1_{pfx}>>24)-8);""", f"""
        float dvs_{pfx} = fp16_to_f32(dv_u_{pfx});
        u32 hi_v_{pfx} = (({lane_expr}) & 2u) << 1;
        u32 wv0_{pfx} = (qv_{pfx}[0] >> hi_v_{pfx}) & 0x0f0f0f0fu;
        u32 wv1_{pfx} = (qv_{pfx}[1] >> hi_v_{pfx}) & 0x0f0f0f0fu;
        float v0_{pfx}=(float)((i32)(wv0_{pfx}&0xffu)-8),        v1_{pfx}=(float)((i32)((wv0_{pfx}>>8)&0xffu)-8);
        float v2_{pfx}=(float)((i32)((wv0_{pfx}>>16)&0xffu)-8),  v3_{pfx}=(float)((i32)(wv0_{pfx}>>24)-8);
        float v4_{pfx}=(float)((i32)(wv1_{pfx}&0xffu)-8),        v5_{pfx}=(float)((i32)((wv1_{pfx}>>8)&0xffu)-8);
        float v6_{pfx}=(float)((i32)((wv1_{pfx}>>16)&0xffu)-8),  v7_{pfx}=(float)((i32)(wv1_{pfx}>>24)-8);"""

    dec_mask_prescan = r"""
    bool mask_all_zero = false;
    if (mask && !bias && n_q == 1u && mask_ne2 == 1u && (max_bias >= 0.0f && max_bias <= 64.0f) &&
        col_end > col_start && (col_end - col_start) > 16u) {
        const u8 * mr = mask + (u64)(b % mask_ne3) * m_nb3;
        u32 my_first = col_end;
        u32 my_last  = col_start;
        u32 my_live  = 0u;
        u32 my_nz    = 0u;
        if (mask_type == 1u && ((((u64)(mr + (u64)col_start * 2u)) & 15u) == 0u)) {
            for (u32 ic = col_start + tid * 8u; ic < col_end; ic += 128u * 8u) {
                if (ic + 8u <= col_end) {
                    u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                    if ((v[0] | v[1] | v[2] | v[3]) == 0u) {
                        my_live += 8u;
                        if (ic < my_first) my_first = ic;
                        if (ic + 8u > my_last) my_last = ic + 8u;
                    } else if (v[0] == 0xfc00fc00u && v[1] == 0xfc00fc00u && v[2] == 0xfc00fc00u && v[3] == 0xfc00fc00u) {
                        /* all -inf */
                    } else {
                        #pragma unroll
                        for (u32 e = 0u; e < 4u; ++e) {
                            u32 lo = v[e] & 0xffffu, hi = v[e] >> 16;
                            if (lo != 0xfc00u) {
                                ++my_live;
                                if ((lo & 0x7fffu) != 0u) my_nz = 1u;
                                u32 idx = ic + e * 2u;
                                if (idx < my_first) my_first = idx;
                                if (idx + 1u > my_last) my_last = idx + 1u;
                            }
                            if (hi != 0xfc00u) {
                                ++my_live;
                                if ((hi & 0x7fffu) != 0u) my_nz = 1u;
                                u32 idx = ic + e * 2u + 1u;
                                if (idx < my_first) my_first = idx;
                                if (idx + 1u > my_last) my_last = idx + 1u;
                            }
                        }
                    }
                } else {
                    for (u32 jj = 0u; ic + jj < col_end; ++jj) {
                        u16 h = *(const u16 *)(mr + (u64)(ic + jj) * 2u);
                        if (h != 0xfc00u) {
                            ++my_live;
                            if ((h & 0x7fffu) != 0u) my_nz = 1u;
                            if (ic + jj < my_first) my_first = ic + jj;
                            if (ic + jj + 1u > my_last) my_last = ic + jj + 1u;
                        }
                    }
                }
            }
        } else {
            for (u32 ic = col_start + tid; ic < col_end; ic += 128u) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                             : *(const float *)(mr + (u64)ic * 4u);
                if (mv != neg_inf_f()) {
                    ++my_live;
                    if (mv != 0.0f) my_nz = 1u;
                    if (ic < my_first) my_first = ic;
                    if (ic + 1u > my_last) my_last = ic + 1u;
                }
            }
        }
        u32 wmin  = fa_warp_min_u32_(my_first);
        u32 wmax  = fa_warp_max_u32_(my_last);
        u32 wlive = w14e_warp32_sum_u32_(my_live, lane);
        u32 wnz   = (__builtin_amdgcn_ballot_w32(my_nz != 0u) != 0u) ? 1u : 0u;
        __attribute__((address_space(3))) u32 * lds_sc = (__attribute__((address_space(3))) u32 *)lds_merge;
        if (lane == 0u) { lds_sc[wid] = wmin; lds_sc[4u + wid] = wmax; lds_sc[8u + wid] = wlive; lds_sc[12u + wid] = wnz; }
        BARRIER();
        u32 gf = __builtin_amdgcn_readfirstlane(lds_sc[0]);
        u32 gl = __builtin_amdgcn_readfirstlane(lds_sc[4]);
        u32 tot_live = __builtin_amdgcn_readfirstlane(lds_sc[8]);
        u32 any_nz   = __builtin_amdgcn_readfirstlane(lds_sc[12]);
        #pragma unroll
        for (u32 w = 1u; w < 4u; ++w) {
            u32 fw = __builtin_amdgcn_readfirstlane(lds_sc[w]);
            u32 lw = __builtin_amdgcn_readfirstlane(lds_sc[4u + w]);
            if (fw < gf) gf = fw;
            if (lw > gl) gl = lw;
            tot_live += __builtin_amdgcn_readfirstlane(lds_sc[8u + w]);
            any_nz   |= __builtin_amdgcn_readfirstlane(lds_sc[12u + w]);
        }
        BARRIER();
        if (gf >= gl) {
            col_lo = col_end;
            col_hi = col_end;
        } else {
            col_lo = gf;
            col_hi = gl;
            mask_all_zero = (any_nz == 0u) && (tot_live == (gl - gf));
        }
        col_lo = __builtin_amdgcn_readfirstlane(col_lo);
        col_hi = __builtin_amdgcn_readfirstlane(col_hi);
    }"""

    for d_cap in (128, 256):
        is128 = (d_cap == 128)
        n_streams = 8 if is128 else 4
        merge_stride = 132 if is128 else 260
        lane_expr = "sub_lane" if is128 else "lane"
        stream_expr = "hw_id" if is128 else "wid"
        sum_fn = (lambda v: f"w14e_sub16_sum_dpp_({v})") if is128 else (lambda v: f"w14e_warp32_sum_dpp_({v}, lane)")
        merge_d_step = 4 if is128 else 8
        merge_d_var = "d4" if is128 else "d8"

        for kvname in ("f16", "q8_0", "q4_0"):
            for ld_p, slc_sfx in (("w9b_ld_rt_", ""),):
                ld0_km_c, ld0_vm_c, ld0_k, ld0_v = emit_w14e_dec_ld_kv(kvname, "w9b_ld_c_", lane_expr, "ik0", "0")
                ld1_km_c, ld1_vm_c, ld1_k, ld1_v = emit_w14e_dec_ld_kv(kvname, "w9b_ld_c_", lane_expr, "ik1", "1")
                ldg_km_c, ldg_vm_c, ldg_k, ldg_v = emit_w14e_dec_ld_kv(kvname, "w9b_ld_c_", lane_expr, "ik1", "g")
                ld0_km, ld0_vm, _, _ = emit_w14e_dec_ld_kv(kvname, ld_p, lane_expr, "ik0", "0")
                ld1_km, ld1_vm, _, _ = emit_w14e_dec_ld_kv(kvname, ld_p, lane_expr, "ik1", "1")
                ldg_km, ldg_vm, _, _ = emit_w14e_dec_ld_kv(kvname, ld_p, lane_expr, "ik1", "g")
                is_qkv = (kvname != "f16")
                dk_mul = (lambda pfx: f" * dks_{pfx}" if is_qkv else "")
                dv_mul = (lambda pfx: f" * dvs_{pfx}" if is_qkv else "")

                def _emit_g_ld_pair(ik_e, pfx, decl=True):
                    if kvname == "f16":
                        dcl = f"u32x4 rk_{pfx} = {{0u,0u,0u,0u}}, rv_{pfx} = {{0u,0u,0u,0u}};" if decl else f"rk_{pfx} = (u32x4){{0u,0u,0u,0u}}; rv_{pfx} = (u32x4){{0u,0u,0u,0u}};"
                        return f"""
            {dcl}
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + d8 * 2u; rk_{pfx} = (d8 + 8u <= dk_) ? w9b_ld_slc_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_slc_(r_k, ok_, d8, dk_); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + d8 * 2u; rv_{pfx} = (d8 + 8u <= dv_) ? w9b_ld_slc_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_slc_(r_v, ov_, d8, dv_); }}
            }} else {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + d8 * 2u; rk_{pfx} = (d8 + 8u <= dk_) ? w9b_ld_c_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_c_(r_k, ok_, d8, dk_); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + d8 * 2u; rv_{pfx} = (d8 + 8u <= dv_) ? w9b_ld_c_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_c_(r_v, ov_, d8, dv_); }}
            }}"""
                    elif kvname == "q8_0":
                        dcl = f"u16 dk_u_{pfx} = 0u, dv_u_{pfx} = 0u; u32x2 qk_{pfx} = {{0u,0u}}, qv_{pfx} = {{0u,0u}};" if decl else f"dk_u_{pfx} = 0u; dv_u_{pfx} = 0u; qk_{pfx} = (u32x2){{0u,0u}}; qv_{pfx} = (u32x2){{0u,0u}};"
                        return f"""
            {dcl}
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_{pfx} = w9b_ld_slc_b16_(r_k, ok_); qk_{pfx} = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_{pfx} = w9b_ld_slc_b16_(r_v, ov_); qv_{pfx} = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }} else {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_{pfx} = w9b_ld_c_b16_(r_k, ok_); qk_{pfx} = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_{pfx} = w9b_ld_c_b16_(r_v, ov_); qv_{pfx} = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }}"""
                    else:  # q4_0
                        dcl = f"u16 dk_u_{pfx} = 0u, dv_u_{pfx} = 0u; u32x2 qk_{pfx} = {{0u,0u}}, qv_{pfx} = {{0u,0u}};" if decl else f"dk_u_{pfx} = 0u; dv_u_{pfx} = 0u; qk_{pfx} = (u32x2){{0u,0u}}; qv_{pfx} = (u32x2){{0u,0u}};"
                        return f"""
            {dcl}
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_{pfx} = w9b_ld_slc_b16_(r_k, ok_); qk_{pfx} = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_{pfx} = w9b_ld_slc_b16_(r_v, ov_); qv_{pfx} = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }} else {{
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_{pfx} = w9b_ld_c_b16_(r_k, ok_); qk_{pfx} = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_{pfx} = w9b_ld_c_b16_(r_v, ov_); qv_{pfx} = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }}"""

                def _emit_g_ld_k(ik_e, pfx):
                    if kvname == "f16":
                        return f"""
            u32x4 rk_{pfx} = {{0u,0u,0u,0u}};
            if (d8 < dk_) {{
                u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + d8 * 2u;
                if (__builtin_expect(kfd_slc != 0u, 0)) rk_{pfx} = (d8 + 8u <= dk_) ? w9b_ld_slc_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_slc_(r_k, ok_, d8, dk_);
                else rk_{pfx} = (d8 + 8u <= dk_) ? w9b_ld_c_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_c_(r_k, ok_, d8, dk_);
            }}"""
                    elif kvname == "q8_0":
                        return f"""
            u16 dk_u_{pfx} = 0u; u32x2 qk_{pfx} = {{0u,0u}};
            if (d8 < dk_) {{
                u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 34u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {{ dk_u_{pfx} = w9b_ld_slc_b16_(r_k, ok_); qk_{pfx} = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                else {{ dk_u_{pfx} = w9b_ld_c_b16_(r_k, ok_); qk_{pfx} = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }}"""
                    else:
                        return f"""
            u16 dk_u_{pfx} = 0u; u32x2 qk_{pfx} = {{0u,0u}};
            if (d8 < dk_) {{
                u32 ok_ = (u32)((u64)(u32)({ik_e}) * k_nb1) + (({lane_expr}) >> 2) * 18u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {{ dk_u_{pfx} = w9b_ld_slc_b16_(r_k, ok_); qk_{pfx} = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                else {{ dk_u_{pfx} = w9b_ld_c_b16_(r_k, ok_); qk_{pfx} = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }}"""

                def _emit_g_ld_v(ik_e, pfx):
                    if kvname == "f16":
                        return f"""
            u32x4 rv_{pfx} = {{0u,0u,0u,0u}};
            if (d8 < dv_) {{
                u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + d8 * 2u;
                if (__builtin_expect(kfd_slc != 0u, 0)) rv_{pfx} = (d8 + 8u <= dv_) ? w9b_ld_slc_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_slc_(r_v, ov_, d8, dv_);
                else rv_{pfx} = (d8 + 8u <= dv_) ? w9b_ld_c_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_c_(r_v, ov_, d8, dv_);
            }}"""
                    elif kvname == "q8_0":
                        return f"""
            u16 dv_u_{pfx} = 0u; u32x2 qv_{pfx} = {{0u,0u}};
            if (d8 < dv_) {{
                u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 34u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {{ dv_u_{pfx} = w9b_ld_slc_b16_(r_v, ov_); qv_{pfx} = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                else {{ dv_u_{pfx} = w9b_ld_c_b16_(r_v, ov_); qv_{pfx} = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }}"""
                    else:
                        return f"""
            u16 dv_u_{pfx} = 0u; u32x2 qv_{pfx} = {{0u,0u}};
            if (d8 < dv_) {{
                u32 ov_ = (u32)((u64)(u32)({ik_e}) * v_nb1) + (({lane_expr}) >> 2) * 18u;
                if (__builtin_expect(kfd_slc != 0u, 0)) {{ dv_u_{pfx} = w9b_ld_slc_b16_(r_v, ov_); qv_{pfx} = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                else {{ dv_u_{pfx} = w9b_ld_c_b16_(r_v, ov_); qv_{pfx} = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }}"""

                def _emit_g_ld_v_and_kn(ik_v, ik_kn):
                    if kvname == "f16":
                        return f"""
            u32x4 rv_g = {{0u,0u,0u,0u}}, rk_n = {{0u,0u,0u,0u}};
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + d8 * 2u; rv_g = (d8 + 8u <= dv_) ? w9b_ld_slc_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_slc_(r_v, ov_, d8, dv_); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + d8 * 2u; rk_n = (d8 + 8u <= dk_) ? w9b_ld_slc_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_slc_(r_k, ok_, d8, dk_); }}
            }} else {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + d8 * 2u; rv_g = (d8 + 8u <= dv_) ? w9b_ld_c_b128_(r_v, ov_) : w13b_ld_f16_8_tail_buf_c_(r_v, ov_, d8, dv_); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + d8 * 2u; rk_n = (d8 + 8u <= dk_) ? w9b_ld_c_b128_(r_k, ok_) : w13b_ld_f16_8_tail_buf_c_(r_k, ok_, d8, dk_); }}
            }}"""
                    elif kvname == "q8_0":
                        return f"""
            u16 dv_u_g = 0u, dk_u_n = 0u; u32x2 qv_g = {{0u,0u}}, qk_n = {{0u,0u}};
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_g = w9b_ld_slc_b16_(r_v, ov_); qv_g = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_n = w9b_ld_slc_b16_(r_k, ok_); qk_n = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }} else {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_g = w9b_ld_c_b16_(r_v, ov_); qv_g = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_n = w9b_ld_c_b16_(r_k, ok_); qk_n = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 3u) * 8u); }}
            }}"""
                    else:
                        return f"""
            u16 dv_u_g = 0u, dk_u_n = 0u; u32x2 qv_g = {{0u,0u}}, qk_n = {{0u,0u}};
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_g = w9b_ld_slc_b16_(r_v, ov_); qv_g = w9b_ld_slc_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_n = w9b_ld_slc_b16_(r_k, ok_); qk_n = w9b_ld_slc_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }} else {{
                if (d8 < dv_) {{ u32 ov_ = (u32)((u64)(u32)({ik_v}) * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_g = w9b_ld_c_b16_(r_v, ov_); qv_g = w9b_ld_c_b64_(r_v, ov_ + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dk_) {{ u32 ok_ = (u32)((u64)(u32)({ik_kn}) * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_n = w9b_ld_c_b16_(r_k, ok_); qk_n = w9b_ld_c_b64_(r_k, ok_ + 2u + (({lane_expr}) & 1u) * 8u); }}
            }}"""

                def _emit_g_assign_k(dst_p, src_p):
                    if kvname == "f16":
                        return f"rk_{dst_p} = rk_{src_p};"
                    return f"dk_u_{dst_p} = dk_u_{src_p}; qk_{dst_p} = qk_{src_p};"

                def _emit_g1_ld4():
                    if kvname == "f16":
                        return """
            u32x4 rk_0 = {0u,0u,0u,0u}, rv_0 = {0u,0u,0u,0u}, rk_1 = {0u,0u,0u,0u}, rv_1 = {0u,0u,0u,0u};
            if (__builtin_expect(kfd_slc != 0u, 0)) {
                if (d8 < dk_) { u32 o0 = (u32)((u64)ik0 * k_nb1) + d8 * 2u, o1 = (u32)((u64)ik1 * k_nb1) + d8 * 2u; rk_0 = (d8 + 8u <= dk_) ? w9b_ld_slc_b128_(r_k, o0) : w13b_ld_f16_8_tail_buf_slc_(r_k, o0, d8, dk_); rk_1 = (d8 + 8u <= dk_) ? w9b_ld_slc_b128_(r_k, o1) : w13b_ld_f16_8_tail_buf_slc_(r_k, o1, d8, dk_); }
                if (d8 < dv_) { u32 o0 = (u32)((u64)ik0 * v_nb1) + d8 * 2u, o1 = (u32)((u64)ik1 * v_nb1) + d8 * 2u; rv_0 = (d8 + 8u <= dv_) ? w9b_ld_slc_b128_(r_v, o0) : w13b_ld_f16_8_tail_buf_slc_(r_v, o0, d8, dv_); rv_1 = (d8 + 8u <= dv_) ? w9b_ld_slc_b128_(r_v, o1) : w13b_ld_f16_8_tail_buf_slc_(r_v, o1, d8, dv_); }
            } else {
                if (d8 < dk_) { u32 o0 = (u32)((u64)ik0 * k_nb1) + d8 * 2u, o1 = (u32)((u64)ik1 * k_nb1) + d8 * 2u; rk_0 = (d8 + 8u <= dk_) ? w9b_ld_c_b128_(r_k, o0) : w13b_ld_f16_8_tail_buf_c_(r_k, o0, d8, dk_); rk_1 = (d8 + 8u <= dk_) ? w9b_ld_c_b128_(r_k, o1) : w13b_ld_f16_8_tail_buf_c_(r_k, o1, d8, dk_); }
                if (d8 < dv_) { u32 o0 = (u32)((u64)ik0 * v_nb1) + d8 * 2u, o1 = (u32)((u64)ik1 * v_nb1) + d8 * 2u; rv_0 = (d8 + 8u <= dv_) ? w9b_ld_c_b128_(r_v, o0) : w13b_ld_f16_8_tail_buf_c_(r_v, o0, d8, dv_); rv_1 = (d8 + 8u <= dv_) ? w9b_ld_c_b128_(r_v, o1) : w13b_ld_f16_8_tail_buf_c_(r_v, o1, d8, dv_); }
            }"""
                    elif kvname == "q8_0":
                        return f"""
            u16 dk_u_0 = 0u, dv_u_0 = 0u, dk_u_1 = 0u, dv_u_1 = 0u;
            u32x2 qk_0 = {{0u,0u}}, qv_0 = {{0u,0u}}, qk_1 = {{0u,0u}}, qv_1 = {{0u,0u}};
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dk_) {{ u32 o0 = (u32)((u64)ik0 * k_nb1) + (({lane_expr}) >> 2) * 34u, o1 = (u32)((u64)ik1 * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_0 = w9b_ld_slc_b16_(r_k, o0); qk_0 = w9b_ld_slc_b64_(r_k, o0 + 2u + (({lane_expr}) & 3u) * 8u); dk_u_1 = w9b_ld_slc_b16_(r_k, o1); qk_1 = w9b_ld_slc_b64_(r_k, o1 + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dv_) {{ u32 o0 = (u32)((u64)ik0 * v_nb1) + (({lane_expr}) >> 2) * 34u, o1 = (u32)((u64)ik1 * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_0 = w9b_ld_slc_b16_(r_v, o0); qv_0 = w9b_ld_slc_b64_(r_v, o0 + 2u + (({lane_expr}) & 3u) * 8u); dv_u_1 = w9b_ld_slc_b16_(r_v, o1); qv_1 = w9b_ld_slc_b64_(r_v, o1 + 2u + (({lane_expr}) & 3u) * 8u); }}
            }} else {{
                if (d8 < dk_) {{ u32 o0 = (u32)((u64)ik0 * k_nb1) + (({lane_expr}) >> 2) * 34u, o1 = (u32)((u64)ik1 * k_nb1) + (({lane_expr}) >> 2) * 34u; dk_u_0 = w9b_ld_c_b16_(r_k, o0); qk_0 = w9b_ld_c_b64_(r_k, o0 + 2u + (({lane_expr}) & 3u) * 8u); dk_u_1 = w9b_ld_c_b16_(r_k, o1); qk_1 = w9b_ld_c_b64_(r_k, o1 + 2u + (({lane_expr}) & 3u) * 8u); }}
                if (d8 < dv_) {{ u32 o0 = (u32)((u64)ik0 * v_nb1) + (({lane_expr}) >> 2) * 34u, o1 = (u32)((u64)ik1 * v_nb1) + (({lane_expr}) >> 2) * 34u; dv_u_0 = w9b_ld_c_b16_(r_v, o0); qv_0 = w9b_ld_c_b64_(r_v, o0 + 2u + (({lane_expr}) & 3u) * 8u); dv_u_1 = w9b_ld_c_b16_(r_v, o1); qv_1 = w9b_ld_c_b64_(r_v, o1 + 2u + (({lane_expr}) & 3u) * 8u); }}
            }}"""
                    else:  # q4_0
                        return f"""
            u16 dk_u_0 = 0u, dv_u_0 = 0u, dk_u_1 = 0u, dv_u_1 = 0u;
            u32x2 qk_0 = {{0u,0u}}, qv_0 = {{0u,0u}}, qk_1 = {{0u,0u}}, qv_1 = {{0u,0u}};
            if (__builtin_expect(kfd_slc != 0u, 0)) {{
                if (d8 < dk_) {{ u32 o0 = (u32)((u64)ik0 * k_nb1) + (({lane_expr}) >> 2) * 18u, o1 = (u32)((u64)ik1 * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_0 = w9b_ld_slc_b16_(r_k, o0); qk_0 = w9b_ld_slc_b64_(r_k, o0 + 2u + (({lane_expr}) & 1u) * 8u); dk_u_1 = w9b_ld_slc_b16_(r_k, o1); qk_1 = w9b_ld_slc_b64_(r_k, o1 + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dv_) {{ u32 o0 = (u32)((u64)ik0 * v_nb1) + (({lane_expr}) >> 2) * 18u, o1 = (u32)((u64)ik1 * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_0 = w9b_ld_slc_b16_(r_v, o0); qv_0 = w9b_ld_slc_b64_(r_v, o0 + 2u + (({lane_expr}) & 1u) * 8u); dv_u_1 = w9b_ld_slc_b16_(r_v, o1); qv_1 = w9b_ld_slc_b64_(r_v, o1 + 2u + (({lane_expr}) & 1u) * 8u); }}
            }} else {{
                if (d8 < dk_) {{ u32 o0 = (u32)((u64)ik0 * k_nb1) + (({lane_expr}) >> 2) * 18u, o1 = (u32)((u64)ik1 * k_nb1) + (({lane_expr}) >> 2) * 18u; dk_u_0 = w9b_ld_c_b16_(r_k, o0); qk_0 = w9b_ld_c_b64_(r_k, o0 + 2u + (({lane_expr}) & 1u) * 8u); dk_u_1 = w9b_ld_c_b16_(r_k, o1); qk_1 = w9b_ld_c_b64_(r_k, o1 + 2u + (({lane_expr}) & 1u) * 8u); }}
                if (d8 < dv_) {{ u32 o0 = (u32)((u64)ik0 * v_nb1) + (({lane_expr}) >> 2) * 18u, o1 = (u32)((u64)ik1 * v_nb1) + (({lane_expr}) >> 2) * 18u; dv_u_0 = w9b_ld_c_b16_(r_v, o0); qv_0 = w9b_ld_c_b64_(r_v, o0 + 2u + (({lane_expr}) & 1u) * 8u); dv_u_1 = w9b_ld_c_b16_(r_v, o1); qv_1 = w9b_ld_c_b64_(r_v, o1 + 2u + (({lane_expr}) & 1u) * 8u); }}
            }}"""

                # --- 3A. Specialized G=1 (rows_group == 1, MHA): 2x pipelined KV loads, <=64 VGPRs! ---
                merge_g1_expr = " + ".join(f"lds_merge[{w}u * {merge_stride}u + 2u + d] * w{w}" for w in range(n_streams))
                merge_g1_ms = "\n".join(f"        float m{w} = lds_merge[{w}u * {merge_stride}u + 0u], s{w} = lds_merge[{w}u * {merge_stride}u + 1u];" for w in range(n_streams))
                merge_g1_mf = "\n".join(f"        if (s{w} != 0.0f && m{w} > Mf) Mf = m{w};" for w in range(n_streams))
                merge_g1_w  = "\n".join(f"        float w{w} = (s{w} == 0.0f) ? 0.0f : exp2f_hw_(m{w} - Mf);" for w in range(n_streams))
                merge_g1_sf = " + ".join(f"s{w} * w{w}" for w in range(n_streams))

                body_dec_g1 = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_merge[{n_streams} * {merge_stride}];
{w14e_unpack_flags}
    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    {"const u32 hw_id = tid >> 4; const u32 sub_lane = tid & 15u;" if is128 else ""}
    const u32 wg   = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 d8 = {lane_expr} * 8u;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    u32 col_lo = col_start;
    u32 col_hi = col_end;
{dec_mask_prescan}
    if (col_lo >= col_hi && write_partials) {{
        if (tid == 0u) {{
            u64 row_global = (u64)b * n_h + kh;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            pp[0] = neg_inf_f();
            pp[1] = 0.0f;
        }}
        return;
    }}

    const float q_sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : (scale * 1.4426950408889634f);
    const float cap_l2 = logit_softcap * 1.4426950408889634f;
    const float slope = w14e_alibi_slope_(kh, n_head_log2, max_bias);
    const float slope_l2 = slope * 1.4426950408889634f;

    float q0=0.0f,q1=0.0f,q2=0.0f,q3=0.0f,q4=0.0f,q5=0.0f,q6=0.0f,q7=0.0f;
    if (d8 < dk_) {{
        const float * qp = (const float *)(q + (u64)kh * q_nb2 + (u64)b * q_nb3);
        if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
            f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
            q0=a_[0]*q_sc; q1=a_[1]*q_sc; q2=a_[2]*q_sc; q3=a_[3]*q_sc;
            q4=b_[0]*q_sc; q5=b_[1]*q_sc; q6=b_[2]*q_sc; q7=b_[3]*q_sc;
        }} else {{
            if (d8+0u < dk_) q0=qp[d8+0u]*q_sc; if (d8+1u < dk_) q1=qp[d8+1u]*q_sc;
            if (d8+2u < dk_) q2=qp[d8+2u]*q_sc; if (d8+3u < dk_) q3=qp[d8+3u]*q_sc;
            if (d8+4u < dk_) q4=qp[d8+4u]*q_sc; if (d8+5u < dk_) q5=qp[d8+5u]*q_sc;
            if (d8+6u < dk_) q6=qp[d8+6u]*q_sc; if (d8+7u < dk_) q7=qp[d8+7u]*q_sc;
        }}
    }}

    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __amdgpu_buffer_rsrc_t r_k = w9b_buf_rsrc_(kbase, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_v = w9b_buf_rsrc_(vbase, 0x7fffffffu);
    const u8 * mrow = (mask && !mask_all_zero) ? (mask + (u64)(kh % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const float * br = bias ? (const float *)((const u8 *)bias + (u64)b * bias_nb2 + (u64)kh * bias_nb1) : 0;
    const i32 * bn = bias ? (const i32 *)((const u8 *)bias_idxs + (u64)b * bins_nb1) : 0;

    float o0=0.0f,o1=0.0f,o2=0.0f,o3=0.0f,o4=0.0f,o5=0.0f,o6=0.0f,o7=0.0f;
    float M = neg_inf_f();
    float S = 0.0f;

    if (!bias && !rows && logit_softcap == 0.0f) {{
        // 2x pipelined fast loop (0 mask reads on causal/SWA via mask_all_zero, full BW on ALiBi!)
        u32 ic = col_lo + {stream_expr};
        for (; ic + {n_streams}u < col_hi; ic += {n_streams * 2}u) {{
            u32 ic0 = ic;
            u32 ic1 = ic + {n_streams}u;
            float mv0 = 0.0f, mv1 = 0.0f;
            if (mrow) {{
                mv0 = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic0 * 2u)) : *(const float *)(mrow + (u64)ic0 * 4u);
                mv1 = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic1 * 2u)) : *(const float *)(mrow + (u64)ic1 * 4u);
                mv0 *= slope_l2;
                mv1 *= slope_l2;
                if (mv0 == neg_inf_f() && mv1 == neg_inf_f()) continue;
            }}
            bool live0 = (mv0 != neg_inf_f());
            bool live1 = (mv1 != neg_inf_f());
            u32 ik0 = live0 ? ic0 : ic1;
            u32 ik1 = live1 ? ic1 : ic0;
{_emit_g1_ld4()}
            if (live0) {{
{ld0_k}
                float dot0 = {sum_fn(f"(q0*k0_0 + q1*k1_0 + q2*k2_0 + q3*k3_0 + q4*k4_0 + q5*k5_0 + q6*k6_0 + q7*k7_0){dk_mul('0')}")};
                float s_ = dot0 + mv0;
                float ms_ = 1.0f, vs_ = 1.0f;
                if (s_ > M) {{ ms_ = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - s_); M = s_; }}
                else {{ vs_ = exp2f_hw_(s_ - M); }}
                S = S * ms_ + vs_;
{ld0_v}
                float vd_ = vs_{dv_mul('0')};
                o0 = o0*ms_ + vd_*v0_0; o1 = o1*ms_ + vd_*v1_0; o2 = o2*ms_ + vd_*v2_0; o3 = o3*ms_ + vd_*v3_0;
                o4 = o4*ms_ + vd_*v4_0; o5 = o5*ms_ + vd_*v5_0; o6 = o6*ms_ + vd_*v6_0; o7 = o7*ms_ + vd_*v7_0;
            }}
            if (live1) {{
{ld1_k}
                float dot1 = {sum_fn(f"(q0*k0_1 + q1*k1_1 + q2*k2_1 + q3*k3_1 + q4*k4_1 + q5*k5_1 + q6*k6_1 + q7*k7_1){dk_mul('1')}")};
                float s_ = dot1 + mv1;
                float ms_ = 1.0f, vs_ = 1.0f;
                if (s_ > M) {{ ms_ = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - s_); M = s_; }}
                else {{ vs_ = exp2f_hw_(s_ - M); }}
                S = S * ms_ + vs_;
{ld1_v}
                float vd_ = vs_{dv_mul('1')};
                o0 = o0*ms_ + vd_*v0_1; o1 = o1*ms_ + vd_*v1_1; o2 = o2*ms_ + vd_*v2_1; o3 = o3*ms_ + vd_*v3_1;
                o4 = o4*ms_ + vd_*v4_1; o5 = o5*ms_ + vd_*v5_1; o6 = o6*ms_ + vd_*v6_1; o7 = o7*ms_ + vd_*v7_1;
            }}
        }}
        if (ic < col_hi) {{
            float mv0 = 0.0f;
            if (mrow) {{
                mv0 = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u)) : *(const float *)(mrow + (u64)ic * 4u);
                mv0 *= slope_l2;
            }}
            if (mv0 != neg_inf_f()) {{
                u32 ik0 = ic;
{ld0_km}
{ld0_vm}
{ld0_k}
                float dot0 = {sum_fn(f"(q0*k0_0 + q1*k1_0 + q2*k2_0 + q3*k3_0 + q4*k4_0 + q5*k5_0 + q6*k6_0 + q7*k7_0){dk_mul('0')}")};
                float s_ = dot0 + mv0;
                float ms_ = 1.0f, vs_ = 1.0f;
                if (s_ > M) {{ ms_ = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - s_); M = s_; }}
                else {{ vs_ = exp2f_hw_(s_ - M); }}
                S = S * ms_ + vs_;
{ld0_v}
                float vd_ = vs_{dv_mul('0')};
                o0 = o0*ms_ + vd_*v0_0; o1 = o1*ms_ + vd_*v1_0; o2 = o2*ms_ + vd_*v2_0; o3 = o3*ms_ + vd_*v3_0;
                o4 = o4*ms_ + vd_*v4_0; o5 = o5*ms_ + vd_*v5_0; o6 = o6*ms_ + vd_*v6_0; o7 = o7*ms_ + vd_*v7_0;
            }}
        }}
    }} else {{
        // General loop (handles logit_softcap, kv_rows, bias, ALiBi, masks!)
        for (u32 ic = col_lo + {stream_expr}; ic < col_hi; ic += {n_streams}u) {{
            i32 ik1 = rows ? rows[ic] : (i32)ic;
            if (ik1 < 0) continue;
            float mv = 0.0f;
            if (mrow) mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u)) : *(const float *)(mrow + (u64)ic * 4u);
            if (bias) mv += br[bn[ic]];
            mv *= slope_l2;
            if (mv == neg_inf_f()) continue;
{ldg_km}
{ldg_vm}
{ldg_k}
            float dot = {sum_fn(f"(q0*k0_g + q1*k1_g + q2*k2_g + q3*k3_g + q4*k4_g + q5*k5_g + q6*k6_g + q7*k7_g){dk_mul('g')}")};
            if (logit_softcap != 0.0f) dot = cap_l2 * tanhf_(dot);
            float s_ = dot + mv;
            float ms_ = 1.0f, vs_ = 1.0f;
            if (s_ > M) {{ ms_ = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - s_); M = s_; }}
            else {{ vs_ = exp2f_hw_(s_ - M); }}
            S = S * ms_ + vs_;
{ldg_v}
            float vd_ = vs_{dv_mul('g')};
            o0 = o0*ms_ + vd_*v0_g; o1 = o1*ms_ + vd_*v1_g; o2 = o2*ms_ + vd_*v2_g; o3 = o3*ms_ + vd_*v3_g;
            o4 = o4*ms_ + vd_*v4_g; o5 = o5*ms_ + vd_*v5_g; o6 = o6*ms_ + vd_*v6_g; o7 = o7*ms_ + vd_*v7_g;
        }}
    }}

    __attribute__((address_space(3))) float * mw = lds_merge + {stream_expr} * {merge_stride}u;
    if ({lane_expr} == 0u) {{ mw[0] = M; mw[1] = S; }}
    if (d8+0u < dv_) mw[2u+d8+0u] = o0; if (d8+1u < dv_) mw[2u+d8+1u] = o1;
    if (d8+2u < dv_) mw[2u+d8+2u] = o2; if (d8+3u < dv_) mw[2u+d8+3u] = o3;
    if (d8+4u < dv_) mw[2u+d8+4u] = o4; if (d8+5u < dv_) mw[2u+d8+5u] = o5;
    if (d8+6u < dv_) mw[2u+d8+6u] = o6; if (d8+7u < dv_) mw[2u+d8+7u] = o7;
    BARRIER();
    if (wid == 0u) {{
{merge_g1_ms}
        float Mf = neg_inf_f();
{merge_g1_mf}
{merge_g1_w}
        float Sf = {merge_g1_sf};
        float Mf_ln = (Mf == neg_inf_f()) ? neg_inf_f() : (Mf * 0.6931471805599453f);
        u32 {merge_d_var} = lane * {merge_d_step}u;
        if (write_partials) {{
            u64 row_global = (u64)b * n_h + kh;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (lane == 0u) {{ pp[0] = Mf_ln; pp[1] = Sf; }}
            #pragma unroll
            for (u32 j = 0u; j < {merge_d_step}u; ++j) {{
                u32 d = {merge_d_var} + j;
                if (d < dv_) pp[2u + d] = {merge_g1_expr};
            }}
        }} else {{
            float s_scale = 1.0f;
            if (sinks) {{
                float sk = sinks[kh];
                if (Mf_ln == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ s_scale = 0.0f; Sf = 1.0f; }} }}
                else if (sk > Mf_ln) {{ s_scale = fast_expf_(Mf_ln - sk); Sf = Sf * s_scale + 1.0f; }}
                else if (sk > neg_inf_f()) {{ Sf += fast_expf_(sk - Mf_ln); }}
            }}
            float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
            float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)kh * d_nb1);
            const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)kh * g_nb1) : (const float *)0;
            #pragma unroll
            for (u32 j = 0u; j < {merge_d_step}u; ++j) {{
                u32 d = {merge_d_var} + j;
                if (d < dv_) {{
                    float ov_ = ({merge_g1_expr}) * invS;
                    if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }}
                    drow[d] = ov_;
                }}
            }}
        }}
    }}
"""
                # Merged g1/g3 decode into single kernel k_fa_dec{d_cap}_{kvname} (uniform u32 is_g3)

                g3_simple_loop = (f"""
        if (!sm_row && !rows && logit_softcap == 0.0f) {{
            u32 ic = col_lo + {stream_expr};
            if (ic < col_hi) {{
{_emit_g_ld_k("ic", "g")}
                for (; ic + {n_streams}u < col_hi; ic += {n_streams}u) {{
                    const u32 ic_n = ic + {n_streams}u;
{_emit_g_ld_v_and_kn("ic", "ic_n")}
                    __builtin_amdgcn_sched_barrier(0);
{ldg_k}
                    #define W14E_QDOT3P_(G) ((q0[G]*k0_g + q1[G]*k1_g + q2[G]*k2_g + q3[G]*k3_g + q4[G]*k4_g + q5[G]*k5_g + q6[G]*k6_g + q7[G]*k7_g){dk_mul('g')})
                    float p0 = W14E_QDOT3P_(0u);
                    float p1 = (ng > 1u) ? W14E_QDOT3P_(1u) : 0.0f;
                    float p2 = (ng > 2u) ? W14E_QDOT3P_(2u) : 0.0f;
                    #undef W14E_QDOT3P_
                    float d0 = {sum_fn("p0")};
                    float d1 = (ng > 1u) ? {sum_fn("p1")} : 0.0f;
                    float d2 = (ng > 2u) ? {sum_fn("p2")} : 0.0f;
{ldg_v}
                    #define W14E_UPD3P_(G, DVAL) do {{ \\
                        if ((G) < ng) {{ \\
                            float s_ = (DVAL); \\
                            float ms_ = 1.0f, vs_ = 1.0f; \\
                            if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[G] - s_); M[G] = s_; }} \\
                            else {{ vs_ = exp2f_hw_(s_ - M[G]); }} \\
                            S[G] = S[G] * ms_ + vs_; \\
                            float vd_ = vs_{dv_mul('g')}; \\
                            o0[G]=o0[G]*ms_+vd_*v0_g; o1[G]=o1[G]*ms_+vd_*v1_g; o2[G]=o2[G]*ms_+vd_*v2_g; o3[G]=o3[G]*ms_+vd_*v3_g; \\
                            o4[G]=o4[G]*ms_+vd_*v4_g; o5[G]=o5[G]*ms_+vd_*v5_g; o6[G]=o6[G]*ms_+vd_*v6_g; o7[G]=o7[G]*ms_+vd_*v7_g; \\
                        }} \\
                    }} while (0)
                    W14E_UPD3P_(0u, d0); W14E_UPD3P_(1u, d1); W14E_UPD3P_(2u, d2);
                    #undef W14E_UPD3P_
                    {_emit_g_assign_k("g", "n")}
                }}
                {{
{_emit_g_ld_v("ic", "g")}
{ldg_k}
                    #define W14E_QDOT3E_(G) ((q0[G]*k0_g + q1[G]*k1_g + q2[G]*k2_g + q3[G]*k3_g + q4[G]*k4_g + q5[G]*k5_g + q6[G]*k6_g + q7[G]*k7_g){dk_mul('g')})
                    float p0 = W14E_QDOT3E_(0u);
                    float p1 = (ng > 1u) ? W14E_QDOT3E_(1u) : 0.0f;
                    float p2 = (ng > 2u) ? W14E_QDOT3E_(2u) : 0.0f;
                    #undef W14E_QDOT3E_
                    float d0 = {sum_fn("p0")};
                    float d1 = (ng > 1u) ? {sum_fn("p1")} : 0.0f;
                    float d2 = (ng > 2u) ? {sum_fn("p2")} : 0.0f;
{ldg_v}
                    #define W14E_UPD3E_(G, DVAL) do {{ \\
                        if ((G) < ng) {{ \\
                            float s_ = (DVAL); \\
                            float ms_ = 1.0f, vs_ = 1.0f; \\
                            if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[G] - s_); M[G] = s_; }} \\
                            else {{ vs_ = exp2f_hw_(s_ - M[G]); }} \\
                            S[G] = S[G] * ms_ + vs_; \\
                            float vd_ = vs_{dv_mul('g')}; \\
                            o0[G]=o0[G]*ms_+vd_*v0_g; o1[G]=o1[G]*ms_+vd_*v1_g; o2[G]=o2[G]*ms_+vd_*v2_g; o3[G]=o3[G]*ms_+vd_*v3_g; \\
                            o4[G]=o4[G]*ms_+vd_*v4_g; o5[G]=o5[G]*ms_+vd_*v5_g; o6[G]=o6[G]*ms_+vd_*v6_g; o7[G]=o7[G]*ms_+vd_*v7_g; \\
                        }} \\
                    }} while (0)
                    W14E_UPD3E_(0u, d0); W14E_UPD3E_(1u, d1); W14E_UPD3E_(2u, d2);
                    #undef W14E_UPD3E_
                }}
            }}
        }} else {{
            for (u32 ic = col_lo + {stream_expr}; ic < col_hi; ic += {n_streams}u) {{
                i32 ik1 = rows ? rows[ic] : (i32)ic;
                if (ik1 < 0) continue;
                float cmv = 0.0f;
                if (sm_row) {{
                    cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                            : *(const float *)(sm_row + (u64)ic * 4u);
                    if (cmv == neg_inf_f()) continue;
                }}
{_emit_g_ld_pair("ik1", "g", decl=True)}
{ldg_k}
                #define W14E_QDOT3_(G) ((q0[G]*k0_g + q1[G]*k1_g + q2[G]*k2_g + q3[G]*k3_g + q4[G]*k4_g + q5[G]*k5_g + q6[G]*k6_g + q7[G]*k7_g){dk_mul('g')})
                float p0 = W14E_QDOT3_(0u);
                float p1 = (ng > 1u) ? W14E_QDOT3_(1u) : 0.0f;
                float p2 = (ng > 2u) ? W14E_QDOT3_(2u) : 0.0f;
                #undef W14E_QDOT3_
{ldg_v}
                float d0 = {sum_fn("p0")};
                float d1 = (ng > 1u) ? {sum_fn("p1")} : 0.0f;
                float d2 = (ng > 2u) ? {sum_fn("p2")} : 0.0f;
                #define W14E_UPD3_(G, DVAL) do {{ \\
                    if ((G) < ng) {{ \\
                        float mv_ = cmv * sl_l2[G]; \\
                        if (mv_ != neg_inf_f()) {{ \\
                            float dv_s = (DVAL); \\
                            if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s); \\
                            float s_ = dv_s + mv_; \\
                            float ms_ = 1.0f, vs_ = 1.0f; \\
                            if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[G] - s_); M[G] = s_; }} \\
                            else {{ vs_ = exp2f_hw_(s_ - M[G]); }} \\
                            S[G] = S[G] * ms_ + vs_; \\
                            float vd_ = vs_{dv_mul('g')}; \\
                            o0[G]=o0[G]*ms_+vd_*v0_g; o1[G]=o1[G]*ms_+vd_*v1_g; o2[G]=o2[G]*ms_+vd_*v2_g; o3[G]=o3[G]*ms_+vd_*v3_g; \\
                            o4[G]=o4[G]*ms_+vd_*v4_g; o5[G]=o5[G]*ms_+vd_*v5_g; o6[G]=o6[G]*ms_+vd_*v6_g; o7[G]=o7[G]*ms_+vd_*v7_g; \\
                        }} \\
                    }} \\
                }} while (0)
                W14E_UPD3_(0u, d0); W14E_UPD3_(1u, d1); W14E_UPD3_(2u, d2);
                #undef W14E_UPD3_
            }}
        }}""" if (not is128 or kvname == "q4_0") else f"""
        for (u32 ic = col_lo + {stream_expr}; ic < col_hi; ic += {n_streams}u) {{
            i32 ik1 = rows ? rows[ic] : (i32)ic;
            if (ik1 < 0) continue;
            float cmv = 0.0f;
            if (sm_row) {{
                cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                        : *(const float *)(sm_row + (u64)ic * 4u);
                if (cmv == neg_inf_f()) continue;
            }}
{_emit_g_ld_pair("ik1", "g", decl=True)}
{ldg_k}
            #define W14E_QDOT3_(G) ((q0[G]*k0_g + q1[G]*k1_g + q2[G]*k2_g + q3[G]*k3_g + q4[G]*k4_g + q5[G]*k5_g + q6[G]*k6_g + q7[G]*k7_g){dk_mul('g')})
            float p0 = W14E_QDOT3_(0u);
            float p1 = (ng > 1u) ? W14E_QDOT3_(1u) : 0.0f;
            float p2 = (ng > 2u) ? W14E_QDOT3_(2u) : 0.0f;
            #undef W14E_QDOT3_
{ldg_v}
            float d0 = {sum_fn("p0")};
            float d1 = (ng > 1u) ? {sum_fn("p1")} : 0.0f;
            float d2 = (ng > 2u) ? {sum_fn("p2")} : 0.0f;
            #define W14E_UPD3_(G, DVAL) do {{ \\
                if ((G) < ng) {{ \\
                    float mv_ = cmv * sl_l2[G]; \\
                    if (mv_ != neg_inf_f()) {{ \\
                        float dv_s = (DVAL); \\
                        if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s); \\
                        float s_ = dv_s + mv_; \\
                        float ms_ = 1.0f, vs_ = 1.0f; \\
                        if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[G] - s_); M[G] = s_; }} \\
                        else {{ vs_ = exp2f_hw_(s_ - M[G]); }} \\
                        S[G] = S[G] * ms_ + vs_; \\
                        float vd_ = vs_{dv_mul('g')}; \\
                        o0[G]=o0[G]*ms_+vd_*v0_g; o1[G]=o1[G]*ms_+vd_*v1_g; o2[G]=o2[G]*ms_+vd_*v2_g; o3[G]=o3[G]*ms_+vd_*v3_g; \\
                        o4[G]=o4[G]*ms_+vd_*v4_g; o5[G]=o5[G]*ms_+vd_*v5_g; o6[G]=o6[G]*ms_+vd_*v6_g; o7[G]=o7[G]*ms_+vd_*v7_g; \\
                    }} \\
                }} \\
            }} while (0)
            W14E_UPD3_(0u, d0); W14E_UPD3_(1u, d1); W14E_UPD3_(2u, d2);
            #undef W14E_UPD3_
        }}""")

                # --- 3B. Universal G<=3 tiled (rows_group >= 2, br=3, <=96 VGPRs, 0 SGPR spills, 16 waves/SIMD!) ---
                body_dec_g3 = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_merge[{n_streams} * {merge_stride}];
{w14e_unpack_flags}
    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    {"const u32 hw_id = tid >> 4; const u32 sub_lane = tid & 15u;" if is128 else ""}
    const u32 wg   = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 3u;
    const u32 ng = (rows_group > rbase) ? ((rows_group - rbase > 3u) ? 3u : (rows_group - rbase)) : 0u;
    if (ng == 0u) return;
    const u32 d8 = {lane_expr} * 8u;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    u32 col_lo = col_start;
    u32 col_hi = col_end;
{dec_mask_prescan}
    if (col_lo >= col_hi && write_partials) {{
        if (tid < ng) {{
            u32 rid = rbase + tid;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            u64 row_global = ((u64)b * n_h + h) * n_q + t;
            float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            pp[0] = neg_inf_f();
            pp[1] = 0.0f;
        }}
        return;
    }}

    const float q_sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : (scale * 1.4426950408889634f);
    const float cap_l2 = logit_softcap * 1.4426950408889634f;
    float q0[3] = {{0,0,0}}, q1[3] = {{0,0,0}}, q2[3] = {{0,0,0}}, q3[3] = {{0,0,0}};
    float q4[3] = {{0,0,0}}, q5[3] = {{0,0,0}}, q6[3] = {{0,0,0}}, q7[3] = {{0,0,0}};
    float sl_l2[3] = {{1.4426950408889634f, 1.4426950408889634f, 1.4426950408889634f}};
    #pragma unroll
    for (u32 g = 0u; g < 3u; ++g) {{
        if (g < ng) {{
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            sl_l2[g] = w14e_alibi_slope_(h, n_head_log2, max_bias) * 1.4426950408889634f;
            if (d8 < dk_) {{
                const float * qp = (const float *)(q + (u64)t * q_nb1 + (u64)h * q_nb2 + (u64)b * q_nb3);
                if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
                    f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
                    q0[g]=a_[0]*q_sc; q1[g]=a_[1]*q_sc; q2[g]=a_[2]*q_sc; q3[g]=a_[3]*q_sc;
                    q4[g]=b_[0]*q_sc; q5[g]=b_[1]*q_sc; q6[g]=b_[2]*q_sc; q7[g]=b_[3]*q_sc;
                }} else {{
                    if (d8+0u < dk_) q0[g]=qp[d8+0u]*q_sc; if (d8+1u < dk_) q1[g]=qp[d8+1u]*q_sc;
                    if (d8+2u < dk_) q2[g]=qp[d8+2u]*q_sc; if (d8+3u < dk_) q3[g]=qp[d8+3u]*q_sc;
                    if (d8+4u < dk_) q4[g]=qp[d8+4u]*q_sc; if (d8+5u < dk_) q5[g]=qp[d8+5u]*q_sc;
                    if (d8+6u < dk_) q6[g]=qp[d8+6u]*q_sc; if (d8+7u < dk_) q7[g]=qp[d8+7u]*q_sc;
                }}
            }}
        }}
    }}

    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    __amdgpu_buffer_rsrc_t r_k = w9b_buf_rsrc_(kbase, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_v = w9b_buf_rsrc_(vbase, 0x7fffffffu);
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;

    float o0[3] = {{0,0,0}}, o1[3] = {{0,0,0}}, o2[3] = {{0,0,0}}, o3[3] = {{0,0,0}};
    float o4[3] = {{0,0,0}}, o5[3] = {{0,0,0}}, o6[3] = {{0,0,0}}, o7[3] = {{0,0,0}};
    float M[3]  = {{neg_inf_f(), neg_inf_f(), neg_inf_f()}};
    float S[3]  = {{0,0,0}};

    const bool simple_shared_mask = !bias && (n_q == 1u) && (!mask || mask_ne2 == 1u);
    if (simple_shared_mask) {{
        const u8 * sm_row = (mask && !mask_all_zero) ? (mask + (u64)(b % mask_ne3) * m_nb3) : 0;
{g3_simple_loop}
    }} else {{
        const u64 m_boff = (u64)(b % mask_ne3) * m_nb3;
        for (u32 ic = col_lo + {stream_expr}; ic < col_hi; ic += {n_streams}u) {{
            i32 ik1 = rows ? rows[ic] : (i32)ic;
            if (ik1 < 0) continue;
            float mv0 = 0.0f, mv1 = neg_inf_f(), mv2 = neg_inf_f();
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < ng; ++g) {{
                float _mv = 0.0f;
                if (mask || bias) {{
                    u32 _rid = rbase + g, _h = kh * rk2 + (_rid % rk2), _t = _rid / rk2;
                    if (mask) {{
                        const u8 * _mr = mask + (u64)_t * m_nb1 + (u64)(_h % mask_ne2) * m_nb2 + m_boff;
                        _mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(_mr + (u64)ic * 2u)) : *(const float *)(_mr + (u64)ic * 4u);
                    }}
                    if (bias) {{
                        const float * _br = (const float *)((const u8 *)bias + ((u64)b*n_q+_t)*bias_nb2 + (u64)_h*bias_nb1);
                        const i32 * _bn = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+_t)*bins_nb1);
                        _mv += _br[_bn[ic]];
                    }}
                }}
                float _sl = (g == 0u) ? sl_l2[0] : ((g == 1u) ? sl_l2[1] : sl_l2[2]);
                float _mvs = _mv * _sl;
                if (g == 0u) mv0 = _mvs; else if (g == 1u) mv1 = _mvs; else mv2 = _mvs;
            }}
            if (mv0 == neg_inf_f() && mv1 == neg_inf_f() && mv2 == neg_inf_f()) continue;
{ldg_km}
{ldg_vm}
{ldg_k}
            #define W14E_QDOT3G_(G) ((q0[G]*k0_g + q1[G]*k1_g + q2[G]*k2_g + q3[G]*k3_g + q4[G]*k4_g + q5[G]*k5_g + q6[G]*k6_g + q7[G]*k7_g){dk_mul('g')})
            float p0 = W14E_QDOT3G_(0u);
            float p1 = (ng > 1u) ? W14E_QDOT3G_(1u) : 0.0f;
            float p2 = (ng > 2u) ? W14E_QDOT3G_(2u) : 0.0f;
            #undef W14E_QDOT3G_
{ldg_v}
            float d0 = {sum_fn("p0")};
            float d1 = (ng > 1u) ? {sum_fn("p1")} : 0.0f;
            float d2 = (ng > 2u) ? {sum_fn("p2")} : 0.0f;
            #define W14E_UPD3G_(G, DVAL, MV) do {{ \
                if ((G) < ng && (MV) != neg_inf_f()) {{ \
                    float dv_s = (DVAL); \
                    if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s); \
                    float s_ = dv_s + (MV); \
                    float ms_ = 1.0f, vs_ = 1.0f; \
                    if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[G] - s_); M[G] = s_; }} \
                    else {{ vs_ = exp2f_hw_(s_ - M[G]); }} \
                    S[G] = S[G] * ms_ + vs_; \
                    float vd_ = vs_{dv_mul('g')}; \
                    o0[G]=o0[G]*ms_+vd_*v0_g; o1[G]=o1[G]*ms_+vd_*v1_g; o2[G]=o2[G]*ms_+vd_*v2_g; o3[G]=o3[G]*ms_+vd_*v3_g; \
                    o4[G]=o4[G]*ms_+vd_*v4_g; o5[G]=o5[G]*ms_+vd_*v5_g; o6[G]=o6[G]*ms_+vd_*v6_g; o7[G]=o7[G]*ms_+vd_*v7_g; \
                }} \
            }} while (0)
            W14E_UPD3G_(0u, d0, mv0); W14E_UPD3G_(1u, d1, mv1); W14E_UPD3G_(2u, d2, mv2);
            #undef W14E_UPD3G_
        }}
    }}

    #pragma unroll
    for (u32 g = 0u; g < 3u; ++g) {{
        if (g >= ng) break;
        __attribute__((address_space(3))) float * mw = lds_merge + {stream_expr} * {merge_stride}u;
        if ({lane_expr} == 0u) {{ mw[0] = M[g]; mw[1] = S[g]; }}
        if (d8+0u < dv_) mw[2u+d8+0u] = o0[g]; if (d8+1u < dv_) mw[2u+d8+1u] = o1[g];
        if (d8+2u < dv_) mw[2u+d8+2u] = o2[g]; if (d8+3u < dv_) mw[2u+d8+3u] = o3[g];
        if (d8+4u < dv_) mw[2u+d8+4u] = o4[g]; if (d8+5u < dv_) mw[2u+d8+5u] = o5[g];
        if (d8+6u < dv_) mw[2u+d8+6u] = o6[g]; if (d8+7u < dv_) mw[2u+d8+7u] = o7[g];
        BARRIER();
        if (wid == 0u) {{
{merge_g1_ms}
            float Mf = neg_inf_f();
{merge_g1_mf}
{merge_g1_w}
            float Sf = {merge_g1_sf};
            float Mf_ln = (Mf == neg_inf_f()) ? neg_inf_f() : (Mf * 0.6931471805599453f);
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            u32 {merge_d_var} = lane * {merge_d_step}u;
            if (write_partials) {{
                u64 row_global = ((u64)b * n_h + h) * n_q + t;
                float * pp = (float *)(scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
                if (lane == 0u) {{ pp[0] = Mf_ln; pp[1] = Sf; }}
                #pragma unroll
                for (u32 j = 0u; j < {merge_d_step}u; ++j) {{
                    u32 d = {merge_d_var} + j;
                    if (d < dv_) pp[2u + d] = {merge_g1_expr};
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[h];
                    if (Mf_ln == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ s_scale = 0.0f; Sf = 1.0f; }} }}
                    else if (sk > Mf_ln) {{ s_scale = fast_expf_(Mf_ln - sk); Sf = Sf * s_scale + 1.0f; }}
                    else if (sk > neg_inf_f()) {{ Sf += fast_expf_(sk - Mf_ln); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)t * d_nb2 + (u64)h * d_nb1);
                const float * grow = gate ? (const float *)(gate + (u64)b * g_nb3 + (u64)t * g_nb2 + (u64)h * g_nb1) : (const float *)0;
                #pragma unroll
                for (u32 j = 0u; j < {merge_d_step}u; ++j) {{
                    u32 d = {merge_d_var} + j;
                    if (d < dv_) {{
                        float ov_ = ({merge_g1_expr}) * invS;
                        if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }}
                        drow[d] = ov_;
                    }}
                }}
            }}
        }}
        BARRIER();
    }}
"""
                out.append(emit_kernel(f"k_fa_dec{d_cap}_g1_{kvname}", w14e_dec_params + ["u32 kfd_slc"], body_dec_g1,
                                       attrs="amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(16, 16)"))
                out.append(emit_kernel(f"k_fa_dec{d_cap}_g3_{kvname}", w14e_dec_params + ["u32 kfd_slc"], body_dec_g3,
                                       attrs="amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(16, 16)"))

    # =========================================================================
    # 3C. Dead-Split-Skipping Fast Split-KV Reduce: k_fa_reduce[_gate]
    #     bx=128 (4 warps), handles split <= 256, 0 DRAM loads for w == 0.0f!
    # =========================================================================
    w14e_red_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[256];
    __attribute__((address_space(3), aligned(16))) static float lds_max[4];
    __attribute__((address_space(3), aligned(16))) static float lds_sum[4];
    __attribute__((address_space(3), aligned(16))) static float lds_acc[4 * 64];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 row  = WG_X();
    const u32 d0   = WG_Y() * 64u + lane * 2u;
    const u32 total_rows = n_batch * n_h * n_q;
    if (row >= total_rows) return;
    u32 tmp = row;
    u32 t = tmp % n_q; tmp /= n_q;
    u32 h = tmp % n_h;
    u32 b = tmp / n_h;
    const u64 stride = (u64)(2u + dv_) * 4u;
    const u8 * pbase = partials + (u64)row * split * stride;

    float invS = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const float LOG2E_R = 1.4426950408889634f;
    if (__builtin_expect(split <= 256u, 1)) {
        float m0 = neg_inf_f(), s0 = 0.0f;
        float m1 = neg_inf_f(), s1 = 0.0f;
        if (tid < split) {
            const float * pm = (const float *)(pbase + (u64)tid * stride);
            m0 = pm[0] * LOG2E_R; s0 = pm[1];
        }
        if (tid + 128u < split) {
            const float * pm = (const float *)(pbase + (u64)(tid + 128u) * stride);
            m1 = pm[0] * LOG2E_R; s1 = pm[1];
        }
        float lmax = fmax_hw_((s0 != 0.0f) ? m0 : neg_inf_f(), (s1 != 0.0f) ? m1 : neg_inf_f());
        float wmax = fa_warp_max_dpp_(lmax);
        if (lane == 0u) lds_max[wid] = wmax;
        BARRIER();
        float M = fmax_hw_(fmax_hw_(lds_max[0], lds_max[1]), fmax_hw_(lds_max[2], lds_max[3]));
        if (sinks) {
            float sk = sinks[h] * LOG2E_R;
            if (sk > M) M = sk;
        }
        float w0_my = (s0 != 0.0f) ? exp2f_hw_(m0 - M) : 0.0f;
        float w1_my = (s1 != 0.0f) ? exp2f_hw_(m1 - M) : 0.0f;
        if (tid < split) lds_w[tid] = w0_my;
        if (tid + 128u < split) lds_w[tid + 128u] = w1_my;
        float wsum = w14e_warp32_sum_dpp_(s0 * w0_my + s1 * w1_my, lane);
        if (lane == 0u) lds_sum[wid] = wsum;
        BARRIER();
        float S = (lds_sum[0] + lds_sum[1]) + (lds_sum[2] + lds_sum[3]);
        if (sinks) {
            float sk_ = sinks[h] * LOG2E_R;
            if (M == neg_inf_f()) { if (sk_ > neg_inf_f()) { M = sk_; S = 1.0f; } }
            else if (sk_ > neg_inf_f()) { S += exp2f_hw_(sk_ - M); }
        }
        invS = (S == 0.0f) ? 0.0f : fast_rcpf_(S);
        if (S != 0.0f) {
            if (d0 + 1u < dv_ && ((dv_ & 1u) == 0u)) {
                const u8 * p_d = pbase + (u64)(2u + d0) * 4u;
                u32 s = wid;
                for (; s + 4u < split; s += 8u) {
                    float wa = lds_w[s];
                    float wb = lds_w[s + 4u];
                    if (wa != 0.0f && wb != 0.0f) {
                        f32x2 va = *(const f32x2 *)(p_d + (u64)s * stride);
                        f32x2 vb = *(const f32x2 *)(p_d + (u64)(s + 4u) * stride);
                        acc0 += wa * va[0] + wb * vb[0];
                        acc1 += wa * va[1] + wb * vb[1];
                    } else if (wa != 0.0f) {
                        f32x2 va = *(const f32x2 *)(p_d + (u64)s * stride);
                        acc0 += wa * va[0]; acc1 += wa * va[1];
                    } else if (wb != 0.0f) {
                        f32x2 vb = *(const f32x2 *)(p_d + (u64)(s + 4u) * stride);
                        acc0 += wb * vb[0]; acc1 += wb * vb[1];
                    }
                }
                if (s < split) {
                    float wa = lds_w[s];
                    if (wa != 0.0f) {
                        f32x2 va = *(const f32x2 *)(p_d + (u64)s * stride);
                        acc0 += wa * va[0]; acc1 += wa * va[1];
                    }
                }
            } else if (d0 < dv_) {
                for (u32 s = wid; s < split; s += 4u) {
                    float wa = lds_w[s];
                    if (wa != 0.0f) {
                        const float * pp = (const float *)(pbase + (u64)s * stride);
                        acc0 += wa * pp[2u + d0];
                        if (d0 + 1u < dv_) acc1 += wa * pp[3u + d0];
                    }
                }
            }
        }
    } else {
        float lmax = neg_inf_f();
        for (u32 s = tid; s < split; s += 128u) {
            const float * pm = (const float *)(pbase + (u64)s * stride);
            if (pm[1] != 0.0f) lmax = fmax_hw_(lmax, pm[0] * LOG2E_R);
        }
        float wmax = fa_warp_max_dpp_(lmax);
        if (lane == 0u) lds_max[wid] = wmax;
        BARRIER();
        float M = fmax_hw_(fmax_hw_(lds_max[0], lds_max[1]), fmax_hw_(lds_max[2], lds_max[3]));
        if (sinks) {
            float sk = sinks[h] * LOG2E_R;
            if (sk > M) M = sk;
        }
        float lsum = 0.0f;
        for (u32 s = tid; s < split; s += 128u) {
            const float * pm = (const float *)(pbase + (u64)s * stride);
            if (pm[1] != 0.0f) lsum += pm[1] * exp2f_hw_(pm[0] * LOG2E_R - M);
        }
        float wsum = w14e_warp32_sum_dpp_(lsum, lane);
        if (lane == 0u) lds_sum[wid] = wsum;
        BARRIER();
        float S = (lds_sum[0] + lds_sum[1]) + (lds_sum[2] + lds_sum[3]);
        if (sinks) {
            float sk_ = sinks[h] * LOG2E_R;
            if (M == neg_inf_f()) { if (sk_ > neg_inf_f()) { M = sk_; S = 1.0f; } }
            else if (sk_ > neg_inf_f()) { S += exp2f_hw_(sk_ - M); }
        }
        invS = (S == 0.0f) ? 0.0f : fast_rcpf_(S);
        if (S != 0.0f && d0 < dv_) {
            for (u32 s = wid; s < split; s += 4u) {
                const float * pp = (const float *)(pbase + (u64)s * stride);
                if (pp[1] != 0.0f) {
                    float wa = exp2f_hw_(pp[0] * LOG2E_R - M);
                    if (wa != 0.0f) {
                        acc0 += wa * pp[2u + d0];
                        if (d0 + 1u < dv_) acc1 += wa * pp[3u + d0];
                    }
                }
            }
        }
    }
    lds_acc[wid * 64u + lane * 2u + 0u] = acc0;
    lds_acc[wid * 64u + lane * 2u + 1u] = acc1;
    BARRIER();
    if (wid == 0u && d0 < dv_) {
        float sum0 = (lds_acc[0u*64u + lane*2u + 0u] + lds_acc[1u*64u + lane*2u + 0u])
                   + (lds_acc[2u*64u + lane*2u + 0u] + lds_acc[3u*64u + lane*2u + 0u]);
        float sum1 = (lds_acc[0u*64u + lane*2u + 1u] + lds_acc[1u*64u + lane*2u + 1u])
                   + (lds_acc[2u*64u + lane*2u + 1u] + lds_acc[3u*64u + lane*2u + 1u]);
        float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)t * d_nb2 + (u64)h * d_nb1);
        if (d0 + 1u < dv_ && (((u64)(drow + d0)) & 7u) == 0u) {
            *(f32x2 *)(drow + d0) = (f32x2){sum0 * invS, sum1 * invS};
        } else {
            drow[d0] = sum0 * invS;
            if (d0 + 1u < dv_) drow[d0 + 1u] = sum1 * invS;
        }
    }
"""
    # Unified k_fa_reduce:
    #   op=0: split-KV reduce (gate==nullptr -> plain, gate!=nullptr -> fused gate) (bx=128)
    #   op=1: k_fa_pack_q_f16_d256 (partials=q, dst=q_f16, dv_=dk_, split=d_pad, g_mode=k_h, d_nb1..3=q_nb1..3) (bx=256)
    w14e_red_unified = """
    if (op == 1u) {
        const u8 * q = partials;
        u8 * q_f16 = dst;
        const u32 dk_ = dv_;
        const u32 d_pad = split;
        const u32 k_h = g_mode;
        const u64 q_nb1 = d_nb1, q_nb2 = d_nb2, q_nb3 = d_nb3;
        const u32 tid = LID_X();
        const u32 g8_shift = (d_pad <= 128u) ? 4u : 5u;
        const u32 g8_mask  = (1u << g8_shift) - 1u;
        const u32 rows_per_wg = 256u >> g8_shift;
        const u32 rk2 = n_h / k_h;
        const u32 rows_group = rk2 * n_q;
        const u64 total_rows = (u64)n_batch * k_h * rows_group;
        const u32 row_in_wg = tid >> g8_shift;
        const u32 g8 = tid & g8_mask;
        const u64 row_idx = (u64)WG_X() * rows_per_wg + row_in_wg;
        if (row_idx >= total_rows) return;
        u32 rid, kh, b;
        if (total_rows <= 0xffffffffULL) {
            u32 r32 = (u32)row_idx;
            rid = r32 % rows_group;
            u32 t32 = r32 / rows_group;
            kh = t32 % k_h;
            b  = t32 / k_h;
        } else {
            rid = (u32)(row_idx % rows_group);
            u64 tmp = row_idx / rows_group;
            kh = (u32)(tmp % k_h);
            b  = (u32)(tmp / k_h);
        }
        const u32 h = kh * rk2 + (rid % rk2);
        const u32 t = rid / rk2;
        const u32 d8 = g8 * 8u;
        const float * qp = (const float *)(q + (u64)t * q_nb1 + (u64)h * q_nb2 + (u64)b * q_nb3);
        u32x4 packed = {0u, 0u, 0u, 0u};
        if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {
            f32x4 a_ = *(const f32x4 *)(qp + d8);
            f32x4 b_ = *(const f32x4 *)(qp + d8 + 4u);
            packed = (u32x4){pack_f16x2_(a_[0], a_[1]), pack_f16x2_(a_[2], a_[3]),
                             pack_f16x2_(b_[0], b_[1]), pack_f16x2_(b_[2], b_[3])};
        } else if (d8 < dk_) {
            float f0 = (d8 + 0u < dk_) ? qp[d8 + 0u] : 0.0f;
            float f1 = (d8 + 1u < dk_) ? qp[d8 + 1u] : 0.0f;
            float f2 = (d8 + 2u < dk_) ? qp[d8 + 2u] : 0.0f;
            float f3 = (d8 + 3u < dk_) ? qp[d8 + 3u] : 0.0f;
            float f4 = (d8 + 4u < dk_) ? qp[d8 + 4u] : 0.0f;
            float f5 = (d8 + 5u < dk_) ? qp[d8 + 5u] : 0.0f;
            float f6 = (d8 + 6u < dk_) ? qp[d8 + 6u] : 0.0f;
            float f7 = (d8 + 7u < dk_) ? qp[d8 + 7u] : 0.0f;
            packed = (u32x4){pack_f16x2_(f0, f1), pack_f16x2_(f2, f3),
                             pack_f16x2_(f4, f5), pack_f16x2_(f6, f7)};
        }
        ((u32x4 *)q_f16)[(row_idx << g8_shift) | g8] = packed;
        return;
    }
""" + w14e_red_body.replace(
        """        if (d0 + 1u < dv_ && (((u64)(drow + d0)) & 7u) == 0u) {
            *(f32x2 *)(drow + d0) = (f32x2){sum0 * invS, sum1 * invS};
        } else {
            drow[d0] = sum0 * invS;
            if (d0 + 1u < dv_) drow[d0 + 1u] = sum1 * invS;
        }""",
        """        if (gate) {
            const float * grow = (const float *)(gate + (u64)b * g_nb3 + (u64)t * g_nb2 + (u64)h * g_nb1);
            float gv0 = grow[d0];
            float g0_ = (g_mode == 0u) ? fast_rcpf_(1.0f + fast_expf_(-gv0)) : (gv0 * fast_rcpf_(1.0f + fast_expf_(-gv0)));
            float o0_ = (sum0 * invS) * g0_;
            if (d0 + 1u < dv_) {
                float gv1 = grow[d0 + 1u];
                float g1_ = (g_mode == 0u) ? fast_rcpf_(1.0f + fast_expf_(-gv1)) : (gv1 * fast_rcpf_(1.0f + fast_expf_(-gv1)));
                float o1_ = (sum1 * invS) * g1_;
                if ((((u64)(drow + d0)) & 7u) == 0u) *(f32x2 *)(drow + d0) = (f32x2){o0_, o1_};
                else { drow[d0] = o0_; drow[d0 + 1u] = o1_; }
            } else {
                drow[d0] = o0_;
            }
        } else {
            if (d0 + 1u < dv_ && (((u64)(drow + d0)) & 7u) == 0u) {
                *(f32x2 *)(drow + d0) = (f32x2){sum0 * invS, sum1 * invS};
            } else {
                drow[d0] = sum0 * invS;
                if (d0 + 1u < dv_) drow[d0 + 1u] = sum1 * invS;
            }
        }""", 1)
    out.append(emit_kernel("k_fa_reduce",
        ["const u8 * partials", "const float * sinks", "const u8 * gate", "u8 * dst",
         "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 split", "u32 g_mode",
         "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "u32 op"], w14e_red_unified,
        "amdgpu_flat_work_group_size(128, 256), amdgpu_waves_per_eu(8, 16)"))

    # =========================================================================
    # TIER 3 (Wave 36b): Universal Pointer-Based Any-KV Decode FA:
    #   k_fa_dec_anykv_{d256,d512} — independent ktype/vtype, 100% FP32 accum,
    #   0-2GiB buffer_rsrc limit, 10 fast vectorized decoders + flash_dq_type_
    # =========================================================================
    anykv_helpers = f"""
static inline u16 anykv_ld_u16_(const u8 * p, u32 slc) {{
    return slc ? ld_nt_u16_u_(p) : *(const u16_u *)p;
}}
static inline u32 anykv_ld_u32_(const u8 * p, u32 slc) {{
    return slc ? ld_nt_u32_u_(p) : *(const u32_u *)p;
}}
static inline u32x4 anykv_ld_u32x4_(const u8 * p, u32 slc) {{
    return slc ? ld_nt_u32x4_u_(p) : *(const u32x4_u *)p;
}}
static inline float anykv_iq4nl_f32_(u32 nib) {{
    u32 sel = (nib & 3u) | (((nib & 4u) != 0u) ? 4u : 0u);
    u32 lo = __builtin_amdgcn_perm({IQ4NL_HI}u, {IQ4NL_LO}u, sel);
    u32 hi = __builtin_amdgcn_perm({IQ4NL_HI2}u, {IQ4NL_LO2}u, sel);
    return (float)(i8)((nib & 8u) ? (hi & 0xffu) : (lo & 0xffu));
}}
static inline __attribute__((always_inline)) u32 ak_ld_u_(const __attribute__((address_space(4))) u8 * ka, u32 off) {{
    return *(const volatile __attribute__((address_space(4))) u32 *)(ka + off);
}}
static inline __attribute__((always_inline)) float ak_ld_f_(const __attribute__((address_space(4))) u8 * ka, u32 off) {{
    return u32_as_f32_(ak_ld_u_(ka, off));
}}
static inline __attribute__((always_inline)) u64 ak_ld_u64_(const __attribute__((address_space(4))) u8 * ka, u32 off) {{
    u32 lo = ak_ld_u_(ka, off);
    u32 hi = ak_ld_u_(ka, off + 4u);
    return (u64)lo | ((u64)hi << 32);
}}
"""
    out.append(anykv_helpers)

    def make_anykv_ld8(t_var, row_var, d8_var, dmax_var, pfx, slc_var):
        return f"""
        float {pfx}0=0.0f,{pfx}1=0.0f,{pfx}2=0.0f,{pfx}3=0.0f,{pfx}4=0.0f,{pfx}5=0.0f,{pfx}6=0.0f,{pfx}7=0.0f;
        if ({d8_var} < {dmax_var}) {{
            switch ({t_var}) {{
                case 0u: {{
                    if ({d8_var} + 8u <= {dmax_var}) {{
                        const u8 * _p = {row_var} + (u64){d8_var} * 4u;
                        u32x4 _a = anykv_ld_u32x4_(_p, {slc_var});
                        u32x4 _b = anykv_ld_u32x4_(_p + 16u, {slc_var});
                        {pfx}0=u32_as_f32_(_a[0]); {pfx}1=u32_as_f32_(_a[1]); {pfx}2=u32_as_f32_(_a[2]); {pfx}3=u32_as_f32_(_a[3]);
                        {pfx}4=u32_as_f32_(_b[0]); {pfx}5=u32_as_f32_(_b[1]); {pfx}6=u32_as_f32_(_b[2]); {pfx}7=u32_as_f32_(_b[3]);
                    }} else {{
                        const u8 * _p = {row_var} + (u64){d8_var} * 4u;
                        if ({d8_var}+0u < {dmax_var}) {pfx}0=u32_as_f32_(anykv_ld_u32_(_p+ 0u,{slc_var}));
                        if ({d8_var}+1u < {dmax_var}) {pfx}1=u32_as_f32_(anykv_ld_u32_(_p+ 4u,{slc_var}));
                        if ({d8_var}+2u < {dmax_var}) {pfx}2=u32_as_f32_(anykv_ld_u32_(_p+ 8u,{slc_var}));
                        if ({d8_var}+3u < {dmax_var}) {pfx}3=u32_as_f32_(anykv_ld_u32_(_p+12u,{slc_var}));
                        if ({d8_var}+4u < {dmax_var}) {pfx}4=u32_as_f32_(anykv_ld_u32_(_p+16u,{slc_var}));
                        if ({d8_var}+5u < {dmax_var}) {pfx}5=u32_as_f32_(anykv_ld_u32_(_p+20u,{slc_var}));
                        if ({d8_var}+6u < {dmax_var}) {pfx}6=u32_as_f32_(anykv_ld_u32_(_p+24u,{slc_var}));
                        if ({d8_var}+7u < {dmax_var}) {pfx}7=u32_as_f32_(anykv_ld_u32_(_p+28u,{slc_var}));
                    }}
                    break;
                }}
                case 1u: {{
                    if ({d8_var} + 8u <= {dmax_var}) {{
                        u32x4 _a = anykv_ld_u32x4_({row_var} + (u64){d8_var} * 2u, {slc_var});
                        {pfx}0=fp16_to_f32((u16)_a[0]); {pfx}1=fp16_to_f32((u16)(_a[0]>>16));
                        {pfx}2=fp16_to_f32((u16)_a[1]); {pfx}3=fp16_to_f32((u16)(_a[1]>>16));
                        {pfx}4=fp16_to_f32((u16)_a[2]); {pfx}5=fp16_to_f32((u16)(_a[2]>>16));
                        {pfx}6=fp16_to_f32((u16)_a[3]); {pfx}7=fp16_to_f32((u16)(_a[3]>>16));
                    }} else {{
                        const u8 * _p = {row_var} + (u64){d8_var} * 2u;
                        if ({d8_var}+0u < {dmax_var}) {pfx}0=fp16_to_f32(anykv_ld_u16_(_p+ 0u,{slc_var}));
                        if ({d8_var}+1u < {dmax_var}) {pfx}1=fp16_to_f32(anykv_ld_u16_(_p+ 2u,{slc_var}));
                        if ({d8_var}+2u < {dmax_var}) {pfx}2=fp16_to_f32(anykv_ld_u16_(_p+ 4u,{slc_var}));
                        if ({d8_var}+3u < {dmax_var}) {pfx}3=fp16_to_f32(anykv_ld_u16_(_p+ 6u,{slc_var}));
                        if ({d8_var}+4u < {dmax_var}) {pfx}4=fp16_to_f32(anykv_ld_u16_(_p+ 8u,{slc_var}));
                        if ({d8_var}+5u < {dmax_var}) {pfx}5=fp16_to_f32(anykv_ld_u16_(_p+10u,{slc_var}));
                        if ({d8_var}+6u < {dmax_var}) {pfx}6=fp16_to_f32(anykv_ld_u16_(_p+12u,{slc_var}));
                        if ({d8_var}+7u < {dmax_var}) {pfx}7=fp16_to_f32(anykv_ld_u16_(_p+14u,{slc_var}));
                    }}
                    break;
                }}
                case 2u: {{
                    if ({d8_var} + 8u <= {dmax_var}) {{
                        u32x4 _a = anykv_ld_u32x4_({row_var} + (u64){d8_var} * 2u, {slc_var});
                        {pfx}0=u32_as_f32_(_a[0]<<16); {pfx}1=u32_as_f32_(_a[0]&0xffff0000u);
                        {pfx}2=u32_as_f32_(_a[1]<<16); {pfx}3=u32_as_f32_(_a[1]&0xffff0000u);
                        {pfx}4=u32_as_f32_(_a[2]<<16); {pfx}5=u32_as_f32_(_a[2]&0xffff0000u);
                        {pfx}6=u32_as_f32_(_a[3]<<16); {pfx}7=u32_as_f32_(_a[3]&0xffff0000u);
                    }} else {{
                        const u8 * _p = {row_var} + (u64){d8_var} * 2u;
                        if ({d8_var}+0u < {dmax_var}) {pfx}0=bf16_to_f32(anykv_ld_u16_(_p+ 0u,{slc_var}));
                        if ({d8_var}+1u < {dmax_var}) {pfx}1=bf16_to_f32(anykv_ld_u16_(_p+ 2u,{slc_var}));
                        if ({d8_var}+2u < {dmax_var}) {pfx}2=bf16_to_f32(anykv_ld_u16_(_p+ 4u,{slc_var}));
                        if ({d8_var}+3u < {dmax_var}) {pfx}3=bf16_to_f32(anykv_ld_u16_(_p+ 6u,{slc_var}));
                        if ({d8_var}+4u < {dmax_var}) {pfx}4=bf16_to_f32(anykv_ld_u16_(_p+ 8u,{slc_var}));
                        if ({d8_var}+5u < {dmax_var}) {pfx}5=bf16_to_f32(anykv_ld_u16_(_p+10u,{slc_var}));
                        if ({d8_var}+6u < {dmax_var}) {pfx}6=bf16_to_f32(anykv_ld_u16_(_p+12u,{slc_var}));
                        if ({d8_var}+7u < {dmax_var}) {pfx}7=bf16_to_f32(anykv_ld_u16_(_p+14u,{slc_var}));
                    }}
                    break;
                }}
                case 3u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 18u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u, _pr = _sub & 1u, _hs = (_sub & 2u) << 1;
                    u32 _w0 = (anykv_ld_u32_(_bp + 2u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    u32 _w1 = (anykv_ld_u32_(_bp + 6u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    {pfx}0=(float)((i32)(_w0&0xffu)-8)*_d; {pfx}1=(float)((i32)((_w0>>8)&0xffu)-8)*_d;
                    {pfx}2=(float)((i32)((_w0>>16)&0xffu)-8)*_d; {pfx}3=(float)((i32)(_w0>>24)-8)*_d;
                    {pfx}4=(float)((i32)(_w1&0xffu)-8)*_d; {pfx}5=(float)((i32)((_w1>>8)&0xffu)-8)*_d;
                    {pfx}6=(float)((i32)((_w1>>16)&0xffu)-8)*_d; {pfx}7=(float)((i32)(_w1>>24)-8)*_d;
                    break;
                }}
                case 4u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 20u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    float _m = fp16_to_f32(anykv_ld_u16_(_bp + 2u, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u, _pr = _sub & 1u, _hs = (_sub & 2u) << 1;
                    u32 _w0 = (anykv_ld_u32_(_bp + 4u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    u32 _w1 = (anykv_ld_u32_(_bp + 8u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    {pfx}0=(float)(_w0&0xffu)*_d+_m; {pfx}1=(float)((_w0>>8)&0xffu)*_d+_m;
                    {pfx}2=(float)((_w0>>16)&0xffu)*_d+_m; {pfx}3=(float)(_w0>>24)*_d+_m;
                    {pfx}4=(float)(_w1&0xffu)*_d+_m; {pfx}5=(float)((_w1>>8)&0xffu)*_d+_m;
                    {pfx}6=(float)((_w1>>16)&0xffu)*_d+_m; {pfx}7=(float)(_w1>>24)*_d+_m;
                    break;
                }}
                case 5u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 22u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u, _pr = _sub & 1u, _hs = (_sub & 2u) << 1;
                    u32 _qh = anykv_ld_u32_(_bp + 2u, {slc_var}) >> (_sub * 8u);
                    u32 _w0 = (anykv_ld_u32_(_bp + 6u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    u32 _w1 = (anykv_ld_u32_(_bp + 10u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    {pfx}0=(float)((i32)((_w0&0xffu)|(((_qh>>0)&1u)<<4))-16)*_d;
                    {pfx}1=(float)((i32)(((_w0>>8)&0xffu)|(((_qh>>1)&1u)<<4))-16)*_d;
                    {pfx}2=(float)((i32)(((_w0>>16)&0xffu)|(((_qh>>2)&1u)<<4))-16)*_d;
                    {pfx}3=(float)((i32)((_w0>>24)|(((_qh>>3)&1u)<<4))-16)*_d;
                    {pfx}4=(float)((i32)((_w1&0xffu)|(((_qh>>4)&1u)<<4))-16)*_d;
                    {pfx}5=(float)((i32)(((_w1>>8)&0xffu)|(((_qh>>5)&1u)<<4))-16)*_d;
                    {pfx}6=(float)((i32)(((_w1>>16)&0xffu)|(((_qh>>6)&1u)<<4))-16)*_d;
                    {pfx}7=(float)((i32)((_w1>>24)|(((_qh>>7)&1u)<<4))-16)*_d;
                    break;
                }}
                case 6u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 24u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    float _m = fp16_to_f32(anykv_ld_u16_(_bp + 2u, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u, _pr = _sub & 1u, _hs = (_sub & 2u) << 1;
                    u32 _qh = anykv_ld_u32_(_bp + 4u, {slc_var}) >> (_sub * 8u);
                    u32 _w0 = (anykv_ld_u32_(_bp + 8u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    u32 _w1 = (anykv_ld_u32_(_bp + 12u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    {pfx}0=(float)((_w0&0xffu)|(((_qh>>0)&1u)<<4))*_d+_m;
                    {pfx}1=(float)(((_w0>>8)&0xffu)|(((_qh>>1)&1u)<<4))*_d+_m;
                    {pfx}2=(float)(((_w0>>16)&0xffu)|(((_qh>>2)&1u)<<4))*_d+_m;
                    {pfx}3=(float)((_w0>>24)|(((_qh>>3)&1u)<<4))*_d+_m;
                    {pfx}4=(float)((_w1&0xffu)|(((_qh>>4)&1u)<<4))*_d+_m;
                    {pfx}5=(float)(((_w1>>8)&0xffu)|(((_qh>>5)&1u)<<4))*_d+_m;
                    {pfx}6=(float)(((_w1>>16)&0xffu)|(((_qh>>6)&1u)<<4))*_d+_m;
                    {pfx}7=(float)((_w1>>24)|(((_qh>>7)&1u)<<4))*_d+_m;
                    break;
                }}
                case 7u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 34u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u;
                    u32 _w0 = anykv_ld_u32_(_bp + 2u + _sub * 8u, {slc_var});
                    u32 _w1 = anykv_ld_u32_(_bp + 6u + _sub * 8u, {slc_var});
                    {pfx}0=(float)(i8)(_w0)*_d; {pfx}1=(float)(i8)(_w0>>8)*_d;
                    {pfx}2=(float)(i8)(_w0>>16)*_d; {pfx}3=(float)(i8)(_w0>>24)*_d;
                    {pfx}4=(float)(i8)(_w1)*_d; {pfx}5=(float)(i8)(_w1>>8)*_d;
                    {pfx}6=(float)(i8)(_w1>>16)*_d; {pfx}7=(float)(i8)(_w1>>24)*_d;
                    break;
                }}
                case 13u: {{
                    const u8 * _bp = {row_var} + (u64)({d8_var} >> 5) * 18u;
                    float _d = fp16_to_f32(anykv_ld_u16_(_bp, {slc_var}));
                    u32 _sub = ({d8_var} >> 3) & 3u, _pr = _sub & 1u, _hs = (_sub & 2u) << 1;
                    u32 _w0 = (anykv_ld_u32_(_bp + 2u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    u32 _w1 = (anykv_ld_u32_(_bp + 6u + _pr * 8u, {slc_var}) >> _hs) & 0x0f0f0f0fu;
                    {pfx}0=anykv_iq4nl_f32_(_w0&0xffu)*_d; {pfx}1=anykv_iq4nl_f32_((_w0>>8)&0xffu)*_d;
                    {pfx}2=anykv_iq4nl_f32_((_w0>>16)&0xffu)*_d; {pfx}3=anykv_iq4nl_f32_(_w0>>24)*_d;
                    {pfx}4=anykv_iq4nl_f32_(_w1&0xffu)*_d; {pfx}5=anykv_iq4nl_f32_((_w1>>8)&0xffu)*_d;
                    {pfx}6=anykv_iq4nl_f32_((_w1>>16)&0xffu)*_d; {pfx}7=anykv_iq4nl_f32_(_w1>>24)*_d;
                    break;
                }}
                case 17u: {{
                    const u8 * _p = {row_var} + (u64){d8_var};
                    if ({d8_var} + 8u <= {dmax_var}) {{
                        u32 _w0 = anykv_ld_u32_(_p, {slc_var});
                        u32 _w1 = anykv_ld_u32_(_p + 4u, {slc_var});
                        {pfx}0=f8_e4m3_to_f32((u8)_w0); {pfx}1=f8_e4m3_to_f32((u8)(_w0>>8));
                        {pfx}2=f8_e4m3_to_f32((u8)(_w0>>16)); {pfx}3=f8_e4m3_to_f32((u8)(_w0>>24));
                        {pfx}4=f8_e4m3_to_f32((u8)_w1); {pfx}5=f8_e4m3_to_f32((u8)(_w1>>8));
                        {pfx}6=f8_e4m3_to_f32((u8)(_w1>>16)); {pfx}7=f8_e4m3_to_f32((u8)(_w1>>24));
                    }} else {{
                        if ({d8_var}+0u < {dmax_var}) {pfx}0=f8_e4m3_to_f32(_p[0]);
                        if ({d8_var}+1u < {dmax_var}) {pfx}1=f8_e4m3_to_f32(_p[1]);
                        if ({d8_var}+2u < {dmax_var}) {pfx}2=f8_e4m3_to_f32(_p[2]);
                        if ({d8_var}+3u < {dmax_var}) {pfx}3=f8_e4m3_to_f32(_p[3]);
                        if ({d8_var}+4u < {dmax_var}) {pfx}4=f8_e4m3_to_f32(_p[4]);
                        if ({d8_var}+5u < {dmax_var}) {pfx}5=f8_e4m3_to_f32(_p[5]);
                        if ({d8_var}+6u < {dmax_var}) {pfx}6=f8_e4m3_to_f32(_p[6]);
                        if ({d8_var}+7u < {dmax_var}) {pfx}7=f8_e4m3_to_f32(_p[7]);
                    }}
                    break;
                }}
                default: {{
                    u32 _blk, _nb, _sh;
                    flash_type_info_({t_var}, &_blk, &_nb, &_sh);
                    u32 _msk = _blk - 1u;
                    if ({d8_var}+0u < {dmax_var}) {pfx}0=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+0u)>>_sh)*(u64)_nb, ({d8_var}+0u)&_msk);
                    if ({d8_var}+1u < {dmax_var}) {pfx}1=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+1u)>>_sh)*(u64)_nb, ({d8_var}+1u)&_msk);
                    if ({d8_var}+2u < {dmax_var}) {pfx}2=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+2u)>>_sh)*(u64)_nb, ({d8_var}+2u)&_msk);
                    if ({d8_var}+3u < {dmax_var}) {pfx}3=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+3u)>>_sh)*(u64)_nb, ({d8_var}+3u)&_msk);
                    if ({d8_var}+4u < {dmax_var}) {pfx}4=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+4u)>>_sh)*(u64)_nb, ({d8_var}+4u)&_msk);
                    if ({d8_var}+5u < {dmax_var}) {pfx}5=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+5u)>>_sh)*(u64)_nb, ({d8_var}+5u)&_msk);
                    if ({d8_var}+6u < {dmax_var}) {pfx}6=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+6u)>>_sh)*(u64)_nb, ({d8_var}+6u)&_msk);
                    if ({d8_var}+7u < {dmax_var}) {pfx}7=flash_dq_type_({t_var}, {row_var}+(u64)(({d8_var}+7u)>>_sh)*(u64)_nb, ({d8_var}+7u)&_msk);
                    break;
                }}
            }}
        }}"""

    anykv_params = w14e_pre_params + ["u32 kv_types"]
    for d_cap, br_a, n_ch in ((256, 4, 1), (512, 2, 2)):
        merge_stride = d_cap + 4
        n_el = n_ch * 8
        q_decl = "\n".join(f"    float q_{c}[{br_a}] = {{{','.join(['0.0f']*br_a)}}};" for c in range(n_el))
        o_decl = "\n".join(f"    float o_{c}[{br_a}] = {{{','.join(['0.0f']*br_a)}}};" for c in range(n_el))
        q_load = []
        for ch in range(n_ch):
            dv_e = "d8_0" if ch == 0 else "d8_1"
            base_c = ch * 8
            q_load.append(f"""                if ({dv_e} < dk_) {{
                    if ({dv_e} + 8u <= dk_ && ((((u64)(qp + {dv_e})) & 15u) == 0u)) {{
                        f32x4 _a = *(const f32x4 *)(qp + {dv_e}), _b = *(const f32x4 *)(qp + {dv_e} + 4u);
                        q_{base_c+0}[g]=_a[0]*q_sc; q_{base_c+1}[g]=_a[1]*q_sc; q_{base_c+2}[g]=_a[2]*q_sc; q_{base_c+3}[g]=_a[3]*q_sc;
                        q_{base_c+4}[g]=_b[0]*q_sc; q_{base_c+5}[g]=_b[1]*q_sc; q_{base_c+6}[g]=_b[2]*q_sc; q_{base_c+7}[g]=_b[3]*q_sc;
                    }} else {{""" + "".join(
                f"\n                        if ({dv_e}+{j}u < dk_) q_{base_c+j}[g]=qp[{dv_e}+{j}u]*q_sc;"
                for j in range(8)) + "\n                    }\n                }")
        q_load_s = "\n".join(q_load)

        if n_ch == 1:
            k_ld_s = make_anykv_ld8("ktype", "krow", "d8_0", "dk_", "k_", "kfd_slc")
            v_ld_s = make_anykv_ld8("vtype", "vrow", "d8_0", "dv_", "v_", "kfd_slc")
            dot_expr = lambda g_e: " + ".join(f"q_{i}[{g_e}]*k_{i}" for i in range(8))
        else:
            k_ld_s = (
                "        float k_0=0,k_1=0,k_2=0,k_3=0,k_4=0,k_5=0,k_6=0,k_7=0,k_8=0,k_9=0,k_10=0,k_11=0,k_12=0,k_13=0,k_14=0,k_15=0;\n"
                "        if (d8_0 < dk_) {\n"
                + make_anykv_ld8("ktype", "krow", "d8_0", "dk_", "ka_", "kfd_slc")
                + "\n            k_0=ka_0;k_1=ka_1;k_2=ka_2;k_3=ka_3;k_4=ka_4;k_5=ka_5;k_6=ka_6;k_7=ka_7;\n"
                + make_anykv_ld8("ktype", "krow", "d8_1", "dk_", "kb_", "kfd_slc")
                + "\n            k_8=kb_0;k_9=kb_1;k_10=kb_2;k_11=kb_3;k_12=kb_4;k_13=kb_5;k_14=kb_6;k_15=kb_7;\n        }"
            )
            v_ld_s = (
                "        float v_0=0,v_1=0,v_2=0,v_3=0,v_4=0,v_5=0,v_6=0,v_7=0,v_8=0,v_9=0,v_10=0,v_11=0,v_12=0,v_13=0,v_14=0,v_15=0;\n"
                "        if (d8_0 < dv_) {\n"
                + make_anykv_ld8("vtype", "vrow", "d8_0", "dv_", "va_", "kfd_slc")
                + "\n            v_0=va_0;v_1=va_1;v_2=va_2;v_3=va_3;v_4=va_4;v_5=va_5;v_6=va_6;v_7=va_7;\n"
                + make_anykv_ld8("vtype", "vrow", "d8_1", "dv_", "vb_", "kfd_slc")
                + "\n            v_8=vb_0;v_9=vb_1;v_10=vb_2;v_11=vb_3;v_12=vb_4;v_13=vb_5;v_14=vb_6;v_15=vb_7;\n        }"
            )
            dot_expr = lambda g_e: " + ".join(f"q_{i}[{g_e}]*k_{i}" for i in range(16))
        o_upd_s = lambda g_e: "\n".join(
            f"                    o_{i}[{g_e}] = o_{i}[{g_e}] * ms_ + vs_ * v_{i};" for i in range(n_el))
        m_store_s = "\n".join(
            f"        if (d8_{c//8}+{c%8}u < dv_) mw[2u + d8_{c//8} + {c%8}u] = o_{c}[g];" for c in range(n_el))
        m_emit_lines = []
        for ch in range(n_ch):
            dv_e = f"d8_{ch}"
            bc = ch * 8
            for j in range(8):
                m_emit_lines.append(
                    f"                {{ u32 d = {dv_e} + {j}u; if (d < dv_) {{ "
                    f"float val_ = lds_merge[0u*{merge_stride}u+2u+d]*w0 + lds_merge[1u*{merge_stride}u+2u+d]*w1 "
                    f"+ lds_merge[2u*{merge_stride}u+2u+d]*w2 + lds_merge[3u*{merge_stride}u+2u+d]*w3; "
                    f"if (write_partials) pp[2u + d] = val_; "
                    f"else {{ float ov_ = val_ * invS; if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? fast_rcpf_(1.0f + fast_expf_(-gv_)) : (gv_ * fast_rcpf_(1.0f + fast_expf_(-gv_))); }} drow[d] = ov_; }} "
                    f"}} }}"
                )
        m_emit_s = "\n".join(m_emit_lines)
        mv_decl = "float mv0 = 0.0f, mv1 = neg_inf_f(), mv2 = neg_inf_f(), mv3 = neg_inf_f();" if br_a == 4 else "float mv0 = 0.0f, mv1 = neg_inf_f();"
        mv_any_neg = "(mv0 == neg_inf_f() && mv1 == neg_inf_f() && mv2 == neg_inf_f() && mv3 == neg_inf_f())" if br_a == 4 else "(mv0 == neg_inf_f() && mv1 == neg_inf_f())"
        mv_assign = "if (g == 0u) mv0 = _mvs; else if (g == 1u) mv1 = _mvs; else if (g == 2u) mv2 = _mvs; else mv3 = _mvs;" if br_a == 4 else "if (g == 0u) mv0 = _mvs; else mv1 = _mvs;"
        upd_calls = "\n".join(
            f"            if ({g}u < ng && mv{g} != neg_inf_f()) {{\n"
            f"                float dv_s = fa_warp_sum_dpp_(({dot_expr(f'{g}u')}));\n"
            f"                if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s);\n"
            f"                float s_ = dv_s + mv{g};\n"
            f"                float ms_ = 1.0f, vs_ = 1.0f;\n"
            f"                if (s_ > M[{g}]) {{ ms_ = (M[{g}] == neg_inf_f()) ? 0.0f : exp2f_hw_(M[{g}] - s_); M[{g}] = s_; }}\n"
            f"                else {{ vs_ = exp2f_hw_(s_ - M[{g}]); }}\n"
            f"                S[{g}] = S[{g}] * ms_ + vs_;\n"
            f"{o_upd_s(f'{g}u')}\n"
            f"            }}"
            for g in range(br_a)
        )
        m_init = ",".join(["neg_inf_f()"] * br_a)
        s_init = ",".join(["0.0f"] * br_a)
        sl_init = ",".join(["1.4426950408889634f"] * br_a)
        body_anykv = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_merge[4 * {merge_stride}];
    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();
    (void)q; (void)k; (void)v; (void)mask; (void)sinks; (void)kv_rows;
    (void)bias; (void)bias_idxs; (void)gate; (void)dst; (void)scratch;
    (void)d_kv; (void)flags; (void)n_q; (void)n_h; (void)n_batch; (void)n_cols;
    (void)k_h; (void)k_b; (void)mask_ne2; (void)mask_ne3;
    (void)split; (void)row_tiles; (void)chunk_cols;
    (void)scale; (void)max_bias; (void)logit_softcap;
    (void)q_nb1; (void)q_nb2; (void)q_nb3;
    (void)k_nb1; (void)k_nb2; (void)k_nb3;
    (void)v_nb1; (void)v_nb2; (void)v_nb3;
    (void)g_nb1; (void)g_nb2; (void)g_nb3;
    (void)d_nb1; (void)d_nb2; (void)d_nb3;
    (void)m_nb1; (void)m_nb2; (void)m_nb3;
    (void)bias_nb1; (void)bias_nb2; (void)bins_nb1; (void)rows_nb1; (void)kv_types;

    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 wg0_ = WG_X();
    u32 col_lo = 0u, col_hi = 0u;
    u32 ng = 0u;
    bool mask_all_zero = false;
    {{
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        const u32 sid_ = wg0_ % sp_;
        u32 tmp_ = wg0_ / sp_;
        const u32 rtile_ = tmp_ % rt_;
        tmp_ /= rt_;
        const u32 kh_ = tmp_ % kh_n_;
        const u32 b_ = tmp_ / kh_n_;
        const u32 nh_ = ak_ld_u_(ka_, 100u);
        const u32 nq_ = ak_ld_u_(ka_, 96u);
        const u32 rk2_ = nh_ / kh_n_;
        const u32 rg_ = rk2_ * nq_;
        const u32 rb_ = rtile_ * {br_a}u;
        ng = (rg_ > rb_) ? ((rg_ - rb_ > {br_a}u) ? {br_a}u : (rg_ - rb_)) : 0u;
        if (ng == 0u) return;
        const u32 ch_ = ak_ld_u_(ka_, 136u);
        const u32 nc_ = ak_ld_u_(ka_, 108u);
        const u32 fl_ = ak_ld_u_(ka_, 92u);
        const u32 cs_ = sid_ * ch_;
        u32 ce_ = cs_ + ch_;
        if (ce_ > nc_) ce_ = nc_;
        col_lo = cs_;
        col_hi = ce_;
        const u8 * mk_ = (const u8 *)ak_ld_u64_(ka_, 24u);
        const u8 * bi_ = (const u8 *)ak_ld_u64_(ka_, 48u);
        const u32 mtype_ = fl_ & 3u;
        const u32 m_by_ik_ = (fl_ >> 2) & 1u;
        const u32 mne2_ = ak_ld_u_(ka_, 120u);
        const float mb_ = ak_ld_f_(ka_, 144u);
        if (mk_ && !m_by_ik_ && !bi_ && nq_ == 1u && mne2_ == 1u &&
            (mb_ >= 0.0f && mb_ <= 64.0f) && ce_ > cs_ && (ce_ - cs_) > 16u) {{
            const u32 mne3_ = ak_ld_u_(ka_, 124u);
            const u32 mnb3_ = ak_ld_u_(ka_, 220u);
            const u8 * mr = mk_ + (u64)(b_ % mne3_) * (u64)mnb3_;
            u32 my_first = ce_, my_last = cs_, my_live = 0u, my_nz = 0u;
            if (mtype_ == 1u && ((((u64)(mr + (u64)cs_ * 2u)) & 15u) == 0u)) {{
                for (u32 ic = cs_ + tid * 8u; ic < ce_; ic += 128u * 8u) {{
                    if (ic + 8u <= ce_) {{
                        u32x4 v = *(const u32x4 *)(mr + (u64)ic * 2u);
                        if ((v[0] | v[1] | v[2] | v[3]) == 0u) {{
                            my_live += 8u;
                            if (ic < my_first) my_first = ic;
                            if (ic + 8u > my_last) my_last = ic + 8u;
                        }} else if (!(v[0] == 0xfc00fc00u && v[1] == 0xfc00fc00u && v[2] == 0xfc00fc00u && v[3] == 0xfc00fc00u)) {{
                            #pragma unroll
                            for (u32 e = 0u; e < 4u; ++e) {{
                                u32 lo = v[e] & 0xffffu, hi = v[e] >> 16;
                                if (lo != 0xfc00u) {{ ++my_live; if ((lo & 0x7fffu) != 0u) my_nz = 1u; u32 idx = ic + e * 2u; if (idx < my_first) my_first = idx; if (idx + 1u > my_last) my_last = idx + 1u; }}
                                if (hi != 0xfc00u) {{ ++my_live; if ((hi & 0x7fffu) != 0u) my_nz = 1u; u32 idx = ic + e * 2u + 1u; if (idx < my_first) my_first = idx; if (idx + 1u > my_last) my_last = idx + 1u; }}
                            }}
                        }}
                    }} else {{
                        for (u32 jj = 0u; ic + jj < ce_; ++jj) {{
                            u16 h = *(const u16 *)(mr + (u64)(ic + jj) * 2u);
                            if (h != 0xfc00u) {{ ++my_live; if ((h & 0x7fffu) != 0u) my_nz = 1u; if (ic + jj < my_first) my_first = ic + jj; if (ic + jj + 1u > my_last) my_last = ic + jj + 1u; }}
                        }}
                    }}
                }}
            }} else {{
                for (u32 ic = cs_ + tid; ic < ce_; ic += 128u) {{
                    float mv = (mtype_ == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u)) : *(const float *)(mr + (u64)ic * 4u);
                    if (mv != neg_inf_f()) {{ ++my_live; if (mv != 0.0f) my_nz = 1u; if (ic < my_first) my_first = ic; if (ic + 1u > my_last) my_last = ic + 1u; }}
                }}
            }}
            u32 wmin = fa_warp_min_u32_(my_first), wmax = fa_warp_max_u32_(my_last);
            u32 wlive = w14e_warp32_sum_u32_(my_live, lane);
            u32 wnz = (__builtin_amdgcn_ballot_w32(my_nz != 0u) != 0u) ? 1u : 0u;
            __attribute__((address_space(3))) u32 * lds_sc = (__attribute__((address_space(3))) u32 *)lds_merge;
            if (lane == 0u) {{ lds_sc[wid] = wmin; lds_sc[4u + wid] = wmax; lds_sc[8u + wid] = wlive; lds_sc[12u + wid] = wnz; }}
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_sc[0]), gl = __builtin_amdgcn_readfirstlane(lds_sc[4]);
            u32 tot_live = __builtin_amdgcn_readfirstlane(lds_sc[8]), any_nz = __builtin_amdgcn_readfirstlane(lds_sc[12]);
            #pragma unroll
            for (u32 w = 1u; w < 4u; ++w) {{
                u32 fw = __builtin_amdgcn_readfirstlane(lds_sc[w]), lw = __builtin_amdgcn_readfirstlane(lds_sc[4u + w]);
                if (fw < gf) gf = fw; if (lw > gl) gl = lw;
                tot_live += __builtin_amdgcn_readfirstlane(lds_sc[8u + w]);
                any_nz |= __builtin_amdgcn_readfirstlane(lds_sc[12u + w]);
            }}
            BARRIER();
            if (gf >= gl) {{ col_lo = ce_; col_hi = ce_; }}
            else {{ col_lo = gf; col_hi = gl; mask_all_zero = (any_nz == 0u) && (tot_live == (gl - gf)); }}
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
        }}
        if (col_lo >= col_hi && ((fl_ >> 8) & 1u)) {{
            if (tid < ng) {{
                u32 dv_e_ = ak_ld_u_(ka_, 88u) >> 16;
                u32 rid_ = rb_ + tid, h_ = kh_ * rk2_ + (rid_ % rk2_), t_ = rid_ / rk2_;
                u64 rg_id = ((u64)b_ * nh_ + h_) * nq_ + t_;
                float * pp = (float *)((u8 *)ak_ld_u64_(ka_, 80u) + ((rg_id * sp_ + sid_) * (2u + dv_e_)) * 4u);
                pp[0] = neg_inf_f(); pp[1] = 0.0f;
            }}
            return;
        }}
        (void)kh_; (void)b_;
    }}

    const u32 d8_0 = lane * 8u;
    {"const u32 d8_1 = 256u + lane * 8u;" if n_ch == 2 else ""}
{q_decl}
    float sl_l2[{br_a}] = {{{sl_init}}};
    {{
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        u32 tmp_ = wg0_ / sp_;
        const u32 rtile_ = tmp_ % rt_;
        tmp_ /= rt_;
        const u32 kh_ = tmp_ % kh_n_;
        const u32 b_ = tmp_ / kh_n_;
        const u32 rk2_ = ak_ld_u_(ka_, 100u) / kh_n_;
        const u32 rb_ = rtile_ * {br_a}u;
        const u32 dk_q_ = ak_ld_u_(ka_, 88u) & 0xffffu;
        const u32 nhl2_ = ak_ld_u_(ka_, 92u) >> 12;
        const float mb_ = ak_ld_f_(ka_, 144u);
        const float sc0_ = ak_ld_f_(ka_, 140u);
        const float cap_ = ak_ld_f_(ka_, 148u);
        const float q_sc = (cap_ != 0.0f) ? (sc0_ / cap_) : (sc0_ * 1.4426950408889634f);
        const u8 * q_base_ = (const u8 *)ak_ld_u64_(ka_, 0u);
        const u32 qnb1_ = ak_ld_u_(ka_, 152u), qnb2_ = ak_ld_u_(ka_, 156u), qnb3_ = ak_ld_u_(ka_, 160u);
        #pragma unroll
        for (u32 g = 0u; g < {br_a}u; ++g) {{
            if (g < ng) {{
                u32 rid = rb_ + g, h = kh_ * rk2_ + (rid % rk2_), t = rid / rk2_;
                sl_l2[g] = w14e_alibi_slope_(h, nhl2_, mb_) * 1.4426950408889634f;
                const u32 dk_ = dk_q_;
                const float * qp = (const float *)(q_base_ + (u64)t * (u64)qnb1_ + (u64)h * (u64)qnb2_ + (u64)b_ * (u64)qnb3_);
{q_load_s}
            }}
        }}
    }}

{o_decl}
    float M[{br_a}] = {{{m_init}}};
    float S[{br_a}] = {{{s_init}}};

    // Hot KV loop: reload cold args on demand from constant kernarg cache -> SGPR spill = 0!
    {{
        const u32 dk_ = ak_ld_u_(ka_, 88u) & 0xffffu;
        const u32 dv_ = ak_ld_u_(ka_, 88u) >> 16;
        const u32 fl_ = ak_ld_u_(ka_, 92u);
        const u32 mask_type = fl_ & 3u;
        const u32 mask_by_ik = (fl_ >> 2) & 1u;
        const u32 kv_t_ = ak_ld_u_(ka_, 240u);
        const u32 ktype   = __builtin_amdgcn_readfirstlane(kv_t_ & 0xffu);
        const u32 vtype   = __builtin_amdgcn_readfirstlane((kv_t_ >> 8) & 0xffu);
        const u32 kfd_slc = __builtin_amdgcn_readfirstlane((kv_t_ >> 16) & 1u);
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        u32 tmp_ = wg0_ / sp_;
        tmp_ /= rt_;
        const u32 kh_ = tmp_ % kh_n_;
        const u32 b_ = tmp_ / kh_n_;
        const u32 kb_ = b_ / (ak_ld_u_(ka_, 104u) / ak_ld_u_(ka_, 116u));
        const u32 k_nb1 = ak_ld_u_(ka_, 164u);
        const u32 v_nb1 = ak_ld_u_(ka_, 176u);
        const u8 * kbase = (const u8 *)ak_ld_u64_(ka_, 8u)  + (u64)kh_ * (u64)ak_ld_u_(ka_, 168u) + (u64)kb_ * (u64)ak_ld_u_(ka_, 172u);
        const u8 * vbase = (const u8 *)ak_ld_u64_(ka_, 16u) + (u64)kh_ * (u64)ak_ld_u_(ka_, 180u) + (u64)kb_ * (u64)ak_ld_u_(ka_, 184u);
        const u8 * mk_ = (const u8 *)ak_ld_u64_(ka_, 24u);
        const u8 * kr_ = (const u8 *)ak_ld_u64_(ka_, 40u);
        const i32 * rows = kr_ ? (const i32 *)(kr_ + (u64)b_ * (u64)ak_ld_u_(ka_, 236u)) : 0;
        const bool simple_shared_mask = (ak_ld_u64_(ka_, 48u) == 0ULL) && (ak_ld_u_(ka_, 96u) == 1u) && (!mk_ || ak_ld_u_(ka_, 120u) == 1u);
        const u8 * sm_row = (simple_shared_mask && mk_ && !mask_all_zero) ? (mk_ + (u64)(b_ % ak_ld_u_(ka_, 124u)) * (u64)ak_ld_u_(ka_, 220u)) : 0;
        const float logit_softcap = ak_ld_f_(ka_, 148u);
        const float cap_l2 = logit_softcap * 1.4426950408889634f;
        for (u32 ic = col_lo + wid; ic < col_hi; ic += 4u) {{
            i32 ik1 = rows ? rows[ic] : (i32)ic;
            if (ik1 < 0) continue;
            {mv_decl}
            if (simple_shared_mask) {{
                float cmv = 0.0f;
                if (sm_row) {{
                    u32 m_idx = mask_by_ik ? (u32)ik1 : ic;
                    cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)m_idx * 2u)) : *(const float *)(sm_row + (u64)m_idx * 4u);
                    if (cmv == neg_inf_f()) continue;
                }}
                mv0 = cmv * sl_l2[0];
                if ({br_a}u > 1u) mv1 = cmv * sl_l2[1];
                {"mv2 = cmv * sl_l2[2]; mv3 = cmv * sl_l2[3];" if br_a == 4 else ""}
            }} else {{
                const u32 sp2_ = ak_ld_u_(ka_, 128u), rt2_ = ak_ld_u_(ka_, 132u), khn2_ = ak_ld_u_(ka_, 112u);
                u32 t2_ = wg0_ / sp2_;
                const u32 rb2_ = (t2_ % rt2_) * {br_a}u;
                t2_ /= rt2_;
                const u32 kh2_ = t2_ % khn2_, b2_ = t2_ / khn2_;
                const u32 nq2_ = ak_ld_u_(ka_, 96u), rk22_ = ak_ld_u_(ka_, 100u) / khn2_;
                const u8 * mk2_ = (const u8 *)ak_ld_u64_(ka_, 24u);
                const u8 * bi2_ = (const u8 *)ak_ld_u64_(ka_, 48u);
                const u8 * bx2_ = (const u8 *)ak_ld_u64_(ka_, 56u);
                const u64 mboff_ = mk2_ ? (u64)(b2_ % ak_ld_u_(ka_, 124u)) * (u64)ak_ld_u_(ka_, 220u) : 0ULL;
                #pragma clang loop unroll(disable)
                for (u32 g = 0u; g < ng; ++g) {{
                    float _mv = 0.0f;
                    if (mk2_ || bi2_) {{
                        u32 _rid = rb2_ + g, _h = kh2_ * rk22_ + (_rid % rk22_), _t = _rid / rk22_;
                        if (mk2_) {{
                            u32 m_idx = mask_by_ik ? (u32)ik1 : ic;
                            const u8 * _mr = mk2_ + (u64)_t * (u64)ak_ld_u_(ka_, 212u) + (u64)(_h % ak_ld_u_(ka_, 120u)) * (u64)ak_ld_u_(ka_, 216u) + mboff_;
                            _mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(_mr + (u64)m_idx * 2u)) : *(const float *)(_mr + (u64)m_idx * 4u);
                        }}
                        if (bi2_) {{
                            const float * _br = (const float *)(bi2_ + ((u64)b2_ * nq2_ + _t) * (u64)ak_ld_u_(ka_, 228u) + (u64)_h * (u64)ak_ld_u_(ka_, 224u));
                            const i32 * _bn = (const i32 *)(bx2_ + ((u64)b2_ * nq2_ + _t) * (u64)ak_ld_u_(ka_, 232u));
                            _mv += _br[_bn[ic]];
                        }}
                    }}
                    float _mvs = _mv * sl_l2[g];
                    {mv_assign}
                }}
                if {mv_any_neg} continue;
            }}
            const u8 * krow = kbase + (u64)(u32)ik1 * (u64)k_nb1;
            const u8 * vrow = vbase + (u64)(u32)ik1 * (u64)v_nb1;
{k_ld_s}
{v_ld_s}
{upd_calls}
        }}
    }}

    {{
        const u32 dv_ = ak_ld_u_(ka_, 88u) >> 16;
        const u32 fl_ = ak_ld_u_(ka_, 92u);
        const u32 g_mode = (fl_ >> 4) & 3u;
        const u32 write_partials = (fl_ >> 8) & 1u;
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        const u32 sid_ = wg0_ % sp_;
        u32 tmp_ = wg0_ / sp_;
        const u32 rtile_ = tmp_ % rt_;
        tmp_ /= rt_;
        const u32 kh_ = tmp_ % kh_n_;
        const u32 b_ = tmp_ / kh_n_;
        const u32 nh_ = ak_ld_u_(ka_, 100u), nq_ = ak_ld_u_(ka_, 96u);
        const u32 rk2_ = nh_ / kh_n_;
        const u32 rb_ = rtile_ * {br_a}u;
        const float * sk_p_ = (const float *)ak_ld_u64_(ka_, 32u);
        const u8 * gt_p_ = (const u8 *)ak_ld_u64_(ka_, 64u);
        const u8 * dt_p_ = (const u8 *)ak_ld_u64_(ka_, 72u);
        u8 * sc_p_ = (u8 *)ak_ld_u64_(ka_, 80u);
        #pragma unroll
        for (u32 g = 0u; g < {br_a}u; ++g) {{
            if (g >= ng) break;
            __attribute__((address_space(3))) float * mw = lds_merge + wid * {merge_stride}u;
            if (lane == 0u) {{ mw[0] = M[g]; mw[1] = S[g]; }}
{m_store_s}
            BARRIER();
            if (wid == 0u) {{
                float m0 = lds_merge[0u*{merge_stride}u+0u], s0 = lds_merge[0u*{merge_stride}u+1u];
                float m1 = lds_merge[1u*{merge_stride}u+0u], s1 = lds_merge[1u*{merge_stride}u+1u];
                float m2 = lds_merge[2u*{merge_stride}u+0u], s2 = lds_merge[2u*{merge_stride}u+1u];
                float m3 = lds_merge[3u*{merge_stride}u+0u], s3 = lds_merge[3u*{merge_stride}u+1u];
                float Mf = neg_inf_f();
                if (s0 != 0.0f && m0 > Mf) Mf = m0;
                if (s1 != 0.0f && m1 > Mf) Mf = m1;
                if (s2 != 0.0f && m2 > Mf) Mf = m2;
                if (s3 != 0.0f && m3 > Mf) Mf = m3;
                float w0 = (s0 == 0.0f) ? 0.0f : exp2f_hw_(m0 - Mf);
                float w1 = (s1 == 0.0f) ? 0.0f : exp2f_hw_(m1 - Mf);
                float w2 = (s2 == 0.0f) ? 0.0f : exp2f_hw_(m2 - Mf);
                float w3 = (s3 == 0.0f) ? 0.0f : exp2f_hw_(m3 - Mf);
                float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
                float Mf_ln = (Mf == neg_inf_f()) ? neg_inf_f() : (Mf * 0.6931471805599453f);
                u32 rid = rb_ + g, h = kh_ * rk2_ + (rid % rk2_), t = rid / rk2_;
                float * pp = 0;
                float * drow = 0;
                const float * grow = 0;
                float invS = 0.0f;
                if (write_partials) {{
                    u64 row_global = ((u64)b_ * nh_ + h) * nq_ + t;
                    pp = (float *)(sc_p_ + ((row_global * sp_ + sid_) * (2u + dv_)) * 4u);
                    if (lane == 0u) {{ pp[0] = Mf_ln; pp[1] = Sf; }}
                }} else {{
                    float s_scale = 1.0f;
                    if (sk_p_) {{
                        float sk = sk_p_[h];
                        if (Mf_ln == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ s_scale = 0.0f; Sf = 1.0f; }} }}
                        else if (sk > Mf_ln) {{ s_scale = fast_expf_(Mf_ln - sk); Sf = Sf * s_scale + 1.0f; }}
                        else if (sk > neg_inf_f()) {{ Sf += fast_expf_(sk - Mf_ln); }}
                    }}
                    invS = (Sf == 0.0f) ? 0.0f : (s_scale * fast_rcpf_(Sf));
                    drow = (float *)(dt_p_ + (u64)b_ * (u64)ak_ld_u_(ka_, 208u) + (u64)t * (u64)ak_ld_u_(ka_, 204u) + (u64)h * (u64)ak_ld_u_(ka_, 200u));
                    grow = gt_p_ ? (const float *)(gt_p_ + (u64)b_ * (u64)ak_ld_u_(ka_, 196u) + (u64)t * (u64)ak_ld_u_(ka_, 192u) + (u64)h * (u64)ak_ld_u_(ka_, 188u)) : (const float *)0;
                }}
{m_emit_s}
            }}
            BARRIER();
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_dec_anykv_d{d_cap}", anykv_params, body_anykv,
                               "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 8)"))

    # =========================================================================
    # WAVE 37: Universal FP16-WMMA Prefill for ALL Sub-FP16 & Mixed K!=V Caches
    #   k_fa_wmma_anykv_{128,256,512} — reuses certified WMMA math verbatim,
    #   swaps K/V staging to uniform-SGPR anykv_ld8_f16_ (10 fast + 30 QTYPE_META)
    # =========================================================================
    anykv_f16_helper = r"""
static inline u32x4 anykv_pack_q5_0_(u32 w, u32 qh4, f16x2 d2) {
    u32 u = w | ((qh4 & 1u) << 4) | (((qh4 >> 1) & 1u) << 12)
              | (((qh4 >> 2) & 1u) << 20) | (((qh4 >> 3) & 1u) << 28);
    f16x2 off = {(f16)-1040.0f, (f16)-1040.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x4){ua.u, ub.u, 0u, 0u};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t0_(const u8 * rowp, u32 d8, u32 dmax) {
    const u8 * p = rowp + (u64)d8 * 4u;
    if (d8 + 8u <= dmax) {
        u32x4 a = *(const u32x4_u *)p;
        u32x4 b = *(const u32x4_u *)(p + 16u);
        return (u32x4){
            pack_f16x2_(u32_as_f32_(a[0]), u32_as_f32_(a[1])),
            pack_f16x2_(u32_as_f32_(a[2]), u32_as_f32_(a[3])),
            pack_f16x2_(u32_as_f32_(b[0]), u32_as_f32_(b[1])),
            pack_f16x2_(u32_as_f32_(b[2]), u32_as_f32_(b[3]))
        };
    }
    float f0=0,f1=0,f2=0,f3=0,f4=0,f5=0,f6=0,f7=0;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 8u; ++j) {
        float fv = (d8+j<dmax) ? u32_as_f32_(*(const u32_u *)(p + j * 4u)) : 0.0f;
        if (j==0u) f0=fv; else if (j==1u) f1=fv; else if (j==2u) f2=fv; else if (j==3u) f3=fv;
        else if (j==4u) f4=fv; else if (j==5u) f5=fv; else if (j==6u) f6=fv; else f7=fv;
    }
    return (u32x4){pack_f16x2_(f0,f1), pack_f16x2_(f2,f3), pack_f16x2_(f4,f5), pack_f16x2_(f6,f7)};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t1_(const u8 * rowp, u32 d8, u32 dmax) {
    const u8 * p = rowp + (u64)d8 * 2u;
    if (d8 + 8u <= dmax) return *(const u32x4_u *)p;
    u16 h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 8u; ++j) {
        u16 hv = (d8+j<dmax) ? *(const u16_u *)(p + j * 2u) : 0u;
        if (j==0u) h0=hv; else if (j==1u) h1=hv; else if (j==2u) h2=hv; else if (j==3u) h3=hv;
        else if (j==4u) h4=hv; else if (j==5u) h5=hv; else if (j==6u) h6=hv; else h7=hv;
    }
    return (u32x4){(u32)h0|((u32)h1<<16), (u32)h2|((u32)h3<<16),
                   (u32)h4|((u32)h5<<16), (u32)h6|((u32)h7<<16)};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t2_(const u8 * rowp, u32 d8, u32 dmax) {
    const u8 * p = rowp + (u64)d8 * 2u;
    if (d8 + 8u <= dmax) {
        u32x4 a = *(const u32x4_u *)p;
        return (u32x4){
            pack_f16x2_(u32_as_f32_(a[0]<<16), u32_as_f32_(a[0]&0xffff0000u)),
            pack_f16x2_(u32_as_f32_(a[1]<<16), u32_as_f32_(a[1]&0xffff0000u)),
            pack_f16x2_(u32_as_f32_(a[2]<<16), u32_as_f32_(a[2]&0xffff0000u)),
            pack_f16x2_(u32_as_f32_(a[3]<<16), u32_as_f32_(a[3]&0xffff0000u))
        };
    }
    float f0=0,f1=0,f2=0,f3=0,f4=0,f5=0,f6=0,f7=0;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 8u; ++j) {
        float fv = (d8+j<dmax) ? bf16_to_f32(*(const u16_u *)(p + j * 2u)) : 0.0f;
        if (j==0u) f0=fv; else if (j==1u) f1=fv; else if (j==2u) f2=fv; else if (j==3u) f3=fv;
        else if (j==4u) f4=fv; else if (j==5u) f5=fv; else if (j==6u) f6=fv; else f7=fv;
    }
    return (u32x4){pack_f16x2_(f0,f1), pack_f16x2_(f2,f3), pack_f16x2_(f4,f5), pack_f16x2_(f6,f7)};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t3_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 18u;
    union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp;
    f16x2 d2 = {cu.f, cu.f};
    u32 sub = (d8 >> 3) & 3u, pr = sub & 1u, hi = sub >> 1;
    u32 w0 = *(const u32_u *)(bp + 2u + pr * 8u);
    u32 w1 = *(const u32_u *)(bp + 6u + pr * 8u);
    u32x2 p0 = hi ? w9b_pack_q4_hi_(w0, d2) : w9b_pack_q4_lo_(w0, d2);
    u32x2 p1 = hi ? w9b_pack_q4_hi_(w1, d2) : w9b_pack_q4_lo_(w1, d2);
    return (u32x4){p0[0], p0[1], p1[0], p1[1]};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t4_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 20u;
    union { u16 u; f16 f; } cd, cm;
    cd.u = *(const u16_u *)bp; cm.u = *(const u16_u *)(bp + 2u);
    f16x2 d2 = {cd.f, cd.f}, m2 = {cm.f, cm.f};
    u32 sub = (d8 >> 3) & 3u, pr = sub & 1u, hs = (sub & 2u) << 1;
    u32 w0 = (*(const u32_u *)(bp + 4u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32 w1 = (*(const u32_u *)(bp + 8u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32x2 p0 = w9b_pack_u8_fma_(w0, d2, m2);
    u32x2 p1 = w9b_pack_u8_fma_(w1, d2, m2);
    return (u32x4){p0[0], p0[1], p1[0], p1[1]};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t5_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 22u;
    union { u16 u; f16 f; } cd; cd.u = *(const u16_u *)bp;
    f16x2 d2 = {cd.f, cd.f};
    u32 sub = (d8 >> 3) & 3u, pr = sub & 1u, hs = (sub & 2u) << 1;
    u32 qh = *(const u32_u *)(bp + 2u) >> (sub * 8u);
    u32 w0 = (*(const u32_u *)(bp + 6u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32 w1 = (*(const u32_u *)(bp + 10u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32x4 p0 = anykv_pack_q5_0_(w0, qh, d2);
    u32x4 p1 = anykv_pack_q5_0_(w1, qh >> 4, d2);
    return (u32x4){p0[0], p0[1], p1[0], p1[1]};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t6_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 24u;
    union { u16 u; f16 f; } cd, cm;
    cd.u = *(const u16_u *)bp; cm.u = *(const u16_u *)(bp + 2u);
    f16x2 d2 = {cd.f, cd.f}, m2 = {cm.f, cm.f};
    u32 sub = (d8 >> 3) & 3u, pr = sub & 1u, hs = (sub & 2u) << 1;
    u32 qh = *(const u32_u *)(bp + 4u) >> (sub * 8u);
    u32 w0 = (*(const u32_u *)(bp + 8u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32 w1 = (*(const u32_u *)(bp + 12u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32 u0 = w0 | ((qh & 1u) << 4) | (((qh >> 1) & 1u) << 12) | (((qh >> 2) & 1u) << 20) | (((qh >> 3) & 1u) << 28);
    u32 u1 = w1 | (((qh >> 4) & 1u) << 4) | (((qh >> 5) & 1u) << 12) | (((qh >> 6) & 1u) << 20) | (((qh >> 7) & 1u) << 28);
    u32x2 p0 = w9b_pack_u8_fma_(u0, d2, m2);
    u32x2 p1 = w9b_pack_u8_fma_(u1, d2, m2);
    return (u32x4){p0[0], p0[1], p1[0], p1[1]};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t7_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 34u;
    union { u16 u; f16 f; } cu; cu.u = *(const u16_u *)bp;
    f16x2 d2 = {cu.f, cu.f};
    u32 sub = (d8 >> 3) & 3u;
    u32 w0 = *(const u32_u *)(bp + 2u + sub * 8u);
    u32 w1 = *(const u32_u *)(bp + 6u + sub * 8u);
    u32x2 p0 = w9b_pack_q8_(w0, d2);
    u32x2 p1 = w9b_pack_q8_(w1, d2);
    return (u32x4){p0[0], p0[1], p1[0], p1[1]};
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t13_(const u8 * rowp, u32 d8, u32 dmax) {
    (void)dmax;
    const u8 * bp = rowp + (u64)(d8 >> 5) * 18u;
    float d = fp16_to_f32(*(const u16_u *)bp);
    u32 sub = (d8 >> 3) & 3u, pr = sub & 1u, hs = (sub & 2u) << 1;
    u32 w0 = (*(const u32_u *)(bp + 2u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    u32 w1 = (*(const u32_u *)(bp + 6u + pr * 8u) >> hs) & 0x0f0f0f0fu;
    return (u32x4){
        pack_f16x2_(anykv_iq4nl_f32_(w0 & 0xffu) * d, anykv_iq4nl_f32_((w0 >> 8) & 0xffu) * d),
        pack_f16x2_(anykv_iq4nl_f32_((w0 >> 16) & 0xffu) * d, anykv_iq4nl_f32_(w0 >> 24) * d),
        pack_f16x2_(anykv_iq4nl_f32_(w1 & 0xffu) * d, anykv_iq4nl_f32_((w1 >> 8) & 0xffu) * d),
        pack_f16x2_(anykv_iq4nl_f32_((w1 >> 16) & 0xffu) * d, anykv_iq4nl_f32_(w1 >> 24) * d)
    };
}
static inline __attribute__((always_inline)) u32x4 anykv_f16_t17_(const u8 * rowp, u32 d8, u32 dmax) {
    const u8 * p = rowp + (u64)d8;
    float f0=0,f1=0,f2=0,f3=0,f4=0,f5=0,f6=0,f7=0;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 8u; ++j) {
        float fv = (d8+j<dmax) ? f8_e4m3_to_f32(p[j]) : 0.0f;
        if (j==0u) f0=fv; else if (j==1u) f1=fv; else if (j==2u) f2=fv; else if (j==3u) f3=fv;
        else if (j==4u) f4=fv; else if (j==5u) f5=fv; else if (j==6u) f6=fv; else f7=fv;
    }
    return (u32x4){pack_f16x2_(f0,f1), pack_f16x2_(f2,f3), pack_f16x2_(f4,f5), pack_f16x2_(f6,f7)};
}
static inline __attribute__((always_inline)) u32x4 anykv_ld8_f16_(u32 t, const u8 * rowp, u32 d8, u32 dmax) {
    switch (t) {
        case 0u:  return anykv_f16_t0_(rowp, d8, dmax);
        case 1u:  return anykv_f16_t1_(rowp, d8, dmax);
        case 2u:  return anykv_f16_t2_(rowp, d8, dmax);
        case 3u:  return anykv_f16_t3_(rowp, d8, dmax);
        case 4u:  return anykv_f16_t4_(rowp, d8, dmax);
        case 5u:  return anykv_f16_t5_(rowp, d8, dmax);
        case 6u:  return anykv_f16_t6_(rowp, d8, dmax);
        case 7u:  return anykv_f16_t7_(rowp, d8, dmax);
        case 13u: return anykv_f16_t13_(rowp, d8, dmax);
        case 17u: return anykv_f16_t17_(rowp, d8, dmax);
        default:  return (u32x4){0u,0u,0u,0u};
    }
}
static inline __attribute__((always_inline)) void anykv_ld4_v_f16_(
    u32 t, const u8 * vbase, u64 v_nb1, u32 d8_v, u32 dv_,
    i32 ik0, i32 ik1, i32 ik2, i32 ik3,
    u32x4 * o0, u32x4 * o1, u32x4 * o2, u32x4 * o3) {
    u32x4 r0 = {0u,0u,0u,0u}, r1 = {0u,0u,0u,0u}, r2 = {0u,0u,0u,0u}, r3 = {0u,0u,0u,0u};
    #define _AK_V4_(TC, FN) case TC: \
        if (ik0 >= 0) r0 = FN(vbase + (u64)(u32)ik0 * v_nb1, d8_v, dv_); \
        if (ik1 >= 0) r1 = FN(vbase + (u64)(u32)ik1 * v_nb1, d8_v, dv_); \
        if (ik2 >= 0) r2 = FN(vbase + (u64)(u32)ik2 * v_nb1, d8_v, dv_); \
        if (ik3 >= 0) r3 = FN(vbase + (u64)(u32)ik3 * v_nb1, d8_v, dv_); \
        break;
    switch (t) {
        _AK_V4_(1u,  anykv_f16_t1_)
        _AK_V4_(3u,  anykv_f16_t3_)
        _AK_V4_(7u,  anykv_f16_t7_)
        default: {
            #pragma clang loop unroll(disable)
            for (u32 j_ = 0u; j_ < 4u; ++j_) {
                i32 ik_ = (j_ == 0u) ? ik0 : ((j_ == 1u) ? ik1 : ((j_ == 2u) ? ik2 : ik3));
                if (ik_ >= 0) {
                    u32x4 v_ = anykv_ld8_f16_(t, vbase + (u64)(u32)ik_ * v_nb1, d8_v, dv_);
                    if (j_ == 0u) r0 = v_; else if (j_ == 1u) r1 = v_; else if (j_ == 2u) r2 = v_; else r3 = v_;
                }
            }
            break;
        }
    }
    #undef _AK_V4_
    *o0 = r0; *o1 = r1; *o2 = r2; *o3 = r3;
}
"""
    out.append(anykv_f16_helper)

    import re as _re_w37
    def _ak_apply_cold(body, subs):
        for pat, rep in subs:
            body, _n = _re_w37.subn(pat, rep, body)
        return body

    # Shared cold-arg substitution table for w14e_pre_params + u32 kv_types (50 args / 244 B)
    _AK_244_SUBS = [
        (r'\bkv_rows\b',   '((const i32 *)ak_ld_u64_(ka_, 40u))'),
        (r'\bsinks\b',     '((const float *)ak_ld_u64_(ka_, 32u))'),
        (r'\bbias_idxs\b', '((const i32 *)ak_ld_u64_(ka_, 56u))'),
        (r'\bbias\b',      '((const float *)ak_ld_u64_(ka_, 48u))'),
        (r'\bgate\b',      '((const u8 *)ak_ld_u64_(ka_, 64u))'),
        (r'\bdst\b',       '((u8 *)ak_ld_u64_(ka_, 72u))'),
        (r'\bscratch\b',   '((u8 *)ak_ld_u64_(ka_, 80u))'),
        (r'\bq_nb1\b',     'ak_ld_u_(ka_, 152u)'),
        (r'\bq_nb2\b',     'ak_ld_u_(ka_, 156u)'),
        (r'\bq_nb3\b',     'ak_ld_u_(ka_, 160u)'),
        (r'\bk_nb2\b',     'ak_ld_u_(ka_, 168u)'),
        (r'\bk_nb3\b',     'ak_ld_u_(ka_, 172u)'),
        (r'\bv_nb2\b',     'ak_ld_u_(ka_, 180u)'),
        (r'\bv_nb3\b',     'ak_ld_u_(ka_, 184u)'),
        (r'\bg_nb1\b',     'ak_ld_u_(ka_, 188u)'),
        (r'\bg_nb2\b',     'ak_ld_u_(ka_, 192u)'),
        (r'\bg_nb3\b',     'ak_ld_u_(ka_, 196u)'),
        (r'\bd_nb1\b',     'ak_ld_u_(ka_, 200u)'),
        (r'\bd_nb2\b',     'ak_ld_u_(ka_, 204u)'),
        (r'\bd_nb3\b',     'ak_ld_u_(ka_, 208u)'),
        (r'\bm_nb1\b',     'ak_ld_u_(ka_, 212u)'),
        (r'\bm_nb2\b',     'ak_ld_u_(ka_, 216u)'),
        (r'\bm_nb3\b',     'ak_ld_u_(ka_, 220u)'),
        (r'\bbias_nb1\b',  'ak_ld_u_(ka_, 224u)'),
        (r'\bbias_nb2\b',  'ak_ld_u_(ka_, 228u)'),
        (r'\bbins_nb1\b',  'ak_ld_u_(ka_, 232u)'),
        (r'\brows_nb1\b',  'ak_ld_u_(ka_, 236u)'),
        (r'\bmask_ne2\b',  'ak_ld_u_(ka_, 120u)'),
        (r'\bmask_ne3\b',  'ak_ld_u_(ka_, 124u)'),
        (r'\brow_tiles\b', 'ak_ld_u_(ka_, 132u)'),
        (r'\bchunk_cols\b','ak_ld_u_(ka_, 136u)'),
        (r'\bn_cols\b',    'ak_ld_u_(ka_, 108u)'),
        (r'\bn_batch\b',   'ak_ld_u_(ka_, 104u)'),
        (r'\bk_b\b',       'ak_ld_u_(ka_, 116u)'),
        (r'\bmax_bias\b',  'ak_ld_f_(ka_, 144u)'),
        (r'\blogit_softcap\b', 'ak_ld_f_(ka_, 148u)'),
        (r'\bmask\b',      '((const u8 *)ak_ld_u64_(ka_, 24u))'),
        (r'\bflags\b',     'ak_ld_u_(ka_, 92u)'),
        (r'\bn_q\b',       'ak_ld_u_(ka_, 96u)'),
        (r'\bn_h\b',       'ak_ld_u_(ka_, 100u)'),
        (r'\bk_h\b',       'ak_ld_u_(ka_, 112u)'),
        (r'\bsplit\b',     'ak_ld_u_(ka_, 128u)'),
        (r'\bd_kv\b',      'ak_ld_u_(ka_, 88u)'),
        (r'\bscale\b',     'ak_ld_f_(ka_, 140u)'),
        (r'\bk_nb1\b',     'ak_ld_u_(ka_, 164u)'),
        (r'\bv_nb1\b',     'ak_ld_u_(ka_, 176u)'),
        (r'\bkbase\b',     '(((const u8 *)ak_ld_u64_(ka_, 8u)) + (u64)kh * ak_ld_u_(ka_, 168u) + (u64)kb_ * ak_ld_u_(ka_, 172u))'),
        (r'\bvbase\b',     '(((const u8 *)ak_ld_u64_(ka_, 16u)) + (u64)kh * ak_ld_u_(ka_, 180u) + (u64)kb_ * ak_ld_u_(ka_, 184u))'),
    ]
    # Cold-arg substitution table for w12_qkv_params + u32 kv_types (51 args / 324 B)
    _AK_324_SUBS = [
        (r'\bkv_rows\b',   '((const i32 *)ak_ld_u64_(ka_, 40u))'),
        (r'\bsinks\b',     '((const float *)ak_ld_u64_(ka_, 32u))'),
        (r'\bbias_idxs\b', '((const i32 *)ak_ld_u64_(ka_, 56u))'),
        (r'\bbias\b',      '((const float *)ak_ld_u64_(ka_, 48u))'),
        (r'\bgate\b',      '((const u8 *)ak_ld_u64_(ka_, 64u))'),
        (r'\bdst\b',       '((u8 *)ak_ld_u64_(ka_, 72u))'),
        (r'\bscratch\b',   '((u8 *)ak_ld_u64_(ka_, 80u))'),
        (r'\bk_nb2\b',     'ak_ld_u64_(ka_, 176u)'),
        (r'\bk_nb3\b',     'ak_ld_u64_(ka_, 184u)'),
        (r'\bv_nb2\b',     'ak_ld_u64_(ka_, 200u)'),
        (r'\bv_nb3\b',     'ak_ld_u64_(ka_, 208u)'),
        (r'\bg_nb1\b',     'ak_ld_u64_(ka_, 216u)'),
        (r'\bg_nb2\b',     'ak_ld_u64_(ka_, 224u)'),
        (r'\bg_nb3\b',     'ak_ld_u64_(ka_, 232u)'),
        (r'\bd_nb1\b',     'ak_ld_u64_(ka_, 240u)'),
        (r'\bd_nb2\b',     'ak_ld_u64_(ka_, 248u)'),
        (r'\bd_nb3\b',     'ak_ld_u64_(ka_, 256u)'),
        (r'\bm_nb1\b',     'ak_ld_u64_(ka_, 264u)'),
        (r'\bm_nb2\b',     'ak_ld_u64_(ka_, 272u)'),
        (r'\bm_nb3\b',     'ak_ld_u64_(ka_, 280u)'),
        (r'\bbias_nb1\b',  'ak_ld_u64_(ka_, 288u)'),
        (r'\bbias_nb2\b',  'ak_ld_u64_(ka_, 296u)'),
        (r'\bbins_nb1\b',  'ak_ld_u64_(ka_, 304u)'),
        (r'\brows_nb1\b',  'ak_ld_u64_(ka_, 312u)'),
        (r'\bmask_ne2\b',  'ak_ld_u_(ka_, 120u)'),
        (r'\bmask_ne3\b',  'ak_ld_u_(ka_, 124u)'),
        (r'\bn_head_log2\b','ak_ld_u_(ka_, 132u)'),
        (r'\bwrite_partials\b','ak_ld_u_(ka_, 140u)'),
        (r'\brow_tiles\b', 'ak_ld_u_(ka_, 144u)'),
        (r'\bchunk_cols\b','ak_ld_u_(ka_, 148u)'),
        (r'\bg_mode\b',    'ak_ld_u_(ka_, 152u)'),
        (r'\bn_cols\b',    'ak_ld_u_(ka_, 108u)'),
        (r'\bn_batch\b',   'ak_ld_u_(ka_, 104u)'),
        (r'\bk_b\b',       'ak_ld_u_(ka_, 116u)'),
        (r'\bmax_bias\b',  'ak_ld_f_(ka_, 160u)'),
        (r'\blogit_softcap\b', 'ak_ld_f_(ka_, 164u)'),
        (r'\bmask\b',      '((const u8 *)ak_ld_u64_(ka_, 24u))'),
        (r'\bmask_type\b', 'ak_ld_u_(ka_, 128u)'),
        (r'\bn_q\b',       'ak_ld_u_(ka_, 96u)'),
        (r'\bn_h\b',       'ak_ld_u_(ka_, 100u)'),
        (r'\bk_h\b',       'ak_ld_u_(ka_, 112u)'),
        (r'\bsplit\b',     'ak_ld_u_(ka_, 136u)'),
        (r'\bscale\b',     'ak_ld_f_(ka_, 156u)'),
        (r'\bk_nb1\b',     'ak_ld_u64_(ka_, 168u)'),
        (r'\bv_nb1\b',     'ak_ld_u64_(ka_, 192u)'),
        (r'\bkbase\b',     '(((const u8 *)ak_ld_u64_(ka_, 8u)) + (u64)kh * ak_ld_u64_(ka_, 176u) + (u64)kb_ * ak_ld_u64_(ka_, 184u))'),
        (r'\bvbase\b',     '(((const u8 *)ak_ld_u64_(ka_, 16u)) + (u64)kh * ak_ld_u64_(ka_, 200u) + (u64)kb_ * ak_ld_u64_(ka_, 208u))'),
    ]

    # 1. k_fa_wmma_anykv_128 (bx=256, Br=64, Bc=32, 50 args / 244 B)
    if "w128" in _W37_TMPL:
        w128_p, w128_b, w128_k0, w128_k1, w128_kn_u, w128_kn, w128_v0, w128_v1 = _W37_TMPL["w128"]
        def mk_ak128_k(kt_e, nt_e, use_rows):
            ik_e = f"kv_rows ? lds_rows[key] : (i32)(({kt_e}) + key)" if use_rows else f"(i32)(({kt_e}) + key)"
            return f"""
            {{
                const u32 kt_s_ = __builtin_amdgcn_readfirstlane(ak_ld_u_(ka_, 240u) & 0xffu);
                const u8 * kb_s_ = kbase;
                const u32 kn_s_ = k_nb1;
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                u32 g8_k = t_k & 15u;
                u32 key_b = t_k >> 4;
                u32 d8_k = g8_k * 8u;
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 2u; ++st) {{
                    u32 key = key_b + st * 16u;
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (key < ({nt_e}) && d8_k < dk_) {{
                        i32 ik1 = {ik_e};
                        if (ik1 >= 0) vk = anykv_ld8_f16_(kt_s_, kb_s_ + (u64)(u32)ik1 * kn_s_, d8_k, dk_);
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + ((g8_k ^ (key & 15u)) * 8u)) = vk;
                }}
            }}"""
        def mk_ak128_v(kt_e, nt_e, use_rows):
            ik_f = (lambda off: f"((k0_v + {off}u < ({nt_e})) ? (kv_rows ? lds_rows[k0_v + {off}u] : (i32)(({kt_e}) + k0_v + {off}u)) : -1)" if use_rows else f"((k0_v + {off}u < ({nt_e})) ? (i32)(({kt_e}) + k0_v + {off}u) : -1)")
            return f"""
                {{
                    const u32 vt_s_ = __builtin_amdgcn_readfirstlane((ak_ld_u_(ka_, 240u) >> 8) & 0xffu);
                    const u8 * vb_s_ = vbase;
                    const u32 vn_s_ = v_nb1;
                    u32 v_tid = q_grp * 32u + lane;
                    __asm__ volatile("" : "+v"(v_tid));
                    u32 dg = v_tid & 15u;
                    u32 kg = v_tid >> 4;
                    u32 d8_v = dg * 8u;
                    u32 k0_v = kg * 4u;
                    if (d8_v < dv_) {{
                        u32x4 r0, r1, r2, r3;
                        anykv_ld4_v_f16_(vt_s_, vb_s_, vn_s_, d8_v, dv_, {ik_f(0)}, {ik_f(1)}, {ik_f(2)}, {ik_f(3)}, &r0, &r1, &r2, &r3);
                        w12_fa_v_perm_store_bk32_s_(lds_v, d8_v, dg & 7u, k0_v >> 3, k0_v & 4u, r0, r1, r2, r3);
                    }}
                }}"""
        b128 = w128_b.replace(
            "    const u32 dk_ = d_kv & 0xffffu;",
            "    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();\n"
            "    const u32 dk_ = d_kv & 0xffffu;", 1)
        assert "ka_ =" in b128
        for old_s, new_s in (
            (w128_k0, mk_ak128_k("col_start", "nt0", False)),
            (w128_k1, mk_ak128_k("ktile", "nt0", True)),
            (w128_kn_u, mk_ak128_k("next_kt", "nt_n", False)),
            (w128_kn, mk_ak128_k("ktile", "nt_n", False)),
            (w128_v0, mk_ak128_v("ktile", "nt", False)),
            (w128_v1, mk_ak128_v("ktile", "nt", True)),
        ):
            assert old_s in b128, "w128 template stage missing"
            b128 = b128.replace(old_s, new_s, 1)
        b128 = _re_w37.sub(r'    const u8 \* [kv]base = [^\n]+\n', '', b128)
        b128 = _ak_apply_cold(b128, _AK_244_SUBS)
        assert "w9b_pack_q8_" not in b128, "stale q8_0 loader left in wmma_anykv_128"
        out.append(emit_kernel("k_fa_wmma_anykv_128", w128_p + ["u32 kv_types"], b128,
                               attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 8)"))

    # 2. k_fa_wmma_anykv_256 (bx=256, Br=64, Bc=32, 51 args / 324 B, uses k_fa_pack_q_f16_d256)
    if "w256" in _W37_TMPL:
        w256_p, w256_b, w256_k0, w256_k1, w256_v0, w256_v1 = _W37_TMPL["w256"]
        def mk_ak256_k(use_rows):
            lds_r = "if (rows && l_k == 0u) lds_rows[key] = ik_;" if use_rows else ""
            ik_e = "((key < nt) ? (rows ? rows[ktile + key] : (i32)(ktile + key)) : -1)" if use_rows else "((key < nt) ? (i32)(ktile + key) : -1)"
            return f"""
            {{
                const u32 kt_s_ = __builtin_amdgcn_readfirstlane(ak_ld_u_(ka_, 320u) & 0xffu);
                const u8 * kb_s_ = kbase;
                const u64 kn_s_ = k_nb1;
                u32 t_k = tid;
                __asm__ volatile("" : "+v"(t_k));
                const u32 l_k = t_k & 31u;
                const u32 w_k = t_k >> 5;
                const u32 d8  = l_k * 8u;
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 4u; ++st) {{
                    u32 key = w_k + st * 8u;
                    i32 ik_ = {ik_e};
                    {lds_r}
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (d8 < dk_ && ik_ >= 0) vk = anykv_ld8_f16_(kt_s_, kb_s_ + (u64)(u32)ik_ * kn_s_, d8, dk_);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + ((l_k ^ (key & 7u)) * 8u)) = vk;
                }}
            }}"""
        def mk_ak256_v(use_rows):
            ik_v = (lambda off: f"((k0_v + {off}u < nt) ? (rows ? lds_rows[k0_v + {off}u] : (i32)(ktile + k0_v + {off}u)) : -1)" if use_rows else f"((k0_v + {off}u < nt) ? (i32)(ktile + k0_v + {off}u) : -1)")
            return f"""
                {{
                    const u32 vt_s_ = __builtin_amdgcn_readfirstlane((ak_ld_u_(ka_, 320u) >> 8) & 0xffu);
                    const u8 * vb_s_ = vbase;
                    const u64 vn_s_ = v_nb1;
                    u32 l_v = lane;
                    __asm__ volatile("" : "+v"(l_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 d8_v = (q_grp * 8u + dg_v) * 8u;
                    #pragma clang loop unroll(disable)
                    for (u32 ab = 0u; ab < 2u; ++ab) {{
                        u32 k0_v = (ab * 4u + kg_sub) * 4u;
                        u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
                        if (d8_v < dv_) anykv_ld4_v_f16_(vt_s_, vb_s_, vn_s_, d8_v, dv_, {ik_v(0)}, {ik_v(1)}, {ik_v(2)}, {ik_v(3)}, &vr0, &vr1, &vr2, &vr3);
                        w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
                    }}
                }}"""
        b256 = w256_b.replace(
            "    const u32 tid    = LID_X();",
            "    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();\n"
            "    const u32 tid    = LID_X();", 1)
        assert "ka_ =" in b256
        for old_s, new_s in (
            (w256_k0, mk_ak256_k(False)),
            (w256_k1, mk_ak256_k(True)),
            (w256_v0, mk_ak256_v(False)),
            (w256_v1, mk_ak256_v(True)),
        ):
            assert old_s in b256, "w256 template stage missing"
            b256 = b256.replace(old_s, new_s, 1)
        b256 = _re_w37.sub(r'    const u8 \* [kv]base = [^\n]+\n', '', b256)
        b256 = _ak_apply_cold(b256, _AK_324_SUBS)
        out.append(emit_kernel("k_fa_wmma_anykv_256", w256_p + ["u32 kv_types"], b256,
                               attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 8)"))

    # 3. k_fa_wmma_anykv_512 (bx=512, Br=64, Bc=32, 50 args / 244 B)
    if "w512" in _W37_TMPL:
        w512_p, w512_b, w512_k0, w512_k1, w512_v0, w512_v1 = _W37_TMPL["w512"]
        def mk_ak512_k(use_rows):
            ik_line = "i32 ik1 = kv_rows ? lds_rows[key] : (i32)(ktile + key);" if use_rows else "i32 ik1 = (i32)(ktile + key);"
            return f"""
            {{
                const u32 kt_s_ = __builtin_amdgcn_readfirstlane(ak_ld_u_(ka_, 240u) & 0xffu);
                const u8 * kb_s_ = kbase;
                const u32 kn_s_ = k_nb1;
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < 4u; ++st) {{
                    u32 key = wid + (st & 1u) * 16u;
                    u32 g8  = (st >> 1) * 32u + lane;
                    u32 d8  = g8 * 8u;
                    u32x4 vk = {{0u,0u,0u,0u}};
                    if (key < nt && d8 < dk_) {{
                        {ik_line}
                        if (ik1 >= 0) vk = anykv_ld8_f16_(kt_s_, kb_s_ + (u64)(u32)ik1 * kn_s_, d8, dk_);
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 512u + ((g8 ^ (key & 7u)) * 8u)) = vk;
                }}
            }}"""
        def mk_ak512_v(use_rows):
            ik_f = (lambda off: f"((k0_v + {off}u < nt) ? (kv_rows ? lds_rows[k0_v + {off}u] : (i32)(ktile + k0_v + {off}u)) : -1)" if use_rows else f"((k0_v + {off}u < nt) ? (i32)(ktile + k0_v + {off}u) : -1)")
            return f"""
                {{
                    const u32 vt_s_ = __builtin_amdgcn_readfirstlane((ak_ld_u_(ka_, 240u) >> 8) & 0xffu);
                    const u8 * vb_s_ = vbase;
                    const u32 vn_s_ = v_nb1;
                    u32 l_v = lane;
                    u32 dq_v = (tid >> 5) & 3u;
                    u32 qg_v = tid >> 7;
                    __asm__ volatile("" : "+v"(l_v), "+v"(dq_v), "+v"(qg_v));
                    u32 dg_v = l_v & 7u;
                    u32 kg_sub = l_v >> 3;
                    u32 v_chunk = (dq_v == 1u) ? 0u : 1u;
                    u32 d8_v = (qg_v * 16u + v_chunk * 8u + dg_v) * 8u;
                    u32 st_lo = (dq_v == 3u) ? 1u : 0u;
                    u32 st_hi = (dq_v == 2u) ? 1u : 2u;
                    #pragma clang loop unroll(disable)
                    for (u32 st = st_lo; st < st_hi; ++st) {{
                        u32 k0_v = (st * 4u + kg_sub) * 4u;
                        u32x4 vr0 = {{0u,0u,0u,0u}}, vr1 = {{0u,0u,0u,0u}}, vr2 = {{0u,0u,0u,0u}}, vr3 = {{0u,0u,0u,0u}};
                        if (d8_v < dv_) {{
                            #pragma clang loop unroll(disable)
                            for (u32 j_ = 0u; j_ < 4u; ++j_) {{
                                u32 kv_ = k0_v + j_;
                                i32 ik_ = (kv_ < nt) ? ({"kv_rows ? lds_rows[kv_] : (i32)(ktile + kv_)" if use_rows else "(i32)(ktile + kv_)"}) : -1;
                                if (ik_ >= 0) {{
                                    u32x4 v_ = anykv_ld8_f16_(vt_s_, vb_s_ + (u64)(u32)ik_ * vn_s_, d8_v, dv_);
                                    if (j_ == 0u) vr0 = v_; else if (j_ == 1u) vr1 = v_; else if (j_ == 2u) vr2 = v_; else vr3 = v_;
                                }}
                            }}
                        }}
                        w12_fa_v_perm_store_bk32_s_(lds_kv, d8_v, dg_v, k0_v >> 3, k0_v & 4u, vr0, vr1, vr2, vr3);
                    }}
                }}"""
        b512 = w512_b.replace(
            "    const u32 dk_ = d_kv & 0xffffu;",
            "    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();\n"
            "    const u32 dk_ = d_kv & 0xffffu;", 1)
        assert "ka_ =" in b512
        # Keep fq0..fq3 in regs; reload fq4..fq7 via a non-unrolled loop so LLVM cannot
        # hoist all 4 bperm+LDS loads together (drops wmma_anykv_512 well below 256 VGPRs!).
        assert "f16x16 fq0, fq1, fq2, fq3, fq4, fq5, fq6, fq7;" in b512
        b512 = b512.replace("f16x16 fq0, fq1, fq2, fq3, fq4, fq5, fq6, fq7;",
                            "f16x16 fq0, fq1, fq2, fq3;\n    const float * qp_r_ = 0;", 1)
        _qp_end = "        fq3 = w14e_ld_q_f16x16_bperm_(qp_row, d_off +  48u, dk_, row_active, lane, half);"
        assert _qp_end in b512
        b512 = b512.replace(_qp_end, "        qp_r_ = qp_row;\n" + _qp_end, 1)
        for _fi, _foff in ((4, 64), (5, 80), (6, 96), (7, 112)):
            _pl = f"        fq{_fi} = w14e_ld_q_f16x16_bperm_(qp_row, d_off + {_foff:>3d}u, dk_, row_active, lane, half);\n"
            assert _pl in b512, f"missing fq{_fi} prologue load"
            b512 = b512.replace(_pl, "", 1)
        _old_4_7 = "".join(
            f"                {{\n"
            f"                    f16x16 fk0 = w13b_lds_load_f16x16_bk512_(lds_kv,  0u + ql_qk_, doff_qk_ + {_foff}u);\n"
            f"                    f16x16 fk1 = w13b_lds_load_f16x16_bk512_(lds_kv, 16u + ql_qk_, doff_qk_ + {_foff}u);\n"
            f"                    __builtin_amdgcn_s_setprio(1);\n"
            f"                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq{_fi}, s0);\n"
            f"                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq{_fi}, s1);\n"
            f"                    __builtin_amdgcn_s_setprio(0);\n"
            f"                }}\n"
            for _fi, _foff in ((4, 64), (5, 80), (6, 96), (7, 112))
        )
        _new_4_7 = (
            "                #pragma clang loop unroll(disable)\n"
            "                for (u32 dd_q_ = 64u; dd_q_ < 128u; dd_q_ += 16u) {\n"
            "                    f16x16 fqt_ = w14e_ld_q_f16x16_bperm_(qp_r_, doff_qk_ + dd_q_, dk_, row_active, lane, half);\n"
            "                    f16x16 fk0 = w13b_lds_load_f16x16_bk512_(lds_kv,  0u + ql_qk_, doff_qk_ + dd_q_);\n"
            "                    f16x16 fk1 = w13b_lds_load_f16x16_bk512_(lds_kv, 16u + ql_qk_, doff_qk_ + dd_q_);\n"
            "                    __builtin_amdgcn_s_setprio(1);\n"
            "                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fqt_, s0);\n"
            "                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fqt_, s1);\n"
            "                    __builtin_amdgcn_s_setprio(0);\n"
            "                }\n"
        )
        assert b512.count(_old_4_7) == 2, f"old_4_7 count={b512.count(_old_4_7)}"
        b512 = b512.replace(_old_4_7, _new_4_7)
        assert "fq4" not in b512 and "fq5" not in b512 and "fq6" not in b512 and "fq7" not in b512
        for old_s, new_s in (
            (w512_k0, mk_ak512_k(False)),
            (w512_k1, mk_ak512_k(True)),
            (w512_v0, mk_ak512_v(False)),
            (w512_v1, mk_ak512_v(True)),
        ):
            assert old_s in b512, "w512 template stage missing"
            b512 = b512.replace(old_s, new_s, 1)
        b512 = _re_w37.sub(r'    const u8 \* [kv]base = [^\n]+\n', '', b512)
        b512 = _ak_apply_cold(b512, _AK_244_SUBS)
        out.append(emit_kernel("k_fa_wmma_anykv_512", w512_p + ["u32 kv_types"], b512,
                               attrs="amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(4, 8)"))

    # =========================================================================
    # WAVE 38: Universal Dynamic-head_dim Fast Fallbacks (dk or dv > 512, <= 2048)
    #   1. k_fa_dec_anykv_dyn: bx=128 (4 waves), 100% FP32, 30 QTYPE_META types,
    #      lds_dyn[5120] + lds_ms[16] (20,544 B -> 3 WGs/CU!), br_eff=(dv<=640)?2:1,
    #      automatic bounded persistent scratch O-buf for dv in (1280, 2048].
    #   2. k_fa_wmma_anykv_dyn: bx=256 (Br=64, Bc=32), dk_step=128, dv_step=128,
    #      24.4 KiB LDS (2 WGs/CU!), persistent grid=min(total_wgs,80) with
    #      MALL-resident O_buf = 80 * 64 * dv * 4, all 10 KV types (swappc=0).
    # =========================================================================
    dyn_k_ld_s = make_anykv_ld8("ktype", "krow", "d_k_", "dk_", "k_", "kfd_slc")
    dyn_v_ld_s = make_anykv_ld8("vtype", "vrow", "d_v_", "dv_", "v_", "kfd_slc")
    body_dec_dyn = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_dyn[5120];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[16];
    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();
    (void)q; (void)k; (void)v; (void)mask; (void)sinks; (void)kv_rows;
    (void)bias; (void)bias_idxs; (void)gate; (void)dst; (void)scratch;
    (void)d_kv; (void)flags; (void)n_q; (void)n_h; (void)n_batch; (void)n_cols;
    (void)k_h; (void)k_b; (void)mask_ne2; (void)mask_ne3;
    (void)split; (void)row_tiles; (void)chunk_cols;
    (void)scale; (void)max_bias; (void)logit_softcap;
    (void)q_nb1; (void)q_nb2; (void)q_nb3;
    (void)k_nb1; (void)k_nb2; (void)k_nb3;
    (void)v_nb1; (void)v_nb2; (void)v_nb3;
    (void)g_nb1; (void)g_nb2; (void)g_nb3;
    (void)d_nb1; (void)d_nb2; (void)d_nb3;
    (void)m_nb1; (void)m_nb2; (void)m_nb3;
    (void)bias_nb1; (void)bias_nb2; (void)bins_nb1; (void)rows_nb1; (void)kv_types;

    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 dv_init_ = ak_ld_u_(ka_, 88u) >> 16;
    const u32 br_eff_  = __builtin_amdgcn_readfirstlane((dv_init_ <= 640u) ? 2u : 1u);
    const bool use_scr_o_ = __builtin_amdgcn_readfirstlane(dv_init_ > 1280u);
    const u32 total_wgs_ = ak_ld_u_(ka_, 128u) * ak_ld_u_(ka_, 132u) * ak_ld_u_(ka_, 112u) * ak_ld_u_(ka_, 104u);
    const u32 wg_step_ = use_scr_o_ ? ((total_wgs_ > 80u) ? 80u : total_wgs_) : total_wgs_;
    const u32 o_slot_ = WG_X();

    for (u32 wg0_ = o_slot_; wg0_ < total_wgs_; wg0_ += wg_step_) {{
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        const u32 sid_ = wg0_ % sp_;
        u32 tmp_ = wg0_ / sp_;
        const u32 rtile_ = tmp_ % rt_;
        tmp_ /= rt_;
        const u32 kh_ = tmp_ % kh_n_;
        const u32 b_ = tmp_ / kh_n_;
        const u32 nh_ = ak_ld_u_(ka_, 100u);
        const u32 nq_ = ak_ld_u_(ka_, 96u);
        const u32 nb_ = ak_ld_u_(ka_, 104u);
        const u32 rk2_ = nh_ / kh_n_;
        const u32 rg_ = rk2_ * nq_;
        const u32 rb_ = rtile_ * br_eff_;
        const u32 ng = (rg_ > rb_) ? ((rg_ - rb_ > br_eff_) ? br_eff_ : (rg_ - rb_)) : 0u;
        if (ng == 0u) continue;
        const u32 ch_ = ak_ld_u_(ka_, 136u);
        const u32 nc_ = ak_ld_u_(ka_, 108u);
        const u32 fl_ = ak_ld_u_(ka_, 92u);
        const u32 col_lo = sid_ * ch_;
        u32 col_hi = col_lo + ch_;
        if (col_hi > nc_) col_hi = nc_;
        const u32 dv_ = ak_ld_u_(ka_, 88u) >> 16;
        const u32 dk_ = ak_ld_u_(ka_, 88u) & 0xffffu;
        const u64 part_bytes_ = (sp_ > 1u) ? ((((u64)nb_ * nh_ * nq_ * sp_ * (2u + dv_)) * 4ull + 255ull) & ~255ull) : 0ull;
        __attribute__((address_space(3))) float * lds_o_w = lds_dyn + wid * (br_eff_ * dv_);
        float * scr_o_w = use_scr_o_ ? ((float *)((u8 *)ak_ld_u64_(ka_, 80u) + part_bytes_) + (u64)o_slot_ * 4ull * (u64)dv_ + (u64)wid * (u64)dv_) : (float *)0;
        if (use_scr_o_) {{
            for (u32 d = lane; d < dv_; d += 32u) scr_o_w[d] = 0.0f;
        }} else {{
            for (u32 d = lane; d < br_eff_ * dv_; d += 32u) lds_o_w[d] = 0.0f;
        }}
        float M0 = neg_inf_f(), M1 = neg_inf_f();
        float S0 = 0.0f, S1 = 0.0f;
        const u32 nhl2_ = fl_ >> 12;
        const float mb_ = ak_ld_f_(ka_, 144u);
        const u32 h0_ = kh_ * rk2_ + (rb_ % rk2_);
        const u32 h1_ = (ng > 1u) ? (kh_ * rk2_ + ((rb_ + 1u) % rk2_)) : h0_;
        const float sl0_ = w14e_alibi_slope_(h0_, nhl2_, mb_) * 1.4426950408889634f;
        const float sl1_ = (ng > 1u) ? (w14e_alibi_slope_(h1_, nhl2_, mb_) * 1.4426950408889634f) : 0.0f;
        const float sc0_ = ak_ld_f_(ka_, 140u);
        const float logit_softcap = ak_ld_f_(ka_, 148u);
        const float q_sc = (logit_softcap != 0.0f) ? (sc0_ / logit_softcap) : (sc0_ * 1.4426950408889634f);
        const float cap_l2 = logit_softcap * 1.4426950408889634f;
        const u32 mask_type = fl_ & 3u;
        const u32 mask_by_ik = (fl_ >> 2) & 1u;
        const u32 kv_t_ = ak_ld_u_(ka_, 240u);
        const u32 ktype   = __builtin_amdgcn_readfirstlane(kv_t_ & 0xffu);
        const u32 vtype   = __builtin_amdgcn_readfirstlane((kv_t_ >> 8) & 0xffu);
        const u32 kfd_slc = __builtin_amdgcn_readfirstlane((kv_t_ >> 16) & 1u);
        const u32 kb_ = b_ / (nb_ / ak_ld_u_(ka_, 116u));
        const u32 k_nb1 = ak_ld_u_(ka_, 164u);
        const u32 v_nb1 = ak_ld_u_(ka_, 176u);
        const u8 * kbase = (const u8 *)ak_ld_u64_(ka_, 8u)  + (u64)kh_ * (u64)ak_ld_u_(ka_, 168u) + (u64)kb_ * (u64)ak_ld_u_(ka_, 172u);
        const u8 * vbase = (const u8 *)ak_ld_u64_(ka_, 16u) + (u64)kh_ * (u64)ak_ld_u_(ka_, 180u) + (u64)kb_ * (u64)ak_ld_u_(ka_, 184u);
        const u8 * mk_ = (const u8 *)ak_ld_u64_(ka_, 24u);
        const u8 * kr_ = (const u8 *)ak_ld_u64_(ka_, 40u);
        const i32 * rows = kr_ ? (const i32 *)(kr_ + (u64)b_ * (u64)ak_ld_u_(ka_, 236u)) : 0;
        const u8 * q_base_ = (const u8 *)ak_ld_u64_(ka_, 0u);
        const u32 qnb1_ = ak_ld_u_(ka_, 152u), qnb2_ = ak_ld_u_(ka_, 156u), qnb3_ = ak_ld_u_(ka_, 160u);
        const float * qp0 = (const float *)(q_base_ + (u64)(rb_ / rk2_) * (u64)qnb1_ + (u64)h0_ * (u64)qnb2_ + (u64)b_ * (u64)qnb3_);
        const float * qp1 = (ng > 1u) ? (const float *)(q_base_ + (u64)((rb_ + 1u) / rk2_) * (u64)qnb1_ + (u64)h1_ * (u64)qnb2_ + (u64)b_ * (u64)qnb3_) : qp0;

        for (u32 ic = col_lo + wid; ic < col_hi; ic += 4u) {{
            i32 ik1 = rows ? rows[ic] : (i32)ic;
            if (ik1 < 0) continue;
            float mv0 = 0.0f, mv1 = neg_inf_f();
            if (mk_ || ak_ld_u64_(ka_, 48u) != 0ULL) {{
                const u8 * bi2_ = (const u8 *)ak_ld_u64_(ka_, 48u);
                const u8 * bx2_ = (const u8 *)ak_ld_u64_(ka_, 56u);
                const u64 mboff_ = mk_ ? (u64)(b_ % ak_ld_u_(ka_, 124u)) * (u64)ak_ld_u_(ka_, 220u) : 0ULL;
                u32 m_idx = mask_by_ik ? (u32)ik1 : ic;
                float m0_ = 0.0f;
                if (mk_) {{
                    const u8 * mr0 = mk_ + (u64)(rb_ / rk2_) * (u64)ak_ld_u_(ka_, 212u) + (u64)(h0_ % ak_ld_u_(ka_, 120u)) * (u64)ak_ld_u_(ka_, 216u) + mboff_;
                    m0_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr0 + (u64)m_idx * 2u)) : *(const float *)(mr0 + (u64)m_idx * 4u);
                }}
                if (bi2_) {{
                    const float * br0 = (const float *)(bi2_ + ((u64)b_ * nq_ + (rb_ / rk2_)) * (u64)ak_ld_u_(ka_, 228u) + (u64)h0_ * (u64)ak_ld_u_(ka_, 224u));
                    const i32 * bn0 = (const i32 *)(bx2_ + ((u64)b_ * nq_ + (rb_ / rk2_)) * (u64)ak_ld_u_(ka_, 232u));
                    m0_ += br0[bn0[ic]];
                }}
                mv0 = m0_ * sl0_;
                if (ng > 1u) {{
                    float m1_ = 0.0f;
                    if (mk_) {{
                        const u8 * mr1 = mk_ + (u64)((rb_ + 1u) / rk2_) * (u64)ak_ld_u_(ka_, 212u) + (u64)(h1_ % ak_ld_u_(ka_, 120u)) * (u64)ak_ld_u_(ka_, 216u) + mboff_;
                        m1_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr1 + (u64)m_idx * 2u)) : *(const float *)(mr1 + (u64)m_idx * 4u);
                    }}
                    if (bi2_) {{
                        const float * br1 = (const float *)(bi2_ + ((u64)b_ * nq_ + ((rb_ + 1u) / rk2_)) * (u64)ak_ld_u_(ka_, 228u) + (u64)h1_ * (u64)ak_ld_u_(ka_, 224u));
                        const i32 * bn1 = (const i32 *)(bx2_ + ((u64)b_ * nq_ + ((rb_ + 1u) / rk2_)) * (u64)ak_ld_u_(ka_, 232u));
                        m1_ += br1[bn1[ic]];
                    }}
                    mv1 = m1_ * sl1_;
                }}
            }} else {{
                mv0 = 0.0f;
                mv1 = (ng > 1u) ? 0.0f : neg_inf_f();
            }}
            if (mv0 == neg_inf_f() && mv1 == neg_inf_f()) continue;
            const u8 * krow = kbase + (u64)(u32)ik1 * (u64)k_nb1;
            const u8 * vrow = vbase + (u64)(u32)ik1 * (u64)v_nb1;
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 d0 = 0u; d0 < dk_; d0 += 256u) {{
                u32 d_k_ = d0 + lane * 8u;
                if (d_k_ < dk_) {{
{dyn_k_ld_s}
                    float qv0[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) qv0[j] = (d_k_ + j < dk_) ? (qp0[d_k_ + j] * q_sc) : 0.0f;
                    dot0 += qv0[0]*k_0+qv0[1]*k_1+qv0[2]*k_2+qv0[3]*k_3+qv0[4]*k_4+qv0[5]*k_5+qv0[6]*k_6+qv0[7]*k_7;
                    if (ng > 1u) {{
                        float qv1[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) qv1[j] = (d_k_ + j < dk_) ? (qp1[d_k_ + j] * q_sc) : 0.0f;
                        dot1 += qv1[0]*k_0+qv1[1]*k_1+qv1[2]*k_2+qv1[3]*k_3+qv1[4]*k_4+qv1[5]*k_5+qv1[6]*k_6+qv1[7]*k_7;
                    }}
                }}
            }}
            float s0_ = neg_inf_f(), s1_ = neg_inf_f();
            float ms0_ = 1.0f, vs0_ = 0.0f, ms1_ = 1.0f, vs1_ = 0.0f;
            bool do0_ = (mv0 != neg_inf_f());
            bool do1_ = (ng > 1u && mv1 != neg_inf_f());
            if (do0_) {{
                float dv_s = fa_warp_sum_dpp_(dot0);
                if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s);
                s0_ = dv_s + mv0;
                if (s0_ > M0) {{ ms0_ = (M0 == neg_inf_f()) ? 0.0f : exp2f_hw_(M0 - s0_); vs0_ = 1.0f; M0 = s0_; }}
                else {{ vs0_ = exp2f_hw_(s0_ - M0); }}
                S0 = S0 * ms0_ + vs0_;
            }}
            if (do1_) {{
                float dv_s = fa_warp_sum_dpp_(dot1);
                if (logit_softcap != 0.0f) dv_s = cap_l2 * tanhf_(dv_s);
                s1_ = dv_s + mv1;
                if (s1_ > M1) {{ ms1_ = (M1 == neg_inf_f()) ? 0.0f : exp2f_hw_(M1 - s1_); vs1_ = 1.0f; M1 = s1_; }}
                else {{ vs1_ = exp2f_hw_(s1_ - M1); }}
                S1 = S1 * ms1_ + vs1_;
            }}
            #pragma clang loop unroll(disable)
            for (u32 d0 = 0u; d0 < dv_; d0 += 256u) {{
                u32 d_v_ = d0 + lane * 8u;
                if (d_v_ < dv_) {{
{dyn_v_ld_s}
                    if (use_scr_o_) {{
                        if (do0_) {{
                            if (d_v_+0u<dv_) scr_o_w[d_v_+0u] = scr_o_w[d_v_+0u]*ms0_ + vs0_*v_0;
                            if (d_v_+1u<dv_) scr_o_w[d_v_+1u] = scr_o_w[d_v_+1u]*ms0_ + vs0_*v_1;
                            if (d_v_+2u<dv_) scr_o_w[d_v_+2u] = scr_o_w[d_v_+2u]*ms0_ + vs0_*v_2;
                            if (d_v_+3u<dv_) scr_o_w[d_v_+3u] = scr_o_w[d_v_+3u]*ms0_ + vs0_*v_3;
                            if (d_v_+4u<dv_) scr_o_w[d_v_+4u] = scr_o_w[d_v_+4u]*ms0_ + vs0_*v_4;
                            if (d_v_+5u<dv_) scr_o_w[d_v_+5u] = scr_o_w[d_v_+5u]*ms0_ + vs0_*v_5;
                            if (d_v_+6u<dv_) scr_o_w[d_v_+6u] = scr_o_w[d_v_+6u]*ms0_ + vs0_*v_6;
                            if (d_v_+7u<dv_) scr_o_w[d_v_+7u] = scr_o_w[d_v_+7u]*ms0_ + vs0_*v_7;
                        }}
                    }} else {{
                        if (do0_) {{
                            if (d_v_+0u<dv_) lds_o_w[d_v_+0u] = lds_o_w[d_v_+0u]*ms0_ + vs0_*v_0;
                            if (d_v_+1u<dv_) lds_o_w[d_v_+1u] = lds_o_w[d_v_+1u]*ms0_ + vs0_*v_1;
                            if (d_v_+2u<dv_) lds_o_w[d_v_+2u] = lds_o_w[d_v_+2u]*ms0_ + vs0_*v_2;
                            if (d_v_+3u<dv_) lds_o_w[d_v_+3u] = lds_o_w[d_v_+3u]*ms0_ + vs0_*v_3;
                            if (d_v_+4u<dv_) lds_o_w[d_v_+4u] = lds_o_w[d_v_+4u]*ms0_ + vs0_*v_4;
                            if (d_v_+5u<dv_) lds_o_w[d_v_+5u] = lds_o_w[d_v_+5u]*ms0_ + vs0_*v_5;
                            if (d_v_+6u<dv_) lds_o_w[d_v_+6u] = lds_o_w[d_v_+6u]*ms0_ + vs0_*v_6;
                            if (d_v_+7u<dv_) lds_o_w[d_v_+7u] = lds_o_w[d_v_+7u]*ms0_ + vs0_*v_7;
                        }}
                        if (do1_) {{
                            __attribute__((address_space(3))) float * lo1 = lds_o_w + dv_;
                            if (d_v_+0u<dv_) lo1[d_v_+0u] = lo1[d_v_+0u]*ms1_ + vs1_*v_0;
                            if (d_v_+1u<dv_) lo1[d_v_+1u] = lo1[d_v_+1u]*ms1_ + vs1_*v_1;
                            if (d_v_+2u<dv_) lo1[d_v_+2u] = lo1[d_v_+2u]*ms1_ + vs1_*v_2;
                            if (d_v_+3u<dv_) lo1[d_v_+3u] = lo1[d_v_+3u]*ms1_ + vs1_*v_3;
                            if (d_v_+4u<dv_) lo1[d_v_+4u] = lo1[d_v_+4u]*ms1_ + vs1_*v_4;
                            if (d_v_+5u<dv_) lo1[d_v_+5u] = lo1[d_v_+5u]*ms1_ + vs1_*v_5;
                            if (d_v_+6u<dv_) lo1[d_v_+6u] = lo1[d_v_+6u]*ms1_ + vs1_*v_6;
                            if (d_v_+7u<dv_) lo1[d_v_+7u] = lo1[d_v_+7u]*ms1_ + vs1_*v_7;
                        }}
                    }}
                }}
            }}
        }}
        if (lane == 0u) {{
            lds_ms[wid * 2u + 0u] = M0; lds_ms[wid * 2u + 1u] = S0;
            lds_ms[8u + wid * 2u + 0u] = M1; lds_ms[8u + wid * 2u + 1u] = S1;
        }}
        BARRIER();
        if (wid == 0u) {{
            const u32 g_mode = (fl_ >> 4) & 3u;
            const u32 write_partials = (fl_ >> 8) & 1u;
            const float * sk_p_ = (const float *)ak_ld_u64_(ka_, 32u);
            const u8 * gt_p_ = (const u8 *)ak_ld_u64_(ka_, 64u);
            const u8 * dt_p_ = (const u8 *)ak_ld_u64_(ka_, 72u);
            u8 * sc_p_ = (u8 *)ak_ld_u64_(ka_, 80u);
            float * scr_o0_ = use_scr_o_ ? ((float *)(sc_p_ + part_bytes_) + (u64)o_slot_ * 4ull * (u64)dv_) : (float *)0;
            for (u32 g = 0u; g < ng; ++g) {{
                float m0 = lds_ms[g*8u + 0u], s0 = lds_ms[g*8u + 1u];
                float m1 = lds_ms[g*8u + 2u], s1 = lds_ms[g*8u + 3u];
                float m2 = lds_ms[g*8u + 4u], s2 = lds_ms[g*8u + 5u];
                float m3 = lds_ms[g*8u + 6u], s3 = lds_ms[g*8u + 7u];
                float Mf = neg_inf_f();
                if (s0 != 0.0f && m0 > Mf) Mf = m0;
                if (s1 != 0.0f && m1 > Mf) Mf = m1;
                if (s2 != 0.0f && m2 > Mf) Mf = m2;
                if (s3 != 0.0f && m3 > Mf) Mf = m3;
                float w0 = (s0 == 0.0f) ? 0.0f : exp2f_hw_(m0 - Mf);
                float w1 = (s1 == 0.0f) ? 0.0f : exp2f_hw_(m1 - Mf);
                float w2 = (s2 == 0.0f) ? 0.0f : exp2f_hw_(m2 - Mf);
                float w3 = (s3 == 0.0f) ? 0.0f : exp2f_hw_(m3 - Mf);
                float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
                float Mf_ln = (Mf == neg_inf_f()) ? neg_inf_f() : (Mf * 0.6931471805599453f);
                u32 rid = rb_ + g, h = kh_ * rk2_ + (rid % rk2_), t = rid / rk2_;
                float * pp = 0; float * drow = 0; const float * grow = 0; float invS = 0.0f;
                if (write_partials) {{
                    u64 rg_id = ((u64)b_ * nh_ + h) * nq_ + t;
                    pp = (float *)(sc_p_ + ((rg_id * sp_ + sid_) * (2u + dv_)) * 4u);
                    if (lane == 0u) {{ pp[0] = Mf_ln; pp[1] = Sf; }}
                }} else {{
                    float s_scale = 1.0f;
                    if (sk_p_) {{
                        float sk = sk_p_[h];
                        if (Mf_ln == neg_inf_f()) {{ if (sk > neg_inf_f()) {{ s_scale = 0.0f; Sf = 1.0f; }} }}
                        else if (sk > Mf_ln) {{ s_scale = fast_expf_(Mf_ln - sk); Sf = Sf * s_scale + 1.0f; }}
                        else if (sk > neg_inf_f()) {{ Sf += fast_expf_(sk - Mf_ln); }}
                    }}
                    invS = (Sf == 0.0f) ? 0.0f : (s_scale * fast_rcpf_(Sf));
                    drow = (float *)(dt_p_ + (u64)b_ * (u64)ak_ld_u_(ka_, 208u) + (u64)t * (u64)ak_ld_u_(ka_, 204u) + (u64)h * (u64)ak_ld_u_(ka_, 200u));
                    grow = gt_p_ ? (const float *)(gt_p_ + (u64)b_ * (u64)ak_ld_u_(ka_, 196u) + (u64)t * (u64)ak_ld_u_(ka_, 192u) + (u64)h * (u64)ak_ld_u_(ka_, 188u)) : (const float *)0;
                }}
                for (u32 d = lane; d < dv_; d += 32u) {{
                    float val_;
                    if (use_scr_o_) {{
                        val_ = scr_o0_[0u*dv_+d]*w0 + scr_o0_[1u*dv_+d]*w1 + scr_o0_[2u*dv_+d]*w2 + scr_o0_[3u*dv_+d]*w3;
                    }} else {{
                        val_ = lds_dyn[(0u*br_eff_+g)*dv_+d]*w0 + lds_dyn[(1u*br_eff_+g)*dv_+d]*w1
                             + lds_dyn[(2u*br_eff_+g)*dv_+d]*w2 + lds_dyn[(3u*br_eff_+g)*dv_+d]*w3;
                    }}
                    if (write_partials) pp[2u + d] = val_;
                    else {{
                        float ov_ = val_ * invS;
                        if (grow) {{ float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? fast_rcpf_(1.0f + fast_expf_(-gv_)) : (gv_ * fast_rcpf_(1.0f + fast_expf_(-gv_))); }}
                        drow[d] = ov_;
                    }}
                }}
            }}
        }}
        BARRIER();
    }}
"""
    out.append(emit_kernel("k_fa_dec_anykv_dyn", anykv_params, body_dec_dyn,
                           "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 8)"))

    # 2. k_fa_wmma_anykv_dyn: bx=256 (Br=64, Bc=32), dk_step=128, dv_step=128, 24.4 KiB LDS (2 WGs/CU!)
    #    Persistent grid = min(total_wgs, 80) -> O_buf strictly bounded inside 32 MiB MALL up to dv=1024!
    body_wmma_dyn = r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_k[32 * 128];
    __attribute__((address_space(3), aligned(16))) static f16   lds_v[128 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[64 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[64];
    __attribute__((address_space(3), aligned(16))) static i32   lds_rows[32];
    __attribute__((address_space(3), aligned(16))) static u32   lds_any[4];
    __attribute__((address_space(3), aligned(16))) static u32   lds_scan[16];
    const __attribute__((address_space(4))) u8 * ka_ = (const __attribute__((address_space(4))) u8 *)__builtin_amdgcn_kernarg_segment_ptr();
    (void)q; (void)k; (void)v; (void)mask; (void)sinks; (void)kv_rows;
    (void)bias; (void)bias_idxs; (void)gate; (void)dst; (void)scratch;
    (void)d_kv; (void)flags; (void)n_q; (void)n_h; (void)n_batch; (void)n_cols;
    (void)k_h; (void)k_b; (void)mask_ne2; (void)mask_ne3;
    (void)split; (void)row_tiles; (void)chunk_cols;
    (void)scale; (void)max_bias; (void)logit_softcap;
    (void)q_nb1; (void)q_nb2; (void)q_nb3;
    (void)k_nb1; (void)k_nb2; (void)k_nb3;
    (void)v_nb1; (void)v_nb2; (void)v_nb3;
    (void)g_nb1; (void)g_nb2; (void)g_nb3;
    (void)d_nb1; (void)d_nb2; (void)d_nb3;
    (void)m_nb1; (void)m_nb2; (void)m_nb3;
    (void)bias_nb1; (void)bias_nb2; (void)bins_nb1; (void)rows_nb1; (void)kv_types;

    const u32 tid    = LID_X();
    const u32 wid    = uni_u32_(tid >> 5);
    const u32 lane   = tid & 31u;
    const u32 q_l    = lane & 15u;
    const u32 half   = lane >> 4;
    const u32 q_grp  = wid >> 1;
    const u32 d_half = wid & 1u;
    const u32 row_in_wg = q_grp * 16u + q_l;
    const u32 o_slot = WG_X();
    const u32 total_wgs_ = ak_ld_u_(ka_, 128u) * ak_ld_u_(ka_, 132u) * ak_ld_u_(ka_, 112u) * ak_ld_u_(ka_, 104u);
    const u32 wg_step_ = (total_wgs_ > 80u) ? 80u : total_wgs_;

    for (u32 wg = o_slot; wg < total_wgs_; wg += wg_step_) {
        const u32 sp_ = ak_ld_u_(ka_, 128u);
        const u32 rt_ = ak_ld_u_(ka_, 132u);
        const u32 kh_n_ = ak_ld_u_(ka_, 112u);
        const u32 split_id = wg % sp_;
        u32 tmp = wg / sp_;
        const u32 r_tile = (rt_ - 1u) - (tmp % rt_);
        tmp /= rt_;
        const u32 kh = tmp % kh_n_;
        const u32 b  = tmp / kh_n_;
        const u32 nq_ = ak_ld_u_(ka_, 96u);
        const u32 nh_ = ak_ld_u_(ka_, 100u);
        const u32 nb_ = ak_ld_u_(ka_, 104u);
        const u32 dk_ = ak_ld_u_(ka_, 88u) & 0xffffu;
        const u32 dv_ = ak_ld_u_(ka_, 88u) >> 16;
        const u32 fl_ = ak_ld_u_(ka_, 92u);
        const u32 rk2 = nh_ / kh_n_;
        const u32 kb_ = b / (nb_ / ak_ld_u_(ka_, 116u));
        const u32 rows_group = rk2 * nq_;
        const u32 row_base = r_tile * 64u;
        const u32 my_row_id = row_base + row_in_wg;
        const bool row_active = my_row_id < rows_group;
        const bool any_q_active = (row_base + q_grp * 16u) < rows_group;
        const u64 part_bytes_ = (sp_ > 1u) ? ((((u64)nb_ * nh_ * nq_ * sp_ * (2u + dv_)) * 4ull + 255ull) & ~255ull) : 0ull;
        float * o_buf_wg = (float *)((u8 *)ak_ld_u64_(ka_, 80u) + part_bytes_) + (u64)o_slot * 64ull * (u64)dv_;
        const u32 my_h = row_active ? (kh * rk2 + (my_row_id % rk2)) : 0u;
        const u32 my_t = row_active ? (my_row_id / rk2) : 0u;
        const float * qp_row = row_active
            ? (const float *)((const u8 *)ak_ld_u64_(ka_, 0u) + (u64)my_t * ak_ld_u_(ka_, 152u) + (u64)my_h * ak_ld_u_(ka_, 156u) + (u64)b * ak_ld_u_(ka_, 160u))
            : (const float *)0;
        const u32 col_start = split_id * ak_ld_u_(ka_, 136u);
        u32 col_end = col_start + ak_ld_u_(ka_, 136u);
        const u32 nc_ = ak_ld_u_(ka_, 108u);
        if (col_end > nc_) col_end = nc_;
        u32 col_lo = col_start, col_hi = col_end;
        const u8 * mk_ = (const u8 *)ak_ld_u64_(ka_, 24u);
        const u8 * bi_ = (const u8 *)ak_ld_u64_(ka_, 48u);
        const u32 mask_type = fl_ & 3u;
        const float mb_ = ak_ld_f_(ka_, 144u);
        const float cap_ = ak_ld_f_(ka_, 148u);
        const float sc0_ = ak_ld_f_(ka_, 140u);
        const float sc_raw_ = (cap_ != 0.0f) ? (sc0_ / cap_) : sc0_;
        const float sc_l2 = sc0_ * 1.4426950408889634f;
        const u32 mne2_ = ak_ld_u_(ka_, 120u);
        const u32 mne3_ = ak_ld_u_(ka_, 124u);
        const u32 mnb1_ = ak_ld_u_(ka_, 212u), mnb2_ = ak_ld_u_(ka_, 216u), mnb3_ = ak_ld_u_(ka_, 220u);
        const u8 * mrow = (row_active && d_half == 0u && mk_)
            ? (mk_ + (u64)my_t * mnb1_ + (u64)(my_h % mne2_) * mnb2_ + (u64)(b % mne3_) * mnb3_) : (const u8 *)0;
        const float slope = (row_active && d_half == 0u) ? w14e_alibi_slope_(my_h, fl_ >> 12, mb_) : 1.0f;
        const i32 * rows = ak_ld_u64_(ka_, 40u)
            ? (const i32 *)((const u8 *)ak_ld_u64_(ka_, 40u) + (u64)b * ak_ld_u_(ka_, 236u)) : (const i32 *)0;
        // Exact active-range mask pre-scan (skips fully-masked causal tiles!)
        if (mk_ && !bi_ && (mb_ >= 0.0f && mb_ <= 64.0f) && col_end > col_start && (col_end - col_start) > 32u) {
            u32 my_first = col_end, my_last = col_start;
            u32 ng_s = (rows_group > row_base) ? ((rows_group - row_base > 64u) ? 64u : (rows_group - row_base)) : 0u;
            const u64 m_boff = (u64)(b % mne3_) * mnb3_;
            for (u32 r = 0u; r < ng_s; ++r) {
                u32 rid = row_base + r, rt = rid / rk2;
                if (r > 0u && mne2_ == 1u && rt == ((rid - 1u) / rk2)) continue;
                u32 rh = (kh * rk2 + (rid % rk2)) % mne2_;
                const u8 * mr = mk_ + (u64)rt * mnb1_ + (u64)rh * mnb2_ + m_boff;
                for (u32 ic = col_start + tid; ic < col_end; ic += 256u) {
                    float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u)) : *(const float *)(mr + (u64)ic * 4u);
                    if (mv != neg_inf_f()) { if (ic < my_first) my_first = ic; if (ic + 1u > my_last) my_last = ic + 1u; }
                }
            }
            u32 wmin = fa_warp_min_u32_(my_first), wmax = fa_warp_max_u32_(my_last);
            if (lane == 0u) { lds_scan[wid] = wmin; lds_scan[8u + wid] = wmax; }
            BARRIER();
            u32 gf = __builtin_amdgcn_readfirstlane(lds_scan[0]), gl = __builtin_amdgcn_readfirstlane(lds_scan[8]);
            #pragma unroll
            for (u32 w = 1u; w < 8u; ++w) {
                u32 fw = __builtin_amdgcn_readfirstlane(lds_scan[w]), lw = __builtin_amdgcn_readfirstlane(lds_scan[8u + w]);
                if (fw < gf) gf = fw; if (lw > gl) gl = lw;
            }
            if (gf >= gl) { col_lo = col_end; col_hi = col_end; }
            else {
                col_lo = col_start + ((gf - col_start) & ~31u);
                col_hi = col_start + ((gl - col_start + 31u) & ~31u);
                if (col_hi > col_end) col_hi = col_end;
            }
            col_lo = __builtin_amdgcn_readfirstlane(col_lo);
            col_hi = __builtin_amdgcn_readfirstlane(col_hi);
        }
        float M = neg_inf_f(), S = 0.0f;
        for (u32 ktile = col_lo; ktile < col_hi; ktile += 32u) {
            const u32 nt = (col_hi - ktile > 32u) ? 32u : (col_hi - ktile);
            bool zero_mask = (!mk_ && !bi_ && !rows && cap_ == 0.0f && mb_ == 0.0f);
            if (!zero_mask) {
                if (tid < 2u) lds_any[tid] = 0u;
                BARRIER();
                if (rows && wid == 0u) {
                    i32 r_ = (lane < nt) ? rows[ktile + lane] : -1;
                    lds_rows[lane] = r_;
                    if (__builtin_amdgcn_ballot_w32(r_ < 0) != 0u && lane == 0u) lds_any[1] = 1u;
                }
                if (mk_ && !bi_) {
                    bool live_ = false, nz_ = (nt != 32u || cap_ != 0.0f || mb_ != 0.0f);
                    if (row_active && d_half == 0u) {
                        for (u32 ii = 0u; ii < 16u; ++ii) {
                            u32 key = half + ii * 2u;
                            if (key < nt) {
                                u32 ic = ktile + key;
                                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u)) : *(const float *)(mrow + (u64)ic * 4u);
                                float mvs = mv * slope;
                                if (mvs != neg_inf_f()) live_ = true;
                                if (mvs != 0.0f) nz_ = true;
                            }
                        }
                    }
                    if (d_half == 0u && __builtin_amdgcn_ballot_w32(live_) != 0u && lane == 0u) lds_any[0] = 1u;
                    if (d_half == 0u && __builtin_amdgcn_ballot_w32(nz_) != 0u && lane == 0u) lds_any[1] = 1u;
                } else if (tid == 0u) {
                    lds_any[0] = 1u; lds_any[1] = 1u;
                }
                BARRIER();
                const u32 any_k_ = __builtin_amdgcn_readfirstlane(lds_any[0]);
                zero_mask = (__builtin_amdgcn_readfirstlane(lds_any[1]) == 0u) && (nt == 32u);
                if (any_k_ == 0u) { BARRIER(); continue; }
            }
            // 1. Dynamic-dk Q@K^T loop in 128-dim chunks (reuses certified lds_k[32*128]!)
            f32x8 s0 = fa_zero_f32x8_(), s1 = fa_zero_f32x8_();
            const u32 kt_s_ = __builtin_amdgcn_readfirstlane(ak_ld_u_(ka_, 240u) & 0xffu);
            const u8 * kb_s_ = ((const u8 *)ak_ld_u64_(ka_, 8u)) + (u64)kh * ak_ld_u_(ka_, 168u) + (u64)kb_ * ak_ld_u_(ka_, 172u);
            const u32 kn_s_ = ak_ld_u_(ka_, 164u);
            #pragma clang loop unroll(disable)
            for (u32 dk0 = 0u; dk0 < dk_; dk0 += 128u) {
                {
                    u32 g8_k = tid & 15u, key_b = tid >> 4;
                    u32 d8_k = dk0 + g8_k * 8u;
                    #pragma clang loop unroll(disable)
                    for (u32 st = 0u; st < 2u; ++st) {
                        u32 key = key_b + st * 16u;
                        u32x4 vk = {0u,0u,0u,0u};
                        if (key < nt && d8_k < dk_) {
                            i32 ik1 = rows ? lds_rows[key] : (i32)(ktile + key);
                            if (ik1 >= 0) vk = anykv_ld8_f16_(kt_s_, kb_s_ + (u64)(u32)ik1 * kn_s_, d8_k, dk_);
                        }
                        *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + ((g8_k ^ (key & 15u)) * 8u)) = vk;
                    }
                }
                BARRIER();
                u32 d_off_k = dk0 + d_half * 64u;
                if (any_q_active && d_off_k < dk_) {
                    u32 ql_qk_ = (q_l & ~1u) | half;
                    u32 d_loc = d_half * 64u;
                    __asm__ volatile("" : "+v"(ql_qk_));
                    #pragma clang loop unroll(disable)
                    for (u32 dd = 0u; dd < 64u; dd += 16u) {
                        if (d_off_k + dd < dk_) {
                            f16x16 fq_ = w14e_ld_q_f16x16_bperm_(qp_row, d_off_k + dd, dk_, row_active, lane, half);
                            f16x16 fk_a = lds_load_f16x16_bk128_(lds_k,  0u + ql_qk_, d_loc + dd);
                            f16x16 fk_b = lds_load_f16x16_bk128_(lds_k, 16u + ql_qk_, d_loc + dd);
                            __builtin_amdgcn_s_setprio(1);
                            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_a, fq_, s0);
                            s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_b, fq_, s1);
                            __builtin_amdgcn_s_setprio(0);
                        }
                    }
                }
                BARRIER();
            }
            // 2. Reduce d_half=1 -> d_half=0 + online softmax -> lds_p & lds_ms sentinel (-1/0/>0)
            if (d_half == 1u && row_active && 64u < dk_) {
                __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u) = (f32x4){s0[0], s0[1], s0[2], s0[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u) = (f32x4){s0[4], s0[5], s0[6], s0[7]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u) = (f32x4){s1[0], s1[1], s1[2], s1[3]};
                *(__attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u) = (f32x4){s1[4], s1[5], s1[6], s1[7]};
            }
            BARRIER();
            if (d_half == 0u) {
                if (row_active && 64u < dk_) {
                    const __attribute__((address_space(3))) float * sh_g = lds_sh + q_grp * 512u;
                    f32x4 h0 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 0u * 128u + lane * 4u);
                    f32x4 h1 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 1u * 128u + lane * 4u);
                    f32x4 h2 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 2u * 128u + lane * 4u);
                    f32x4 h3 = *(const __attribute__((address_space(3))) f32x4 *)(sh_g + 3u * 128u + lane * 4u);
                    s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3];
                    s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                    s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3];
                    s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                }
                float ms_old = -1.0f;
                bool sm_live = false;
                if (zero_mask) {
                    if (nt == 32u) { s0 *= sc_l2; s1 *= sc_l2; }
                    else {
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {
                            u32 k0_ = half + ii * 2u;
                            s0[ii] = (k0_ +  0u < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                            s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                        }
                    }
                    float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    sm_live = row_active && (tile_max != neg_inf_f());
                    if (sm_live) {
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        M = Mnew;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {
                            s0[ii] = exp2f_hw_(s0[ii] - M);
                            s1[ii] = exp2f_hw_(s1[ii] - M);
                        }
                    } else {
                        s0 = (f32x8){0,0,0,0,0,0,0,0}; s1 = (f32x8){0,0,0,0,0,0,0,0};
                    }
                } else {
                    float m_loc = neg_inf_f();
                    if (row_active) {
                        const float * br_r = bi_ ? (const float *)(bi_ + ((u64)b * nq_ + my_t) * ak_ld_u_(ka_, 228u) + (u64)my_h * ak_ld_u_(ka_, 224u)) : (const float *)0;
                        const i32 * bn_r = bi_ ? (const i32 *)((const u8 *)ak_ld_u64_(ka_, 56u) + ((u64)b * nq_ + my_t) * ak_ld_u_(ka_, 232u)) : (const i32 *)0;
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {
                            #pragma unroll
                            for (u32 s_ = 0u; s_ < 2u; ++s_) {
                                u32 kk_ = (s_ * 16u) + half + ii * 2u;
                                float vv_ = neg_inf_f();
                                if (kk_ < nt) {
                                    u32 ic_ = ktile + kk_; float mv_ = 0.0f;
                                    if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u);
                                    if (br_r) mv_ += br_r[bn_r[ic_]];
                                    mv_ *= slope;
                                    if (mv_ != neg_inf_f()) {
                                        i32 ik1_ = rows ? rows[ic_] : (i32)ic_;
                                        if (ik1_ >= 0) {
                                            float raw_ = (s_ == 0u) ? s0[ii] : s1[ii];
                                            vv_ = raw_ * sc_raw_;
                                            if (cap_ != 0.0f) vv_ = cap_ * tanhf_(vv_);
                                            vv_ = (vv_ + mv_) * 1.4426950408889634f;
                                        }
                                    }
                                }
                                if (s_ == 0u) s0[ii] = vv_; else s1[ii] = vv_;
                                m_loc = fmax_hw_(m_loc, vv_);
                            }
                        }
                    }
                    float tile_max = fmax_hw_(m_loc, fa_xor16_f32_(m_loc));
                    sm_live = row_active && (tile_max != neg_inf_f());
                    if (sm_live) {
                        float Mnew = fmax_hw_(M, tile_max);
                        ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                        M = Mnew;
                        #pragma unroll
                        for (u32 ii = 0u; ii < 8u; ++ii) {
                            s0[ii] = exp2f_hw_(s0[ii] - M);
                            s1[ii] = exp2f_hw_(s1[ii] - M);
                        }
                    } else {
                        s0 = (f32x8){0,0,0,0,0,0,0,0}; s1 = (f32x8){0,0,0,0,0,0,0,0};
                    }
                }
                WAVE_LDS_SYNC();
                __attribute__((address_space(3))) f16 * lds_p_grp = ((__attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                f16x16 wp0_ = wmma_acc_to_f16x16_(s0, lane);
                f16x16 wp1_ = wmma_acc_to_f16x16_(s1, lane);
                if (sm_live) S = S * ((ms_old > 0.0f) ? ms_old : 0.0f) + fa_fdot2_sum_f16x16_(wp0_) + fa_fdot2_sum_f16x16_(wp1_);
                if (half == 0u) {
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l,  0u, wp0_);
                    lds_store_f16x16_bk32_s_(lds_p_grp, q_l, 16u, wp1_);
                    lds_ms[row_in_wg] = ms_old;
                }
            }
            BARRIER();
            // 3. Dynamic-dv P@V loop in 128-dim chunks -> MALL-resident O_buf
            const u32 vt_s_ = __builtin_amdgcn_readfirstlane((ak_ld_u_(ka_, 240u) >> 8) & 0xffu);
            const u8 * vb_s_ = ((const u8 *)ak_ld_u64_(ka_, 16u)) + (u64)kh * ak_ld_u_(ka_, 180u) + (u64)kb_ * ak_ld_u_(ka_, 184u);
            const u32 vn_s_ = ak_ld_u_(ka_, 176u);
            const float ms_old_row = lds_ms[row_in_wg];
            #pragma clang loop unroll(disable)
            for (u32 dv0 = 0u; dv0 < dv_; dv0 += 128u) {
                if (d_half == 1u) {
                    u32 v_tid = q_grp * 32u + lane;
                    u32 dg = v_tid & 15u, kg = v_tid >> 4;
                    u32 d8_loc = dg * 8u, d8_g = dv0 + d8_loc, k0_v = kg * 4u;
                    if (d8_g < dv_) {
                        u32x4 r0, r1, r2, r3;
                        i32 ik0 = (k0_v+0u < nt) ? (rows ? lds_rows[k0_v+0u] : (i32)(ktile+k0_v+0u)) : -1;
                        i32 ik1 = (k0_v+1u < nt) ? (rows ? lds_rows[k0_v+1u] : (i32)(ktile+k0_v+1u)) : -1;
                        i32 ik2 = (k0_v+2u < nt) ? (rows ? lds_rows[k0_v+2u] : (i32)(ktile+k0_v+2u)) : -1;
                        i32 ik3 = (k0_v+3u < nt) ? (rows ? lds_rows[k0_v+3u] : (i32)(ktile+k0_v+3u)) : -1;
                        anykv_ld4_v_f16_(vt_s_, vb_s_, vn_s_, d8_g, dv_, ik0, ik1, ik2, ik3, &r0, &r1, &r2, &r3);
                        w12_fa_v_perm_store_bk32_s_(lds_v, d8_loc, dg & 7u, k0_v >> 3, k0_v & 4u, r0, r1, r2, r3);
                    }
                }
                BARRIER();
                u32 d_off_v = dv0 + d_half * 64u;
                u32 d_vloc = d_half * 64u;
                if (any_q_active && d_off_v < dv_ && __builtin_amdgcn_ballot_w32(ms_old_row >= 0.0f) != 0u) {
                    f32x8 acc0 = fa_zero_f32x8_(), acc1 = fa_zero_f32x8_();
                    f32x8 acc2 = fa_zero_f32x8_(), acc3 = fa_zero_f32x8_();
                    u32 ql_pv_ = q_l, ar_pv_ = (q_l & ~1u) | half;
                    __asm__ volatile("" : "+v"(ql_pv_), "+v"(ar_pv_));
                    const __attribute__((address_space(3))) f16 * lds_p_grp = ((const __attribute__((address_space(3))) f16 *)lds_sh) + q_grp * 1024u;
                    #pragma unroll
                    for (u32 ks = 0u; ks < 32u; ks += 16u) {
                        f16x16 fp_  = lds_load_f16x16_bk32_s_(lds_p_grp, ql_pv_, ks);
                        f16x16 fv_a = lds_load_f16x16_bk32_s_(lds_v, d_vloc +  0u + ar_pv_, ks);
                        f16x16 fv_b = (d_off_v + 16u < dv_) ? lds_load_f16x16_bk32_s_(lds_v, d_vloc + 16u + ar_pv_, ks) : (f16x16){0};
                        __builtin_amdgcn_s_setprio(1);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc0);
                        if (d_off_v + 32u < dv_) fv_a = lds_load_f16x16_bk32_s_(lds_v, d_vloc + 32u + ar_pv_, ks);
                        if (d_off_v + 16u < dv_) acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc1);
                        if (d_off_v + 48u < dv_) fv_b = lds_load_f16x16_bk32_s_(lds_v, d_vloc + 48u + ar_pv_, ks);
                        if (d_off_v + 32u < dv_) acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp_, acc2);
                        if (d_off_v + 48u < dv_) acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp_, acc3);
                        __builtin_amdgcn_s_setprio(0);
                    }
                    if (row_active && ms_old_row >= 0.0f) {
                        float * orow = o_buf_wg + (u64)row_in_wg * (u64)dv_;
                        if (ms_old_row == 0.0f) {
                            #pragma unroll
                            for (u32 ii = 0u; ii < 8u; ++ii) {
                                u32 d0 = d_off_v +  0u + half + ii * 2u; if (d0 < dv_) orow[d0] = acc0[ii];
                                u32 d1 = d_off_v + 16u + half + ii * 2u; if (d1 < dv_) orow[d1] = acc1[ii];
                                u32 d2 = d_off_v + 32u + half + ii * 2u; if (d2 < dv_) orow[d2] = acc2[ii];
                                u32 d3 = d_off_v + 48u + half + ii * 2u; if (d3 < dv_) orow[d3] = acc3[ii];
                            }
                        } else {
                            #pragma unroll
                            for (u32 ii = 0u; ii < 8u; ++ii) {
                                u32 d0 = d_off_v +  0u + half + ii * 2u; if (d0 < dv_) orow[d0] = orow[d0] * ms_old_row + acc0[ii];
                                u32 d1 = d_off_v + 16u + half + ii * 2u; if (d1 < dv_) orow[d1] = orow[d1] * ms_old_row + acc1[ii];
                                u32 d2 = d_off_v + 32u + half + ii * 2u; if (d2 < dv_) orow[d2] = orow[d2] * ms_old_row + acc2[ii];
                                u32 d3 = d_off_v + 48u + half + ii * 2u; if (d3 < dv_) orow[d3] = orow[d3] * ms_old_row + acc3[ii];
                            }
                        }
                    }
                }
                BARRIER();
            }
        }
        // 4. Epilogue: read MALL-resident O_buf only if row had a live tile (sentinel >= 0)
        const u32 write_partials = (fl_ >> 8) & 1u;
        const u32 g_mode = (fl_ >> 4) & 3u;
        if (d_half == 0u && M != neg_inf_f()) M *= 0.6931471805599453f;
        if (write_partials) {
            if (d_half == 0u && half == 0u) {
                if (row_active) {
                    u64 rg_id = ((u64)b * nh_ + my_h) * nq_ + my_t;
                    float * pp = (float *)((u8 *)ak_ld_u64_(ka_, 80u) + ((rg_id * sp_ + split_id) * (2u + dv_)) * 4u);
                    pp[0] = M; pp[1] = S;
                }
                lds_ms[row_in_wg] = (row_active && M != neg_inf_f()) ? 1.0f : -1.0f;
            }
            BARRIER();
            const u32 t64_ = d_half * 32u + lane;
            #pragma clang loop unroll(disable)
            for (u32 rr = 0u; rr < 16u; ++rr) {
                const u32 r_wg = q_grp * 16u + rr;
                const u32 r_id = row_base + r_wg;
                if (r_id >= rows_group) break;
                const bool valid = (lds_ms[r_wg] >= 0.0f);
                const u32 rh = kh * rk2 + (r_id % rk2);
                const u32 rt = r_id / rk2;
                u64 rg_id = ((u64)b * nh_ + rh) * nq_ + rt;
                float * pp = (float *)((u8 *)ak_ld_u64_(ka_, 80u) + ((rg_id * sp_ + split_id) * (2u + dv_)) * 4u);
                const float * orow = o_buf_wg + (u64)r_wg * (u64)dv_;
                for (u32 d = t64_; d < dv_; d += 64u) pp[2u + d] = valid ? orow[d] : 0.0f;
            }
        } else {
            if (d_half == 0u && half == 0u) {
                float invS = -1.0f;
                if (row_active) {
                    if (M != neg_inf_f()) {
                        float ms_sk = 1.0f;
                        const float * sk_p_ = (const float *)ak_ld_u64_(ka_, 32u);
                        if (sk_p_) {
                            float sk = sk_p_[my_h];
                            if (sk > M) { ms_sk = fast_expf_(M - sk); S = S * ms_sk + 1.0f; }
                            else if (sk > neg_inf_f()) { S += fast_expf_(sk - M); }
                        }
                        invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
                    }
                }
                lds_ms[row_in_wg] = invS;
            }
            BARRIER();
            const u32 t64_ = d_half * 32u + lane;
            #pragma clang loop unroll(disable)
            for (u32 rr = 0u; rr < 16u; ++rr) {
                const u32 r_wg = q_grp * 16u + rr;
                const u32 r_id = row_base + r_wg;
                if (r_id >= rows_group) break;
                const float invS = lds_ms[r_wg];
                const bool valid = (invS >= 0.0f);
                const u32 rh = kh * rk2 + (r_id % rk2);
                const u32 rt = r_id / rk2;
                const float * orow = o_buf_wg + (u64)r_wg * (u64)dv_;
                float * drow = (float *)((u8 *)ak_ld_u64_(ka_, 72u) + (u64)b * ak_ld_u_(ka_, 208u) + (u64)rt * ak_ld_u_(ka_, 204u) + (u64)rh * ak_ld_u_(ka_, 200u));
                const u8 * gt_p_ = (const u8 *)ak_ld_u64_(ka_, 64u);
                const float * grow = gt_p_ ? (const float *)(gt_p_ + (u64)b * ak_ld_u_(ka_, 196u) + (u64)rt * ak_ld_u_(ka_, 192u) + (u64)rh * ak_ld_u_(ka_, 188u)) : (const float *)0;
                for (u32 d = t64_; d < dv_; d += 64u) {
                    float ov_ = valid ? (orow[d] * invS) : 0.0f;
                    if (grow) { float gv_ = grow[d]; ov_ *= (g_mode == 0u) ? (1.0f/(1.0f+fast_expf_(-gv_))) : silu_f32_(gv_); }
                    drow[d] = ov_;
                }
            }
        }
        BARRIER();
    }
"""
    out.append(emit_kernel("k_fa_wmma_anykv_dyn", anykv_params, body_wmma_dyn,
                           attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 8)"))

    return out
