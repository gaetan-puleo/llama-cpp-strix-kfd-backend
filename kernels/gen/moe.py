"""gfx1151 KFD kernel family module: moe."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

def emit_mul_mat_id_kernels():
    out = []
    body_mmid = r"""
    u32 lane = LID_X() & 31u;
    u32 wid = LID_X() >> 5;
    u64 total = (u64) n * n_slots * n_tokens;
    u64 wave = (u64) WG_X() * 4u + wid;
    bool active = wave < total;
    u64 ni = 0;
    u32 slot = 0, token = 0;
    i32 expert = -1;
    float acc = 0.0f;
    if (active) {
        u64 t = wave;
        ni = t % n; t /= n;
        slot = (u32) (t % n_slots);
        token = (u32) (t / n_slots);
        expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
        if (expert >= 0) {
            const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
            u32 bslot = slot % b_ne1;
            const u8 * bcol = b + (u64) bslot * b_nb1 + (u64) token * b_nb2;
            u32 BLK, BLKB, BSH;
            flash_type_info_(atype, &BLK, &BLKB, &BSH);
            u32 nblocks = (k + BLK - 1u) / BLK;
            for (u32 bi = 0; bi < nblocks; ++bi) {
                const u8 * blkptr = arow + (u64) bi * BLKB;
                u32 kbase = bi * BLK;
                for (u32 e = 0; e < BLK; e += 32u) {
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {
                        float w = flash_dq_type_(atype, blkptr, j);
                        float bv = load_float_type(bcol, (u64) kk * be, btype);
                        acc += w * bv;
                    }
                }
            }
        }
    }
    float tot = warp_sum_(acc, lane);
    if (active && lane == 0u) {
        if (expert >= 0) {
            float sa = 1.0f;
            if (scale_as) {
                const u8 * sap = (const u8 *) scale_as;
                if (sa_mode == 1u) sa = *(const float *) sap;
                else if (sa_mode == 2u) sa = *(const float *) (sap + (u64) (u32) expert * sa_nb0);
                else sa = *(const float *) (sap + (u64) (u32) expert * sa_nb1 + (u64) ni * sa_nb0);
            }
            tot *= sa;
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, tot);
        } else {
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, 0.0f);
        }
    }
"""
    out.append(emit_kernel("k_mm_id_generic",
                           ["const u8 * as", "const u8 * b", "u8 * c",
                            "const i32 * ids", "const float * scale_as", "const float * scale_b",
                            "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                            "u32 btype", "u32 dtype", "u32 sa_mode", "u32 sb_mode", "u32 be",
                            "u64 ids_nb0", "u64 ids_nb1",
                            "u64 a_nb1", "u64 a_nb2",
                            "u64 b_nb1", "u64 b_nb2",
                            "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                            "u64 sa_nb0", "u64 sa_nb1",
                            "u32 atype"], body_mmid))
    # k_mm_id_fast_{q8_0,q4_0,f32,f16bf16} removed (-4; routed to k_moe_down_wsum_m1_{q8_0,rare} / k_mm_id_generic)
    return out
    # (legacy fast specs retained below unreachable for reference)
    moe_specs = {
        "q8_0": (32, 34, r"""
        const u32 bi_l = lane >> 2;
        const u32 g = lane & 3u;
        const u32 nblocks = k >> 5;
        u32 b0 = bi_l;
        for (; b0 + 8u < nblocks; b0 += 16u) {
            const u8 * p0 = arow + (u64) b0 * 34u;
            const u8 * p1 = arow + (u64)(b0 + 8u) * 34u;
            u16 d0 = *(const u16_u *)p0, d1 = *(const u16_u *)p1;
            u32 q0a = *(const u32_u *)(p0 + 2u + g*8u), q0b = *(const u32_u *)(p0 + 6u + g*8u);
            u32 q1a = *(const u32_u *)(p1 + 2u + g*8u), q1b = *(const u32_u *)(p1 + 6u + g*8u);
            f32x4 v0a = *(const f32x4 *)(bf + b0 * 32u + g*8u), v0b = *(const f32x4 *)(bf + b0 * 32u + g*8u + 4u);
            f32x4 v1a = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u), v1b = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u + 4u);
            acc += fp16_to_f32(d0) * (
                (float)(i8)(q0a&0xffu)*v0a[0] + (float)(i8)((q0a>>8)&0xffu)*v0a[1]
              + (float)(i8)((q0a>>16)&0xffu)*v0a[2] + (float)(i8)(q0a>>24)*v0a[3]
              + (float)(i8)(q0b&0xffu)*v0b[0] + (float)(i8)((q0b>>8)&0xffu)*v0b[1]
              + (float)(i8)((q0b>>16)&0xffu)*v0b[2] + (float)(i8)(q0b>>24)*v0b[3]);
            acc += fp16_to_f32(d1) * (
                (float)(i8)(q1a&0xffu)*v1a[0] + (float)(i8)((q1a>>8)&0xffu)*v1a[1]
              + (float)(i8)((q1a>>16)&0xffu)*v1a[2] + (float)(i8)(q1a>>24)*v1a[3]
              + (float)(i8)(q1b&0xffu)*v1b[0] + (float)(i8)((q1b>>8)&0xffu)*v1b[1]
              + (float)(i8)((q1b>>16)&0xffu)*v1b[2] + (float)(i8)(q1b>>24)*v1b[3]);
        }
        for (; b0 < nblocks; b0 += 8u) {
            const u8 * p0 = arow + (u64) b0 * 34u;
            u16 d0 = *(const u16_u *)p0;
            u32 q0a = *(const u32_u *)(p0 + 2u + g*8u), q0b = *(const u32_u *)(p0 + 6u + g*8u);
            f32x4 v0a = *(const f32x4 *)(bf + b0 * 32u + g*8u), v0b = *(const f32x4 *)(bf + b0 * 32u + g*8u + 4u);
            acc += fp16_to_f32(d0) * (
                (float)(i8)(q0a&0xffu)*v0a[0] + (float)(i8)((q0a>>8)&0xffu)*v0a[1]
              + (float)(i8)((q0a>>16)&0xffu)*v0a[2] + (float)(i8)(q0a>>24)*v0a[3]
              + (float)(i8)(q0b&0xffu)*v0b[0] + (float)(i8)((q0b>>8)&0xffu)*v0b[1]
              + (float)(i8)((q0b>>16)&0xffu)*v0b[2] + (float)(i8)(q0b>>24)*v0b[3]);
        }"""),
        "bf16": (32, 64, r"""
        const u32x4 * av = (const u32x4 *) arow;
        const f32x4 * bv = (const f32x4 *) bf;
        const u32 nsteps = k >> 8;
        u32 s = 0u;
        for (; s + 1u < nsteps; s += 2u) {
            u32 i0 = s * 32u + lane, i1 = (s + 1u) * 32u + lane;
            u32x4 w0 = av[i0], w1 = av[i1];
            f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u + 1u];
            f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u + 1u];
            acc += bf16_to_f32((u16)w0[0])*b0a[0] + bf16_to_f32((u16)(w0[0]>>16))*b0a[1]
                 + bf16_to_f32((u16)w0[1])*b0a[2] + bf16_to_f32((u16)(w0[1]>>16))*b0a[3]
                 + bf16_to_f32((u16)w0[2])*b0b[0] + bf16_to_f32((u16)(w0[2]>>16))*b0b[1]
                 + bf16_to_f32((u16)w0[3])*b0b[2] + bf16_to_f32((u16)(w0[3]>>16))*b0b[3];
            acc += bf16_to_f32((u16)w1[0])*b1a[0] + bf16_to_f32((u16)(w1[0]>>16))*b1a[1]
                 + bf16_to_f32((u16)w1[1])*b1a[2] + bf16_to_f32((u16)(w1[1]>>16))*b1a[3]
                 + bf16_to_f32((u16)w1[2])*b1b[0] + bf16_to_f32((u16)(w1[2]>>16))*b1b[1]
                 + bf16_to_f32((u16)w1[3])*b1b[2] + bf16_to_f32((u16)(w1[3]>>16))*b1b[3];
        }
        for (; s < nsteps; ++s) {
            u32 i0 = s * 32u + lane;
            u32x4 w0 = av[i0];
            f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
            acc += bf16_to_f32((u16)w0[0])*ba[0] + bf16_to_f32((u16)(w0[0]>>16))*ba[1]
                 + bf16_to_f32((u16)w0[1])*ba[2] + bf16_to_f32((u16)(w0[1]>>16))*ba[3]
                 + bf16_to_f32((u16)w0[2])*bb[0] + bf16_to_f32((u16)(w0[2]>>16))*bb[1]
                 + bf16_to_f32((u16)w0[3])*bb[2] + bf16_to_f32((u16)(w0[3]>>16))*bb[3];
        }"""),
        "f16": (32, 64, r"""
        const u32x4 * av = (const u32x4 *) arow;
        const f32x4 * bv = (const f32x4 *) bf;
        const u32 nsteps = k >> 8;
        for (u32 s = 0u; s < nsteps; ++s) {
            u32 i0 = s * 32u + lane;
            u32x4 w0 = av[i0];
            f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
            acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
                 + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
                 + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
                 + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
        }"""),
    }
    for tname, (blk, nbytes, loop_inner) in moe_specs.items():
        body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 ni, slot, token;
    if (total <= 0xffffffffull) {{
        u32 t = (u32) wave;
        ni = t % n; t /= n;
        slot = t % n_slots;
        token = t / n_slots;
    }} else {{
        u64 t = wave;
        ni = (u32)(t % n); t /= n;
        slot = (u32)(t % n_slots);
        token = (u32)(t / n_slots);
    }}
    i32 expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
    float acc = 0.0f;
    if (expert >= 0) {{
        const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
        u32 bslot = slot % b_ne1;
        const float * bf = (const float *) (b + (u64) bslot * b_nb1 + (u64) token * b_nb2);
{loop_inner}
    }}
    float tot = warp_sum_(acc, lane);
    if (lane == 0u) {{
        u64 coff = (u64) ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
        *(float *) (c + coff) = (expert >= 0) ? tot : 0.0f;
    }}
"""
        if tname == "bf16":
            body_fp = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 ni, slot, token;
    if (total <= 0xffffffffull) {{
        u32 t = (u32) wave;
        ni = t % n; t /= n;
        slot = t % n_slots;
        token = t / n_slots;
    }} else {{
        u64 t = wave;
        ni = (u32)(t % n); t /= n;
        slot = (u32)(t % n_slots);
        token = (u32)(t / n_slots);
    }}
    i32 expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
    float acc = 0.0f;
    if (expert >= 0) {{
        const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
        u32 bslot = slot % b_ne1;
        const float * bf = (const float *) (b + (u64) bslot * b_nb1 + (u64) token * b_nb2);
        const u32x4 * av = (const u32x4 *) arow;
        const f32x4 * bv = (const f32x4 *) bf;
        const u32 nsteps = k >> 8;
        if (is_bf16) {{
            for (u32 s = 0u; s < nsteps; ++s) {{
                u32 i0 = s * 32u + lane;
                u32x4 w0 = av[i0];
                f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
                acc += bf16_to_f32((u16)w0[0])*ba[0] + bf16_to_f32((u16)(w0[0]>>16))*ba[1]
                     + bf16_to_f32((u16)w0[1])*ba[2] + bf16_to_f32((u16)(w0[1]>>16))*ba[3]
                     + bf16_to_f32((u16)w0[2])*bb[0] + bf16_to_f32((u16)(w0[2]>>16))*bb[1]
                     + bf16_to_f32((u16)w0[3])*bb[2] + bf16_to_f32((u16)(w0[3]>>16))*bb[3];
            }}
        }} else {{
            for (u32 s = 0u; s < nsteps; ++s) {{
                u32 i0 = s * 32u + lane;
                u32x4 w0 = av[i0];
                f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
                acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
                     + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
                     + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
                     + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
            }}
        }}
    }}
    float tot = warp_sum_(acc, lane);
    if (lane == 0u) {{
        u64 coff = (u64) ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
        *(float *) (c + coff) = (expert >= 0) ? tot : 0.0f;
    }}
"""
            out.append(emit_kernel("k_mm_id_fast_f16bf16",
                               ["const u8 * as", "const u8 * b", "u8 * c", "const i32 * ids",
                                "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                                "u64 ids_nb0", "u64 ids_nb1",
                                "u64 a_nb1", "u64 a_nb2",
                                "u64 b_nb1", "u64 b_nb2",
                                "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u32 is_bf16"], body_fp))
    mmid2_params = ["const u8 * as", "const u8 * b", "u8 * c", "const i32 * ids",
                    "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                    "u64 ids_nb0", "u64 ids_nb1", "u64 a_nb1", "u64 a_nb2",
                    "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"]
    # Legacy k_mm_id_fast2_q8_0 removed (-1; superseded by Wave 14 k_moe_down_wsum_m1_q8_0)
    mmid_sw_params = ["const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c", "const i32 * ids",
                      "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                      "u64 ids_nb0", "u64 ids_nb1", "u64 ag_nb1", "u64 ag_nb2",
                      "u64 au_nb1", "u64 au_nb2", "u64 b_nb1", "u64 b_nb2",
                      "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"]
    # 8-lane/row MoE Q8_0 decode (4 rows/wave32 = 16 rows/WG): LOW-VGPR (<=64!) 4x u32x4_u in flight for k==512!
    # k_mm_id_fast{8,16}_q8_0 unified into k_mm_id_fast2_q8_0
    # k_mm_id_down_wsum_r2_q8_0 unified into branchless k_mm_id_down_wsum_r2_q8_0_slc

    # Fused MoE Gate+Up+SwiGLU Q8_0 decode: 2 lanes/block u32x4_u, 4x u32x4_u in flight (221+ GB/s!)
    # K-quant Fused MoE Gate+Up+SwiGLU & Down+WeightedSum (Q4_K, Q5_K, Q6_K)
    # 8 lanes/superblock global_load_b128 (u32x4_u) + r2 (2 rows/warp, 16 lanes/row for k=512)!
    mmid_ws_params = ["const u8 * as", "const u8 * b", "const float * probs", "u8 * c", "const i32 * ids",
                      "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
                      "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0"]
    mmid_ws_sel_params = mmid_ws_params + ["const u64 * hot_mask"]
    mmid_sw_sel_params = mmid_sw_params + ["const u64 * hot_mask"]

    k8l_specs = {
        "q4_k": (144, r"""
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 16u + chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
""", r"""
        const u8 * p0 = arow + (u64)i0 * 144u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        u32 sc0_, m0_, sc1_, m1_;
        if (chunk < 2u) {
            sc0_ = (h0[1] >> sc_sh) & 63u; sc1_ = (h0[1] >> (sc_sh + 8u)) & 63u;
            m0_  = (h0[2] >> sc_sh) & 63u; m1_  = (h0[2] >> (sc_sh + 8u)) & 63u;
        } else {
            u32 bh_ = h0[3] >> sc_sh, bs_ = h0[1] >> sc_sh, bm_ = h0[2] >> sc_sh;
            sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
            m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
            sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
            m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
        }
        float d_ = fp16_to_f32((u16)h0[0]);
        float dm_ = fp16_to_f32((u16)(h0[0] >> 16));
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u);
            u32 qw_ = q0[w_];
            slo_ += dot4_u8_f32x4_(qw_ & 0x0f0f0f0fu, bl_);
            shi_ += dot4_u8_f32x4_((qw_ >> 4) & 0x0f0f0f0fu, bh_);
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        acc += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
             - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
""", r"""
        const u8 * pg = ag_row + (u64)i0 * 144u;
        const u8 * pu = au_row + (u64)i0 * 144u;
        u32x4 hg = *(const u32x4_u *)pg;
        u32x4 qg = *(const u32x4_u *)(pg + q_off);
        u32x4 hu = *(const u32x4_u *)pu;
        u32x4 qu = *(const u32x4_u *)(pu + q_off);
        float slog = 0.0f, shig = 0.0f, slou = 0.0f, shiu = 0.0f, blos = 0.0f, bhis = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u);
            u32 qwg = qg[w_], qwu = qu[w_];
            slog += dot4_u8_f32x4_(qwg & 0x0f0f0f0fu, bl_);
            shig += dot4_u8_f32x4_((qwg >> 4) & 0x0f0f0f0fu, bh_);
            slou += dot4_u8_f32x4_(qwu & 0x0f0f0f0fu, bl_);
            shiu += dot4_u8_f32x4_((qwu >> 4) & 0x0f0f0f0fu, bh_);
            blos += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhis += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        {
            u32 sc0_, m0_, sc1_, m1_;
            if (chunk < 2u) {
                sc0_ = (hg[1] >> sc_sh) & 63u; sc1_ = (hg[1] >> (sc_sh + 8u)) & 63u;
                m0_  = (hg[2] >> sc_sh) & 63u; m1_  = (hg[2] >> (sc_sh + 8u)) & 63u;
            } else {
                u32 bh_ = hg[3] >> sc_sh, bs_ = hg[1] >> sc_sh, bm_ = hg[2] >> sc_sh;
                sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
                m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
                sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
                m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
            }
            g0 += fp16_to_f32((u16)hg[0]) * ((float)sc0_ * slog + (float)sc1_ * shig)
                - fp16_to_f32((u16)(hg[0] >> 16)) * ((float)m0_ * blos + (float)m1_ * bhis);
        }
        {
            u32 sc0_, m0_, sc1_, m1_;
            if (chunk < 2u) {
                sc0_ = (hu[1] >> sc_sh) & 63u; sc1_ = (hu[1] >> (sc_sh + 8u)) & 63u;
                m0_  = (hu[2] >> sc_sh) & 63u; m1_  = (hu[2] >> (sc_sh + 8u)) & 63u;
            } else {
                u32 bh_ = hu[3] >> sc_sh, bs_ = hu[1] >> sc_sh, bm_ = hu[2] >> sc_sh;
                sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
                m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
                sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
                m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
            }
            u0 += fp16_to_f32((u16)hu[0]) * ((float)sc0_ * slou + (float)sc1_ * shiu)
                - fp16_to_f32((u16)(hu[0] >> 16)) * ((float)m0_ * blos + (float)m1_ * bhis);
        }
"""),
        "q5_k": (176, r"""
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sh1 = 2u * chunk;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 48u + chunk * 32u + half * 16u;
    const u32 qh_off = 16u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
""", r"""
        const u8 * p0 = arow + (u64)i0 * 176u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        u32x4 u0_ = *(const u32x4_u *)(p0 + qh_off);
        u32 sc0_, m0_, sc1_, m1_;
        if (chunk < 2u) {
            sc0_ = (h0[1] >> sc_sh) & 63u; sc1_ = (h0[1] >> (sc_sh + 8u)) & 63u;
            m0_  = (h0[2] >> sc_sh) & 63u; m1_  = (h0[2] >> (sc_sh + 8u)) & 63u;
        } else {
            u32 bh_ = h0[3] >> sc_sh, bs_ = h0[1] >> sc_sh, bm_ = h0[2] >> sc_sh;
            sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
            m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
            sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
            m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
        }
        float d_ = fp16_to_f32((u16)h0[0]);
        float dm_ = fp16_to_f32((u16)(h0[0] >> 16));
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u);
            u32 qw_ = q0[w_], hw_ = u0_[w_];
            u32 qlo_ = (qw_ & 0x0f0f0f0fu) | (((hw_ >> sh1) & 0x01010101u) << 4);
            u32 qhi_ = ((qw_ >> 4) & 0x0f0f0f0fu) | (((hw_ >> (sh1 + 1u)) & 0x01010101u) << 4);
            slo_ += dot4_u8_f32x4_(qlo_, bl_);
            shi_ += dot4_u8_f32x4_(qhi_, bh_);
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        acc += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
             - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
""", r"""
        const u8 * pg = ag_row + (u64)i0 * 176u;
        const u8 * pu = au_row + (u64)i0 * 176u;
        u32x4 hg = *(const u32x4_u *)pg;
        u32x4 qg = *(const u32x4_u *)(pg + q_off);
        u32x4 ug = *(const u32x4_u *)(pg + qh_off);
        u32x4 hu = *(const u32x4_u *)pu;
        u32x4 qu = *(const u32x4_u *)(pu + q_off);
        u32x4 uu = *(const u32x4_u *)(pu + qh_off);
        float slog = 0.0f, shig = 0.0f, slou = 0.0f, shiu = 0.0f, blos = 0.0f, bhis = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u);
            u32 qwg = qg[w_], hwg_ = ug[w_];
            u32 qwu = qu[w_], hwu_ = uu[w_];
            slog += dot4_u8_f32x4_((qwg & 0x0f0f0f0fu) | (((hwg_ >> sh1) & 0x01010101u) << 4), bl_);
            shig += dot4_u8_f32x4_(((qwg >> 4) & 0x0f0f0f0fu) | (((hwg_ >> (sh1 + 1u)) & 0x01010101u) << 4), bh_);
            slou += dot4_u8_f32x4_((qwu & 0x0f0f0f0fu) | (((hwu_ >> sh1) & 0x01010101u) << 4), bl_);
            shiu += dot4_u8_f32x4_(((qwu >> 4) & 0x0f0f0f0fu) | (((hwu_ >> (sh1 + 1u)) & 0x01010101u) << 4), bh_);
            blos += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhis += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        {
            u32 sc0_, m0_, sc1_, m1_;
            if (chunk < 2u) {
                sc0_ = (hg[1] >> sc_sh) & 63u; sc1_ = (hg[1] >> (sc_sh + 8u)) & 63u;
                m0_  = (hg[2] >> sc_sh) & 63u; m1_  = (hg[2] >> (sc_sh + 8u)) & 63u;
            } else {
                u32 bh_ = hg[3] >> sc_sh, bs_ = hg[1] >> sc_sh, bm_ = hg[2] >> sc_sh;
                sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
                m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
                sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
                m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
            }
            g0 += fp16_to_f32((u16)hg[0]) * ((float)sc0_ * slog + (float)sc1_ * shig)
                - fp16_to_f32((u16)(hg[0] >> 16)) * ((float)m0_ * blos + (float)m1_ * bhis);
        }
        {
            u32 sc0_, m0_, sc1_, m1_;
            if (chunk < 2u) {
                sc0_ = (hu[1] >> sc_sh) & 63u; sc1_ = (hu[1] >> (sc_sh + 8u)) & 63u;
                m0_  = (hu[2] >> sc_sh) & 63u; m1_  = (hu[2] >> (sc_sh + 8u)) & 63u;
            } else {
                u32 bh_ = hu[3] >> sc_sh, bs_ = hu[1] >> sc_sh, bm_ = hu[2] >> sc_sh;
                sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);
                m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);
                sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);
                m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);
            }
            u0 += fp16_to_f32((u16)hu[0]) * ((float)sc0_ * slou + (float)sc1_ * shiu)
                - fp16_to_f32((u16)(hu[0] >> 16)) * ((float)m0_ * blos + (float)m1_ * bhis);
        }
"""),
        "q6_k": (210, r"""
    const u32 b_lane = lane & ~7u;
    const u32 qh_src = lane & ~2u;
    const u32 h = g >> 2;
    const u32 grp = (g >> 1) & 1u;
    const u32 is = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = 128u + h * 32u + is * 16u;
    const u32 sc_sh = (is + grp * 2u) * 8u;
    const u32 qh_sh = grp * 2u;
    const u32 b_off = h * 128u + grp * 32u + is * 16u;
""", r"""
        const u8 * p0 = arow + (u64)i0 * 210u;
        u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off);
        u32x4 qh_raw = (grp == 0u) ? *(const u32x4_u *)(p0 + qh_off) : (u32x4){0u,0u,0u,0u};
        u32 scw = (g < 4u) ? *(const u32_u *)(p0 + 192u + g * 4u) : 0u;
        u32 dw  = (g == 0u) ? (u32)(*(const u16_u *)(p0 + 208u)) : 0u;
        u32x4 qh0 = { shfl_u32_(qh_raw[0], qh_src), shfl_u32_(qh_raw[1], qh_src), shfl_u32_(qh_raw[2], qh_src), shfl_u32_(qh_raw[3], qh_src) };
        u32 sc0a = shfl_u32_(scw, b_lane + h * 2u);
        u32 sc0b = shfl_u32_(scw, b_lane + h * 2u + 1u);
        u16 d0   = (u16)shfl_u32_(dw, b_lane);
        float d_ = fp16_to_f32(d0);
        float sc0f_ = (float)(i8)(sc0a >> sc_sh);
        float sc1f_ = (float)(i8)(sc0b >> sc_sh);
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 64u + w_ * 4u);
            u32 qs_ = qh0[w_] >> qh_sh;
            u32 qw_ = ql0[w_];
            u32 qlo_ = (qw_ & 0x0f0f0f0fu) | ((qs_ & 0x03030303u) << 4);
            u32 qhi_ = ((qw_ >> 4) & 0x0f0f0f0fu) | (qs_ & 0x30303030u);
            slo_ += dot4_u8_f32x4_(qlo_, bl_);
            shi_ += dot4_u8_f32x4_(qhi_, bh_);
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        acc += d_ * (sc0f_ * (slo_ - 32.0f * blo_s_) + sc1f_ * (shi_ - 32.0f * bhi_s_));
""", r"""
        const u8 * pg = ag_row + (u64)i0 * 210u;
        const u8 * pu = au_row + (u64)i0 * 210u;
        u32x4 qlg = *(const u32x4_u *)(pg + ql_off);
        u32x4 qhgr = (grp == 0u) ? *(const u32x4_u *)(pg + qh_off) : (u32x4){0u,0u,0u,0u};
        u32 scgw = (g < 4u) ? *(const u32_u *)(pg + 192u + g * 4u) : 0u;
        u32 dgw  = (g == 0u) ? (u32)(*(const u16_u *)(pg + 208u)) : 0u;
        u32x4 qlu = *(const u32x4_u *)(pu + ql_off);
        u32x4 qhur = (grp == 0u) ? *(const u32x4_u *)(pu + qh_off) : (u32x4){0u,0u,0u,0u};
        u32 scuw = (g < 4u) ? *(const u32_u *)(pu + 192u + g * 4u) : 0u;
        u32 duw  = (g == 0u) ? (u32)(*(const u16_u *)(pu + 208u)) : 0u;
        u32x4 qhg = { shfl_u32_(qhgr[0], qh_src), shfl_u32_(qhgr[1], qh_src), shfl_u32_(qhgr[2], qh_src), shfl_u32_(qhgr[3], qh_src) };
        u32x4 qhu = { shfl_u32_(qhur[0], qh_src), shfl_u32_(qhur[1], qh_src), shfl_u32_(qhur[2], qh_src), shfl_u32_(qhur[3], qh_src) };
        float slog = 0.0f, shig = 0.0f, slou = 0.0f, shiu = 0.0f, blos = 0.0f, bhis = 0.0f;
        const float * bbase_ = bf + i0 * 256u + b_off;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 64u + w_ * 4u);
            u32 qsg = qhg[w_] >> qh_sh, qwg = qlg[w_];
            u32 qsu = qhu[w_] >> qh_sh, qwu = qlu[w_];
            slog += dot4_u8_f32x4_((qwg & 0x0f0f0f0fu) | ((qsg & 0x03030303u) << 4), bl_);
            shig += dot4_u8_f32x4_(((qwg >> 4) & 0x0f0f0f0fu) | (qsg & 0x30303030u), bh_);
            slou += dot4_u8_f32x4_((qwu & 0x0f0f0f0fu) | ((qsu & 0x03030303u) << 4), bl_);
            shiu += dot4_u8_f32x4_(((qwu >> 4) & 0x0f0f0f0fu) | (qsu & 0x30303030u), bh_);
            blos += bl_[0] + bl_[1] + bl_[2] + bl_[3];
            bhis += bh_[0] + bh_[1] + bh_[2] + bh_[3];
        }
        g0 += fp16_to_f32((u16)shfl_u32_(dgw, b_lane)) * ((float)(i8)(shfl_u32_(scgw, b_lane + h * 2u) >> sc_sh) * (slog - 32.0f * blos) + (float)(i8)(shfl_u32_(scgw, b_lane + h * 2u + 1u) >> sc_sh) * (shig - 32.0f * bhis));
        u0 += fp16_to_f32((u16)shfl_u32_(duw, b_lane)) * ((float)(i8)(shfl_u32_(scuw, b_lane + h * 2u) >> sc_sh) * (slou - 32.0f * blos) + (float)(i8)(shfl_u32_(scuw, b_lane + h * 2u + 1u) >> sc_sh) * (shiu - 32.0f * bhis));
"""),
    }

    for kt in ("q4_k", "q5_k", "q6_k"):
        _, k_setup, k_single, k_dual = k8l_specs[kt]
        k_single_nt = _nt_weight_loads(k_single)
        k_dual_nt   = _nt_weight_loads(k_dual)

        # 2) Ultra-fast r2 k_mm_id_down_wsum_r2_{kt} for k == 512 (2 superblocks = 16 lanes/row, 2 rows/warp, bx=64 -> gx=512!)
        ws_r2_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u) < n;
    const u32 row_half = lane >> 4;
    const u32 sub_lane = lane & 15u;
    const u32 i0 = sub_lane >> 3;
    const u32 g  = sub_lane & 7u;
    const u32 ni = (row_half && has1) ? (ni0 + 1u) : ni0;
    const u8 * a_row_base = as + (u64)ni * a_nb1;
{k_setup}
    float total = 0.0f;
    for (u32 sl = 0u; sl < n_slots; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        const u8 * arow = a_row_base + (u64)(u32)expert * a_nb2;
        const float * bf = (const float *)(b + (u64)(sl % b_ne1) * b_nb1);
        float acc = 0.0f;
{k_single}
        total += probs[sl] * acc;
    }}
    float res = warp_sum16_(total, lane);
    if (sub_lane == 0u && (row_half == 0u || has1)) {{
        *(float *)(c + (u64)(ni0 + row_half) * c_nb0) = res;
    }}
"""
        # k_mm_id_down_wsum_r2_{kt} unified into branchless k_mm_id_down_wsum_r2_{kt}_slc

        # 3) Selective-NT r2 k_mm_id_down_wsum_r2_{kt}_sel (Zipf hot_mask per-expert cached vs NT, bx=64 -> gx=512!)
        ws_r2_sel_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u) < n;
    const u32 row_half = lane >> 4;
    const u32 sub_lane = lane & 15u;
    const u32 i0 = sub_lane >> 3;
    const u32 g  = sub_lane & 7u;
    const u32 ni = (row_half && has1) ? (ni0 + 1u) : ni0;
    const u8 * a_row_base = as + (u64)ni * a_nb1;
{k_setup}
    float total = 0.0f;
    for (u32 sl = 0u; sl < n_slots; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        const bool is_hot = ((u32)expert < 256u) && (((hot_mask[(u32)expert >> 6] >> ((u32)expert & 63u)) & 1ULL) != 0ULL);
        const u8 * arow = a_row_base + (u64)(u32)expert * a_nb2;
        const float * bf = (const float *)(b + (u64)(sl % b_ne1) * b_nb1);
        float acc = 0.0f;
        if (is_hot) {{
{k_single}
        }} else {{
{k_single_nt}
        }}
        total += probs[sl] * acc;
    }}
    float res = warp_sum16_(total, lane);
    if (sub_lane == 0u && (row_half == 0u || has1)) {{
        *(float *)(c + (u64)(ni0 + row_half) * c_nb0) = res;
    }}
"""
        # k_mm_id_down_wsum_r2_{kt}_sel removed (always use branchless _slc)

        # 4) Ultra-fast Gate+Up+SwiGLU k_mm_id_swiglu_{kt} (and _nt via NT_DUP_KERNELS): 8 lanes/superblock, shared bf + uni_u32_!
        sw_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = uni_u32_((u32) wave);
    const u32 ni    = uni_u32_(t % n); t /= n;
    const u32 slot  = uni_u32_(t % n_slots);
    const u32 token = uni_u32_(t / n_slots);
    i32 expert = (i32)uni_u32_((u32)(*(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1)));
    float g0 = 0.0f, u0 = 0.0f;
    if (expert >= 0) {{
        const u32 sb = lane >> 3;
        const u32 g  = lane & 7u;
        const u32 nblocks = k >> 8;
{k_setup}
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u8 * ag_row = ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2;
        const u8 * au_row = au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2;
        for (u32 i0 = sb; i0 < nblocks; i0 += 4u) {{
{k_dual}
        }}
    }}
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) {{
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? ((sg / (1.0f + fast_expf_(-sg))) * su) : 0.0f;
    }}
"""
        # k_mm_id_swiglu_{kt} removed (superseded by universal k_moe_glu_m1_{kt})

        # 5) Selective-NT Gate+Up+SwiGLU k_mm_id_swiglu_{kt}_sel (wave-uniform is_hot check -> 0 divergence!)
        sw_sel_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = (u32) wave;
    const u32 ni = t % n; t /= n;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float g0 = 0.0f, u0 = 0.0f;
    if (expert >= 0) {{
        const bool is_hot = ((u32)expert < 256u) && (((hot_mask[(u32)expert >> 6] >> ((u32)expert & 63u)) & 1ULL) != 0ULL);
        const u32 sb = lane >> 3;
        const u32 g  = lane & 7u;
        const u32 nblocks = k >> 8;
{k_setup}
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u8 * ag_row = ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2;
        const u8 * au_row = au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2;
        if (is_hot) {{
            for (u32 i0 = sb; i0 < nblocks; i0 += 4u) {{
{k_dual}
            }}
        }} else {{
            for (u32 i0 = sb; i0 < nblocks; i0 += 4u) {{
{k_dual_nt}
            }}
        }}
    }}
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) {{
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? ((sg / (1.0f + fast_expf_(-sg))) * su) : 0.0f;
    }}
"""
        # k_mm_id_swiglu_{kt}_sel removed

    # k_moe_zipf_update removed

    # =========================================================================
    # Wave-6B Per-Expert Tile-Pipelined MoE Megakernels (k_mega_moe_*)
    # - Zero global barrier, zero spin-wait router epilogue, zero flat loads,
    #   zero buffer_gl1_inv/gl0_inv, zero VGPR spills, 100% PM4-replay-safe!
    # =========================================================================

    router_epilogue_glc = r"""
    // Last-arriving WG wave 0: exact 1-wave Softmax + TopK (+ Clamp/Renorm OR TopK-then-Softmax when clamp_min < 0)
    // Uses global_load ... glc to read directly from GL2 (ZERO buffer_gl1_inv!).
    const u32 base = lane * 8u;
    const bool pre_sm = (clamp_min >= 0.0f);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (base + 7u < n_exp && (((u64)logits) & 15u) == 0u) {
        f32x4 la, lb;
        ld_glc_f32x4_2_((const f32x4 *)(logits + base), (const f32x4 *)(logits + base + 4u), &la, &lb);
        v0 = la[0]; v1 = la[1]; v2 = la[2]; v3 = la[3];
        v4 = lb[0]; v5 = lb[1]; v6 = lb[2]; v7 = lb[3];
    } else {
        v0 = (base + 0u < n_exp) ? ld_glc_f32_(logits + base + 0u) : neg_inf_f();
        v1 = (base + 1u < n_exp) ? ld_glc_f32_(logits + base + 1u) : neg_inf_f();
        v2 = (base + 2u < n_exp) ? ld_glc_f32_(logits + base + 2u) : neg_inf_f();
        v3 = (base + 3u < n_exp) ? ld_glc_f32_(logits + base + 3u) : neg_inf_f();
        v4 = (base + 4u < n_exp) ? ld_glc_f32_(logits + base + 4u) : neg_inf_f();
        v5 = (base + 5u < n_exp) ? ld_glc_f32_(logits + base + 5u) : neg_inf_f();
        v6 = (base + 6u < n_exp) ? ld_glc_f32_(logits + base + 6u) : neg_inf_f();
        v7 = (base + 7u < n_exp) ? ld_glc_f32_(logits + base + 7u) : neg_inf_f();
    }
    if (pre_sm) {
        if (base + 0u < n_exp) v0 *= sm_scale;
        if (base + 1u < n_exp) v1 *= sm_scale;
        if (base + 2u < n_exp) v2 *= sm_scale;
        if (base + 3u < n_exp) v3 *= sm_scale;
        if (base + 4u < n_exp) v4 *= sm_scale;
        if (base + 5u < n_exp) v5 *= sm_scale;
        if (base + 6u < n_exp) v6 *= sm_scale;
        if (base + 7u < n_exp) v7 *= sm_scale;
        float m01 = v0 > v1 ? v0 : v1, m23 = v2 > v3 ? v2 : v3;
        float m45 = v4 > v5 ? v4 : v5, m67 = v6 > v7 ? v6 : v7;
        float lmax = (m01 > m23 ? m01 : m23);
        float rmax = (m45 > m67 ? m45 : m67);
        float gmax = warp_max_dpp_(lmax > rmax ? lmax : rmax);
        float e0 = (base + 0u < n_exp) ? fast_expf_(v0 - gmax) : 0.0f;
        float e1 = (base + 1u < n_exp) ? fast_expf_(v1 - gmax) : 0.0f;
        float e2 = (base + 2u < n_exp) ? fast_expf_(v2 - gmax) : 0.0f;
        float e3 = (base + 3u < n_exp) ? fast_expf_(v3 - gmax) : 0.0f;
        float e4 = (base + 4u < n_exp) ? fast_expf_(v4 - gmax) : 0.0f;
        float e5 = (base + 5u < n_exp) ? fast_expf_(v5 - gmax) : 0.0f;
        float e6 = (base + 6u < n_exp) ? fast_expf_(v6 - gmax) : 0.0f;
        float e7 = (base + 7u < n_exp) ? fast_expf_(v7 - gmax) : 0.0f;
        float gsum = warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 = (base + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
        v1 = (base + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
        v2 = (base + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
        v3 = (base + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
        v4 = (base + 4u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
        v5 = (base + 5u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
        v6 = (base + 6u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
        v7 = (base + 7u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();
    }

    float lm = v0; u32 li = base;
    if (v1 > lm) { lm = v1; li = base + 1u; }
    if (v2 > lm) { lm = v2; li = base + 2u; }
    if (v3 > lm) { lm = v3; li = base + 3u; }
    if (v4 > lm) { lm = v4; li = base + 4u; }
    if (v5 > lm) { lm = v5; li = base + 5u; }
    if (v6 > lm) { lm = v6; li = base + 6u; }
    if (v7 > lm) { lm = v7; li = base + 7u; }

    float out_v = 0.0f;
    u32   out_i = 0u;
    for (u32 t = 0u; t < k_top; ++t) {
        float gbv = w9a_warp_max_dpp_(lm);
        u32 mask = (u32)__builtin_amdgcn_ballot_w32(lm == gbv);
        u32 win_lane = mask ? (u32)__builtin_ctz(mask) : 0u;
        u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
        if (lane == t) { out_v = gbv; out_i = bi; }
        if (lane == win_lane) {
            u32 off = bi - base;
            if (off == 0u) v0 = neg_inf_f();
            else if (off == 1u) v1 = neg_inf_f();
            else if (off == 2u) v2 = neg_inf_f();
            else if (off == 3u) v3 = neg_inf_f();
            else if (off == 4u) v4 = neg_inf_f();
            else if (off == 5u) v5 = neg_inf_f();
            else if (off == 6u) v6 = neg_inf_f();
            else v7 = neg_inf_f();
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
    if (pre_sm) {
        float psum = warp_sum_dpp_(lane < k_top ? out_v : 0.0f);
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        if (lane < k_top) {
            idx_dst[lane] = (i32)out_i;
            probs_dst[lane] = out_v * inv;
        }
    } else {
        float sv = (lane < k_top) ? (out_v * sm_scale) : neg_inf_f();
        float km = warp_max_dpp_(sv);
        float ke = (lane < k_top) ? fast_expf_(sv - km) : 0.0f;
        float ks = warp_sum_dpp_(ke);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        if (lane < k_top) {
            idx_dst[lane] = (i32)out_i;
            probs_dst[lane] = ke * kinv;
        }
    }
    if (lane == 0u) {
        __atomic_store_n((__attribute__((address_space(1))) u32 *)sync, 0u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
"""

    router_params = [
        "const u8 * a", "const u8 * b", "const float * bias", "float * logits",
        "i32 * idx_dst", "float * probs_dst", "u32 * sync",
        "u32 n_exp", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max", "u64 a_nb1"
    ]

    # 1) Universal F32 MoE Router + TopK Megakernel (8-wave Split-K, gx=n_exp, bx=256)
    out.append(emit_kernel("k_mega_moe_router_sk8_f32", router_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    const f32x4 * av = (const f32x4 *)(a + (u64)row * a_nb1);
    const f32x4 * bv = (const f32x4 *)b;
    const u32 n4 = k >> 2;
    const u32 nsteps = n4 >> 5;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float acc = 0.0f;
    u32 s = wid;
    for (; s + 8u < nsteps; s += 16u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 8u;   if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        f32x4 v0 = av[i0], v1 = av[i1], bb0 = bv[i0], bb1 = bv[i1];
        acc += v0[0]*bb0[0] + v0[1]*bb0[1] + v0[2]*bb0[2] + v0[3]*bb0[3]
             + v1[0]*bb1[0] + v1[1]*bb1[1] + v1[2]*bb1[2] + v1[3]*bb1[3];
    }
    for (; s < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        f32x4 v0 = av[i0], bb0 = bv[i0];
        acc += v0[0]*bb0[0] + v0[1]*bb0[1] + v0[2]*bb0[2] + v0[3]*bb0[3];
    }
    if (wid == 0u) {
        const u32 tail = nsteps * 32u;
        if (tail + lane < n4) {
            f32x4 v0 = av[tail + lane], bb0 = bv[tail + lane];
            acc += v0[0]*bb0[0] + v0[1]*bb0[1] + v0[2]*bb0[2] + v0[3]*bb0[3];
        }
    }
    float ws = w9a_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (wid != 0u) return;
    u32 is_last = 0u;
    if (lane == 0u) {
        float rv = ((lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3]))
                 + ((lds_r[4] + lds_r[5]) + (lds_r[6] + lds_r[7]));
        logits[row] = bias ? (rv + bias[row]) : rv;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 old = __atomic_fetch_add((__attribute__((address_space(1))) u32 *)sync, 1u, __ATOMIC_RELEASE);
        is_last = (old == num_wgs - 1u) ? 1u : 0u;
    }
    if (!uni_u32_(is_last)) return;
""" + router_epilogue_glc, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 2) Lossless Bit-Exact BF16-in-F32 MoE Router + TopK Megakernel (4-wave Split-K, gx=n_exp, bx=128)
    out.append(emit_kernel("k_mega_moe_router_bf16", router_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    __attribute__((address_space(3))) static u32 lds_last;
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    const u32x4 * av = (const u32x4 *)(a + (u64)row * a_nb1);
    const f32x4 * bv = (const f32x4 *)b;
    const u32 n8 = k >> 3;
    const u32 nsteps = n8 >> 5;
    const u32 s_rot = (nsteps >= 4u) ? ((row * 3u) & 3u) : 0u;
    float acc = 0.0f;
    u32 s = wid;
    for (; s + 4u < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 4u;   if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 p0 = av[i0], p1 = av[i1];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        acc += bf16_to_f32((u16)(p0[0] & 0xffffu)) * b0a[0] + bf16_to_f32((u16)(p0[0] >> 16)) * b0a[1]
             + bf16_to_f32((u16)(p0[1] & 0xffffu)) * b0a[2] + bf16_to_f32((u16)(p0[1] >> 16)) * b0a[3]
             + bf16_to_f32((u16)(p0[2] & 0xffffu)) * b0b[0] + bf16_to_f32((u16)(p0[2] >> 16)) * b0b[1]
             + bf16_to_f32((u16)(p0[3] & 0xffffu)) * b0b[2] + bf16_to_f32((u16)(p0[3] >> 16)) * b0b[3]
             + bf16_to_f32((u16)(p1[0] & 0xffffu)) * b1a[0] + bf16_to_f32((u16)(p1[0] >> 16)) * b1a[1]
             + bf16_to_f32((u16)(p1[1] & 0xffffu)) * b1a[2] + bf16_to_f32((u16)(p1[1] >> 16)) * b1a[3]
             + bf16_to_f32((u16)(p1[2] & 0xffffu)) * b1b[0] + bf16_to_f32((u16)(p1[2] >> 16)) * b1b[1]
             + bf16_to_f32((u16)(p1[3] & 0xffffu)) * b1b[2] + bf16_to_f32((u16)(p1[3] >> 16)) * b1b[3];
    }
    for (; s < nsteps; s += 4u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 p0 = av[i0];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        acc += bf16_to_f32((u16)(p0[0] & 0xffffu)) * b0a[0] + bf16_to_f32((u16)(p0[0] >> 16)) * b0a[1]
             + bf16_to_f32((u16)(p0[1] & 0xffffu)) * b0a[2] + bf16_to_f32((u16)(p0[1] >> 16)) * b0a[3]
             + bf16_to_f32((u16)(p0[2] & 0xffffu)) * b0b[0] + bf16_to_f32((u16)(p0[2] >> 16)) * b0b[1]
             + bf16_to_f32((u16)(p0[3] & 0xffffu)) * b0b[2] + bf16_to_f32((u16)(p0[3] >> 16)) * b0b[3];
    }
    if (wid == 0u) {
        const u32 tail = nsteps * 32u;
        if (tail + lane < n8) {
            u32 i0 = tail + lane;
            u32x4 p0 = av[i0];
            f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
            acc += bf16_to_f32((u16)(p0[0] & 0xffffu)) * b0a[0] + bf16_to_f32((u16)(p0[0] >> 16)) * b0a[1]
                 + bf16_to_f32((u16)(p0[1] & 0xffffu)) * b0a[2] + bf16_to_f32((u16)(p0[1] >> 16)) * b0a[3]
                 + bf16_to_f32((u16)(p0[2] & 0xffffu)) * b0b[0] + bf16_to_f32((u16)(p0[2] >> 16)) * b0b[1]
                 + bf16_to_f32((u16)(p0[3] & 0xffffu)) * b0b[2] + bf16_to_f32((u16)(p0[3] >> 16)) * b0b[3];
        }
    }
    float ws = w9a_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float rv = (lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3]);
        logits[row] = bias ? (rv + bias[row]) : rv;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 old = __atomic_fetch_add((__attribute__((address_space(1))) u32 *)sync, 1u, __ATOMIC_RELEASE);
        lds_last = (old == num_wgs - 1u) ? 1u : 0u;
    }
    BARRIER();
    if (!lds_last || wid != 0u) return;
""" + router_epilogue_glc, attrs="amdgpu_flat_work_group_size(128, 128)"))

    # 3) Lossless Bit-Exact ZipBF16-3 MoE Router + TopK Megakernel (4-wave Split-K, gx=n_exp, bx=128 -> ~2.87x less DRAM than F32!)
    router_z3_params = [
        "const u8 * zbuf", "const u8 * b", "const float * bias", "float * logits",
        "i32 * idx_dst", "float * probs_dst", "u32 * sync",
        "u32 n_exp", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max",
        "u64 row_stride", "u64 esc_off_byte", "u64 esc_dat_byte"
    ]
    out.append(emit_kernel("k_mega_moe_router_zip3_bf16", router_z3_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    __attribute__((address_space(3))) static u32 lds_last;
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    const u32 pal_v = (lane < 8u) ? ((const u32 *) zbuf)[lane] : 0u;
    const u32 w_lo  = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi  = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh  = ((lane * 3u) & 3u) * 8u;
    const u8 * arow = zbuf + 256u + (u64) row * row_stride;
    const f32x4 * bv = (const f32x4 *) b;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    const u32 row_ebase = ((const u32 *)(zbuf + esc_off_byte))[row];
    const u16 * rel_off = (const u16 *)(zbuf + esc_off_byte + (u64) n_exp * 4u) + (u64) row * (u64)(nsteps + 1u);
    const u8  * esc_row = zbuf + esc_dat_byte + (u64) row_ebase;
    float acc = 0.0f;
    u32 s = wid;
    if (s < nsteps) {
        u32 s_c = s + s_rot; if (s_c >= nsteps) s_c -= nsteps;
        const u8 * t_cur = arow + (u64) s_c * 352u;
        u32   e0_c = (u32) rel_off[s_c];
        u32   ne_c = (u32) rel_off[s_c + 1u] - e0_c;
        u32x2 sm_c = *(const u32x2 *)(t_cur + sm_off);
        u32   ex_c = *(const u32   *)(t_cur + ex_off);
        u32   eb_c = (u32) esc_row[(lane < ne_c) ? (e0_c + lane) : e0_c];
        u32   s_next_i = s + 4u;
        u32   e0_n = 0u, ne_n = 0u, s_n = 0u;
        if (s_next_i < nsteps) {
            s_n = s_next_i + s_rot; if (s_n >= nsteps) s_n -= nsteps;
            e0_n = (u32) rel_off[s_n];
            ne_n = (u32) rel_off[s_n + 1u] - e0_n;
        }
        for (s = s_next_i; s < nsteps; s += 4u) {
            const u8 * t_nxt = arow + (u64) s_n * 352u;
            u32x2 sm_n = *(const u32x2 *)(t_nxt + sm_off);
            u32   ex_n = *(const u32   *)(t_nxt + ex_off);
            u32   eb_n = (u32) esc_row[(lane < ne_n) ? (e0_n + lane) : e0_n];
            u32   s_nn_i = s + 4u;
            u32   s_nn = 0u, e0_nn = 0u, ne_nn = 0u;
            if (s_nn_i < nsteps) {
                s_nn = s_nn_i + s_rot; if (s_nn >= nsteps) s_nn -= nsteps;
                e0_nn = (u32) rel_off[s_nn];
                ne_nn = (u32) rel_off[s_nn + 1u] - e0_nn;
            }
            u32   bi = (s_c * 32u + lane) * 2u;
            f32x4 ba = bv[bi];
            f32x4 bb = bv[bi + 1u];
            acc += zip_bf16_3_dot8_(sm_c, ex_c, pal_v, w_lo, w_hi, b_sh, ne_c, eb_c, esc_row + e0_c, ba, bb);
            sm_c = sm_n; ex_c = ex_n; e0_c = e0_n; ne_c = ne_n; eb_c = eb_n; s_c = s_n;
            s_n = s_nn; e0_n = e0_nn; ne_n = ne_nn;
        }
        u32 bi = (s_c * 32u + lane) * 2u;
        acc += zip_bf16_3_dot8_(sm_c, ex_c, pal_v, w_lo, w_hi, b_sh, ne_c, eb_c, esc_row + e0_c, bv[bi], bv[bi + 1u]);
    }
    float ws = w9a_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float rv = (lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3]);
        logits[row] = bias ? (rv + bias[row]) : rv;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 old = __atomic_fetch_add((__attribute__((address_space(1))) u32 *)sync, 1u, __ATOMIC_RELEASE);
        lds_last = (old == num_wgs - 1u) ? 1u : 0u;
    }
    BARRIER();
    if (!lds_last || wid != 0u) return;
""" + router_epilogue_glc, attrs="amdgpu_flat_work_group_size(128, 128)"))

    return out

# === WAVE-7B KERNELS END ===

# Dead emit_wave7_moe_kernels removed

# === WAVE-9A SPECULATIVE DECODING (M=2..8 BATCH VERIFY + MTP) KERNELS ===
def emit_wave9a_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"

    # Wave-9A local helpers (strictly w9a_-prefixed; safe Clang 24 SLC=1, DLC=0 buffer loads)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w9a_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w9a_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline u32x2 w9a_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32 w9a_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w9a_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u8 w9a_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline float w9a_warp_sum16_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
}
/* Zero-ds_bpermute 32-lane warp sum/max via DPP + v_permlanex16_b32 (6 VALU insns, 0 LDS) */
static inline __attribute__((always_inline)) float w9a_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) float w9a_warp_max_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return fmax_hw_(v, t);
}
static inline void w9a_ld_glc_f32x8_(const float * p, f32x4 * o0, f32x4 * o1) {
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
static inline void w9a_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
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
static inline void w9a_zip3_unpack8_(
    u32x2 sm, u32 ex_raw, u32 pal_v,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, const u8 * esc_tile,
    f32x4 * wa, f32x4 * wb)
{
    u32 lo = (u32) __builtin_amdgcn_ds_bpermute((int) w_lo, (int) ex_raw);
    u32 hi = (u32) __builtin_amdgcn_ds_bpermute((int) w_hi, (int) ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 e0 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 << 2)  & 0x1cu), (int) pal_v);
    u32 e1 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 1)  & 0x1cu), (int) pal_v);
    u32 e2 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 4)  & 0x1cu), (int) pal_v);
    u32 e3 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 7)  & 0x1cu), (int) pal_v);
    u32 e4 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 10) & 0x1cu), (int) pal_v);
    u32 e5 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 13) & 0x1cu), (int) pal_v);
    u32 e6 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 16) & 0x1cu), (int) pal_v);
    u32 e7 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 19) & 0x1cu), (int) pal_v);
    if (n_esc != 0u) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 m0 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            u32 m1 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            u32 m2 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            u32 m3 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            u32 m4 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            u32 m5 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            u32 m6 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            u32 m7 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            u32 c1 = (u32) __builtin_popcount(m0);
            u32 c2 = c1 + (u32) __builtin_popcount(m1);
            u32 c3 = c2 + (u32) __builtin_popcount(m2);
            u32 c4 = c3 + (u32) __builtin_popcount(m3);
            u32 c5 = c4 + (u32) __builtin_popcount(m4);
            u32 c6 = c5 + (u32) __builtin_popcount(m5);
            u32 c7 = c6 + (u32) __builtin_popcount(m6);
            u32 r0 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m0, 0u) & 31u) * 4u), (int) esc_b);
            u32 r1 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m1, c1) & 31u) * 4u), (int) esc_b);
            u32 r2 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m2, c2) & 31u) * 4u), (int) esc_b);
            u32 r3 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m3, c3) & 31u) * 4u), (int) esc_b);
            u32 r4 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m4, c4) & 31u) * 4u), (int) esc_b);
            u32 r5 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m5, c5) & 31u) * 4u), (int) esc_b);
            u32 r6 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m6, c6) & 31u) * 4u), (int) esc_b);
            u32 r7 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m7, c7) & 31u) * 4u), (int) esc_b);
            e0 = (is7 & 0x000001u) ? (r0 << 23) : e0;
            e1 = (is7 & 0x000008u) ? (r1 << 23) : e1;
            e2 = (is7 & 0x000040u) ? (r2 << 23) : e2;
            e3 = (is7 & 0x000200u) ? (r3 << 23) : e3;
            e4 = (is7 & 0x001000u) ? (r4 << 23) : e4;
            e5 = (is7 & 0x008000u) ? (r5 << 23) : e5;
            e6 = (is7 & 0x040000u) ? (r6 << 23) : e6;
            e7 = (is7 & 0x200000u) ? (r7 << 23) : e7;
        } else {
            u32 cur = 0u, m;
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            if (m) { if (is7 & 0x000001u) e0 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            if (m) { if (is7 & 0x000008u) e1 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            if (m) { if (is7 & 0x000040u) e2 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            if (m) { if (is7 & 0x000200u) e3 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            if (m) { if (is7 & 0x001000u) e4 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            if (m) { if (is7 & 0x008000u) e5 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            if (m) { if (is7 & 0x040000u) e6 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            if (m) { if (is7 & 0x200000u) e7 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    *wa = (f32x4){ u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3) };
    *wb = (f32x4){ u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7) };
}
""")

    # -------------------------------------------------------------------------
    # Helper builders for unrolled M-token register-tiled loops (0 spills!)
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

    def fma4_all(mmax, w0, w1, w2, w3, koff_expr):
        lines = []
        for t in range(mmax):
            lines.append(
                f"        {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + ({koff_expr})); "
                f"acc{t} += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}"
            )
        return "\n".join(lines)

    def fma1_all(mmax, wv, kk_expr):
        lines = []
        for t in range(mmax):
            lines.append(f"        acc{t} += ({wv}) * bp{t}[{kk_expr}];")
        return "\n".join(lines)

    def epilogue_r4(mmax):
        lines = [f"    acc{t} = warp_sum_dpp_(acc{t});" for t in range(mmax)]
        lines.append("    if (lane == 0u) {")
        lines.append("        const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append("        u8 * crow = c_b + (u64)row * c_nb0;")
        for t in range(mmax):
            lines.append(
                f"        if (m_off + {t}u < m) *(float *)(crow + (u64)(m_off + {t}u) * c_nb1) = "
                f"add_p ? (acc{t} + add_p[(u64)row + (u64)(m_off + {t}u) * add_stride_m]) : acc{t};"
            )
        lines.append("    }")
        return "\n".join(lines)

    def epilogue_sk(mmax):
        lines = [f"    acc{t} = warp_sum_dpp_(acc{t});" for t in range(mmax)]
        lines.append("    if (lane == 0u) {")
        for t in range(mmax):
            lines.append(f"        lds_r[wid * {mmax}u + {t}u] = acc{t};")
        lines.append("    }")
        lines.append("    BARRIER();")
        lines.append("    const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append(f"    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{")
        lines.append("        u32 lt = LID_X();")
        lines.append("        u32 t  = m_off + lt;")
        lines.append(f"        float res = (lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt]);")
        lines.append("        *(float *)(c_b + (u64)row * c_nb0 + (u64)t * c_nb1) = "
                     "add_p ? (res + add_p[(u64)row + (u64)t * add_stride_m]) : res;")
        lines.append("    }")
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # 1) General M=2..8 Dense Matmul (Q8_0, F16, BF16, F32, Q4_K, Q5_K, Q6_K)
    # -------------------------------------------------------------------------
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]

    def emit_mm_pair(tname, mmax, body_fn, modes=("r4", "sk")):
        for mode in modes:
            lds_decl = f"    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];\n" if mode == "sk" else ""
            row_decl = "    const u32 row  = uni_u32_(WG_X() * 4u + wid);" if mode == "r4" else "    const u32 row  = uni_u32_(WG_X());"
            step_decl = "    const u32 step_start = 0u, step_inc = 1u;" if mode == "r4" else "    const u32 step_start = wid, step_inc = 4u;"
            epi = epilogue_r4(mmax) if mode == "r4" else epilogue_sk(mmax)
            body = f"""{lds_decl}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
{row_decl}
    if (row >= n) return;
    const u32 bz  = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
    const u8 * b_b  = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b        = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;
{bp_decls(mmax)}
{step_decl}
{body_fn(mmax)}
{epi}
"""
            out.append(emit_kernel(f"k_mm_{mode}_{tname}_m{mmax}_slc", mm_params, body, occ16_128))


    # --- F16 / BF16 (1 lane = 8 elems = 16B b128, software-pipelined, unpack 4 once -> FMA across M) ---
    def fp16_body(cvt_fn):
        def _fn(mmax):
            dot_code = f"""
        u32 kb_ = i_c * 8u;
        {{
            float f0_ = {cvt_fn}((u16)w_c[0]);
            float f1_ = {cvt_fn}((u16)(w_c[0] >> 16));
            float f2_ = {cvt_fn}((u16)w_c[1]);
            float f3_ = {cvt_fn}((u16)(w_c[1] >> 16));
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_")}
        }}
        {{
            float f0_ = {cvt_fn}((u16)w_c[2]);
            float f1_ = {cvt_fn}((u16)(w_c[2] >> 16));
            float f2_ = {cvt_fn}((u16)w_c[3]);
            float f3_ = {cvt_fn}((u16)(w_c[3] >> 16));
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_ + 4u")}
        }}"""
            return f"""    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w9a_buf_rsrc_(arow, k * 2u);
    u32 s = step_start;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w9a_ld_slc_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += step_inc; s < nsteps; s += step_inc) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w9a_ld_slc_b128_(r_a, i_n * 16u);
{dot_code}
            i_c = i_n; w_c = w_n;
        }}
{dot_code}
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fv_ = {cvt_fn}(w9a_ld_slc_b16_(r_a, kk * 2u));
{fma1_all(mmax, "fv_", "kk")}
        }}
    }}"""
        return _fn

    # --- F32 (1 lane = 4 floats = 16B b128, software-pipelined) ---
    def f32_body(mmax):
        dot_code = f"""
        u32 kb_ = i_c * 4u;
        float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_")}"""
        return f"""    const u32 nsteps = k >> 7;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w9a_buf_rsrc_(arow, k * 4u);
    u32 s = step_start;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w9a_ld_slc_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += step_inc; s < nsteps; s += step_inc) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w9a_ld_slc_b128_(r_a, i_n * 16u);
{dot_code}
            i_c = i_n; w_c = w_n;
        }}
{dot_code}
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {{
            float fv_ = u32_as_f32_(w9a_ld_slc_b32_(r_a, kk * 4u));
{fma1_all(mmax, "fv_", "kk")}
        }}
    }}"""

    for mmax in (4,):
        def fp16bf16_body(mmax_):
            return (
                f"    if (uni_u32_(is_bf16)) {{\n{fp16_body('bf16_to_f32')(mmax_)}\n    }} else {{\n{fp16_body('fp16_to_f32')(mmax_)}\n    }}"
            )
        mm_params_fp = mm_params + ["u32 is_bf16"]
        lds_decl = f"    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];\n"
        body_fp16 = f"""{lds_decl}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 bz  = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
    const u8 * b_b  = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b        = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;
{bp_decls(mmax)}
    const u32 step_start = wid, step_inc = 4u;
{fp16bf16_body(mmax)}
{epilogue_sk(mmax)}
"""
        # k_mm_sk_f16bf16_m4_slc & k_mm_sk_f32_m4_slc removed (-2; routed to k_wmma_64_* / k_mm_generic)
        pass


    # -------------------------------------------------------------------------
    # 3) M=2..8 Hyper-Connections HC_UP + DSV4_HC_PRE (Fusion 17) — Unified packed/raw (is_packed)
    # -------------------------------------------------------------------------
    hc_raw_q8_params = [
        "const u8 * a", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "u32 m", "float scale",
        "u64 a_nb1", "u64 h_nb1", "u64 x_nb1", "u64 x_nb2", "u64 dst_nb1", "u32 is_packed"
    ]
    out.append(emit_kernel("k_hc_pre_q8_0_m2_8_slc", hc_raw_q8_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const u32 bi = lane >> 2;
    const u32 g  = lane & 3u;
    u32x2 q0, q1, q2, q3;
    float d0f, d1f, d2f, d3f;
    if (uni_u32_(is_packed)) {
        const u8 * p = a + (u64)i0 * 1088u;
        __amdgpu_buffer_rsrc_t rp = w9a_buf_rsrc_(p, 1088u);
        u32 loff = lane * 16u;
        u32x4 q01 = w9a_ld_slc_b128_(rp, loff);
        u32x4 q23 = w9a_ld_slc_b128_(rp, 544u + loff);
        u32 sc_v  = (u32)w9a_ld_slc_b16_(rp, (lane < 16u) ? (512u + lane * 2u) : (1056u + (lane - 16u) * 2u));
        q0 = (u32x2){q01[0], q01[1]}; q1 = (u32x2){q01[2], q01[3]};
        q2 = (u32x2){q23[0], q23[1]}; q3 = (u32x2){q23[2], q23[3]};
        d0f = fp16_to_f32((u16)shfl_u32_(sc_v, bi));
        d1f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 8u));
        d2f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 16u));
        d3f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 24u));
    } else {
        const u32 q_off = bi * 34u + 2u + g * 8u;
        const u32 d_off = bi * 34u;
        const u8 * ar0 = a + (u64)(i0 * 4u + 0u) * a_nb1;
        const u8 * ar1 = a + (u64)(i0 * 4u + 1u) * a_nb1;
        const u8 * ar2 = a + (u64)(i0 * 4u + 2u) * a_nb1;
        const u8 * ar3 = a + (u64)(i0 * 4u + 3u) * a_nb1;
        __amdgpu_buffer_rsrc_t r0 = w9a_buf_rsrc_(ar0, 272u);
        __amdgpu_buffer_rsrc_t r1 = w9a_buf_rsrc_(ar1, 272u);
        __amdgpu_buffer_rsrc_t r2 = w9a_buf_rsrc_(ar2, 272u);
        __amdgpu_buffer_rsrc_t r3 = w9a_buf_rsrc_(ar3, 272u);
        q0 = w9a_ld_slc_b64_(r0, q_off); d0f = fp16_to_f32(w9a_ld_slc_b16_(r0, d_off));
        q1 = w9a_ld_slc_b64_(r1, q_off); d1f = fp16_to_f32(w9a_ld_slc_b16_(r1, d_off));
        q2 = w9a_ld_slc_b64_(r2, q_off); d2f = fp16_to_f32(w9a_ld_slc_b16_(r2, d_off));
        q3 = w9a_ld_slc_b64_(r3, q_off); d3f = fp16_to_f32(w9a_ld_slc_b16_(r3, d_off));
    }
    const u32 boff = bi * 32u + g * 8u;
    const u32 o0 = i0 & 3u;
    #pragma clang loop unroll(disable)
    for (u32 t = 0u; t < m; ++t) {
        const float * bf = (const float *)(h + (u64)t * h_nb1);
        f32x4 va = *(const f32x4 *)(bf + boff);
        f32x4 vb = *(const f32x4 *)(bf + boff + 4u);
        float vs = 128.0f * (va[0]+va[1]+va[2]+va[3]+vb[0]+vb[1]+vb[2]+vb[3]);
        float a0 = d0f * dot8_i8_f32x4_(q0[0], q0[1], va, vb, vs);
        float a1 = d1f * dot8_i8_f32x4_(q1[0], q1[1], va, vb, vs);
        float a2 = d2f * dot8_i8_f32x4_(q2[0], q2[1], va, vb, vs);
        float a3 = d3f * dot8_i8_f32x4_(q3[0], q3[1], va, vb, vs);
        float s0 = w9a_warp_sum_dpp_(a0), s1 = w9a_warp_sum_dpp_(a1);
        float s2 = w9a_warp_sum_dpp_(a2), s3 = w9a_warp_sum_dpp_(a3);
        if (lane == 0u) {
            const u8 * xt = x + (u64)t * x_nb2 + (u64)i0 * 4u;
            float c0 = *(const float *)(xt + 0u * x_nb1) / (1.0f + fast_expf_(-s0));
            float c1 = *(const float *)(xt + 1u * x_nb1) / (1.0f + fast_expf_(-s1));
            float c2 = *(const float *)(xt + 2u * x_nb1) / (1.0f + fast_expf_(-s2));
            float c3 = *(const float *)(xt + 3u * x_nb1) / (1.0f + fast_expf_(-s3));
            float r0 = (o0 == 0u) ? c0 : ((o0 == 1u) ? c1 : ((o0 == 2u) ? c2 : c3));
            float r1 = (o0 == 0u) ? c1 : ((o0 == 1u) ? c2 : ((o0 == 2u) ? c3 : c0));
            float r2 = (o0 == 0u) ? c2 : ((o0 == 1u) ? c3 : ((o0 == 2u) ? c0 : c1));
            float r3 = (o0 == 0u) ? c3 : ((o0 == 1u) ? c0 : ((o0 == 2u) ? c1 : c2));
            *(float *)(dst + (u64)t * dst_nb1 + (u64)i0 * 4u) = (r0 + r1 + r2 + r3) * scale;
        }
    }
""", occ16_128))

    # -------------------------------------------------------------------------
    # 6) Round 2: Expert-Deduplicated M=2..8 MoE Grouping Kernel (1 WG, ~1 us!)
    #    Groups P = n_slots * n_tokens (<= 128) pairs by expert_id into chunks
    #    of cnt=1..4 pairs sharing the exact same expert_id.
    #    Layout of tasks_buf (u32 *):
    #      [0] = n_tasks (valid + invalid)
    #      [1] = n_valid_tasks (valid tasks packed first at 0..n_valid-1)
    #      [4 + u*6 + 0] = expert_id (i32, -1 if invalid)
    #      [4 + u*6 + 1] = cnt (1..4)
    #      [4 + u*6 + 2..5] = pair[0..3] = (tok << 16) | slot
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_moe_group_m2_8",
        ["const i32 * ids", "u32 * tasks_buf", "u32 n_slots", "u32 n_tokens", "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_key[256];
    __attribute__((address_space(3), aligned(16))) static u32 lds_pair[256];
    const u32 tid = LID_X();
    const u32 P = n_slots * n_tokens;
    const u32 N_sort = (P <= 128u) ? 128u : 256u;
    if (tid < P) {
        u32 tok  = tid / n_slots;
        u32 slot = tid - tok * n_slots;
        i32 e = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        lds_key[tid]  = (e < 0) ? 0x7ffffffeu : (u32)e;
        lds_pair[tid] = (tok << 16) | slot;
    } else if (tid < N_sort) {
        lds_key[tid]  = 0x7fffffffu;
        lds_pair[tid] = 0xffffffffu;
    }
    BARRIER();
    // 128/256-element parallel bitonic sort in LDS (deterministic (key, pair) order!)
    #pragma clang loop unroll(disable)
    for (u32 k = 2u; k <= N_sort; k <<= 1) {
        #pragma clang loop unroll(disable)
        for (u32 j = k >> 1; j > 0u; j >>= 1) {
            if (tid < N_sort) {
                u32 ixj = tid ^ j;
                if (ixj > tid) {
                    u32 ka = lds_key[tid], kb = lds_key[ixj];
                    u32 pa = lds_pair[tid], pb = lds_pair[ixj];
                    bool asc = ((tid & k) == 0u);
                    bool swp = asc ? (ka > kb || (ka == kb && pa > pb))
                                   : (ka < kb || (ka == kb && pa < pb));
                    if (swp) {
                        lds_key[tid] = kb; lds_key[ixj] = ka;
                        lds_pair[tid] = pb; lds_pair[ixj] = pa;
                    }
                }
            }
            BARRIER();
        }
    }
    if (tid == 0u) {
        u32 nt = 0u, nvalid = 0u, i = 0u;
        #pragma clang loop unroll(disable)
        while (i < P) {
            u32 key = lds_key[i];
            i32 exp_id = (key == 0x7ffffffeu) ? -1 : (i32)key;
            u32 cnt = 1u;
            u32 p0 = lds_pair[i];
            u32 p1 = p0, p2 = p0, p3 = p0;
            if (i + 1u < P && lds_key[i + 1u] == key) { p1 = lds_pair[i + 1u]; cnt = 2u; }
            if (cnt == 2u && i + 2u < P && lds_key[i + 2u] == key) { p2 = lds_pair[i + 2u]; cnt = 3u; }
            if (cnt == 3u && i + 3u < P && lds_key[i + 3u] == key) { p3 = lds_pair[i + 3u]; cnt = 4u; }
            u32 tb = 4u + nt * 6u;
            tasks_buf[tb + 0u] = (u32)exp_id;
            tasks_buf[tb + 1u] = cnt;
            tasks_buf[tb + 2u] = p0;
            tasks_buf[tb + 3u] = p1;
            tasks_buf[tb + 4u] = p2;
            tasks_buf[tb + 5u] = p3;
            ++nt;
            if (exp_id >= 0) ++nvalid;
            i += cnt;
        }
        tasks_buf[0] = nt;
        tasks_buf[1] = nvalid;
    }
""", "amdgpu_flat_work_group_size(256, 256)"))

    # Remaining wave9a kernels removed (-6: k_moe_{swiglu,single,down_wsum}_f16bf16_*, k_moe_group_p32, k_swiglu_{q8_0,f16bf16}_m4_slc)
    return out

    # -------------------------------------------------------------------------
    # 7) Expert-Deduplicated M=2..8 MoE Gate+Up+SwiGLU & Standalone MUL_MAT_ID
    #    Reads each unique expert's weights ONCE with SLC=1/DLC=0 and computes
    #    1..4 tokens routed to that expert simultaneously!
    # -------------------------------------------------------------------------
    moe_sw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c", "const u32 * tasks_buf",
        "u32 n", "u32 k", "u32 b_ne1",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"
    ]
    moe_sg_params = [
        "const u8 * as", "const u8 * b", "u8 * c", "const u32 * tasks_buf",
        "u32 n", "u32 k", "u32 b_ne1",
        "u64 a_nb1", "u64 a_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"
    ]

    def moe_pair_ptrs_code():
        return r"""
    const u32 t0_ = p0 >> 16, s0_ = p0 & 0xffffu;
    const u32 t1_ = p1 >> 16, s1_ = p1 & 0xffffu;
    const u32 t2_ = p2 >> 16, s2_ = p2 & 0xffffu;
    const u32 t3_ = p3 >> 16, s3_ = p3 & 0xffffu;
    const float * bp0 = (const float *)(b + (u64)((b_ne1 == 1u) ? 0u : (s0_ % b_ne1)) * b_nb1 + (u64)t0_ * b_nb2);
    const float * bp1 = (const float *)(b + (u64)((b_ne1 == 1u) ? 0u : (s1_ % b_ne1)) * b_nb1 + (u64)t1_ * b_nb2);
    const float * bp2 = (const float *)(b + (u64)((b_ne1 == 1u) ? 0u : (s2_ % b_ne1)) * b_nb1 + (u64)t2_ * b_nb2);
    const float * bp3 = (const float *)(b + (u64)((b_ne1 == 1u) ? 0u : (s3_ % b_ne1)) * b_nb1 + (u64)t3_ * b_nb2);
"""

    def moe_fma4_cnt(w0, w1, w2, w3, koff, acc_prefix, is_multi):
        if not is_multi:
            return (
                f"            {{ f32x4 bt_ = *(const f32x4 *)(bp0 + ({koff})); "
                f"{acc_prefix}0 += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}"
            )
        return (
            f"            {{ f32x4 bt_ = *(const f32x4 *)(bp0 + ({koff})); "
            f"{acc_prefix}0 += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}\n"
            f"            {{ f32x4 bt_ = *(const f32x4 *)(bp1 + ({koff})); "
            f"{acc_prefix}1 += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}\n"
            f"            if (cnt > 2u) {{ f32x4 bt_ = *(const f32x4 *)(bp2 + ({koff})); "
            f"{acc_prefix}2 += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}\n"
            f"            if (cnt > 3u) {{ f32x4 bt_ = *(const f32x4 *)(bp3 + ({koff})); "
            f"{acc_prefix}3 += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}"
        )

    def moe_fma4_dual_cnt(wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, koff, is_multi):
        if not is_multi:
            return (
                f"            {{ f32x4 bt_ = *(const f32x4 *)(bp0 + ({koff})); "
                f"g0 += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
                f"u0 += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}"
            )
        return (
            f"            {{ f32x4 bt_ = *(const f32x4 *)(bp0 + ({koff})); "
            f"g0 += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
            f"u0 += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}\n"
            f"            {{ f32x4 bt_ = *(const f32x4 *)(bp1 + ({koff})); "
            f"g1 += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
            f"u1 += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}\n"
            f"            if (cnt > 2u) {{ f32x4 bt_ = *(const f32x4 *)(bp2 + ({koff})); "
            f"g2 += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
            f"u2 += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}\n"
            f"            if (cnt > 3u) {{ f32x4 bt_ = *(const f32x4 *)(bp3 + ({koff})); "
            f"g3 += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
            f"u3 += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}"
        )

    def moe_swiglu_loop(tname, is_multi):
        if tname == "q4_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 16u + chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2, nblocks * 144u);
        __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2, nblocks * 144u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 144u;
                u32x4 hg = w9a_ld_slc_b128_(rg, o0), qg = w9a_ld_slc_b128_(rg, o0 + q_off);
                u32x4 hu = w9a_ld_slc_b128_(ru, o0), qu = w9a_ld_slc_b128_(ru, o0 + q_off);
                u32 gsc0, gsc1, gm0, gm1, usc0, usc1, um0, um1;
                w9a_unpack_q45_scales_(hg[1], hg[2], hg[3], chunk, sc_sh, &gsc0, &gsc1, &gm0, &gm1);
                w9a_unpack_q45_scales_(hu[1], hu[2], hu[3], chunk, sc_sh, &usc0, &usc1, &um0, &um1);
                float gd = fp16_to_f32((u16)hg[0]), gdmin = fp16_to_f32((u16)(hg[0] >> 16));
                float ud = fp16_to_f32((u16)hu[0]), udmin = fp16_to_f32((u16)(hu[0] >> 16));
                float gd0 = gd*(float)gsc0, gd1 = gd*(float)gsc1, gn0 = -gdmin*(float)gm0, gn1 = -gdmin*(float)gm1;
                float ud0 = ud*(float)usc0, ud1 = ud*(float)usc1, un0 = -udmin*(float)um0, un1 = -udmin*(float)um1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qwg = qg[w], qwu = qu[w];
                    u32 gl = qwg & 0x0f0f0f0fu, ul = qwu & 0x0f0f0f0fu;
{moe_fma4_dual_cnt("(float)(gl&0xffu)*gd0+gn0", "(float)((gl>>8)&0xffu)*gd0+gn0", "(float)((gl>>16)&0xffu)*gd0+gn0", "(float)(gl>>24)*gd0+gn0",
                   "(float)(ul&0xffu)*ud0+un0", "(float)((ul>>8)&0xffu)*ud0+un0", "(float)((ul>>16)&0xffu)*ud0+un0", "(float)(ul>>24)*ud0+un0",
                   "kb + w * 4u", is_multi)}
                    u32 gh = (qwg >> 4) & 0x0f0f0f0fu, uh = (qwu >> 4) & 0x0f0f0f0fu;
{moe_fma4_dual_cnt("(float)(gh&0xffu)*gd1+gn1", "(float)((gh>>8)&0xffu)*gd1+gn1", "(float)((gh>>16)&0xffu)*gd1+gn1", "(float)(gh>>24)*gd1+gn1",
                   "(float)(uh&0xffu)*ud1+un1", "(float)((uh>>8)&0xffu)*ud1+un1", "(float)((uh>>16)&0xffu)*ud1+un1", "(float)(uh>>24)*ud1+un1",
                   "kb + 32u + w * 4u", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q5_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sh1 = 2u * chunk, sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 48u + chunk * 32u + half * 16u;
        const u32 qh_off = 16u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2, nblocks * 176u);
        __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2, nblocks * 176u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 176u;
                u32x4 hg = w9a_ld_slc_b128_(rg, o0), qg = w9a_ld_slc_b128_(rg, o0 + q_off), ug = w9a_ld_slc_b128_(rg, o0 + qh_off);
                u32x4 hu = w9a_ld_slc_b128_(ru, o0), qu = w9a_ld_slc_b128_(ru, o0 + q_off), uu = w9a_ld_slc_b128_(ru, o0 + qh_off);
                u32 gsc0, gsc1, gm0, gm1, usc0, usc1, um0, um1;
                w9a_unpack_q45_scales_(hg[1], hg[2], hg[3], chunk, sc_sh, &gsc0, &gsc1, &gm0, &gm1);
                w9a_unpack_q45_scales_(hu[1], hu[2], hu[3], chunk, sc_sh, &usc0, &usc1, &um0, &um1);
                float gd = fp16_to_f32((u16)hg[0]), gdmin = fp16_to_f32((u16)(hg[0] >> 16));
                float ud = fp16_to_f32((u16)hu[0]), udmin = fp16_to_f32((u16)(hu[0] >> 16));
                float gd0 = gd*(float)gsc0, gd1 = gd*(float)gsc1, gn0 = -gdmin*(float)gm0, gn1 = -gdmin*(float)gm1;
                float ud0 = ud*(float)usc0, ud1 = ud*(float)usc1, un0 = -udmin*(float)um0, un1 = -udmin*(float)um1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qwg = qg[w], hwg = ug[w], qwu = qu[w], hwu = uu[w];
                    u32 gl = (qwg & 0x0f0f0f0fu) | (((hwg >> sh1) & 0x01010101u) << 4);
                    u32 ul = (qwu & 0x0f0f0f0fu) | (((hwu >> sh1) & 0x01010101u) << 4);
{moe_fma4_dual_cnt("(float)(gl&0xffu)*gd0+gn0", "(float)((gl>>8)&0xffu)*gd0+gn0", "(float)((gl>>16)&0xffu)*gd0+gn0", "(float)(gl>>24)*gd0+gn0",
                   "(float)(ul&0xffu)*ud0+un0", "(float)((ul>>8)&0xffu)*ud0+un0", "(float)((ul>>16)&0xffu)*ud0+un0", "(float)(ul>>24)*ud0+un0",
                   "kb + w * 4u", is_multi)}
                    u32 gh = ((qwg >> 4) & 0x0f0f0f0fu) | (((hwg >> (sh1 + 1u)) & 0x01010101u) << 4);
                    u32 uh = ((qwu >> 4) & 0x0f0f0f0fu) | (((hwu >> (sh1 + 1u)) & 0x01010101u) << 4);
{moe_fma4_dual_cnt("(float)(gh&0xffu)*gd1+gn1", "(float)((gh>>8)&0xffu)*gd1+gn1", "(float)((gh>>16)&0xffu)*gd1+gn1", "(float)(gh>>24)*gd1+gn1",
                   "(float)(uh&0xffu)*ud1+un1", "(float)((uh>>8)&0xffu)*ud1+un1", "(float)((uh>>16)&0xffu)*ud1+un1", "(float)(uh>>24)*ud1+un1",
                   "kb + 32u + w * 4u", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q6_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, h = g >> 2, grp = (g >> 1) & 1u, is = g & 1u;
        const u32 ql_off = h * 64u + grp * 32u + is * 16u;
        const u32 qh_off = 128u + h * 32u + is * 16u;
        const u32 sc_off = 192u + h * 8u;
        const u32 sc_sh = (is + grp * 2u) * 8u, qh_sh = grp * 2u;
        const u32 b_off = h * 128u + grp * 32u + is * 16u;
        __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2, nblocks * 210u);
        __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2, nblocks * 210u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 210u;
                u16 gd_u = w9a_ld_slc_b16_(rg, o0 + 208u); u32x2 gsc = w9a_ld_slc_b64_(rg, o0 + sc_off);
                u32x4 gql = w9a_ld_slc_b128_(rg, o0 + ql_off), gqh = w9a_ld_slc_b128_(rg, o0 + qh_off);
                u16 ud_u = w9a_ld_slc_b16_(ru, o0 + 208u); u32x2 usc = w9a_ld_slc_b64_(ru, o0 + sc_off);
                u32x4 uql = w9a_ld_slc_b128_(ru, o0 + ql_off), uqh = w9a_ld_slc_b128_(ru, o0 + qh_off);
                float gd = fp16_to_f32(gd_u), gd0 = gd*(float)(i8)(gsc[0]>>sc_sh), gd1 = gd*(float)(i8)(gsc[1]>>sc_sh);
                float ud = fp16_to_f32(ud_u), ud0 = ud*(float)(i8)(usc[0]>>sc_sh), ud1 = ud*(float)(i8)(usc[1]>>sc_sh);
                float gn0 = -32.0f*gd0, gn1 = -32.0f*gd1, un0 = -32.0f*ud0, un1 = -32.0f*ud1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 gqs = gqh[w] >> qh_sh, gqw = gql[w];
                    u32 uqs = uqh[w] >> qh_sh, uqw = uql[w];
                    u32 gl = (gqw & 0x0f0f0f0fu) | ((gqs & 0x03030303u) << 4);
                    u32 ul = (uqw & 0x0f0f0f0fu) | ((uqs & 0x03030303u) << 4);
{moe_fma4_dual_cnt("(float)(gl&0xffu)*gd0+gn0", "(float)((gl>>8)&0xffu)*gd0+gn0", "(float)((gl>>16)&0xffu)*gd0+gn0", "(float)(gl>>24)*gd0+gn0",
                   "(float)(ul&0xffu)*ud0+un0", "(float)((ul>>8)&0xffu)*ud0+un0", "(float)((ul>>16)&0xffu)*ud0+un0", "(float)(ul>>24)*ud0+un0",
                   "kb + w * 4u", is_multi)}
                    u32 gh = ((gqw >> 4) & 0x0f0f0f0fu) | (gqs & 0x30303030u);
                    u32 uh = ((uqw >> 4) & 0x0f0f0f0fu) | (uqs & 0x30303030u);
{moe_fma4_dual_cnt("(float)(gh&0xffu)*gd1+gn1", "(float)((gh>>8)&0xffu)*gd1+gn1", "(float)((gh>>16)&0xffu)*gd1+gn1", "(float)(gh>>24)*gd1+gn1",
                   "(float)(uh&0xffu)*ud1+un1", "(float)((uh>>8)&0xffu)*ud1+un1", "(float)((uh>>16)&0xffu)*ud1+un1", "(float)(uh>>24)*ud1+un1",
                   "kb + 64u + w * 4u", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q8_0":
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, gh2 = lane & 1u, q_add = 2u + gh2 * 16u;
        __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2, nblocks * 34u);
        __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2, nblocks * 34u);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 off = b0 * 34u;
            u16 gd_u = w9a_ld_slc_b16_(rg, off); u32x4 qg = w9a_ld_slc_b128_(rg, off + q_add);
            u16 ud_u = w9a_ld_slc_b16_(ru, off); u32x4 qu = w9a_ld_slc_b128_(ru, off + q_add);
            float gd = fp16_to_f32(gd_u), gn = -128.0f * gd;
            float ud = fp16_to_f32(ud_u), un = -128.0f * ud;
            u32 kb = b0 * 32u + gh2 * 16u;
            _Pragma("unroll")
            for (u32 w = 0u; w < 4u; ++w) {{
                u32 gl = qg[w] ^ 0x80808080u, ul = qu[w] ^ 0x80808080u;
{moe_fma4_dual_cnt("(float)(gl&0xffu)*gd+gn", "(float)((gl>>8)&0xffu)*gd+gn", "(float)((gl>>16)&0xffu)*gd+gn", "(float)(gl>>24)*gd+gn",
                   "(float)(ul&0xffu)*ud+un", "(float)((ul>>8)&0xffu)*ud+un", "(float)((ul>>16)&0xffu)*ud+un", "(float)(ul>>24)*ud+un",
                   "kb + w * 4u", is_multi)}
                }}
        }}"""
        else:
            cvt = "fp16_to_f32" if tname == "f16" else "bf16_to_f32"
            return f"""
        const u32 nsteps = k >> 8;
        __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2, k * 2u);
        __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2, k * 2u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            u32 i0 = s * 32u + lane;
            u32x4 wg = w9a_ld_slc_b128_(rg, i0 * 16u);
            u32x4 wu = w9a_ld_slc_b128_(ru, i0 * 16u);
            u32 kb = i0 * 8u;
{moe_fma4_dual_cnt(f"{cvt}((u16)wg[0])", f"{cvt}((u16)(wg[0]>>16))", f"{cvt}((u16)wg[1])", f"{cvt}((u16)(wg[1]>>16))",
                   f"{cvt}((u16)wu[0])", f"{cvt}((u16)(wu[0]>>16))", f"{cvt}((u16)wu[1])", f"{cvt}((u16)(wu[1]>>16))",
                   "kb", is_multi)}
{moe_fma4_dual_cnt(f"{cvt}((u16)wg[2])", f"{cvt}((u16)(wg[2]>>16))", f"{cvt}((u16)wg[3])", f"{cvt}((u16)(wg[3]>>16))",
                   f"{cvt}((u16)wu[2])", f"{cvt}((u16)(wu[2]>>16))", f"{cvt}((u16)wu[3])", f"{cvt}((u16)(wu[3]>>16))",
                   "kb + 4u", is_multi)}
        }}
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fg = {cvt}(w9a_ld_slc_b16_(rg, kk * 2u));
            float fu = {cvt}(w9a_ld_slc_b16_(ru, kk * 2u));
            g0 += fg * bp0[kk]; u0 += fu * bp0[kk];
            {"g1 += fg * bp1[kk]; u1 += fu * bp1[kk]; if (cnt > 2u) { g2 += fg * bp2[kk]; u2 += fu * bp2[kk]; } if (cnt > 3u) { g3 += fg * bp3[kk]; u3 += fu * bp3[kk]; }" if is_multi else ""}
        }}"""

    for tname in ("bf16", "f16"):
        body_sw = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni   = uni_u32_(WG_X() * 4u + wid);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni >= n) return;
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
    const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
    const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
    const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{moe_pair_ptrs_code()}
    if (expert < 0) {{
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = 0.0f;
            if (cnt > 1u) *(float *)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = 0.0f;
            if (cnt > 2u) *(float *)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = 0.0f;
            if (cnt > 3u) *(float *)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = 0.0f;
        }}
        return;
    }}
    if (cnt == 1u) {{
        float g0 = 0.0f, u0 = 0.0f;
        if (uni_u32_(is_bf16)) {{
{moe_swiglu_loop("bf16", False)}
        }} else {{
{moe_swiglu_loop("f16", False)}
        }}
        float sg0 = w9a_warp_sum_dpp_(g0), su0 = w9a_warp_sum_dpp_(u0);
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = (sg0 / (1.0f + fast_expf_(-sg0))) * su0;
        }}
    }} else {{
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        if (uni_u32_(is_bf16)) {{
{moe_swiglu_loop("bf16", True)}
        }} else {{
{moe_swiglu_loop("f16", True)}
        }}
        float sg0 = w9a_warp_sum_dpp_(g0), su0 = w9a_warp_sum_dpp_(u0);
        float sg1 = warp_sum_dpp_(g1), su1 = warp_sum_dpp_(u1);
        float sg2 = (cnt > 2u) ? w9a_warp_sum_dpp_(g2) : 0.0f;
        float su2 = (cnt > 2u) ? w9a_warp_sum_dpp_(u2) : 0.0f;
        float sg3 = (cnt > 3u) ? w9a_warp_sum_dpp_(g3) : 0.0f;
        float su3 = (cnt > 3u) ? w9a_warp_sum_dpp_(u3) : 0.0f;
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = (sg0 / (1.0f + fast_expf_(-sg0))) * su0;
            *(float *)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = (sg1 / (1.0f + fast_expf_(-sg1))) * su1;
            if (cnt > 2u) *(float *)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = (sg2 / (1.0f + fast_expf_(-sg2))) * su2;
            if (cnt > 3u) *(float *)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = (sg3 / (1.0f + fast_expf_(-sg3))) * su3;
        }}
    }}
"""
        if tname == "bf16":
            out.append(emit_kernel("k_moe_swiglu_f16bf16_slc", moe_sw_params + ["u32 is_bf16"], body_sw, occ16_128))

    # --- Standalone MUL_MAT_ID (same expert-dedup task table, 1 matrix) ---
    def moe_single_loop(tname, is_multi):
        if tname == "q4_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 16u + chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        __amdgpu_buffer_rsrc_t ra = w9a_buf_rsrc_(as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2, nblocks * 144u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 144u;
                u32x4 ha = w9a_ld_slc_b128_(ra, o0), qa = w9a_ld_slc_b128_(ra, o0 + q_off);
                u32 sc0, sc1, m0, m1;
                w9a_unpack_q45_scales_(ha[1], ha[2], ha[3], chunk, sc_sh, &sc0, &sc1, &m0, &m1);
                float d = fp16_to_f32((u16)ha[0]), dmin = fp16_to_f32((u16)(ha[0] >> 16));
                float d0 = d*(float)sc0, d1 = d*(float)sc1, n0 = -dmin*(float)m0, n1 = -dmin*(float)m1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qw = qa[w];
                    u32 ql = qw & 0x0f0f0f0fu;
{moe_fma4_cnt("(float)(ql&0xffu)*d0+n0", "(float)((ql>>8)&0xffu)*d0+n0", "(float)((ql>>16)&0xffu)*d0+n0", "(float)(ql>>24)*d0+n0", "kb + w * 4u", "a", is_multi)}
                    u32 qh = (qw >> 4) & 0x0f0f0f0fu;
{moe_fma4_cnt("(float)(qh&0xffu)*d1+n1", "(float)((qh>>8)&0xffu)*d1+n1", "(float)((qh>>16)&0xffu)*d1+n1", "(float)(qh>>24)*d1+n1", "kb + 32u + w * 4u", "a", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q5_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sh1 = 2u * chunk, sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 48u + chunk * 32u + half * 16u;
        const u32 qh_off = 16u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        __amdgpu_buffer_rsrc_t ra = w9a_buf_rsrc_(as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2, nblocks * 176u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 176u;
                u32x4 ha = w9a_ld_slc_b128_(ra, o0), qa = w9a_ld_slc_b128_(ra, o0 + q_off), ua = w9a_ld_slc_b128_(ra, o0 + qh_off);
                u32 sc0, sc1, m0, m1;
                w9a_unpack_q45_scales_(ha[1], ha[2], ha[3], chunk, sc_sh, &sc0, &sc1, &m0, &m1);
                float d = fp16_to_f32((u16)ha[0]), dmin = fp16_to_f32((u16)(ha[0] >> 16));
                float d0 = d*(float)sc0, d1 = d*(float)sc1, n0 = -dmin*(float)m0, n1 = -dmin*(float)m1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qw = qa[w], hw = ua[w];
                    u32 ql = (qw & 0x0f0f0f0fu) | (((hw >> sh1) & 0x01010101u) << 4);
{moe_fma4_cnt("(float)(ql&0xffu)*d0+n0", "(float)((ql>>8)&0xffu)*d0+n0", "(float)((ql>>16)&0xffu)*d0+n0", "(float)(ql>>24)*d0+n0", "kb + w * 4u", "a", is_multi)}
                    u32 qh = ((qw >> 4) & 0x0f0f0f0fu) | (((hw >> (sh1 + 1u)) & 0x01010101u) << 4);
{moe_fma4_cnt("(float)(qh&0xffu)*d1+n1", "(float)((qh>>8)&0xffu)*d1+n1", "(float)((qh>>16)&0xffu)*d1+n1", "(float)(qh>>24)*d1+n1", "kb + 32u + w * 4u", "a", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q6_k":
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, h = g >> 2, grp = (g >> 1) & 1u, is = g & 1u;
        const u32 ql_off = h * 64u + grp * 32u + is * 16u;
        const u32 qh_off = 128u + h * 32u + is * 16u;
        const u32 sc_off = 192u + h * 8u;
        const u32 sc_sh = (is + grp * 2u) * 8u, qh_sh = grp * 2u;
        const u32 b_off = h * 128u + grp * 32u + is * 16u;
        __amdgpu_buffer_rsrc_t ra = w9a_buf_rsrc_(as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2, nblocks * 210u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nblocks; s += 4u) {{
            u32 i0 = s + sb;
            if (i0 < nblocks) {{
                u32 o0 = i0 * 210u;
                u16 d_u = w9a_ld_slc_b16_(ra, o0 + 208u); u32x2 sc = w9a_ld_slc_b64_(ra, o0 + sc_off);
                u32x4 ql = w9a_ld_slc_b128_(ra, o0 + ql_off), qh = w9a_ld_slc_b128_(ra, o0 + qh_off);
                float d = fp16_to_f32(d_u), d0 = d*(float)(i8)(sc[0]>>sc_sh), d1 = d*(float)(i8)(sc[1]>>sc_sh);
                float n0 = -32.0f*d0, n1 = -32.0f*d1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qs = qh[w] >> qh_sh, qw = ql[w];
                    u32 ul = (qw & 0x0f0f0f0fu) | ((qs & 0x03030303u) << 4);
{moe_fma4_cnt("(float)(ul&0xffu)*d0+n0", "(float)((ul>>8)&0xffu)*d0+n0", "(float)((ul>>16)&0xffu)*d0+n0", "(float)(ul>>24)*d0+n0", "kb + w * 4u", "a", is_multi)}
                    u32 uh = ((qw >> 4) & 0x0f0f0f0fu) | (qs & 0x30303030u);
{moe_fma4_cnt("(float)(uh&0xffu)*d1+n1", "(float)((uh>>8)&0xffu)*d1+n1", "(float)((uh>>16)&0xffu)*d1+n1", "(float)(uh>>24)*d1+n1", "kb + 64u + w * 4u", "a", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q8_0":
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
        __amdgpu_buffer_rsrc_t ra = w9a_buf_rsrc_(as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2, nblocks * 34u);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 off = b0 * 34u;
            u16 d_u = w9a_ld_slc_b16_(ra, off); u32x4 qa = w9a_ld_slc_b128_(ra, off + q_add);
            float d = fp16_to_f32(d_u), n0 = -128.0f * d;
            u32 kb = b0 * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w = 0u; w < 4u; ++w) {{
                u32 ul = qa[w] ^ 0x80808080u;
{moe_fma4_cnt("(float)(ul&0xffu)*d+n0", "(float)((ul>>8)&0xffu)*d+n0", "(float)((ul>>16)&0xffu)*d+n0", "(float)(ul>>24)*d+n0", "kb + w * 4u", "a", is_multi)}
                }}
        }}"""
        else:
            cvt = "fp16_to_f32" if tname == "f16" else "bf16_to_f32"
            return f"""
        const u32 nsteps = k >> 8;
        __amdgpu_buffer_rsrc_t ra = w9a_buf_rsrc_(as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2, k * 2u);
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            u32 i0 = s * 32u + lane;
            u32x4 wa = w9a_ld_slc_b128_(ra, i0 * 16u);
            u32 kb = i0 * 8u;
{moe_fma4_cnt(f"{cvt}((u16)wa[0])", f"{cvt}((u16)(wa[0]>>16))", f"{cvt}((u16)wa[1])", f"{cvt}((u16)(wa[1]>>16))", "kb", "a", is_multi)}
{moe_fma4_cnt(f"{cvt}((u16)wa[2])", f"{cvt}((u16)(wa[2]>>16))", f"{cvt}((u16)wa[3])", f"{cvt}((u16)(wa[3]>>16))", "kb + 4u", "a", is_multi)}
        }}
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fa = {cvt}(w9a_ld_slc_b16_(ra, kk * 2u));
            a0 += fa * bp0[kk];
            {"a1 += fa * bp1[kk]; if (cnt > 2u) a2 += fa * bp2[kk]; if (cnt > 3u) a3 += fa * bp3[kk];" if is_multi else ""}
        }}"""

    for tname in ("bf16",):
        body_sg = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni   = uni_u32_(WG_X() * 4u + wid);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni >= n) return;
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
    const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
    const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
    const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{moe_pair_ptrs_code()}
    if (expert < 0) {{
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = 0.0f;
            if (cnt > 1u) *(float *)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = 0.0f;
            if (cnt > 2u) *(float *)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = 0.0f;
            if (cnt > 3u) *(float *)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = 0.0f;
        }}
        return;
    }}
    if (cnt == 1u) {{
        float a0 = 0.0f;
        if (uni_u32_(is_bf16)) {{
{moe_single_loop("bf16", False)}
        }} else {{
{moe_single_loop("f16", False)}
        }}
        float sa0 = warp_sum_dpp_(a0);
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = sa0;
        }}
    }} else {{
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (uni_u32_(is_bf16)) {{
{moe_single_loop("bf16", True)}
        }} else {{
{moe_single_loop("f16", True)}
        }}
        float sa0 = warp_sum_dpp_(a0);
        float sa1 = warp_sum_dpp_(a1);
        float sa2 = (cnt > 2u) ? warp_sum_dpp_(a2) : 0.0f;
        float sa3 = (cnt > 3u) ? warp_sum_dpp_(a3) : 0.0f;
        if (lane == 0u) {{
            *(float *)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = sa0;
            *(float *)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = sa1;
            if (cnt > 2u) *(float *)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = sa2;
            if (cnt > 3u) *(float *)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = sa3;
        }}
    }}
"""
        out.append(emit_kernel("k_moe_single_f16bf16_slc", moe_sg_params + ["u32 is_bf16"], body_sg, occ16_128))

    # -------------------------------------------------------------------------
    # 8) Expert-Deduplicated M=2..8 MoE Down + Probs + Weighted Sum (Fusion 15)
    #    ZERO atomics, ZERO intermediate buffer, bx=64 (2 rows/warp, 16 lanes/row,
    #    gx = ceil(n/4) = 512 for n=2048 -> 12.8 WGs/CU across 40 CUs!).
    #    Loops over unique valid expert tasks 0..n_valid-1, reads W_down ONCE
    #    with SLC=1/DLC=0, multiplies by probs[tok, slot], accumulates per token!
    # -------------------------------------------------------------------------
    occ16_64 = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(1, 16)"
    moe_dn_params = [
        "const u8 * as", "const u8 * b", "const u8 * probs", "u8 * c", "const u32 * tasks_buf",
        "u32 n", "u32 m", "u32 k", "u32 b_ne1",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1"
    ]

    def dn_accum_tok(mmax, tok_var, val_expr):
        parts = [f"{{ u32 lt_ = ({tok_var}) - tok_base;"]
        for t in range(mmax):
            kw = "if" if t == 0 else "else if"
            parts.append(f"{kw} (lt_ == {t}u) tot{t} += ({val_expr});")
        parts.append("}")
        return " ".join(parts)

    def dn_inner_loop(tname, is_multi):
        if tname == "q4_k":
            return f"""
        const u32 i_l = sub_lane >> 3, g = sub_lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 16u + chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        for (u32 sb0 = 0u; sb0 < nblocks; sb0 += 2u) {{
            u32 i0 = sb0 + i_l;
            if (i0 < nblocks) {{
                u32 vo = row_voff + i0 * 144u;
                u32x4 ha = w9a_ld_slc_b128_(r, vo), qa = w9a_ld_slc_b128_(r, vo + q_off);
                u32 sc0, sc1, m0, m1;
                w9a_unpack_q45_scales_(ha[1], ha[2], ha[3], chunk, sc_sh, &sc0, &sc1, &m0, &m1);
                float d = fp16_to_f32((u16)ha[0]), dmin = fp16_to_f32((u16)(ha[0] >> 16));
                float d0 = d*(float)sc0, d1 = d*(float)sc1, n0 = -dmin*(float)m0, n1 = -dmin*(float)m1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qw = qa[w];
                    u32 ql = qw & 0x0f0f0f0fu;
{moe_fma4_cnt("(float)(ql&0xffu)*d0+n0", "(float)((ql>>8)&0xffu)*d0+n0", "(float)((ql>>16)&0xffu)*d0+n0", "(float)(ql>>24)*d0+n0", "kb + w * 4u", "d_", is_multi)}
                    u32 qh = (qw >> 4) & 0x0f0f0f0fu;
{moe_fma4_cnt("(float)(qh&0xffu)*d1+n1", "(float)((qh>>8)&0xffu)*d1+n1", "(float)((qh>>16)&0xffu)*d1+n1", "(float)(qh>>24)*d1+n1", "kb + 32u + w * 4u", "d_", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q5_k":
            return f"""
        const u32 i_l = sub_lane >> 3, g = sub_lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sh1 = 2u * chunk, sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 48u + chunk * 32u + half * 16u;
        const u32 qh_off = 16u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        for (u32 sb0 = 0u; sb0 < nblocks; sb0 += 2u) {{
            u32 i0 = sb0 + i_l;
            if (i0 < nblocks) {{
                u32 vo = row_voff + i0 * 176u;
                u32x4 ha = w9a_ld_slc_b128_(r, vo), qa = w9a_ld_slc_b128_(r, vo + q_off), ua = w9a_ld_slc_b128_(r, vo + qh_off);
                u32 sc0, sc1, m0, m1;
                w9a_unpack_q45_scales_(ha[1], ha[2], ha[3], chunk, sc_sh, &sc0, &sc1, &m0, &m1);
                float d = fp16_to_f32((u16)ha[0]), dmin = fp16_to_f32((u16)(ha[0] >> 16));
                float d0 = d*(float)sc0, d1 = d*(float)sc1, n0 = -dmin*(float)m0, n1 = -dmin*(float)m1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qw = qa[w], hw = ua[w];
                    u32 ql = (qw & 0x0f0f0f0fu) | (((hw >> sh1) & 0x01010101u) << 4);
{moe_fma4_cnt("(float)(ql&0xffu)*d0+n0", "(float)((ql>>8)&0xffu)*d0+n0", "(float)((ql>>16)&0xffu)*d0+n0", "(float)(ql>>24)*d0+n0", "kb + w * 4u", "d_", is_multi)}
                    u32 qh = ((qw >> 4) & 0x0f0f0f0fu) | (((hw >> (sh1 + 1u)) & 0x01010101u) << 4);
{moe_fma4_cnt("(float)(qh&0xffu)*d1+n1", "(float)((qh>>8)&0xffu)*d1+n1", "(float)((qh>>16)&0xffu)*d1+n1", "(float)(qh>>24)*d1+n1", "kb + 32u + w * 4u", "d_", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q6_k":
            return f"""
        const u32 i_l = sub_lane >> 3, g = sub_lane & 7u, h = g >> 2, grp = (g >> 1) & 1u, is = g & 1u;
        const u32 ql_off = h * 64u + grp * 32u + is * 16u;
        const u32 qh_off = 128u + h * 32u + is * 16u;
        const u32 sc_off = 192u + h * 8u;
        const u32 sc_sh = (is + grp * 2u) * 8u, qh_sh = grp * 2u;
        const u32 b_off = h * 128u + grp * 32u + is * 16u;
        for (u32 sb0 = 0u; sb0 < nblocks; sb0 += 2u) {{
            u32 i0 = sb0 + i_l;
            if (i0 < nblocks) {{
                u32 vo = row_voff + i0 * 210u;
                u16 d_u = w9a_ld_slc_b16_(r, vo + 208u); u32x2 sc = w9a_ld_slc_b64_(r, vo + sc_off);
                u32x4 ql = w9a_ld_slc_b128_(r, vo + ql_off), qh = w9a_ld_slc_b128_(r, vo + qh_off);
                float d = fp16_to_f32(d_u), d0 = d*(float)(i8)(sc[0]>>sc_sh), d1 = d*(float)(i8)(sc[1]>>sc_sh);
                float n0 = -32.0f*d0, n1 = -32.0f*d1;
                u32 kb = i0 * 256u + b_off;
                _Pragma("unroll")
                for (u32 w = 0u; w < 4u; ++w) {{
                    u32 qs = qh[w] >> qh_sh, qw = ql[w];
                    u32 ul = (qw & 0x0f0f0f0fu) | ((qs & 0x03030303u) << 4);
{moe_fma4_cnt("(float)(ul&0xffu)*d0+n0", "(float)((ul>>8)&0xffu)*d0+n0", "(float)((ul>>16)&0xffu)*d0+n0", "(float)(ul>>24)*d0+n0", "kb + w * 4u", "d_", is_multi)}
                    u32 uh = ((qw >> 4) & 0x0f0f0f0fu) | (qs & 0x30303030u);
{moe_fma4_cnt("(float)(uh&0xffu)*d1+n1", "(float)((uh>>8)&0xffu)*d1+n1", "(float)((uh>>16)&0xffu)*d1+n1", "(float)(uh>>24)*d1+n1", "kb + 64u + w * 4u", "d_", is_multi)}
                        }}
            }}
        }}"""
        elif tname == "q8_0":
            return f"""
        const u32 bi_l = sub_lane >> 1, g2 = sub_lane & 1u, q_add = 2u + g2 * 16u;
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 vo = row_voff + b0 * 34u;
            u16 d_u = w9a_ld_slc_b16_(r, vo); u32x4 qa = w9a_ld_slc_b128_(r, vo + q_add);
            float d = fp16_to_f32(d_u), n0 = -128.0f * d;
            u32 kb = b0 * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w = 0u; w < 4u; ++w) {{
                u32 ul = qa[w] ^ 0x80808080u;
{moe_fma4_cnt("(float)(ul&0xffu)*d+n0", "(float)((ul>>8)&0xffu)*d+n0", "(float)((ul>>16)&0xffu)*d+n0", "(float)(ul>>24)*d+n0", "kb + w * 4u", "d_", is_multi)}
                }}
        }}"""
        else:
            cvt = "fp16_to_f32" if tname == "f16" else "bf16_to_f32"
            return f"""
        const u32 nsteps = k >> 7;
        for (u32 s = 0u; s < nsteps; ++s) {{
            u32 i0 = s * 16u + sub_lane;
            u32x4 wa = w9a_ld_slc_b128_(r, row_voff + i0 * 16u);
            u32 kb = i0 * 8u;
{moe_fma4_cnt(f"{cvt}((u16)wa[0])", f"{cvt}((u16)(wa[0]>>16))", f"{cvt}((u16)wa[1])", f"{cvt}((u16)(wa[1]>>16))", "kb", "d_", is_multi)}
{moe_fma4_cnt(f"{cvt}((u16)wa[2])", f"{cvt}((u16)(wa[2]>>16))", f"{cvt}((u16)wa[3])", f"{cvt}((u16)(wa[3]>>16))", "kb + 4u", "d_", is_multi)}
        }}
        for (u32 kk = (nsteps << 7) + sub_lane; kk < k; kk += 16u) {{
            float fa = {cvt}(w9a_ld_slc_b16_(r, row_voff + kk * 2u));
            d_0 += fa * bp0[kk];
            {"d_1 += fa * bp1[kk]; if (cnt > 2u) d_2 += fa * bp2[kk]; if (cnt > 3u) d_3 += fa * bp3[kk];" if is_multi else ""}
        }}"""

    row_bytes_expr = {
        "q4_k": "(k >> 8) * 144u",
        "q5_k": "(k >> 8) * 176u",
        "q6_k": "(k >> 8) * 210u",
        "q8_0": "(k >> 5) * 34u",
        "bf16": "k * 2u",
        "f16":  "k * 2u",
    }
    nblocks_decl = {
        "q4_k": "const u32 nblocks = k >> 8;",
        "q5_k": "const u32 nblocks = k >> 8;",
        "q6_k": "const u32 nblocks = k >> 8;",
        "q8_0": "const u32 nblocks = k >> 5;",
        "bf16": "",
        "f16":  "",
    }

    for mmax in (4,):
        tot_decls = " ".join(f"float tot{t} = 0.0f;" for t in range(mmax))
        tot_reduces = "\n".join(f"    tot{t} = w9a_warp_sum16_dpp_(tot{t});" for t in range(mmax))
        tot_stores = "\n".join(
            f"        if (tok_base + {t}u < m) *(float *)(c + (u64)(tok_base + {t}u) * c_nb1 + (u64)(ni0 + row_half) * c_nb0) = tot{t};"
            for t in range(mmax)
        )
        for tname in ("bf16",):
            body_dn = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    if (ni0 >= n) return;
    const u32 tok_base = uni_u32_(WG_Y() * 4u);
    const bool has1 = (ni0 + 1u) < n;
    const u32 row_half = lane >> 4;
    const u32 sub_lane = lane & 15u;
    const u32 n_valid  = uni_u32_(tasks_buf[1]);
    {nblocks_decl[tname]}
    const u32 row_bytes = {row_bytes_expr[tname]};
    const u32 rbytes    = (u32)(has1 ? (a_nb1 + row_bytes) : row_bytes);
    const u32 row_voff  = (row_half != 0u && has1) ? (u32)a_nb1 : 0u;
    const u8 * row0_base = as + (u64)ni0 * a_nb1;
    {tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = 0u; u < n_valid; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
        const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{moe_pair_ptrs_code()}
        if (m > 4u) {{
            const bool any_mine =
                ((u32)(t0_ - tok_base) < 4u) ||
                (cnt > 1u && (u32)(t1_ - tok_base) < 4u) ||
                (cnt > 2u && (u32)(t2_ - tok_base) < 4u) ||
                (cnt > 3u && (u32)(t3_ - tok_base) < 4u);
            if (!any_mine) continue;
        }}
        __amdgpu_buffer_rsrc_t r = w9a_buf_rsrc_(row0_base + (u64)(u32)expert * a_nb2, rbytes);
        if (cnt == 1u) {{
            float d_0 = 0.0f;
            if (uni_u32_(is_bf16)) {{
{dn_inner_loop("bf16", False)}
            }} else {{
{dn_inner_loop("f16", False)}
            }}
            float pr0 = *(const float *)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float w0  = pr0 * d_0;
            {dn_accum_tok(mmax, "t0_", "w0")}
        }} else {{
            float d_0 = 0.0f, d_1 = 0.0f, d_2 = 0.0f, d_3 = 0.0f;
            if (uni_u32_(is_bf16)) {{
{dn_inner_loop("bf16", True)}
            }} else {{
{dn_inner_loop("f16", True)}
            }}
            float pr0 = *(const float *)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float pr1 = *(const float *)(probs + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2);
            float w0  = pr0 * d_0;
            float w1  = pr1 * d_1;
            {dn_accum_tok(mmax, "t0_", "w0")}
            {dn_accum_tok(mmax, "t1_", "w1")}
            if (cnt > 2u) {{
                float pr2 = *(const float *)(probs + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2);
                float w2  = pr2 * d_2;
                {dn_accum_tok(mmax, "t2_", "w2")}
            }}
            if (cnt > 3u) {{
                float pr3 = *(const float *)(probs + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2);
                float w3  = pr3 * d_3;
                {dn_accum_tok(mmax, "t3_", "w3")}
            }}
        }}
    }}
{tot_reduces}
    if (sub_lane == 15u && (row_half == 0u || has1)) {{
{tot_stores}
    }}
"""
            out.append(emit_kernel(f"k_moe_down_wsum_f16bf16_m{mmax}_slc", moe_dn_params + ["u32 is_bf16"], body_dn, occ16_64))


    # -------------------------------------------------------------------------
    # 9) Round 3: 1-Warp Register Bitonic Sort MoE Grouping for P <= 32 (~0.8 us!)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_moe_group_p32",
        ["const i32 * ids", "u32 * tasks_buf", "u32 n_slots", "u32 n_tokens", "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_k[32];
    __attribute__((address_space(3), aligned(16))) static u32 lds_p[32];
    const u32 lane = LID_X();
    const u32 P = n_slots * n_tokens;
    u32 key = 0x7fffffffu, pair = 0xffffffffu;
    if (lane < P) {
        u32 tok  = lane / n_slots;
        u32 slot = lane - tok * n_slots;
        i32 e = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        key  = (e < 0) ? 0x7ffffffeu : (u32)e;
        pair = (tok << 16) | slot;
    }
    // 32-lane register-only bitonic sort (15 ds_bpermute steps, ZERO barriers!)
    #define W9A_BSWAP_(K_, J_) do { \
        u32 ok_ = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ (J_)) * 4u), (int)key); \
        u32 op_ = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ (J_)) * 4u), (int)pair); \
        bool hi_  = (lane & (J_)) != 0u; \
        bool asc_ = (lane & (K_)) == 0u; \
        bool wmax_ = (hi_ == asc_); \
        bool gt_  = (key > ok_) || (key == ok_ && pair > op_); \
        if (wmax_ ? !gt_ : gt_) { key = ok_; pair = op_; } \
    } while (0)
    W9A_BSWAP_(2u, 1u);
    W9A_BSWAP_(4u, 2u); W9A_BSWAP_(4u, 1u);
    W9A_BSWAP_(8u, 4u); W9A_BSWAP_(8u, 2u); W9A_BSWAP_(8u, 1u);
    W9A_BSWAP_(16u, 8u); W9A_BSWAP_(16u, 4u); W9A_BSWAP_(16u, 2u); W9A_BSWAP_(16u, 1u);
    W9A_BSWAP_(32u, 16u); W9A_BSWAP_(32u, 8u); W9A_BSWAP_(32u, 4u); W9A_BSWAP_(32u, 2u); W9A_BSWAP_(32u, 1u);
    #undef W9A_BSWAP_
    lds_k[lane] = key;
    lds_p[lane] = pair;
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (lane == 0u) {
        u32 nt = 0u, nvalid = 0u, i = 0u;
        #pragma clang loop unroll(disable)
        while (i < P) {
            u32 k0 = lds_k[i];
            i32 exp_id = (k0 == 0x7ffffffeu) ? -1 : (i32)k0;
            u32 cnt = 1u;
            u32 p0 = lds_p[i];
            u32 p1 = p0, p2 = p0, p3 = p0;
            if (i + 1u < P && lds_k[i + 1u] == k0) { p1 = lds_p[i + 1u]; cnt = 2u; }
            if (cnt == 2u && i + 2u < P && lds_k[i + 2u] == k0) { p2 = lds_p[i + 2u]; cnt = 3u; }
            if (cnt == 3u && i + 3u < P && lds_k[i + 3u] == k0) { p3 = lds_p[i + 3u]; cnt = 4u; }
            u32 tb = 4u + nt * 6u;
            tasks_buf[tb + 0u] = (u32)exp_id;
            tasks_buf[tb + 1u] = cnt;
            tasks_buf[tb + 2u] = p0;
            tasks_buf[tb + 3u] = p1;
            tasks_buf[tb + 4u] = p2;
            tasks_buf[tb + 5u] = p3;
            ++nt;
            if (exp_id >= 0) ++nvalid;
            i += cnt;
        }
        tasks_buf[0] = nt;
        tasks_buf[1] = nvalid;
    }
""", "amdgpu_flat_work_group_size(32, 32)"))

    # -------------------------------------------------------------------------
    # 12) Round 3: Dense M=2..8 Fused Gate+Up+SwiGLU (Fusion 8: Q8_0, F16, BF16)
    #     Eliminates 23 SwiGLU kernels+barriers on 0.8B AND 39 SharedExp on 35B-Q4!
    # -------------------------------------------------------------------------
    dsw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k",
        "u64 ag_nb1", "u64 au_nb1", "u64 b_nb1", "u64 c_nb0", "u64 c_nb1"
    ]
    for mmax in (4,):
        g_decls = " ".join(f"float g{t} = 0.0f, u{t} = 0.0f;" for t in range(mmax))
        b_decls = (
            "    const u32 m_off_p = uni_u32_(WG_Y() * 4u);\n"
            "    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);\n"
            "    const u8 * b_m = b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;\n"
            "    const float * bp0 = (const float *)b_m;\n" +
            "\n".join(f"    const float * bp{t} = (const float *)(b_m + (u64)(m_rem_p > {t}u ? {t}u : 0u) * b_nb1);" for t in range(1, mmax))
        )
        dsw_epi = "\n".join(f"    g{t} = warp_sum_dpp_(g{t}); u{t} = warp_sum_dpp_(u{t});" for t in range(mmax)) + "\n    if (lane == 0u) {\n        const u32 m_off = uni_u32_(WG_Y() * 4u);\n        u8 * crow = c + (u64)row * c_nb0;\n" + "\n".join(
            f"        if (m_off + {t}u < m) *(float *)(crow + (u64)(m_off + {t}u) * c_nb1) = (g{t} / (1.0f + fast_expf_(-g{t}))) * u{t};" for t in range(mmax)
        ) + "\n    }"

        def dsw_fma4(wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3, koff):
            return "\n".join(
                f"            {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + ({koff})); "
                f"g{t} += ({wg0})*bt_[0] + ({wg1})*bt_[1] + ({wg2})*bt_[2] + ({wg3})*bt_[3]; "
                f"u{t} += ({wu0})*bt_[0] + ({wu1})*bt_[1] + ({wu2})*bt_[2] + ({wu3})*bt_[3]; }}"
                for t in range(mmax)
            )

        # Q8_0 Dense SwiGLU
        body_dsw_q8 = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
{b_decls}
    {g_decls}
    const u32 bi_l = lane >> 1, gh2 = lane & 1u, q_add = 2u + gh2 * 16u;
    const u32 nblocks = k >> 5;
    __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)row * ag_nb1, nblocks * 34u);
    __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)row * au_nb1, nblocks * 34u);
    #pragma clang loop unroll(disable)
    for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
        u32 off = b0 * 34u;
        u16 gd_u = w9a_ld_slc_b16_(rg, off); u32x4 qg = w9a_ld_slc_b128_(rg, off + q_add);
        u16 ud_u = w9a_ld_slc_b16_(ru, off); u32x4 qu = w9a_ld_slc_b128_(ru, off + q_add);
        float gd = fp16_to_f32(gd_u), gn = -128.0f * gd;
        float ud = fp16_to_f32(ud_u), un = -128.0f * ud;
        u32 kb = b0 * 32u + gh2 * 16u;
        _Pragma("unroll")
        for (u32 w = 0u; w < 4u; ++w) {{
            u32 gl = qg[w] ^ 0x80808080u, ul = qu[w] ^ 0x80808080u;
            float fg0=(float)(gl&0xffu)*gd+gn, fg1=(float)((gl>>8)&0xffu)*gd+gn, fg2=(float)((gl>>16)&0xffu)*gd+gn, fg3=(float)(gl>>24)*gd+gn;
            float fu0=(float)(ul&0xffu)*ud+un, fu1=(float)((ul>>8)&0xffu)*ud+un, fu2=(float)((ul>>16)&0xffu)*ud+un, fu3=(float)(ul>>24)*ud+un;
{dsw_fma4("fg0","fg1","fg2","fg3","fu0","fu1","fu2","fu3","kb + w * 4u")}
        }}
    }}
{dsw_epi}
"""
        out.append(emit_kernel(f"k_swiglu_q8_0_m{mmax}_slc", dsw_params, body_dsw_q8, occ16_128))

        def _dsw_fp_loop(cvt):
            tail_fma = "\n".join(f"        g{t} += fg * bp{t}[kk]; u{t} += fu * bp{t}[kk];" for t in range(mmax))
            return f"""    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < nsteps; ++s) {{
        u32 i0 = s * 32u + lane;
        u32x4 wg = w9a_ld_slc_b128_(rg, i0 * 16u);
        u32x4 wu = w9a_ld_slc_b128_(ru, i0 * 16u);
        u32 kb = i0 * 8u;
        {{
            float fg0={cvt}((u16)wg[0]), fg1={cvt}((u16)(wg[0]>>16)), fg2={cvt}((u16)wg[1]), fg3={cvt}((u16)(wg[1]>>16));
            float fu0={cvt}((u16)wu[0]), fu1={cvt}((u16)(wu[0]>>16)), fu2={cvt}((u16)wu[1]), fu3={cvt}((u16)(wu[1]>>16));
{dsw_fma4("fg0","fg1","fg2","fg3","fu0","fu1","fu2","fu3","kb")}
        }}
        {{
            float fg0={cvt}((u16)wg[2]), fg1={cvt}((u16)(wg[2]>>16)), fg2={cvt}((u16)wg[3]), fg3={cvt}((u16)(wg[3]>>16));
            float fu0={cvt}((u16)wu[2]), fu1={cvt}((u16)(wu[2]>>16)), fu2={cvt}((u16)wu[3]), fu3={cvt}((u16)(wu[3]>>16));
{dsw_fma4("fg0","fg1","fg2","fg3","fu0","fu1","fu2","fu3","kb + 4u")}
        }}
    }}
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
        float fg = {cvt}(w9a_ld_slc_b16_(rg, kk * 2u));
        float fu = {cvt}(w9a_ld_slc_b16_(ru, kk * 2u));
{tail_fma}
    }}"""
        body_dsw_fp = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
{b_decls}
    {g_decls}
    const u32 nsteps = k >> 8;
    __amdgpu_buffer_rsrc_t rg = w9a_buf_rsrc_(ag + (u64)row * ag_nb1, k * 2u);
    __amdgpu_buffer_rsrc_t ru = w9a_buf_rsrc_(au + (u64)row * au_nb1, k * 2u);
    if (uni_u32_(is_bf16)) {{
{_dsw_fp_loop("bf16_to_f32")}
    }} else {{
{_dsw_fp_loop("fp16_to_f32")}
    }}
{dsw_epi}
"""
        out.append(emit_kernel(f"k_swiglu_f16bf16_m{mmax}_slc", dsw_params + ["u32 is_bf16"], body_dsw_fp, occ16_128))

    return out

# === WAVE-9A KERNELS END ===

# === WAVE-10A KERNELS START ===
# === WAVE-10A KERNELS END ===




# === WAVE-10B KERNELS BEGIN ===
def emit_wave10b_kernels():
    # k_im2col_2d_c32_k3_f32 removed (-1; falls back to generic im2col in conv.py)
    return []
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"
    occ8_256  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(1, 8)"

    # Wave-10B local helpers (strictly w10b_-prefixed; safe Clang 24 SLC=1, DLC=0 buffer loads)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w10b_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w10b_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
}
static inline u32x2 w10b_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline f16x16 w10b_lds_load_f16x16_bk32_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}
static inline u32 w10b_pack_f16_fma_u5_(f16 dl, f16 ml, u32 q0, u32 q1) {
    f16x2 dv = {dl, dl};
    f16x2 mv = {ml, ml};
    f16x2 qv = {(f16) q0, (f16) q1};
    f16x2 rv = dv * qv + mv;
    union { f16x2 f; u32 w; } u;
    u.f = rv;
    return u.w;
}
""")

    moe_params = [
        "const u8 * as", "const u8 * b_pad", "u8 * c",
        "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
        "const u8 * scale_as",
        "u32 n", "u32 k", "u32 m_tiles", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    moe_down_params = [
        "const u8 * as", "const u8 * b_pad", "const u8 * probs",
        "__attribute__((address_space(1))) u8 * c",
        "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
        "const u8 * scale_as",
        "u32 n", "u32 k", "u32 m_tiles", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 sa_nb0", "u64 sa_nb1",
    ]

    # =========================================================================
    # GROUP A (Target 1 — Multi-Model / Gemma4 MoE Prefill):
    # 16 KB LDS Double-Buffered BK=32 WMMA MoE (BN=64, 1 barrier/iter, 84-86 VGPRs, 16 waves/CU)
    # Emits Q4_K, Q5_1, and F29 Q5_1 Down+WSum (with optional per-expert scale_as)!
    # =========================================================================
    def _emit_w10b_moe64_db32(tname, fused_down=False):
        row_bytes_expr = "(u64)(k >> 8) * 144u" if tname == "q4_k" else "(u64)(k >> 5) * 24u"
        def wmma_slices(la_nm, lb_nm):
            return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa = w10b_lds_load_f16x16_bk32_({la_nm}, wid * 16u + lane_rc, ks);
                f16x16 fb0 = w10b_lds_load_f16x16_bk32_({lb_nm}, lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc0);
                __builtin_amdgcn_s_setprio(0);
                if (has1) {{
                    f16x16 fb1 = w10b_lds_load_f16x16_bk32_({lb_nm}, 16u + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, acc1);
                    __builtin_amdgcn_s_setprio(0);
                }}
                if (has2) {{
                    f16x16 fb2 = w10b_lds_load_f16x16_bk32_({lb_nm}, 32u + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fa, acc2);
                    __builtin_amdgcn_s_setprio(0);
                }}
                if (has3) {{
                    f16x16 fb3 = w10b_lds_load_f16x16_bk32_({lb_nm}, 48u + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fa, acc3);
                    __builtin_amdgcn_s_setprio(0);
                }}
            }}"""
        header = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a0[64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_a1[64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b0[64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b1[64 * 32];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 m0 = m_tile * 64u;
    const u32 valid_rows = (m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u;
    const u64 row_bytes = {row_bytes_expr};
    const u32 tile_bytes = (valid_rows > 0u) ? (u32)((u64)(valid_rows - 1u) * a_nb1 + row_bytes) : 0u;
    const u8 * a_tile_base = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_a = w10b_buf_rsrc_(a_tile_base, tile_bytes);
    const u8 * b_b = b_pad + (u64)t_start * b_nb1;
    const u32 sr2 = tid >> 1;
    const u32 g2  = tid & 1u;
    const u32 sw_a = (sr2 >> 1) & 3u;
    const u32 row_off = sr2 * (u32)a_nb1;
    f32x8 acc0 = {{0,0,0,0,0,0,0,0}}, acc1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc2 = {{0,0,0,0,0,0,0,0}}, acc3 = {{0,0,0,0,0,0,0,0}};
    const bool has1 = (m > 16u), has2 = (m > 32u), has3 = (m > 48u);
    const u32 sr_b = tid >> 2;
    const u32 g4_b = tid & 3u;
    const u32 lb_o0 = sr_b * 32u + (g4_b ^ ((sr_b >> 1) & 3u)) * 8u;
    const u32 lb_o1 = (sr_b + 32u) * 32u + (g4_b ^ (((sr_b + 32u) >> 1) & 3u)) * 8u;
    const u8 * bp0 = b_b + (u64)sr_b * b_nb1 + (u64)g4_b * 16u;
    const u8 * bp1 = b_b + (u64)(sr_b + 32u) * b_nb1 + (u64)g4_b * 16u;
    const bool b0_ok = (sr_b < m);
    const bool b1_ok = (sr_b + 32u < m);
"""
        epi_blocks = []
        for pi in range(4):
            cond = f"if (has{pi}) " if pi > 0 else ""
            if fused_down:
                epi_blocks.append(f"""            {cond}{{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = {pi * 16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        u32 pair = sorted_pairs[t_start + tok];
                        u32 sl = pair & 0xffffu; u32 tk = pair >> 16;
                        float pr = *(const float *)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                        __builtin_amdgcn_global_atomic_fadd_f32((__attribute__((address_space(1))) float *)(c + (u64)row * c_nb0 + (u64)tk * c_nb1), acc{pi}[ii] * sa_val * pr);
                    }}
                }}
            }}""")
            else:
                epi_blocks.append(f"""            {cond}{{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = {pi * 16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        u32 pair = sorted_pairs[t_start + tok];
                        *(float *)(c + (u64)row * c_nb0 + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = acc{pi}[ii] * sa_val;
                    }}
                }}
            }}""")
        epilogue = f"""
    {{
        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {{
            float sa_val = 1.0f;
            if (scale_as) {{
                if (sa_mode == 1u) sa_val = *(const float *)scale_as;
                else if (sa_mode == 2u) sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb0);
                else sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);
            }}
{chr(10).join(epi_blocks)}
        }}
    }}"""
        if tname == "q5_1":
            kloop = f"""
    const u32 la_lo = sr2 * 32u + (g2 ^ sw_a) * 8u;
    const u32 la_hi = sr2 * 32u + ((2u + g2) ^ sw_a) * 8u;
    const u32 qh_sh_lo = g2 * 8u;
    const u32 qh_sh_hi = 16u + g2 * 8u;
    const u32 nk = k >> 5;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    #define W10B_Q51_H_(HDR_, Q_, VLO_, VHI_) do {{ \\
        union {{ u16 u; f16 f; }} hd_, hm_; \\
        hd_.u = (u16)(HDR_)[0]; hm_.u = (u16)((HDR_)[0] >> 16); \\
        f16 dl_ = hd_.f, ml_ = hm_.f; \\
        u32 hlo_ = (HDR_)[1] >> qh_sh_lo, hhi_ = (HDR_)[1] >> qh_sh_hi; \\
        (VLO_) = (u32x4){{ \\
            w10b_pack_f16_fma_u5_(dl_, ml_, ((Q_)[0]&15u)|((hlo_&1u)<<4), (((Q_)[0]>>8)&15u)|(((hlo_>>1)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[0]>>16)&15u)|(((hlo_>>2)&1u)<<4), (((Q_)[0]>>24)&15u)|(((hlo_>>3)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, ((Q_)[1]&15u)|(((hlo_>>4)&1u)<<4), (((Q_)[1]>>8)&15u)|(((hlo_>>5)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[1]>>16)&15u)|(((hlo_>>6)&1u)<<4), (((Q_)[1]>>24)&15u)|(((hlo_>>7)&1u)<<4))}}; \\
        (VHI_) = (u32x4){{ \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[0]>>4)&15u)|((hhi_&1u)<<4), (((Q_)[0]>>12)&15u)|(((hhi_>>1)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[0]>>20)&15u)|(((hhi_>>2)&1u)<<4), (((Q_)[0]>>28)&15u)|(((hhi_>>3)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[1]>>4)&15u)|(((hhi_>>4)&1u)<<4), (((Q_)[1]>>12)&15u)|(((hhi_>>5)&1u)<<4)), \\
            w10b_pack_f16_fma_u5_(dl_, ml_, (((Q_)[1]>>20)&15u)|(((hhi_>>6)&1u)<<4), (((Q_)[1]>>28)&15u)|(((hhi_>>7)&1u)<<4))}}; \\
    }} while (0)
    if (nk > 0u) {{
        u32x2 hdr, q0; u32x4 pb0, pb1;
        {{
            const u32 boff = row_off + k_off * 24u;
            hdr = w10b_ld_slc_b64_(rsrc_a, boff);
            q0  = w10b_ld_slc_b64_(rsrc_a, boff + 8u + g2 * 8u);
            const u64 kbo = (u64)(k_off << 5) * 2u;
            pb0 = b0_ok ? *(const u32x4 *)(bp0 + kbo) : (u32x4){{0,0,0,0}};
            pb1 = (has2 && b1_ok) ? *(const u32x4 *)(bp1 + kbo) : (u32x4){{0,0,0,0}};
            u32x4 vlo, vhi;
            W10B_Q51_H_(hdr, q0, vlo, vhi);
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_lo) = vlo;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_hi) = vhi;
            *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_o0) = pb0;
            if (has2) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_o1) = pb1;
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            __attribute__((address_space(3))) f16 * la_cur = (ki & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ki & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lds_b0 : lds_b1;
            u32 kn = ki + 1u + k_off; if (kn >= nk) kn -= nk;
            const u32 boff = row_off + kn * 24u;
            hdr = w10b_ld_slc_b64_(rsrc_a, boff);
            q0  = w10b_ld_slc_b64_(rsrc_a, boff + 8u + g2 * 8u);
            const u64 kbo = (u64)(kn << 5) * 2u;
            pb0 = b0_ok ? *(const u32x4 *)(bp0 + kbo) : (u32x4){{0,0,0,0}};
            pb1 = (has2 && b1_ok) ? *(const u32x4 *)(bp1 + kbo) : (u32x4){{0,0,0,0}};
            __builtin_amdgcn_sched_barrier(0);
{wmma_slices("la_cur", "lb_cur")}
            u32x4 vlo, vhi;
            W10B_Q51_H_(hdr, q0, vlo, vhi);
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_lo) = vlo;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_hi) = vhi;
            *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_o0) = pb0;
            if (has2) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_o1) = pb1;
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((nk - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((nk - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_slices("la_end", "lb_end")}
        }}
    }}
    #undef W10B_Q51_H_"""
        else:  # q4_k
            kloop = f"""
    const u32 la_o0 = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 nsb = k >> 8;
    const u32 sb_off = (nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u;
    #define W10B_Q4K_SC32_(HDR_, J_, DL_, ML_) do {{ \\
        float d_ = fp16_to_f32((u16)(HDR_)[0]); \\
        float dm_ = -fp16_to_f32((u16)((HDR_)[0] >> 16)); \\
        u32 sw0_ = (HDR_)[1], sw1_ = (HDR_)[2], sw2_ = (HDR_)[3]; \\
        u32 sh8_ = ((J_) & 3u) * 8u; \\
        u32 sc_, mv_; \\
        if ((J_) < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }} \\
        else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }} \\
        (DL_) = (f16)(d_ * (float)sc_); (ML_) = (f16)(dm_ * (float)mv_); \\
    }} while (0)
    #define W10B_Q4K_H32_(DL_, ML_, Q_, ODD_, V0_, V1_) do {{ \\
        u32 sh_ = (ODD_) * 4u; \\
        (V0_) = (u32x4){{ \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[0]>>sh_)&15u, ((Q_)[0]>>(sh_+8u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[0]>>(sh_+16u))&15u, ((Q_)[0]>>(sh_+24u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[1]>>sh_)&15u, ((Q_)[1]>>(sh_+8u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[1]>>(sh_+16u))&15u, ((Q_)[1]>>(sh_+24u))&15u)}}; \\
        (V1_) = (u32x4){{ \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[2]>>sh_)&15u, ((Q_)[2]>>(sh_+8u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[2]>>(sh_+16u))&15u, ((Q_)[2]>>(sh_+24u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[3]>>sh_)&15u, ((Q_)[3]>>(sh_+8u))&15u), \\
            pack_f16_fma_u4_sc_((DL_), (ML_), ((Q_)[3]>>(sh_+16u))&15u, ((Q_)[3]>>(sh_+24u))&15u)}}; \\
    }} while (0)
    if (nsb > 0u) {{
        u32x4 hdr = {{0,0,0,0}}, q0 = {{0,0,0,0}}, pb0, pb1;
        {{
            const u32 sbo = row_off + sb_off * 144u;
            hdr = w10b_ld_slc_b128_(rsrc_a, sbo);
            q0  = w10b_ld_slc_b128_(rsrc_a, sbo + 16u + g2 * 16u);
            const u64 kbo = (u64)(sb_off << 8) * 2u;
            pb0 = b0_ok ? *(const u32x4 *)(bp0 + kbo) : (u32x4){{0,0,0,0}};
            pb1 = (has2 && b1_ok) ? *(const u32x4 *)(bp1 + kbo) : (u32x4){{0,0,0,0}};
            f16 dl, ml; W10B_Q4K_SC32_(hdr, 0u, dl, ml);
            u32x4 v0, v1; W10B_Q4K_H32_(dl, ml, q0, 0u, v0, v1);
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o0) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o1) = v1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_o0) = pb0;
            if (has2) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_o1) = pb1;
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            __attribute__((address_space(3))) f16 * la_cur = (ci & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ci & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ci & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ci & 1u) ? lds_b0 : lds_b1;
            const u32 nxt = ci + 1u;
            const u32 ch_n = nxt & 7u;
            u32 sb_n = (nxt >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 sbo = row_off + sb_n * 144u;
            if (ch_n == 0u) hdr = w10b_ld_slc_b128_(rsrc_a, sbo);
            if ((ch_n & 1u) == 0u) q0 = w10b_ld_slc_b128_(rsrc_a, sbo + 16u + (ch_n >> 1) * 32u + g2 * 16u);
            const u64 kbo = (u64)((sb_n << 8) + (ch_n << 5)) * 2u;
            pb0 = b0_ok ? *(const u32x4 *)(bp0 + kbo) : (u32x4){{0,0,0,0}};
            pb1 = (has2 && b1_ok) ? *(const u32x4 *)(bp1 + kbo) : (u32x4){{0,0,0,0}};
            __builtin_amdgcn_sched_barrier(0);
{wmma_slices("la_cur", "lb_cur")}
            f16 dl, ml; W10B_Q4K_SC32_(hdr, ch_n, dl, ml);
            u32x4 v0, v1; W10B_Q4K_H32_(dl, ml, q0, ch_n & 1u, v0, v1);
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o0) = v0;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o1) = v1;
            *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_o0) = pb0;
            if (has2) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_o1) = pb1;
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((total_ch - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((total_ch - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_slices("la_end", "lb_end")}
        }}
    }}
    #undef W10B_Q4K_SC32_
    #undef W10B_Q4K_H32_"""
        kname = f"k_wmma_moe_64_down_wsum_{tname}" if fused_down else f"k_wmma_moe_64_{tname}"
        return emit_kernel(kname, moe_down_params if fused_down else moe_params, header + kloop + epilogue, occ16_128)

    # Q5_1 MoE WMMA consolidated into emit_moe_universal_kernels (k_moe_wmma_64_down_wsum_q5_1)

    # =========================================================================
    # GROUP C (Target 3): Full-Wave Flattened IM2COL 2D 3x3 (532 -> 502 us, 23 VGPRs!)
    # =========================================================================
    out.append(emit_kernel("k_im2col_2d_c32_k3_f32",
        ["const u8 * src", "u8 * dst", "u32 dtype",
         "u32 IC", "u32 IW", "u32 IH",
         "i32 s1", "i32 p0", "i32 p1", "i32 d1",
         "u32 OW", "u32 OH",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_in[32 * 3 * 35];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 ic_base = WG_X() * 32u;
    const u32 ow_base = WG_Y() * 32u;
    const u32 bz = WG_Z();
    const u32 oh = bz % OH;
    const u32 b = bz / OH;
    const u8 * src_b = src + (u64)b * s_nb3;
    const i32 iw0 = (i32)ow_base + (i32)lx - p0;
    const i32 iw_hi = (i32)ow_base + 32 + (i32)lx - p0;
    const bool iw0_ok = (iw0 >= 0 && iw0 < (i32)IW);
    const bool iw_hi_ok = (lx < 2u && iw_hi >= 0 && iw_hi < (i32)IW);
    const i32 ih0 = (i32)oh * s1 - p1;
    const i32 ih1 = ih0 + d1;
    const i32 ih2 = ih0 + 2 * d1;
    const bool h0_ok = (ih0 >= 0 && ih0 < (i32)IH);
    const bool h1_ok = (ih1 >= 0 && ih1 < (i32)IH);
    const bool h2_ok = (ih2 >= 0 && ih2 < (i32)IH);
    const u64 roff0 = h0_ok ? (u64)(u32)ih0 * s_nb1 : 0ull;
    const u64 roff1 = h1_ok ? (u64)(u32)ih1 * s_nb1 : 0ull;
    const u64 roff2 = h2_ok ? (u64)(u32)ih2 * s_nb1 : 0ull;
    float rv[12];
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        u32 ic = ic_base + wid * 4u + c;
        if (ic < IC && iw0_ok) {
            const u8 * sc = src_b + (u64)ic * s_nb2 + (u64)(u32)iw0 * 4u;
            rv[c * 3u + 0u] = h0_ok ? *(const float *)(sc + roff0) : 0.0f;
            rv[c * 3u + 1u] = h1_ok ? *(const float *)(sc + roff1) : 0.0f;
            rv[c * 3u + 2u] = h2_ok ? *(const float *)(sc + roff2) : 0.0f;
        } else {
            rv[c * 3u + 0u] = 0.0f; rv[c * 3u + 1u] = 0.0f; rv[c * 3u + 2u] = 0.0f;
        }
    }
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        u32 ci = wid * 4u + c;
        lds_in[(ci * 3u + 0u) * 35u + lx] = rv[c * 3u + 0u];
        lds_in[(ci * 3u + 1u) * 35u + lx] = rv[c * 3u + 1u];
        lds_in[(ci * 3u + 2u) * 35u + lx] = rv[c * 3u + 2u];
    }
    if (lx < 2u) {
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 ci = wid * 4u + c;
            u32 ic = ic_base + ci;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            if (ic < IC && iw_hi_ok) {
                const u8 * sc = src_b + (u64)ic * s_nb2 + (u64)(u32)iw_hi * 4u;
                v0 = h0_ok ? *(const float *)(sc + roff0) : 0.0f;
                v1 = h1_ok ? *(const float *)(sc + roff1) : 0.0f;
                v2 = h2_ok ? *(const float *)(sc + roff2) : 0.0f;
            }
            lds_in[(ci * 3u + 0u) * 35u + 32u + lx] = v0;
            lds_in[(ci * 3u + 1u) * 35u + 32u + lx] = v1;
            lds_in[(ci * 3u + 2u) * 35u + 32u + lx] = v2;
        }
    }
    BARRIER();
    const u32 c_rem = IC - ic_base;
    const u32 c_cnt = c_rem < 32u ? c_rem : 32u;
    const u32 k_cnt = c_cnt * 9u;
    const u32 k_g0 = ic_base * 9u;
    #define W10B_K3_OFF_(KL, OVAR) do { \
        u32 ci_ = ((KL) * 7282u) >> 16; \
        u32 rm_ = (KL) - ci_ * 9u; \
        u32 ky_ = (rm_ >= 6u) ? 2u : (rm_ >= 3u ? 1u : 0u); \
        u32 kx_ = rm_ - ky_ * 3u; \
        (OVAR) = (ci_ * 3u + ky_) * 35u + kx_; \
    } while (0)
    if (c_cnt == 32u && dtype == 0u && (((u64)dst | d_nb1 | d_nb2 | d_nb3) & 15ull) == 0ull) {
        u8 * dst_oh = dst + (u64)oh * d_nb2 + (u64)b * d_nb3 + (u64)k_g0 * 4u;
        const u32 ow_w0 = ow_base + wid * 4u;
        const bool ow_full = (ow_w0 + 4u <= OW);
        #pragma unroll
        for (u32 s = 0u; s < 9u; ++s) {
            u32 idx = s * 32u + lx;
            u32 r_l = (idx * 911u) >> 16;
            u32 q_l = idx - r_l * 72u;
            u32 ow_l = wid * 4u + r_l;
            if (ow_full || (ow_base + ow_l < OW)) {
                u32 kl0 = q_l * 4u;
                u32 o0, o1, o2, o3;
                W10B_K3_OFF_(kl0 + 0u, o0); W10B_K3_OFF_(kl0 + 1u, o1);
                W10B_K3_OFF_(kl0 + 2u, o2); W10B_K3_OFF_(kl0 + 3u, o3);
                f32x4 v = {lds_in[o0 + ow_l], lds_in[o1 + ow_l], lds_in[o2 + ow_l], lds_in[o3 + ow_l]};
                __builtin_nontemporal_store(v, (f32x4 *)(dst_oh + (u64)(ow_base + ow_l) * d_nb1 + (u64)kl0 * 4u));
            }
        }
    } else if (c_cnt == 32u) {
        u8 * dst_oh = dst + (u64)oh * d_nb2 + (u64)b * d_nb3;
        #pragma unroll
        for (u32 s = 0u; s < 9u; ++s) {
            u32 idx = s * 32u + lx;
            u32 r_l = (idx * 911u) >> 16;
            u32 q_l = idx - r_l * 72u;
            u32 ow_l = wid * 4u + r_l;
            u32 ow_w = ow_base + ow_l;
            if (ow_w < OW) {
                u32 kl0 = q_l * 4u;
                u32 o0, o1, o2, o3;
                W10B_K3_OFF_(kl0 + 0u, o0); W10B_K3_OFF_(kl0 + 1u, o1);
                W10B_K3_OFF_(kl0 + 2u, o2); W10B_K3_OFF_(kl0 + 3u, o3);
                u8 * dp = dst_oh + (u64)ow_w * d_nb1;
                if (dtype == 0u) {
                    f32x4 v = {lds_in[o0 + ow_l], lds_in[o1 + ow_l], lds_in[o2 + ow_l], lds_in[o3 + ow_l]};
                    *(f32x4_u *)(dp + (u64)(k_g0 + kl0) * 4u) = v;
                } else {
                    *(u32_u *)(dp + (u64)(k_g0 + kl0) * 2u) = pack_f16x2_(lds_in[o0 + ow_l], lds_in[o1 + ow_l]);
                    *(u32_u *)(dp + (u64)(k_g0 + kl0 + 2u) * 2u) = pack_f16x2_(lds_in[o2 + ow_l], lds_in[o3 + ow_l]);
                }
            }
        }
    } else {
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            u32 ow_l = wid * 4u + r;
            u32 ow_w = ow_base + ow_l;
            if (ow_w < OW) {
                u8 * dp = dst + (u64)ow_w * d_nb1 + (u64)oh * d_nb2 + (u64)b * d_nb3;
                for (u32 kl = lx; kl < k_cnt; kl += 32u) {
                    u32 off;
                    W10B_K3_OFF_(kl, off);
                    float v = lds_in[off + ow_l];
                    if (dtype == 0u) ((float *)dp)[k_g0 + kl] = v;
                    else ((u16 *)dp)[k_g0 + kl] = f32_to_fp16(v);
                }
            }
        }
    }
    #undef W10B_K3_OFF_
""", occ8_256))

    return out

# === WAVE-10B KERNELS END ===


# === WAVE-11A LARGE-UBATCH (2048/4096/8192+) KERNELS START ===
def emit_wave11a_large_ubatch_kernels():
    out = []

    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w11_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w11_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
}
static inline u16 w11_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 2);
}
static inline u32 w11_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
}
static inline float w11_ld_slc_f32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { u32 u; float f; } v;
    v.u = (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
    return v.f;
}
""")
    # All 8 wave11a BN=64/128 kernels removed (-8; routed to universal k_moe_wmma_64_{glu,down_wsum}_{q8_0,rare}); keep w11_* helpers for w12
    return out


    # 2. Wave-11A (Polished): Shared-LDS BK=64 MoE Fused SwiGLU & Down+WSum (BN=64 & BN=128, bx=256)
    #    - 6-inst IEEE-754 magic w9b_pack_q8_ / w9b_pack_q4_{lo,hi}_ (4x fewer VALU ops!)
    #    - Adaptive MALL-aware SLC (aux=2 GL1-cached / MALL-bypass when cold vs aux=0 MALL-cached)
    #    - 8-thread contiguous row coalescing (g8=0..7 = 68 B/row Q8_0!), 4-pass load/WMMA/pack overlap!
    #    - down_wsum_{64,128}: BM=128, BN={64,128}, BK=64, 24/32 KB LDS (2 WGs/CU)
    #    - swiglu_{64,128}:    BM=64,  BN={64,128}, BK=64, 24/32 KB LDS (2 WGs/CU)
    def _w11_a_pass(tname, BM, stride_r, ptr_nm, rsrc_nm, slc_nm, nb1_nm, pfx="ta_"):
        if tname == "f16":
            row_bytes = "(u64)k * 2u"
            decl = f"u32x4 {pfx}v;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 rloc = sr0 + {p * stride_r}u;
                const u32 row = m0 + rloc;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb) {{
                    const u64 bo_ = (u64)rloc * {nb1_nm} + (u64)k0 * 2u;
                    {pfx}v = {slc_nm} ? w11_ld_slc_b128_({rsrc_nm}, (u32)bo_) : *(const u32x4 *)({ptr_nm} + bo_);
                }} else {{
                    union {{ u32x4 v; f16 f[8]; }} cv_;
                    const u16 * ap = (const u16 *)({ptr_nm} + (u64)rloc * {nb1_nm});
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {{
                        f16 v = (f16)0.0f;
                        if (row < n && k0 + j < k) {{ union {{ u16 u; f16 f; }} h; h.u = ap[k0 + j]; v = h.f; }}
                        cv_.f[j] = v;
                    }}
                    {pfx}v = cv_.v;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"            {dst_var} = {pfx}v;"
            return row_bytes, decl, load_p, pack_p

        if tname == "bf16":
            row_bytes = "(u64)k * 2u"
            decl = f"u32x4 {pfx}v;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 rloc = sr0 + {p * stride_r}u;
                const u32 row = m0 + rloc;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb) {{
                    const u64 bo_ = (u64)rloc * {nb1_nm} + (u64)k0 * 2u;
                    {pfx}v = {slc_nm} ? w11_ld_slc_b128_({rsrc_nm}, (u32)bo_) : *(const u32x4 *)({ptr_nm} + bo_);
                }} else {{
                    union {{ u32x4 v; u16 u[8]; }} cv_;
                    const u16 * ap = (const u16 *)({ptr_nm} + (u64)rloc * {nb1_nm});
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) cv_.u[j] = (row < n && k0 + j < k) ? ap[k0 + j] : 0u;
                    {pfx}v = cv_.v;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"            {dst_var} = {pfx}v;"
            return row_bytes, decl, load_p, pack_p

        if tname == "q8_0":
            row_bytes = "(u64)(k >> 5) * 34u"
            decl = f"u16 {pfx}d; u32 {pfx}q0, {pfx}q1;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 rloc = sr0 + {p * stride_r}u;
                const u32 row = m0 + rloc;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 off = (g8 & 3u) * 8u;
                    const u64 bo_ = (u64)rloc * {nb1_nm} + (u64)bi * 34u;
                    if ({slc_nm}) {{
                        {pfx}d  = w11_ld_slc_b16_({rsrc_nm}, (u32)bo_);
                        {pfx}q0 = w11_ld_slc_b32_({rsrc_nm}, (u32)bo_ + 2u + off);
                        {pfx}q1 = w11_ld_slc_b32_({rsrc_nm}, (u32)bo_ + 6u + off);
                    }} else {{
                        const u8 * blkp = {ptr_nm} + bo_;
                        {pfx}d  = *(const u16_u *)blkp;
                        {pfx}q0 = *(const u32_u *)(blkp + 2u + off);
                        {pfx}q1 = *(const u32_u *)(blkp + 6u + off);
                    }}
                }} else {{
                    {pfx}d = 0u; {pfx}q0 = 0u; {pfx}q1 = 0u;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = {pfx}d;
                f16x2 d2 = {{hd.f, hd.f}};
                u32x2 p0 = w9b_pack_q8_({pfx}q0, d2), p1 = w9b_pack_q8_({pfx}q1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return row_bytes, decl, load_p, pack_p

        # q4_0
        row_bytes = "(u64)(k >> 5) * 18u"
        decl = f"u16 {pfx}d; u32 {pfx}q0, {pfx}q1;"
        def load_p(p, kb):
            return f"""
            {{
                const u32 rloc = sr0 + {p * stride_r}u;
                const u32 row = m0 + rloc;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 boff = (g8 & 1u) * 8u;
                    const u64 bo_ = (u64)rloc * {nb1_nm} + (u64)bi * 18u;
                    if ({slc_nm}) {{
                        {pfx}d  = w11_ld_slc_b16_({rsrc_nm}, (u32)bo_);
                        {pfx}q0 = w11_ld_slc_b32_({rsrc_nm}, (u32)bo_ + 2u + boff);
                        {pfx}q1 = w11_ld_slc_b32_({rsrc_nm}, (u32)bo_ + 6u + boff);
                    }} else {{
                        const u8 * blkp = {ptr_nm} + bo_;
                        {pfx}d  = *(const u16_u *)blkp;
                        {pfx}q0 = *(const u32_u *)(blkp + 2u + boff);
                        {pfx}q1 = *(const u32_u *)(blkp + 6u + boff);
                    }}
                }} else {{
                    {pfx}d = 0u; {pfx}q0 = 0u; {pfx}q1 = 0u;
                }}
            }}"""
        def pack_p(p, kb, dst_var):
            return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = {pfx}d;
                f16x2 d2 = {{hd.f, hd.f}};
                u32x2 p0 = (g8 & 2u) ? w9b_pack_q4_hi_({pfx}q0, d2) : w9b_pack_q4_lo_({pfx}q0, d2);
                u32x2 p1 = (g8 & 2u) ? w9b_pack_q4_hi_({pfx}q1, d2) : w9b_pack_q4_lo_({pfx}q1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
        return row_bytes, decl, load_p, pack_p

    def _w11_b_load(p, kb, dst_var):
        return f"""
            {{
                const u32 tok = sr0 + {p * 32}u;
                const u32 k0 = {kb} + g8 * 8u;
                {dst_var} = (n_full || tok < m) ? *(const u32x4 *)(b_b + (u64)tok * b_nb1 + (u64)k0 * 2u) : (u32x4){{0,0,0,0}};
            }}"""

    # 2A: Shared-LDS MoE Down+WSum (BM=128, BN=64 or 128, BK=64, bx=256, 24/32 KB LDS -> 2 WGs/CU!)
    def _emit_w11_moe_down(tname, bn):
        is_fp16_dual = (tname == "f16bf16")
        a_tname = "f16" if is_fp16_dual else tname
        ntiles_w = 2 if bn == 64 else 4
        n_passes_b = 2 if bn == 64 else 4
        row_bytes, a_decl, a_load, a_pack = _w11_a_pass(a_tname, 128, 32, "a_tile", "rsrc_a", "use_slc_a", "a_nb1", "ta_")
        acc_i = "\n".join(f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(ntiles_w) for tm in range(2))
        def sl64_one(ks_v, is_bf_v):
            vt = "i16x16" if is_bf_v else "f16x16"
            lf = "lds_load_i16x16_bk64_" if is_bf_v else "lds_load_f16x16_bk64_"
            wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf_v else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
            ls = [
                f"            {vt} fa0 = {lf}(lds_a, wm * 32u + lane_rc, {ks_v}u);",
                f"            {vt} fa1 = {lf}(lds_a, wm * 32u + 16u + lane_rc, {ks_v}u);",
                f"            {vt} fb_cur = {lf}(lds_b, n_base + lane_rc, {ks_v}u);",
            ]
            for tn in range(ntiles_w):
                if tn + 1 < ntiles_w:
                    ls.append(f"            {vt} fb_nxt_{tn} = {lf}(lds_b, n_base + {(tn+1)*16}u + lane_rc, {ks_v}u);")
                ls.append("            __builtin_amdgcn_s_setprio(1);")
                ls.append(f"            acc_{tn}_0 = {wi}(fb_cur, fa0, acc_{tn}_0);")
                ls.append(f"            acc_{tn}_1 = {wi}(fb_cur, fa1, acc_{tn}_1);")
                ls.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < ntiles_w:
                    ls.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(ls)
        def sl64(ks_v):
            if is_fp16_dual:
                return f"            if (uni_u32_(is_bf16)) {{\n{sl64_one(ks_v, True)}\n            }} else {{\n{sl64_one(ks_v, False)}\n            }}"
            return sl64_one(ks_v, tname == "bf16")
        cm_a = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl*64u + (g8 ^ ((rl >> 1) & 7u))*8u) = pa{p}; }}" for p in range(4))
        cm_b = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl*64u + (g8 ^ ((rl >> 1) & 7u))*8u) = pb{p}; }}" for p in range(n_passes_b))
        pb_decls = ", ".join(f"pb{p}" for p in range(n_passes_b))
        pro_lines = []
        inter_lines = []
        for p in range(4):
            bl0 = _w11_b_load(p, "kbase0", f"pb{p}") if p < n_passes_b else ""
            bln = _w11_b_load(p, "kbase_nxt", f"pb{p}") if p < n_passes_b else ""
            pro_lines.append(a_load(p, "kbase0") + "\n" + a_pack(p, "kbase0", f"pa{p}") + bl0)
            inter_lines.append(a_load(p, "kbase_nxt") + bln + "\n            {\n" + sl64(p*16) + "\n            }\n" + a_pack(p, "kbase_nxt", f"pa{p}"))
        epi = "\n".join(f"            {{\n{sl64(p*16)}\n            }}" for p in range(4))
        epi_sts = []
        for tm in range(2):
            epi_sts.append(f"        {{ const u32 row = m0 + wm * 32u + {tm*16}u + lane_rc;")
            epi_sts.append("          if (row < n) { const u64 roff = (u64)row * c_nb0;")
            for tn in range(ntiles_w):
                epi_sts.append(f"""            if (n_base + {tn*16}u < m) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = n_base + {tn*16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        __builtin_amdgcn_global_atomic_fadd_f32(
                            (__attribute__((address_space(1))) float *)(c + roff + (u64)lds_tk[tok] * c_nb1),
                            acc_{tn}_{tm}[ii] * lds_pr[tok]);
                    }}
                }}
            }}""")
            epi_sts.append("          } }")
        params = [
            "const u8 * as", "const u8 * b_pad", "const u8 * probs",
            "__attribute__((address_space(1))) u8 * c",
            "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
            "u32 n", "u32 k", "u32 m_tiles", "u32 flags",
            "u64 a_nb1", "u64 a_nb2", "u64 b_nb1",
            "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        ]
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[128 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[{bn} * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= ((const __attribute__((address_space(1))) u32 *)meta)[0]) return;
    const u32 exp_id  = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 0u];
    const u32 t_start = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 1u];
    const u32 m       = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u32 m0 = m_tile * 128u;
    const u32 valid_rows = (m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u;
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1 + row_bytes) : 0u;
    const bool use_slc_a = ((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL);
    const u8 * a_tile = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_a = w11_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);
    const u8 * b_b = b_pad + (u64)t_start * b_nb1;
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 n_base = wn * {bn // 2}u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m0 + 128u <= n);
    const bool n_full = (m >= {bn}u);
{acc_i}
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 {pb_decls};
        {a_decl}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
{chr(10).join(pro_lines)}
{cm_a}
{cm_b}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
{chr(10).join(inter_lines)}
            BARRIER();
{cm_a}
{cm_b}
            BARRIER();
        }}
        {{
{epi}
        }}
    }}
    BARRIER();
    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b;
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn}u);
        if (tid < m) {{
            u32 pair = ((const __attribute__((address_space(1))) u32 *)sorted_pairs)[t_start + tid];
            u32 sl = pair & 0xffffu;
            u32 tk = pair >> 16;
            lds_tk[tid] = tk;
            lds_pr[tid] = *(const __attribute__((address_space(1))) float *)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
        }}
        BARRIER();
{chr(10).join(epi_sts)}
    }}
"""
        return emit_kernel(f"k_wmma_moe_{bn}_down_wsum_{tname}", params + (["u32 is_bf16"] if is_fp16_dual else []), body,
                           attrs="amdgpu_flat_work_group_size(256, 256)")

    # 2B: Shared-LDS MoE Gate+Up+SwiGLU (BM=64, BN=64 or 128, BK=64, bx=256, 24/32 KB LDS -> 2 WGs/CU!)
    def _emit_w11_moe_swiglu(tname, bn):
        is_fp16_dual = (tname == "f16bf16")
        a_tname = "f16" if is_fp16_dual else tname
        ntiles_w = 2 if bn == 64 else 4
        n_passes_b = 2 if bn == 64 else 4
        row_bytes, ag_decl, ag_load, ag_pack = _w11_a_pass(a_tname, 64, 32, "ag_tile", "rsrc_ag", "use_slc_ag", "ag_nb1", "tg_")
        _, au_decl, au_load, au_pack = _w11_a_pass(a_tname, 64, 32, "au_tile", "rsrc_au", "use_slc_au", "au_nb1", "tu_")
        acc_i = "\n".join(
            f"    f32x8 acc_g{tn} = {{0,0,0,0,0,0,0,0}}, acc_u{tn} = {{0,0,0,0,0,0,0,0}};"
            for tn in range(ntiles_w))
        def sl64sw_one(ks_v, is_bf_v):
            vt = "i16x16" if is_bf_v else "f16x16"
            lf = "lds_load_i16x16_bk64_" if is_bf_v else "lds_load_f16x16_bk64_"
            wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf_v else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
            ls = [
                f"            {vt} fg = {lf}(lds_ag, wm * 16u + lane_rc, {ks_v}u);",
                f"            {vt} fu = {lf}(lds_au, wm * 16u + lane_rc, {ks_v}u);",
                f"            {vt} fb_cur = {lf}(lds_b, n_base + lane_rc, {ks_v}u);",
            ]
            for tn in range(ntiles_w):
                if tn + 1 < ntiles_w:
                    ls.append(f"            {vt} fb_nxt_{tn} = {lf}(lds_b, n_base + {(tn+1)*16}u + lane_rc, {ks_v}u);")
                ls.append("            __builtin_amdgcn_s_setprio(1);")
                ls.append(f"            acc_g{tn} = {wi}(fb_cur, fg, acc_g{tn});")
                ls.append(f"            acc_u{tn} = {wi}(fb_cur, fu, acc_u{tn});")
                ls.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < ntiles_w:
                    ls.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(ls)
        def sl64sw(ks_v):
            if is_fp16_dual:
                return f"            if (uni_u32_(is_bf16)) {{\n{sl64sw_one(ks_v, True)}\n            }} else {{\n{sl64sw_one(ks_v, False)}\n            }}"
            return sl64sw_one(ks_v, tname == "bf16")
        cm_a = "\n".join(
            f"            {{ u32 rl = sr0 + {p*32}u; u32 co = (g8 ^ ((rl >> 1) & 7u)) * 8u;\n"
            f"              *(__attribute__((address_space(3))) u32x4 *)(lds_ag + rl*64u + co) = pg{p};\n"
            f"              *(__attribute__((address_space(3))) u32x4 *)(lds_au + rl*64u + co) = pu{p}; }}"
            for p in range(2))
        cm_b = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl*64u + (g8 ^ ((rl >> 1) & 7u))*8u) = pb{p}; }}" for p in range(n_passes_b))
        pb_decls = ", ".join(f"pb{p}" for p in range(n_passes_b))
        pro_lines = [
            ag_load(0, "kbase0") + "\n" + ag_pack(0, "kbase0", "pg0"),
            au_load(0, "kbase0") + "\n" + au_pack(0, "kbase0", "pu0"),
            ag_load(1, "kbase0") + "\n" + ag_pack(1, "kbase0", "pg1"),
            au_load(1, "kbase0") + "\n" + au_pack(1, "kbase0", "pu1"),
        ] + [_w11_b_load(p, "kbase0", f"pb{p}") for p in range(n_passes_b)]
        inter_specs = [
            (0, ag_load(0, "kbase_nxt"), ag_pack(0, "kbase_nxt", "pg0")),
            (1, au_load(0, "kbase_nxt"), au_pack(0, "kbase_nxt", "pu0")),
            (2, ag_load(1, "kbase_nxt"), ag_pack(1, "kbase_nxt", "pg1")),
            (3, au_load(1, "kbase_nxt"), au_pack(1, "kbase_nxt", "pu1")),
        ]
        inter_lines = []
        for p, al_s, ap_s in inter_specs:
            bln = _w11_b_load(p, "kbase_nxt", f"pb{p}") if p < n_passes_b else ""
            inter_lines.append(al_s + bln + "\n            {\n" + sl64sw(p*16) + "\n            }\n" + ap_s)
        epi = "\n".join(f"            {{\n{sl64sw(p*16)}\n            }}" for p in range(4))
        epi_loops = []
        for tn in range(ntiles_w):
            epi_loops.append(f"""            if (n_base + {tn*16}u < m) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = n_base + {tn*16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        u32 pair = lds_pr[tok];
                        *(__attribute__((address_space(1))) float *)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) =
                            silu_f32_(acc_g{tn}[ii]) * acc_u{tn}[ii];
                    }}
                }}
            }}""")
        params = [
            "const u8 * ag", "const u8 * au", "const u8 * b_pad", "u8 * c",
            "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
            "u32 n", "u32 k", "u32 m_tiles", "u32 flags",
            "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2", "u64 b_nb1",
            "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        ]
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_ag[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_au[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[{bn} * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= ((const __attribute__((address_space(1))) u32 *)meta)[0]) return;
    const u32 exp_id  = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 0u];
    const u32 t_start = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 1u];
    const u32 m       = ((const __attribute__((address_space(1))) u32 *)tile_desc)[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u32 m0 = m_tile * 64u;
    const u32 valid_rows = (m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u;
    const u64 row_bytes  = {row_bytes};
    const u64 ag_tile_sz = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * ag_nb1 + row_bytes) : 0u;
    const u64 au_tile_sz = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * au_nb1 + row_bytes) : 0u;
    const bool use_slc_ag = ((flags & 1u) != 0u) && (ag_tile_sz > 0u) && (ag_tile_sz <= 0x7fffffffULL);
    const bool use_slc_au = ((flags & 1u) != 0u) && (au_tile_sz > 0u) && (au_tile_sz <= 0x7fffffffULL);
    const u8 * ag_tile = ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1;
    const u8 * au_tile = au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_ag = w11_buf_rsrc_(ag_tile, use_slc_ag ? (u32)ag_tile_sz : 0u);
    const __amdgpu_buffer_rsrc_t rsrc_au = w11_buf_rsrc_(au_tile, use_slc_au ? (u32)au_tile_sz : 0u);
    const u8 * b_b  = b_pad + (u64)t_start * b_nb1;
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 n_base = wn * {bn // 2}u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m0 + 64u <= n);
    const bool n_full = (m >= {bn}u);
{acc_i}
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        u32x4 pg0, pg1, pu0, pu1;
        u32x4 {pb_decls};
        {ag_decl}
        {au_decl}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
{chr(10).join(pro_lines)}
{cm_a}
{cm_b}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
{chr(10).join(inter_lines)}
            BARRIER();
{cm_a}
{cm_b}
            BARRIER();
        }}
        {{
{epi}
        }}
    }}
    BARRIER();
    {{
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b;
        if (tid < m) lds_pr[tid] = ((const __attribute__((address_space(1))) u32 *)sorted_pairs)[t_start + tid];
        BARRIER();
        const u32 row = m0 + wm * 16u + lane_rc;
        if (row < n) {{
            const u64 roff = (u64)row * c_nb0;
{chr(10).join(epi_loops)}
        }}
    }}
"""
        return emit_kernel(f"k_wmma_moe_swiglu_{bn}_{tname}", params + (["u32 is_bf16"] if is_fp16_dual else []), body,
                           attrs="amdgpu_flat_work_group_size(256, 256)")

    # Drop 4 dead BN=64 q8_0/q4_0 (deferred to universal k_moe_wmma_64_*); merge bf16/f16 -> f16bf16 (16 -> 8)
    for bn in (64, 128):
        out.append(_emit_w11_moe_swiglu("f16bf16", bn))
        out.append(_emit_w11_moe_down("f16bf16", bn))
    for tname in ("q8_0", "q4_0"):
        out.append(_emit_w11_moe_swiglu(tname, 128))
        out.append(_emit_w11_moe_down(tname, 128))

    return out

# === WAVE-12 CONV_TRANSPOSE_2D & IM2COL KERNELS END ===

# === WAVE-12 12_moe_decode ===
# === WAVE-12 DECODE MOE Q8_0, K-QUANT DOWN/MV & ROUTER KERNELS START ===
def emit_w12_decode_moe_q8_and_lmhead_kernels():
    out = []
    occ16_128     = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    occ16_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"
    occ16_64_flex = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(1, 16)"

    # Wave-12 local RDNA 3.5 helpers (strictly w12_dml_-prefixed, explicit address_space(1) -> 0 flat_*)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8    * w12_dml_cu8_p;
typedef       __attribute__((address_space(1))) u8    * w12_dml_u8_p;
typedef const __attribute__((address_space(1))) float * w12_dml_cf32_p;
typedef       __attribute__((address_space(1))) float * w12_dml_f32_p;
typedef const __attribute__((address_space(1))) f32x4 * w12_dml_cf32x4_p;
typedef const __attribute__((address_space(1))) i32   * w12_dml_ci32_p;
typedef       __attribute__((address_space(1))) i32   * w12_dml_i32_p;
typedef const __attribute__((address_space(1))) u32   * w12_dml_cu32_p;
typedef       __attribute__((address_space(1))) u32   * w12_dml_u32_p;
typedef const __attribute__((address_space(1))) u16   * w12_dml_cu16_p;
typedef int w12_dml_i32x2 __attribute__((ext_vector_type(2)));
typedef int w12_dml_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w12_dml_buf_rsrc_(w12_dml_cu8_p p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_dml_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_dml_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x2 w12_dml_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_dml_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32 w12_dml_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w12_dml_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline float w12_dml_ld_glc_f32_(w12_dml_cf32_p p) {
    float v;
    __asm__ volatile("global_load_b32 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(v) : "v"(p) : "memory");
    return v;
}
static inline void w12_dml_ld_glc_f32x8_(w12_dml_cf32_p p, f32x4 * o0, f32x4 * o1) {
    f32x4 a, b;
    __asm__ volatile(
        "global_load_b128 %0, %2, off glc\n\t"
        "global_load_b128 %1, %3, off glc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(b)
        : "v"((w12_dml_cf32x4_p)(p)),
          "v"((w12_dml_cf32x4_p)(p + 4u))
        : "memory");
    *o0 = a;
    *o1 = b;
}
static inline float w12_dml_dot16_i8_f32x4_(u32x4 q, f32x4 v0, f32x4 v1, f32x4 v2, f32x4 v3) {
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, v0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, v1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, v2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, v3);
    float bsum = (v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]);
    return s - 128.0f * bsum;
}
static inline float w12_dml_warp_sum16_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
}
static inline void w12_dml_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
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
static inline float w12_dml_zip3_dot8_(
    u32x2 sm, u32 ex_raw, u32 pal_v,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, w12_dml_cu8_p esc_tile,
    f32x4 ba, f32x4 bb)
{
    u32 lo = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    u32 hi = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 e0 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 << 2)  & 0x1cu), (int)pal_v);
    u32 e1 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 1)  & 0x1cu), (int)pal_v);
    u32 e2 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 4)  & 0x1cu), (int)pal_v);
    u32 e3 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 7)  & 0x1cu), (int)pal_v);
    u32 e4 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 10) & 0x1cu), (int)pal_v);
    u32 e5 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 13) & 0x1cu), (int)pal_v);
    u32 e6 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 16) & 0x1cu), (int)pal_v);
    u32 e7 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex24 >> 19) & 0x1cu), (int)pal_v);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 m0 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            u32 m1 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            u32 m2 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            u32 m3 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            u32 m4 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            u32 m5 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            u32 m6 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            u32 m7 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            u32 c1 = (u32)__builtin_popcount(m0);
            u32 c2 = c1 + (u32)__builtin_popcount(m1);
            u32 c3 = c2 + (u32)__builtin_popcount(m2);
            u32 c4 = c3 + (u32)__builtin_popcount(m3);
            u32 c5 = c4 + (u32)__builtin_popcount(m4);
            u32 c6 = c5 + (u32)__builtin_popcount(m5);
            u32 c7 = c6 + (u32)__builtin_popcount(m6);
            u32 r0 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m0, 0u) & 31u) * 4u), (int)esc_b);
            u32 r1 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m1, c1) & 31u) * 4u), (int)esc_b);
            u32 r2 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m2, c2) & 31u) * 4u), (int)esc_b);
            u32 r3 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m3, c3) & 31u) * 4u), (int)esc_b);
            u32 r4 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m4, c4) & 31u) * 4u), (int)esc_b);
            u32 r5 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m5, c5) & 31u) * 4u), (int)esc_b);
            u32 r6 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m6, c6) & 31u) * 4u), (int)esc_b);
            u32 r7 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m7, c7) & 31u) * 4u), (int)esc_b);
            e0 = (is7 & 0x000001u) ? (r0 << 23) : e0;
            e1 = (is7 & 0x000008u) ? (r1 << 23) : e1;
            e2 = (is7 & 0x000040u) ? (r2 << 23) : e2;
            e3 = (is7 & 0x000200u) ? (r3 << 23) : e3;
            e4 = (is7 & 0x001000u) ? (r4 << 23) : e4;
            e5 = (is7 & 0x008000u) ? (r5 << 23) : e5;
            e6 = (is7 & 0x040000u) ? (r6 << 23) : e6;
            e7 = (is7 & 0x200000u) ? (r7 << 23) : e7;
        } else {
            u32 cur = 0u, m;
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            if (m) { if (is7 & 0x000001u) e0 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            if (m) { if (is7 & 0x000008u) e1 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            if (m) { if (is7 & 0x000040u) e2 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            if (m) { if (is7 & 0x000200u) e3 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            if (m) { if (is7 & 0x001000u) e4 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            if (m) { if (is7 & 0x008000u) e5 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            if (m) { if (is7 & 0x040000u) e6 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            if (m) { if (is7 & 0x200000u) e7 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    float r = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
            + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    return r + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
             + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}
""")

    # -------------------------------------------------------------------------
    # 1A) MoE Gate+Up+SwiGLU Q8_0 (k == 2048, n_tokens == 1, n_slots <= 65535):
    #     - 8 KiB conflict-free XOR-swizzled lds_b[512] (sw(i) = i ^ ((i>>3)&7))
    #     - Decoupled lgkmcnt (LDS b) vs vmcnt (SLC=1 weight prefetch) -> TRUE vmcnt(4) overlap!
    #     - 2D grid (gx=grid_for(n,4), gy=n_slots): 0 prologue divisions!
    #     - 2-half v0/v1 staging (~46 VGPRs -> 16 waves/SIMD = 32 waves/CU!) + DPP reduce!
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # 2A) MoE Down + Prob Weighting + Slot Reduction Q8_0 (k == 512, n >= 256):
    #     - Replaces DLC=1 k_mm_id_down_wsum_r2_q8_0_nt with safe SLC=1, DLC=0!
    #     - 32 lanes/row (100% contiguous 544B bursts), 2 rows/warp (shared bf + bs128), bx=64 -> gx=512!
    #     - 2 scalar buffer descriptors r0/r1 (zero a_nb1 stride limit, invariant off_d/off_q)!
    #     - Continuous 1-slot-ahead VMEM-FIFO [W_c, B_c, W_n] -> s_waitcnt vmcnt(4) across all slots!
    # -------------------------------------------------------------------------
    # k_mm_id_down_wsum_r2_q8_0_slc removed (-1; routed to universal k_moe_down_wsum_m1_q8_0)

    # -------------------------------------------------------------------------
    # 2C) Software-Pipelined SLC=1 MoE Down+WSum K-Quants (Q4_K, Q5_K, Q6_K; k == 512, bx=64 -> gx=512!):
    #     - Adds MISSING SLC=1 for Q4_K + upgrades Wave-7 Q5_K/Q6_K with 1-slot-ahead VMEM-FIFO pipeline!
    #     - Branchless scale unpack + DPP-16 reduce + zero flat_*!
    # k_mm_id_down_wsum_r2_{q4_k,q5_k,q6_k}_slc removed (superseded by k_moe_down_wsum_m1_*; q8_0 kept!)

    # -------------------------------------------------------------------------
    # 3) Fused HC_DOWN Q8_0 (bx=128, 4-warp Split-K, true VMEM-FIFO vmcnt(2) pipeline!):
    #    - 2x waves/CU vs k_mv_sk2_p_hc_down_q8_0_slc (24-28 waves/CU vs 12-14 -> fixes 20-CU tail!)
    #    - Fixes k_mv_sk2_p_hc_down_q8_0_slc's vmcnt(0) stall via [W_c, B_c, W_n] FIFO ordering!
    #    - Safe SLC=1, DLC=0 + DPP reduce + ~42 VGPRs!
    # -------------------------------------------------------------------------
    w12_hcd_params = [
        "w12_dml_cu8_p a", "w12_dml_cu8_p b", "w12_dml_f32_p scale_dst", "w12_dml_f32_p silu_dst",
        "u32 n", "u32 k", "u32 silu_n", "float sc", "float bias", "u64 a_nb1"
    ]
    out.append(emit_kernel("k_mv_sk4_p_hc_down_q8_0_slc", w12_hcd_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 bi_l    = lane >> 1;
    const u32 g2      = lane & 1u;
    const u32 q_add   = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    w12_dml_cu8_p arow = a + (u64)row * a_nb1;
    __amdgpu_buffer_rsrc_t r_a = w12_dml_buf_rsrc_(arow, nblocks * 34u);
    w12_dml_cf32_p bf = (w12_dml_cf32_p)b;
    float acc = 0.0f;
    if (wid < nsteps) {
        u32 b_c   = wid * 16u + bi_l;
        u32 off_c = b_c * 34u;
        u16   d_c = w12_dml_ld_slc_b16_(r_a, off_c);
        u32x4 q_c = w12_dml_ld_slc_b128_(r_a, off_c + q_add);
        w12_dml_cf32x4_p bp_c = (w12_dml_cf32x4_p)(bf + b_c * 32u + g2 * 16u);
        f32x4 v0 = bp_c[0], v1 = bp_c[1], v2 = bp_c[2], v3 = bp_c[3];
        #pragma clang loop unroll(disable)
        for (u32 s_n = wid + 4u; ; s_n += 4u) {
            bool has_n = (s_n < nsteps);
            u16   d_n = 0u;
            u32x4 q_n = {0u, 0u, 0u, 0u};
            u32   b_n = 0u;
            if (has_n) {
                b_n = s_n * 16u + bi_l;
                u32 off_n = b_n * 34u;
                d_n = w12_dml_ld_slc_b16_(r_a, off_n);
                q_n = w12_dml_ld_slc_b128_(r_a, off_n + q_add);
            }
            __builtin_amdgcn_sched_barrier(0);
            acc += fp16_to_f32(d_c) * w12_dml_dot16_i8_f32x4_(q_c, v0, v1, v2, v3);
            if (!has_n) break;
            w12_dml_cf32x4_p bp_n = (w12_dml_cf32x4_p)(bf + b_n * 32u + g2 * 16u);
            v0 = bp_n[0]; v1 = bp_n[1]; v2 = bp_n[2]; v3 = bp_n[3];
            d_c = d_n; q_c = q_n;
        }
    }
    if (wid == 0u) {
        for (u32 b_t = (nsteps << 4) + bi_l; b_t < nblocks; b_t += 16u) {
            u32 off_t = b_t * 34u;
            u16   d_t = w12_dml_ld_slc_b16_(r_a, off_t);
            u32x4 q_t = w12_dml_ld_slc_b128_(r_a, off_t + q_add);
            w12_dml_cf32x4_p bp_t = (w12_dml_cf32x4_p)(bf + b_t * 32u + g2 * 16u);
            acc += fp16_to_f32(d_t) * w12_dml_dot16_i8_f32x4_(q_t, bp_t[0], bp_t[1], bp_t[2], bp_t[3]);
        }
    }
    float ws = w9a_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float val = ((lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3])) * sc + bias;
        scale_dst[row] = val;
        if (row < silu_n) silu_dst[row] = val / (1.0f + fast_expf_(-val));
    }
""", occ16_128))

    # -------------------------------------------------------------------------
    # 4) 40-CU Persistent ZipBF16-3 MoE Router + 0-Barrier 1-Warp Top-K Megakernel
    #    (fuse_kind 34, k == 2048, 8 <= n_exp <= 256, 1 <= k_top <= 16):
    #    - gx = min(40, n_exp), bx = 512 (16 warps/WG = 8 warp pairs = 2 warps/row for 6-7 contiguous rows!)
    #    - 6.4x fewer contending atomics (40 vs 256!) & 6.4x less b global traffic (8 KiB 0-BC lds_b[512]!)
    #    - All 4 tiles/warp issued upfront in ONE SLC=1 burst + skips esc_row loads when ne == 0!
    #    - Zero-barrier 1-warp w12_dml_ld_glc_f32x8_ Softmax + exact tie-broken Top-K epilogue!
    # -------------------------------------------------------------------------
    w12_router_z3_params = [
        "w12_dml_cu8_p zbuf", "w12_dml_cu8_p b", "w12_dml_f32_p logits",
        "w12_dml_i32_p idx_dst", "w12_dml_f32_p probs_dst", "w12_dml_u32_p sync",
        "u32 n_exp", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max",
        "u64 row_stride", "u64 esc_off_byte", "u64 esc_dat_byte"
    ]
    out.append(emit_kernel("k_mega_moe_router_zip3_40cu_k2048_slc", w12_router_z3_params, r"""
    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[512];
    __attribute__((address_space(3), aligned(16))) static float lds_r[16];
    __attribute__((address_space(3))) static u32 lds_last;
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 wg   = uni_u32_(WG_X());

    // Cooperative 0-bank-conflict load of all 2048 floats (512 f32x4) of b into LDS ONCE per CU!
    {
        w12_dml_cf32x4_p bv = (w12_dml_cf32x4_p)b;
        lds_b[tid ^ ((tid >> 3) & 1u)] = bv[tid];
    }
    const u32 r_start = uni_u32_((wg * n_exp) / num_wgs);
    const u32 r_end   = uni_u32_(((wg + 1u) * n_exp) / num_wgs);
    const u32 r_cnt   = uni_u32_(r_end - r_start);
    const u32 pair    = uni_u32_(wid >> 1);
    const u32 half_w  = uni_u32_(wid & 1u);
    BARRIER();

    if (pair < r_cnt) {
        const u32 row   = uni_u32_(r_start + pair);
        const u32 s_rot = uni_u32_((row * 3u) & 7u);
        const u32 s0    = uni_u32_((half_w + s_rot) & 7u);
        const u32 s1    = uni_u32_((s0 + 2u) & 7u);
        const u32 s2    = uni_u32_((s0 + 4u) & 7u);
        const u32 s3    = uni_u32_((s0 + 6u) & 7u);
        const u32 sm_off = lane * 8u;
        const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
        w12_dml_cu8_p arow = zbuf + 256u + (u64)row * row_stride;
        __amdgpu_buffer_rsrc_t rr = w12_dml_buf_rsrc_(arow, 2816u);
        u32 o0 = s0 * 352u, o1 = s1 * 352u, o2 = s2 * 352u, o3 = s3 * 352u;
        // Issue ALL 4 tiles' SLC=1 loads + metadata upfront in one burst!
        u32x2 sm0 = w12_dml_ld_slc_b64_(rr, o0 + sm_off);
        u32   ex0 = w12_dml_ld_slc_b32_(rr, o0 + ex_off);
        u32x2 sm1 = w12_dml_ld_slc_b64_(rr, o1 + sm_off);
        u32   ex1 = w12_dml_ld_slc_b32_(rr, o1 + ex_off);
        u32x2 sm2 = w12_dml_ld_slc_b64_(rr, o2 + sm_off);
        u32   ex2 = w12_dml_ld_slc_b32_(rr, o2 + ex_off);
        u32x2 sm3 = w12_dml_ld_slc_b64_(rr, o3 + sm_off);
        u32   ex3 = w12_dml_ld_slc_b32_(rr, o3 + ex_off);
        const u32 pal_v = (lane < 8u) ? ((w12_dml_cu32_p)zbuf)[lane] : 0u;
        const u32 row_ebase = ((w12_dml_cu32_p)(zbuf + esc_off_byte))[row];
        w12_dml_cu16_p rel_off = (w12_dml_cu16_p)(zbuf + esc_off_byte + (u64)n_exp * 4u) + (u64)row * 9u;
        const u32 ro_v = (lane <= 8u) ? (u32)rel_off[lane] : 0u;

        const u32 eo0 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s0);
        const u32 ne0 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s0 + 1u)) - eo0;
        const u32 eo1 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s1);
        const u32 ne1 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s1 + 1u)) - eo1;
        const u32 eo2 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s2);
        const u32 ne2 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s2 + 1u)) - eo2;
        const u32 eo3 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s3);
        const u32 ne3 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s3 + 1u)) - eo3;
        w12_dml_cu8_p esc_row = zbuf + esc_dat_byte + (u64)row_ebase;
        u32 eb0 = ne0 ? (u32)esc_row[(lane < ne0) ? (eo0 + lane) : eo0] : 0u;
        u32 eb1 = ne1 ? (u32)esc_row[(lane < ne1) ? (eo1 + lane) : eo1] : 0u;
        u32 eb2 = ne2 ? (u32)esc_row[(lane < ne2) ? (eo2 + lane) : eo2] : 0u;
        u32 eb3 = ne3 ? (u32)esc_row[(lane < ne3) ? (eo3 + lane) : eo3] : 0u;

        const u32 w_lo = ((lane * 3u) >> 2) * 4u;
        const u32 w_hi = (w_lo < 92u) ? (w_lo + 4u) : 92u;
        const u32 b_sh = ((lane * 3u) & 3u) * 8u;
        float acc = 0.0f;
        {
            u32 bi = (s0 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm0, ex0, pal_v, w_lo, w_hi, b_sh, ne0, eb0, esc_row + eo0, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s1 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm1, ex1, pal_v, w_lo, w_hi, b_sh, ne1, eb1, esc_row + eo1, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s2 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm2, ex2, pal_v, w_lo, w_hi, b_sh, ne2, eb2, esc_row + eo2, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s3 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm3, ex3, pal_v, w_lo, w_hi, b_sh, ne3, eb3, esc_row + eo3, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        float ws = w9a_warp_sum_dpp_(acc);
        if (lane == 0u) lds_r[wid] = ws;
    }
    BARRIER();
    // All r_cnt <= 7 rows written in parallel by warp 0 threads 0..r_cnt-1, then single atomic!
    if (tid < r_cnt) {
        logits[r_start + tid] = lds_r[tid * 2u] + lds_r[tid * 2u + 1u];
    }
    if (tid == 0u) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 old = __atomic_fetch_add(sync, 1u, __ATOMIC_RELEASE);
        lds_last = (old == num_wgs - 1u) ? 1u : 0u;
    }
    BARRIER();
    if (!lds_last || wid != 0u) return;

    // Last-arriving WG warp 0: ZERO-barrier 1-warp exact Softmax + Top-K + Clamp + Renorm!
    const u32 base = lane * 8u;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (base + 7u < n_exp && (((u64)logits) & 15u) == 0u) {
        f32x4 la, lb;
        w12_dml_ld_glc_f32x8_(logits + base, &la, &lb);
        v0 = la[0] * sm_scale; v1 = la[1] * sm_scale; v2 = la[2] * sm_scale; v3 = la[3] * sm_scale;
        v4 = lb[0] * sm_scale; v5 = lb[1] * sm_scale; v6 = lb[2] * sm_scale; v7 = lb[3] * sm_scale;
    } else {
        v0 = (base + 0u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 0u) * sm_scale) : neg_inf_f();
        v1 = (base + 1u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 1u) * sm_scale) : neg_inf_f();
        v2 = (base + 2u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 2u) * sm_scale) : neg_inf_f();
        v3 = (base + 3u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 3u) * sm_scale) : neg_inf_f();
        v4 = (base + 4u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 4u) * sm_scale) : neg_inf_f();
        v5 = (base + 5u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 5u) * sm_scale) : neg_inf_f();
        v6 = (base + 6u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 6u) * sm_scale) : neg_inf_f();
        v7 = (base + 7u < n_exp) ? (w12_dml_ld_glc_f32_(logits + base + 7u) * sm_scale) : neg_inf_f();
    }
    float gmax = w9a_warp_max_dpp_(fmax_hw_(fmax_hw_(fmax_hw_(v0, v1), fmax_hw_(v2, v3)),
                                            fmax_hw_(fmax_hw_(v4, v5), fmax_hw_(v6, v7))));
    float e0 = (base + 0u < n_exp) ? fast_expf_(v0 - gmax) : 0.0f;
    float e1 = (base + 1u < n_exp) ? fast_expf_(v1 - gmax) : 0.0f;
    float e2 = (base + 2u < n_exp) ? fast_expf_(v2 - gmax) : 0.0f;
    float e3 = (base + 3u < n_exp) ? fast_expf_(v3 - gmax) : 0.0f;
    float e4 = (base + 4u < n_exp) ? fast_expf_(v4 - gmax) : 0.0f;
    float e5 = (base + 5u < n_exp) ? fast_expf_(v5 - gmax) : 0.0f;
    float e6 = (base + 6u < n_exp) ? fast_expf_(v6 - gmax) : 0.0f;
    float e7 = (base + 7u < n_exp) ? fast_expf_(v7 - gmax) : 0.0f;
    float gsum = w9a_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
    float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    v0 = (base + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
    v1 = (base + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
    v2 = (base + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
    v3 = (base + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
    v4 = (base + 4u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
    v5 = (base + 5u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
    v6 = (base + 6u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
    v7 = (base + 7u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();

    float lm = v0; u32 li = base;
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
        float gbv = w9a_warp_max_dpp_(lm);
        u32 mask = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < n_exp);
        u32 win_lane = mask ? (u32)__builtin_ctz(mask) : 0u;
        u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
        if (bi >= n_exp) bi = kt % n_exp;
        if (lane == kt) { out_v = gbv; out_i = bi; }
        psum += gbv;
        if (lane == win_lane && base < n_exp) {
            u32 off = bi - base;
            if      (off == 0u) v0 = neg_inf_f();
            else if (off == 1u) v1 = neg_inf_f();
            else if (off == 2u) v2 = neg_inf_f();
            else if (off == 3u) v3 = neg_inf_f();
            else if (off == 4u) v4 = neg_inf_f();
            else if (off == 5u) v5 = neg_inf_f();
            else if (off == 6u) v6 = neg_inf_f();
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
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (lane < k_top) {
        idx_dst[lane] = (i32)out_i;
        probs_dst[lane] = out_v * inv;
    }
    if (lane == 0u) {
        __atomic_store_n(sync, 0u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
""", attrs="amdgpu_flat_work_group_size(512, 512)"))


    return out

# === WAVE-12 (23_layout_transpose_repeat_norms) KERNELS END ===




# Legacy emit_w12_03_moe_pp512_low_avgt_kernels removed (-11; superseded by Wave 14 k_moe_wmma_64_* + k_moe_group_single)

def emit_w12_04_moe_large_ubatch_kernels():
    out = []

    # Strictly additive, w12_moe_-prefixed helpers (0 flat_* via address_space(1), safe SLC=1/DLC=0 buffer loads)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8 *  w12_moe_cptr_t;
typedef __attribute__((address_space(1))) u8 *        w12_moe_ptr_t;
typedef const __attribute__((address_space(1))) u32 * w12_moe_cu32p_t;
typedef __attribute__((address_space(1))) u32 *       w12_moe_u32p_t;
typedef u32x2 w12_moe_u32x2_u __attribute__((aligned(1)));

static inline __amdgpu_buffer_rsrc_t w12_moe_buf_rsrc_(w12_moe_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_moe_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
}
static inline u32x2 w12_moe_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline u16 w12_moe_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 2);
}
static inline i16x16 w12_moe_lds_load_i16x16_bk32_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; i16x16 v; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.v;
}
static inline u32x2 w12_moe_pack_q6k_(u32 u, f16x2 d2) {
    f16x2 off = {(f16)-1056.0f, (f16)-1056.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){ua.u, ub.u};
}
static inline u32 w12_moe_warp_scan_inc_u32_(u32 v, u32 lane) {
    /* Zero-ds_bpermute DPP wave inclusive scan (4 VALU + 1 SALU readlane, 0 LDS) */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x111, 0xf, 0xf, true);  /* row_shr:1 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x112, 0xf, 0xf, true);  /* row_shr:2 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x114, 0xf, 0xf, true);  /* row_shr:4 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x118, 0xf, 0xf, true);  /* row_shr:8 */
    u32 lo = (u32)__builtin_amdgcn_readlane((int)v, 15);
    return (lane >= 16u) ? (v + lo) : v;
}
""")

    # -------------------------------------------------------------------------
    # 1. Multi-Wave (8 rows/WG, bx=256) 100%-Coalesced MoE Router Top-K F32
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_moe_router_topk_batch_f32",
        ["w12_moe_cptr_t logits", "w12_moe_cptr_t bias", "w12_moe_ptr_t idx_dst", "w12_moe_ptr_t probs_dst",
         "u32 n_exp", "u32 k_top", "u32 n_rows", "float sm_scale", "float clamp_min", "float clamp_max",
         "u64 l_nb1", "u64 i_nb1", "u64 p_nb1"], r"""
    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 row  = uni_u32_(WG_X() * 8u + wid);
    if (row >= n_rows) return;
    const __attribute__((address_space(1))) float * lr = (const __attribute__((address_space(1))) float *)(logits + (u64)row * l_nb1);
    const __attribute__((address_space(1))) float * br = (const __attribute__((address_space(1))) float *)bias;
    __attribute__((address_space(1))) i32 * ir   = (__attribute__((address_space(1))) i32 *)(idx_dst + (u64)row * i_nb1);
    __attribute__((address_space(1))) float * pr = (__attribute__((address_space(1))) float *)(probs_dst + (u64)row * p_nb1);
    const u32 b_lo = lane * 4u;
    const u32 b_hi = 128u + lane * 4u;
    const bool pre_sm = (clamp_min >= 0.0f);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if ((n_exp & 3u) == 0u && (((u64)lr) & 15u) == 0u) {
        if (b_lo < n_exp) {
            f32x4 a = *(const __attribute__((address_space(1))) f32x4 *)(lr + b_lo);
            if (br) {
                if ((((u64)br) & 15u) == 0u) a += *(const __attribute__((address_space(1))) f32x4 *)(br + b_lo);
                else { a[0]+=br[b_lo+0u]; a[1]+=br[b_lo+1u]; a[2]+=br[b_lo+2u]; a[3]+=br[b_lo+3u]; }
            }
            v0 = a[0]; v1 = a[1]; v2 = a[2]; v3 = a[3];
        } else {
            v0 = neg_inf_f(); v1 = neg_inf_f(); v2 = neg_inf_f(); v3 = neg_inf_f();
        }
        if (b_hi < n_exp) {
            f32x4 b = *(const __attribute__((address_space(1))) f32x4 *)(lr + b_hi);
            if (br) {
                if ((((u64)br) & 15u) == 0u) b += *(const __attribute__((address_space(1))) f32x4 *)(br + b_hi);
                else { b[0]+=br[b_hi+0u]; b[1]+=br[b_hi+1u]; b[2]+=br[b_hi+2u]; b[3]+=br[b_hi+3u]; }
            }
            v4 = b[0]; v5 = b[1]; v6 = b[2]; v7 = b[3];
        } else {
            v4 = neg_inf_f(); v5 = neg_inf_f(); v6 = neg_inf_f(); v7 = neg_inf_f();
        }
    } else {
        v0 = (b_lo + 0u < n_exp) ? (lr[b_lo + 0u] + (br ? br[b_lo + 0u] : 0.0f)) : neg_inf_f();
        v1 = (b_lo + 1u < n_exp) ? (lr[b_lo + 1u] + (br ? br[b_lo + 1u] : 0.0f)) : neg_inf_f();
        v2 = (b_lo + 2u < n_exp) ? (lr[b_lo + 2u] + (br ? br[b_lo + 2u] : 0.0f)) : neg_inf_f();
        v3 = (b_lo + 3u < n_exp) ? (lr[b_lo + 3u] + (br ? br[b_lo + 3u] : 0.0f)) : neg_inf_f();
        v4 = (b_hi + 0u < n_exp) ? (lr[b_hi + 0u] + (br ? br[b_hi + 0u] : 0.0f)) : neg_inf_f();
        v5 = (b_hi + 1u < n_exp) ? (lr[b_hi + 1u] + (br ? br[b_hi + 1u] : 0.0f)) : neg_inf_f();
        v6 = (b_hi + 2u < n_exp) ? (lr[b_hi + 2u] + (br ? br[b_hi + 2u] : 0.0f)) : neg_inf_f();
        v7 = (b_hi + 3u < n_exp) ? (lr[b_hi + 3u] + (br ? br[b_hi + 3u] : 0.0f)) : neg_inf_f();
    }
    if (pre_sm) {
        if (b_lo + 0u < n_exp) v0 *= sm_scale;
        if (b_lo + 1u < n_exp) v1 *= sm_scale;
        if (b_lo + 2u < n_exp) v2 *= sm_scale;
        if (b_lo + 3u < n_exp) v3 *= sm_scale;
        if (b_hi + 0u < n_exp) v4 *= sm_scale;
        if (b_hi + 1u < n_exp) v5 *= sm_scale;
        if (b_hi + 2u < n_exp) v6 *= sm_scale;
        if (b_hi + 3u < n_exp) v7 *= sm_scale;
        float m01 = v0 > v1 ? v0 : v1, m23 = v2 > v3 ? v2 : v3;
        float m45 = v4 > v5 ? v4 : v5, m67 = v6 > v7 ? v6 : v7;
        float lmax = m01 > m23 ? m01 : m23;
        float rmax = m45 > m67 ? m45 : m67;
        float gmax = w9a_warp_max_dpp_(lmax > rmax ? lmax : rmax);
        float e0 = (b_lo + 0u < n_exp) ? fast_expf_(v0 - gmax) : 0.0f;
        float e1 = (b_lo + 1u < n_exp) ? fast_expf_(v1 - gmax) : 0.0f;
        float e2 = (b_lo + 2u < n_exp) ? fast_expf_(v2 - gmax) : 0.0f;
        float e3 = (b_lo + 3u < n_exp) ? fast_expf_(v3 - gmax) : 0.0f;
        float e4 = (b_hi + 0u < n_exp) ? fast_expf_(v4 - gmax) : 0.0f;
        float e5 = (b_hi + 1u < n_exp) ? fast_expf_(v5 - gmax) : 0.0f;
        float e6 = (b_hi + 2u < n_exp) ? fast_expf_(v6 - gmax) : 0.0f;
        float e7 = (b_hi + 3u < n_exp) ? fast_expf_(v7 - gmax) : 0.0f;
        float gsum = w9a_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 = (b_lo + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
        v1 = (b_lo + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
        v2 = (b_lo + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
        v3 = (b_lo + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
        v4 = (b_hi + 0u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
        v5 = (b_hi + 1u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
        v6 = (b_hi + 2u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
        v7 = (b_hi + 3u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();
    }

    float lm = v0; u32 li = b_lo;
    if (v1 > lm) { lm = v1; li = b_lo + 1u; }
    if (v2 > lm) { lm = v2; li = b_lo + 2u; }
    if (v3 > lm) { lm = v3; li = b_lo + 3u; }
    if (v4 > lm) { lm = v4; li = b_hi + 0u; }
    if (v5 > lm) { lm = v5; li = b_hi + 1u; }
    if (v6 > lm) { lm = v6; li = b_hi + 2u; }
    if (v7 > lm) { lm = v7; li = b_hi + 3u; }

    float out_v = 0.0f;
    u32   out_i = 0u;
    for (u32 t = 0u; t < k_top; ++t) {
        float gbv = w9a_warp_max_dpp_(lm);
        u32 m_all = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < n_exp);
        u32 m_lo  = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < 128u && li < n_exp);
        u32 m_pick = m_lo ? m_lo : m_all;
        u32 win_lane = m_pick ? (u32)__builtin_ctz(m_pick) : 0u;
        u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
        if (bi >= n_exp) bi = t % n_exp;
        if (lane == t) { out_v = gbv; out_i = bi; }
        if (lane == win_lane && b_lo < n_exp) {
            if (bi < 128u) {
                u32 off = bi - b_lo;
                if (off == 0u) v0 = neg_inf_f();
                else if (off == 1u) v1 = neg_inf_f();
                else if (off == 2u) v2 = neg_inf_f();
                else v3 = neg_inf_f();
            } else {
                u32 off = bi - b_hi;
                if (off == 0u) v4 = neg_inf_f();
                else if (off == 1u) v5 = neg_inf_f();
                else if (off == 2u) v6 = neg_inf_f();
                else v7 = neg_inf_f();
            }
            lm = v0; li = b_lo;
            if (v1 > lm) { lm = v1; li = b_lo + 1u; }
            if (v2 > lm) { lm = v2; li = b_lo + 2u; }
            if (v3 > lm) { lm = v3; li = b_lo + 3u; }
            if (v4 > lm) { lm = v4; li = b_hi + 0u; }
            if (v5 > lm) { lm = v5; li = b_hi + 1u; }
            if (v6 > lm) { lm = v6; li = b_hi + 2u; }
            if (v7 > lm) { lm = v7; li = b_hi + 3u; }
        }
    }
    if (pre_sm) {
        float psum = w9a_warp_sum_dpp_(lane < k_top ? out_v : 0.0f);
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32)out_i;
            pr[lane] = out_v * inv;
        }
    } else {
        float sv = (lane < k_top) ? (out_v * sm_scale) : neg_inf_f();
        float km = w9a_warp_max_dpp_(sv);
        float ke = (lane < k_top) ? fast_expf_(sv - km) : 0.0f;
        float ks = w9a_warp_sum_dpp_(ke);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32)out_i;
            pr[lane] = ke * kinv;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # -------------------------------------------------------------------------
    # 2. Fast Multi-WG + Single-WG Expert Grouping with Sentinel Negative Bucket
    # -------------------------------------------------------------------------
    parallel_scan_c = r"""
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 lane  = tid & 31u;
    const u32 bn_sh = (u32)__builtin_ctz(tile_bn);
    u32 run_p = 0u, run_t = 0u;
    #pragma unroll
    for (u32 ch = 0u; ch < 2u; ++ch) {
        if (ch == 1u && n_experts <= 256u) break;
        u32 e = ch * 256u + tid;
        u32 c = (e < n_experts) ? lds_tot[e] : 0u;
        u32 t = (c + tile_bn - 1u) >> bn_sh;
        u32 ip = w12_moe_warp_scan_inc_u32_(c, lane);
        u32 it = w12_moe_warp_scan_inc_u32_(t, lane);
        if (lane == 31u) {
            lds_scan[wid]      = ip;
            lds_scan[wid + 8u] = it;
        }
        BARRIER();
        if (wid == 0u) {
            u32 wp = (lane < 8u) ? lds_scan[lane]      : 0u;
            u32 wt = (lane < 8u) ? lds_scan[lane + 8u] : 0u;
            u32 sp = w12_moe_warp_scan_inc_u32_(wp, lane);
            u32 st = w12_moe_warp_scan_inc_u32_(wt, lane);
            if (lane < 8u) {
                lds_scan[lane]      = sp - wp;
                lds_scan[lane + 8u] = st - wt;
            }
            if (lane == 7u) {
                lds_scan[16u] = sp;
                lds_scan[17u] = st;
            }
        }
        BARRIER();
        if (e < n_experts) {
            lds_off[e]  = run_p + lds_scan[wid]      + (ip - c);
            lds_toff[e] = run_t + lds_scan[wid + 8u] + (it - t);
        }
        run_p += lds_scan[16u];
        run_t += lds_scan[17u];
        BARRIER();
    }
"""

    out.append(emit_kernel("k_moe_group_single",
        ["w12_moe_cptr_t ids", "w12_moe_u32p_t meta", "w12_moe_u32p_t sorted_pairs", "w12_moe_u32p_t tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn", "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3))) static u32 lds_tot[513];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_cur[513];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    __attribute__((address_space(3))) static u32 lds_scan[18];
    const u32 tid = LID_X();
    const u32 P = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) lds_tot[b] = 0u;
    BARRIER();
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = tid; p < P; p += 256u) {
        i32 e;
        if (contig) {
            e = ids_c[p];
        } else {
            u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
            u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
            e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        }
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        __atomic_fetch_add(&lds_tot[bkt], 1u, __ATOMIC_RELAXED);
    }
    BARRIER();
""" + parallel_scan_c + r"""
    const u32 neg_cnt   = lds_tot[n_experts];
    const u32 neg_tiles = (neg_cnt + tile_bn - 1u) >> bn_sh;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        lds_cur[b] = (b < n_experts) ? lds_off[b] : run_p;
    }
    if (tid == 0u) {
        meta[0] = run_t;
        meta[1] = (neg_cnt > 0u) ? 1u : 0u;
        meta[2] = run_p;
        meta[3] = run_t + neg_tiles;
    }
    BARRIER();
    for (u32 p = tid; p < P; p += 256u) {
        u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
        u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
        i32 e = contig ? ids_c[p] : *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        u32 pos = __atomic_fetch_add(&lds_cur[bkt], 1u, __ATOMIC_RELAXED);
        sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
    }
    for (u32 e = tid; e < n_experts; e += 256u) {
        u32 c = lds_tot[e];
        u32 off = lds_off[e];
        u32 toff = lds_toff[e];
        u32 nt = (c + tile_bn - 1u) >> bn_sh;
        for (u32 tt = 0u; tt < nt; ++tt) {
            u32 st = tt * tile_bn;
            u32 len = (c - st > tile_bn) ? tile_bn : (c - st);
            u32 idx3 = (toff + tt) * 3u;
            tile_desc[idx3 + 0u] = e;
            tile_desc[idx3 + 1u] = off + st;
            tile_desc[idx3 + 2u] = len;
        }
    }
    if (neg_cnt > 0u) {
        for (u32 tt = tid; tt < neg_tiles; tt += 256u) {
            u32 st = tt * tile_bn;
            u32 len = (neg_cnt - st > tile_bn) ? tile_bn : (neg_cnt - st);
            u32 idx3 = (run_t + tt) * 3u;
            tile_desc[idx3 + 0u] = 0xffffffffu;
            tile_desc[idx3 + 1u] = run_p + st;
            tile_desc[idx3 + 2u] = len;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    out.append(emit_kernel("k_moe_group_hist",
        ["w12_moe_cptr_t ids", "w12_moe_u32p_t part_hist",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 n_groups", "u64 ids_nb0", "u64 ids_nb1"], r"""
    __attribute__((address_space(3))) static u32 lds_cnt[513];
    const u32 tid = LID_X();
    const u32 wg  = WG_X();
    const u32 P   = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) lds_cnt[b] = 0u;
    BARRIER();
    const u32 chunk = (P + n_groups - 1u) / n_groups;
    const u32 p_beg = wg * chunk;
    const u32 p_end = (p_beg + chunk < P) ? (p_beg + chunk) : P;
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = p_beg + tid; p < p_end; p += 256u) {
        i32 e;
        if (contig) {
            e = ids_c[p];
        } else {
            u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
            u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
            e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        }
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        __atomic_fetch_add(&lds_cnt[bkt], 1u, __ATOMIC_RELAXED);
    }
    BARRIER();
    w12_moe_u32p_t dst = part_hist + (u64)wg * 516u;
    for (u32 b = tid; b <= n_experts; b += 256u) dst[b] = lds_cnt[b];
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    out.append(emit_kernel("k_moe_group_scatter",
        ["w12_moe_cptr_t ids", "w12_moe_cu32p_t part_hist",
         "w12_moe_u32p_t meta", "w12_moe_u32p_t sorted_pairs", "w12_moe_u32p_t tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn", "u32 n_groups",
         "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3))) static u32 lds_tot[513];
    __attribute__((address_space(3))) static u32 lds_my[513];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    __attribute__((address_space(3))) static u32 lds_scan[18];
    const u32 tid = LID_X();
    const u32 wg  = WG_X();
    const u32 P   = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        u32 pre = 0u, tot = 0u;
        for (u32 g = 0u; g < n_groups; ++g) {
            u32 v = part_hist[(u64)g * 516u + b];
            if (g < wg) pre += v;
            tot += v;
        }
        lds_my[b]  = pre;
        lds_tot[b] = tot;
    }
    BARRIER();
""" + parallel_scan_c + r"""
    const u32 neg_cnt   = lds_tot[n_experts];
    const u32 neg_tiles = (neg_cnt + tile_bn - 1u) >> bn_sh;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        lds_my[b] += (b < n_experts) ? lds_off[b] : run_p;
    }
    BARRIER();
    if (wg == 0u) {
        if (tid == 0u) {
            meta[0] = run_t;
            meta[1] = (neg_cnt > 0u) ? 1u : 0u;
            meta[2] = run_p;
            meta[3] = run_t + neg_tiles;
        }
        for (u32 e = tid; e < n_experts; e += 256u) {
            u32 c = lds_tot[e];
            u32 off = lds_off[e];
            u32 toff = lds_toff[e];
            u32 nt = (c + tile_bn - 1u) >> bn_sh;
            for (u32 tt = 0u; tt < nt; ++tt) {
                u32 st = tt * tile_bn;
                u32 len = (c - st > tile_bn) ? tile_bn : (c - st);
                u32 idx3 = (toff + tt) * 3u;
                tile_desc[idx3 + 0u] = e;
                tile_desc[idx3 + 1u] = off + st;
                tile_desc[idx3 + 2u] = len;
            }
        }
        if (neg_cnt > 0u) {
            for (u32 tt = tid; tt < neg_tiles; tt += 256u) {
                u32 st = tt * tile_bn;
                u32 len = (neg_cnt - st > tile_bn) ? tile_bn : (neg_cnt - st);
                u32 idx3 = (run_t + tt) * 3u;
                tile_desc[idx3 + 0u] = 0xffffffffu;
                tile_desc[idx3 + 1u] = run_p + st;
                tile_desc[idx3 + 2u] = len;
            }
        }
    }
    const u32 chunk = (P + n_groups - 1u) / n_groups;
    const u32 p_beg = wg * chunk;
    const u32 p_end = (p_beg + chunk < P) ? (p_beg + chunk) : P;
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = p_beg + tid; p < p_end; p += 256u) {
        u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
        u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
        i32 e = contig ? ids_c[p] : *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        u32 pos = __atomic_fetch_add(&lds_my[bkt], 1u, __ATOMIC_RELAXED);
        sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # -------------------------------------------------------------------------
    # 3. Unified BK=32 Double-Buffered Single-Matrix A-Loader (0 mid-load stalls)
    # -------------------------------------------------------------------------
    def _w12_a_codegen(tname, base_nm, rsrc_nm, slc_nm, nb1_nm, pfx):
        if tname in ("f16", "bf16"):
            row_bytes = "(u64)k * 2u"
            decls = f"u32x4 {pfx}v0 = {{0,0,0,0}}, {pfx}v1 = {{0,0,0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 64u + (u64)g2 * 32u;
                if ({slc_nm}) {{
                    {pfx}v0 = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)bo_);
                    {pfx}v1 = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)bo_ + 16u);
                }} else {{
                    {pfx}v0 = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + bo_);
                    {pfx}v1 = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + bo_ + 16u);
                }}
            }} else {{ {pfx}v0 = (u32x4){{0,0,0,0}}; {pfx}v1 = (u32x4){{0,0,0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = {pfx}v0;
            *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = {pfx}v1;"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q8_0":
            row_bytes = "(u64)(k >> 5) * 34u"
            decls = f"u16 {pfx}d = 0u; u32x4 {pfx}q = {{0,0,0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 34u;
                if ({slc_nm}) {{
                    {pfx}d = w12_moe_ld_slc_b16_({rsrc_nm}, (u32)bo_);
                    {pfx}q = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)bo_ + 2u + g2 * 16u);
                }} else {{
                    {pfx}d = *(const __attribute__((address_space(1))) u16_u *)({base_nm} + bo_);
                    {pfx}q = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + bo_ + 2u + g2 * 16u);
                }}
            }} else {{ {pfx}d = 0u; {pfx}q = (u32x4){{0,0,0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{
                    pack_f16_mul_i8_(hd_.f, (i8){pfx}q[0],       (i8)({pfx}q[0] >> 8)),
                    pack_f16_mul_i8_(hd_.f, (i8)({pfx}q[0] >> 16),(i8)({pfx}q[0] >> 24)),
                    pack_f16_mul_i8_(hd_.f, (i8){pfx}q[1],       (i8)({pfx}q[1] >> 8)),
                    pack_f16_mul_i8_(hd_.f, (i8)({pfx}q[1] >> 16),(i8)({pfx}q[1] >> 24))}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{
                    pack_f16_mul_i8_(hd_.f, (i8){pfx}q[2],       (i8)({pfx}q[2] >> 8)),
                    pack_f16_mul_i8_(hd_.f, (i8)({pfx}q[2] >> 16),(i8)({pfx}q[2] >> 24)),
                    pack_f16_mul_i8_(hd_.f, (i8){pfx}q[3],       (i8)({pfx}q[3] >> 8)),
                    pack_f16_mul_i8_(hd_.f, (i8)({pfx}q[3] >> 16),(i8)({pfx}q[3] >> 24))}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q4_0":
            row_bytes = "(u64)(k >> 5) * 18u"
            decls = f"u16 {pfx}d = 0u; u32x2 {pfx}qh = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 18u;
                if ({slc_nm}) {{
                    {pfx}d  = w12_moe_ld_slc_b16_({rsrc_nm}, (u32)bo_);
                    {pfx}qh = w12_moe_ld_slc_b64_({rsrc_nm}, (u32)bo_ + 2u + g2 * 8u);
                }} else {{
                    {pfx}d  = *(const __attribute__((address_space(1))) u16_u *)({base_nm} + bo_);
                    {pfx}qh = *(const __attribute__((address_space(1))) w12_moe_u32x2_u *)({base_nm} + bo_ + 2u + g2 * 8u);
                }}
            }} else {{ {pfx}d = 0u; {pfx}qh = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            {{
                u32 p0_ = shfl_u32_({pfx}qh[0], lane ^ 1u);
                u32 p1_ = shfl_u32_({pfx}qh[1], lane ^ 1u);
                u32 sh_ = g2 * 4u;
                u32 w0_ = ((g2 == 0u) ? {pfx}qh[0] : p0_) >> sh_;
                u32 w1_ = ((g2 == 0u) ? {pfx}qh[1] : p1_) >> sh_;
                u32 w2_ = ((g2 == 0u) ? p0_ : {pfx}qh[0]) >> sh_;
                u32 w3_ = ((g2 == 0u) ? p1_ : {pfx}qh[1]) >> sh_;
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{
                    pack_f16_mul_i8_(hd_.f, (i8)((w0_&15u)-8u), (i8)(((w0_>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)(((w0_>>16)&15u)-8u), (i8)(((w0_>>24)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)((w1_&15u)-8u), (i8)(((w1_>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)(((w1_>>16)&15u)-8u), (i8)(((w1_>>24)&15u)-8u))}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{
                    pack_f16_mul_i8_(hd_.f, (i8)((w2_&15u)-8u), (i8)(((w2_>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)(((w2_>>16)&15u)-8u), (i8)(((w2_>>24)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)((w3_&15u)-8u), (i8)(((w3_>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd_.f, (i8)(((w3_>>16)&15u)-8u), (i8)(((w3_>>24)&15u)-8u))}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q4_k":
            row_bytes = "(u64)(k >> 8) * 144u"
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}q0 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q0  = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""
            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 144u;
                if ({c_hdr}) {{
                    {pfx}hdr = {slc_nm} ? w12_moe_ld_slc_b128_({rsrc_nm}, (u32)sbo_)
                                        : *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + sbo_);
                }}
                if ({c_q0}) {{
                    const u64 qo_ = sbo_ + 16u + (u64)(({ch_e}) >> 1) * 32u + (u64)g2 * 16u;
                    {pfx}q0 = {slc_nm} ? w12_moe_ld_slc_b128_({rsrc_nm}, (u32)qo_)
                                       : *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + qo_);
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]);
                float dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                u32 j_ = {ch_e};
                u32 sh8_ = (j_ & 3u) * 8u;
                u32 sc_, mv_;
                if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 sh_ = (j_ & 1u) * 4u;
                u32x2 p0_ = w9b_pack_u8_fma_(({pfx}q0[0] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                u32x2 p1_ = w9b_pack_u8_fma_(({pfx}q0[1] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                p0_ = w9b_pack_u8_fma_(({pfx}q0[2] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                p1_ = w9b_pack_u8_fma_(({pfx}q0[3] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, True, decls, load_fn, commit_fn

        if tname == "q5_k":
            row_bytes = "(u64)(k >> 8) * 176u"
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}qh = {{0,0,0,0}}, {pfx}q0 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q0  = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""
            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 176u;
                if ({c_hdr}) {{
                    const u64 qho_ = sbo_ + 16u + (u64)g2 * 16u;
                    if ({slc_nm}) {{
                        {pfx}hdr = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)sbo_);
                        {pfx}qh  = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)qho_);
                    }} else {{
                        {pfx}hdr = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + sbo_);
                        {pfx}qh  = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + qho_);
                    }}
                }}
                if ({c_q0}) {{
                    const u64 qo_ = sbo_ + 48u + (u64)(({ch_e}) >> 1) * 32u + (u64)g2 * 16u;
                    {pfx}q0 = {slc_nm} ? w12_moe_ld_slc_b128_({rsrc_nm}, (u32)qo_)
                                       : *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + qo_);
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]);
                float dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                u32 j_ = {ch_e};
                u32 sh8_ = (j_ & 3u) * 8u;
                u32 sc_, mv_;
                if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 shq_ = (j_ & 1u) * 4u;
                u32 a0_ = (({pfx}q0[0] >> shq_) & 0x0f0f0f0fu) | ((({pfx}qh[0] >> j_) & 0x01010101u) << 4);
                u32 a1_ = (({pfx}q0[1] >> shq_) & 0x0f0f0f0fu) | ((({pfx}qh[1] >> j_) & 0x01010101u) << 4);
                u32 a2_ = (({pfx}q0[2] >> shq_) & 0x0f0f0f0fu) | ((({pfx}qh[2] >> j_) & 0x01010101u) << 4);
                u32 a3_ = (({pfx}q0[3] >> shq_) & 0x0f0f0f0fu) | ((({pfx}qh[3] >> j_) & 0x01010101u) << 4);
                u32x2 p0_ = w9b_pack_u8_fma_(a0_, dl2_, ml2_), p1_ = w9b_pack_u8_fma_(a1_, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                p0_ = w9b_pack_u8_fma_(a2_, dl2_, ml2_); p1_ = w9b_pack_u8_fma_(a3_, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, True, decls, load_fn, commit_fn

        # q6_k
        row_bytes = "(u64)(k >> 8) * 210u"
        decls = f"u16 {pfx}d = 0u; u32x4 {pfx}sc = {{0,0,0,0}}, {pfx}qh = {{0,0,0,0}}, {pfx}ql = {{0,0,0,0}};"
        def load_fn(sb_e, ch_e, is_pro):
            c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
            c_qh  = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
            return f"""
            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 210u;
                if ({c_hdr}) {{
                    if ({slc_nm}) {{
                        {pfx}d  = w12_moe_ld_slc_b16_({rsrc_nm}, (u32)sbo_ + 208u);
                        {pfx}sc = w12_moe_ld_slc_b128_({rsrc_nm}, (u32)sbo_ + 192u);
                    }} else {{
                        {pfx}d  = *(const __attribute__((address_space(1))) u16_u *)({base_nm} + sbo_ + 208u);
                        {pfx}sc = *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + sbo_ + 192u);
                    }}
                }}
                if ({c_qh}) {{
                    const u64 qho_ = sbo_ + 128u + (u64)(({ch_e}) >> 2) * 32u + (u64)g2 * 16u;
                    {pfx}qh = {slc_nm} ? w12_moe_ld_slc_b128_({rsrc_nm}, (u32)qho_)
                                       : *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + qho_);
                }}
                {{
                    const u64 qlo_ = sbo_ + (u64)(({ch_e}) >> 2) * 64u + ((({ch_e}) & 1u) ? 32u : 0u) + (u64)g2 * 16u;
                    {pfx}ql = {slc_nm} ? w12_moe_ld_slc_b128_({rsrc_nm}, (u32)qlo_)
                                       : *(const __attribute__((address_space(1))) u32x4_u *)({base_nm} + qlo_);
                }}
            }}"""
        def commit_fn(lds_dst, ch_e):
            return f"""
            if (a_row_ok) {{
                u32 j_ = {ch_e};
                u32 lsh_ = (j_ & 2u) ? 4u : 0u;
                u32 hsh_ = (j_ & 3u) * 2u;
                u32 scw_ = (j_ < 2u) ? {pfx}sc[0] : ((j_ < 4u) ? {pfx}sc[1] : ((j_ < 6u) ? {pfx}sc[2] : {pfx}sc[3]));
                u32 sc_sh_ = ((j_ & 1u) * 2u + g2) * 8u;
                i8 s8_ = (i8)((scw_ >> sc_sh_) & 255u);
                f16 dsh_ = (f16)(fp16_to_f32({pfx}d) * (float)s8_);
                f16x2 d2_ = {{dsh_, dsh_}};
                u32 a0_ = (({pfx}ql[0] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[0] >> hsh_) & 0x03030303u) << 4);
                u32 a1_ = (({pfx}ql[1] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[1] >> hsh_) & 0x03030303u) << 4);
                u32 a2_ = (({pfx}ql[2] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[2] >> hsh_) & 0x03030303u) << 4);
                u32 a3_ = (({pfx}ql[3] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[3] >> hsh_) & 0x03030303u) << 4);
                u32x2 p0_ = w12_moe_pack_q6k_(a0_, d2_), p1_ = w12_moe_pack_q6k_(a1_, d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                p0_ = w12_moe_pack_q6k_(a2_, d2_); p1_ = w12_moe_pack_q6k_(a3_, d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
        return row_bytes, True, decls, load_fn, commit_fn

    # -------------------------------------------------------------------------
    # 4. Wave-12 wn-Split BM=64, BN={64,128}, BK=32 Full Double-Buffered MoE SwiGLU
    # -------------------------------------------------------------------------
    def _emit_w12_moe_swiglu(tname, bn):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        lf = "w12_moe_lds_load_i16x16_bk32_s_" if is_bf else "lds_load_f16x16_bk32_s_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        ntiles_w = 2 if bn == 64 else 4
        has_b1 = (bn == 128)
        row_bytes, is_sb, da_decl, da_load, da_commit = _w12_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1_my", "ta_")

        acc_i = "\n".join(
            f"    f32x8 ag_{tn} = {{0,0,0,0,0,0,0,0}}, au_{tn} = {{0,0,0,0,0,0,0,0}};"
            for tn in range(ntiles_w))

        def wmma_sw_block(buf_e):
            ls = ["            if (wave_active) {",
                  "                #pragma unroll",
                  "                for (u32 ks = 0u; ks < 32u; ks += 16u) {",
                  f"                    {vt} fg = {lf}(lds_a[{buf_e}], wm * 16u + lane_rc, ks);",
                  f"                    {vt} fu = {lf}(lds_a[{buf_e}] + 2048u, wm * 16u + lane_rc, ks);",
                  f"                    {vt} fb_c = {lf}(lds_b[{buf_e}], n_base + lane_rc, ks);",
                  f"                    {vt} fb_n;"]
            for tn in range(ntiles_w):
                indent = "                    "
                if tn > 0:
                    ls.append(f"{indent}if (has_tn{tn}) {{")
                    indent += "    "
                    ls.append(f"{indent}fb_c = fb_n;")
                if tn + 1 < ntiles_w:
                    ls.append(f"{indent}if (has_tn{tn+1}) fb_n = {lf}(lds_b[{buf_e}], n_base + {(tn+1)*16}u + lane_rc, ks);")
                ls.append(f"{indent}__builtin_amdgcn_s_setprio(1);")
                ls.append(f"{indent}ag_{tn} = {wi}(fb_c, fg, ag_{tn});")
                ls.append(f"{indent}au_{tn} = {wi}(fb_c, fu, au_{tn});")
                ls.append(f"{indent}__builtin_amdgcn_s_setprio(0);")
                if tn > 0:
                    ls.append("                    }")
            ls.append("                }")
            ls.append("            }")
            return "\n".join(ls)

        b_load_decl = "u32x4 pb0 = {0,0,0,0}, pb1 = {0,0,0,0};" if has_b1 else "u32x4 pb0 = {0,0,0,0};"
        def b_load_step(kb_e):
            s = f"\n            pb0 = bp0 ? *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)({kb_e}) * 2u) : (u32x4){{0,0,0,0}};"
            if has_b1:
                s += f"\n            pb1 = bp1 ? *(const __attribute__((address_space(1))) u32x4 *)(bp1 + (u64)({kb_e}) * 2u) : (u32x4){{0,0,0,0}};"
            return s
        def b_commit_step(buf_e):
            s = f"\n            *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = pb0;"
            if has_b1:
                s += f"\n            *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o1) = pb1;"
            return s

        if is_sb:
            kloop = f"""
    const u32 nsb = k >> 8;
    const u32 sb_off = (nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u;
    if (nsb > 0u) {{
        {da_decl}
        {b_load_decl}
        {{
            const u32 sb0 = sb_off;
            {da_load("sb0", "0u", True)}
            {b_load_step("(sb0 << 8)")}
            {da_commit("(lds_a[0] + la_half)", "0u")}
            {b_commit_step("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u;
            const u32 nxt = cur ^ 1u;
            const u32 ni  = ci + 1u;
            const u32 ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {da_load("sb_n", "ch_n", False)}
            {b_load_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {da_commit("(lds_a[nxt] + la_half)", "ch_n")}
            {b_commit_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""
        else:
            kloop = f"""
    const u32 nk = k >> 5;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        {da_decl}
        {b_load_decl}
        {{
            const u32 kb0 = k_off << 5;
            {da_load("k_off", "0u", True)}
            {b_load_step("kb0")}
            {da_commit("(lds_a[0] + la_half)", "0u")}
            {b_commit_step("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u;
            const u32 nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {da_load("kn", "0u", False)}
            {b_load_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {da_commit("(lds_a[nxt] + la_half)", "0u")}
            {b_commit_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""

        epi_loops = []
        for tn in range(ntiles_w):
            epi_loops.append(f"""            if (n_base + {tn*16}u < m) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = n_base + {tn*16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        u32 pair = lds_pr[tok];
                        float val = silu_f32_(ag_{tn}[ii]) * au_{tn}[ii];
                        __attribute__((address_space(1))) float * cp = (__attribute__((address_space(1))) float *)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                        if (use_nt_c) __builtin_nontemporal_store(val, cp); else *cp = val;
                    }}
                }}
            }}""")

        has_tn_decls = "\n".join(f"    const bool has_tn{tn} = (n_base + {tn*16}u < m);" for tn in range(1, ntiles_w))
        bp1_decl = """
    const u32 sr4_1 = sr4 + 64u;
    w12_moe_cptr_t bp1 = (sr4_1 < m) ? (b_unique + (u64)(sorted_pairs[t_start + sr4_1] >> 16) * b_nb1 + (u64)g4 * 16u) : (w12_moe_cptr_t)0;
    const u32 lb_o1 = sr4_1 * 32u + (g4 ^ ((sr4_1 >> 1) & 3u)) * 8u;""" if has_b1 else ""

        params = [
            "w12_moe_cptr_t ag", "w12_moe_cptr_t au", "w12_moe_cptr_t b_unique", "w12_moe_ptr_t c",
            "w12_moe_cu32p_t meta", "w12_moe_cu32p_t sorted_pairs", "w12_moe_cu32p_t tile_desc",
            "u32 n", "u32 k", "u32 m_tiles", "u32 flags",
            "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2", "u64 b_nb1",
            "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        ]
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
    const u32 wg     = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[3]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid     = LID_X();
    const u32 m0      = m_tile * 64u;
    if (exp_id == 0xffffffffu) {{
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {{
            u32 pair = sorted_pairs[t_start + tok];
            u64 poff = (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2;
            for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                u32 row = m0 + r;
                if (row < n) *(__attribute__((address_space(1))) float *)(c + (u64)row * c_nb0 + poff) = 0.0f;
            }}
        }}
        return;
    }}
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 wm        = wid & 3u;
    const u32 wn        = wid >> 2;
    const u32 n_base    = wn * {bn // 2}u;
    const bool wave_active = (n_base < m);
{has_tn_decls}
    const u32 tid_h     = tid & 127u;
    const u32 sr2       = tid_h >> 1;
    const u32 g2        = tid_h & 1u;
    const u32 sw_a      = (sr2 >> 1) & 3u;
    const u32 la_o0     = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1     = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_half   = wn * 2048u;
    const u32 valid_rows = (m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u;
    const bool a_row_ok  = (valid_rows == 64u) || (sr2 < valid_rows);
    const u64 a_nb1_my   = (wn == 0u) ? ag_nb1 : au_nb1;
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1_my + row_bytes) : 0u;
    const bool use_slc_a = ((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL);
    const bool use_nt_c  = ((flags & 2u) != 0u);
    w12_moe_cptr_t a_tile = (wn == 0u)
                          ? (ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1)
                          : (au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1);
    const __amdgpu_buffer_rsrc_t rsrc_a = w12_moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);

    const u32 sr4 = tid >> 2;
    const u32 g4  = tid & 3u;
    w12_moe_cptr_t bp0 = (sr4 < m) ? (b_unique + (u64)(sorted_pairs[t_start + sr4] >> 16) * b_nb1 + (u64)g4 * 16u) : (w12_moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;{bp1_decl}
{acc_i}
{kloop}
    BARRIER();
    {{
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b[0];
        if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
        BARRIER();
        const u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {{
            const u64 roff = (u64)row * c_nb0;
{chr(10).join(epi_loops)}
        }}
    }}
"""
        return emit_kernel(f"k_moe_swiglu_{bn}_{tname}", params, body,
                           attrs="amdgpu_flat_work_group_size(256, 256)")

    # -------------------------------------------------------------------------
    # 5. Wave-12 BM=128, BN={64,128}, BK=32 Full Double-Buffered MoE Down+WSum
    # -------------------------------------------------------------------------
    def _emit_w12_moe_down(tname, bn):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        lf = "w12_moe_lds_load_i16x16_bk32_s_" if is_bf else "lds_load_f16x16_bk32_s_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        pk2 = "pack_bf16x2_" if is_bf else "pack_f16x2_"
        ntiles_w = 2 if bn == 64 else 4
        has_b1 = (bn == 128)
        row_bytes, is_sb, da_decl, da_load, da_commit = _w12_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1", "ta_")

        acc_i = "\n".join(
            f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};"
            for tn in range(ntiles_w) for tm in range(2))

        def wmma_dn_block(buf_e):
            ls = ["            if (wave_active) {",
                  "                #pragma unroll",
                  "                for (u32 ks = 0u; ks < 32u; ks += 16u) {",
                  f"                    {vt} fa0 = {lf}(lds_a[{buf_e}], wm * 32u + lane_rc, ks);",
                  f"                    {vt} fa1 = {lf}(lds_a[{buf_e}], wm * 32u + 16u + lane_rc, ks);",
                  f"                    {vt} fb_c = {lf}(lds_b[{buf_e}], n_base + lane_rc, ks);",
                  f"                    {vt} fb_n;"]
            for tn in range(ntiles_w):
                indent = "                    "
                if tn > 0:
                    ls.append(f"{indent}if (has_tn{tn}) {{")
                    indent += "    "
                    ls.append(f"{indent}fb_c = fb_n;")
                if tn + 1 < ntiles_w:
                    ls.append(f"{indent}if (has_tn{tn+1}) fb_n = {lf}(lds_b[{buf_e}], n_base + {(tn+1)*16}u + lane_rc, ks);")
                ls.append(f"{indent}__builtin_amdgcn_s_setprio(1);")
                ls.append(f"{indent}acc_{tn}_0 = {wi}(fb_c, fa0, acc_{tn}_0);")
                ls.append(f"{indent}acc_{tn}_1 = {wi}(fb_c, fa1, acc_{tn}_1);")
                ls.append(f"{indent}__builtin_amdgcn_s_setprio(0);")
                if tn > 0:
                    ls.append("                    }")
            ls.append("                }")
            ls.append("            }")
            return "\n".join(ls)

        b_load_decl = "f32x4 b0a = {0,0,0,0}, b0b = {0,0,0,0}, b1a = {0,0,0,0}, b1b = {0,0,0,0};" if has_b1 else "f32x4 b0a = {0,0,0,0}, b0b = {0,0,0,0};"
        def b_load_step(kb_e):
            s = f"""
            if (bp0) {{
                w12_moe_cptr_t p_ = bp0 + (u64)({kb_e}) * 4u;
                b0a = *(const __attribute__((address_space(1))) f32x4_u *)(p_);
                b0b = *(const __attribute__((address_space(1))) f32x4_u *)(p_ + 16u);
            }} else {{ b0a = (f32x4){{0,0,0,0}}; b0b = (f32x4){{0,0,0,0}}; }}"""
            if has_b1:
                s += f"""
            if (bp1) {{
                w12_moe_cptr_t p_ = bp1 + (u64)({kb_e}) * 4u;
                b1a = *(const __attribute__((address_space(1))) f32x4_u *)(p_);
                b1b = *(const __attribute__((address_space(1))) f32x4_u *)(p_ + 16u);
            }} else {{ b1a = (f32x4){{0,0,0,0}}; b1b = (f32x4){{0,0,0,0}}; }}"""
            return s
        def b_commit_step(buf_e):
            s = f"""
            *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = (u32x4){{
                {pk2}(b0a[0], b0a[1]), {pk2}(b0a[2], b0a[3]),
                {pk2}(b0b[0], b0b[1]), {pk2}(b0b[2], b0b[3])}};"""
            if has_b1:
                s += f"""
            *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o1) = (u32x4){{
                {pk2}(b1a[0], b1a[1]), {pk2}(b1a[2], b1a[3]),
                {pk2}(b1b[0], b1b[1]), {pk2}(b1b[2], b1b[3])}};"""
            return s

        if is_sb:
            kloop = f"""
    const u32 nsb = k >> 8;
    const u32 sb_off = (nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u;
    if (nsb > 0u) {{
        {da_decl}
        {b_load_decl}
        {{
            const u32 sb0 = sb_off;
            {da_load("sb0", "0u", True)}
            {b_load_step("(sb0 << 8)")}
            {da_commit("lds_a[0]", "0u")}
            {b_commit_step("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u;
            const u32 nxt = cur ^ 1u;
            const u32 ni  = ci + 1u;
            const u32 ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {da_load("sb_n", "ch_n", False)}
            {b_load_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_block("cur")}
            {da_commit("lds_a[nxt]", "ch_n")}
            {b_commit_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_dn_block("last")}
        }}
    }}"""
        else:
            kloop = f"""
    const u32 nk = k >> 5;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        {da_decl}
        {b_load_decl}
        {{
            const u32 kb0 = k_off << 5;
            {da_load("k_off", "0u", True)}
            {b_load_step("kb0")}
            {da_commit("lds_a[0]", "0u")}
            {b_commit_step("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u;
            const u32 nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {da_load("kn", "0u", False)}
            {b_load_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_block("cur")}
            {da_commit("lds_a[nxt]", "0u")}
            {b_commit_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_dn_block("last")}
        }}
    }}"""

        epi_sts = []
        for tm in range(2):
            epi_sts.append(f"        {{ const u32 row = m0 + wm * 32u + {tm*16}u + lane_rc;")
            epi_sts.append("          if (row < n) { const u64 roff = (u64)row * c_nb0;")
            for tn in range(ntiles_w):
                epi_sts.append(f"""            if (n_base + {tn*16}u < m) {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 tok = n_base + {tn*16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        __builtin_amdgcn_global_atomic_fadd_f32(
                            (__attribute__((address_space(1))) float *)(c + roff + (u64)lds_tk[tok] * c_nb1),
                            acc_{tn}_{tm}[ii] * lds_pr[tok]);
                    }}
                }}
            }}""")
            epi_sts.append("          } }")

        has_tn_decls = "\n".join(f"    const bool has_tn{tn} = (n_base + {tn*16}u < m);" for tn in range(1, ntiles_w))
        bp1_decl = """
    const u32 sr4_1 = sr4 + 64u;
    w12_moe_cptr_t bp1 = (w12_moe_cptr_t)0;
    if (sr4_1 < m) {
        u32 pr1 = sorted_pairs[t_start + sr4_1];
        u32 sl1 = pr1 & 0xffffu;
        u32 tk1 = pr1 >> 16;
        u32 bsl1 = (b_ne1 == 1u) ? 0u : ((sl1 < b_ne1) ? sl1 : (sl1 % b_ne1));
        bp1 = b_src + (u64)bsl1 * b_nb1 + (u64)tk1 * b_nb2 + (u64)g4 * 32u;
    }
    const u32 lb_o1 = sr4_1 * 32u + (g4 ^ ((sr4_1 >> 1) & 3u)) * 8u;""" if has_b1 else ""

        params = [
            "w12_moe_cptr_t as", "w12_moe_cptr_t b_src", "w12_moe_cptr_t probs", "w12_moe_ptr_t c",
            "w12_moe_cu32p_t meta", "w12_moe_cu32p_t sorted_pairs", "w12_moe_cu32p_t tile_desc",
            "u32 n", "u32 k", "u32 m_tiles", "u32 b_ne1", "u32 flags",
            "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
            "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        ]
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
    const u32 wg     = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid       = LID_X();
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 wm        = wid & 3u;
    const u32 wn        = wid >> 2;
    const u32 n_base    = wn * {bn // 2}u;
    const bool wave_active = (n_base < m);
{has_tn_decls}
    const u32 m0         = m_tile * 128u;
    const u32 sr2        = tid >> 1;
    const u32 g2         = tid & 1u;
    const u32 sw_a       = (sr2 >> 1) & 3u;
    const u32 la_o0      = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1      = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 valid_rows = (m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u;
    const bool a_row_ok  = (valid_rows == 128u) || (sr2 < valid_rows);
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1 + row_bytes) : 0u;
    const bool use_slc_a = ((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL);
    w12_moe_cptr_t a_tile = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_a = w12_moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);

    const u32 sr4 = tid >> 2;
    const u32 g4  = tid & 3u;
    w12_moe_cptr_t bp0 = (w12_moe_cptr_t)0;
    if (sr4 < m) {{
        u32 pr0 = sorted_pairs[t_start + sr4];
        u32 sl0 = pr0 & 0xffffu;
        u32 tk0 = pr0 >> 16;
        u32 bsl0 = (b_ne1 == 1u) ? 0u : ((sl0 < b_ne1) ? sl0 : (sl0 % b_ne1));
        bp0 = b_src + (u64)bsl0 * b_nb1 + (u64)tk0 * b_nb2 + (u64)g4 * 32u;
    }}
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;{bp1_decl}
{acc_i}
{kloop}
    BARRIER();
    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b[0];
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn}u);
        if (tid < m) {{
            u32 pair = sorted_pairs[t_start + tid];
            u32 sl = pair & 0xffffu;
            u32 tk = pair >> 16;
            lds_tk[tid] = tk;
            lds_pr[tid] = *(const __attribute__((address_space(1))) float *)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
        }}
        BARRIER();
        if (wave_active) {{
{chr(10).join(epi_sts)}
        }}
    }}
"""
        return emit_kernel(f"k_moe_down_wsum_{bn}_{tname}", params, body,
                           attrs="amdgpu_flat_work_group_size(256, 256)")

    # BN=128 q4_k/q5_k/q6_k MoE WMMA removed (-6; routed to universal k_moe_wmma_64_{glu,down_wsum}_{q4_k,q5_k,q6_k})
    return out

# === WAVE-13F END ===


# === WAVE-13C UNIVERSAL MXFP4 ENGINE (DECODE R4 + M=2..8 DEDUP + DIRECT-REG DB WMMA + DOWN_WSUM + BIAS) START ===
def emit_w13c_mxfp4_moe_kernels():
    """Wave-13C Universal MXFP4 MoE Engine (100% architecture-agnostic, GGML_TYPE_MXFP4).
    - Decode M=1: k_mall_moe_r4_mxfp4_{c,slc} & k_moe_down_wsum_fast_mxfp4_{c,slc}
      (3D grid zero-div, 1-step SW-pipelined, optional ADD_ID bias)
    - Small-Batch M=2..8: k_moe_m4_dedup_mxfp4_{c,slc} & k_moe_down_wsum_fast_m{4,8}_mxfp4_{c,slc}
      (4-row/wave for m4 + 2-row/wave for m8, 32-lane coop, branchless B loads, 1-step SW-pipelined, optional bias)
    - Prefill WMMA: k_wmma_moe_{16,32,64,128}[_down_wsum]_mxfp4
      (Direct-Reg-A 4-block 68B coalesced + ds_bpermute transpose, DB XOR-swizzled lds_b, Direct-Gather B,
       1-base aoff0 + SGPR strides -> <=192 VGPRs on ALL BNs incl BN=128, optional ADD_ID bias)
    Strictly additive (k_* / w13c_*), 0 spills, 0 private, 0 flat_*, 0 ds_u8, LDS <= 32768 B.
    """
    out = []
    occ_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"
    occ_64_m4   = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(10, 16)"
    occ_256_w8  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* === WAVE-13C UNIVERSAL MXFP4 ENGINE HELPERS === */
typedef const __attribute__((address_space(1))) u8 *    w13c_cu8_p;
typedef __attribute__((address_space(1))) u8 *          w13c_u8_p;
typedef const __attribute__((address_space(1))) i32 *   w13c_ci32_p;
typedef const __attribute__((address_space(1))) u32 *   w13c_cu32_p;
typedef const __attribute__((address_space(1))) float * w13c_cf32_p;
typedef __attribute__((address_space(1))) float *       w13c_f32_p;
typedef const __attribute__((address_space(1))) f32x4 * w13c_cf32x4_p;
typedef int w13c_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w13c_buf_rsrc_(w13c_cu8_p p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000u);
}
static inline u32x4 w13c_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
    return u.uv;
}
static inline u32x2 w13c_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32x2 w13c_ld_c_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 0);
}
static inline u32 w13c_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u32 w13c_ld_c_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 0);
}
static inline u8 w13c_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
static inline u8 w13c_ld_c_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 0);
}
static inline u32x4 w13c_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
    return u.uv;
}
static inline u32x2 w13c_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline u32 w13c_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
}
static inline u8 w13c_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 2);
}
static inline u32x4 w13c_ld_dec_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x2 w13c_ld_dec_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32x2 w13c_ld_dec_slc_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 4);
}
static inline u32 w13c_ld_dec_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u32 w13c_ld_dec_slc_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 4);
}
static inline u8 w13c_ld_dec_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u8 w13c_ld_dec_slc_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 4);
}
#define w13c_ld_rt_b128_(r, o) (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b128_((r), (o)) : w13c_ld_c_b128_((r), (o)))
#define w13c_ld_rt_b64_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b64_((r), (o))  : w13c_ld_c_b64_((r), (o)))
#define w13c_ld_rt_b32_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b32_((r), (o))  : w13c_ld_c_b32_((r), (o)))
#define w13c_ld_rt_b8_(r, o)   (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b8_((r), (o))   : w13c_ld_c_b8_((r), (o)))

static inline u32 w13c_pk_f16_(float a, float b) {
    u32 r;
    __asm__("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline float w13c_dot2_(u32 a, u32 b, float c) {
    __asm__("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
/* 5-instruction exact signed FP4 E2M1 -> 2x f16x2 in {-12..+12} (ZERO bsum, full FP32 E8M0 scale!) */
static inline void w13c_fp4_lo_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = qw & 0x07070707u;
    u32 s4  = (qw << 4) & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}
static inline void w13c_fp4_hi_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = (qw >> 4) & 0x07070707u;
    u32 s4  = qw & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}

/* Branchless 4-way SWAR FP4 E2M1 -> unsigned byte (+12 bias: [0..24]) via v_perm_b32. */
static inline u32 w13c_fp4_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 pos  = __builtin_amdgcn_perm(0x18141210u, 0x0f0e0d0cu, sel);
    u32 neg  = __builtin_amdgcn_perm(0x00040608u, 0x090a0b0cu, sel);
    u32 mask = 0x80808080u - sb;
    return pos ^ ((pos ^ neg) & mask);
}

/* (w13c_fp4_lo_f16x4_, w13c_fp4_hi_f16x4_ hoisted to top kernel preamble) */

static inline f16x16 w13c_fp4_blk_to_f16x16_lo_(u32x4 q, f16x2 dv, u32 e) {
    if (__builtin_expect(e >= 114u && e <= 140u, 1)) {
        u32x2 a0 = w13c_fp4_lo_f16x4_(q[0], dv);
        u32x2 a1 = w13c_fp4_lo_f16x4_(q[1], dv);
        u32x2 a2 = w13c_fp4_lo_f16x4_(q[2], dv);
        u32x2 a3 = w13c_fp4_lo_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } res;
        res.u[0] = a0[0]; res.u[1] = a0[1]; res.u[2] = a1[0]; res.u[3] = a1[1];
        res.u[4] = a2[0]; res.u[5] = a2[1]; res.u[6] = a3[0]; res.u[7] = a3[1];
        return res.f;
    }
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = pack_fp4_pair_e_(e, dv, q[0]&15u, (q[0]>>8)&15u);
    res.u[1] = pack_fp4_pair_e_(e, dv, (q[0]>>16)&15u, (q[0]>>24)&15u);
    res.u[2] = pack_fp4_pair_e_(e, dv, q[1]&15u, (q[1]>>8)&15u);
    res.u[3] = pack_fp4_pair_e_(e, dv, (q[1]>>16)&15u, (q[1]>>24)&15u);
    res.u[4] = pack_fp4_pair_e_(e, dv, q[2]&15u, (q[2]>>8)&15u);
    res.u[5] = pack_fp4_pair_e_(e, dv, (q[2]>>16)&15u, (q[2]>>24)&15u);
    res.u[6] = pack_fp4_pair_e_(e, dv, q[3]&15u, (q[3]>>8)&15u);
    res.u[7] = pack_fp4_pair_e_(e, dv, (q[3]>>16)&15u, (q[3]>>24)&15u);
    return res.f;
}
static inline f16x16 w13c_fp4_blk_to_f16x16_hi_(u32x4 q, f16x2 dv, u32 e) {
    if (__builtin_expect(e >= 114u && e <= 140u, 1)) {
        u32x2 a0 = w13c_fp4_hi_f16x4_(q[0], dv);
        u32x2 a1 = w13c_fp4_hi_f16x4_(q[1], dv);
        u32x2 a2 = w13c_fp4_hi_f16x4_(q[2], dv);
        u32x2 a3 = w13c_fp4_hi_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } res;
        res.u[0] = a0[0]; res.u[1] = a0[1]; res.u[2] = a1[0]; res.u[3] = a1[1];
        res.u[4] = a2[0]; res.u[5] = a2[1]; res.u[6] = a3[0]; res.u[7] = a3[1];
        return res.f;
    }
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = pack_fp4_pair_e_(e, dv, (q[0]>>4)&15u, (q[0]>>12)&15u);
    res.u[1] = pack_fp4_pair_e_(e, dv, (q[0]>>20)&15u, (q[0]>>28)&15u);
    res.u[2] = pack_fp4_pair_e_(e, dv, (q[1]>>4)&15u, (q[1]>>12)&15u);
    res.u[3] = pack_fp4_pair_e_(e, dv, (q[1]>>20)&15u, (q[1]>>28)&15u);
    res.u[4] = pack_fp4_pair_e_(e, dv, (q[2]>>4)&15u, (q[2]>>12)&15u);
    res.u[5] = pack_fp4_pair_e_(e, dv, (q[2]>>20)&15u, (q[2]>>28)&15u);
    res.u[6] = pack_fp4_pair_e_(e, dv, (q[3]>>4)&15u, (q[3]>>12)&15u);
    res.u[7] = pack_fp4_pair_e_(e, dv, (q[3]>>20)&15u, (q[3]>>28)&15u);
    return res.f;
}

static inline void w13c_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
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
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v3) : "v"(t3));
    union { float f; u32 u; } a0, a1, a2, a3, l0, h0, l1, h1, l2, h2, l3, h3;
    a0.f = v0; a1.f = v1; a2.f = v2; a3.f = v3;
    l0.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a0.u);
    h0.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a0.u);
    l1.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a1.u);
    h1.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a1.u);
    l2.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a2.u);
    h2.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a2.u);
    l3.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a3.u);
    h3.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a3.u);
    *o0 = l0.f + h0.f;
    *o1 = l1.f + h1.f;
    *o2 = l2.f + h2.f;
    *o3 = l3.f + h3.f;
}

static inline f16x16 w13c_lds_ld_f16x16_bk64_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline float w13c_ld_b_elem_(w13c_cu8_p sp, u32 idx, u32 btype) {
    if (btype == 0u) return *(const __attribute__((address_space(1))) float *)(sp + (u64)idx * 4u);
    u16 h = *(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u);
    return (btype == 1u) ? fp16_to_f32(h) : bf16_to_f32(h);
}
static inline u32 w13c_ld_b2_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    if (btype == 1u) {
        const __attribute__((address_space(1))) u16 * hp = (const __attribute__((address_space(1))) u16 *)sp;
        u32 a = (k0 < k) ? (u32)hp[k0] : 0u;
        u32 b = (k0 + 1u < k) ? (u32)hp[k0 + 1u] : 0u;
        return a | (b << 16);
    }
    float f0 = (k0 < k) ? w13c_ld_b_elem_(sp, k0, btype) : 0.0f;
    float f1 = (k0 + 1u < k) ? w13c_ld_b_elem_(sp, k0 + 1u, btype) : 0.0f;
    return pack_f16x2_(f0, f1);
}
static inline u32x2 w13c_ld_b4_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    return (u32x2){ w13c_ld_b2_f16_(sp, k0, k, btype), w13c_ld_b2_f16_(sp, k0 + 2u, k, btype) };
}
static inline u32x4 w13c_ld_b8_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 4u; ++j) {
        u32 pk = w13c_ld_b2_f16_(sp, k0 + j * 2u, k, btype);
        if (j == 0u) w0 = pk; else if (j == 1u) w1 = pk; else if (j == 2u) w2 = pk; else w3 = pk;
    }
    return (u32x4){w0, w1, w2, w3};
}
""")

    # =========================================================================
    # 1. DECODE M=1 UNIVERSAL MXFP4 MUL_MAT_ID (4 rows/wave, 8 rows/WG, bx=64)
    #    3D grid (grid_for(n,8), n_slots, n_tokens) -> ZERO integer divisions!
    #    Sequential DRAM streaming + 1-step SW-pipelined + optional ADD_ID bias!
    # =========================================================================
    moe_r4_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_u8_p c", "w13c_ci32_p ids", "w13c_cu8_p bias",
        "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
        "u64 ids_nb0", "u64 ids_nb1", "u64 a_nb1", "u64 a_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 bias_nb0", "u64 bias_nb1",
    ]
    # Helper: grouped MALL-aware load burst (aux=4 dlc when use_dlc, aux=0 cached otherwise)
    # Keeps single s_clause burst on BOTH paths with ZERO whole-body I-cache duplication!
    def _w13c_ld4_r4(sfx, o_e, q_e, ind="                ", decl=True):
        d_e = f"u8 e0_{sfx}, e1_{sfx}, e2_{sfx}, e3_{sfx};\n{ind}u32x2 q0_{sfx}, q1_{sfx}, q2_{sfx}, q3_{sfx};\n" if decl else ""
        def _arm(fn):
            return (
                f"{ind}    e0_{sfx} = {fn}_so_b8_(ra0, {o_e}, se0); e1_{sfx} = {fn}_so_b8_(ra1, {o_e}, se1);\n"
                f"{ind}    e2_{sfx} = {fn}_so_b8_(ra2, {o_e}, se2); e3_{sfx} = {fn}_so_b8_(ra3, {o_e}, se3);\n"
                f"{ind}    q0_{sfx} = {fn}_b64_(ra0, _qo_{sfx}); q1_{sfx} = {fn}_b64_(ra1, _qo_{sfx});\n"
                f"{ind}    q2_{sfx} = {fn}_b64_(ra2, _qo_{sfx}); q3_{sfx} = {fn}_b64_(ra3, _qo_{sfx});"
            )
        return (
            f"{ind}{d_e}"
            f"{ind}u32 _qo_{sfx} = ({o_e}) + ({q_e});\n"
            f"{ind}if (__builtin_expect(use_dlc, 1)) {{\n"
            f"{_arm('w13c_ld_dec_slc')}\n"
            f"{ind}}} else {{\n"
            f"{_arm('w13c_ld_c')}\n"
            f"{ind}}}"
        )

    mxfp4_r4_ld_b = """        w13c_cf32_p bp_ = bf + b_c * 32u + half * 8u;
        f32x4 bl0_ = *(w13c_cf32x4_p)(bp_ + 0u),  bl1_ = *(w13c_cf32x4_p)(bp_ + 4u);
        f32x4 bh0_ = *(w13c_cf32x4_p)(bp_ + 16u), bh1_ = *(w13c_cf32x4_p)(bp_ + 20u);"""
    mxfp4_r4_comp = """        float bsum_ = 12.0f * ((bl0_[0] + bl0_[1] + bl0_[2] + bl0_[3])
                             + (bl1_[0] + bl1_[1] + bl1_[2] + bl1_[3])
                             + (bh0_[0] + bh0_[1] + bh0_[2] + bh0_[3])
                             + (bh1_[0] + bh1_[1] + bh1_[2] + bh1_[3]));
        #define W13C_MX4_ONE_(ACC_, E_, Q_) do { \\
            float p_ = dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[0] & 0x0f0f0f0fu), bl0_) \\
                     + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu), bh0_) \\
                     + dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[1] & 0x0f0f0f0fu), bl1_) \\
                     + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu), bh1_); \\
            (ACC_) += e8m0_half(E_) * (p_ - bsum_); \\
        } while (0)
        W13C_MX4_ONE_(acc0, e0_c, q0_c);
        W13C_MX4_ONE_(acc1, e1_c, q1_c);
        W13C_MX4_ONE_(acc2, e2_c, q2_c);
        W13C_MX4_ONE_(acc3, e3_c, q3_c);
        #undef W13C_MX4_ONE_"""

    for csfx, ld in (("", "w13c_ld_rt"),):
        body_r4 = f"""    const u32 lane  = LID_X() & 31u;
    const u32 wid   = uni_u32_(LID_X() >> 5);
    const u32 ni0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 slot  = uni_u32_(WG_Y());
    const u32 token = uni_u32_(WG_Z());
    if (ni0 >= n || slot >= n_slots || token >= n_tokens) return;
    const bool has1 = (ni0 + 1u < n);
    const bool has2 = (ni0 + 2u < n);
    const bool has3 = (ni0 + 3u < n);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const i32 expert = (i32)uni_u32_((u32)(*(w13c_ci32_p)((w13c_cu8_p)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
        const u32 nblocks = k >> 5;
        const u32 rbytes  = nblocks * 17u;
        const u32 rb0 = uni_u32_(is_soa ? (rbytes * 4u) : rbytes);
        const u32 rb1 = uni_u32_(is_soa ? (has1 ? (rbytes * 4u - 32u) : (rbytes * 4u)) : rbytes);
        const u32 rb2 = uni_u32_(is_soa ? (has2 ? (rbytes * 4u - 64u) : (rbytes * 4u)) : rbytes);
        const u32 rb3 = uni_u32_(is_soa ? (has3 ? (rbytes * 4u - 96u) : (rbytes * 4u)) : rbytes);
        w13c_cu8_p a0 = as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2;
        __amdgpu_buffer_rsrc_t ra0 = w13c_buf_rsrc_(a0, rb0);
        __amdgpu_buffer_rsrc_t ra1 = w13c_buf_rsrc_(has1 ? (a0 + (is_soa ? 32u : a_nb1))      : a0, rb1);
        __amdgpu_buffer_rsrc_t ra2 = w13c_buf_rsrc_(has2 ? (a0 + (is_soa ? 64u : a_nb1 * 2u)) : a0, rb2);
        __amdgpu_buffer_rsrc_t ra3 = w13c_buf_rsrc_(has3 ? (a0 + (is_soa ? 96u : a_nb1 * 3u)) : a0, rb3);
        const u32 bsl = (b_ne1 == 1u) ? 0u : ((slot < b_ne1) ? slot : (slot % b_ne1));
        w13c_cf32_p bf = (w13c_cf32_p)(b + (u64)bsl * b_nb1 + (u64)token * b_nb2);
        const u32 nsteps = nblocks >> 4;
        const u32 bi_l   = lane >> 1;
        const u32 half   = lane & 1u;
        const u32 sub    = bi_l & 1u;
        const u32 se0    = uni_u32_(is_soa ? 128u : 0u);
        const u32 se1    = uni_u32_(is_soa ? 98u  : 0u);
        const u32 se2    = uni_u32_(is_soa ? 68u  : 0u);
        const u32 se3    = uni_u32_(is_soa ? 38u  : 0u);
        const u32 o_e0   = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + 1u + half * 8u)) - o_e0;
        const u32 step_o = uni_u32_(is_soa ? 1088u : 272u);
        const u32 b_tail = (nsteps << 4) + bi_l;
        const bool has_tail = (b_tail < nblocks);
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = o_e0;
{_w13c_ld4_r4("c", "o_c", "q_delta", "            ", True)}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                // vmcnt FIFO order: issue L0-hit B_curr BEFORE DRAM A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{mxfp4_r4_ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
{_w13c_ld4_r4("n", "o_n", "q_delta", "                ", True)}
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_r4_comp}
                b_c = b_n; o_c = o_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
{mxfp4_r4_ld_b}
                u8 e0_t = 0u, e1_t = 0u, e2_t = 0u, e3_t = 0u;
                u32x2 q0_t = {{0u, 0u}}, q1_t = {{0u, 0u}}, q2_t = {{0u, 0u}}, q3_t = {{0u, 0u}};
                if (has_tail) {{
                    u32 o_t = o_e0 + nsteps * step_o;
{_w13c_ld4_r4("t", "o_t", "q_delta", "                    ", False)}
                }}
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_r4_comp}
                if (has_tail) {{
                    b_c = b_tail; e0_c = e0_t; e1_c = e1_t; e2_c = e2_t; e3_c = e3_t;
                    q0_c = q0_t; q1_c = q1_t; q2_c = q2_t; q3_c = q3_t;
                    {{
{mxfp4_r4_ld_b}
{mxfp4_r4_comp}
                    }}
                }}
            }}
        }} else if (has_tail) {{
            u32 b_c = b_tail;
            u32 o_c = o_e0;
{mxfp4_r4_ld_b}
{_w13c_ld4_r4("c", "o_c", "q_delta", "            ", True)}
            __builtin_amdgcn_sched_barrier(0);
{mxfp4_r4_comp}
        }}
    }}
    float s0, s1, s2, s3;
    w13c_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
    if (lane == 0u) {{
        u64 base = (u64)slot * c_nb1 + (u64)token * c_nb2;
        if (expert >= 0) {{
            if (bias) {{
                w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
                s0 += *(w13c_cf32_p)(brow + (u64)(ni0 + 0u) * bias_nb0);
                if (has1) s1 += *(w13c_cf32_p)(brow + (u64)(ni0 + 1u) * bias_nb0);
                if (has2) s2 += *(w13c_cf32_p)(brow + (u64)(ni0 + 2u) * bias_nb0);
                if (has3) s3 += *(w13c_cf32_p)(brow + (u64)(ni0 + 3u) * bias_nb0);
            }}
            *(w13c_f32_p)(c + (u64)(ni0 + 0u) * c_nb0 + base) = s0;
            if (has1) *(w13c_f32_p)(c + (u64)(ni0 + 1u) * c_nb0 + base) = s1;
            if (has2) *(w13c_f32_p)(c + (u64)(ni0 + 2u) * c_nb0 + base) = s2;
            if (has3) *(w13c_f32_p)(c + (u64)(ni0 + 3u) * c_nb0 + base) = s3;
        }} else {{
            *(w13c_f32_p)(c + (u64)(ni0 + 0u) * c_nb0 + base) = 0.0f;
            if (has1) *(w13c_f32_p)(c + (u64)(ni0 + 1u) * c_nb0 + base) = 0.0f;
            if (has2) *(w13c_f32_p)(c + (u64)(ni0 + 2u) * c_nb0 + base) = 0.0f;
            if (has3) *(w13c_f32_p)(c + (u64)(ni0 + 3u) * c_nb0 + base) = 0.0f;
        }}
    }}"""
        # k_mall_moe_r4_mxfp4 & k_moe_down_wsum_fast_{mxfp4,m4_mxfp4} removed (-3; routed to universal k_moe_down_wsum_m{1,4}_mxfp4); keep w13c_* helpers for universal MoE
        return out

    # =========================================================================
    # 2. DECODE M=1 FUSED MXFP4 DOWN + OPTIONAL ADD_ID BIAS + MUL(PROBS) + SUM
    #    4 rows/wave, 8 rows/WG (bx=64), 1 DPP reduce across ALL slots, pipelined K-tail!
    # =========================================================================
    moe_dn1_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_cu8_p probs", "w13c_u8_p c",
        "w13c_ci32_p ids", "w13c_cu8_p bias",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 p_nb1", "u64 c_nb0",
        "u64 bias_nb0", "u64 bias_nb1",
    ]
    mxfp4_dn1_ld_b = """            w13c_cf32_p bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(w13c_cf32x4_p)(bp_ + 0u),  bl1_ = *(w13c_cf32x4_p)(bp_ + 4u);
            f32x4 bh0_ = *(w13c_cf32x4_p)(bp_ + 16u), bh1_ = *(w13c_cf32x4_p)(bp_ + 20u);"""
    mxfp4_dn1_comp = """            float bsum_ = 12.0f * ((bl0_[0] + bl0_[1] + bl0_[2] + bl0_[3])
                                 + (bl1_[0] + bl1_[1] + bl1_[2] + bl1_[3])
                                 + (bh0_[0] + bh0_[1] + bh0_[2] + bh0_[3])
                                 + (bh1_[0] + bh1_[1] + bh1_[2] + bh1_[3]));
            #define W13C_DN1_ONE_(ACC_, E_, Q_) do { \\
                float p_ = dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[0] & 0x0f0f0f0fu), bl0_) \\
                         + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu), bh0_) \\
                         + dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[1] & 0x0f0f0f0fu), bl1_) \\
                         + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu), bh1_); \\
                (ACC_) += (e8m0_half(E_) * pr) * (p_ - bsum_); \\
            } while (0)
            W13C_DN1_ONE_(tot0, e0_c, q0_c);
            W13C_DN1_ONE_(tot1, e1_c, q1_c);
            W13C_DN1_ONE_(tot2, e2_c, q2_c);
            W13C_DN1_ONE_(tot3, e3_c, q3_c);
            #undef W13C_DN1_ONE_"""

    for csfx, ld in (("", "w13c_ld_rt"),):
        body_dn1 = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 4u);
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u < n);
    const bool has2 = (ni0 + 2u < n);
    const bool has3 = (ni0 + 3u < n);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    const u32 rbytes  = nblocks * 17u;
    const u32 rb0 = uni_u32_(is_soa ? (rbytes * 4u) : rbytes);
    const u32 rb1 = uni_u32_(is_soa ? (has1 ? (rbytes * 4u - 32u) : (rbytes * 4u)) : rbytes);
    const u32 rb2 = uni_u32_(is_soa ? (has2 ? (rbytes * 4u - 64u) : (rbytes * 4u)) : rbytes);
    const u32 rb3 = uni_u32_(is_soa ? (has3 ? (rbytes * 4u - 96u) : (rbytes * 4u)) : rbytes);
    const u32 bi_l    = lane >> 1;
    const u32 half    = lane & 1u;
    const u32 sub     = bi_l & 1u;
    const u32 se0     = uni_u32_(is_soa ? 128u : 0u);
    const u32 se1     = uni_u32_(is_soa ? 98u  : 0u);
    const u32 se2     = uni_u32_(is_soa ? 68u  : 0u);
    const u32 se3     = uni_u32_(is_soa ? 38u  : 0u);
    const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
    const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + 1u + half * 8u)) - o_e0;
    const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
    const u32 b_tail  = (nsteps << 4) + bi_l;
    const bool has_tail = (b_tail < nblocks);
    w13c_cu8_p ids_b  = (w13c_cu8_p)ids;
    w13c_cu8_p row_a0 = as + (u64)ni0 * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = 0u; sl < n_slots; ++sl) {{
        const i32 expert = (i32)uni_u32_((u32)(*(w13c_ci32_p)(ids_b + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        const float pr = *(w13c_cf32_p)(probs + (u64)sl * p_nb1);
        w13c_cu8_p a0 = row_a0 + (u64)(u32)expert * a_nb2;
        __amdgpu_buffer_rsrc_t ra0 = w13c_buf_rsrc_(a0, rb0);
        __amdgpu_buffer_rsrc_t ra1 = w13c_buf_rsrc_(has1 ? (a0 + (is_soa ? 32u : a_nb1))      : a0, rb1);
        __amdgpu_buffer_rsrc_t ra2 = w13c_buf_rsrc_(has2 ? (a0 + (is_soa ? 64u : a_nb1 * 2u)) : a0, rb2);
        __amdgpu_buffer_rsrc_t ra3 = w13c_buf_rsrc_(has3 ? (a0 + (is_soa ? 96u : a_nb1 * 3u)) : a0, rb3);
        const u32 bsl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
        w13c_cf32_p bf = (w13c_cf32_p)(b + (u64)bsl * b_nb1);
        if (lane == 0u && bias) {{
            w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
            tot0 += pr * (*(w13c_cf32_p)(brow + (u64)(ni0 + 0u) * bias_nb0));
            if (has1) tot1 += pr * (*(w13c_cf32_p)(brow + (u64)(ni0 + 1u) * bias_nb0));
            if (has2) tot2 += pr * (*(w13c_cf32_p)(brow + (u64)(ni0 + 2u) * bias_nb0));
            if (has3) tot3 += pr * (*(w13c_cf32_p)(brow + (u64)(ni0 + 3u) * bias_nb0));
        }}
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = o_e0;
{_w13c_ld4_r4("c", "o_c", "q_delta", "            ", True)}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                // vmcnt FIFO order: issue L0-hit B_curr BEFORE DRAM A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{mxfp4_dn1_ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
{_w13c_ld4_r4("n", "o_n", "q_delta", "                ", True)}
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_dn1_comp}
                b_c = b_n; o_c = o_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
{mxfp4_dn1_ld_b}
                u8 e0_t = 0u, e1_t = 0u, e2_t = 0u, e3_t = 0u;
                u32x2 q0_t = {{0u, 0u}}, q1_t = {{0u, 0u}}, q2_t = {{0u, 0u}}, q3_t = {{0u, 0u}};
                if (has_tail) {{
                    u32 o_t = o_e0 + nsteps * step_o;
{_w13c_ld4_r4("t", "o_t", "q_delta", "                    ", False)}
                }}
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_dn1_comp}
                if (has_tail) {{
                    b_c = b_tail; e0_c = e0_t; e1_c = e1_t; e2_c = e2_t; e3_c = e3_t;
                    q0_c = q0_t; q1_c = q1_t; q2_c = q2_t; q3_c = q3_t;
                    {{
{mxfp4_dn1_ld_b}
{mxfp4_dn1_comp}
                    }}
                }}
            }}
        }} else if (has_tail) {{
            u32 b_c = b_tail;
            u32 o_c = o_e0;
{mxfp4_dn1_ld_b}
{_w13c_ld4_r4("c", "o_c", "q_delta", "            ", True)}
            __builtin_amdgcn_sched_barrier(0);
{mxfp4_dn1_comp}
        }}
    }}
    float s0, s1, s2, s3;
    w13c_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {{
        *(w13c_f32_p)(c + (u64)(ni0 + 0u) * c_nb0) = s0;
        if (has1) *(w13c_f32_p)(c + (u64)(ni0 + 1u) * c_nb0) = s1;
        if (has2) *(w13c_f32_p)(c + (u64)(ni0 + 2u) * c_nb0) = s2;
        if (has3) *(w13c_f32_p)(c + (u64)(ni0 + 3u) * c_nb0) = s3;
    }}"""
        out.append(emit_kernel("k_moe_down_wsum_fast_mxfp4", moe_dn1_params + ["u32 kfd_slc"], body_dn1, occ_64))

    # =========================================================================
    # 3. SMALL-BATCH M=2..8 EXPERT-DEDUP MXFP4 MUL_MAT_ID (4 rows/wave, bx=64)
    #    Reads each unique active expert's MXFP4 weights ONCE across cnt=1..4 pairs
    #    Branchless B loads + 1-step SW-pipelined + pipelined K-tail + optional ADD_ID bias!
    # =========================================================================
    moe_dedup_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_u8_p c", "w13c_cu32_p tasks_buf", "w13c_cu8_p bias",
        "u32 n", "u32 k", "u32 b_ne1",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 bias_nb0", "u64 bias_nb1",
    ]
    dedup_m4_dot = """            #define W13C_DM4_ROW_(A0_, A1_, A2_, A3_, E_, Q_) do { \\
                float df_ = e8m0_half(E_); \\
                float n12_ = -12.0f * df_; \\
                u32 ul_ = w13c_fp4_u8x4_((Q_) & 0x0f0f0f0fu); \\
                float f0_ = (float)(ul_ & 0xffu) * df_ + n12_; \\
                float f1_ = (float)((ul_ >> 8) & 0xffu) * df_ + n12_; \\
                float f2_ = (float)((ul_ >> 16) & 0xffu) * df_ + n12_; \\
                float f3_ = (float)(ul_ >> 24) * df_ + n12_; \\
                (A0_) += f0_*bl0[0] + f1_*bl0[1] + f2_*bl0[2] + f3_*bl0[3]; \\
                (A1_) += f0_*bl1[0] + f1_*bl1[1] + f2_*bl1[2] + f3_*bl1[3]; \\
                (A2_) += f0_*bl2[0] + f1_*bl2[1] + f2_*bl2[2] + f3_*bl2[3]; \\
                (A3_) += f0_*bl3[0] + f1_*bl3[1] + f2_*bl3[2] + f3_*bl3[3]; \\
                u32 uh_ = w13c_fp4_u8x4_(((Q_) >> 4) & 0x0f0f0f0fu); \\
                float g0_ = (float)(uh_ & 0xffu) * df_ + n12_; \\
                float g1_ = (float)((uh_ >> 8) & 0xffu) * df_ + n12_; \\
                float g2_ = (float)((uh_ >> 16) & 0xffu) * df_ + n12_; \\
                float g3_ = (float)(uh_ >> 24) * df_ + n12_; \\
                (A0_) += g0_*bh0[0] + g1_*bh0[1] + g2_*bh0[2] + g3_*bh0[3]; \\
                (A1_) += g0_*bh1[0] + g1_*bh1[1] + g2_*bh1[2] + g3_*bh1[3]; \\
                (A2_) += g0_*bh2[0] + g1_*bh2[1] + g2_*bh2[2] + g3_*bh2[3]; \\
                (A3_) += g0_*bh3[0] + g1_*bh3[1] + g2_*bh3[2] + g3_*bh3[3]; \\
            } while (0)
            W13C_DM4_ROW_(acc00, acc01, acc02, acc03, e0_c, q0_c);
            W13C_DM4_ROW_(acc10, acc11, acc12, acc13, e1_c, q1_c);
            W13C_DM4_ROW_(acc20, acc21, acc22, acc23, e2_c, q2_c);
            W13C_DM4_ROW_(acc30, acc31, acc32, acc33, e3_c, q3_c);
            #undef W13C_DM4_ROW_"""

    for csfx, ld in (("", "w13c_ld_rt"),):
        body_dedup = f"""    const u32 lane    = LID_X() & 31u;
    const u32 wid     = uni_u32_(LID_X() >> 5);
    const u32 ni0     = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni0 >= n) return;
    const bool has1   = (ni0 + 1u < n);
    const bool has2   = (ni0 + 2u < n);
    const bool has3   = (ni0 + 3u < n);
    const u32 tbase   = 4u + task_id * 6u;
    const i32 expert  = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt     = uni_u32_(tasks_buf[tbase + 1u]);
    const u32 p0      = uni_u32_(tasks_buf[tbase + 2u]);
    const u32 p1      = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
    const u32 p2      = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
    const u32 p3      = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
    const u32 s0_ = p0 & 0xffffu, t0_ = p0 >> 16;
    const u32 s1_ = p1 & 0xffffu, t1_ = p1 >> 16;
    const u32 s2_ = p2 & 0xffffu, t2_ = p2 >> 16;
    const u32 s3_ = p3 & 0xffffu, t3_ = p3 >> 16;
    if (expert < 0) {{
        if (lane == 0u) {{
            #define W13C_Z4_(SL_, TK_) do {{ \\
                u64 bo_ = (u64)(SL_) * c_nb1 + (u64)(TK_) * c_nb2; \\
                *(w13c_f32_p)(c + (u64)(ni0 + 0u) * c_nb0 + bo_) = 0.0f; \\
                if (has1) *(w13c_f32_p)(c + (u64)(ni0 + 1u) * c_nb0 + bo_) = 0.0f; \\
                if (has2) *(w13c_f32_p)(c + (u64)(ni0 + 2u) * c_nb0 + bo_) = 0.0f; \\
                if (has3) *(w13c_f32_p)(c + (u64)(ni0 + 3u) * c_nb0 + bo_) = 0.0f; \\
            }} while (0)
            W13C_Z4_(s0_, t0_);
            if (cnt > 1u) W13C_Z4_(s1_, t1_);
            if (cnt > 2u) W13C_Z4_(s2_, t2_);
            if (cnt > 3u) W13C_Z4_(s3_, t3_);
            #undef W13C_Z4_
        }}
        return;
    }}
    const u32 nblocks = k >> 5;
    const u32 rbytes  = nblocks * 17u;
    w13c_cu8_p a0 = as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2;
    __amdgpu_buffer_rsrc_t ra0 = w13c_buf_rsrc_(a0, rbytes);
    __amdgpu_buffer_rsrc_t ra1 = w13c_buf_rsrc_(has1 ? (a0 + a_nb1)      : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra2 = w13c_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u) : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra3 = w13c_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u) : a0, rbytes);
    w13c_cf32_p bp0 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : (s0_ % b_ne1)) * b_nb1 + (u64)t0_ * b_nb2);
    if (cnt == 1u) {{
        w13c_cf32_p bf = bp0;
        const u32 nsteps = nblocks >> 4;
        const u32 bi_l   = lane >> 1;
        const u32 half   = lane & 1u;
        const u32 q_add  = 1u + half * 8u;
        const u32 b_tail = (nsteps << 4) + bi_l;
        const bool has_tail = (b_tail < nblocks);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = b_c * 17u;
            u8    e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8    e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32x2 q0_c = {ld}_b64_(ra0, o_c + q_add), q1_c = {ld}_b64_(ra1, o_c + q_add);
            u32x2 q2_c = {ld}_b64_(ra2, o_c + q_add), q3_c = {ld}_b64_(ra3, o_c + q_add);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 b_n = s * 16u + bi_l;
                u32 o_n = b_n * 17u;
                u8    e0_n = {ld}_b8_(ra0, o_n), e1_n = {ld}_b8_(ra1, o_n);
                u8    e2_n = {ld}_b8_(ra2, o_n), e3_n = {ld}_b8_(ra3, o_n);
                u32x2 q0_n = {ld}_b64_(ra0, o_n + q_add), q1_n = {ld}_b64_(ra1, o_n + q_add);
                u32x2 q2_n = {ld}_b64_(ra2, o_n + q_add), q3_n = {ld}_b64_(ra3, o_n + q_add);
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_r4_comp}
                b_c = b_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            u8 e0_t = 0u, e1_t = 0u, e2_t = 0u, e3_t = 0u;
            u32x2 q0_t = {{0u, 0u}}, q1_t = {{0u, 0u}}, q2_t = {{0u, 0u}}, q3_t = {{0u, 0u}};
            if (has_tail) {{
                u32 o_t = b_tail * 17u;
                e0_t = {ld}_b8_(ra0, o_t); e1_t = {ld}_b8_(ra1, o_t);
                e2_t = {ld}_b8_(ra2, o_t); e3_t = {ld}_b8_(ra3, o_t);
                q0_t = {ld}_b64_(ra0, o_t + q_add); q1_t = {ld}_b64_(ra1, o_t + q_add);
                q2_t = {ld}_b64_(ra2, o_t + q_add); q3_t = {ld}_b64_(ra3, o_t + q_add);
            }}
            __builtin_amdgcn_sched_barrier(0);
{mxfp4_r4_comp}
            if (has_tail) {{
                b_c = b_tail; e0_c = e0_t; e1_c = e1_t; e2_c = e2_t; e3_c = e3_t;
                q0_c = q0_t; q1_c = q1_t; q2_c = q2_t; q3_c = q3_t;
{mxfp4_r4_comp}
            }}
        }} else if (has_tail) {{
            u32 b_c = b_tail;
            u32 o_c = b_c * 17u;
            u8    e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8    e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32x2 q0_c = {ld}_b64_(ra0, o_c + q_add), q1_c = {ld}_b64_(ra1, o_c + q_add);
            u32x2 q2_c = {ld}_b64_(ra2, o_c + q_add), q3_c = {ld}_b64_(ra3, o_c + q_add);
{mxfp4_r4_comp}
        }}
        float s0, s1, s2, s3;
        w13c_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
        if (lane == 0u) {{
            if (bias) {{
                w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
                s0 += *(w13c_cf32_p)(brow + (u64)(ni0 + 0u) * bias_nb0);
                if (has1) s1 += *(w13c_cf32_p)(brow + (u64)(ni0 + 1u) * bias_nb0);
                if (has2) s2 += *(w13c_cf32_p)(brow + (u64)(ni0 + 2u) * bias_nb0);
                if (has3) s3 += *(w13c_cf32_p)(brow + (u64)(ni0 + 3u) * bias_nb0);
            }}
            u64 base = (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2;
            *(w13c_f32_p)(c + (u64)(ni0 + 0u) * c_nb0 + base) = s0;
            if (has1) *(w13c_f32_p)(c + (u64)(ni0 + 1u) * c_nb0 + base) = s1;
            if (has2) *(w13c_f32_p)(c + (u64)(ni0 + 2u) * c_nb0 + base) = s2;
            if (has3) *(w13c_f32_p)(c + (u64)(ni0 + 3u) * c_nb0 + base) = s3;
        }}
    }} else {{
        w13c_cf32_p bp1 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : (s1_ % b_ne1)) * b_nb1 + (u64)t1_ * b_nb2);
        w13c_cf32_p bp2 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : (s2_ % b_ne1)) * b_nb1 + (u64)t2_ * b_nb2);
        w13c_cf32_p bp3 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : (s3_ % b_ne1)) * b_nb1 + (u64)t3_ * b_nb2);
        const u32 nsteps = nblocks >> 3;
        const u32 bi_l   = lane >> 2;
        const u32 g      = lane & 3u;
        const u32 q_add  = 1u + g * 4u;
        const u32 b_tail = (nsteps << 3) + bi_l;
        const bool has_tail = (b_tail < nblocks);
        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
        float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
        float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = b_c * 17u;
            u8  e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8  e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32 q0_c = {ld}_b32_(ra0, o_c + q_add), q1_c = {ld}_b32_(ra1, o_c + q_add);
            u32 q2_c = {ld}_b32_(ra2, o_c + q_add), q3_c = {ld}_b32_(ra3, o_c + q_add);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(w13c_cf32x4_p)(bp0 + kb), bh0 = *(w13c_cf32x4_p)(bp0 + kb + 16u);
                f32x4 bl1 = *(w13c_cf32x4_p)(bp1 + kb), bh1 = *(w13c_cf32x4_p)(bp1 + kb + 16u);
                f32x4 bl2 = *(w13c_cf32x4_p)(bp2 + kb), bh2 = *(w13c_cf32x4_p)(bp2 + kb + 16u);
                f32x4 bl3 = *(w13c_cf32x4_p)(bp3 + kb), bh3 = *(w13c_cf32x4_p)(bp3 + kb + 16u);
                u32 b_n = s * 8u + bi_l;
                u32 o_n = b_n * 17u;
                u8  e0_n = {ld}_b8_(ra0, o_n), e1_n = {ld}_b8_(ra1, o_n);
                u8  e2_n = {ld}_b8_(ra2, o_n), e3_n = {ld}_b8_(ra3, o_n);
                u32 q0_n = {ld}_b32_(ra0, o_n + q_add), q1_n = {ld}_b32_(ra1, o_n + q_add);
                u32 q2_n = {ld}_b32_(ra2, o_n + q_add), q3_n = {ld}_b32_(ra3, o_n + q_add);
                __builtin_amdgcn_sched_barrier(0);
{dedup_m4_dot}
                b_c = b_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            u8 e0_t = 0u, e1_t = 0u, e2_t = 0u, e3_t = 0u;
            u32 q0_t = 0u, q1_t = 0u, q2_t = 0u, q3_t = 0u;
            if (has_tail) {{
                u32 o_t = b_tail * 17u;
                e0_t = {ld}_b8_(ra0, o_t); e1_t = {ld}_b8_(ra1, o_t);
                e2_t = {ld}_b8_(ra2, o_t); e3_t = {ld}_b8_(ra3, o_t);
                q0_t = {ld}_b32_(ra0, o_t + q_add); q1_t = {ld}_b32_(ra1, o_t + q_add);
                q2_t = {ld}_b32_(ra2, o_t + q_add); q3_t = {ld}_b32_(ra3, o_t + q_add);
            }}
            {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(w13c_cf32x4_p)(bp0 + kb), bh0 = *(w13c_cf32x4_p)(bp0 + kb + 16u);
                f32x4 bl1 = *(w13c_cf32x4_p)(bp1 + kb), bh1 = *(w13c_cf32x4_p)(bp1 + kb + 16u);
                f32x4 bl2 = *(w13c_cf32x4_p)(bp2 + kb), bh2 = *(w13c_cf32x4_p)(bp2 + kb + 16u);
                f32x4 bl3 = *(w13c_cf32x4_p)(bp3 + kb), bh3 = *(w13c_cf32x4_p)(bp3 + kb + 16u);
                __builtin_amdgcn_sched_barrier(0);
{dedup_m4_dot}
            }}
            if (has_tail) {{
                e0_c = e0_t; e1_c = e1_t; e2_c = e2_t; e3_c = e3_t;
                q0_c = q0_t; q1_c = q1_t; q2_c = q2_t; q3_c = q3_t;
                u32 kb = b_tail * 32u + g * 4u;
                f32x4 bl0 = *(w13c_cf32x4_p)(bp0 + kb), bh0 = *(w13c_cf32x4_p)(bp0 + kb + 16u);
                f32x4 bl1 = *(w13c_cf32x4_p)(bp1 + kb), bh1 = *(w13c_cf32x4_p)(bp1 + kb + 16u);
                f32x4 bl2 = *(w13c_cf32x4_p)(bp2 + kb), bh2 = *(w13c_cf32x4_p)(bp2 + kb + 16u);
                f32x4 bl3 = *(w13c_cf32x4_p)(bp3 + kb), bh3 = *(w13c_cf32x4_p)(bp3 + kb + 16u);
{dedup_m4_dot}
            }}
        }} else if (has_tail) {{
            u32 o_c = b_tail * 17u;
            u8  e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8  e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32 q0_c = {ld}_b32_(ra0, o_c + q_add), q1_c = {ld}_b32_(ra1, o_c + q_add);
            u32 q2_c = {ld}_b32_(ra2, o_c + q_add), q3_c = {ld}_b32_(ra3, o_c + q_add);
            u32 kb = b_tail * 32u + g * 4u;
            f32x4 bl0 = *(w13c_cf32x4_p)(bp0 + kb), bh0 = *(w13c_cf32x4_p)(bp0 + kb + 16u);
            f32x4 bl1 = *(w13c_cf32x4_p)(bp1 + kb), bh1 = *(w13c_cf32x4_p)(bp1 + kb + 16u);
            f32x4 bl2 = *(w13c_cf32x4_p)(bp2 + kb), bh2 = *(w13c_cf32x4_p)(bp2 + kb + 16u);
            f32x4 bl3 = *(w13c_cf32x4_p)(bp3 + kb), bh3 = *(w13c_cf32x4_p)(bp3 + kb + 16u);
{dedup_m4_dot}
        }}
        float s00, s01, s02, s03, s10, s11, s12, s13, s20, s21, s22, s23, s30, s31, s32, s33;
        w13c_warp_sum4_dpp_(&s00, &s01, &s02, &s03, acc00, acc01, acc02, acc03);
        w13c_warp_sum4_dpp_(&s10, &s11, &s12, &s13, acc10, acc11, acc12, acc13);
        w13c_warp_sum4_dpp_(&s20, &s21, &s22, &s23, acc20, acc21, acc22, acc23);
        w13c_warp_sum4_dpp_(&s30, &s31, &s32, &s33, acc30, acc31, acc32, acc33);
        if (lane == 0u) {{
            float bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;
            if (bias) {{
                w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
                bv0 = *(w13c_cf32_p)(brow + (u64)(ni0 + 0u) * bias_nb0);
                if (has1) bv1 = *(w13c_cf32_p)(brow + (u64)(ni0 + 1u) * bias_nb0);
                if (has2) bv2 = *(w13c_cf32_p)(brow + (u64)(ni0 + 2u) * bias_nb0);
                if (has3) bv3 = *(w13c_cf32_p)(brow + (u64)(ni0 + 3u) * bias_nb0);
            }}
            #define W13C_DM4_ST_(RR_, COND_, BV_, V0_, V1_, V2_, V3_) do {{ \\
                if (COND_) {{ \\
                    u64 ro_ = (u64)(RR_) * c_nb0; \\
                    *(w13c_f32_p)(c + ro_ + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = (V0_) + (BV_); \\
                    *(w13c_f32_p)(c + ro_ + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = (V1_) + (BV_); \\
                    if (cnt > 2u) *(w13c_f32_p)(c + ro_ + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = (V2_) + (BV_); \\
                    if (cnt > 3u) *(w13c_f32_p)(c + ro_ + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = (V3_) + (BV_); \\
                }} \\
            }} while (0)
            W13C_DM4_ST_(ni0 + 0u, true, bv0, s00, s01, s02, s03);
            W13C_DM4_ST_(ni0 + 1u, has1, bv1, s10, s11, s12, s13);
            W13C_DM4_ST_(ni0 + 2u, has2, bv2, s20, s21, s22, s23);
            W13C_DM4_ST_(ni0 + 3u, has3, bv3, s30, s31, s32, s33);
            #undef W13C_DM4_ST_
        }}
    }}"""
        # Legacy k_moe_m4_dedup_mxfp4 removed (-1; k_mall_moe_r4_mxfp4 3D grid handles M=2..8 standalone)

    # =========================================================================
    # 4. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MXFP4 DOWN + BIAS + PROBS + SUM
    #    - m4: 4 rows/wave (8 rows/WG -> grid_for(n,8), ZERO tail wave on 40 CUs, 4x B reuse!)
    #    - m8: 2 rows/wave (4 rows/WG -> grid_for(n,4), 2x B reuse, <=112 VGPRs!)
    #    1-step SW-pipelined + pipelined K-tail + 100% branchless B loads, ZERO atomics!
    # =========================================================================
    moe_dnm_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_cu8_p probs", "w13c_u8_p c",
        "w13c_cu32_p tasks_buf", "w13c_cu8_p bias",
        "u32 n", "u32 m", "u32 k", "u32 b_ne1",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bias_nb0", "u64 bias_nb1",
    ]

    for mmax, nrows in ((4, 4),):
        c1_calls = "\n".join(f"                W13C_DNM1_ONE_(d{r}_0, e{r}_c, q{r}_c);" for r in range(nrows))
        dnm_c1_ld_b = """                w13c_cf32_p bp_ = bp0 + b_c * 32u + half1 * 8u;
                f32x4 bl0_ = *(w13c_cf32x4_p)(bp_ + 0u),  bl1_ = *(w13c_cf32x4_p)(bp_ + 4u);
                f32x4 bh0_ = *(w13c_cf32x4_p)(bp_ + 16u), bh1_ = *(w13c_cf32x4_p)(bp_ + 20u);"""
        dnm_c1_comp = f"""                float bsum_ = 12.0f * ((bl0_[0]+bl0_[1]+bl0_[2]+bl0_[3]) + (bl1_[0]+bl1_[1]+bl1_[2]+bl1_[3])
                                     + (bh0_[0]+bh0_[1]+bh0_[2]+bh0_[3]) + (bh1_[0]+bh1_[1]+bh1_[2]+bh1_[3]));
                #define W13C_DNM1_ONE_(ACC_, E_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[0] & 0x0f0f0f0fu), bl0_) \\
                             + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu), bh0_) \\
                             + dot4_u8_f32x4_(w13c_fp4_u8x4_((Q_)[1] & 0x0f0f0f0fu), bl1_) \\
                             + dot4_u8_f32x4_(w13c_fp4_u8x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu), bh1_); \\
                    (ACC_) += e8m0_half(E_) * (p_ - bsum_); \\
                }} while (0)
{c1_calls}
                #undef W13C_DNM1_ONE_"""

        cm_calls_01 = "\n".join(f"                W13C_DNMM_ROW_(d{r}_0, d{r}_1, d{r}_2, d{r}_3, e{r}_c, q{r}_c);" for r in range(min(2, nrows)))
        cm_calls_23 = "\n".join(f"                W13C_DNMM_ROW_(d{r}_0, d{r}_1, d{r}_2, d{r}_3, e{r}_c, q{r}_c);" for r in range(2, nrows))
        # 2-phase compact f16x2 B + 5-op exact FP4 E2M1 dequant ONCE -> v_dot2_f32_f16 (cuts B VGPRs 32->16!)
        dnm_cm_ld_b_pre = """                u32 kb = b_c * 32u + gm * 4u;
                f32x4 bl0 = *(w13c_cf32x4_p)(bp0 + kb), bh0 = *(w13c_cf32x4_p)(bp0 + kb + 16u);
                f32x4 bl1 = *(w13c_cf32x4_p)(bp1 + kb), bh1 = *(w13c_cf32x4_p)(bp1 + kb + 16u);
                __builtin_amdgcn_sched_barrier(0);
                u32 bl01_0 = w13c_pk_f16_(bl0[0], bl0[1]), bl23_0 = w13c_pk_f16_(bl0[2], bl0[3]);
                u32 bh01_0 = w13c_pk_f16_(bh0[0], bh0[1]), bh23_0 = w13c_pk_f16_(bh0[2], bh0[3]);
                u32 bl01_1 = w13c_pk_f16_(bl1[0], bl1[1]), bl23_1 = w13c_pk_f16_(bl1[2], bl1[3]);
                u32 bh01_1 = w13c_pk_f16_(bh1[0], bh1[1]), bh23_1 = w13c_pk_f16_(bh1[2], bh1[3]);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 bl2 = *(w13c_cf32x4_p)(bp2 + kb), bh2 = *(w13c_cf32x4_p)(bp2 + kb + 16u);
                f32x4 bl3 = *(w13c_cf32x4_p)(bp3 + kb), bh3 = *(w13c_cf32x4_p)(bp3 + kb + 16u);
                __builtin_amdgcn_sched_barrier(0);
                u32 bl01_2 = w13c_pk_f16_(bl2[0], bl2[1]), bl23_2 = w13c_pk_f16_(bl2[2], bl2[3]);
                u32 bh01_2 = w13c_pk_f16_(bh2[0], bh2[1]), bh23_2 = w13c_pk_f16_(bh2[2], bh2[3]);
                u32 bl01_3 = w13c_pk_f16_(bl3[0], bl3[1]), bl23_3 = w13c_pk_f16_(bl3[2], bl3[3]);
                u32 bh01_3 = w13c_pk_f16_(bh3[0], bh3[1]), bh23_3 = w13c_pk_f16_(bh3[2], bh3[3]);
                __builtin_amdgcn_sched_barrier(0);"""
        dnm_cm_dot = f"""                #define W13C_DNMM_ROW_(A0_, A1_, A2_, A3_, E_, Q_) do {{ \\
                    float df_ = e8m0_half(E_); \\
                    u32 wa_, wb_; \\
                    w13c_fp4_lo_f16x2_((Q_), &wa_, &wb_); \\
                    float s0_ = 0.0f, s1_ = 0.0f, s2_ = 0.0f, s3_ = 0.0f; \\
                    s0_ = w13c_dot2_(wa_, bl01_0, s0_); s0_ = w13c_dot2_(wb_, bl23_0, s0_); \\
                    s1_ = w13c_dot2_(wa_, bl01_1, s1_); s1_ = w13c_dot2_(wb_, bl23_1, s1_); \\
                    s2_ = w13c_dot2_(wa_, bl01_2, s2_); s2_ = w13c_dot2_(wb_, bl23_2, s2_); \\
                    s3_ = w13c_dot2_(wa_, bl01_3, s3_); s3_ = w13c_dot2_(wb_, bl23_3, s3_); \\
                    w13c_fp4_hi_f16x2_((Q_), &wa_, &wb_); \\
                    s0_ = w13c_dot2_(wa_, bh01_0, s0_); s0_ = w13c_dot2_(wb_, bh23_0, s0_); \\
                    s1_ = w13c_dot2_(wa_, bh01_1, s1_); s1_ = w13c_dot2_(wb_, bh23_1, s1_); \\
                    s2_ = w13c_dot2_(wa_, bh01_2, s2_); s2_ = w13c_dot2_(wb_, bh23_2, s2_); \\
                    s3_ = w13c_dot2_(wa_, bh01_3, s3_); s3_ = w13c_dot2_(wb_, bh23_3, s3_); \\
                    (A0_) += df_ * s0_; (A1_) += df_ * s1_; (A2_) += df_ * s2_; (A3_) += df_ * s3_; \\
                }} while (0)
{cm_calls_01}
                __builtin_amdgcn_sched_barrier(0);
{cm_calls_23}
                #undef W13C_DNMM_ROW_"""

        def _dnm_accum_nr(tok_v, pr_v, d_idx):
            ps = []
            for t in range(mmax):
                kw = "if" if t == 0 else "else if"
                adds = " ".join(f"tot{r}_{t} += {pr_v} * d{r}_{d_idx};" for r in range(nrows))
                ps.append(f"{kw} (({tok_v}) == uni_u32_(WG_Y() * 4u) + {t}u) {{ {adds} }}")
            return " ".join(ps)

        has_decls = "\n".join(f"    const bool has{r}   = (ni0 + {r}u < n);" for r in range(1, nrows))
        row_off_decls = "\n".join(
            ["    const u32 eoff0  = uni_u32_(is_soa ? 128u : 0u);"]
            + [
                f"    const u32 eoff{r}  = uni_u32_(is_soa ? (has{r} ? {128 + r * 2}u : 128u) : (has{r} ? (u32)(a_nb1 * {r}u) : 0u));"
                for r in range(1, nrows)
            ]
            + [
                f"    const u32 qoff{r}  = uni_u32_(is_soa ? (has{r} ? {r * 32}u : 0u) : (has{r} ? (u32)(a_nb1 * {r}u) : 0u));"
                for r in range(1, nrows)
            ]
        )
        tot_decls = "\n".join(
            "    " + " ".join(f"float tot{r}_{t} = 0.0f;" for t in range(mmax))
            for r in range(nrows)
        )
        bv_add_c1 = "\n".join(
            f"                " + ("" if r == 0 else f"if (has{r}) ") + f"d{r}_0 += *(w13c_cf32_p)(brow + (u64)(ni0 + {r}u) * bias_nb0);"
            for r in range(nrows)
        )
        bv_add_cm = "\n".join(
            f"                " + ("" if r == 0 else f"if (has{r}) ") + f"{{ float bv_ = *(w13c_cf32_p)(brow + (u64)(ni0 + {r}u) * bias_nb0); d{r}_0 += bv_; d{r}_1 += bv_; d{r}_2 += bv_; d{r}_3 += bv_; }}"
            for r in range(nrows)
        )
        d1_decls = "            " + " ".join(f"float d{r}_0 = 0.0f;" for r in range(nrows))
        dm_decls = "\n".join(
            f"            float d{r}_0 = 0.0f, d{r}_1 = 0.0f, d{r}_2 = 0.0f, d{r}_3 = 0.0f;"
            for r in range(nrows)
        )
        red_lines = []
        for r in range(nrows):
            for g4 in range(0, mmax, 4):
                red_lines.append(
                    f"    w13c_warp_sum4_dpp_(&tot{r}_{g4}, &tot{r}_{g4+1}, &tot{r}_{g4+2}, &tot{r}_{g4+3}, "
                    f"tot{r}_{g4}, tot{r}_{g4+1}, tot{r}_{g4+2}, tot{r}_{g4+3});"
                )
        tot_reduces = "\n".join(red_lines)
        st_lines = ["        const u32 tok_base_s = uni_u32_(WG_Y() * 4u);"]
        for t in range(mmax):
            st_lines.append(f"        if (tok_base_s + {t}u < m) {{")
            for r in range(nrows):
                cond = "" if r == 0 else f"if (has{r}) "
                st_lines.append(f"            {cond}*(w13c_f32_p)(c + (u64)(tok_base_s + {t}u) * c_nb1 + (u64)(ni0 + {r}u) * c_nb0) = tot{r}_{t};")
            st_lines.append("        }")
        tot_stores = "\n".join(st_lines)

        for csfx, ld in (("", "w13c_ld_rt"),):
            def _qso(r):
                return "0u" if r == 0 else f"qoff{r}"
            def _ld_eq(sfx, off_e, q_add_e, qtype, ldf, ind="                ", decl=True):
                decls_s = (
                    f"{ind}u8 " + ", ".join(f"e{r}_{sfx}" for r in range(nrows)) + ";\n"
                    f"{ind}{qtype} " + ", ".join(f"q{r}_{sfx}" for r in range(nrows)) + ";\n"
                ) if decl else ""
                def _arm(fn):
                    ea = " ".join(f"e{r}_{sfx} = {fn}_so_b8_(ra, {off_e}, eoff{r});" for r in range(nrows))
                    qa = " ".join(f"q{r}_{sfx} = {fn}_so_{ldf}_(ra, _qo_{sfx}, {_qso(r)});" for r in range(nrows))
                    return f"{ind}    {ea}\n{ind}    {qa}"
                return (
                    f"{decls_s}"
                    f"{ind}u32 _qo_{sfx} = ({off_e}) + ({q_add_e});\n"
                    f"{ind}if (__builtin_expect(use_dlc, 1)) {{\n"
                    f"{_arm('w13c_ld_dec_slc')}\n"
                    f"{ind}}} else {{\n"
                    f"{_arm('w13c_ld_c')}\n"
                    f"{ind}}}"
                )
            e_t_init = " ".join(f"u8 e{r}_t = 0u;" for r in range(nrows))
            q1_t_init = " ".join(f"u32x2 q{r}_t = {{0u, 0u}};" for r in range(nrows))
            qm_t_init = " ".join(f"u32 q{r}_t = 0u;" for r in range(nrows))
            copy_n = " ".join(f"e{r}_c = e{r}_n; q{r}_c = q{r}_n;" for r in range(nrows))
            copy_t = " ".join(f"e{r}_c = e{r}_t; q{r}_c = q{r}_t;" for r in range(nrows))
            max_q_off = "(has3 ? qoff3 : (has2 ? qoff2 : qoff1))" if nrows == 4 else f"qoff{nrows - 1}"
            body_dnm = f"""    const u32 lane    = LID_X() & 31u;
    const u32 wid     = uni_u32_(LID_X() >> 5);
    const u32 ni0     = uni_u32_((WG_X() * 2u + wid) * {nrows}u);
    if (ni0 >= n) return;
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
{has_decls}
{row_off_decls}
    const u32 n_valid  = uni_u32_(tasks_buf[1]);
    const u32 nblocks = k >> 5;
    const u32 rbytes  = nblocks * 17u;
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 4u) : (rbytes + {max_q_off}));
{tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = 0u; u < n_valid; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        if (m > 4u) {{
            const u32 tok_base_f = uni_u32_(WG_Y() * 4u);
            bool any_in = ((p0 >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 1u) any_in = ((uni_u32_(tasks_buf[tbase + 3u]) >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 2u) any_in = ((uni_u32_(tasks_buf[tbase + 4u]) >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 3u) any_in = ((uni_u32_(tasks_buf[tbase + 5u]) >> 16) - tok_base_f) < 4u;
            if (!any_in) continue;
        }}
        __amdgpu_buffer_rsrc_t ra = w13c_buf_rsrc_(as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2, rbytes_all);
        if (cnt == 1u) {{
            w13c_cf32_p bp0 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            const u32 nsteps1 = nblocks >> 4;
            const u32 bi_l1   = lane >> 1;
            const u32 half1   = lane & 1u;
            const u32 sub1    = bi_l1 & 1u;
            const u32 o_e0_1  = is_soa ? ((bi_l1 >> 1) * 136u + sub1) : (bi_l1 * 17u);
            const u32 q_add1  = (is_soa ? ((bi_l1 >> 1) * 136u + sub1 * 16u + half1 * 8u) : (bi_l1 * 17u + 1u + half1 * 8u)) - o_e0_1;
            const u32 step_o1 = uni_u32_(is_soa ? 1088u : 272u);
            const u32 b_tail1 = (nsteps1 << 4) + bi_l1;
            const bool has_tail1 = (b_tail1 < nblocks);
{d1_decls}
            if (nsteps1 > 0u) {{
                u32 b_c = bi_l1;
                u32 o_c = o_e0_1;
{_ld_eq("c", "o_c", "q_add1", "u32x2", "b64", "                ", True)}
                #pragma clang loop unroll(disable)
                for (u32 s = 1u; s < nsteps1; ++s) {{
{dnm_c1_ld_b}
                    u32 b_n = s * 16u + bi_l1;
                    u32 o_n = o_c + step_o1;
{_ld_eq("n", "o_n", "q_add1", "u32x2", "b64", "                    ", True)}
                    __builtin_amdgcn_sched_barrier(0);
{dnm_c1_comp}
                    b_c = b_n; o_c = o_n; {copy_n}
                }}
                {{
{dnm_c1_ld_b}
                    {e_t_init}
                    {q1_t_init}
                    if (has_tail1) {{
                        u32 o_t = o_e0_1 + nsteps1 * step_o1;
{_ld_eq("t", "o_t", "q_add1", "u32x2", "b64", "                        ", False)}
                    }}
                    __builtin_amdgcn_sched_barrier(0);
{dnm_c1_comp}
                    if (has_tail1) {{
                        b_c = b_tail1; {copy_t}
                        {{
{dnm_c1_ld_b}
{dnm_c1_comp}
                        }}
                    }}
                }}
            }} else if (has_tail1) {{
                u32 b_c = b_tail1;
                u32 o_c = o_e0_1;
{dnm_c1_ld_b}
{_ld_eq("c", "o_c", "q_add1", "u32x2", "b64", "                ", True)}
                __builtin_amdgcn_sched_barrier(0);
{dnm_c1_comp}
            }}
            if (lane == 0u && bias) {{
                w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
{bv_add_c1}
            }}
            float pr0 = *(w13c_cf32_p)(probs + (u64)(p0 & 0xffffu) * p_nb1 + (u64)(p0 >> 16) * p_nb2);
            {_dnm_accum_nr("(p0 >> 16)", "pr0", 0)}
        }} else {{
            const u32 p1 = uni_u32_(tasks_buf[tbase + 3u]);
            const u32 p2 = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
            const u32 p3 = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
            w13c_cf32_p bp0 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            w13c_cf32_p bp1 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : ((p1 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1 >> 16) * b_nb2);
            w13c_cf32_p bp2 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : ((p2 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2 >> 16) * b_nb2);
            w13c_cf32_p bp3 = (w13c_cf32_p)(b + (u64)(b_ne1 == 1u ? 0u : ((p3 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3 >> 16) * b_nb2);
            const u32 nstepsm = nblocks >> 3;
            const u32 bi_lm   = lane >> 2;
            const u32 gm      = lane & 3u;
            const u32 subm    = bi_lm & 1u;
            const u32 o_e0_m  = is_soa ? ((bi_lm >> 1) * 136u + subm) : (bi_lm * 17u);
            const u32 q_addm  = (is_soa ? ((bi_lm >> 1) * 136u + subm * 16u + gm * 4u) : (bi_lm * 17u + 1u + gm * 4u)) - o_e0_m;
            const u32 step_om = uni_u32_(is_soa ? 544u : 136u);
            const u32 b_tailm = (nstepsm << 3) + bi_lm;
            const bool has_tailm = (b_tailm < nblocks);
{dm_decls}
            if (nstepsm > 0u) {{
                u32 b_c = bi_lm;
                u32 o_c = o_e0_m;
{_ld_eq("c", "o_c", "q_addm", "u32", "b32", "                ", True)}
                #pragma clang loop unroll(disable)
                for (u32 s = 1u; s < nstepsm; ++s) {{
{dnm_cm_ld_b_pre}
                    u32 b_n = s * 8u + bi_lm;
                    u32 o_n = o_c + step_om;
{_ld_eq("n", "o_n", "q_addm", "u32", "b32", "                    ", True)}
                    __builtin_amdgcn_sched_barrier(0);
{dnm_cm_dot}
                    b_c = b_n; o_c = o_n; {copy_n}
                }}
                {{
{dnm_cm_ld_b_pre}
                    {e_t_init}
                    {qm_t_init}
                    if (has_tailm) {{
                        u32 o_t = o_e0_m + nstepsm * step_om;
{_ld_eq("t", "o_t", "q_addm", "u32", "b32", "                        ", False)}
                    }}
                    __builtin_amdgcn_sched_barrier(0);
{dnm_cm_dot}
                    if (has_tailm) {{
                        b_c = b_tailm; {copy_t}
                        {{
{dnm_cm_ld_b_pre}
{dnm_cm_dot}
                        }}
                    }}
                }}
            }} else if (has_tailm) {{
                u32 b_c = b_tailm;
                u32 o_c = o_e0_m;
{dnm_cm_ld_b_pre}
{_ld_eq("c", "o_c", "q_addm", "u32", "b32", "                ", True)}
                __builtin_amdgcn_sched_barrier(0);
{dnm_cm_dot}
            }}
            if (lane == 0u && bias) {{
                w13c_cu8_p brow = bias + (u64)(u32)expert * bias_nb1;
{bv_add_cm}
            }}
            float pr0 = *(w13c_cf32_p)(probs + (u64)(p0 & 0xffffu) * p_nb1 + (u64)(p0 >> 16) * p_nb2);
            float pr1 = *(w13c_cf32_p)(probs + (u64)(p1 & 0xffffu) * p_nb1 + (u64)(p1 >> 16) * p_nb2);
            {_dnm_accum_nr("(p0 >> 16)", "pr0", 0)}
            {_dnm_accum_nr("(p1 >> 16)", "pr1", 1)}
            if (cnt > 2u) {{
                float pr2 = *(w13c_cf32_p)(probs + (u64)(p2 & 0xffffu) * p_nb1 + (u64)(p2 >> 16) * p_nb2);
                {_dnm_accum_nr("(p2 >> 16)", "pr2", 2)}
            }}
            if (cnt > 3u) {{
                float pr3 = *(w13c_cf32_p)(probs + (u64)(p3 & 0xffffu) * p_nb1 + (u64)(p3 >> 16) * p_nb2);
                {_dnm_accum_nr("(p3 >> 16)", "pr3", 3)}
            }}
        }}
    }}
{tot_reduces}
    if (lane == 0u) {{
{tot_stores}
    }}"""
            out.append(emit_kernel(f"k_moe_down_wsum_fast_m{mmax}_mxfp4", moe_dnm_params + ["u32 kfd_slc"], body_dnm, occ_64_m4))

    # =========================================================================
    # 5. PREFILL WMMA DIRECT-REG-A DOUBLE-BUFFERED MXFP4 MUL_MAT_ID & DOWN_WSUM
    #    - ZERO lds_a! 4-block (68B) coalesced MXFP4 loads + ds_bpermute transpose (36/K128)
    #    - 1-base aoff0 + SGPR row strides (a_nb1*8/16/24) -> <=192 VGPRs on ALL BNs incl BN=128!
    #    - Double-buffered XOR-swizzled lds_b[2][BN * 64] (4/8/16/32 KB -> 2 WGs/CU!)
    #    - Direct-Gather B (eliminates b_pad write/read + barrier!)
    #    - Optional ADD_ID bias fused in epilogue (zero extra memory traffic!)
    # =========================================================================
    wmma_std_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_u8_p c",
        "w13c_cu32_p meta", "w13c_cu32_p sorted_pairs", "w13c_cu32_p tile_desc",
        "w13c_cu8_p scale_as", "w13c_cu8_p bias",
        "u32 n", "u32 k", "u32 m_tiles", "u32 sa_mode", "u32 b_ne1", "u32 btype", "u32 flags",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 sa_nb0", "u64 sa_nb1", "u64 bias_nb0", "u64 bias_nb1",
    ]
    wmma_dn_params = [
        "w13c_cu8_p as", "w13c_cu8_p b", "w13c_cu8_p probs", "w13c_u8_p c",
        "w13c_cu32_p meta", "w13c_cu32_p sorted_pairs", "w13c_cu32_p tile_desc",
        "w13c_cu8_p bias",
        "u32 n", "u32 k", "u32 m_tiles", "u32 b_ne1", "u32 btype", "u32 flags",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bias_nb0", "u64 bias_nb1",
    ]

    def _emit_w13c_wmma_moe(bn, fused_down):
        is_128 = (bn == 128)
        tm_cnt = 2 if is_128 else 1
        tn_cnt = 4 if (bn >= 64) else (bn // 16)
        n_b_passes = 1 if (bn <= 32) else (bn // 32)

        acc_decls = "\n".join(
            f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};"
            for tn in range(tn_cnt) for tm in range(tm_cnt)
        )

        if is_128:
            wave_geom = """    const u32 wm        = wid & 3u;
    const u32 wn        = wid >> 2;
    const u32 n_base    = wn * 64u;
    const bool wave_act = (n_base < m);
    const bool has_tn1  = (n_base + 16u < m);
    const bool has_tn2  = (n_base + 32u < m);
    const bool has_tn3  = (n_base + 48u < m);
    const u32 m_wbase   = wm * 32u;"""
        else:
            has_ls = [f"    const bool has_tn{tn} = ({tn * 16}u < m);" for tn in range(1, tn_cnt)]
            wave_geom = "\n".join([
                "    const u32 n_base    = 0u;",
                "    const bool wave_act = true;",
                *has_ls,
                "    const u32 m_wbase   = wid * 16u;",
            ])

        if bn == 16:
            b_setup = """    const u32 sr_b  = tid >> 4;
    const u32 g16_b = tid & 15u;
    const bool b0_ok = (sr_b < m);
    w13c_cu8_p bp0 = b;
    if (b0_ok) {
        u32 pr_ = sorted_pairs[t_start + sr_b];
        u32 sl_ = pr_ & 0xffffu, tk_ = pr_ >> 16;
        u32 bsl_ = (b_ne1 == 1u) ? 0u : ((sl_ < b_ne1) ? sl_ : (sl_ % b_ne1));
        bp0 = b + (u64)bsl_ * b_nb1 + (u64)tk_ * b_nb2;
    }
    const u32 lb_off0 = sr_b * 64u + (((g16_b >> 1) ^ (sr_b & 7u)) * 8u) + ((g16_b & 1u) * 4u);"""
        else:
            bp_lines = [
                "    const u32 sr_b = tid >> 3;",
                "    const u32 g8_b = tid & 7u;",
                "    const u32 lb_off0 = sr_b * 64u + (g8_b ^ (sr_b & 7u)) * 8u;",
            ]
            for p in range(n_b_passes):
                off_r = p * 32
                bp_lines.append(f"    const bool b{p}_ok = (sr_b + {off_r}u < m);")
                bp_lines.append(f"    w13c_cu8_p bp{p} = b;")
                bp_lines.append(f"    if (b{p}_ok) {{")
                bp_lines.append(f"        u32 pr_ = sorted_pairs[t_start + sr_b + {off_r}u];")
                bp_lines.append(f"        u32 sl_ = pr_ & 0xffffu, tk_ = pr_ >> 16;")
                bp_lines.append(f"        u32 bsl_ = (b_ne1 == 1u) ? 0u : ((sl_ < b_ne1) ? sl_ : (sl_ % b_ne1));")
                bp_lines.append(f"        bp{p} = b + (u64)bsl_ * b_nb1 + (u64)tk_ * b_nb2;")
                bp_lines.append("    }")
            b_setup = "\n".join(bp_lines)

        if bn == 16:
            b_tmp_decl = "        u32x2 pb0 = {0u, 0u};"
            def b_load_regs(kb_e):
                return f"""            if (__builtin_expect(fast_b, 1)) {{
                pb0 = (u32x2){{0u, 0u}};
                if (b0_ok) {{
                    f32x4 v0 = *(w13c_cf32x4_p)(bp0 + (u64)(({kb_e}) + g16_b * 4u) * 4u);
                    pb0 = (u32x2){{pack_f16x2_(v0[0], v0[1]), pack_f16x2_(v0[2], v0[3])}};
                }}
            }} else {{
                pb0 = b0_ok ? w13c_ld_b4_f16_(bp0, ({kb_e}) + g16_b * 4u, k, btype) : (u32x2){{0u, 0u}};
            }}"""
            def b_store_lds(buf_e):
                return f"            *(__attribute__((address_space(3))) u32x2 *)(lds_b[{buf_e}] + lb_off0) = pb0;"
        else:
            # Split raw B loads vs pack+LDS-store into 2 halves (exact same 8/16 VGPRs, 0 vmcnt(0) stalls!)
            half_p = n_b_passes // 2
            b_tmp_decl = "        " + " ".join(f"f32x4 bva{j} = {{0,0,0,0}}, bvb{j} = {{0,0,0,0}};" for j in range(half_p))
            def b_load_half(kb_e, hi):
                p0 = hi * half_p
                ls = [f"            if (__builtin_expect(fast_b, 1)) {{",
                      f"                const u64 kbo_b = (u64)(({kb_e}) + g8_b * 8u) * 4u;"]
                for j in range(half_p):
                    p = p0 + j
                    guard = "" if p == 0 else f"if ({p * 32}u < m) "
                    ls.append(f"                {guard}{{")
                    ls.append(f"                    if (b{p}_ok) {{ bva{j} = *(w13c_cf32x4_p)(bp{p} + kbo_b); bvb{j} = *(w13c_cf32x4_p)(bp{p} + kbo_b + 16u); }}")
                    ls.append(f"                    else {{ bva{j} = (f32x4){{0,0,0,0}}; bvb{j} = (f32x4){{0,0,0,0}}; }}")
                    ls.append("                }")
                ls.append("            } else {")
                ls.append(f"                const u32 bk0_ = ({kb_e}) + g8_b * 8u;")
                for j in range(half_p):
                    p = p0 + j
                    guard = "" if p == 0 else f"if ({p * 32}u < m) "
                    ls.append(f"                {guard}{{ union {{ u32x4 u; f32x4 f; }} cv_; cv_.u = b{p}_ok ? w13c_ld_b8_f16_(bp{p}, bk0_, k, btype) : (u32x4){{0,0,0,0}}; bva{j} = cv_.f; }}")
                ls.append("            }")
                return "\n".join(ls)
            def b_store_half(buf_e, hi):
                p0 = hi * half_p
                ls = ["            if (__builtin_expect(fast_b, 1)) {"]
                for j in range(half_p):
                    p = p0 + j
                    guard = "" if p == 0 else f"if ({p * 32}u < m) "
                    off = f" + {p * 2048}u" if p > 0 else ""
                    ls.append(f"                {guard}*(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_off0{off}) = (u32x4){{pack_f16x2_(bva{j}[0], bva{j}[1]), pack_f16x2_(bva{j}[2], bva{j}[3]), pack_f16x2_(bvb{j}[0], bvb{j}[1]), pack_f16x2_(bvb{j}[2], bvb{j}[3])}};")
                ls.append("            } else {")
                for j in range(half_p):
                    p = p0 + j
                    guard = "" if p == 0 else f"if ({p * 32}u < m) "
                    off = f" + {p * 2048}u" if p > 0 else ""
                    ls.append(f"                {guard}{{ union {{ u32x4 u; f32x4 f; }} cv_; cv_.f = bva{j}; *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_off0{off}) = cv_.u; }}")
                ls.append("            }")
                return "\n".join(ls)
            def b_load_regs(kb_e):
                return b_load_half(kb_e, 0) + "\n" + b_store_half("0u", 0) + "\n" + b_load_half(kb_e, 1)
            def b_store_lds(buf_e):
                return b_store_half(buf_e, 1)
            def b_load_and_store_all(kb_e, buf_e):
                return b_load_half(kb_e, 0) + "\n" + b_store_half(buf_e, 0) + "\n" + b_load_half(kb_e, 1) + "\n" + b_store_half(buf_e, 1)

        # Direct-Reg-A 4-block (68B) coalesced loader: ONLY ONE u64 aoff0 VGPR pair + SGPR strides!
        # Supports both AoS (flags bit 1 == 0) and in-place iso-size R=4 AoSoA (flags bit 1 == 1).
        a_setup_lines = [
            "    const u32 r_ld      = lane >> 2;",
            "    const u32 b_ld      = lane & 3u;",
            "    const u32 r_sub     = lane_rc & 7u;",
            "    const bool is_hi_r  = (lane_rc >= 8u);",
            "    const u32 bperm_base = (r_sub << 2);",
            "    const u32 nblocks   = k >> 5;",
            "    const u64 row_bytes = (u64)nblocks * 17u;",
            "    const u32 valid_rows = (m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u;",
            "    const bool is_soa_a = (uni_u32_(flags & 2u) != 0u);",
            "    const u64 tile_bytes_64 = (valid_rows > 0u) ? (is_soa_a ? ((u64)((valid_rows + 3u) & ~3u) * a_nb1) : ((u64)(valid_rows - 1u) * a_nb1 + row_bytes)) : 0ULL;",
            "    const bool use_buf  = (valid_rows > 0u) && (tile_bytes_64 <= 0x7fffffffULL);",
            "    const bool use_slc  = ((flags & 1u) != 0u);",
            "    w13c_cu8_p a_tile   = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;",
            "    const __amdgpu_buffer_rsrc_t rsrc_a = w13c_buf_rsrc_(a_tile, use_buf ? (u32)tile_bytes_64 : 0u);",
            "    const u32 ar0_0     = m_wbase + r_ld;",
            "    const bool aok0_0   = (m0 + ar0_0 < n);",
            "    const bool aok0_1   = (m0 + ar0_0 + 8u < n);",
            "    const u32 a_rl      = r_ld & 3u;",
            "    const u32 a_sub     = b_ld & 1u;",
            "    const u64 aoff0_0   = is_soa_a ? ((u64)(ar0_0 >> 2) * (a_nb1 * 4u) + (u64)(b_ld >> 1) * 136u + (u64)a_rl * 32u + (u64)a_sub * 16u) : ((u64)ar0_0 * a_nb1 + (u64)b_ld * 17u);",
            "    const u32 a_e_d     = is_soa_a ? (128u - a_rl * 30u - a_sub * 15u) : 0u;",
            "    const u32 a_q_d     = is_soa_a ? 0u : 1u;",
            "    const u64 a_nb1_8   = a_nb1 * 8u;",
        ]
        if is_128:
            a_setup_lines.append("    const bool aok1_0   = (m0 + ar0_0 + 16u < n);")
            a_setup_lines.append("    const bool aok1_1   = (m0 + ar0_0 + 24u < n);")
            a_setup_lines.append("    const u64 a_nb1_16  = a_nb1 * 16u;")
            a_setup_lines.append("    const u64 a_nb1_24  = a_nb1 * 24u;")
        a_setup = "\n".join(a_setup_lines)

        a_reg_decls = "\n".join(
            f"        u32 e01_{tm} = 0u; u32x4 q0_{tm} = {{0,0,0,0}}, q1_{tm} = {{0,0,0,0}};"
            for tm in range(tm_cnt)
        )

        def a_load_code(blk4_e, check_k=False):
            k_cond = f" && (({blk4_e}) + b_ld < nblocks)" if check_k else ""
            ls = ["            if (wave_act) {",
                  f"                const u64 kbo_a = is_soa_a ? ((u64)(({blk4_e}) >> 1) * 136u) : ((u64)({blk4_e}) * 17u);"]
            for tm in range(tm_cnt):
                off0 = "aoff0_0 + kbo_a" if tm == 0 else "aoff0_0 + a_nb1_16 + kbo_a"
                off1 = "aoff0_0 + a_nb1_8 + kbo_a" if tm == 0 else "aoff0_0 + a_nb1_24 + kbo_a"
                ls.append(f"                {{ u32 ea_ = 0u, eb_ = 0u;")
                ls.append(f"                  q0_{tm} = (u32x4){{0,0,0,0}}; q1_{tm} = (u32x4){{0,0,0,0}};")
                ls.append(f"                  if (aok{tm}_0{k_cond}) {{")
                ls.append(f"                      u64 o_ = {off0};")
                ls.append("                      if (use_buf) {")
                ls.append(f"                          if (use_slc) {{ ea_ = w13c_ld_slc_b8_(rsrc_a, (u32)o_ + a_e_d); q0_{tm} = w13c_ld_slc_b128_(rsrc_a, (u32)o_ + a_q_d); }}")
                ls.append(f"                          else         {{ ea_ = w13c_ld_c_b8_(rsrc_a, (u32)o_ + a_e_d);   q0_{tm} = w13c_ld_c_b128_(rsrc_a, (u32)o_ + a_q_d); }}")
                ls.append(f"                      }} else {{ ea_ = a_tile[o_ + a_e_d]; q0_{tm} = *(const __attribute__((address_space(1))) u32x4_u *)(a_tile + o_ + a_q_d); }}")
                ls.append("                  }")
                ls.append(f"                  if (aok{tm}_1{k_cond}) {{")
                ls.append(f"                      u64 o_ = {off1};")
                ls.append("                      if (use_buf) {")
                ls.append(f"                          if (use_slc) {{ eb_ = w13c_ld_slc_b8_(rsrc_a, (u32)o_ + a_e_d); q1_{tm} = w13c_ld_slc_b128_(rsrc_a, (u32)o_ + a_q_d); }}")
                ls.append(f"                          else         {{ eb_ = w13c_ld_c_b8_(rsrc_a, (u32)o_ + a_e_d);   q1_{tm} = w13c_ld_c_b128_(rsrc_a, (u32)o_ + a_q_d); }}")
                ls.append(f"                      }} else {{ eb_ = a_tile[o_ + a_e_d]; q1_{tm} = *(const __attribute__((address_space(1))) u32x4_u *)(a_tile + o_ + a_q_d); }}")
                ls.append("                  }")
                ls.append(f"                  e01_{tm} = ea_ | (eb_ << 8); }}")
            ls.append("            }")
            return "\n".join(ls)

        def a_extract_blk(b_idx, pfx):
            ls = [f"            const int src_{pfx} = (int)((bperm_base + {b_idx}u) * 4u);"]
            for tm in range(tm_cnt):
                ls.append(f"            u32 e01p_{pfx}_{tm} = (u32)__builtin_amdgcn_ds_bpermute(src_{pfx}, (int)e01_{tm});")
                ls.append(f"            u8 e_{pfx}_{tm} = (u8)(is_hi_r ? (e01p_{pfx}_{tm} >> 8) : (e01p_{pfx}_{tm} & 0xffu));")
                ls.append(f"            u32x4 q_{pfx}_{tm};")
                for wi in range(4):
                    ls.append(
                        f"            {{ u32 a_ = (u32)__builtin_amdgcn_ds_bpermute(src_{pfx}, (int)q0_{tm}[{wi}]); "
                        f"u32 b_ = (u32)__builtin_amdgcn_ds_bpermute(src_{pfx}, (int)q1_{tm}[{wi}]); "
                        f"q_{pfx}_{tm}[{wi}] = is_hi_r ? b_ : a_; }}"
                    )
            return "\n".join(ls)

        def wmma_run_extracted(pfx, buf_e, ks_base):
            ls = ["            if (wave_act) {"]
            for tm in range(tm_cnt):
                ls.append(f"                f16 dh_{pfx}_{tm};")
                ls.append(f"                if (__builtin_expect(e_{pfx}_{tm} >= 114u && e_{pfx}_{tm} <= 140u, 1)) {{ union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)(((u32)e_{pfx}_{tm} - 113u) << 10); dh_{pfx}_{tm} = hd_.f; }}")
                ls.append(f"                else {{ dh_{pfx}_{tm} = (f16)e8m0_half(e_{pfx}_{tm}); }}")
                ls.append(f"                f16x2 dv_{pfx}_{tm} = {{dh_{pfx}_{tm}, dh_{pfx}_{tm}}};")
            for half_i, (fn, ks_off) in enumerate((("w13c_fp4_blk_to_f16x16_lo_", 0), ("w13c_fp4_blk_to_f16x16_hi_", 16))):
                ks = ks_base + ks_off
                ls.append("                {")
                for tm in range(tm_cnt):
                    ls.append(f"                    f16x16 fa{tm} = {fn}(q_{pfx}_{tm}, dv_{pfx}_{tm}, e_{pfx}_{tm});")
                if is_128:
                    # BN=128: no fb_n lookahead -> saves 8 VGPRs, TM=2 already gives 32 cycles/fb!
                    for tn in range(tn_cnt):
                        ind = "                    "
                        if tn > 0:
                            ls.append(f"{ind}if (has_tn{tn}) {{")
                            ind += "    "
                        ls.append(f"{ind}f16x16 fb_c = w13c_lds_ld_f16x16_bk64_(lds_b[{buf_e}], n_base + {tn * 16}u + lane_rc, {ks}u);")
                        ls.append(f"{ind}__builtin_amdgcn_s_setprio(1);")
                        ls.append(f"{ind}acc_{tn}_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_{tn}_0);")
                        ls.append(f"{ind}acc_{tn}_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa1, acc_{tn}_1);")
                        ls.append(f"{ind}__builtin_amdgcn_s_setprio(0);")
                        if tn > 0:
                            ls.append("                    }")
                else:
                    ls.append(f"                    f16x16 fb_c = w13c_lds_ld_f16x16_bk64_(lds_b[{buf_e}], n_base + lane_rc, {ks}u);")
                    if tn_cnt > 1:
                        ls.append("                    f16x16 fb_n;")
                    for tn in range(tn_cnt):
                        ind = "                    "
                        if tn > 0:
                            ls.append(f"{ind}if (has_tn{tn}) {{")
                            ind += "    "
                            ls.append(f"{ind}fb_c = fb_n;")
                        if tn + 1 < tn_cnt:
                            ls.append(f"{ind}if (has_tn{tn+1}) fb_n = w13c_lds_ld_f16x16_bk64_(lds_b[{buf_e}], n_base + {(tn+1)*16}u + lane_rc, {ks}u);")
                        ls.append(f"{ind}__builtin_amdgcn_s_setprio(1);")
                        ls.append(f"{ind}acc_{tn}_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_{tn}_0);")
                        ls.append(f"{ind}__builtin_amdgcn_s_setprio(0);")
                        if tn > 0:
                            ls.append("                    }")
                ls.append("                }")
            ls.append("            }")
            return "\n".join(ls)

        # Epilogue (reuses lds_b[0] for lds_pair & lds_prob -> ZERO extra LDS!)
        epi_lines = [
            "    BARRIER();",
            "    {",
            "        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b[0];",
        ]
        if fused_down:
            epi_lines.append(f"        __attribute__((address_space(3))) float * lds_pb = (__attribute__((address_space(3))) float *)(lds_pr + {bn}u);")
            epi_lines.append("        if (tid < m) {")
            epi_lines.append("            u32 pair_ = sorted_pairs[t_start + tid];")
            epi_lines.append("            lds_pr[tid] = pair_;")
            epi_lines.append("            lds_pb[tid] = *(w13c_cf32_p)(probs + (u64)(pair_ & 0xffffu) * p_nb1 + (u64)(pair_ >> 16) * p_nb2);")
            epi_lines.append("        }")
        else:
            epi_lines.append("        if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];")
        epi_lines.append("        BARRIER();")
        epi_lines.append("        if (wave_act) {")
        for tm in range(tm_cnt):
            epi_lines.append(f"            {{ const u32 row = m0 + m_wbase + {tm * 16}u + lane_rc;")
            epi_lines.append("              if (row < n) {")
            if not fused_down:
                epi_lines.append("                  float sa_val = 1.0f;")
                epi_lines.append("                  if (scale_as) {")
                epi_lines.append("                      if (sa_mode == 1u) sa_val = *(w13c_cf32_p)scale_as;")
                epi_lines.append("                      else if (sa_mode == 2u) sa_val = *(w13c_cf32_p)(scale_as + (u64)exp_id * sa_nb0);")
                epi_lines.append("                      else sa_val = *(w13c_cf32_p)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);")
                epi_lines.append("                  }")
            epi_lines.append("                  const float bv = bias ? (*(w13c_cf32_p)(bias + (u64)exp_id * bias_nb1 + (u64)row * bias_nb0)) : 0.0f;")
            epi_lines.append("                  const u64 roff = (u64)row * c_nb0;")
            for tn in range(tn_cnt):
                cond_s = f"if (has_tn{tn}) " if tn > 0 else ""
                epi_lines.append(f"                  {cond_s}{{")
                epi_lines.append("                      #pragma unroll")
                epi_lines.append("                      for (u32 ii = 0u; ii < 8u; ++ii) {")
                epi_lines.append(f"                          u32 tok = n_base + {tn * 16}u + lane_half + ii * 2u;")
                epi_lines.append("                          if (tok < m) {")
                epi_lines.append("                              u32 pair = lds_pr[tok];")
                if fused_down:
                    epi_lines.append(f"                              float val = (acc_{tn}_{tm}[ii] + bv) * lds_pb[tok];")
                    epi_lines.append("                              __builtin_amdgcn_global_atomic_fadd_f32((w13c_f32_p)(c + roff + (u64)(pair >> 16) * c_nb1), val);")
                else:
                    epi_lines.append(f"                              float val = acc_{tn}_{tm}[ii] * sa_val + bv;")
                    epi_lines.append("                              *(w13c_f32_p)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = val;")
                epi_lines.append("                          }")
                epi_lines.append("                      }")
                epi_lines.append("                  }")
            epi_lines.append("              } }")
        epi_lines.append("        }")
        epi_lines.append("    }")

        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 64];
    const u32 wg     = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid     = LID_X();
    const u32 wid     = uni_u32_(tid >> 5);
    const u32 lane    = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 m0      = m_tile * 128u;
    const bool fast_k = ((k & 63u) == 0u);
    const bool fast_b = (btype == 0u) && fast_k && ((((u64)b | b_nb1 | b_nb2) & 15u) == 0u);
{wave_geom}
{b_setup}
{a_setup}
{acc_decls}
    const u32 n_full128 = k >> 7;
    const u32 p_off = (n_full128 >= 16u) ? ((exp_id * 11u) & 15u)
                    : ((n_full128 > 4u)  ? ((exp_id * 5u) & 3u) : 0u);
    {{
{a_reg_decls}
{b_tmp_decl}
        if (n_full128 > 0u) {{
            {{
                const u32 p0 = p_off;
{a_load_code("p0 << 2", False)}
{b_load_and_store_all("p0 << 7", "0u")}
            }}
            BARRIER();
            #pragma clang loop unroll(disable)
            for (u32 pi = 0u; pi < n_full128; ++pi) {{
                u32 p_c = pi + p_off; if (p_c >= n_full128) p_c -= n_full128;
                const u32 kb_h1 = (p_c << 7) + 64u;
{b_load_half("kb_h1", 0)}
                __builtin_amdgcn_sched_barrier(0);
                {{
{a_extract_blk(0, "b0")}
{wmma_run_extracted("b0", "0u", 0)}
                }}
{b_store_half("1u", 0)}
{b_load_half("kb_h1", 1)}
                __builtin_amdgcn_sched_barrier(0);
                {{
{a_extract_blk(1, "b1")}
{wmma_run_extracted("b1", "0u", 32)}
                }}
{b_store_half("1u", 1)}
                BARRIER();
                const bool has_nxt = (pi + 1u < n_full128);
                u32 p_n = pi + 1u + p_off; if (p_n >= n_full128) p_n -= n_full128;
                if (has_nxt) {{
{b_load_half("p_n << 7", 0)}
                }}
                __builtin_amdgcn_sched_barrier(0);
                {{
{a_extract_blk(2, "b2")}
{wmma_run_extracted("b2", "1u", 0)}
                }}
                if (has_nxt) {{
{b_store_half("0u", 0)}
{b_load_half("p_n << 7", 1)}
                }}
                {{
{a_extract_blk(3, "b3")}
                    if (has_nxt) {{
{a_load_code("p_n << 2", False)}
                    }}
                    __builtin_amdgcn_sched_barrier(0);
{wmma_run_extracted("b3", "1u", 32)}
                }}
                if (has_nxt) {{
{b_store_half("0u", 1)}
                    BARRIER();
                }}
            }}
        }}
        if ((n_full128 << 7) < k) {{
            if (n_full128 > 0u) BARRIER();
            const u32 kb_t  = n_full128 << 7;
            const u32 blk_t = n_full128 << 2;
{a_load_code("blk_t", True)}
{b_load_and_store_all("kb_t", "0u")}
            BARRIER();
            {{
{a_extract_blk(0, "t0")}
{wmma_run_extracted("t0", "0u", 0)}
            }}
            if (kb_t + 32u < k) {{
{a_extract_blk(1, "t1")}
{wmma_run_extracted("t1", "0u", 32)}
            }}
            if (kb_t + 64u < k) {{
{b_load_and_store_all("kb_t + 64u", "1u")}
                BARRIER();
{a_extract_blk(2, "t2")}
{wmma_run_extracted("t2", "1u", 0)}
            }}
        }}
    }}
{chr(10).join(epi_lines)}
"""
        kname = f"k_wmma_moe_{bn}_down_wsum_mxfp4" if fused_down else f"k_wmma_moe_{bn}_mxfp4"
        return emit_kernel(kname, wmma_dn_params if fused_down else wmma_std_params, body, occ_256_w8)

    # Drop BN=64/128 MXFP4 legacy WMMA (-2; routed to universal k_moe_wmma_64_down_wsum_mxfp4); keep hot decode down_wsum_fast_{mxfp4,m4_mxfp4}
    return out

# === WAVE-14E: UNIVERSAL FLASH_ATTN_EXT ENGINE END ===


# === WAVE-14C: UNIVERSAL MUL_MAT_ID / MoE ALL-QUANTS ENGINE START ===
def emit_moe_universal_kernels():
    """Wave-14C (Round 3): 100% Universal MUL_MAT_ID / MoE All-Quants Engine.
    Zero-spill, high-occupancy universal MoE engine across ALL missing/slow quant formats:
      - Compact half-size u32 IQ grids (iq1s 8KiB, iq2s 4KiB, iq2xs 2KiB, iq2xxs 1KiB)
      - Zero-v_cmp bitwise sign application (v_lshl_or_b32 / v_and_or_b32)
      - Decode M=1: 4 rows/wave, 8L/SB wide loads with sched_barrier VGPR bounding (<=96 VGPRs!)
      - Small-Batch M=2..8 Expert-Deduplicated:
        * Compact u32 strides + single/dual shared rsrc + branchless token accumulation -> 0 SGPR spills across ALL 312 kernels!
        * 2L/blk b64 clean loop on cnt>1 (<=104 VGPRs!) + 1-step SW-pipelined cnt==1
        * 4 rows/wave down_wsum_m4 for ALL 16 types (fast dot4_u8 on cnt==1!)
      - Prefill WMMA (BN={16,64}, BK=32, 24KB LDS):
        * Hoisted b64/b128 superblock headers at ch==0 + compact u32 IQ grids + v_pk_mul_f16 sub-mul pack
    Strictly additive (k_moe_* / moe_*), 0 VGPR spill, 0 SGPR spill, 0 private, 0 flat_*, 0 ds_u8, LDS <= 24576 B.
    """
    import re
    out = []
    occ_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(4, 16)"
    occ_64_w12  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(12, 16)"
    occ_64_w16  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"
    occ_128     = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"
    occ_128_w12 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(12, 16)"
    occ_256     = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 16)"

    iq_txt = (Path(__file__).resolve().parent.parent / "iq_tables.inc").read_text()
    def _parse_iq_u64(tbl_name):
        m = re.search(rf"{tbl_name}\[(\d+)\]\s*=\s*\{{([^}}]+)\}}", iq_txt)
        n = int(m.group(1))
        vals = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(2))]
        assert len(vals) == n, f"{tbl_name} count mismatch"
        return vals

    def _emit_u32_table(cname, vals):
        lines = [f"static const __attribute__((address_space(4))) u32 {cname}[{len(vals)}] = {{"]
        for i in range(0, len(vals), 8):
            chunk = ", ".join(f"0x{v:08x}u" for v in vals[i:i+8])
            lines.append(f"    {chunk},")
        lines.append("};")
        return "\n".join(lines) + "\n"

    iq1s_u32 = []
    for v in _parse_iq_u64("iq1s_grid"):
        bs = [((v >> (8 * j)) & 0xff) for j in range(8)]
        us = [((b - 256 if b >= 128 else b) + 1) for b in bs]
        p = 0
        for j in range(4):
            p |= (us[j] | (us[j + 4] << 4)) << (8 * j)
        iq1s_u32.append(p)

    iq2_map = {8: 0, 25: 1, 43: 2}
    def _pack_iq2_u32(tbl_name):
        res = []
        for v in _parse_iq_u64(tbl_name):
            us = [iq2_map[(v >> (8 * j)) & 0xff] for j in range(8)]
            p = 0
            for j in range(4):
                p |= (us[j] | (us[j + 4] << 4)) << (8 * j)
            res.append(p)
        return res

    out.append("\n/* === UNIFIED UNIVERSAL MoE ENGINE (ALL 20 QUANTS: M=1, M=2..8, WMMA) === */\n")
    out.append(_emit_u32_table("moe_iq1s_grid_u32", iq1s_u32))
    out.append(_emit_u32_table("moe_iq2xxs_grid_u32", _pack_iq2_u32("iq2xxs_grid")))
    out.append(_emit_u32_table("moe_iq2xs_grid_u32", _pack_iq2_u32("iq2xs_grid")))
    out.append(_emit_u32_table("moe_iq2s_grid_u32", _pack_iq2_u32("iq2s_grid")))

    out.append(r"""
typedef const __attribute__((address_space(1))) u8 *    moe_cptr_t;
typedef __attribute__((address_space(1))) u8 *          moe_ptr_t;
typedef const __attribute__((address_space(1))) i32 *   moe_ci32p_t;
typedef const __attribute__((address_space(1))) u32 *   moe_cu32p_t;
typedef const __attribute__((address_space(1))) float * moe_cf32p_t;
typedef __attribute__((address_space(1))) float *       moe_f32p_t;
typedef const __attribute__((address_space(1))) f32x4 * moe_cf32x4p_t;
typedef u16   moe_u16_u   __attribute__((aligned(1)));
typedef u32   moe_u32_u   __attribute__((aligned(1)));
typedef u32x2 moe_u32x2_u __attribute__((aligned(1)));
typedef u32x4 moe_u32x4_u __attribute__((aligned(1)));
typedef f32x4 moe_f32x4_u __attribute__((aligned(1)));
typedef int   moe_i32x4   __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t moe_buf_rsrc_(moe_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000u);
}
static inline u32x4 moe_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
    return u.uv;
}
static inline u32x4 moe_ld_c_so_b128_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, (int)soff, 0);
    return u.uv;
}
static inline u32x2 moe_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32x2 moe_ld_c_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 0);
}
static inline u32 moe_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u32 moe_ld_c_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 0);
}
static inline u16 moe_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 0);
}
static inline u16 moe_ld_c_so_b16_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, (int)soff, 0);
}
static inline u8 moe_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
static inline u8 moe_ld_c_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 0);
}
static inline u32x4 moe_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
    return u.uv;
}
static inline u32x2 moe_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline u32 moe_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
}
static inline u16 moe_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 2);
}
static inline u8 moe_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 2);
}
static inline u32x4 moe_ld_dec_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x4 moe_ld_dec_slc_so_b128_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, (int)soff, 4);
    return u.uv;
}
static inline u32x2 moe_ld_dec_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32x2 moe_ld_dec_slc_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 4);
}
static inline u32 moe_ld_dec_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u32 moe_ld_dec_slc_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 4);
}
static inline u16 moe_ld_dec_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u16 moe_ld_dec_slc_so_b16_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, (int)soff, 4);
}
static inline u8 moe_ld_dec_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u8 moe_ld_dec_slc_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 4);
}
#define moe_ld_rt_b128_(r, o) (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b128_((r), (o)) : moe_ld_c_b128_((r), (o)))
#define moe_ld_rt_b64_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b64_((r), (o))  : moe_ld_c_b64_((r), (o)))
#define moe_ld_rt_b32_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b32_((r), (o))  : moe_ld_c_b32_((r), (o)))
#define moe_ld_rt_b16_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b16_((r), (o))  : moe_ld_c_b16_((r), (o)))
#define moe_ld_rt_b8_(r, o)   (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b8_((r), (o))   : moe_ld_c_b8_((r), (o)))

static inline u32 moe_pk_f16_(float a, float b) {
    u32 r;
    __asm__("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline float moe_dot2_(u32 a, u32 b, float c) {
    __asm__("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
/* Exact u8x4 -> 2x f16x2 with offset (nb=-1024 unsigned, -1032 q4_0, -1040 q5_0, -1152 q8_0/iq4_nl) */
static inline void moe_u8x4_f16x2_(u32 u, f16x2 nb, u32 * o01, u32 * o23) {
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = ua.f + nb;
    ub.f = ub.f + nb;
    *o01 = ua.u; *o23 = ub.u;
}
/* 5-op exact signed FP4 E2M1 -> 2x f16x2 in {-12..+12} */
static inline void moe_fp4_lo_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = qw & 0x07070707u;
    u32 s4  = (qw << 4) & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}
static inline void moe_fp4_hi_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = (qw >> 4) & 0x07070707u;
    u32 s4  = qw & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}

static inline float moe_load_sa_(moe_cptr_t scale_as, u32 sa_mode, u32 exp_id, u32 row,
                                  u64 sa_nb0, u64 sa_nb1) {
    if (!scale_as || sa_mode == 0u) return 1.0f;
    if (sa_mode == 1u) return *(moe_cf32p_t)scale_as;
    if (sa_mode == 2u) return *(moe_cf32p_t)(scale_as + (u64)exp_id * sa_nb0);
    return *(moe_cf32p_t)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);
}

static inline u32 moe_q5_hb4_(u32 h4) {
    return (((h4 & 15u) * 0x00204081u) & 0x01010101u) << 4;
}

static inline u32 moe_iq4nl_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 lo   = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    u32 hi7  = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    u32 mask = 0x80808080u - sb;
    return (lo ^ ((lo ^ hi7) & mask)) | (sb << 7);
}

static inline u32 moe_iq2_u8x4_(u32 nib4) {
    return __builtin_amdgcn_perm(0x002b1908u, 0x002b1908u, nib4);
}

static inline u32 moe_ksigns7_(u32 x) {
    return x | ((u32)(__builtin_popcount(x) & 1) << 7);
}

static inline void moe_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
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
    bool is_hi = (chunk >= 2u);
    *sc0 = is_hi ? hi_sc0 : lo_sc0;
    *sc1 = is_hi ? hi_sc1 : lo_sc1;
    *m0  = is_hi ? hi_m0  : lo_m0;
    *m1  = is_hi ? hi_m1  : lo_m1;
}

static inline float moe_dot4_u8_sgn_(u32 g32, u32 s4, f32x4 b) {
    union { float f; u32 u; } f0, f1, f2, f3;
    f0.f = (float)(g32 & 0xffu);
    f1.f = (float)((g32 >> 8) & 0xffu);
    f2.f = (float)((g32 >> 16) & 0xffu);
    f3.f = (float)(g32 >> 24);
    f0.u |= (s4 << 31);
    f1.u |= (s4 << 30) & 0x80000000u;
    f2.u |= (s4 << 29) & 0x80000000u;
    f3.u |= (s4 << 28) & 0x80000000u;
    return f0.f * b[0] + f1.f * b[1] + f2.f * b[2] + f3.f * b[3];
}

static inline f32x4 moe_u8x4_fma_f32x4_(u32 u, float d, float m) {
    return (f32x4){
        (float)(u & 0xffu) * d + m,
        (float)((u >> 8) & 0xffu) * d + m,
        (float)((u >> 16) & 0xffu) * d + m,
        (float)(u >> 24) * d + m
    };
}

static inline f32x4 moe_u8x4_sgn_f32x4_(u32 u, u32 s4, float d) {
    union { float f; u32 u; } f0, f1, f2, f3;
    f0.f = (float)(u & 0xffu);
    f1.f = (float)((u >> 8) & 0xffu);
    f2.f = (float)((u >> 16) & 0xffu);
    f3.f = (float)(u >> 24);
    f0.u |= (s4 << 31);
    f1.u |= (s4 << 30) & 0x80000000u;
    f2.u |= (s4 << 29) & 0x80000000u;
    f3.u |= (s4 << 28) & 0x80000000u;
    return (f32x4){f0.f * d, f1.f * d, f2.f * d, f3.f * d};
}

static inline float moe_dot_f32x4_(f32x4 a, f32x4 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static inline u32x2 moe_pack_u8_fma_f16_(u32 u, f16x2 dl2, f16x2 ml2) {
    f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2 + ml2;
    ub.f = (ub.f + off) * dl2 + ml2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_sub_mul_f16_(u32 u, f16x2 dl2, f16x2 off2) {
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off2) * dl2;
    ub.f = (ub.f + off2) * dl2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_fma_f32_(u32 u, float d, float m) {
    const f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    const f16 dh = (f16)d, mh = (f16)m;
    const f16x2 dl2 = {dh, dh}, ml2 = {mh, mh};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2 + ml2;
    ub.f = (ub.f + off) * dl2 + ml2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_sgn_f32_(u32 u, u32 s4, float d) {
    const f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    const f16 dh = (f16)d;
    const f16x2 dl2 = {dh, dh};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2;
    ub.f = (ub.f + off) * dl2;
    u32 p0 = ua.u ^ (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
    u32 p1 = ub.u ^ (((s4 & 4u) << 13) | ((s4 & 8u) << 28));
    return (u32x2){p0, p1};
}

/* Direct FP16 E2M1 LUT (high bytes of 2*E2M1 = {0,1,2,3,4,6,8,12}, low bytes 0x00) + v_fma_mix_f32 */
static inline __attribute__((always_inline)) float moe_fma_mix_lo_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) float moe_fma_mix_hi_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) void moe_fp4_dot4_lo_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, q & 0x07070707u) | ((q & 0x08080808u) << 4);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = moe_fma_mix_lo_(h01, v[0], *s0);
    *s1 = moe_fma_mix_hi_(h01, v[1], *s1);
    *s0 = moe_fma_mix_lo_(h23, v[2], *s0);
    *s1 = moe_fma_mix_hi_(h23, v[3], *s1);
}
static inline __attribute__((always_inline)) void moe_fp4_dot4_hi_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (q >> 4) & 0x07070707u) | (q & 0x80808080u);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = moe_fma_mix_lo_(h01, v[0], *s0);
    *s1 = moe_fma_mix_hi_(h01, v[1], *s1);
    *s0 = moe_fma_mix_lo_(h23, v[2], *s0);
    *s1 = moe_fma_mix_hi_(h23, v[3], *s1);
}

/* Zero-ds_bpermute 4-way 32-lane warp sum via DPP + v_permlanex16_b32 */
static inline __attribute__((always_inline)) void moe_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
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
    *o0 = v0 + t0; *o1 = v1 + t1; *o2 = v2 + t2; *o3 = v3 + t3;
}
static inline __attribute__((always_inline)) float moe_act_eval_(float x, u32 act_op) {
    if (act_op == 0u) return x;
    if (act_op == 1u) { float r = (x > 0.0f) ? x : 0.0f; return r * r; }
    if (act_op == 2u) return x * fast_rcpf_(1.0f + fast_expf_(-x));
    if (act_op == 3u) {
        float u = -1.5957691216057308f * x * (1.0f + 0.044715f * x * x);
        return x * fast_rcpf_(1.0f + fast_expf_(u));
    }
    if (act_op == 4u) return (x > 0.0f) ? x : 0.0f;
    /* act_op == 5u: softcap-16 ReLU^2 matching elem.py w13f_tanh_fast_ */
    if (x <= 0.0f) return 0.0f;
    float e = fast_expf_(-0.125f * x);
    float t = 16.0f * ((1.0f - e) * fast_rcpf_(1.0f + e));
    return t * t;
}
""")

    MOE_BLK32_CORE = ("q4_1", "q5_0", "iq4_nl")
    MOE_SB256_TYPES = ("q2_k", "q3_k", "iq4_xs", "iq1_s", "iq1_m",
                        "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
                        "q5_k", "q6_k")
    MOE_CORE5 = ("q4_k", "q5_1", "q8_0", "q4_0", "mxfp4")
    MOE_GLU_EXT = ("q5_k", "q6_k", "iq2_s", "iq3_s")
    MOE_DN_EXT  = ("q5_k", "q6_k", "iq4_xs")
    MOE_WMMA_GLU = ("q4_k", "q5_1", "q8_0", "mxfp4", "q5_k", "q6_k", "iq2_s", "iq3_s")
    MOE_WMMA_DN  = ("q4_k", "q5_1", "q8_0", "mxfp4", "q5_k", "q6_k", "iq4_xs")
    MOE_EXT15 = MOE_BLK32_CORE + MOE_SB256_TYPES
    MOE_ALL20 = MOE_CORE5 + MOE_EXT15

    BLK_INFO = {
        "q4_k":    (256, 144),
        "q8_0":    (32,  34),
        "mxfp4":   (32,  17),
        "q4_0":    (32,  18),
        "q4_1":    (32,  20),
        "q5_0":    (32,  22),
        "q5_1":    (32,  24),
        "iq4_nl":  (32,  18),
        "q2_k":    (256, 84),
        "q3_k":    (256, 110),
        "iq4_xs":  (256, 136),
        "iq1_s":   (256, 50),
        "iq1_m":   (256, 56),
        "iq2_xxs": (256, 66),
        "iq2_xs":  (256, 74),
        "iq2_s":   (256, 82),
        "iq3_xxs": (256, 98),
        "iq3_s":   (256, 110),
        "q5_k":    (256, 176),
        "q6_k":    (256, 210),
    }
    q_base_map = {"q4_0": 2, "q4_1": 4, "q5_0": 6, "q5_1": 8, "iq4_nl": 2}

    def rbytes_expr(tname):
        bsz, bby = BLK_INFO[tname]
        sh = 5 if bsz == 32 else 8
        return f"(k >> {sh}) * {bby}u"

    def _ro(o_expr, roff):
        return f"({o_expr}) + {roff}" if roff else o_expr

    def _moe_slc_grp(arm_fn, ind="            "):
        return (
            f"{ind}if (__builtin_expect(kfd_slc != 0u, 1)) {{\n"
            f"{arm_fn('moe_ld_dec_slc')}\n"
            f"{ind}}} else {{\n"
            f"{arm_fn('moe_ld_c')}\n"
            f"{ind}}}"
        )

    # =========================================================================
    # SHARED M=1 N-ROW (2 or 4) INNER LOOP BUILDER (ALL 17 TYPES!)
    # Low VGPRs (<=96 VGPRs!) via sched_barrier between halves & row pairs!
    # =========================================================================
    def _m1_inner(tname, ld, rsrcs=None, sw_pipe=True, use_voff=False, burst=False):
        if rsrcs is None:
            rsrcs = [("ra0", ""), ("ra1", ""), ("ra2", ""), ("ra3", "")]
        nrows = len(rsrcs)
        bsz, bby = BLK_INFO[tname]

        if bsz == 32:
            def _ld_call(fn, kind, rn, vo, ro):
                return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"

            def ld_all_blk32(s, o, ind="            "):
                decls = []
                for r in range(nrows):
                    if tname in ("q4_0", "iq4_nl"): decls.append(f"u16 d{r}_{s};")
                    elif tname == "q4_1": decls.append(f"u32 dm{r}_{s};")
                    elif tname == "q5_0": decls.append(f"u16 d{r}_{s}; u32 h{r}_{s};")
                    else: decls.append(f"u32x2 h{r}_{s};")
                decls.append(" ".join(f"u32x2 q{r}_{s};" for r in range(nrows)))
                decl_str = f"{ind}" + " ".join(decls) + f"\n{ind}u32 _qo_{s} = ({o}) + q_add;\n"
                def _arm(fn):
                    hs = []
                    for r, (rn, ro) in enumerate(rsrcs):
                        if tname in ("q4_0", "iq4_nl"):
                            hs.append(f"d{r}_{s} = {_ld_call(fn, 'b16', rn, o, ro)};")
                        elif tname == "q4_1":
                            hs.append(f"dm{r}_{s} = {_ld_call(fn, 'b32', rn, o, ro)};")
                        elif tname == "q5_0":
                            hs.append(f"d{r}_{s} = {_ld_call(fn, 'b16', rn, o, ro)}; h{r}_{s} = {_ld_call(fn, 'b32', rn, f'({o}) + 2u', ro)};")
                        else:
                            hs.append(f"h{r}_{s} = {_ld_call(fn, 'b64', rn, o, ro)};")
                    qs = [f"q{r}_{s} = {_ld_call(fn, 'b64', rn, f'_qo_{s}', ro)};" for r, (rn, ro) in enumerate(rsrcs)]
                    return f"{ind}    " + " ".join(hs) + f"\n{ind}    " + " ".join(qs)
                return decl_str + _moe_slc_grp(_arm, ind)

            def cp_all():
                ps = []
                for r in range(nrows):
                    if tname in ("q4_0", "iq4_nl"): ps.append(f"d{r}_c=d{r}_n;")
                    elif tname == "q4_1": ps.append(f"dm{r}_c=dm{r}_n;")
                    elif tname == "q5_0": ps.append(f"d{r}_c=d{r}_n; h{r}_c=h{r}_n;")
                    else: ps.append(f"h{r}_c=h{r}_n;")
                    ps.append(f"q{r}_c=q{r}_n;")
                return " ".join(ps)

            ld_b = """                moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""

            def _split_calls(fmt):
                c01 = " ".join(fmt(r) for r in range(min(2, nrows)))
                if nrows <= 2:
                    return c01
                c23 = " ".join(fmt(r) for r in range(2, nrows))
                return f"{c01}\n                __builtin_amdgcn_sched_barrier(0);\n                {c23}"

            if tname == "q4_0":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 8.0f * (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                                    + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                             + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q4_1":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, dm{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                            + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, DM_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                             + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                    (ACC_) += fp16_to_f32((u16)(DM_)) * p_ + fp16_to_f32((u16)((DM_) >> 16)) * bsum_; \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q5_0":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, h{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 16.0f * ((((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                                     + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))));
                #define MOE_ONE_(ACC_, D_, H_, Q_) do {{ \\
                    u32 hlo_ = (H_) >> qh_lo, hhi_ = (H_) >> qh_hi; \\
                    float p_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), bl0_) \\
                             + dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), bh0_) \\
                             + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                             + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q5_1":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, h{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                            + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, H_, Q_) do {{ \\
                    u32 hlo_ = (H_)[1] >> qh_lo, hhi_ = (H_)[1] >> qh_hi; \\
                    float p_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), bl0_) \\
                             + dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), bh0_) \\
                             + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                             + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                    (ACC_) += fp16_to_f32((u16)(H_)[0]) * p_ + fp16_to_f32((u16)((H_)[0] >> 16)) * bsum_; \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            else:
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 128.0f * ((((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                                      + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))));
                #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_(moe_iq4nl_u8x4_((Q_)[0] & 0x0f0f0f0fu), bl0_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu), bh0_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_((Q_)[1] & 0x0f0f0f0fu), bl1_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu), bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            qh_decl = "        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;\n" if tname in ("q5_0", "q5_1") else ""
            if not sw_pipe:
                return f"""
        const u32 nblocks = k >> 5, bi_l = lane >> 1, half = lane & 1u, q_add = {q_base_map[tname]}u + half * 8u;
{qh_decl}        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 o_c = b_c * {bby}u;
{ld_b}
{ld_all_blk32("c", "o_c", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
        }}"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 q_add   = {q_base_map[tname]}u + half * 8u;
{qh_decl}        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = b_c * {bby}u;
{ld_all_blk32("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b}
                u32 b_n = s * 16u + bi_l, o_n = b_n * {bby}u;
{ld_all_blk32("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; {cp_all()}
            }}
            {{
{ld_b}
{comp}
            }}
        }}
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 o_c = b_c * {bby}u;
{ld_b}
{ld_all_blk32("c", "o_c", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
        }}"""

        # --- 256-elem SB types: 8L/SB wide loads with strict VGPR discipline! ---
        if tname == "iq4_xs":
            h_lds = "\n".join(f"            u32x2 h{r} = {ld}_b64_({rn}, {_ro('o_c', ro)}); u32x4 q{r} = {ld}_b128_({rn}, {_ro('o_c', ro)} + q_off);" for r, (rn, ro) in enumerate(rsrcs))
            dls   = "\n".join(f"            float dl{r}_ = fp16_to_f32((u16)h{r}[0]) * (float)((i32)(((h{r}[1] >> ls_sh) & 15u) | (((h{r}[0] >> (16u + hs_sh)) & 3u) << 4)) - 32);" for r in range(nrows))
            ps_i  = ", ".join(f"p{r}_ = 0.0f" for r in range(nrows))
            ps_u  = "\n".join(
                f"                p{r}_ += dot4_u8_f32x4_(moe_iq4nl_u8x4_(q{r}[w_] & 0x0f0f0f0fu), bl_) + dot4_u8_f32x4_(moe_iq4nl_u8x4_((q{r}[w_] >> 4) & 0x0f0f0f0fu), bh_);"
                for r in range(nrows))
            accs  = " ".join(f"acc{r} += dl{r}_ * (p{r}_ - b128_);" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_off = 8u + ib * 16u, b_off = ib * 32u, ls_sh = 4u * ib, hs_sh = 2u * ib;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 136u;
{h_lds}
            __builtin_amdgcn_sched_barrier(0);
{dls}
            float {ps_i}, bsum_ = 0.0f;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(moe_cf32x4p_t)(bp_ + w_ * 4u);
                f32x4 bh_ = *(moe_cf32x4p_t)(bp_ + 16u + w_ * 4u);
                bsum_ += ((bl_[0]+bl_[1])+(bl_[2]+bl_[3])) + ((bh_[0]+bh_[1])+(bh_[2]+bh_[3]));
{ps_u}
            }}
            float b128_ = 128.0f * bsum_;
            {accs}
        }}"""

        if tname == "iq2_s":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32 ql{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u32 sg{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + s_o); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 74u + ib);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2s_half(is_hi):
                ql_sh = " >> 16" if is_hi else ""
                sg_sh = " >> 16" if is_hi else ""
                qh_sh = " >> 4" if is_hi else ""
                sc_e  = lambda r: f"((u32)sc{r} >> 4)" if is_hi else f"((u32)sc{r} & 15u)"
                bo    = 16 if is_hi else 0
                g_lds = "\n".join(
                    f"                u32 qh{r}_ = (u32)qh{r}{qh_sh}; u32 ql{r}_ = ql{r}{ql_sh}; u32 g0_{r} = moe_iq2s_grid_u32[(ql{r}_ & 0xffu) | ((qh{r}_ << 8) & 0x300u)]; u32 g1_{r} = moe_iq2s_grid_u32[((ql{r}_ >> 8) & 0xffu) | ((qh{r}_ << 6) & 0x300u)];"
                    for r in range(nrows))
                dots  = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float){sc_e(r)}) * 0.25f; u32 s_ = sg{r}{sg_sh}; acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s_ >> 8, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s_ >> 12, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 4u, s_o = 34u + ib * 4u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 82u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2s_half(False)}
{_iq2s_half(True)}
        }}"""

        if tname == "iq2_xxs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qa{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2xxs_half(is_hi):
                qsh = " >> 16" if is_hi else ""
                ssh0, ssh1 = (14, 21) if is_hi else (0, 7)
                bo = 16 if is_hi else 0
                g_lds = "\n".join(
                    f"                u32 q{r}_ = qa{r}[0]{qsh}; u32 g0_{r} = moe_iq2xxs_grid_u32[q{r}_ & 0xffu], g1_{r} = moe_iq2xxs_grid_u32[(q{r}_ >> 8) & 0xffu];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float)(qa{r}[1] >> 28)) * 0.25f; u32 s0_ = moe_ksigns7_((qa{r}[1] >> {ssh0}u) & 127u), s1_ = moe_ksigns7_((qa{r}[1] >> {ssh1}u) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s0_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s0_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s1_, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 66u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2xxs_half(False)}
{_iq2xxs_half(True)}
        }}"""

        if tname == "iq2_xs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2xs_half(hi):
                bo = 16 if hi else 0
                sc_e = lambda r: f"((u32)sc{r} >> 4)" if hi else f"((u32)sc{r} & 15u)"
                g_lds = "\n".join(
                    f"                u32 q0_{r} = qs{r}[{hi}] & 0xffffu, q1_{r} = qs{r}[{hi}] >> 16; u32 g0_{r} = moe_iq2xs_grid_u32[q0_{r} & 511u], g1_{r} = moe_iq2xs_grid_u32[q1_{r} & 511u];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float){sc_e(r)}) * 0.25f; u32 s0_ = moe_ksigns7_((q0_{r} >> 9) & 127u), s1_ = moe_ksigns7_((q1_{r} >> 9) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s0_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s0_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s1_, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 74u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2xs_half(0)}
{_iq2xs_half(1)}
        }}"""

        if tname == "iq3_xxs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u32 ss{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + s_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq3xxs_half(hi):
                bo = 16 if hi else 0
                ssh0, ssh1 = (14, 21) if hi else (0, 7)
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float)(ss{r} >> 28)) * 0.5f; u32 qw_ = qs{r}[{hi}]; u32 g0_ = iq3xxs_grid[qw_ & 0xffu], g1_ = iq3xxs_grid[(qw_ >> 8) & 0xffu], g2_ = iq3xxs_grid[(qw_ >> 16) & 0xffu], g3_ = iq3xxs_grid[qw_ >> 24]; u32 s0_ = moe_ksigns7_((ss{r} >> {ssh0}u) & 127u), s1_ = moe_ksigns7_((ss{r} >> {ssh1}u) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(g0_, s0_, b0_) + moe_dot4_u8_sgn_(g1_, s0_ >> 4, b1_) + moe_dot4_u8_sgn_(g2_, s1_, b2_) + moe_dot4_u8_sgn_(g3_, s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, s_o = 66u + ib * 4u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 98u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq3xxs_half(0)}
{_iq3xxs_half(1)}
        }}"""

        if tname == "iq3_s":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib); u32 sg{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + sg_o); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + sc_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq3s_half(hi):
                bo = 16 if hi else 0
                qh_sh = " >> 4" if hi else ""
                sg_sh = " >> 16" if hi else ""
                dots = "\n".join(
                    f"                {{ u32 nib_ = (ib & 1u) ? ((u32)sc{r} >> 4) : ((u32)sc{r} & 15u); float db_ = fp16_to_f32(d{r}) * (1.0f + 2.0f * (float)nib_); u32 qw_ = qs{r}[{hi}], qh4_ = (u32)qh{r}{qh_sh}; u32 g0_ = iq3s_grid[(qw_ & 0xffu) | ((qh4_ & 1u) << 8)], g1_ = iq3s_grid[((qw_ >> 8) & 0xffu) | (((qh4_ >> 1) & 1u) << 8)], g2_ = iq3s_grid[((qw_ >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)], g3_ = iq3s_grid[(qw_ >> 24) | (((qh4_ >> 3) & 1u) << 8)]; u32 s_ = sg{r}{sg_sh}; acc{r} += db_ * (moe_dot4_u8_sgn_(g0_, s_, b0_) + moe_dot4_u8_sgn_(g1_, s_ >> 4, b1_) + moe_dot4_u8_sgn_(g2_, s_ >> 8, b2_) + moe_dot4_u8_sgn_(g3_, s_ >> 12, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, sg_o = 74u + ib * 4u, sc_o = 106u + (ib >> 1), b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 110u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq3s_half(0)}
{_iq3s_half(1)}
        }}"""

        if tname == "iq1_m":
            lds8 = "\n".join(
                f"                u32x2 scw{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + 48u); u32 qs{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u16 qh{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + h_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            pre_sc8 = "\n".join(
                f"                float dl0_{r}, dl1_{r}; {{ u16 s0_=(u16)scw{r}[0], s1_=(u16)(scw{r}[0]>>16), s2_=(u16)scw{r}[1], s3_=(u16)(scw{r}[1]>>16); u16 sf_=(u16)((s0_>>12)|((s1_>>8)&0x00f0u)|((s2_>>4)&0x0f00u)|(s3_&0xf000u)); float df_=fp16_to_f32(sf_); u32 scu_=(scw{r}[sc_wi]>>sc_sh16)>>sc_sh6; dl0_{r}=df_*(float)(2u*(scu_&7u)+1u); dl1_{r}=df_*(float)(2u*((scu_>>3)&7u)+1u); }}"
                for r in range(nrows))
            def _iq1m8_half(is_hi):
                bo = 16 if is_hi else 0
                qsh = " >> 16" if is_hi else ""
                hsh = " >> 8" if is_hi else ""
                dl_nm = "dl1" if is_hi else "dl0"
                g_lds = "\n".join(
                    f"                    u32 q{r}_ = qs{r}{qsh}, h{r}_ = (u32)qh{r}{hsh}; u32 g0_{r} = moe_iq1s_grid_u32[(q{r}_ & 0xffu) | ((h{r}_ << 8) & 0x700u)], g1_{r} = moe_iq1s_grid_u32[((q{r}_ >> 8) & 0xffu) | ((h{r}_ << 4) & 0x700u)];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                    {{ float dlt0_=(h{r}_&0x08u)?-1.125f:-0.875f, dlt1_=(h{r}_&0x80u)?-1.125f:-0.875f; float sm0_=dot4_u8_f32x4_(g0_{r}&0x03030303u,b0_)+dot4_u8_f32x4_((g0_{r}>>4)&0x03030303u,b1_)+dlt0_*bsum01_; float sm1_=dot4_u8_f32x4_(g1_{r}&0x03030303u,b2_)+dot4_u8_f32x4_((g1_{r}>>4)&0x03030303u,b3_)+dlt1_*bsum23_; acc{r} += {dl_nm}_{r} * (sm0_ + sm1_); }}"
                    for r in range(nrows))
                return f"""                {{
                    f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                    f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                    __builtin_amdgcn_sched_barrier(0);
                    float bsum01_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
                    float bsum23_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
{dots}
                }}"""
            lds16 = "\n".join(
                f"                u32x2 scw{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + 48u); u16 qs{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + g16 * 2u); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 32u + g16);"
                for r, (rn, ro) in enumerate(rsrcs))
            g16_lds = "\n".join(
                f"                u32 g0_{r} = moe_iq1s_grid_u32[((u32)qs{r} & 0xffu) | (((u32)qh{r} << 8) & 0x700u)], g1_{r} = moe_iq1s_grid_u32[((u32)qs{r} >> 8) | (((u32)qh{r} << 4) & 0x700u)];"
                for r in range(nrows))
            d16_dots = "\n".join(
                f"                {{ u16 s0_=(u16)scw{r}[0], s1_=(u16)(scw{r}[0]>>16), s2_=(u16)scw{r}[1], s3_=(u16)(scw{r}[1]>>16); u16 sf_=(u16)((s0_>>12)|((s1_>>8)&0x00f0u)|((s2_>>4)&0x0f00u)|(s3_&0xf000u)); u32 scu_=(scw{r}[sc_wi]>>sc_sh16)&0xffffu; float dl_=fp16_to_f32(sf_)*(float)(2u*((scu_>>sc_sh6)&7u)+1u); float dlt0_=(qh{r}&0x08u)?-1.125f:-0.875f, dlt1_=(qh{r}&0x80u)?-1.125f:-0.875f; float sm0_=dot4_u8_f32x4_(g0_{r}&0x03030303u,b0_)+dot4_u8_f32x4_((g0_{r}>>4)&0x03030303u,b1_)+dlt0_*bsum01_; float sm1_=dot4_u8_f32x4_(g1_{r}&0x03030303u,b2_)+dot4_u8_f32x4_((g1_{r}>>4)&0x03030303u,b3_)+dlt1_*bsum23_; acc{r} += dl_ * (sm0_ + sm1_); }}"
                for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8;
        if (nblocks >= 4u) {{
            const u32 sb = lane >> 3, ib = lane & 7u;
            const u32 q_o = ib * 4u, h_o = 32u + ib * 2u, b_off = ib * 32u;
            const u32 sc_wi = ib >> 2, sc_sh16 = ((ib >> 1) & 1u) * 16u, sc_sh6 = 6u * (ib & 1u);
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
                u32 o_c = i_c * 56u;
{lds8}
                moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
                __builtin_amdgcn_sched_barrier(0);
{pre_sc8}
{_iq1m8_half(False)}
{_iq1m8_half(True)}
            }}
        }} else {{
            const u32 sb = lane >> 4, g16 = lane & 15u, ib = g16 >> 1, half = g16 & 1u;
            const u32 sc_wi = ib >> 2, sc_sh16 = ((ib >> 1) & 1u) * 16u, sc_sh6 = 6u * (ib & 1u) + 3u * half;
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                u32 o_c = i_c * 56u;
{lds16}
                moe_cf32p_t bp_ = bf + i_c * 256u + g16 * 16u;
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
                __builtin_amdgcn_sched_barrier(0);
{g16_lds}
                __builtin_amdgcn_sched_barrier(0);
                float bsum01_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
                float bsum23_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
{d16_dots}
            }}
        }}"""

        if tname == "iq1_s":
            lds8 = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32 qs{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u16 qh{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + h_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq1s8_half(is_hi):
                bo = 16 if is_hi else 0
                qsh = " >> 16" if is_hi else ""
                hsh0, hsh1 = (6, 9) if is_hi else (0, 3)
                g_lds = "\n".join(
                    f"                u32 q{r}_ = qs{r}{qsh}; u32 g0_{r} = moe_iq1s_grid_u32[(q{r}_ & 0xffu) | ((((u32)qh{r} >> {hsh0}u) & 7u) << 8)], g1_{r} = moe_iq1s_grid_u32[((q{r}_ >> 8) & 0xffu) | ((((u32)qh{r} >> {hsh1}u) & 7u) << 8)];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float dl_ = fp16_to_f32(d{r}) * (float)(2u * (((u32)qh{r} >> 12) & 7u) + 1u); float dlt_ = (qh{r} & 0x8000u) ? -1.125f : -0.875f; float sm_ = dot4_u8_f32x4_(g0_{r} & 0x03030303u, b0_) + dot4_u8_f32x4_((g0_{r} >> 4) & 0x03030303u, b1_) + dot4_u8_f32x4_(g1_{r} & 0x03030303u, b2_) + dot4_u8_f32x4_((g1_{r} >> 4) & 0x03030303u, b3_); acc{r} += dl_ * (sm_ + dlt_ * bsum_); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
                float bsum_ = (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                            + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 4u, h_o = 34u + ib * 2u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 50u;
{lds8}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq1s8_half(False)}
{_iq1s8_half(True)}
        }}"""

        if tname == "q2_k":
            lds = "\n".join(
                f"            u32 dm{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + 80u); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + g16); u32x4 q{r} = {ld}_b128_({rn}, {_ro('o_c', ro)} + q_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            rcalls = " ".join(f"MOE_Q2K_ROW_(acc{r}, dm{r}, sc{r}, q{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u, half = g16 & 1u;
        const u32 q_o = 16u + (g16 >> 3) * 32u + half * 16u, q_sh = 2u * ((g16 >> 1) & 3u), b_off = g16 * 16u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            u32 o_c = i_c * 84u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                        + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q2K_ROW_(ACC_, DM_, SC_, Q_) do {{ \\
                float s_ = dot4_u8_f32x4_(((Q_)[0] >> q_sh) & 0x03030303u, b0_) \\
                         + dot4_u8_f32x4_(((Q_)[1] >> q_sh) & 0x03030303u, b1_) \\
                         + dot4_u8_f32x4_(((Q_)[2] >> q_sh) & 0x03030303u, b2_) \\
                         + dot4_u8_f32x4_(((Q_)[3] >> q_sh) & 0x03030303u, b3_); \\
                (ACC_) += fp16_to_f32((u16)(DM_)) * (float)((u32)(SC_) & 15u) * s_ \\
                        - fp16_to_f32((u16)((DM_) >> 16)) * (float)((u32)(SC_) >> 4) * bsum_; \\
            }} while (0)
            {rcalls}
            #undef MOE_Q2K_ROW_
        }}"""

        if tname == "q3_k":
            rcalls = "\n".join(
                f"            MOE_Q3K_ROW_(acc{r}, {rn}, {_ro('o_c', ro)});"
                for r, (rn, ro) in enumerate(rsrcs))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u, half = g16 & 1u;
        const u32 q_sh = 2u * ((g16 >> 1) & 3u), hb_sh = g16 >> 1, b_off = g16 * 16u;
        const u32 sc_lo_o = 96u + (g16 & 7u), sc_hi_o = 104u + (g16 & 3u), sc_hi_sh = 2u * (g16 >> 2);
        const u32 hm_o = half * 16u, q_o = 32u + (g16 >> 3) * 32u + half * 16u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            u32 o_c = i_c * 110u;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            float b4_ = 4.0f * ((((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                              + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]))));
            #define MOE_Q3K_ROW_(ACC_, RA_, OB_) do {{ \\
                u32 ob_ = (OB_); \\
                u16 d_ = {ld}_b16_(RA_, ob_ + 108u); \\
                u8 slo_ = {ld}_b8_(RA_, ob_ + sc_lo_o), shi_ = {ld}_b8_(RA_, ob_ + sc_hi_o); \\
                u32x4 hm_ = {ld}_b128_(RA_, ob_ + hm_o), q_ = {ld}_b128_(RA_, ob_ + q_o); \\
                u32 sc_lo4_ = (g16 < 8u) ? ((u32)slo_ & 15u) : ((u32)slo_ >> 4); \\
                i32 sc_ = (i32)(sc_lo4_ | ((((u32)shi_ >> sc_hi_sh) & 3u) << 4)) - 32; \\
                float s_ = dot4_u8_f32x4_(((q_[0] >> q_sh) & 0x03030303u) | (((hm_[0] >> hb_sh) & 0x01010101u) << 2), b0_) \\
                         + dot4_u8_f32x4_(((q_[1] >> q_sh) & 0x03030303u) | (((hm_[1] >> hb_sh) & 0x01010101u) << 2), b1_) \\
                         + dot4_u8_f32x4_(((q_[2] >> q_sh) & 0x03030303u) | (((hm_[2] >> hb_sh) & 0x01010101u) << 2), b2_) \\
                         + dot4_u8_f32x4_(((q_[3] >> q_sh) & 0x03030303u) | (((hm_[3] >> hb_sh) & 0x01010101u) << 2), b3_); \\
                (ACC_) += (fp16_to_f32(d_) * (float)sc_) * (s_ - b4_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q3K_ROW_
        }}"""

        if tname == "q5_k":
            if use_voff:
                def _q5_r_voffs(r, rn, ro, rl):
                    ro0 = ro if ro else "0u"
                    return (
                        f"        u32 vh{r}_  = o_c + ((kfd_slc & 2u) ? (640u + ({rl}) * 16u) : ({ro0}));\n"
                        f"        u32 vhm{r}_ = o_c + hm_o + ((kfd_slc & 2u) ? (512u + ({rl}) * 32u) : (({ro0}) + 16u));\n"
                        f"        u32 vq{r}_  = o_c + q_o  + ((kfd_slc & 2u) ? (({rl}) * 128u)       : (({ro0}) + 48u));"
                    )
                voff_decls = "\n".join(_q5_r_voffs(r, *item) for r, item in enumerate(rsrcs))
                voff_adv = " ".join(f"vh{r}_ += step_o; vhm{r}_ += step_o; vq{r}_ += step_o;" for r in range(len(rsrcs)))
                rcalls = "\n".join(
                    f"            MOE_Q5K_ROW_(acc{r}, {item[0]}, vh{r}_, vhm{r}_, vq{r}_);"
                    for r, item in enumerate(rsrcs))
                return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 o_c = sb * ((kfd_slc & 2u) ? 704u : 176u);
        u32 step_o = (kfd_slc & 2u) ? 1408u : 352u; __asm__("" : "+v"(step_o));
        u32 is_soa_v = kfd_slc & 2u; __asm__("" : "+v"(is_soa_v));
{voff_decls}
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, RA_, VH_, VHM_, VQ_) do {{ \\
                u32x4 h_; u32x2 hm_, q_; \\
                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{ \\
                    h_  = moe_ld_dec_slc_b128_((RA_), (VH_)); \\
                    hm_ = moe_ld_dec_slc_b64_((RA_), (VHM_)); \\
                    q_  = moe_ld_dec_slc_b64_((RA_), (VQ_)); \\
                }} else {{ \\
                    h_  = moe_ld_c_b128_((RA_), (VH_)); \\
                    hm_ = moe_ld_c_b64_((RA_), (VHM_)); \\
                    q_  = moe_ld_c_b64_((RA_), (VQ_)); \\
                }} \\
                u32 sc0_, sc1_, m0_, m1_; \\
                moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                {{ u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                   u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2]; \\
                   u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]); \\
                   u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                   sc0_ = is_soa_v ? (pk_ & 63u) : sc0_; \\
                   m0_  = is_soa_v ? ((pk_ >> 6u) & 63u) : m0_; \\
                   sc1_ = is_soa_v ? ((pk_ >> 12u) & 63u) : sc1_; \\
                   m1_  = is_soa_v ? ((pk_ >> 18u) & 63u) : m1_; }} \\
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_((q_[0] & 0x0f0f0f0fu) | (((hm_[0] >> hb_lo) & 0x01010101u) << 4), b0_) \\
                           + dot4_u8_f32x4_((q_[1] & 0x0f0f0f0fu) | (((hm_[1] >> hb_lo) & 0x01010101u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_(((q_[0] >> 4) & 0x0f0f0f0fu) | (((hm_[0] >> hb_hi) & 0x01010101u) << 4), b2_) \\
                           + dot4_u8_f32x4_(((q_[1] >> 4) & 0x0f0f0f0fu) | (((hm_[1] >> hb_hi) & 0x01010101u) << 4), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            {voff_adv}
        }}"""
            def _q5_r_soffs(r, rn, ro, rl):
                ro0 = ro if ro else "0u"
                return (
                    f"        const u32 sh{r}_  = uni_u32_(is_soa ? (2560u + ({rl}) * 16u) : ({ro0}));\n"
                    f"        const u32 shm{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 32u) : (({ro0}) + 16u));\n"
                    f"        const u32 sq{r}_  = uni_u32_(is_soa ? (({rl}) * 128u)        : (({ro0}) + 48u));"
                )
            soff_decls = "\n".join(_q5_r_soffs(r, *item) for r, item in enumerate(rsrcs))
            if not burst:
                rcalls = "\n".join(
                    f"            MOE_Q5K_ROW_(acc{r}, {item[0]}, sh{r}_, shm{r}_, sq{r}_);"
                    for r, item in enumerate(rsrcs))
                return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
        const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, RA_, SH_, SHM_, SQ_) do {{ \\
                u32x4 h_; u32x2 hm_, q_; \\
                if (__builtin_expect(use_dlc, 1)) {{ \\
                    h_  = moe_ld_dec_slc_so_b128_((RA_), o_c, (SH_)); \\
                    hm_ = moe_ld_dec_slc_so_b64_((RA_), o_c + hm_o, (SHM_)); \\
                    q_  = moe_ld_dec_slc_so_b64_((RA_), o_c + q_o, (SQ_)); \\
                }} else {{ \\
                    h_  = moe_ld_c_so_b128_((RA_), o_c, (SH_)); \\
                    hm_ = moe_ld_c_so_b64_((RA_), o_c + hm_o, (SHM_)); \\
                    q_  = moe_ld_c_so_b64_((RA_), o_c + q_o, (SQ_)); \\
                }} \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                    u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2]; \\
                    u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_((q_[0] & 0x0f0f0f0fu) | (((hm_[0] >> hb_lo) & 0x01010101u) << 4), b0_) \\
                           + dot4_u8_f32x4_((q_[1] & 0x0f0f0f0fu) | (((hm_[1] >> hb_lo) & 0x01010101u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_(((q_[0] >> 4) & 0x0f0f0f0fu) | (((hm_[0] >> hb_hi) & 0x01010101u) << 4), b2_) \\
                           + dot4_u8_f32x4_(((q_[1] >> 4) & 0x0f0f0f0fu) | (((hm_[1] >> hb_hi) & 0x01010101u) << 4), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            o_c += step_o;
        }}"""
            q5_decls = " ".join(f"u32x4 h{r}_; u32x2 hm{r}_, q{r}_;" for r in range(nrows))
            def _q5_ld_arm(fn):
                return "\n".join(
                    f"                h{r}_ = {fn}_so_b128_({item[0]}, o_c, sh{r}_); hm{r}_ = {fn}_so_b64_({item[0]}, o_c + hm_o, shm{r}_); q{r}_ = {fn}_so_b64_({item[0]}, o_c + q_o, sq{r}_);"
                    for r, item in enumerate(rsrcs))
            q5_lds = (
                f"            {q5_decls}\n"
                f"            if (__builtin_expect(use_dlc, 1)) {{\n"
                f"{_q5_ld_arm('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q5_ld_arm('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = "\n".join(
                f"            MOE_Q5K_ROW_(acc{r}, h{r}_, hm{r}_, q{r}_);"
                for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
        const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
{q5_lds}
            __builtin_amdgcn_sched_barrier(0);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, H_, HM_, Q_) do {{ \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                    u32 hi_ = (chunk >= 2u) ? (H_)[3] : (H_)[2]; \\
                    u32 lo_ = (chunk < 2u) ? (H_)[1] : ((chunk == 2u) ? (H_)[2] : (H_)[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    moe_unpack_q45_scales_((H_)[1], (H_)[2], (H_)[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float d_ = fp16_to_f32((u16)(H_)[0]), dm_ = fp16_to_f32((u16)((H_)[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | ((((HM_)[0] >> hb_lo) & 0x01010101u) << 4), b0_) \\
                           + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | ((((HM_)[1] >> hb_lo) & 0x01010101u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | ((((HM_)[0] >> hb_hi) & 0x01010101u) << 4), b2_) \\
                           + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | ((((HM_)[1] >> hb_hi) & 0x01010101u) << 4), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            o_c += step_o;
        }}"""

        # q6_k
        if use_voff:
            def _q6_r_voffs(r, rn, ro, rl):
                ro0 = ro if ro else "0u"
                return (
                    f"        u32 vd{r}_  = o_c + ((kfd_slc & 2u) ? (832u + ({rl}) * 2u)  : (({ro0}) + 208u));\n"
                    f"        u32 vsl{r}_ = o_c + s_lo_o + ((kfd_slc & 2u) ? (768u + ({rl}) * 16u) : (({ro0}) + 192u));\n"
                    f"        u32 vql{r}_ = o_c + ql_o + ((kfd_slc & 2u) ? (({rl}) * 128u)       : ({ro0}));\n"
                    f"        u32 vqh{r}_ = o_c + qh_o + ((kfd_slc & 2u) ? (512u + ({rl}) * 64u) : (({ro0}) + 128u));"
                )
            voff_decls = "\n".join(_q6_r_voffs(r, *item) for r, item in enumerate(rsrcs))
            voff_adv = " ".join(f"vd{r}_ += step_o; vsl{r}_ += step_o; vql{r}_ += step_o; vqh{r}_ += step_o;" for r in range(len(rsrcs)))
            q6_decls = " ".join(f"u16 d{r}; i8 sl{r}, sh{r}; u32x2 ql{r}, qh{r};" for r in range(nrows))
            def _q6_vld_arm(fn):
                return "\n".join(
                    f"                d{r} = {fn}_b16_({item[0]}, vd{r}_); sl{r} = (i8){fn}_b8_({item[0]}, vsl{r}_); sh{r} = (i8){fn}_b8_({item[0]}, vsl{r}_ + 4u); ql{r} = {fn}_b64_({item[0]}, vql{r}_); qh{r} = {fn}_b64_({item[0]}, vqh{r}_);"
                    for r, item in enumerate(rsrcs))
            lds = (
                f"            {q6_decls}\n"
                f"            if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                f"{_q6_vld_arm('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q6_vld_arm('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sl{r}, sh{r}, ql{r}, qh{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 s_lo_o = h * 8u + seg_lo * 2u + (l0 >> 4);
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 o_c = sb * ((kfd_slc & 2u) ? 840u : 210u);
        u32 step_o = (kfd_slc & 2u) ? 1680u : 420u; __asm__("" : "+v"(step_o));
{voff_decls}
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SL_, SH_, QL_, QH_) do {{ \\
                float slo_ = dot4_u8_f32x4_(((QL_)[0] & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_lo) & 0x03030303u) << 4), b0_) \\
                           + dot4_u8_f32x4_(((QL_)[1] & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_lo) & 0x03030303u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_((((QL_)[0] >> 4) & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_hi) & 0x03030303u) << 4), b2_) \\
                           + dot4_u8_f32x4_((((QL_)[1] >> 4) & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_hi) & 0x03030303u) << 4), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)(SL_) * (slo_ - blo32_) + (float)(SH_) * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            {voff_adv}
        }}"""
        def _q6_r_soffs(r, rn, ro, rl):
            ro0 = ro if ro else "0u"
            return (
                f"        const u32 sd{r}_  = uni_u32_(is_soa ? (3328u + ({rl}) * 2u)  : (({ro0}) + 208u));\n"
                f"        const u32 ss{r}_  = uni_u32_(is_soa ? (3072u + ({rl}) * 16u) : (({ro0}) + 192u));\n"
                f"        const u32 sql{r}_ = uni_u32_(is_soa ? (({rl}) * 128u)        : ({ro0}));\n"
                f"        const u32 sqh{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 64u) : (({ro0}) + 128u));"
            )
        soff_decls = "\n".join(_q6_r_soffs(r, *item) for r, item in enumerate(rsrcs))
        if not burst:
            q6_decls = " ".join(f"u16 d{r}; i8 sl{r}, sh{r}; u32x2 ql{r}, qh{r};" for r in range(nrows))
            def _q6_ld_arm_orig(fn):
                return "\n".join(
                    f"                d{r} = {fn}_so_b16_({item[0]}, o_c, sd{r}_); sl{r} = (i8){fn}_so_b8_({item[0]}, o_c + s_lo_o, ss{r}_); sh{r} = (i8){fn}_so_b8_({item[0]}, o_c + s_lo_o + 4u, ss{r}_); ql{r} = {fn}_so_b64_({item[0]}, o_c + ql_o, sql{r}_); qh{r} = {fn}_so_b64_({item[0]}, o_c + qh_o, sqh{r}_);"
                    for r, item in enumerate(rsrcs))
            lds = (
                f"            {q6_decls}\n"
                f"            if (__builtin_expect(use_dlc, 1)) {{\n"
                f"{_q6_ld_arm_orig('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q6_ld_arm_orig('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sl{r}, sh{r}, ql{r}, qh{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 s_lo_o = h * 8u + seg_lo * 2u + (l0 >> 4);
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
        const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SL_, SH_, QL_, QH_) do {{ \\
                float slo_ = dot4_u8_f32x4_(((QL_)[0] & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_lo) & 0x03030303u) << 4), b0_) \\
                           + dot4_u8_f32x4_(((QL_)[1] & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_lo) & 0x03030303u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_((((QL_)[0] >> 4) & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_hi) & 0x03030303u) << 4), b2_) \\
                           + dot4_u8_f32x4_((((QL_)[1] >> 4) & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_hi) & 0x03030303u) << 4), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)(SL_) * (slo_ - blo32_) + (float)(SH_) * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            o_c += step_o;
        }}"""
        q6_decls = " ".join(f"u16 d{r}; u32x2 sc{r}, ql{r}, qh{r};" for r in range(nrows))
        def _q6_ld_arm(fn):
            return "\n".join(
                f"                d{r} = {fn}_so_b16_({item[0]}, o_c, sd{r}_); sc{r} = {fn}_so_b64_({item[0]}, o_c + sc_o, ss{r}_); ql{r} = {fn}_so_b64_({item[0]}, o_c + ql_o, sql{r}_); qh{r} = {fn}_so_b64_({item[0]}, o_c + qh_o, sqh{r}_);"
                for r, item in enumerate(rsrcs))
        lds = (
            f"            {q6_decls}\n"
            f"            if (__builtin_expect(use_dlc, 1)) {{\n"
            f"{_q6_ld_arm('moe_ld_dec_slc')}\n"
            f"            }} else {{\n"
            f"{_q6_ld_arm('moe_ld_c')}\n"
            f"            }}"
        )
        rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sc{r}, ql{r}, qh{r});" for r in range(nrows))
        return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 sc_o = h * 8u, sc_sh = (p * 2u + (l0 >> 4)) * 8u;
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
        const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
{lds}
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SC_, QL_, QH_) do {{ \\
                i8 sl_ = (i8)((SC_)[0] >> sc_sh), sh_ = (i8)((SC_)[1] >> sc_sh); \\
                float slo_ = dot4_u8_f32x4_(((QL_)[0] & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_lo) & 0x03030303u) << 4), b0_) \\
                           + dot4_u8_f32x4_(((QL_)[1] & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_lo) & 0x03030303u) << 4), b1_); \\
                float shi_ = dot4_u8_f32x4_((((QL_)[0] >> 4) & 0x0f0f0f0fu) | ((((QH_)[0] >> qh_sh_hi) & 0x03030303u) << 4), b2_) \\
                           + dot4_u8_f32x4_((((QL_)[1] >> 4) & 0x0f0f0f0fu) | ((((QH_)[1] >> qh_sh_hi) & 0x03030303u) << 4), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)sl_ * (slo_ - blo32_) + (float)sh_ * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            o_c += step_o;
        }}"""

    # =========================================================================
    # 1A. DECODE M=1 STANDALONE MUL_MAT_ID (4 rows/wave, optional scale_as!)
    # =========================================================================
    mv1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    # k_moe_mv1_* unified into k_moe_down_wsum_m1_* (probs == nullptr -> direct per-slot store, 0 extra K-loop ops)

    def _m4_q56_row_dot4(tname, rsrc_nm, ro_e, rl_e):
        if tname == "q5_k":
            return f"""            {{
                const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
                const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
                const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
                const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
                const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
                const u32 sh_  = uni_u32_(is_soa ? (2560u + ({rl_e}) * 16u) : ({ro_e}));
                const u32 shm_ = uni_u32_(is_soa ? (2048u + ({rl_e}) * 32u) : (({ro_e}) + 16u));
                const u32 sq_  = uni_u32_(is_soa ? (({rl_e}) * 128u)        : (({ro_e}) + 48u));
                u32 o_c = sb * blk_stride;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                    u32x4 h_; u32x2 hm_, q_;
                    if (__builtin_expect(use_dlc, 1)) {{
                        h_  = moe_ld_dec_slc_so_b128_({rsrc_nm}, o_c, sh_);
                        hm_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + hm_o, shm_);
                        q_  = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + q_o, sq_);
                    }} else {{
                        h_  = moe_ld_c_so_b128_({rsrc_nm}, o_c, sh_);
                        hm_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + hm_o, shm_);
                        q_  = moe_ld_c_so_b64_({rsrc_nm}, o_c + q_o, sq_);
                    }}
                    u32 sc0_, sc1_, m0_, m1_;
                    if (is_soa) {{
                        u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                        u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                        u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                        u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                        sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                    }} else {{
                        moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                    }}
                    float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16));
                    u32 ql0_ = (q_[0] & 0x0f0f0f0fu) | (((hm_[0] >> hb_lo) & 0x01010101u) << 4);
                    u32 ql1_ = (q_[1] & 0x0f0f0f0fu) | (((hm_[1] >> hb_lo) & 0x01010101u) << 4);
                    u32 qh0_ = ((q_[0] >> 4) & 0x0f0f0f0fu) | (((hm_[0] >> hb_hi) & 0x01010101u) << 4);
                    u32 qh1_ = ((q_[1] >> 4) & 0x0f0f0f0fu) | (((hm_[1] >> hb_hi) & 0x01010101u) << 4);
                    float dsc0_ = d_ * (float)sc0_, dsc1_ = d_ * (float)sc1_, dm0_ = dm_ * (float)m0_, dm1_ = dm_ * (float)m1_;
                    u32 kb_ = i_c * 256u + b_off;
                    #define MOE_Q5K_T_(ACC_, BP_) do {{ \\
                        moe_cf32p_t p_ = (BP_) + kb_; \\
                        f32x4 b0_ = *(moe_cf32x4p_t)(p_ + 0u),  b1_ = *(moe_cf32x4p_t)(p_ + 4u); \\
                        f32x4 b2_ = *(moe_cf32x4p_t)(p_ + 32u), b3_ = *(moe_cf32x4p_t)(p_ + 36u); \\
                        float blo_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])); \\
                        float bhi_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])); \\
                        float slo_ = dot4_u8_f32x4_(ql0_, b0_) + dot4_u8_f32x4_(ql1_, b1_); \\
                        float shi_ = dot4_u8_f32x4_(qh0_, b2_) + dot4_u8_f32x4_(qh1_, b3_); \\
                        (ACC_) += (dsc0_ * slo_ + dsc1_ * shi_) - (dm0_ * blo_ + dm1_ * bhi_); \\
                    }} while (0)
                    MOE_Q5K_T_(d0, (moe_cf32p_t)lds_bp[0]);
                    if (cnt > 1u) MOE_Q5K_T_(d1, (moe_cf32p_t)lds_bp[1]);
                    if (cnt > 2u) MOE_Q5K_T_(d2, (moe_cf32p_t)lds_bp[2]);
                    if (cnt > 3u) MOE_Q5K_T_(d3, (moe_cf32p_t)lds_bp[3]);
                    #undef MOE_Q5K_T_
                    o_c += step_o;
                }}
            }}"""
        return f"""            {{
                const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
                const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
                const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
                const u32 sc_o = h * 8u, sc_sh = (p * 2u + (l0 >> 4)) * 8u;
                const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
                const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
                const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
                const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
                const u32 sd_  = uni_u32_(is_soa ? (3328u + ({rl_e}) * 2u)  : (({ro_e}) + 208u));
                const u32 ss_  = uni_u32_(is_soa ? (3072u + ({rl_e}) * 16u) : (({ro_e}) + 192u));
                const u32 sql_ = uni_u32_(is_soa ? (({rl_e}) * 128u)        : ({ro_e}));
                const u32 sqh_ = uni_u32_(is_soa ? (2048u + ({rl_e}) * 64u) : (({ro_e}) + 128u));
                u32 o_c = sb * blk_stride;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                    u16 dd_; u32x2 sc_, ql_, qh_;
                    if (__builtin_expect(use_dlc, 1)) {{
                        dd_ = moe_ld_dec_slc_so_b16_({rsrc_nm}, o_c, sd_);
                        sc_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + sc_o, ss_);
                        ql_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + ql_o, sql_);
                        qh_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + qh_o, sqh_);
                    }} else {{
                        dd_ = moe_ld_c_so_b16_({rsrc_nm}, o_c, sd_);
                        sc_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + sc_o, ss_);
                        ql_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + ql_o, sql_);
                        qh_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + qh_o, sqh_);
                    }}
                    float d_ = fp16_to_f32(dd_);
                    float dsl_ = d_ * (float)(i8)(sc_[0] >> sc_sh), dsh_ = d_ * (float)(i8)(sc_[1] >> sc_sh);
                    u32 ql0_ = (ql_[0] & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_lo) & 0x03030303u) << 4);
                    u32 ql1_ = (ql_[1] & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_lo) & 0x03030303u) << 4);
                    u32 qh0_ = ((ql_[0] >> 4) & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_hi) & 0x03030303u) << 4);
                    u32 qh1_ = ((ql_[1] >> 4) & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_hi) & 0x03030303u) << 4);
                    u32 kb_ = i_c * 256u + b_off;
                    #define MOE_Q6K_T_(ACC_, BP_) do {{ \\
                        moe_cf32p_t p_ = (BP_) + kb_; \\
                        f32x4 b0_ = *(moe_cf32x4p_t)(p_ + 0u),  b1_ = *(moe_cf32x4p_t)(p_ + 4u); \\
                        f32x4 b2_ = *(moe_cf32x4p_t)(p_ + 64u), b3_ = *(moe_cf32x4p_t)(p_ + 68u); \\
                        float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]))); \\
                        float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]))); \\
                        float slo_ = dot4_u8_f32x4_(ql0_, b0_) + dot4_u8_f32x4_(ql1_, b1_); \\
                        float shi_ = dot4_u8_f32x4_(qh0_, b2_) + dot4_u8_f32x4_(qh1_, b3_); \\
                        (ACC_) += dsl_ * (slo_ - blo32_) + dsh_ * (shi_ - bhi32_); \\
                    }} while (0)
                    MOE_Q6K_T_(d0, (moe_cf32p_t)lds_bp[0]);
                    if (cnt > 1u) MOE_Q6K_T_(d1, (moe_cf32p_t)lds_bp[1]);
                    if (cnt > 2u) MOE_Q6K_T_(d2, (moe_cf32p_t)lds_bp[2]);
                    if (cnt > 3u) MOE_Q6K_T_(d3, (moe_cf32p_t)lds_bp[3]);
                    #undef MOE_Q6K_T_
                    o_c += step_o;
                }}
            }}"""

    # =========================================================================
    # 1B. DECODE M=1 FUSED MoE GATE + UP + (BIAS) + ALL-7 GLU (4 wt rows/wave!)
    # =========================================================================
    glu_m1_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u64 ids_nb0", "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u64 bg_nb1", "u64 bu_nb1",
    ]
    for tname in MOE_GLU_EXT:
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname in ("q5_k", "q6_k"):
                glu_m4_branch = f"""    if (uni_u32_(kfd_slc & 4u) != 0u) {{
        __attribute__((address_space(3), aligned(8))) static u64 lds_bp[4];
        moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
        const u32 task_id = uni_u32_(WG_Y());
        if (task_id >= uni_u32_(tasks_buf[0])) return;
        const u32 tbase  = 4u + task_id * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        if (LID_X() < cnt) {{
            u32 pt = tasks_buf[tbase + 2u + LID_X()];
            lds_bp[LID_X()] = (u64)(b + (u64)((b_ne1 == 1u) ? 0u : ((pt & 0xffffu) % b_ne1)) * b_nb1 + (u64)(pt >> 16) * ids_nb0);
        }}
        BARRIER();
        if (ni0 >= n) return;
        const u32 ni1 = ni0 + 1u;
        const bool has1 = (ni1 < n);
        if (expert < 0) {{
            if (lane == 0u) {{
                float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
                for (u32 ti = 0u; ti < cnt; ++ti) {{
                    u32 pt = tasks_buf[tbase + 2u + ti];
                    u64 coff = (u64)(pt & 0xffffu) * c_nb1 + (u64)(pt >> 16) * c_nb0;
                    *(moe_f32p_t)(c + (u64)ni0 * 4u + coff) = zv;
                    if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + coff) = zv;
                }}
            }}
            return;
        }}
        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rbytes = {rbytes_expr(tname)};
        const u32 rl0 = uni_u32_(ni0 & 15u);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        #pragma clang loop unroll(disable)
        for (u32 rr = 0u; rr < 2u; ++rr) {{
            if (rr == 1u && !has1) break;
            const u32 ni_r = ni0 + rr;
            const u32 rl_r = rl0 + rr;
            float g0, g1, g2, g3, u0, u1, u2, u3;
            {{
                const u32 gro_r = (rr == 0u) ? 0u : (u32)ag_nb1;
                const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 16u) : (rbytes + (has1 ? (u32)ag_nb1 : 0u)));
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
{_m4_q56_row_dot4(tname, "rg", "gro_r", "rl_r")}
                moe_warp_sum4_dpp_(&g0, &g1, &g2, &g3, d0, d1, d2, d3);
            }}
            {{
                const u32 uro_r = (rr == 0u) ? 0u : (u32)au_nb1;
                const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 16u) : (rbytes + (has1 ? (u32)au_nb1 : 0u)));
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
{_m4_q56_row_dot4(tname, "ru", "uro_r", "rl_r")}
                moe_warp_sum4_dpp_(&u0, &u1, &u2, &u3, d0, d1, d2, d3);
            }}
            if (lane == 0u) {{
                float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni_r * 4u) : 0.0f;
                float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni_r * 4u) : 0.0f;
                u32 pt0 = tasks_buf[tbase + 2u];
                *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt0 & 0xffffu) * c_nb1 + (u64)(pt0 >> 16) * c_nb0) = glu_eval_(g0 + bg_v, u0 + bu_v, glu_op, alpha, limit);
                if (cnt > 1u) {{ u32 pt1 = tasks_buf[tbase + 3u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt1 & 0xffffu) * c_nb1 + (u64)(pt1 >> 16) * c_nb0) = glu_eval_(g1 + bg_v, u1 + bu_v, glu_op, alpha, limit); }}
                if (cnt > 2u) {{ u32 pt2 = tasks_buf[tbase + 4u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt2 & 0xffffu) * c_nb1 + (u64)(pt2 >> 16) * c_nb0) = glu_eval_(g2 + bg_v, u2 + bu_v, glu_op, alpha, limit); }}
                if (cnt > 3u) {{ u32 pt3 = tasks_buf[tbase + 5u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt3 & 0xffffu) * c_nb1 + (u64)(pt3 >> 16) * c_nb0) = glu_eval_(g3 + bg_v, u3 + bu_v, glu_op, alpha, limit); }}
            }}
        }}
        return;
    }}
"""
                glu_m1_setup = f"""        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rbytes = {rbytes_expr(tname)};
        const u32 rl0 = uni_u32_(ni0 & 15u);
        const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 g_roff1 = uni_u32_(has1 ? (u32)ag_nb1 : 0u);
        const u32 u_roff1 = uni_u32_(has1 ? (u32)au_nb1 : 0u);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 16u) : (rbytes + g_roff1));
        const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 16u) : (rbytes + u_roff1));
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{_m1_inner(tname, ld, [("rg", "", "rl0"), ("rg", "g_roff1", "rl1"), ("ru", "", "rl0"), ("ru", "u_roff1", "rl1")])}"""
            else:
                glu_m4_branch = ""
                glu_m1_setup = f"""        const u32 rbytes = {rbytes_expr(tname)};
        moe_cptr_t g0p = ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t u0p = au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(g0p, rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(has1 ? (g0p + ag_nb1) : g0p, rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(u0p, rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(has1 ? (u0p + au_nb1) : u0p, rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{_m1_inner(tname, ld)}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
{glu_m4_branch}    const u32 slot = uni_u32_(WG_Y());
    if (ni0 >= n || slot >= n_slots) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
{glu_m1_setup}
    }}
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m1_{tname}", glu_m1_params + ["u32 kfd_slc"], body, occ_64))

    # Universal rare-quant M=1 GLU (replaces 13 rare glu_m1_* + 13 rare glu_m4_* = -25 kernels; uniform-SGPR u32 qtype)
    rare_glu_m1_body = """    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    const u32 slot = uni_u32_(WG_Y());
    if (ni0 >= n || slot >= n_slots) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {
        u32 BLK, BLKB, BSH;
        flash_type_info_(qtype, &BLK, &BLKB, &BSH);
        const u32 nblocks = (k + BLK - 1u) / BLK;
        const u8 * g0p = ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2;
        const u8 * g1p = has1 ? (g0p + ag_nb1) : g0p;
        const u8 * u0p = au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2;
        const u8 * u1p = has1 ? (u0p + au_nb1) : u0p;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
        #pragma clang loop unroll(disable)
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u32 kbase = bi * BLK;
            const u64 boff = (u64)bi * BLKB;
            const u8 * gb0 = g0p + boff, * gb1 = g1p + boff;
            const u8 * ub0 = u0p + boff, * ub1 = u1p + boff;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < BLK; e += 32u) {
                const u32 j = e + lane;
                const u32 kk = kbase + j;
                if (kk < k) {
                    const float bv = bf[kk];
                    acc0 += flash_dq_type_(qtype, gb0, j) * bv;
                    if (has1) acc1 += flash_dq_type_(qtype, gb1, j) * bv;
                    acc2 += flash_dq_type_(qtype, ub0, j) * bv;
                    if (has1) acc3 += flash_dq_type_(qtype, ub1, j) * bv;
                }
            }
        }
    }
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {
            if (bg) {
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }
            if (bu) {
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        } else {
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }
    }
"""
    out.append(emit_kernel("k_moe_glu_m1_rare",
                           ["const u8 * ag", "const u8 * au"] + glu_m1_params[2:] + ["u32 kfd_slc", "u32 qtype"],
                           rare_glu_m1_body, occ_64))

    # =========================================================================
    # 1C. DECODE M=1 FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM (4 rows/wave!)
    # =========================================================================
    dn_m1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cf32p_t probs", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    for tname in MOE_DN_EXT:
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname in ("q5_k", "q6_k"):
                dn_m4_branch = f"""    if (uni_u32_(kfd_slc & 4u) != 0u) {{
        __attribute__((address_space(3), aligned(8))) static u64 lds_bp[4];
        __attribute__((address_space(3), aligned(4))) static u32 lds_lt[4];
        __attribute__((address_space(3), aligned(4))) static float lds_pr[4];
        const u32 rbytes = {rbytes_expr(tname)};
        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rl0 = uni_u32_(r0 & 15u);
        const u32 r_base = is_soa ? (r0 & ~15u) : r0;
        const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 16u) : (rbytes + 3u * (u32)a_nb1));
        moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
        const u32 m = n_slots;
        const u32 p_stride_f32 = uni_u32_(kfd_slc >> 16);
        const u32 n_valid = uni_u32_(tasks_buf[1]);
        const u32 tb_ = uni_u32_(WG_Y() * 4u);
        float tot0_0 = 0.0f, tot0_1 = 0.0f, tot0_2 = 0.0f, tot0_3 = 0.0f;
        float tot1_0 = 0.0f, tot1_1 = 0.0f, tot1_2 = 0.0f, tot1_3 = 0.0f;
        float tot2_0 = 0.0f, tot2_1 = 0.0f, tot2_2 = 0.0f, tot2_3 = 0.0f;
        float tot3_0 = 0.0f, tot3_1 = 0.0f, tot3_2 = 0.0f, tot3_3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 u = 0u; u < n_valid; ++u) {{
            const u32 tbase  = 4u + u * 6u;
            const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
            const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
            if (m > 4u) {{
                bool any_in = ((uni_u32_(tasks_buf[tbase + 2u]) >> 16) - tb_) < 4u;
                if (!any_in && cnt > 1u) any_in = ((uni_u32_(tasks_buf[tbase + 3u]) >> 16) - tb_) < 4u;
                if (!any_in && cnt > 2u) any_in = ((uni_u32_(tasks_buf[tbase + 4u]) >> 16) - tb_) < 4u;
                if (!any_in && cnt > 3u) any_in = ((uni_u32_(tasks_buf[tbase + 5u]) >> 16) - tb_) < 4u;
                if (!any_in) continue;
            }}
            if (LID_X() < 4u) {{
                if (LID_X() < cnt) {{
                    u32 pt = tasks_buf[tbase + 2u + LID_X()];
                    u32 sl_ = pt & 0xffffu, tk_ = pt >> 16;
                    lds_bp[LID_X()] = (u64)(b + (u64)((b_ne1 == 1u) ? 0u : (sl_ % b_ne1)) * b_nb1 + (u64)tk_ * ids_nb0);
                    lds_lt[LID_X()] = tk_ - tb_;
                    lds_pr[LID_X()] = probs[(u64)tk_ * p_stride_f32 + sl_];
                }} else {{
                    lds_lt[LID_X()] = 99u;
                    lds_pr[LID_X()] = 0.0f;
                }}
            }}
            BARRIER();
            if (r0 < n) {{
                const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_(as + (u64)r_base * a_nb1 + (u64)(u32)expert * a_nb2, rbytes_all);
                #pragma clang loop unroll(disable)
                for (u32 rr = 0u; rr < 4u; ++rr) {{
                    if (r0 + rr >= n) break;
                    const u32 rl_r = rl0 + rr;
                    const u32 ro_r = rr * (u32)a_nb1;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
{_m4_q56_row_dot4(tname, "ra", "ro_r", "rl_r")}
                    if (scale_as && sa_mode != 0u) {{
                        float sv_ = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + rr, sa_nb0, sa_nb1);
                        d0 *= sv_; d1 *= sv_; d2 *= sv_; d3 *= sv_;
                    }}
                    if (bd && lane == 0u) {{
                        float bv_ = *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + rr) * 4u);
                        d0 += bv_; d1 += bv_; d2 += bv_; d3 += bv_;
                    }}
                    float pr0 = lds_pr[0], pr1 = lds_pr[1], pr2 = lds_pr[2], pr3 = lds_pr[3];
                    u32 lt0_ = lds_lt[0], lt1_ = lds_lt[1], lt2_ = lds_lt[2], lt3_ = lds_lt[3];
                    float a0 = ((lt0_ == 0u) ? pr0 * d0 : 0.0f) + ((lt1_ == 0u) ? pr1 * d1 : 0.0f) + ((lt2_ == 0u) ? pr2 * d2 : 0.0f) + ((lt3_ == 0u) ? pr3 * d3 : 0.0f);
                    float a1 = ((lt0_ == 1u) ? pr0 * d0 : 0.0f) + ((lt1_ == 1u) ? pr1 * d1 : 0.0f) + ((lt2_ == 1u) ? pr2 * d2 : 0.0f) + ((lt3_ == 1u) ? pr3 * d3 : 0.0f);
                    float a2 = ((lt0_ == 2u) ? pr0 * d0 : 0.0f) + ((lt1_ == 2u) ? pr1 * d1 : 0.0f) + ((lt2_ == 2u) ? pr2 * d2 : 0.0f) + ((lt3_ == 2u) ? pr3 * d3 : 0.0f);
                    float a3 = ((lt0_ == 3u) ? pr0 * d0 : 0.0f) + ((lt1_ == 3u) ? pr1 * d1 : 0.0f) + ((lt2_ == 3u) ? pr2 * d2 : 0.0f) + ((lt3_ == 3u) ? pr3 * d3 : 0.0f);
                    if (rr == 0u) {{ tot0_0 += a0; tot0_1 += a1; tot0_2 += a2; tot0_3 += a3; }}
                    else if (rr == 1u) {{ tot1_0 += a0; tot1_1 += a1; tot1_2 += a2; tot1_3 += a3; }}
                    else if (rr == 2u) {{ tot2_0 += a0; tot2_1 += a1; tot2_2 += a2; tot2_3 += a3; }}
                    else {{ tot3_0 += a0; tot3_1 += a1; tot3_2 += a2; tot3_3 += a3; }}
                }}
            }}
            BARRIER();
        }}
        if (r0 >= n) return;
        const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
        moe_warp_sum4_dpp_(&tot0_0, &tot0_1, &tot0_2, &tot0_3, tot0_0, tot0_1, tot0_2, tot0_3);
        moe_warp_sum4_dpp_(&tot1_0, &tot1_1, &tot1_2, &tot1_3, tot1_0, tot1_1, tot1_2, tot1_3);
        moe_warp_sum4_dpp_(&tot2_0, &tot2_1, &tot2_2, &tot2_3, tot2_0, tot2_1, tot2_2, tot2_3);
        moe_warp_sum4_dpp_(&tot3_0, &tot3_1, &tot3_2, &tot3_3, tot3_0, tot3_1, tot3_2, tot3_3);
        if (lane == 0u) {{
            if (tb_ + 0u < m) {{
                *(moe_f32p_t)(c + (u64)(tb_ + 0u) * c_nb0 + (u64)(r0 + 0u) * 4u) = tot0_0;
                if (has1) *(moe_f32p_t)(c + (u64)(tb_ + 0u) * c_nb0 + (u64)(r0 + 1u) * 4u) = tot1_0;
                if (has2) *(moe_f32p_t)(c + (u64)(tb_ + 0u) * c_nb0 + (u64)(r0 + 2u) * 4u) = tot2_0;
                if (has3) *(moe_f32p_t)(c + (u64)(tb_ + 0u) * c_nb0 + (u64)(r0 + 3u) * 4u) = tot3_0;
            }}
            if (tb_ + 1u < m) {{
                *(moe_f32p_t)(c + (u64)(tb_ + 1u) * c_nb0 + (u64)(r0 + 0u) * 4u) = tot0_1;
                if (has1) *(moe_f32p_t)(c + (u64)(tb_ + 1u) * c_nb0 + (u64)(r0 + 1u) * 4u) = tot1_1;
                if (has2) *(moe_f32p_t)(c + (u64)(tb_ + 1u) * c_nb0 + (u64)(r0 + 2u) * 4u) = tot2_1;
                if (has3) *(moe_f32p_t)(c + (u64)(tb_ + 1u) * c_nb0 + (u64)(r0 + 3u) * 4u) = tot3_1;
            }}
            if (tb_ + 2u < m) {{
                *(moe_f32p_t)(c + (u64)(tb_ + 2u) * c_nb0 + (u64)(r0 + 0u) * 4u) = tot0_2;
                if (has1) *(moe_f32p_t)(c + (u64)(tb_ + 2u) * c_nb0 + (u64)(r0 + 1u) * 4u) = tot1_2;
                if (has2) *(moe_f32p_t)(c + (u64)(tb_ + 2u) * c_nb0 + (u64)(r0 + 2u) * 4u) = tot2_2;
                if (has3) *(moe_f32p_t)(c + (u64)(tb_ + 2u) * c_nb0 + (u64)(r0 + 3u) * 4u) = tot3_2;
            }}
            if (tb_ + 3u < m) {{
                *(moe_f32p_t)(c + (u64)(tb_ + 3u) * c_nb0 + (u64)(r0 + 0u) * 4u) = tot0_3;
                if (has1) *(moe_f32p_t)(c + (u64)(tb_ + 3u) * c_nb0 + (u64)(r0 + 1u) * 4u) = tot1_3;
                if (has2) *(moe_f32p_t)(c + (u64)(tb_ + 3u) * c_nb0 + (u64)(r0 + 2u) * 4u) = tot2_3;
                if (has3) *(moe_f32p_t)(c + (u64)(tb_ + 3u) * c_nb0 + (u64)(r0 + 3u) * 4u) = tot3_3;
            }}
        }}
        return;
    }}
"""
                dn_m1_pre = """    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 rl2 = uni_u32_(has2 ? (rl0 + 2u) : rl0);
    const u32 rl3 = uni_u32_(has3 ? (rl0 + 3u) : rl0);
    const u32 r_base = is_soa ? (r0 & ~15u) : r0;
    const u32 roff1 = uni_u32_(has1 ? (u32)a_nb1 : 0u);
    const u32 roff2 = uni_u32_(has2 ? (u32)(a_nb1 * 2u) : 0u);
    const u32 roff3 = uni_u32_(has3 ? (u32)(a_nb1 * 3u) : 0u);
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 16u) : (rbytes + (has3 ? roff3 : (has2 ? roff2 : roff1))));"""
                dn_m1_loop_body = f"""        const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_(a0, rbytes_all);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_m1_inner(tname, ld, [("ra", "", "rl0"), ("ra", "roff1", "rl1"), ("ra", "roff2", "rl2"), ("ra", "roff3", "rl3")], burst=True)}"""
            else:
                dn_m4_branch = ""
                dn_m1_pre = "    const u32 r_base = r0;"
                dn_m1_loop_body = f"""        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(a0, rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(has1 ? (a0 + a_nb1)      : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u) : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u) : a0, rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_m1_inner(tname, ld)}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
{dn_m4_branch}    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
    const u32 rbytes = {rbytes_expr(tname)};
{dn_m1_pre}
    moe_cptr_t a_row0 = as + (u64)r_base * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        moe_cptr_t a0 = a_row0 + (u64)(u32)expert * a_nb2;
{dn_m1_loop_body}
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {{
            if (sa_mode <= 2u) {{
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            }} else {{
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }}
        }}
        tot0 += ps0 * acc0; tot1 += ps1 * acc1; tot2 += ps2 * acc2; tot3 += ps3 * acc3;
        if (bd && lane == 0u) {{
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }}
    }}
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {{
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }}
"""
            out.append(emit_kernel(f"k_moe_down_wsum_m1_{tname}", dn_m1_params + ["u32 kfd_slc"], body, occ_64))

    # Universal rare-quant M=1 DOWN+WSUM (replaces 13 rare down_wsum_m1_* + 13 rare down_wsum_m4_* = -25 kernels; uniform-SGPR u32 qtype)
    rare_dn_m1_body = """    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 nblocks = (k + BLK - 1u) / BLK;
    const u8 * a_row0 = as + (u64)r0 * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        const u8 * a0 = a_row0 + (u64)(u32)expert * a_nb2;
        const u8 * a1 = has1 ? (a0 + a_nb1) : a0;
        const u8 * a2 = has2 ? (a0 + a_nb1 * 2u) : a0;
        const u8 * a3 = has3 ? (a0 + a_nb1 * 3u) : a0;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u32 kbase = bi * BLK;
            const u64 boff = (u64)bi * BLKB;
            const u8 * p0 = a0 + boff, * p1 = a1 + boff, * p2 = a2 + boff, * p3 = a3 + boff;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < BLK; e += 32u) {
                const u32 j = e + lane;
                const u32 kk = kbase + j;
                if (kk < k) {
                    const float bv = bf[kk];
                    acc0 += flash_dq_type_(qtype, p0, j) * bv;
                    if (has1) acc1 += flash_dq_type_(qtype, p1, j) * bv;
                    if (has2) acc2 += flash_dq_type_(qtype, p2, j) * bv;
                    if (has3) acc3 += flash_dq_type_(qtype, p3, j) * bv;
                }
            }
        }
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {
            if (sa_mode <= 2u) {
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            } else {
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }
        }
        tot0 += ps0 * acc0; tot1 += ps1 * acc1; tot2 += ps2 * acc2; tot3 += ps3 * acc3;
        if (bd && lane == 0u) {
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }
    }
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }
"""
    out.append(emit_kernel("k_moe_down_wsum_m1_rare",
                           ["const u8 * as"] + dn_m1_params[1:] + ["u32 kfd_slc", "u32 qtype"],
                           rare_dn_m1_body, occ_64))

    # =========================================================================
    # SECTION 2: SMALL-BATCH M=2..8 EXPERT-DEDUPLICATED KERNELS (0 SGPR SPILLS, LOW VGPRs!)
    # =========================================================================
    def _moe_dlc_grp(arm_fn, ind="            "):
        return (
            f"{ind}if (__builtin_expect(use_dlc, 1)) {{\n"
            f"{arm_fn('moe_ld_dec_slc')}\n"
            f"{ind}}} else {{\n"
            f"{arm_fn('moe_ld_c')}\n"
            f"{ind}}}"
        )

    def _q40_m1_soa_inner(rsrc_list):
        """SoA-aware M=1 / cnt==1 q4_0 inner loop for Section 2B/2C (4 logical rows, single K-loop)."""
        def _ld_call(fn, kind, rn, vo, ro):
            return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"
        def _arm(fn):
            hs = [f"d{r}_c = {_ld_call(fn, 'b16', rn, 'o_d', dro)};" for r, (rn, dro, qro) in enumerate(rsrc_list)]
            qs = [f"q{r}_c = {_ld_call(fn, 'b64', rn, 'qo_c', qro)};" for r, (rn, dro, qro) in enumerate(rsrc_list)]
            return "                " + " ".join(hs) + "\n                " + " ".join(qs)
        lds = (
            "            u16 d0_c, d1_c, d2_c, d3_c; u32x2 q0_c, q1_c, q2_c, q3_c;\n"
            "            u32 qo_c = o_d + q_delta;\n"
            + _moe_dlc_grp(_arm, "            ")
        )
        return f"""
        const u32 nblocks = k >> 5, bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        u32 o_d = is_soa ? ((bi_l >> 1) * 144u + 128u + sub * 2u) : (bi_l * 18u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 144u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 1152u : 288u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);
{lds}
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = 8.0f * (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                                + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
            #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                         + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
            }} while (0)
            MOE_ONE_(acc0, d0_c, q0_c); MOE_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            MOE_ONE_(acc2, d2_c, q2_c); MOE_ONE_(acc3, d3_c, q3_c);
            #undef MOE_ONE_
            o_d += step_o;
        }}"""

    def _blk32_m4_clean_loop(tname, ld, nrows, acc_fn, rsrc_list):
        """Dequant-ONCE f16x2 + v_dot2_f32_f16 + hardware soffset + grouped kfd_slc (<=115 VGPRs, 0 spills!)."""
        _, bby = BLK_INFO[tname]
        is_q40_soa = (tname == "q4_0")
        def _ld_call(fn, kind, rn, vo, ro):
            return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"
        decls = []
        for r in range(nrows):
            if tname in ("q4_0", "iq4_nl"): decls.append(f"u16 d{r}_c;")
            elif tname == "q4_1": decls.append(f"u32 dm{r}_c;")
            elif tname == "q5_0": decls.append(f"u16 d{r}_c; u32 h{r}_c;")
            else: decls.append(f"u32x2 h{r}_c;")
        decls.append(" ".join(f"u32x2 q{r}_c;" for r in range(nrows)))
        vo_d_nm = "o_d" if is_q40_soa else "o_c"
        qo_expr = "o_d + q_delta" if is_q40_soa else "o_c + q_add"
        decl_str = "                " + " ".join(decls) + f"\n                u32 qo_c = {qo_expr};\n"
        def _arm(fn):
            hs = []
            qs = []
            for r, item in enumerate(rsrc_list):
                if len(item) == 3:
                    rn, dro, qro = item
                else:
                    rn, dro = item
                    qro = dro
                if tname in ("q4_0", "iq4_nl"): hs.append(f"d{r}_c = {_ld_call(fn, 'b16', rn, vo_d_nm, dro)};")
                elif tname == "q4_1": hs.append(f"dm{r}_c = {_ld_call(fn, 'b32', rn, vo_d_nm, dro)};")
                elif tname == "q5_0": hs.append(f"d{r}_c = {_ld_call(fn, 'b16', rn, vo_d_nm, dro)}; h{r}_c = {_ld_call(fn, 'b32', rn, f'{vo_d_nm} + 2u', dro)};")
                else: hs.append(f"h{r}_c = {_ld_call(fn, 'b64', rn, vo_d_nm, dro)};")
                qs.append(f"q{r}_c = {_ld_call(fn, 'b64', rn, 'qo_c', qro)};")
            return "                    " + " ".join(hs) + "\n                    " + " ".join(qs)
        lds = decl_str + _moe_dlc_grp(_arm, "                ")

        sc_lines = []
        for r in range(nrows):
            if tname in ("q4_0", "iq4_nl"):
                sc_lines.append(f"                float df{r}_ = fp16_to_f32(d{r}_c);")
            elif tname == "q4_1":
                sc_lines.append(f"                float df{r}_ = fp16_to_f32((u16)dm{r}_c), mf{r}_ = fp16_to_f32((u16)(dm{r}_c >> 16));")
            elif tname == "q5_0":
                sc_lines.append(f"                float df{r}_ = fp16_to_f32(d{r}_c); u32 hl{r}_ = h{r}_c >> qh_lo, hh{r}_ = h{r}_c >> qh_hi;")
            else:
                sc_lines.append(f"                float df{r}_ = fp16_to_f32((u16)h{r}_c[0]), mf{r}_ = fp16_to_f32((u16)(h{r}_c[0] >> 16)); u32 hl{r}_ = h{r}_c[1] >> qh_lo, hh{r}_ = h{r}_c[1] >> qh_hi;")
        pre_sc = "\n".join(sc_lines)

        nb_map = {"q4_0": "-1032.0f", "q4_1": "-1024.0f", "q5_0": "-1040.0f", "q5_1": "-1024.0f", "iq4_nl": "-1152.0f"}
        need_bsum = tname in ("q4_1", "q5_1")
        nb_val = nb_map[tname]

        def _u8_expr(r, ci):
            wi = ci >> 1
            is_hi = ci & 1
            q_ex = f"((q{r}_c[{wi}] >> 4) & 0x0f0f0f0fu)" if is_hi else f"(q{r}_c[{wi}] & 0x0f0f0f0fu)"
            if tname in ("q4_0", "q4_1"):
                return q_ex
            if tname in ("q5_0", "q5_1"):
                hvar = f"hh{r}_" if is_hi else f"hl{r}_"
                hsh = f"({hvar} >> 4)" if wi else hvar
                return f"({q_ex} | moe_q5_hb4_({hsh}))"
            return f"moe_iq4nl_u8x4_({q_ex})"

        ch_offs = (0, 16, 4, 20)
        def _chunk_body(ci, b_already_loaded=False):
            bo = ch_offs[ci]
            b_ld = "" if b_already_loaded else f"""                    f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb + {bo}u), b1_ = *(moe_cf32x4p_t)(bp1 + kb + {bo}u);
                    f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb + {bo}u), b3_ = *(moe_cf32x4p_t)(bp3 + kb + {bo}u);"""
            bs_add = """                    bsum0_ += (b0_[0]+b0_[1])+(b0_[2]+b0_[3]); bsum1_ += (b1_[0]+b1_[1])+(b1_[2]+b1_[3]);
                    bsum2_ += (b2_[0]+b2_[1])+(b2_[2]+b2_[3]); bsum3_ += (b3_[0]+b3_[1])+(b3_[2]+b3_[3]);""" if need_bsum else ""
            row_lines = []
            for r in range(nrows):
                a0, a1, a2, a3 = acc_fn(r)
                row_lines.append(
                    f"                    {{ u32 wa_, wb_; moe_u8x4_f16x2_({_u8_expr(r, ci)}, nb_, &wa_, &wb_); "
                    f"float s0_=0.0f, s1_=0.0f, s2_=0.0f, s3_=0.0f; "
                    f"s0_=moe_dot2_(wa_, b0a_, s0_); s0_=moe_dot2_(wb_, b0b_, s0_); "
                    f"s1_=moe_dot2_(wa_, b1a_, s1_); s1_=moe_dot2_(wb_, b1b_, s1_); "
                    f"s2_=moe_dot2_(wa_, b2a_, s2_); s2_=moe_dot2_(wb_, b2b_, s2_); "
                    f"s3_=moe_dot2_(wa_, b3a_, s3_); s3_=moe_dot2_(wb_, b3b_, s3_); "
                    f"{a0} += df{r}_ * s0_; {a1} += df{r}_ * s1_; {a2} += df{r}_ * s2_; {a3} += df{r}_ * s3_; }}"
                )
                if nrows == 4 and r == 1:
                    row_lines.append("                    __builtin_amdgcn_sched_barrier(0);")
            rows_s = "\n".join(row_lines)
            return f"""                {{
{b_ld}
{bs_add}
                    u32 b0a_ = moe_pk_f16_(b0_[0], b0_[1]), b0b_ = moe_pk_f16_(b0_[2], b0_[3]);
                    u32 b1a_ = moe_pk_f16_(b1_[0], b1_[1]), b1b_ = moe_pk_f16_(b1_[2], b1_[3]);
                    u32 b2a_ = moe_pk_f16_(b2_[0], b2_[1]), b2b_ = moe_pk_f16_(b2_[2], b2_[3]);
                    u32 b3a_ = moe_pk_f16_(b3_[0], b3_[1]), b3b_ = moe_pk_f16_(b3_[2], b3_[3]);
{rows_s}
                    __builtin_amdgcn_sched_barrier(0);
                }}"""

        bs_decl = "                float bsum0_ = 0.0f, bsum1_ = 0.0f, bsum2_ = 0.0f, bsum3_ = 0.0f;\n" if need_bsum else ""
        bs_fold = ("\n".join(
            f"                {acc_fn(r)[0]} += mf{r}_ * bsum0_; {acc_fn(r)[1]} += mf{r}_ * bsum1_; {acc_fn(r)[2]} += mf{r}_ * bsum2_; {acc_fn(r)[3]} += mf{r}_ * bsum3_;"
            for r in range(nrows)
        ) + "\n") if need_bsum else ""
        qh_d = "            const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;\n" if tname in ("q5_0", "q5_1") else ""
        if is_q40_soa:
            loop_init = """            const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
            u32 o_d = is_soa ? ((bi_l >> 1) * 144u + 128u + sub * 2u) : (bi_l * 18u);
            const u32 q_delta = (is_soa ? ((bi_l >> 1) * 144u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d;
            const u32 step_o = uni_u32_(is_soa ? 1152u : 288u);"""
            loop_oc = ""
            loop_adv = "                o_d += step_o;\n"
        else:
            loop_init = f"            const u32 bi_l = lane >> 1, half = lane & 1u, q_add = {q_base_map[tname]}u + half * 8u;"
            loop_oc = f"                u32 o_c = b_c * {bby}u;\n"
            loop_adv = ""
        return f"""{loop_init}
            const f16x2 nb_ = {{(f16){nb_val}, (f16){nb_val}}};
{qh_d}            #pragma clang loop unroll(disable)
            for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
{loop_oc}                u32 kb  = b_c * 32u + half * 8u;
                // Issue chunk 0 B BEFORE DRAM A loads (zero vmcnt(0) B-after-A stall!)
                f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{lds}
                __builtin_amdgcn_sched_barrier(0);
{pre_sc}
{bs_decl}{_chunk_body(0, True)}
{_chunk_body(1, False)}
{_chunk_body(2, False)}
{_chunk_body(3, False)}
{bs_fold}{loop_adv}            }}"""

    def _sb256_deq16_f32x4(tname, ld, rsrc_e, off_e, roff_e="", rl_e="", voffs=None):
        if tname == "iq1_m":
            return f"""                u32x2 scw_ = {ld}_b64_({rsrc_e}, {off_e} + 48u);
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + g16 * 2u);
                u8 qh_  = {ld}_b8_({rsrc_e}, {off_e} + 32u + g16);
                u16 sc0_=(u16)scw_[0], sc1_=(u16)(scw_[0]>>16), sc2_=(u16)scw_[1], sc3_=(u16)(scw_[1]>>16);
                u16 sf_ = (u16)((sc0_>>12) | ((sc1_>>8)&0x00f0u) | ((sc2_>>4)&0x0f00u) | (sc3_&0xf000u));
                u32 sc_u_ = (scw_[ib >> 2] >> (((ib >> 1) & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32(sf_) * (float)(2u * ((sc_u_ >> (6u * (ib & 1u) + 3u * half)) & 7u) + 1u);
                u32 g0_ = moe_iq1s_grid_u32[((u32)qs_ & 0xffu) | (((u32)qh_ << 8) & 0x700u)];
                u32 g1_ = moe_iq1s_grid_u32[((u32)qs_ >> 8)    | (((u32)qh_ << 4) & 0x700u)];
                float m0_ = dl_ * ((qh_ & 0x08u) ? -1.125f : -0.875f);
                float m1_ = dl_ * ((qh_ & 0x80u) ? -1.125f : -0.875f);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 w0_ = moe_u8x4_fma_f32x4_(g0_ & 0x03030303u, dl_, m0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(g1_ & 0x03030303u, dl_, m1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((g1_ >> 4) & 0x03030303u, dl_, m1_);"""
        if tname == "iq1_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + g16 * 2u);
                u16 qh_ = {ld}_b16_({rsrc_e}, {off_e} + 34u + ib * 2u);
                float dl_ = fp16_to_f32(d_) * (float)(2u * (((u32)qh_ >> 12) & 7u) + 1u);
                float m0_ = dl_ * ((qh_ & 0x8000u) ? -1.125f : -0.875f);
                u32 qh_sh_ = half * 6u;
                u32 g0_ = moe_iq1s_grid_u32[((u32)qs_ & 0xffu) | ((((u32)qh_ >> qh_sh_) & 7u) << 8)];
                u32 g1_ = moe_iq1s_grid_u32[((u32)qs_ >> 8)    | ((((u32)qh_ >> (qh_sh_ + 3u)) & 7u) << 8)];
                f32x4 w0_ = moe_u8x4_fma_f32x4_(g0_ & 0x03030303u, dl_, m0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(g1_ & 0x03030303u, dl_, m0_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((g1_ >> 4) & 0x03030303u, dl_, m0_);"""
        if tname == "iq2_xxs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + ib * 8u + half * 2u);
                u32 ax_ = {ld}_b32_({rsrc_e}, {off_e} + 6u + ib * 8u);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(ax_ >> 28)) * 0.25f;
                u32 g0_ = moe_iq2xxs_grid_u32[(u32)qs_ & 0xffu], g1_ = moe_iq2xxs_grid_u32[(u32)qs_ >> 8];
                u32 s_sh_ = half * 14u;
                u32 s0_ = moe_ksigns7_((ax_ >> s_sh_) & 127u), s1_ = moe_ksigns7_((ax_ >> (s_sh_ + 7u)) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq2_xs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u8 sc_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(half ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u))) * 0.25f;
                u32 q0_ = qs_ & 0xffffu, q1_ = qs_ >> 16;
                u32 g0_ = moe_iq2xs_grid_u32[q0_ & 511u], g1_ = moe_iq2xs_grid_u32[q1_ & 511u];
                u32 s0_ = moe_ksigns7_((q0_ >> 9) & 127u), s1_ = moe_ksigns7_((q1_ >> 9) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq2_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 ql_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + g16 * 2u);
                u16 sg_ = {ld}_b16_({rsrc_e}, {off_e} + 34u + g16 * 2u);
                u8 qh_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib), sc_ = {ld}_b8_({rsrc_e}, {off_e} + 74u + ib);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(half ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u))) * 0.25f;
                u32 qhh_ = (u32)qh_ >> (half * 4u);
                u32 g0_ = moe_iq2s_grid_u32[((u32)ql_ & 0xffu) | ((qhh_ << 8) & 0x300u)];
                u32 g1_ = moe_iq2s_grid_u32[((u32)ql_ >> 8)    | ((qhh_ << 6) & 0x300u)];
                u32 s0_ = (u32)sg_ & 0xffu, s1_ = (u32)sg_ >> 8;
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq3_xxs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u32 ss_ = {ld}_b32_({rsrc_e}, {off_e} + 66u + ib * 4u);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(ss_ >> 28)) * 0.5f;
                u32 g0_ = iq3xxs_grid[qs_ & 0xffu], g1_ = iq3xxs_grid[(qs_ >> 8) & 0xffu];
                u32 g2_ = iq3xxs_grid[(qs_ >> 16) & 0xffu], g3_ = iq3xxs_grid[qs_ >> 24];
                u32 s_sh_ = half * 14u;
                u32 s0_ = moe_ksigns7_((ss_ >> s_sh_) & 127u), s1_ = moe_ksigns7_((ss_ >> (s_sh_ + 7u)) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(g0_, s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(g1_, s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(g2_, s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(g3_, s1_ >> 4, db_);"""
        if tname == "iq3_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u8 qh_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib);
                u16 sg_ = {ld}_b16_({rsrc_e}, {off_e} + 74u + g16 * 2u);
                u8 sc_ = {ld}_b8_({rsrc_e}, {off_e} + 106u + (ib >> 1));
                float db_ = fp16_to_f32(d_) * (1.0f + 2.0f * (float)((ib & 1u) ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u)));
                u32 qh4_ = (u32)qh_ >> (half * 4u);
                u32 g0_ = iq3s_grid[(qs_ & 0xffu)         | ((qh4_ & 1u) << 8)];
                u32 g1_ = iq3s_grid[((qs_ >> 8) & 0xffu)  | (((qh4_ >> 1) & 1u) << 8)];
                u32 g2_ = iq3s_grid[((qs_ >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)];
                u32 g3_ = iq3s_grid[(qs_ >> 24)           | (((qh4_ >> 3) & 1u) << 8)];
                u32 s0_ = (u32)sg_ & 0xffu, s1_ = (u32)sg_ >> 8;
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(g0_, s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(g1_, s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(g2_, s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(g3_, s1_ >> 4, db_);"""
        if tname == "iq4_xs":
            return f"""                u32x2 h_ = {ld}_b64_({rsrc_e}, {off_e});
                u32x2 q_ = {ld}_b64_({rsrc_e}, {off_e} + 8u + ib * 16u + half * 8u);
                i32 ls_ = (i32)(((h_[1] >> (4u * ib)) & 15u) | (((h_[0] >> (16u + 2u * ib)) & 3u) << 4)) - 32;
                float dl_ = fp16_to_f32((u16)h_[0]) * (float)ls_, m_ = -128.0f * dl_;
                f32x4 w0_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_(q_[0] & 0x0f0f0f0fu), dl_, m_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_(q_[1] & 0x0f0f0f0fu), dl_, m_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_((q_[0] >> 4) & 0x0f0f0f0fu), dl_, m_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_((q_[1] >> 4) & 0x0f0f0f0fu), dl_, m_);"""
        if tname == "q2_k":
            return f"""                u32 dm_ = {ld}_b32_({rsrc_e}, {off_e} + 80u);
                u8 sc_  = {ld}_b8_({rsrc_e}, {off_e} + g16);
                u32x4 q_ = {ld}_b128_({rsrc_e}, {off_e} + 16u + (g16 >> 3) * 32u + half * 16u);
                u32 q_sh_ = 2u * ((g16 >> 1) & 3u);
                float dl_ = fp16_to_f32((u16)dm_) * (float)((u32)sc_ & 15u);
                float ml_ = -fp16_to_f32((u16)(dm_ >> 16)) * (float)((u32)sc_ >> 4);
                f32x4 w0_ = moe_u8x4_fma_f32x4_((q_[0] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((q_[1] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_((q_[2] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((q_[3] >> q_sh_) & 0x03030303u, dl_, ml_);"""
        if tname == "q3_k":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e} + 108u);
                u8 slo_ = {ld}_b8_({rsrc_e}, {off_e} + 96u + (g16 & 7u));
                u8 shi_ = {ld}_b8_({rsrc_e}, {off_e} + 104u + (g16 & 3u));
                u32x4 hm_ = {ld}_b128_({rsrc_e}, {off_e} + half * 16u);
                u32x4 q_  = {ld}_b128_({rsrc_e}, {off_e} + 32u + (g16 >> 3) * 32u + half * 16u);
                u32 sc_lo4_ = (g16 < 8u) ? ((u32)slo_ & 15u) : ((u32)slo_ >> 4);
                i32 sc_ = (i32)(sc_lo4_ | ((((u32)shi_ >> (2u * (g16 >> 2))) & 3u) << 4)) - 32;
                float dl_ = fp16_to_f32(d_) * (float)sc_, m_ = -4.0f * dl_;
                u32 q_sh_ = 2u * ((g16 >> 1) & 3u), hb_sh_ = g16 >> 1;
                f32x4 w0_ = moe_u8x4_fma_f32x4_(((q_[0] >> q_sh_) & 0x03030303u) | (((hm_[0] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_(((q_[1] >> q_sh_) & 0x03030303u) | (((hm_[1] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((q_[2] >> q_sh_) & 0x03030303u) | (((hm_[2] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((q_[3] >> q_sh_) & 0x03030303u) | (((hm_[3] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);"""
        if tname == "q5_k":
            if voffs is not None:
                vh_e, vhm_e, vq_e = voffs
                ld_q5 = (
                    f"                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                    f"                    h_  = moe_ld_dec_slc_b128_({rsrc_e}, {vh_e});\n"
                    f"                    hm_ = moe_ld_dec_slc_b64_({rsrc_e}, {vhm_e});\n"
                    f"                    q_  = moe_ld_dec_slc_b64_({rsrc_e}, {vq_e});\n"
                    f"                }} else {{\n"
                    f"                    h_  = moe_ld_c_b128_({rsrc_e}, {vh_e});\n"
                    f"                    hm_ = moe_ld_c_b64_({rsrc_e}, {vhm_e});\n"
                    f"                    q_  = moe_ld_c_b64_({rsrc_e}, {vq_e});\n"
                    f"                }}"
                )
                q5_pre = "                u32x4 h_; u32x2 hm_, q_;"
                q5_sc = """                u32 sc0_, sc1_, m0_, m1_;
                moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                { u32 is_soa_v_ = kfd_slc & 2u; __asm__("" : "+v"(is_soa_v_));
                  u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                  u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                  u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                  u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                  sc0_ = is_soa_v_ ? (pk_ & 63u) : sc0_;
                  m0_  = is_soa_v_ ? ((pk_ >> 6u) & 63u) : m0_;
                  sc1_ = is_soa_v_ ? ((pk_ >> 12u) & 63u) : sc1_;
                  m1_  = is_soa_v_ ? ((pk_ >> 18u) & 63u) : m1_; }"""
            else:
                ld_q5 = _moe_dlc_grp(lambda fn: (
                    f"                    h_  = {fn}_so_b128_({rsrc_e}, {off_e}, sh_);\n"
                    f"                    hm_ = {fn}_so_b64_({rsrc_e}, {off_e} + pos, shm_);\n"
                    f"                    q_  = {fn}_so_b64_({rsrc_e}, {off_e} + chunk * 32u + pos, sq_);"
                ), "                ")
                q5_pre = f"""                u32 sh_  = uni_u32_(is_soa ? (640u + ({rl_e}) * 16u) : ({roff_e}));
                u32 shm_ = uni_u32_(is_soa ? (512u + ({rl_e}) * 32u) : (({roff_e}) + 16u));
                u32 sq_  = uni_u32_(is_soa ? (({rl_e}) * 128u)       : (({roff_e}) + 48u));
                u32x4 h_; u32x2 hm_, q_;"""
                q5_sc = """                u32 sc0_, sc1_, m0_, m1_;
                if (is_soa) {
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                    u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                    u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                } else {
                    moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                }"""
            return f"""{q5_pre}
{ld_q5}
{q5_sc}
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16));
                float dl0_ = d_ * (float)sc0_, ml0_ = -dm_ * (float)m0_;
                float dl1_ = d_ * (float)sc1_, ml1_ = -dm_ * (float)m1_;
                u32 hb_lo_ = 2u * chunk, hb_hi_ = 2u * chunk + 1u;
                f32x4 w0_ = moe_u8x4_fma_f32x4_((q_[0] & 0x0f0f0f0fu) | (((hm_[0] >> hb_lo_) & 0x01010101u) << 4), dl0_, ml0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((q_[1] & 0x0f0f0f0fu) | (((hm_[1] >> hb_lo_) & 0x01010101u) << 4), dl0_, ml0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((q_[0] >> 4) & 0x0f0f0f0fu) | (((hm_[0] >> hb_hi_) & 0x01010101u) << 4), dl1_, ml1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((q_[1] >> 4) & 0x0f0f0f0fu) | (((hm_[1] >> hb_hi_) & 0x01010101u) << 4), dl1_, ml1_);"""
        if voffs is not None:
            vd_e, vsl_e, vql_e, vqh_e = voffs
            ld_q6 = (
                f"                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                f"                    d_  = moe_ld_dec_slc_b16_({rsrc_e}, {vd_e});\n"
                f"                    sl_ = (i8)moe_ld_dec_slc_b8_({rsrc_e}, {vsl_e});\n"
                f"                    sh_ = (i8)moe_ld_dec_slc_b8_({rsrc_e}, {vsl_e} + 4u);\n"
                f"                    ql_ = moe_ld_dec_slc_b64_({rsrc_e}, {vql_e});\n"
                f"                    qh_ = moe_ld_dec_slc_b64_({rsrc_e}, {vqh_e});\n"
                f"                }} else {{\n"
                f"                    d_  = moe_ld_c_b16_({rsrc_e}, {vd_e});\n"
                f"                    sl_ = (i8)moe_ld_c_b8_({rsrc_e}, {vsl_e});\n"
                f"                    sh_ = (i8)moe_ld_c_b8_({rsrc_e}, {vsl_e} + 4u);\n"
                f"                    ql_ = moe_ld_c_b64_({rsrc_e}, {vql_e});\n"
                f"                    qh_ = moe_ld_c_b64_({rsrc_e}, {vqh_e});\n"
                f"                }}"
            )
            q6_pre = "                u16 d_; i8 sl_, sh_; u32x2 ql_, qh_;"
        else:
            ld_q6 = _moe_dlc_grp(lambda fn: (
                f"                    d_  = {fn}_so_b16_({rsrc_e}, {off_e}, sd_);\n"
                f"                    sl_ = (i8){fn}_so_b8_({rsrc_e}, {off_e} + h * 8u + seg_lo * 2u + (l0 >> 4), ss_);\n"
                f"                    sh_ = (i8){fn}_so_b8_({rsrc_e}, {off_e} + h * 8u + seg_hi * 2u + (l0 >> 4), ss_);\n"
                f"                    ql_ = {fn}_so_b64_({rsrc_e}, {off_e} + h * 64u + p * 32u + l0, sql_);\n"
                f"                    qh_ = {fn}_so_b64_({rsrc_e}, {off_e} + h * 32u + l0, sqh_);"
            ), "                ")
            q6_pre = f"""                u32 sd_  = uni_u32_(is_soa ? (832u + ({rl_e}) * 2u)  : (({roff_e}) + 208u));
                u32 ss_  = uni_u32_(is_soa ? (768u + ({rl_e}) * 16u) : (({roff_e}) + 192u));
                u32 sql_ = uni_u32_(is_soa ? (({rl_e}) * 128u)       : ({roff_e}));
                u32 sqh_ = uni_u32_(is_soa ? (512u + ({rl_e}) * 64u) : (({roff_e}) + 128u));
                u16 d_; i8 sl_, sh_; u32x2 ql_, qh_;"""
        return f"""{q6_pre}
{ld_q6}
                float df_ = fp16_to_f32(d_);
                float dl0_ = df_ * (float)sl_, ml0_ = -32.0f * dl0_;
                float dl1_ = df_ * (float)sh_, ml1_ = -32.0f * dl1_;
                u32 qh_sh_lo_ = 2u * seg_lo, qh_sh_hi_ = 2u * seg_hi;
                f32x4 w0_ = moe_u8x4_fma_f32x4_((ql_[0] & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_lo_) & 0x03030303u) << 4), dl0_, ml0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((ql_[1] & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_lo_) & 0x03030303u) << 4), dl0_, ml0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((ql_[0] >> 4) & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_hi_) & 0x03030303u) << 4), dl1_, ml1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((ql_[1] >> 4) & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_hi_) & 0x03030303u) << 4), dl1_, ml1_);"""

    def _sb256_b_info(tname):
        if tname == "iq4_xs":
            return "        const u32 ib = g16 >> 1, half = g16 & 1u;\n        const u32 b_off = ib * 32u + half * 8u;\n", 16
        if tname == "q5_k":
            return "        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u;\n        const u32 b_off = chunk * 64u + pos;\n", 32
        if tname == "q6_k":
            return "        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;\n        const u32 seg_lo = p, seg_hi = p + 2u;\n        const u32 b_off = h * 128u + p * 32u + l0;\n", 64
        return "        const u32 ib = g16 >> 1, half = g16 & 1u;\n        const u32 b_off = g16 * 16u;\n", 8

    def _sb256_dot4_tokens(a0, a1, a2, a3, hi_off):
        return f"""                {{
                    u32 kb_ = i_c * 256u + b_off;
                    {a0} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp0 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp0 + kb_ + 4u))
                          + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp0 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp0 + kb_ + {hi_off + 4}u));
                    {a1} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp1 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp1 + kb_ + 4u))
                          + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp1 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp1 + kb_ + {hi_off + 4}u));
                    if (cnt > 2u) {{
                        {a2} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp2 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp2 + kb_ + 4u))
                              + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp2 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp2 + kb_ + {hi_off + 4}u));
                    }}
                    if (cnt > 3u) {{
                        {a3} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp3 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp3 + kb_ + 4u))
                              + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp3 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp3 + kb_ + {hi_off + 4}u));
                    }}
                }}"""

    # =========================================================================
    # 2A. SMALL-BATCH M=2..8 EXPERT-DEDUP STANDALONE MUL_MAT_ID (ALL 17 TYPES!)
    # =========================================================================
    m4_dedup_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_ptr_t c", "moe_cu32p_t tasks_buf",
        "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 b_ne1", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    # k_moe_m4_dedup_* (17 kernels) unified into k_moe_down_wsum_m4_* (probs == nullptr)

    # =========================================================================
    # 2B. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE GATE + UP + (BIAS) + ALL-7 GLU
    #     Compact u32 strides + re-read tasks_buf at epilogue -> ZERO SGPR SPILLS!
    # =========================================================================
    glu_m4_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u32 ag_nb1", "u64 ag_nb2", "u32 au_nb1", "u64 au_nb2",
        "u32 b_nb1", "u32 b_nb2", "u32 c_nb1", "u32 c_nb2",
        "u32 bg_nb1", "u32 bu_nb1",
    ]
    # k_moe_glu_m4_iq2_s kept for flagship lfm25 (IQ2_S Gate+Up MoE)
    for tname in ("iq2_s",):
        bsz, bby = BLK_INFO[tname]
        for csfx, ld in (("", "moe_ld_rt"),):
            if bsz == 32:
                glu_rsrcs_m4 = (
                    [("rg", "g_doff0", "g_qoff0"), ("rg", "g_doff1", "g_qoff1"), ("ru", "u_doff0", "u_qoff0"), ("ru", "u_doff1", "u_qoff1")]
                    if tname == "q4_0" else
                    [("rg", ""), ("rg", "g_roff1"), ("ru", ""), ("ru", "u_roff1")]
                )
                glu_multi_body = f"""        u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
        u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
        moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
        moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
        moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
        float g00=0,g01=0,g02=0,g03=0, g10=0,g11=0,g12=0,g13=0;
        float u00=0,u01=0,u02=0,u03=0, u10=0,u11=0,u12=0,u13=0;
        const u32 nblocks = k >> 5;
{_blk32_m4_clean_loop(tname, ld, 4, lambda r: (f"{'g' if r < 2 else 'u'}{r & 1}0", f"{'g' if r < 2 else 'u'}{r & 1}1", f"{'g' if r < 2 else 'u'}{r & 1}2", f"{'g' if r < 2 else 'u'}{r & 1}3"), glu_rsrcs_m4)}
        float sg00,sg01,sg02,sg03, sg10,sg11,sg12,sg13, su00,su01,su02,su03, su10,su11,su12,su13;
        moe_warp_sum4_dpp_(&sg00,&sg01,&sg02,&sg03, g00,g01,g02,g03);
        moe_warp_sum4_dpp_(&su00,&su01,&su02,&su03, u00,u01,u02,u03);
        moe_warp_sum4_dpp_(&sg10,&sg11,&sg12,&sg13, g10,g11,g12,g13);
        moe_warp_sum4_dpp_(&su10,&su11,&su12,&su13, u10,u11,u12,u13);
        if (lane == 0u) {{
            u32 q0 = tasks_buf[tbase + 2u], q1 = tasks_buf[tbase + 3u];
            u32 q2 = (cnt > 2u) ? tasks_buf[tbase + 4u] : q0;
            u32 q3 = (cnt > 3u) ? tasks_buf[tbase + 5u] : q0;
            #define MOE_GM4S_(ROW_, OK_, G0_,G1_,G2_,G3_, U0_,U1_,U2_,U3_) do {{ if (OK_) {{ \\
                float bgv_ = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)(ROW_) * 4u) : 0.0f; \\
                float buv_ = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)(ROW_) * 4u) : 0.0f; \\
                u64 ro_ = (u64)(ROW_) * 4u; \\
                *(moe_f32p_t)(c + ro_ + (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2) = glu_eval_((G0_)+bgv_, (U0_)+buv_, glu_op, alpha, limit); \\
                *(moe_f32p_t)(c + ro_ + (u64)(q1 & 0xffffu) * c_nb1 + (u64)(q1 >> 16) * c_nb2) = glu_eval_((G1_)+bgv_, (U1_)+buv_, glu_op, alpha, limit); \\
                if (cnt > 2u) *(moe_f32p_t)(c + ro_ + (u64)(q2 & 0xffffu) * c_nb1 + (u64)(q2 >> 16) * c_nb2) = glu_eval_((G2_)+bgv_, (U2_)+buv_, glu_op, alpha, limit); \\
                if (cnt > 3u) *(moe_f32p_t)(c + ro_ + (u64)(q3 & 0xffffu) * c_nb1 + (u64)(q3 >> 16) * c_nb2) = glu_eval_((G3_)+bgv_, (U3_)+buv_, glu_op, alpha, limit); \\
            }} }} while (0)
            MOE_GM4S_(ni0, true, sg00,sg01,sg02,sg03, su00,su01,su02,su03);
            MOE_GM4S_(ni1, has1, sg10,sg11,sg12,sg13, su10,su11,su12,su13);
            #undef MOE_GM4S_
        }}"""
            else:
                b_setup, hi_off = _sb256_b_info(tname)
                is_q56 = tname in ("q5_k", "q6_k")
                is_glu_voff = (tname == "q5_k")
                glu_stride_decl = f"        const u32 blk_stride = uni_u32_(is_soa ? {bby * 4}u : {bby}u);\n" + (f"        const u32 step_o = uni_u32_(is_soa ? {bby * 8}u : {bby * 2}u);\n" if is_glu_voff else "") if is_q56 else ""
                glu_rl_decl = "            const u32 rl_r = uni_u32_(row & 3u);\n" if is_q56 else ""
                if is_glu_voff:
                    glu_voff_init = """            const u32 o_c0 = sb * blk_stride;
            u32 g_vh_  = o_c0 + (is_soa ? (640u + rl_r * 16u) : goff_r);
            u32 g_vhm_ = o_c0 + pos + (is_soa ? (512u + rl_r * 32u) : (goff_r + 16u));
            u32 g_vq_  = o_c0 + chunk * 32u + pos + (is_soa ? (rl_r * 128u) : (goff_r + 48u));
            u32 u_vh_  = o_c0 + (is_soa ? (640u + rl_r * 16u) : uoff_r);
            u32 u_vhm_ = o_c0 + pos + (is_soa ? (512u + rl_r * 32u) : (uoff_r + 16u));
            u32 u_vq_  = o_c0 + chunk * 32u + pos + (is_soa ? (rl_r * 128u) : (uoff_r + 48u));\n"""
                    glu_oc_line = ""
                    glu_voff_adv = "                g_vh_ += step_o; g_vhm_ += step_o; g_vq_ += step_o; u_vh_ += step_o; u_vhm_ += step_o; u_vq_ += step_o;\n"
                    glu_deq_g = _sb256_deq16_f32x4(tname, ld, "rg", "", voffs=("g_vh_", "g_vhm_", "g_vq_"))
                    glu_deq_u = _sb256_deq16_f32x4(tname, ld, "ru", "", voffs=("u_vh_", "u_vhm_", "u_vq_"))
                else:
                    glu_voff_init = ""
                    glu_oc_line = f"                u32 o_c = {'i_c * blk_stride' if is_q56 else f'i_c * {bby}u'};\n"
                    glu_voff_adv = ""
                    glu_deq_g = _sb256_deq16_f32x4(tname, ld, "rg", "o_c", "goff_r", "rl_r") if is_q56 else _sb256_deq16_f32x4(tname, ld, "rg", "o_c + goff_r")
                    glu_deq_u = _sb256_deq16_f32x4(tname, ld, "ru", "o_c", "uoff_r", "rl_r") if is_q56 else _sb256_deq16_f32x4(tname, ld, "ru", "o_c + uoff_r")
                glu_multi_body = f"""        u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
        u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
        moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
        moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
        moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 4, g16 = lane & 15u;
{glu_stride_decl}{b_setup}        #pragma clang loop unroll(disable)
        for (u32 rr = 0u; rr < 2u; ++rr) {{
            const u32 row = ni0 + rr;
            if (row >= n) break;
            const u32 goff_r = (rr == 0u) ? 0u : g_roff1;
            const u32 uoff_r = (rr == 0u) ? 0u : u_roff1;
{glu_rl_decl}{glu_voff_init}            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{glu_oc_line}                {{
{glu_deq_g}
{_sb256_dot4_tokens("g0", "g1", "g2", "g3", hi_off)}
                }}
                {{
{glu_deq_u}
{_sb256_dot4_tokens("u0", "u1", "u2", "u3", hi_off)}
                }}
{glu_voff_adv}            }}
            float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
            moe_warp_sum4_dpp_(&sg0, &sg1, &sg2, &sg3, g0, g1, g2, g3);
            moe_warp_sum4_dpp_(&su0, &su1, &su2, &su3, u0, u1, u2, u3);
            if (lane == 0u) {{
                u32 q0 = tasks_buf[tbase + 2u], q1 = tasks_buf[tbase + 3u];
                u32 q2 = (cnt > 2u) ? tasks_buf[tbase + 4u] : q0;
                u32 q3 = (cnt > 3u) ? tasks_buf[tbase + 5u] : q0;
                float bgv = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)row * 4u) : 0.0f;
                float buv = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)row * 4u) : 0.0f;
                u64 ro_ = (u64)row * 4u;
                *(moe_f32p_t)(c + ro_ + (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2) = glu_eval_(sg0 + bgv, su0 + buv, glu_op, alpha, limit);
                *(moe_f32p_t)(c + ro_ + (u64)(q1 & 0xffffu) * c_nb1 + (u64)(q1 >> 16) * c_nb2) = glu_eval_(sg1 + bgv, su1 + buv, glu_op, alpha, limit);
                if (cnt > 2u) *(moe_f32p_t)(c + ro_ + (u64)(q2 & 0xffffu) * c_nb1 + (u64)(q2 >> 16) * c_nb2) = glu_eval_(sg2 + bgv, su2 + buv, glu_op, alpha, limit);
                if (cnt > 3u) *(moe_f32p_t)(c + ro_ + (u64)(q3 & 0xffffu) * c_nb1 + (u64)(q3 >> 16) * c_nb2) = glu_eval_(sg3 + bgv, su3 + buv, glu_op, alpha, limit);
            }}
        }}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni0 >= n) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    if (expert < 0) {{
        if (lane == 0u) {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            for (u32 ti = 0u; ti < cnt; ++ti) {{
                u32 pt = tasks_buf[tbase + 2u + ti];
                u64 po = (u64)(pt & 0xffffu) * c_nb1 + (u64)(pt >> 16) * c_nb2;
                *(moe_f32p_t)(c + (u64)ni0 * 4u + po) = zv;
                if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + po) = zv;
            }}
        }}
        return;
    }}
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 p0 = uni_u32_(tasks_buf[tbase + 2u]);
    moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
    const u32 rbytes  = {rbytes_expr(tname)};
{'''    const u32 rl0     = uni_u32_(ni0 & 3u);
    const u32 rl1     = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 g_doff0 = uni_u32_(is_soa ? (rl0 * 4u)  : 0u);
    const u32 g_doff1 = uni_u32_(is_soa ? (rl1 * 4u)  : (has1 ? ag_nb1 : 0u));
    const u32 u_doff0 = uni_u32_(is_soa ? (rl0 * 4u)  : 0u);
    const u32 u_doff1 = uni_u32_(is_soa ? (rl1 * 4u)  : (has1 ? au_nb1 : 0u));
    const u32 g_qoff0 = uni_u32_(is_soa ? (rl0 * 32u) : 0u);
    const u32 g_qoff1 = uni_u32_(is_soa ? (rl1 * 32u) : (has1 ? ag_nb1 : 0u));
    const u32 u_qoff0 = uni_u32_(is_soa ? (rl0 * 32u) : 0u);
    const u32 u_qoff1 = uni_u32_(is_soa ? (rl1 * 32u) : (has1 ? au_nb1 : 0u));
    const u32 ni_base = is_soa ? (ni0 & ~3u) : ni0;
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 4u) : (rbytes + g_doff1));
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 4u) : (rbytes + u_doff1));''' if tname == "q4_0" else ('''    const u32 rl0     = uni_u32_(ni0 & 3u);
    const u32 rl1     = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 g_roff1 = uni_u32_(has1 ? ag_nb1 : 0u);
    const u32 u_roff1 = uni_u32_(has1 ? au_nb1 : 0u);
    const u32 ni_base = is_soa ? (ni0 & ~3u) : ni0;
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 4u) : (rbytes + g_roff1));
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 4u) : (rbytes + u_roff1));''' if tname in ("q5_k", "q6_k") else '''    const u32 g_roff1 = uni_u32_(has1 ? ag_nb1 : 0u);
    const u32 u_roff1 = uni_u32_(has1 ? au_nb1 : 0u);
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2, rbytes + g_roff1);
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2, rbytes + u_roff1);''')}
    if (cnt == 1u) {{
        moe_cf32p_t bf = bp0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_q40_m1_soa_inner([("rg", "g_doff0", "g_qoff0"), ("rg", "g_doff1", "g_qoff1"), ("ru", "u_doff0", "u_qoff0"), ("ru", "u_doff1", "u_qoff1")]) if tname == "q4_0" else _m1_inner(tname, ld, [("rg", "", "rl0"), ("rg", "g_roff1", "rl1"), ("ru", "", "rl0"), ("ru", "u_roff1", "rl1")] if tname in ("q5_k", "q6_k") else [("rg", ""), ("rg", "g_roff1"), ("ru", ""), ("ru", "u_roff1")], sw_pipe=False, use_voff=(tname == "q5_k"))}
        float sg0, sg1, su0, su1;
        moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
        if (lane == 0u) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            u32 q0 = tasks_buf[tbase + 2u];
            u64 po = (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2;
            *(moe_f32p_t)(c + (u64)ni0 * 4u + po) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + po) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }}
    }} else {{
{glu_multi_body}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m4_{tname}", glu_m4_params + ["u32 kfd_slc"], body, occ_64))

    # =========================================================================
    # 2C. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM
    #     Compact u32 strides + 1 shared rsrc + branchless token accum + deferred sa/bd/probs
    #     -> ZERO SGPR SPILLS AND LOW VGPRs ACROSS ALL 64 KERNELS!
    # =========================================================================
    dn_m4_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 m_sa_bne1",
        "u32 a_nb1", "u64 a_nb2", "u32 b_nb1", "u32 b_nb2",
        "u32 p_nb1", "u32 p_nb2", "u32 c_nb1",
        "u32 bd_nb1", "u32 sa_nb0", "u32 sa_nb1",
    ]
    # k_moe_down_wsum_m4_iq4_xs kept for flagship lfm25 (IQ4_XS Down MoE)
    for mmax in (4,):
        for tname in ("iq4_xs",):
            bsz, bby = BLK_INFO[tname]
            nrows = 4 if (bsz == 32 and mmax == 4) else 2
            has_decls = "\n".join(f"    const bool has{r} = (ni0 + {r}u < n);" for r in range(1, nrows))
            if tname == "q4_0":
                roff_decls = """    const u32 doff1 = uni_u32_(is_soa ? (has1 ? 4u  : 0u) : (has1 ? a_nb1 : 0u));
    const u32 doff2 = uni_u32_(is_soa ? (has2 ? 8u  : 0u) : (has2 ? (a_nb1 * 2u) : 0u));
    const u32 doff3 = uni_u32_(is_soa ? (has3 ? 12u : 0u) : (has3 ? (a_nb1 * 3u) : 0u));
    const u32 qoff1 = uni_u32_(is_soa ? (has1 ? 32u : 0u) : (has1 ? a_nb1 : 0u));
    const u32 qoff2 = uni_u32_(is_soa ? (has2 ? 64u : 0u) : (has2 ? (a_nb1 * 2u) : 0u));
    const u32 qoff3 = uni_u32_(is_soa ? (has3 ? 96u : 0u) : (has3 ? (a_nb1 * 3u) : 0u));
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 4u) : (rbytes + (has3 ? doff3 : (has2 ? doff2 : doff1))));"""
                rsrc_list_dn = [("ra", "", ""), ("ra", "doff1", "qoff1"), ("ra", "doff2", "qoff2"), ("ra", "doff3", "qoff3")]
            elif nrows == 4:
                roff_decls = """    const u32 roff1 = uni_u32_(has1 ? a_nb1 : 0u);
    const u32 roff2 = uni_u32_(has2 ? (a_nb1 * 2u) : 0u);
    const u32 roff3 = uni_u32_(has3 ? (a_nb1 * 3u) : 0u);
    const u32 rbytes_all = rbytes + (has3 ? roff3 : (has2 ? roff2 : roff1));"""
                rsrc_list_dn = [("ra", ""), ("ra", "roff1"), ("ra", "roff2"), ("ra", "roff3")]
            elif tname in ("q5_k", "q6_k"):
                roff_decls = """    const moe_cptr_t as_row = as + (u64)((kfd_slc & 2u) ? (ni0 & ~3u) : ni0) * a_nb1;
    const u32 rbytes_all = uni_u32_((kfd_slc & 2u) ? (rbytes * 4u) : (rbytes + (has1 ? a_nb1 : 0u)));"""
                rsrc_list_dn = [("ra", "", "(ni0 & 3u)"), ("ra", "(has1 ? a_nb1 : 0u)", "(has1 ? ((ni0 & 3u) + 1u) : (ni0 & 3u))")]
            else:
                roff_decls = """    const u32 roff1 = uni_u32_(has1 ? a_nb1 : 0u);
    const u32 rbytes_all = rbytes + roff1;"""
                rsrc_list_dn = [("ra", ""), ("ra", "roff1")]

            tot_decls = "\n".join(
                "    " + " ".join(f"float tot{r}_{t} = 0.0f;" for t in range(mmax))
                for r in range(nrows)
            )
            red_lines = []
            for r in range(nrows):
                for g4 in range(0, mmax, 4):
                    red_lines.append(
                        f"    moe_warp_sum4_dpp_(&tot{r}_{g4}, &tot{r}_{g4+1}, &tot{r}_{g4+2}, &tot{r}_{g4+3}, "
                        f"tot{r}_{g4}, tot{r}_{g4+1}, tot{r}_{g4+2}, tot{r}_{g4+3});"
                    )
            tot_reds = "\n".join(red_lines)
            st_lines = ["        const u32 tb_ = uni_u32_(WG_Y() * 4u);"]
            for t in range(mmax):
                st_lines.append(f"        if (tb_ + {t}u < m) {{")
                for r in range(nrows):
                    cond = "" if r == 0 else f"if (has{r}) "
                    st_lines.append(f"            {cond}*(moe_f32p_t)(c + (u64)(tb_ + {t}u) * c_nb1 + (u64)(ni0 + {r}u) * 4u) = tot{r}_{t};")
                st_lines.append("        }")
            tot_stores = "\n".join(st_lines)

            c1_accum_lines = ["            const u32 lt0_ = t0_ - uni_u32_(WG_Y() * 4u);"]
            for t in range(mmax):
                adds = " ".join(f"tot{r}_{t} += pt_ * acc{r};" for r in range(nrows))
                c1_accum_lines.append(f"            {{ float pt_ = (lt0_ == {t}u) ? pr0 : 0.0f; {adds} }}")
            c1_accum_str = "\n".join(c1_accum_lines)

            c1_sa_str = " ".join(
                f"{'' if r == 0 else f'if (has{r}) '}acc{r} *= moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + {r}u, (u64)sa_nb0, (u64)sa_nb1);"
                for r in range(nrows))
            c1_bd_str = " ".join(
                f"{'' if r == 0 else f'if (has{r}) '}acc{r} += *(moe_cf32p_t)(bdp_ + (u64)(ni0 + {r}u) * 4u);"
                for r in range(nrows))

            cm_blk32_sa = "\n".join(
                f"                {'' if r == 0 else f'if (has{r}) '}{{ float sv_ = moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + {r}u, (u64)sa_nb0, (u64)sa_nb1); d{r}_0 *= sv_; d{r}_1 *= sv_; d{r}_2 *= sv_; d{r}_3 *= sv_; }}"
                for r in range(nrows))
            cm_blk32_bd = "\n".join(
                f"                {'' if r == 0 else f'if (has{r}) '}{{ float bv_ = *(moe_cf32p_t)(bdp_ + (u64)(ni0 + {r}u) * 4u); d{r}_0 += bv_; d{r}_1 += bv_; d{r}_2 += bv_; d{r}_3 += bv_; }}"
                for r in range(nrows))
            cm_blk32_acc = ["            const u32 tb_ = uni_u32_(WG_Y() * 4u); const u32 lt0_ = t0_ - tb_, lt1_ = t1_ - tb_, lt2_ = t2_ - tb_, lt3_ = t3_ - tb_;"]
            for t in range(mmax):
                adds = " ".join(f"tot{r}_{t} += w0_ * d{r}_0 + w1_ * d{r}_1 + w2_ * d{r}_2 + w3_ * d{r}_3;" for r in range(nrows))
                cm_blk32_acc.append(f"            {{ float w0_ = (lt0_ == {t}u) ? pr0 : 0.0f, w1_ = (lt1_ == {t}u) ? pr1 : 0.0f, w2_ = (lt2_ == {t}u) ? pr2 : 0.0f, w3_ = (lt3_ == {t}u) ? pr3 : 0.0f; {adds} }}")
            cm_blk32_acc_str = "\n".join(cm_blk32_acc)

            cm_sb256_acc = ["                const u32 tb_ = uni_u32_(WG_Y() * 4u); const u32 lt0_ = t0_ - tb_, lt1_ = t1_ - tb_, lt2_ = t2_ - tb_, lt3_ = t3_ - tb_;"]
            for t in range(mmax):
                cm_sb256_acc.append(
                    f"                {{ float dt_ = ((lt0_ == {t}u) ? pr0 : 0.0f) * d0 + ((lt1_ == {t}u) ? pr1 : 0.0f) * d1 + ((lt2_ == {t}u) ? pr2 : 0.0f) * d2 + ((lt3_ == {t}u) ? pr3 : 0.0f) * d3; "
                    + " ".join(f"tot{r}_{t} += (rr == {r}u) ? dt_ : 0.0f;" for r in range(nrows))
                    + " }"
                )
            cm_sb256_acc_str = "\n".join(cm_sb256_acc)

            for csfx, ld in (("", "moe_ld_rt"),):
                acc_decl_c1 = ", ".join(f"acc{r} = 0.0f" for r in range(nrows))
                c1_code = f"""            moe_cf32p_t bf = bp0;
            float {acc_decl_c1};
{_q40_m1_soa_inner(rsrc_list_dn) if tname == "q4_0" else _m1_inner(tname, ld, rsrc_list_dn, sw_pipe=False, use_voff=(tname in ("q5_k", "q6_k")))}
            if (scale_as && sa_mode != 0u) {{ {c1_sa_str} }}
            if (bd && lane == 0u) {{ moe_cptr_t bdp_ = bd + (u64)(u32)expert * bd_nb1; {c1_bd_str} }}
            u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]);
            u32 t0_ = q0_ >> 16, s0_ = q0_ & 0xffffu;

            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
{c1_accum_str}"""

                if bsz == 32:
                    d_decls = " ".join(f"float d{r}_0=0,d{r}_1=0,d{r}_2=0,d{r}_3=0;" for r in range(nrows))
                    cm_code = f"""            u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
            u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
            u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
            moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
            moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
            {d_decls}
            const u32 nblocks = k >> 5;
{_blk32_m4_clean_loop(tname, ld, nrows, lambda r: (f"d{r}_0", f"d{r}_1", f"d{r}_2", f"d{r}_3"), rsrc_list_dn)}
            if (scale_as && sa_mode != 0u) {{
{cm_blk32_sa}
            }}
            if (bd && lane == 0u) {{
                moe_cptr_t bdp_ = bd + (u64)(u32)expert * bd_nb1;
{cm_blk32_bd}
            }}
            u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]), q1_ = uni_u32_(tasks_buf[tbase + 3u]);

            u32 t0_ = q0_ >> 16, t1_ = q1_ >> 16, t2_ = 99u, t3_ = 99u;
            float pr0 = *(moe_cf32p_t)(probs + (u64)(q0_ & 0xffffu) * p_nb1 + (u64)t0_ * p_nb2);
            float pr1 = *(moe_cf32p_t)(probs + (u64)(q1_ & 0xffffu) * p_nb1 + (u64)t1_ * p_nb2);
            float pr2 = 0.0f, pr3 = 0.0f;
            if (cnt > 2u) {{ u32 q2_ = uni_u32_(tasks_buf[tbase + 4u]); t2_ = q2_ >> 16; pr2 = *(moe_cf32p_t)(probs + (u64)(q2_ & 0xffffu) * p_nb1 + (u64)t2_ * p_nb2); }}
            if (cnt > 3u) {{ u32 q3_ = uni_u32_(tasks_buf[tbase + 5u]); t3_ = q3_ >> 16; pr3 = *(moe_cf32p_t)(probs + (u64)(q3_ & 0xffffu) * p_nb1 + (u64)t3_ * p_nb2); }}
{cm_blk32_acc_str}"""
                else:
                    b_setup, hi_off = _sb256_b_info(tname)
                    is_q56 = tname in ("q5_k", "q6_k")
                    dn_stride_decl = f"            const u32 o_c0 = sb * ((kfd_slc & 2u) ? {bby * 4}u : {bby}u);\n            u32 step_o = (kfd_slc & 2u) ? {bby * 8}u : {bby * 2}u; __asm__(\"\" : \"+v\"(step_o));\n" if is_q56 else ""
                    dn_rl_decl = "                const u32 rl_r = (ni0 + rr) & 3u;\n" if is_q56 else ""
                    if tname == "q5_k":
                        dn_voff_init = """                u32 vh_  = o_c0 + ((kfd_slc & 2u) ? (640u + rl_r * 16u) : roff_r);
                u32 vhm_ = o_c0 + pos + ((kfd_slc & 2u) ? (512u + rl_r * 32u) : (roff_r + 16u));
                u32 vq_  = o_c0 + chunk * 32u + pos + ((kfd_slc & 2u) ? (rl_r * 128u) : (roff_r + 48u));\n"""
                        dn_oc_line = ""
                        dn_voff_adv = "                    vh_ += step_o; vhm_ += step_o; vq_ += step_o;\n"
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "", voffs=("vh_", "vhm_", "vq_"))
                    elif tname == "q6_k":
                        dn_voff_init = """                u32 vd_  = o_c0 + ((kfd_slc & 2u) ? (832u + rl_r * 2u)  : (roff_r + 208u));
                u32 vsl_ = o_c0 + h * 8u + seg_lo * 2u + (l0 >> 4) + ((kfd_slc & 2u) ? (768u + rl_r * 16u) : (roff_r + 192u));
                u32 vql_ = o_c0 + h * 64u + p * 32u + l0 + ((kfd_slc & 2u) ? (rl_r * 128u) : roff_r);
                u32 vqh_ = o_c0 + h * 32u + l0 + ((kfd_slc & 2u) ? (512u + rl_r * 64u) : (roff_r + 128u));\n"""
                        dn_oc_line = ""
                        dn_voff_adv = "                    vd_ += step_o; vsl_ += step_o; vql_ += step_o; vqh_ += step_o;\n"
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "", voffs=("vd_", "vsl_", "vql_", "vqh_"))
                    else:
                        dn_voff_init = ""
                        dn_oc_line = f"                    u32 o_c = i_c * {bby}u;\n"
                        dn_voff_adv = ""
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "o_c + roff_r")
                    cm_code = f"""            u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
            u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
            u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
            moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
            moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
            const u32 nblocks = k >> 8;
            const u32 sb = lane >> 4, g16 = lane & 15u;
{dn_stride_decl}{b_setup}            #pragma clang loop unroll(disable)
            for (u32 rr = 0u; rr < {nrows}u; ++rr) {{
                if (ni0 + rr >= n) break;
                const u32 roff_r = rr * a_nb1;
{dn_rl_decl}{dn_voff_init}                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{dn_oc_line}{dn_deq}
{_sb256_dot4_tokens("d0", "d1", "d2", "d3", hi_off)}
{dn_voff_adv}                }}
                if (scale_as && sa_mode != 0u) {{
                    float sv_ = moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + rr, (u64)sa_nb0, (u64)sa_nb1);
                    d0 *= sv_; d1 *= sv_; d2 *= sv_; d3 *= sv_;
                }}
                if (bd && lane == 0u) {{
                    float bv_ = *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(ni0 + rr) * 4u);
                    d0 += bv_; d1 += bv_; d2 += bv_; d3 += bv_;
                }}
                u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]), q1_ = uni_u32_(tasks_buf[tbase + 3u]);

                u32 t0_ = q0_ >> 16, t1_ = q1_ >> 16, t2_ = 99u, t3_ = 99u;
                float pr0 = *(moe_cf32p_t)(probs + (u64)(q0_ & 0xffffu) * p_nb1 + (u64)t0_ * p_nb2);
                float pr1 = *(moe_cf32p_t)(probs + (u64)(q1_ & 0xffffu) * p_nb1 + (u64)t1_ * p_nb2);
                float pr2 = 0.0f, pr3 = 0.0f;
                if (cnt > 2u) {{ u32 q2_ = uni_u32_(tasks_buf[tbase + 4u]); t2_ = q2_ >> 16; pr2 = *(moe_cf32p_t)(probs + (u64)(q2_ & 0xffffu) * p_nb1 + (u64)t2_ * p_nb2); }}
                if (cnt > 3u) {{ u32 q3_ = uni_u32_(tasks_buf[tbase + 5u]); t3_ = q3_ >> 16; pr3 = *(moe_cf32p_t)(probs + (u64)(q3_ & 0xffffu) * p_nb1 + (u64)t3_ * p_nb2); }}
{cm_sb256_acc_str}
            }}"""

                body = f"""    const u32 lane    = LID_X() & 31u;
    const u32 wid     = uni_u32_(LID_X() >> 5);
    const u32 ni0     = uni_u32_((WG_X() * 2u + wid) * {nrows}u);
    if (ni0 >= n) return;
    const u32 m       = m_sa_bne1 & 31u;
    const u32 sa_mode = (m_sa_bne1 >> 5) & 3u;
    const u32 b_ne1   = m_sa_bne1 >> 7;
{has_decls}
    const u32 n_valid = uni_u32_(tasks_buf[1]);
{"" if tname in ("q5_k", "q6_k") else "    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);\n    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);\n"}    const u32 rbytes  = {rbytes_expr(tname)};
{roff_decls}
{tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = 0u; u < n_valid; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        if (m > 4u) {{
            const u32 tb_ = uni_u32_(WG_Y() * 4u);
            bool any_in = ((p0 >> 16) - tb_) < 4u;
            if (!any_in && cnt > 1u) any_in = ((uni_u32_(tasks_buf[tbase + 3u]) >> 16) - tb_) < 4u;
            if (!any_in && cnt > 2u) any_in = ((uni_u32_(tasks_buf[tbase + 4u]) >> 16) - tb_) < 4u;
            if (!any_in && cnt > 3u) any_in = ((uni_u32_(tasks_buf[tbase + 5u]) >> 16) - tb_) < 4u;
            if (!any_in) continue;
        }}
        const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_({'as_row' if tname in ('q5_k', 'q6_k') else 'as + (u64)ni0 * a_nb1'} + (u64)(u32)expert * a_nb2, rbytes_all);
        if (cnt == 1u) {{
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
{c1_code}
        }} else {{
{cm_code}
        }}
    }}
{tot_reds}
    if (lane == 0u) {{
{tot_stores}
    }}
"""
                out.append(emit_kernel(f"k_moe_down_wsum_m{mmax}_{tname}", dn_m4_params + ["u32 kfd_slc"], body,
                                       occ_64_w12 if tname == "iq1_m" else occ_64))

    # =========================================================================
    # SECTION 2D: CORE-5 (q4_k, q5_1, q8_0, q4_0, mxfp4) M=1 & CORE-4 M=2..8
    # =========================================================================
    def m1_r4_inner(tname, ld, rl_exprs=("0u", "(has1 ? 1u : 0u)", "(has2 ? 2u : 0u)", "(has3 ? 3u : 0u)")):
        if tname == "q4_k":
            # Upfront B burst BEFORE single grouped DRAM h0..h3 + q0..q3 burst + upfront blo_s_/bhi_s_
            # + 1-row-at-a-time compute (kills slo0..3/shi0..3 live ranges!) + o_c += step_o (no v_mul in loop!)
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                h0_c = {fn}_so_b128_(ra0, o_c, sh0); h1_c = {fn}_so_b128_(ra1, o_c, sh1);\n"
                f"                h2_c = {fn}_so_b128_(ra2, o_c, sh2); h3_c = {fn}_so_b128_(ra3, o_c, sh3);\n"
                f"                q0_c = {fn}_b128_(ra0, qo_); q1_c = {fn}_b128_(ra1, qo_);\n"
                f"                q2_c = {fn}_b128_(ra2, qo_); q3_c = {fn}_b128_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb      = lane >> 3;
        const u32 g       = lane & 7u;
        const u32 chunk   = g >> 1;
        const u32 half    = g & 1u;
        const u32 q_off   = (is_soa ? 0u : 16u) + chunk * 32u + half * 16u;
        const u32 b_off   = chunk * 64u + half * 16u;
        const u32 sh0 = uni_u32_(is_soa ? (2048u - ({rl_exprs[0]}) * 112u) : 0u);
        const u32 sh1 = uni_u32_(is_soa ? (2048u - ({rl_exprs[1]}) * 112u) : 0u);
        const u32 sh2 = uni_u32_(is_soa ? (2048u - ({rl_exprs[2]}) * 112u) : 0u);
        const u32 sh3 = uni_u32_(is_soa ? (2048u - ({rl_exprs[3]}) * 112u) : 0u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 sc_sh_ = (chunk & 1u) * 16u;
        const u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
        u32 o_c = sb * stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 qo_ = o_c + q_off;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bl2_ = *(moe_cf32x4p_t)(bp_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp_ + 36u);
            f32x4 bh2_ = *(moe_cf32x4p_t)(bp_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp_ + 44u);
            u32x4 h0_c, h1_c, h2_c, h3_c, q0_c, q1_c, q2_c, q3_c;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float blo_s_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                         + (((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3])));
            float bhi_s_ = (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])))
                         + (((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3])));
            #define W13D_Q4K_ONE_(ACC_, H_, Q_) do {{ \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 hi_ = (chunk >= 2u) ? (H_)[3] : (H_)[2]; \\
                    u32 lo_ = (chunk < 2u) ? (H_)[1] : ((chunk == 2u) ? (H_)[2] : (H_)[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    w12_mall_unpack_q45_scales_((H_)[1], (H_)[2], (H_)[3], chunk, sc_sh_, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float slo_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) \\
                           + dot4_u8_f32x4_((Q_)[2] & 0x0f0f0f0fu, bl2_) + dot4_u8_f32x4_((Q_)[3] & 0x0f0f0f0fu, bl3_); \\
                float shi_ = dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_) \\
                           + dot4_u8_f32x4_(((Q_)[2] >> 4) & 0x0f0f0f0fu, bh2_) + dot4_u8_f32x4_(((Q_)[3] >> 4) & 0x0f0f0f0fu, bh3_); \\
                float d_ = fp16_to_f32((u16)(H_)[0]), dm_ = -fp16_to_f32((u16)((H_)[0] >> 16)); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) + dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
            W13D_Q4K_ONE_(acc0, h0_c, q0_c);
            W13D_Q4K_ONE_(acc1, h1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q4K_ONE_(acc2, h2_c, q2_c);
            W13D_Q4K_ONE_(acc3, h3_c, q3_c);
            #undef W13D_Q4K_ONE_
            o_c += step_o;
        }}"""
        if tname == "q5_1":
            r0, r1, r2, r3 = rl_exprs
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                h0_c = {fn}_so_b64_(ra0, o_h, sh0); h1_c = {fn}_so_b64_(ra1, o_h, sh1);\n"
                f"                h2_c = {fn}_so_b64_(ra2, o_h, sh2); h3_c = {fn}_so_b64_(ra3, o_h, sh3);\n"
                f"                q0_c = {fn}_b64_(ra0, qo_); q1_c = {fn}_b64_(ra1, qo_);\n"
                f"                q2_c = {fn}_b64_(ra2, qo_); q3_c = {fn}_b64_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sh0 = uni_u32_(is_soa ? (512u - ({r0}) * 16u) : 0u);
        const u32 sh1 = uni_u32_(is_soa ? (512u - ({r1}) * 16u) : 0u);
        const u32 sh2 = uni_u32_(is_soa ? (512u - ({r2}) * 16u) : 0u);
        const u32 sh3 = uni_u32_(is_soa ? (512u - ({r3}) * 16u) : 0u);
        u32 o_h = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (8u + half * 8u);
        const u32 step_o = uni_u32_(is_soa ? 6144u : 384u);
        const u32 qh_lo   = half * 8u;
        const u32 qh_hi   = 16u + half * 8u;
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_h + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);
            u32x2 h0_c, h1_c, h2_c, h3_c, q0_c, q1_c, q2_c, q3_c;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = ((bl0_[0] + bl0_[1]) + (bl0_[2] + bl0_[3]))
                        + ((bl1_[0] + bl1_[1]) + (bl1_[2] + bl1_[3]))
                        + ((bh0_[0] + bh0_[1]) + (bh0_[2] + bh0_[3]))
                        + ((bh1_[0] + bh1_[1]) + (bh1_[2] + bh1_[3]));
            #define W13D_Q51_ONE_(ACC_, H_, Q_) do {{ \\
                u32 hlo_ = (H_)[1] >> qh_lo; \\
                u32 hhi_ = (H_)[1] >> qh_hi; \\
                float p_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), bl0_) \\
                         + dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), bh0_) \\
                         + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                         + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                (ACC_) += fp16_to_f32((u16)(H_)[0]) * p_ + fp16_to_f32((u16)((H_)[0] >> 16)) * bsum_; \\
            }} while (0)
            W13D_Q51_ONE_(acc0, h0_c, q0_c);
            W13D_Q51_ONE_(acc1, h1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q51_ONE_(acc2, h2_c, q2_c);
            W13D_Q51_ONE_(acc3, h3_c, q3_c);
            #undef W13D_Q51_ONE_
            o_h += step_o;
        }}"""
        if tname == "q8_0":
            ld_dq = _moe_dlc_grp(lambda fn: (
                f"                d0_c = {fn}_so_b16_(ra0, o_d, sd0); d1_c = {fn}_so_b16_(ra1, o_d, sd1);\n"
                f"                d2_c = {fn}_so_b16_(ra2, o_d, sd2); d3_c = {fn}_so_b16_(ra3, o_d, sd3);\n"
                f"                q0_c = {fn}_b128_(ra0, qo_); q1_c = {fn}_b128_(ra1, qo_);\n"
                f"                q2_c = {fn}_b128_(ra2, qo_); q3_c = {fn}_b128_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (1024u - ({rl_exprs[0]}) * 60u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (1024u - ({rl_exprs[1]}) * 60u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (1024u - ({rl_exprs[2]}) * 60u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (1024u - ({rl_exprs[3]}) * 60u) : 0u);
        u32 o_d = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + half * 16u) : (bi_l * 34u + 2u + half * 16u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 8704u : 544u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_d + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 16u;
            f32x4 v0_ = *(moe_cf32x4p_t)(bp_ + 0u), v1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 v2_ = *(moe_cf32x4p_t)(bp_ + 8u), v3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            u16 d0_c, d1_c, d2_c, d3_c;
            u32x4 q0_c, q1_c, q2_c, q3_c;
{ld_dq}
            __builtin_amdgcn_sched_barrier(0);
            float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                  + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
            #define W13D_Q8_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] ^ 0x80808080u, v0_) \\
                         + dot4_u8_f32x4_((Q_)[1] ^ 0x80808080u, v1_) \\
                         + dot4_u8_f32x4_((Q_)[2] ^ 0x80808080u, v2_) \\
                         + dot4_u8_f32x4_((Q_)[3] ^ 0x80808080u, v3_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - b128_); \\
            }} while (0)
            W13D_Q8_ONE_(acc0, d0_c, q0_c);
            W13D_Q8_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_ONE_(acc2, d2_c, q2_c);
            W13D_Q8_ONE_(acc3, d3_c, q3_c);
            #undef W13D_Q8_ONE_
            o_d += step_o;
        }}"""
        if tname == "q4_0":
            def _ld_q40(sfx, o_e, ind):
                return (
                    f"{ind}u16 d0_{sfx}, d1_{sfx}, d2_{sfx}, d3_{sfx};\n"
                    f"{ind}u32x2 q0_{sfx}, q1_{sfx}, q2_{sfx}, q3_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    d0_{sfx} = {fn}_so_b16_(ra0, {o_e}, sd0); d1_{sfx} = {fn}_so_b16_(ra1, {o_e}, sd1);\n"
                        f"{ind}    d2_{sfx} = {fn}_so_b16_(ra2, {o_e}, sd2); d3_{sfx} = {fn}_so_b16_(ra3, {o_e}, sd3);\n"
                        f"{ind}    q0_{sfx} = {fn}_b64_(ra0, _qo_{sfx}); q1_{sfx} = {fn}_b64_(ra1, _qo_{sfx});\n"
                        f"{ind}    q2_{sfx} = {fn}_b64_(ra2, _qo_{sfx}); q3_{sfx} = {fn}_b64_(ra3, _qo_{sfx});"
                    ), ind)
                )
            ld_b = """            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""
            comp = """            float bsum_ = 8.0f * (((bl0_[0] + bl0_[1]) + (bl0_[2] + bl0_[3]))
                                + ((bl1_[0] + bl1_[1]) + (bl1_[2] + bl1_[3]))
                                + ((bh0_[0] + bh0_[1]) + (bh0_[2] + bh0_[3]))
                                + ((bh1_[0] + bh1_[1]) + (bh1_[2] + bh1_[3])));
            #define W13D_Q40_ONE_(ACC_, D_, Q_) do { \\
                float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) \\
                         + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                         + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) \\
                         + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
            } while (0)
            W13D_Q40_ONE_(acc0, d0_c, q0_c);
            W13D_Q40_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q40_ONE_(acc2, d2_c, q2_c);
            W13D_Q40_ONE_(acc3, d3_c, q3_c);
            #undef W13D_Q40_ONE_"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (512u - ({rl_exprs[0]}) * 28u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (512u - ({rl_exprs[1]}) * 28u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (512u - ({rl_exprs[2]}) * 28u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (512u - ({rl_exprs[3]}) * 28u) : 0u);
        const u32 o_d0    = is_soa ? ((bi_l >> 1) * 576u + sub * 2u) : (bi_l * 18u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 576u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d0;
        const u32 step_o  = uni_u32_(is_soa ? 4608u : 288u);
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = o_d0;
{_ld_q40("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                // vmcnt FIFO: B_curr BEFORE A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
{_ld_q40("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; o_c = o_n; d0_c = d0_n; d1_c = d1_n; d2_c = d2_n; d3_c = d3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
{ld_b}
{comp}
            }}
        }}
        u32 o_t = o_d0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b}
{_ld_q40("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
            o_t += step_o;
        }}"""
        # mxfp4
        def _ld_mx4(sfx, o_e, ind):
            return (
                f"{ind}u8 e0_{sfx}, e1_{sfx}, e2_{sfx}, e3_{sfx};\n"
                f"{ind}u32x2 q0_{sfx}, q1_{sfx}, q2_{sfx}, q3_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    e0_{sfx} = {fn}_so_b8_(ra0, {o_e}, se0); e1_{sfx} = {fn}_so_b8_(ra1, {o_e}, se1);\n"
                    f"{ind}    e2_{sfx} = {fn}_so_b8_(ra2, {o_e}, se2); e3_{sfx} = {fn}_so_b8_(ra3, {o_e}, se3);\n"
                    f"{ind}    q0_{sfx} = {fn}_b64_(ra0, _qo_{sfx}); q1_{sfx} = {fn}_b64_(ra1, _qo_{sfx});\n"
                    f"{ind}    q2_{sfx} = {fn}_b64_(ra2, _qo_{sfx}); q3_{sfx} = {fn}_b64_(ra3, _qo_{sfx});"
                ), ind)
            )
        ld_b = """            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""
        comp = """            #define W13D_MXFP4_ONE_(ACC_, E_, Q_) do { \\
                float s0_ = 0.0f, s1_ = 0.0f; \\
                moe_fp4_dot4_lo_((Q_)[0], bl0_, &s0_, &s1_); \\
                moe_fp4_dot4_hi_((Q_)[0], bh0_, &s0_, &s1_); \\
                moe_fp4_dot4_lo_((Q_)[1], bl1_, &s0_, &s1_); \\
                moe_fp4_dot4_hi_((Q_)[1], bh1_, &s0_, &s1_); \\
                (ACC_) += e8m0_half(E_) * (s0_ + s1_); \\
            } while (0)
            W13D_MXFP4_ONE_(acc0, e0_c, q0_c);
            W13D_MXFP4_ONE_(acc1, e1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_MXFP4_ONE_(acc2, e2_c, q2_c);
            W13D_MXFP4_ONE_(acc3, e3_c, q3_c);
            #undef W13D_MXFP4_ONE_"""
        return f"""
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 se0 = uni_u32_(is_soa ? (128u - ({rl_exprs[0]}) * 30u) : 0u);
        const u32 se1 = uni_u32_(is_soa ? (128u - ({rl_exprs[1]}) * 30u) : 0u);
        const u32 se2 = uni_u32_(is_soa ? (128u - ({rl_exprs[2]}) * 30u) : 0u);
        const u32 se3 = uni_u32_(is_soa ? (128u - ({rl_exprs[3]}) * 30u) : 0u);
        const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + 1u + half * 8u)) - o_e0;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = o_e0;
{_ld_mx4("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                // vmcnt FIFO: B_curr BEFORE A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
{_ld_mx4("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; o_c = o_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
{ld_b}
{comp}
            }}
        }}
        u32 o_t = o_e0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b}
{_ld_mx4("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
            o_t += step_o;
        }}"""

    rbytes_map = {
        "q4_k": "(k >> 8) * 144u",
        "q5_1": "(k >> 5) * 24u",
        "q8_0": "(k >> 5) * 34u",
        "q4_0": "(k >> 5) * 18u",
        "mxfp4": "(k >> 5) * 17u",
    }

    # =========================================================================
    # 1. DECODE M=1 FUSED MoE GATE + UP + (OPTIONAL BIAS) + ALL-GLU (2 rows/wave = 4 weight rows!)
    # =========================================================================
    core_glu_m1_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 glu_op",
        "float alpha", "float limit",
        "u64 ids_nb0", "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u64 bg_nb1", "u64 bu_nb1",
    ]
    for tname in ("q4_k", "q5_1", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname == "q8_0":
                ld_ag = _moe_dlc_grp(lambda fn: (
                    f"                d0_ = {fn}_so_b16_(rg0, o_d, sd0); d1_ = {fn}_so_b16_(rg1, o_d, sd1);\n"
                    f"                d2_ = {fn}_so_b16_(rg2, o_d, sd2); d3_ = {fn}_so_b16_(rg3, o_d, sd3);\n"
                    f"                q0_ = {fn}_b128_(rg0, qo_); q1_ = {fn}_b128_(rg1, qo_);\n"
                    f"                q2_ = {fn}_b128_(rg2, qo_); q3_ = {fn}_b128_(rg3, qo_);"
                ), "            ")
                ld_au = _moe_dlc_grp(lambda fn: (
                    f"                d0_ = {fn}_so_b16_(ru0, o_d, sd0); d1_ = {fn}_so_b16_(ru1, o_d, sd1);\n"
                    f"                d2_ = {fn}_so_b16_(ru2, o_d, sd2); d3_ = {fn}_so_b16_(ru3, o_d, sd3);\n"
                    f"                q0_ = {fn}_b128_(ru0, qo_); q1_ = {fn}_b128_(ru1, qo_);\n"
                    f"                q2_ = {fn}_b128_(ru2, qo_); q3_ = {fn}_b128_(ru3, qo_);"
                ), "            ")
                body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 n4   = (n + 3u) >> 2;
    const u64 total = (u64)n4 * n_slots;
    const u64 wave  = (u64)WG_X() * 2u + wid;
    if (wave >= total) return;
    u32 t = uni_u32_((u32)wave);
    const u32 ni0  = uni_u32_((t % n4) * 4u);
    const u32 slot = uni_u32_(t / n4);
    const bool has1 = (ni0 + 1u < n), has2 = (ni0 + 2u < n), has3 = (ni0 + 3u < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (expert >= 0) {{
        const u32 rbytes = {rbytes_map["q8_0"]};
        const u32 rb_r   = is_soa ? (rbytes * 16u) : rbytes;
        const u32 rl0    = uni_u32_(ni0 & 15u);
        const u32 rl1    = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 rl2    = uni_u32_(has2 ? (rl0 + 2u) : rl0);
        const u32 rl3    = uni_u32_(has3 ? (rl0 + 3u) : rl0);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        moe_cptr_t ag0p = ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t au0p = au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t rg0 = moe_buf_rsrc_(is_soa ? (ag0p + rl0 * 64u) : ag0p, is_soa ? (rb_r - rl0 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg1 = moe_buf_rsrc_(is_soa ? (ag0p + rl1 * 64u) : (has1 ? (ag0p + ag_nb1)      : ag0p), is_soa ? (rb_r - rl1 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg2 = moe_buf_rsrc_(is_soa ? (ag0p + rl2 * 64u) : (has2 ? (ag0p + ag_nb1 * 2u) : ag0p), is_soa ? (rb_r - rl2 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg3 = moe_buf_rsrc_(is_soa ? (ag0p + rl3 * 64u) : (has3 ? (ag0p + ag_nb1 * 3u) : ag0p), is_soa ? (rb_r - rl3 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru0 = moe_buf_rsrc_(is_soa ? (au0p + rl0 * 64u) : au0p, is_soa ? (rb_r - rl0 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru1 = moe_buf_rsrc_(is_soa ? (au0p + rl1 * 64u) : (has1 ? (au0p + au_nb1)      : au0p), is_soa ? (rb_r - rl1 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru2 = moe_buf_rsrc_(is_soa ? (au0p + rl2 * 64u) : (has2 ? (au0p + au_nb1 * 2u) : au0p), is_soa ? (rb_r - rl2 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru3 = moe_buf_rsrc_(is_soa ? (au0p + rl3 * 64u) : (has3 ? (au0p + au_nb1 * 3u) : au0p), is_soa ? (rb_r - rl3 * 64u) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (1024u - rl0 * 60u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (1024u - rl1 * 60u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (1024u - rl2 * 60u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (1024u - rl3 * 60u) : 0u);
        u32 o_d = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + half * 16u) : (bi_l * 34u + 2u + half * 16u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 8704u : 544u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_d + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 16u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            u16 d0_, d1_, d2_, d3_;
            u32x4 q0_, q1_, q2_, q3_;
{ld_ag}
            __builtin_amdgcn_sched_barrier(0);
            float bsum128_ = 128.0f * (((b0_[0]+b0_[1]+b0_[2]+b0_[3]) + (b1_[0]+b1_[1]+b1_[2]+b1_[3]))
                                     + ((b2_[0]+b2_[1]+b2_[2]+b2_[3]) + (b3_[0]+b3_[1]+b3_[2]+b3_[3])));
            #define W13D_Q8_GLU_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] ^ 0x80808080u, b0_) \\
                         + dot4_u8_f32x4_((Q_)[1] ^ 0x80808080u, b1_) \\
                         + dot4_u8_f32x4_((Q_)[2] ^ 0x80808080u, b2_) \\
                         + dot4_u8_f32x4_((Q_)[3] ^ 0x80808080u, b3_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum128_); \\
            }} while (0)
            W13D_Q8_GLU_ONE_(g0, d0_, q0_);
            W13D_Q8_GLU_ONE_(g1, d1_, q1_);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(g2, d2_, q2_);
            W13D_Q8_GLU_ONE_(g3, d3_, q3_);
{ld_au}
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(u0, d0_, q0_);
            W13D_Q8_GLU_ONE_(u1, d1_, q1_);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(u2, d2_, q2_);
            W13D_Q8_GLU_ONE_(u3, d3_, q3_);
            #undef W13D_Q8_GLU_ONE_
            o_d += step_o;
        }}
    }}
    float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
    moe_warp_sum4_dpp_(&sg0, &sg1, &sg2, &sg3, g0, g1, g2, g3);
    moe_warp_sum4_dpp_(&su0, &su1, &su2, &su3, u0, u1, u2, u3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 1u) * 4u);
                if (has2) sg2 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 2u) * 4u);
                if (has3) sg3 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 3u) * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)(ni0 + 1u) * 4u);
                if (has2) su2 += *(moe_cf32p_t)(bup + (u64)(ni0 + 2u) * 4u);
                if (has3) su3 += *(moe_cf32p_t)(bup + (u64)(ni0 + 3u) * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)(ni0 + 1u) * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
            if (has2) *(moe_f32p_t)(c + (u64)(ni0 + 2u) * c_nb0 + s_off) = glu_eval_(sg2, su2, glu_op, alpha, limit);
            if (has3) *(moe_f32p_t)(c + (u64)(ni0 + 3u) * c_nb0 + s_off) = glu_eval_(sg3, su3, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)(ni0 + 1u) * c_nb0 + s_off) = zv;
            if (has2) *(moe_f32p_t)(c + (u64)(ni0 + 2u) * c_nb0 + s_off) = zv;
            if (has3) *(moe_f32p_t)(c + (u64)(ni0 + 3u) * c_nb0 + s_off) = zv;
        }}
    }}
"""
                out.append(emit_kernel(f"k_moe_glu_m1_{tname}", core_glu_m1_params + ["u32 kfd_slc"], body, occ_64_w12))
                continue
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 n2   = (n + 1u) >> 1;
    const u64 total = (u64)n2 * n_slots;
    const u64 wave  = (u64)WG_X() * 2u + wid;
    if (wave >= total) return;
    u32 t = uni_u32_((u32)wave);
    const u32 ni0  = uni_u32_((t % n2) * 2u);
    const u32 slot = uni_u32_(t / n2);
    const u32 ni1  = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
        const u32 rbytes = {rbytes_map[tname]};
        const u32 rl0 = uni_u32_(ni0 & {3 if tname == "mxfp4" else 15}u);
        const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 qst = {128 if tname == "q4_k" else (64 if tname == "q8_0" else 32)}u;
        const u32 ni_base = is_soa ? (ni0 & ~{3 if tname == "mxfp4" else 15}u) : ni0;
        const u32 rb_r = is_soa ? (rbytes * {4 if tname == "mxfp4" else 16}u) : rbytes;
        moe_cptr_t g0p = ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t u0p = au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(is_soa ? (g0p + rl0 * qst) : g0p, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(is_soa ? (g0p + rl1 * qst) : (has1 ? (g0p + ag_nb1) : g0p), is_soa ? (rb_r - rl1 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(is_soa ? (u0p + rl0 * qst) : u0p, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(is_soa ? (u0p + rl1 * qst) : (has1 ? (u0p + au_nb1) : u0p), is_soa ? (rb_r - rl1 * qst) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{m1_r4_inner(tname, ld, ("rl0", "rl1", "rl0", "rl1"))}
    }}
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m1_{tname}", core_glu_m1_params + ["u32 kfd_slc"], body,
                                   occ_64_w16 if tname in ("q8_0", "q5_1") else occ_64_w12))

    # =========================================================================
    # 2. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE GATE + UP + (BIAS) + ALL-GLU
    # =========================================================================
    core_glu_m4_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 bg_nb1", "u64 bu_nb1",
    ]
    pair_ptrs_w13d = r"""
    const u32 t0_ = p0 >> 16, s0_ = p0 & 0xffffu;
    const u32 t1_ = p1 >> 16, s1_ = p1 & 0xffffu;
    const u32 t2_ = p2 >> 16, s2_ = p2 & 0xffffu;
    const u32 t3_ = p3 >> 16, s3_ = p3 & 0xffffu;
    moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s0_ % b_ne1)) * b_nb1 + (u64)t0_ * b_nb2);
    moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s1_ % b_ne1)) * b_nb1 + (u64)t1_ * b_nb2);
    moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s2_ % b_ne1)) * b_nb1 + (u64)t2_ * b_nb2);
    moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s3_ % b_ne1)) * b_nb1 + (u64)t3_ * b_nb2);
"""

    def m4_glu_loop(tname, ld, is_multi):
        # cnt==1: 1-step SW-pipelined with B-before-A_next FIFO + grouped use_dlc (full FP32)
        # cnt>=2: dequant weights ONCE into f16x2 + v_dot2_f32_f16 across all 4 tokens (<=96 VGPRs!)
        if tname == "q4_k":
            if not is_multi:
                def _ld_q4k_gu(sfx, o_e, ind):
                    return (
                        f"{ind}u32x4 hg_{sfx}, qg_{sfx}, hu_{sfx}, qu_{sfx};\n"
                        f"{ind}u32 _qo_{sfx} = ({o_e}) + q_off;\n"
                        + _moe_dlc_grp(lambda fn: (
                            f"{ind}    hg_{sfx} = {fn}_so_b128_(rg, {o_e}, soff_h); qg_{sfx} = {fn}_so_b128_(rg, _qo_{sfx}, soff_q);\n"
                            f"{ind}    hu_{sfx} = {fn}_so_b128_(ru, {o_e}, soff_h); qu_{sfx} = {fn}_so_b128_(ru, _qo_{sfx}, soff_q);"
                        ), ind)
                    )
                ld_b1 = """                u32 kb_ = i_c * 256u + b_off;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bl2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 36u);
                f32x4 bh2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 44u);"""
                comp1 = """                u32 gsc0_, gsc1_, gm0_, gm1_, usc0_, usc1_, um0_, um1_;
                if (is_soa) {
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                    u32 ghi_ = (chunk >= 2u) ? hg_c[3] : hg_c[2];
                    u32 glo_ = (chunk < 2u) ? hg_c[1] : ((chunk == 2u) ? hg_c[2] : hg_c[3]);
                    u32 gpk_ = __builtin_amdgcn_alignbit(ghi_, glo_, soa_sh_);
                    gsc0_ = gpk_ & 63u; gm0_ = (gpk_ >> 6u) & 63u; gsc1_ = (gpk_ >> 12u) & 63u; gm1_ = (gpk_ >> 18u) & 63u;
                    u32 uhi_ = (chunk >= 2u) ? hu_c[3] : hu_c[2];
                    u32 ulo_ = (chunk < 2u) ? hu_c[1] : ((chunk == 2u) ? hu_c[2] : hu_c[3]);
                    u32 upk_ = __builtin_amdgcn_alignbit(uhi_, ulo_, soa_sh_);
                    usc0_ = upk_ & 63u; um0_ = (upk_ >> 6u) & 63u; usc1_ = (upk_ >> 12u) & 63u; um1_ = (upk_ >> 18u) & 63u;
                } else {
                    w12_mall_unpack_q45_scales_(hg_c[1], hg_c[2], hg_c[3], chunk, sc_sh, &gsc0_, &gsc1_, &gm0_, &gm1_);
                    w12_mall_unpack_q45_scales_(hu_c[1], hu_c[2], hu_c[3], chunk, sc_sh, &usc0_, &usc1_, &um0_, &um1_);
                }
                float gd_ = fp16_to_f32((u16)hg_c[0]), gdm_ = -fp16_to_f32((u16)(hg_c[0] >> 16));
                float ud_ = fp16_to_f32((u16)hu_c[0]), udm_ = -fp16_to_f32((u16)(hu_c[0] >> 16));
                float bls_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                           + ((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3]));
                float gls_ = dot4_u8_f32x4_(qg_c[0]&0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(qg_c[1]&0x0f0f0f0fu, bl1_)
                           + dot4_u8_f32x4_(qg_c[2]&0x0f0f0f0fu, bl2_) + dot4_u8_f32x4_(qg_c[3]&0x0f0f0f0fu, bl3_);
                float uls_ = dot4_u8_f32x4_(qu_c[0]&0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(qu_c[1]&0x0f0f0f0fu, bl1_)
                           + dot4_u8_f32x4_(qu_c[2]&0x0f0f0f0fu, bl2_) + dot4_u8_f32x4_(qu_c[3]&0x0f0f0f0fu, bl3_);
                g0 += (gd_ * (float)gsc0_) * gls_ + (gdm_ * (float)gm0_) * bls_;
                u0 += (ud_ * (float)usc0_) * uls_ + (udm_ * (float)um0_) * bls_;
                __builtin_amdgcn_sched_barrier(0);
                float bhs_ = ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))
                           + ((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3]));
                float ghs_ = dot4_u8_f32x4_((qg_c[0]>>4)&0x0f0f0f0fu, bh0_) + dot4_u8_f32x4_((qg_c[1]>>4)&0x0f0f0f0fu, bh1_)
                           + dot4_u8_f32x4_((qg_c[2]>>4)&0x0f0f0f0fu, bh2_) + dot4_u8_f32x4_((qg_c[3]>>4)&0x0f0f0f0fu, bh3_);
                float uhs_ = dot4_u8_f32x4_((qu_c[0]>>4)&0x0f0f0f0fu, bh0_) + dot4_u8_f32x4_((qu_c[1]>>4)&0x0f0f0f0fu, bh1_)
                           + dot4_u8_f32x4_((qu_c[2]>>4)&0x0f0f0f0fu, bh2_) + dot4_u8_f32x4_((qu_c[3]>>4)&0x0f0f0f0fu, bh3_);
                g0 += (gd_ * (float)gsc1_) * ghs_ + (gdm_ * (float)gm1_) * bhs_;
                u0 += (ud_ * (float)usc1_) * uhs_ + (udm_ * (float)um1_) * bhs_;"""
                return f"""
        const u32 nblocks = k >> 8;
        const u32 nsteps  = nblocks >> 2;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        const u32 soff_h = uni_u32_(is_soa ? (2048u + rl * 16u) : 0u);
        const u32 soff_q = uni_u32_(is_soa ? (rl * 128u) : 16u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 rb_r   = nblocks * stride;
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 i_c = sb, o_c = i_c * stride;
{_ld_q4k_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 i_n = s * 4u + sb, o_n = o_c + step_o;
{_ld_q4k_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                i_c = i_n; o_c = o_n; hg_c = hg_n; qg_c = qg_n; hu_c = hu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        {{
            u32 i_c = (nsteps << 2) + sb;
            if (i_c < nblocks) {{
                u32 o_c = i_c * stride;
{ld_b1}
{_ld_q4k_gu("c", "o_c", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            # cnt >= 2: single grouped use_dlc burst + two-pass LOW/HIGH dequant-ONCE + v_dot2_f32_f16 (<=85 VGPRs!)
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                hg = {fn}_so_b128_(rg, o0, soff_h); qg = {fn}_so_b128_(rg, qo_, soff_q);\n"
                f"                hu = {fn}_so_b128_(ru, o0, soff_h); qu = {fn}_so_b128_(ru, qo_, soff_q);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        const u32 soff_h = uni_u32_(is_soa ? (2048u + rl * 16u) : 0u);
        const u32 soff_q = uni_u32_(is_soa ? (rl * 128u) : 16u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 rb_r   = nblocks * stride;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        u32 o0 = sb * stride;
        #pragma clang loop unroll(disable)
        for (u32 i0 = sb; i0 < nblocks; i0 += 4u) {{
            u32 qo_ = o0 + q_off, kb = i0 * 256u + b_off;
            // Issue w=0 LOW B BEFORE single grouped DRAM hg, qg, hu, qu burst!
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
            u32x4 qg, qu, hg, hu;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float gl0_=0, gl1_=0, gl2_=0, gl3_=0, ul0_=0, ul1_=0, ul2_=0, ul3_=0;
            float bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4G_Q4K_W_(QGW_, QUW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QGW_), nb_, &wa_, &wb_); \\
                gl0_=moe_dot2_(wa_,b0a_,gl0_); gl0_=moe_dot2_(wb_,b0b_,gl0_); \\
                gl1_=moe_dot2_(wa_,b1a_,gl1_); gl1_=moe_dot2_(wb_,b1b_,gl1_); \\
                gl2_=moe_dot2_(wa_,b2a_,gl2_); gl2_=moe_dot2_(wb_,b2b_,gl2_); \\
                gl3_=moe_dot2_(wa_,b3a_,gl3_); gl3_=moe_dot2_(wb_,b3b_,gl3_); \\
                moe_u8x4_f16x2_((QUW_), nb_, &wa_, &wb_); \\
                ul0_=moe_dot2_(wa_,b0a_,ul0_); ul0_=moe_dot2_(wb_,b0b_,ul0_); \\
                ul1_=moe_dot2_(wa_,b1a_,ul1_); ul1_=moe_dot2_(wb_,b1b_,ul1_); \\
                ul2_=moe_dot2_(wa_,b2a_,ul2_); ul2_=moe_dot2_(wb_,b2b_,ul2_); \\
                ul3_=moe_dot2_(wa_,b3a_,ul3_); ul3_=moe_dot2_(wb_,b3b_,ul3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_Q4K_W_(qg[0] & 0x0f0f0f0fu, qu[0] & 0x0f0f0f0fu, b0_, b1_, b2_, b3_);
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q4K_W_(qg[w_] & 0x0f0f0f0fu, qu[w_] & 0x0f0f0f0fu, w0_, w1_, w2_, w3_);
            }}
            u32 gsc0_, gsc1_, gm0_, gm1_, usc0_, usc1_, um0_, um1_;
            if (is_soa) {{
                u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                u32 ghi_ = (chunk >= 2u) ? hg[3] : hg[2];
                u32 glo_ = (chunk < 2u) ? hg[1] : ((chunk == 2u) ? hg[2] : hg[3]);
                u32 gpk_ = __builtin_amdgcn_alignbit(ghi_, glo_, soa_sh_);
                gsc0_ = gpk_ & 63u; gm0_ = (gpk_ >> 6u) & 63u; gsc1_ = (gpk_ >> 12u) & 63u; gm1_ = (gpk_ >> 18u) & 63u;
                u32 uhi_ = (chunk >= 2u) ? hu[3] : hu[2];
                u32 ulo_ = (chunk < 2u) ? hu[1] : ((chunk == 2u) ? hu[2] : hu[3]);
                u32 upk_ = __builtin_amdgcn_alignbit(uhi_, ulo_, soa_sh_);
                usc0_ = upk_ & 63u; um0_ = (upk_ >> 6u) & 63u; usc1_ = (upk_ >> 12u) & 63u; um1_ = (upk_ >> 18u) & 63u;
            }} else {{
                w12_mall_unpack_q45_scales_(hg[1], hg[2], hg[3], chunk, sc_sh, &gsc0_, &gsc1_, &gm0_, &gm1_);
                w12_mall_unpack_q45_scales_(hu[1], hu[2], hu[3], chunk, sc_sh, &usc0_, &usc1_, &um0_, &um1_);
            }}
            float gd_ = fp16_to_f32((u16)hg[0]), gdm_ = -fp16_to_f32((u16)(hg[0] >> 16));
            float ud_ = fp16_to_f32((u16)hu[0]), udm_ = -fp16_to_f32((u16)(hu[0] >> 16));
            {{
                float gd0_=gd_*(float)gsc0_, gn0_=gdm_*(float)gm0_, ud0_=ud_*(float)usc0_, un0_=udm_*(float)um0_;
                g0 += gd0_*gl0_ + gn0_*bs0_; g1 += gd0_*gl1_ + gn0_*bs1_; g2 += gd0_*gl2_ + gn0_*bs2_; g3 += gd0_*gl3_ + gn0_*bs3_;
                u0 += ud0_*ul0_ + un0_*bs0_; u1 += ud0_*ul1_ + un0_*bs1_; u2 += ud0_*ul2_ + un0_*bs2_; u3 += ud0_*ul3_ + un0_*bs3_;
            }}
            gl0_=0; gl1_=0; gl2_=0; gl3_=0; ul0_=0; ul1_=0; ul2_=0; ul3_=0; bs0_=0; bs1_=0; bs2_=0; bs3_=0;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + 32u + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q4K_W_((qg[w_] >> 4) & 0x0f0f0f0fu, (qu[w_] >> 4) & 0x0f0f0f0fu, w0_, w1_, w2_, w3_);
            }}
            #undef M4G_Q4K_W_
            {{
                float gd1_=gd_*(float)gsc1_, gn1_=gdm_*(float)gm1_, ud1_=ud_*(float)usc1_, un1_=udm_*(float)um1_;
                g0 += gd1_*gl0_ + gn1_*bs0_; g1 += gd1_*gl1_ + gn1_*bs1_; g2 += gd1_*gl2_ + gn1_*bs2_; g3 += gd1_*gl3_ + gn1_*bs3_;
                u0 += ud1_*ul0_ + un1_*bs0_; u1 += ud1_*ul1_ + un1_*bs1_; u2 += ud1_*ul2_ + un1_*bs2_; u3 += ud1_*ul3_ + un1_*bs3_;
            }}
            o0 += step_o;
        }}"""

        if tname == "q5_1":
            def _ld_q51_gu(sfx, o_e, ind):
                return (
                    f"{ind}u32x2 hg_{sfx}, qg_{sfx}, hu_{sfx}, qu_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    hg_{sfx} = {fn}_so_b64_(rg, {o_e}, soff_h); qg_{sfx} = {fn}_so_b64_(rg, _qo_{sfx}, soff_q);\n"
                        f"{ind}    hu_{sfx} = {fn}_so_b64_(ru, {o_e}, soff_h); qu_{sfx} = {fn}_so_b64_(ru, _qo_{sfx}, soff_q);"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
                comp1 = """                float bsum_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                            + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]));
                u32 ghlo_ = hg_c[1] >> qh_lo, ghhi_ = hg_c[1] >> qh_hi;
                u32 uhlo_ = hu_c[1] >> qh_lo, uhhi_ = hu_c[1] >> qh_hi;
                g0 += fp16_to_f32((u16)hg_c[0]) * (dot4_u8_f32x4_((qg_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo_), bl0_)
                    + dot4_u8_f32x4_(((qg_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi_), bh0_)
                    + dot4_u8_f32x4_((qg_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo_>>4), bl1_)
                    + dot4_u8_f32x4_(((qg_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi_>>4), bh1_)) + fp16_to_f32((u16)(hg_c[0]>>16)) * bsum_;
                u0 += fp16_to_f32((u16)hu_c[0]) * (dot4_u8_f32x4_((qu_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo_), bl0_)
                    + dot4_u8_f32x4_(((qu_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi_), bh0_)
                    + dot4_u8_f32x4_((qu_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo_>>4), bl1_)
                    + dot4_u8_f32x4_(((qu_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi_>>4), bh1_)) + fp16_to_f32((u16)(hu_c[0]>>16)) * bsum_;"""
                return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_h  = uni_u32_(is_soa ? (512u + rl * 16u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 8u);
        const u32 o_h0    = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (half * 8u);
        const u32 step_o  = uni_u32_(is_soa ? 6144u : 384u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 384u : 24u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_h0;
{_ld_q51_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_q51_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; hg_c = hg_n; qg_c = qg_n; hu_c = hu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_h0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_q51_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_h  = uni_u32_(is_soa ? (512u + rl * 16u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 8u);
        u32 off = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (half * 8u);
        const u32 step_o  = uni_u32_(is_soa ? 6144u : 384u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 384u : 24u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q51_gu("c", "off", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float gd = fp16_to_f32((u16)hg_c[0]), gm = fp16_to_f32((u16)(hg_c[0] >> 16));
            float ud = fp16_to_f32((u16)hu_c[0]), um = fp16_to_f32((u16)(hu_c[0] >> 16));
            u32 ghlo = hg_c[1] >> qh_lo, ghhi = hg_c[1] >> qh_hi;
            u32 uhlo = hu_c[1] >> qh_lo, uhhi = hu_c[1] >> qh_hi;
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0;
            float bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4G_Q51_C_(GW_, UW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((GW_), nb_, &wa_, &wb_); \\
                gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
                gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
                gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
                gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
                moe_u8x4_f16x2_((UW_), nb_, &wa_, &wb_); \\
                us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
                us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
                us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
                us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_Q51_C_((qg_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo), (qu_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo), b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_(((qg_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi), ((qu_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_((qg_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo>>4), (qu_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo>>4), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_(((qg_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi>>4), ((qu_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi>>4), w0_, w1_, w2_, w3_);
            }}
            #undef M4G_Q51_C_
            g0 += gd*gs0_ + gm*bs0_; g1 += gd*gs1_ + gm*bs1_; g2 += gd*gs2_ + gm*bs2_; g3 += gd*gs3_ + gm*bs3_;
            u0 += ud*us0_ + um*bs0_; u1 += ud*us1_ + um*bs1_; u2 += ud*us2_ + um*bs2_; u3 += ud*us3_ + um*bs3_;
            off += step_o;
        }}"""

        if tname == "q8_0":
            def _ld_q8_gu(sfx, o_e, ind):
                return (
                    f"{ind}u16 gd_{sfx}, ud_{sfx}; u32x4 qg_{sfx}, qu_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    gd_{sfx} = {fn}_so_b16_(rg, {o_e}, soff_d); qg_{sfx} = {fn}_so_b128_(rg, _qo_{sfx}, soff_q);\n"
                        f"{ind}    ud_{sfx} = {fn}_so_b16_(ru, {o_e}, soff_d); qu_{sfx} = {fn}_so_b128_(ru, _qo_{sfx}, soff_q);"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + gh2 * 16u;
                f32x4 v0_ = *(moe_cf32x4p_t)(bp0 + kb_),      v1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 v2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u), v3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);"""
                comp1 = """                float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                      + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
                g0 += fp16_to_f32(gd_c) * (dot4_u8_f32x4_(qg_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qg_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qg_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qg_c[3]^0x80808080u, v3_) - b128_);
                u0 += fp16_to_f32(ud_c) * (dot4_u8_f32x4_(qu_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qu_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qu_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qu_c[3]^0x80808080u, v3_) - b128_);"""
                return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, gh2 = lane & 1u, sub = bi_l & 1u;
        const u32 soff_d  = uni_u32_(is_soa ? (1024u + rl * 4u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 64u) : 2u);
        const u32 o_d0    = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + gh2 * 16u) : (bi_l * 34u + gh2 * 16u)) - o_d0;
        const u32 step_o  = uni_u32_(is_soa ? 8704u : 544u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 544u : 34u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_d0;
{_ld_q8_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_q8_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; gd_c = gd_n; qg_c = qg_n; ud_c = ud_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_d0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_q8_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, gh2 = lane & 1u, sub = bi_l & 1u;
        const u32 soff_d  = uni_u32_(is_soa ? (1024u + rl * 4u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 64u) : 2u);
        u32 off = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + gh2 * 16u) : (bi_l * 34u + gh2 * 16u)) - off;
        const u32 step_o  = uni_u32_(is_soa ? 8704u : 544u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 544u : 34u);
        const f16x2 nb_ = {{(f16)-1152.0f, (f16)-1152.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 kb = b0 * 32u + gh2 * 16u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q8_gu("c", "off", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float gd = fp16_to_f32(gd_c), ud = fp16_to_f32(ud_c);
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0;
            #define M4G_Q8_W_(QGW_, QUW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QGW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
                gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
                gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
                gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
                gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
                moe_u8x4_f16x2_((QUW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
                us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
                us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
                us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
                us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_Q8_W_(qg_c[0], qu_c[0], b0_, b1_, b2_, b3_);
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q8_W_(qg_c[w_], qu_c[w_], w0_, w1_, w2_, w3_);
            }}
            #undef M4G_Q8_W_
            g0 += gd*gs0_; g1 += gd*gs1_; g2 += gd*gs2_; g3 += gd*gs3_;
            u0 += ud*us0_; u1 += ud*us1_; u2 += ud*us2_; u3 += ud*us3_;
            off += step_o;
        }}"""

        # mxfp4
        def _ld_mx4_gu(sfx, o_e, ind):
            return (
                f"{ind}u8 eg_{sfx}, eu_{sfx}; u32x2 qg_{sfx}, qu_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    eg_{sfx} = {fn}_so_b8_(rg, {o_e}, soff_e); qg_{sfx} = {fn}_so_b64_(rg, _qo_{sfx}, soff_q);\n"
                    f"{ind}    eu_{sfx} = {fn}_so_b8_(ru, {o_e}, soff_e); qu_{sfx} = {fn}_so_b64_(ru, _qo_{sfx}, soff_q);"
                ), ind)
            )
        if not is_multi:
            ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
            comp1 = """                float gs0_ = 0.0f, gs1_ = 0.0f, us0_ = 0.0f, us1_ = 0.0f;
                moe_fp4_dot4_lo_(qg_c[0], bl0_, &gs0_, &gs1_);
                moe_fp4_dot4_hi_(qg_c[0], bh0_, &gs0_, &gs1_);
                moe_fp4_dot4_lo_(qg_c[1], bl1_, &gs0_, &gs1_);
                moe_fp4_dot4_hi_(qg_c[1], bh1_, &gs0_, &gs1_);
                g0 += e8m0_half(eg_c) * (gs0_ + gs1_);
                moe_fp4_dot4_lo_(qu_c[0], bl0_, &us0_, &us1_);
                moe_fp4_dot4_hi_(qu_c[0], bh0_, &us0_, &us1_);
                moe_fp4_dot4_lo_(qu_c[1], bl1_, &us0_, &us1_);
                moe_fp4_dot4_hi_(qu_c[1], bh1_, &us0_, &us1_);
                u0 += e8m0_half(eu_c) * (us0_ + us1_);"""
            return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_e  = uni_u32_(is_soa ? (128u + rl * 2u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 1u);
        const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + half * 8u)) - o_e0;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 68u : 17u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_e0;
{_ld_mx4_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_mx4_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; eg_c = eg_n; qg_c = qg_n; eu_c = eu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_e0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_mx4_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
        return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_e  = uni_u32_(is_soa ? (128u + rl * 2u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 1u);
        u32 off = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + half * 8u)) - off;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 68u : 17u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_mx4_gu("c", "off", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float gd = e8m0_half(eg_c), ud = e8m0_half(eu_c);
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0;
            #define M4G_MX_C_(FN_, QGW_, QUW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                FN_((QGW_), &wa_, &wb_); \\
                gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
                gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
                gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
                gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
                FN_((QUW_), &wa_, &wb_); \\
                us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
                us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
                us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
                us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_MX_C_(moe_fp4_lo_f16x2_, qg_c[0], qu_c[0], b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_hi_f16x2_, qg_c[0], qu_c[0], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_lo_f16x2_, qg_c[1], qu_c[1], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_hi_f16x2_, qg_c[1], qu_c[1], w0_, w1_, w2_, w3_);
            }}
            #undef M4G_MX_C_
            g0 += gd*gs0_; g1 += gd*gs1_; g2 += gd*gs2_; g3 += gd*gs3_;
            u0 += ud*us0_; u1 += ud*us1_; u2 += ud*us2_; u3 += ud*us3_;
            off += step_o;
        }}"""

    for tname in ("q4_k", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni   = uni_u32_(WG_X() * 4u + wid);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni >= n) return;
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rl       = uni_u32_(ni & {3 if tname == "mxfp4" else 15}u);
    const u32 ni_base  = is_soa ? (ni & ~{3 if tname == "mxfp4" else 15}u) : ni;
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
    const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
    const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
    const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{pair_ptrs_w13d}
    if (expert < 0) {{
        if (lane == 0u) {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = zv;
            if (cnt > 1u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = zv;
            if (cnt > 2u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = zv;
            if (cnt > 3u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = zv;
        }}
        return;
    }}
    if (cnt == 1u) {{
        float g0 = 0.0f, u0 = 0.0f;
{m4_glu_loop(tname, ld, False)}
        float sg0 = w9a_warp_sum_dpp_(g0), su0 = w9a_warp_sum_dpp_(u0);
        if (lane == 0u) {{
            if (bg) sg0 += *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni * 4u);
            if (bu) su0 += *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni * 4u);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = glu_eval_(sg0, su0, glu_op, alpha, limit);
        }}
    }} else {{
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
{m4_glu_loop(tname, ld, True)}
        float sg0, sg1, su0, su1;
        moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, g0, g1, u0, u1);
        float sg2 = (cnt > 2u) ? w9a_warp_sum_dpp_(g2) : 0.0f;
        float su2 = (cnt > 2u) ? w9a_warp_sum_dpp_(u2) : 0.0f;
        float sg3 = (cnt > 3u) ? w9a_warp_sum_dpp_(g3) : 0.0f;
        float su3 = (cnt > 3u) ? w9a_warp_sum_dpp_(u3) : 0.0f;
        if (lane == 0u) {{
            float bgv = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni * 4u) : 0.0f;
            float buv = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni * 4u) : 0.0f;
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = glu_eval_(sg0 + bgv, su0 + buv, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = glu_eval_(sg1 + bgv, su1 + buv, glu_op, alpha, limit);
            if (cnt > 2u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = glu_eval_(sg2 + bgv, su2 + buv, glu_op, alpha, limit);
            if (cnt > 3u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = glu_eval_(sg3 + bgv, su3 + buv, glu_op, alpha, limit);
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m4_{tname}", core_glu_m4_params + ["u32 kfd_slc"], body, occ_128_w12))

    # =========================================================================
    # 3. DECODE M=1 FUSED MoE DOWN + (OPTIONAL BIAS) + (OPTIONAL SCALE_AS) + PROBS * SUM_ROWS
    #    4 rows/wave (bx=64 -> 8 rows/WG), 4x input reuse, ONE 4-way DPP reduction at exit!
    # =========================================================================
    core_dn_m1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cf32p_t probs", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    for tname in ("q5_1", "q4_k", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n);
    const bool has2 = (r0 + 2u < n);
    const bool has3 = (r0 + 3u < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rbytes = {rbytes_map[tname]};
    const u32 rb_r   = is_soa ? (rbytes * {4 if tname == "mxfp4" else 16}u) : rbytes;
    const u32 rl0    = uni_u32_(r0 & {3 if tname == "mxfp4" else 15}u);
    const u32 rl1    = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 rl2    = uni_u32_(has2 ? (rl0 + 2u) : rl0);
    const u32 rl3    = uni_u32_(has3 ? (rl0 + 3u) : rl0);
    const u32 r_base = is_soa ? (r0 & ~{3 if tname == "mxfp4" else 15}u) : r0;
    moe_cptr_t a_row0 = as + (u64)r_base * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        moe_cptr_t a0 = a_row0 + (u64)(u32)expert * a_nb2;
        const u32 qst = {128 if tname == "q4_k" else (64 if tname == "q8_0" else 32)}u;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(is_soa ? (a0 + rl0 * qst) : a0, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(is_soa ? (a0 + rl1 * qst) : (has1 ? (a0 + a_nb1)      : a0), is_soa ? (rb_r - rl1 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(is_soa ? (a0 + rl2 * qst) : (has2 ? (a0 + a_nb1 * 2u) : a0), is_soa ? (rb_r - rl2 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(is_soa ? (a0 + rl3 * qst) : (has3 ? (a0 + a_nb1 * 3u) : a0), is_soa ? (rb_r - rl3 * qst) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{m1_r4_inner(tname, ld, ("rl0", "rl1", "rl2", "rl3"))}
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {{
            if (sa_mode <= 2u) {{
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            }} else {{
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }}
        }}
        tot0 += ps0 * acc0;
        tot1 += ps1 * acc1;
        tot2 += ps2 * acc2;
        tot3 += ps3 * acc3;
        if (bd && lane == 0u) {{
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }}
    }}
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {{
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }}
"""
            out.append(emit_kernel(f"k_moe_down_wsum_m1_{tname}", core_dn_m1_params + ["u32 kfd_slc"], body,
                                   occ_64_w16 if tname in ("q8_0", "q5_1") else occ_64_w12))

    # =========================================================================
    # 4. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE DOWN + (BIAS) + (SCALE_AS) + PROBS * SUM_ROWS
    #    ZERO atomics, bx=64 (2 rows/warp, 16 lanes/row), single DPP16 reduction at exit!
    # =========================================================================
    core_dn_m4_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 m", "u32 k", "u32 b_ne1", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]

    def dn_m4_accum(mmax, tok_var, val_expr):
        return "{ u32 _lt = (" + tok_var + ") - uni_u32_(WG_Y() * 4u); " + " ".join(
            f"{'if' if t == 0 else 'else if'} (_lt == {t}u) tot{t} += ({val_expr});"
            for t in range(mmax)) + " }"

    def dn_m4_loop(tname, ld, is_multi):
        # cnt==1: 1-step SW-pipelined with B-before-A_next FIFO + grouped use_dlc (full FP32)
        # cnt>=2: dequant weights ONCE into f16x2 + v_dot2_f32_f16 across all 4 tokens (<=96 VGPRs!)
        if tname == "q4_k":
            if not is_multi:
                def _ld_q4k_dn(sfx, vo_e, qo_e, ind):
                    return (
                        f"{ind}u32x4 ha_{sfx}, qa_{sfx};\n"
                        + _moe_dlc_grp(lambda fn: (
                            f"{ind}    ha_{sfx} = {fn}_b128_(r, {vo_e}); qa_{sfx} = {fn}_b128_(r, {qo_e});"
                        ), ind)
                    )
                ld_b1 = """                u32 kb_ = i_c * 256u + b_off;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bl2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 36u);
                f32x4 bh2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 44u);"""
                comp1 = """                u32 sc0_, sc1_, m0_, m1_;
                if (is_soa) {
                    u32 hi_ = (ch_ >= 2u) ? ha_c[3] : ha_c[2];
                    u32 lo_ = (ch_ < 2u) ? ha_c[1] : ((ch_ == 2u) ? ha_c[2] : ha_c[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                } else {
                    w12_mall_unpack_q45_scales_(ha_c[1], ha_c[2], ha_c[3], ch_, sc_sh_, &sc0_, &sc1_, &m0_, &m1_);
                }
                float d_ = fp16_to_f32((u16)ha_c[0]), dm_ = -fp16_to_f32((u16)(ha_c[0] >> 16));
                float bls_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                           + ((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3]));
                float ls_  = dot4_u8_f32x4_(qa_c[0]&0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(qa_c[1]&0x0f0f0f0fu, bl1_)
                           + dot4_u8_f32x4_(qa_c[2]&0x0f0f0f0fu, bl2_) + dot4_u8_f32x4_(qa_c[3]&0x0f0f0f0fu, bl3_);
                float bhs_ = ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))
                           + ((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3]));
                float hs_  = dot4_u8_f32x4_((qa_c[0]>>4)&0x0f0f0f0fu, bh0_) + dot4_u8_f32x4_((qa_c[1]>>4)&0x0f0f0f0fu, bh1_)
                           + dot4_u8_f32x4_((qa_c[2]>>4)&0x0f0f0f0fu, bh2_) + dot4_u8_f32x4_((qa_c[3]>>4)&0x0f0f0f0fu, bh3_);
                d_0 += d_ * ((float)sc0_ * ls_ + (float)sc1_ * hs_) + dm_ * ((float)m0_ * bls_ + (float)m1_ * bhs_);"""
                return f"""
        const u32 i_l     = sub_lane >> 3;
        const u32 g_      = sub_lane & 7u;
        const u32 ch_     = g_ >> 1;
        const u32 sc_sh_  = (ch_ & 1u) * 16u;
        const u32 soa_sh_ = (0u - (ch_ << 3)) & 31u;
        const u32 b_off   = (ch_ << 6) + ((g_ & 1u) << 4);
        const u32 stride  = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o  = uni_u32_(is_soa ? 4608u : 288u);
        if (i_l < nblocks) {{
            u32 i_c  = i_l;
            u32 vo_c = (is_soa ? (2048u + (my_rl << 4)) : row_voff) + i_l * stride;
            u32 qo_c = (is_soa ? ((my_rl << 7) + (g_ << 4)) : (row_voff + 16u + (g_ << 4))) + i_l * stride;
{_ld_q4k_dn("c", "vo_c", "qo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 i_n = i_l + 2u; i_n < nblocks; i_n += 2u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o, qo_n = qo_c + step_o;
{_ld_q4k_dn("n", "vo_n", "qo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                i_c = i_n; vo_c = vo_n; qo_c = qo_n; ha_c = ha_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                ha = {fn}_b128_(r, vo_); qa = {fn}_b128_(r, qo_);"
            ), "            ")
            return f"""
        const u32 i_l    = sub_lane >> 3;
        const u32 g_     = sub_lane & 7u;
        const u32 ch_    = g_ >> 1;
        const u32 b_off  = (ch_ << 6) + ((g_ & 1u) << 4);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 4608u : 288u);
        const f16x2 nb_  = {{(f16)-1024.0f, (f16)-1024.0f}};
        u32 vo_ = (is_soa ? (2048u + (my_rl << 4)) : row_voff) + i_l * stride;
        u32 qo_ = (is_soa ? ((my_rl << 7) + (g_ << 4)) : (row_voff + 16u + (g_ << 4))) + i_l * stride;
        #pragma clang loop unroll(disable)
        for (u32 i0 = i_l; i0 < nblocks; i0 += 2u) {{
            u32 kb = i0 * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
            u32x4 qa, ha;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            u32 sc0_, sc1_, m0_, m1_;
            if (is_soa) {{
                u32 soa_sh_ = (0u - (ch_ << 3)) & 31u;
                u32 hi_ = (ch_ >= 2u) ? ha[3] : ha[2];
                u32 lo_ = (ch_ < 2u) ? ha[1] : ((ch_ == 2u) ? ha[2] : ha[3]);
                u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
            }} else {{
                w12_mall_unpack_q45_scales_(ha[1], ha[2], ha[3], ch_, (ch_ & 1u) * 16u, &sc0_, &sc1_, &m0_, &m1_);
            }}
            float d_ = fp16_to_f32((u16)ha[0]), dm_ = -fp16_to_f32((u16)(ha[0] >> 16));
            float d0_ = d_*(float)sc0_, n0_ = dm_*(float)m0_, d1_ = d_*(float)sc1_, n1_ = dm_*(float)m1_;
            float sl0_=0, sl1_=0, sl2_=0, sl3_=0, bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4D_Q4K_W_(QW_, KW_) do {{ \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_), nb_, &wa_, &wb_); \\
                {{ f32x4 t0_=*(moe_cf32x4p_t)(bp0+(KW_)); \\
                  bs0_ += (t0_[0]+t0_[1])+(t0_[2]+t0_[3]); \\
                  sl0_=moe_dot2_(wa_,moe_pk_f16_(t0_[0],t0_[1]),sl0_); sl0_=moe_dot2_(wb_,moe_pk_f16_(t0_[2],t0_[3]),sl0_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t1_=*(moe_cf32x4p_t)(bp1+(KW_)); \\
                  bs1_ += (t1_[0]+t1_[1])+(t1_[2]+t1_[3]); \\
                  sl1_=moe_dot2_(wa_,moe_pk_f16_(t1_[0],t1_[1]),sl1_); sl1_=moe_dot2_(wb_,moe_pk_f16_(t1_[2],t1_[3]),sl1_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t2_=*(moe_cf32x4p_t)(bp2+(KW_)); \\
                  bs2_ += (t2_[0]+t2_[1])+(t2_[2]+t2_[3]); \\
                  sl2_=moe_dot2_(wa_,moe_pk_f16_(t2_[0],t2_[1]),sl2_); sl2_=moe_dot2_(wb_,moe_pk_f16_(t2_[2],t2_[3]),sl2_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t3_=*(moe_cf32x4p_t)(bp3+(KW_)); \\
                  bs3_ += (t3_[0]+t3_[1])+(t3_[2]+t3_[3]); \\
                  sl3_=moe_dot2_(wa_,moe_pk_f16_(t3_[0],t3_[1]),sl3_); sl3_=moe_dot2_(wb_,moe_pk_f16_(t3_[2],t3_[3]),sl3_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            {{
                u32 wa_, wb_;
                moe_u8x4_f16x2_(qa[0] & 0x0f0f0f0fu, nb_, &wa_, &wb_);
                bs0_ += (b0_[0]+b0_[1])+(b0_[2]+b0_[3]); bs1_ += (b1_[0]+b1_[1])+(b1_[2]+b1_[3]);
                bs2_ += (b2_[0]+b2_[1])+(b2_[2]+b2_[3]); bs3_ += (b3_[0]+b3_[1])+(b3_[2]+b3_[3]);
                sl0_=moe_dot2_(wa_,moe_pk_f16_(b0_[0],b0_[1]),sl0_); sl0_=moe_dot2_(wb_,moe_pk_f16_(b0_[2],b0_[3]),sl0_);
                sl1_=moe_dot2_(wa_,moe_pk_f16_(b1_[0],b1_[1]),sl1_); sl1_=moe_dot2_(wb_,moe_pk_f16_(b1_[2],b1_[3]),sl1_);
                sl2_=moe_dot2_(wa_,moe_pk_f16_(b2_[0],b2_[1]),sl2_); sl2_=moe_dot2_(wb_,moe_pk_f16_(b2_[2],b2_[3]),sl2_);
                sl3_=moe_dot2_(wa_,moe_pk_f16_(b3_[0],b3_[1]),sl3_); sl3_=moe_dot2_(wb_,moe_pk_f16_(b3_[2],b3_[3]),sl3_);
                __builtin_amdgcn_sched_barrier(0);
            }}
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                M4D_Q4K_W_(qa[w_] & 0x0f0f0f0fu, kb + w_ * 4u);
            }}
            d_0 += d0_*sl0_ + n0_*bs0_; d_1 += d0_*sl1_ + n0_*bs1_; d_2 += d0_*sl2_ + n0_*bs2_; d_3 += d0_*sl3_ + n0_*bs3_;
            sl0_=0; sl1_=0; sl2_=0; sl3_=0; bs0_=0; bs1_=0; bs2_=0; bs3_=0;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                M4D_Q4K_W_((qa[w_] >> 4) & 0x0f0f0f0fu, kb + 32u + w_ * 4u);
            }}
            #undef M4D_Q4K_W_
            d_0 += d1_*sl0_ + n1_*bs0_; d_1 += d1_*sl1_ + n1_*bs1_; d_2 += d1_*sl2_ + n1_*bs2_; d_3 += d1_*sl3_ + n1_*bs3_;
            vo_ += step_o; qo_ += step_o;
        }}"""

        if tname == "q5_1":
            def _ld_q51_dn(sfx, vo_e, ind):
                return (
                    f"{ind}u32x2 ha_{sfx}, qa_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    ha_{sfx} = {fn}_b64_(r, {vo_e}); qa_{sfx} = {fn}_b64_(r, _qo_{sfx});"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
                comp1 = """                float bsum_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                            + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]));
                u32 hlo_ = ha_c[1] >> qh_lo, hhi_ = ha_c[1] >> qh_hi;
                d_0 += fp16_to_f32((u16)ha_c[0]) * (dot4_u8_f32x4_((qa_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(hlo_), bl0_)
                    + dot4_u8_f32x4_(((qa_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi_), bh0_)
                    + dot4_u8_f32x4_((qa_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(hlo_>>4), bl1_)
                    + dot4_u8_f32x4_(((qa_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi_>>4), bh1_)) + fp16_to_f32((u16)(ha_c[0]>>16)) * bsum_;"""
                return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        const u32 vo0     = is_soa ? ((bi_l >> 1) * 768u + 512u + my_rl * 16u + sub * 8u) : (row_voff + bi_l * 24u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 768u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 24u + 8u + half * 8u)) - vo0;
        const u32 step_o  = uni_u32_(is_soa ? 3072u : 192u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = vo0;
{_ld_q51_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_q51_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; ha_c = ha_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 768u + 512u + my_rl * 16u + sub * 8u) : (row_voff + bi_l * 24u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 768u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 24u + 8u + half * 8u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 3072u : 192u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q51_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = fp16_to_f32((u16)ha_c[0]), dm = fp16_to_f32((u16)(ha_c[0] >> 16));
            u32 hlo = ha_c[1] >> qh_lo, hhi = ha_c[1] >> qh_hi;
            float s0_=0, s1_=0, s2_=0, s3_=0, bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4D_Q51_C_(QW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_), nb_, &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_Q51_C_((qa_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(hlo), b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_(((qa_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_((qa_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(hlo>>4), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_(((qa_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi>>4), w0_, w1_, w2_, w3_);
            }}
            #undef M4D_Q51_C_
            d_0 += dd*s0_ + dm*bs0_; d_1 += dd*s1_ + dm*bs1_; d_2 += dd*s2_ + dm*bs2_; d_3 += dd*s3_ + dm*bs3_;
            vo += step_o;
        }}"""

        if tname == "q8_0":
            def _ld_q8_dn(sfx, vo_e, ind):
                return (
                    f"{ind}u16 d_{sfx}; u32x4 qa_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    d_{sfx} = {fn}_b16_(r, {vo_e}); qa_{sfx} = {fn}_b128_(r, _qo_{sfx});"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + g2 * 16u;
                f32x4 v0_ = *(moe_cf32x4p_t)(bp0 + kb_),      v1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 v2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u), v3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);"""
                comp1 = """                float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                      + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
                d_0 += fp16_to_f32(d_c) * (dot4_u8_f32x4_(qa_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qa_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qa_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qa_c[3]^0x80808080u, v3_) - b128_);"""
                return f"""
        const u32 bi_l = sub_lane >> 1, g2 = sub_lane & 1u, sub = bi_l & 1u;
        const u32 ho_0    = is_soa ? ((bi_l >> 1) * 1088u + 1024u + my_rl * 4u + sub * 2u) : (row_voff + bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + my_rl * 64u + sub * 32u + g2 * 16u) : (row_voff + bi_l * 34u + 2u + g2 * 16u)) - ho_0;
        const u32 step_o  = uni_u32_(is_soa ? 4352u : 272u);
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = ho_0;
{_ld_q8_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_q8_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; d_c = d_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            return f"""
        const u32 bi_l = sub_lane >> 1, g2 = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 1088u + 1024u + my_rl * 4u + sub * 2u) : (row_voff + bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + my_rl * 64u + sub * 32u + g2 * 16u) : (row_voff + bi_l * 34u + 2u + g2 * 16u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 4352u : 272u);
        const f16x2 nb_ = {{(f16)-1152.0f, (f16)-1152.0f}};
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + g2 * 16u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q8_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = fp16_to_f32(d_c);
            float s0_=0, s1_=0, s2_=0, s3_=0;
            #define M4D_Q8_W_(QW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_Q8_W_(qa_c[0], b0_, b1_, b2_, b3_);
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q8_W_(qa_c[w_], w0_, w1_, w2_, w3_);
            }}
            #undef M4D_Q8_W_
            d_0 += dd*s0_; d_1 += dd*s1_; d_2 += dd*s2_; d_3 += dd*s3_;
            vo += step_o;
        }}"""

        # mxfp4
        def _ld_mx4_dn(sfx, vo_e, ind):
            return (
                f"{ind}u8 e_{sfx}; u32x2 qa_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    e_{sfx} = {fn}_b8_(r, {vo_e}); qa_{sfx} = {fn}_b64_(r, _qo_{sfx});"
                ), ind)
            )
        if not is_multi:
            ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
            comp1 = """                float s0_ = 0.0f, s1_ = 0.0f;
                moe_fp4_dot4_lo_(qa_c[0], bl0_, &s0_, &s1_);
                moe_fp4_dot4_hi_(qa_c[0], bh0_, &s0_, &s1_);
                moe_fp4_dot4_lo_(qa_c[1], bl1_, &s0_, &s1_);
                moe_fp4_dot4_hi_(qa_c[1], bh1_, &s0_, &s1_);
                d_0 += e8m0_half(e_c) * (s0_ + s1_);"""
            return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        const u32 ho_0    = is_soa ? ((bi_l >> 1) * 136u + 128u + my_rl * 2u + sub) : (row_voff + bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 17u + 1u + half * 8u)) - ho_0;
        const u32 step_o  = uni_u32_(is_soa ? 544u : 136u);
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = ho_0;
{_ld_mx4_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_mx4_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; e_c = e_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
        return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 136u + 128u + my_rl * 2u + sub) : (row_voff + bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 17u + 1u + half * 8u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 544u : 136u);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_mx4_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = e8m0_half(e_c);
            float s0_=0, s1_=0, s2_=0, s3_=0;
            #define M4D_MX_C_(FN_, QW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                FN_((QW_), &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_MX_C_(moe_fp4_lo_f16x2_, qa_c[0], b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_hi_f16x2_, qa_c[0], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_lo_f16x2_, qa_c[1], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_hi_f16x2_, qa_c[1], w0_, w1_, w2_, w3_);
            }}
            #undef M4D_MX_C_
            d_0 += dd*s0_; d_1 += dd*s1_; d_2 += dd*s2_; d_3 += dd*s3_;
            vo += step_o;
        }}"""

    for mmax in (4,):
        tot_decls = " ".join(f"float tot{t} = 0.0f;" for t in range(mmax))
        tot_reds = "\n".join(f"    tot{t} = w9a_warp_sum16_dpp_(tot{t});" for t in range(mmax))
        tot_sts = "        const u32 tok_base_e = uni_u32_(WG_Y() * 4u);\n" + "\n".join(
            f"        if (tok_base_e + {t}u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + {t}u) * c_nb1 + (u64)my_row * c_nb0) = tot{t};"
            for t in range(mmax))
        for tname in ("q5_1", "q4_k", "q8_0", "mxfp4"):
            nblk_decl = "const u32 nblocks = k >> 8;" if tname == "q4_k" else "const u32 nblocks = k >> 5;"
            std_hdr = """    const u32 u_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 u_hi = probs ? n_valid : (u_lo + 1u);
    if (!probs && u_lo >= uni_u32_(tasks_buf[0])) return;"""
            std_neg = """        if (!probs && expert < 0) {
            if (sub_lane == 15u && (row_half == 0u || has1)) {
                u64 _ro = (u64)my_row * c_nb0;
                *(moe_f32p_t)(c + (u64)(p0 & 0xffffu) * p_nb1 + (u64)(p0 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 1u) *(moe_f32p_t)(c + (u64)(p1 & 0xffffu) * p_nb1 + (u64)(p1 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 2u) *(moe_f32p_t)(c + (u64)(p2 & 0xffffu) * p_nb1 + (u64)(p2 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 3u) *(moe_f32p_t)(c + (u64)(p3 & 0xffffu) * p_nb1 + (u64)(p3 >> 16) * p_nb2 + _ro) = 0.0f;
            }
            return;
        }"""
            std_c1 = """            if (!probs) {
                const u32 act_op = uni_u32_((kfd_slc >> 8) & 7u);
                float v0 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_0 + bd_v), act_op);
                if (sub_lane == 15u && (row_half == 0u || has1))
                    *(moe_f32p_t)(c + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2 + (u64)my_row * c_nb0) = v0;
                return;
            }"""
            std_cm = """            if (!probs) {
                const u32 act_op = uni_u32_((kfd_slc >> 8) & 7u);
                float v0 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_0 + bd_v), act_op);
                float v1 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_1 + bd_v), act_op);
                float v2 = (cnt > 2u) ? moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_2 + bd_v), act_op) : 0.0f;
                float v3 = (cnt > 3u) ? moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_3 + bd_v), act_op) : 0.0f;
                if (sub_lane == 15u && (row_half == 0u || has1)) {
                    u64 _ro = (u64)my_row * c_nb0;
                    *(moe_f32p_t)(c + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2 + _ro) = v0;
                    *(moe_f32p_t)(c + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2 + _ro) = v1;
                    if (cnt > 2u) *(moe_f32p_t)(c + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2 + _ro) = v2;
                    if (cnt > 3u) *(moe_f32p_t)(c + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2 + _ro) = v3;
                }
                return;
            }"""
            flt_cond = "probs && m > 4u"
            for csfx, ld in (("", "moe_ld_rt"),):
                body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u) < n;
    const u32 row_half = lane >> 4;
    const u32 sub_lane = lane & 15u;
    const u32 my_row   = (row_half != 0u && has1) ? (ni0 + 1u) : ni0;
    const u32 my_rl    = my_row & {3 if tname == "mxfp4" else 15}u;
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 n_valid  = uni_u32_(tasks_buf[1]);
{std_hdr}
    {nblk_decl}
    const u32 row_bytes = {rbytes_map[tname]};
    const u32 rbytes    = is_soa ? (row_bytes * {4 if tname == "mxfp4" else 16}u) : (u32)(has1 ? (a_nb1 + row_bytes) : row_bytes);
    const u32 row_voff  = (row_half != 0u && has1) ? (u32)a_nb1 : 0u;
    moe_cptr_t row0_base = as + (u64)(is_soa ? (ni0 & ~{3 if tname == "mxfp4" else 15}u) : ni0) * a_nb1;
    {tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = u_lo; u < u_hi; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
        const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{std_neg}
        if ({flt_cond}) {{
            const u32 tok_base_f = uni_u32_(WG_Y() * 4u);
            bool any_in = ((p0 >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 1u) any_in = ((p1 >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 2u) any_in = ((p2 >> 16) - tok_base_f) < 4u;
            if (!any_in && cnt > 3u) any_in = ((p3 >> 16) - tok_base_f) < 4u;
            if (!any_in) continue;
        }}
{pair_ptrs_w13d}
        __amdgpu_buffer_rsrc_t r = moe_buf_rsrc_(row0_base + (u64)(u32)expert * a_nb2, rbytes);
        float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, (u32)expert, my_row, sa_nb0, sa_nb1) : 1.0f;
        float bd_v = (bd && sub_lane == 0u) ? *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)my_row * 4u) : 0.0f;
        if (cnt == 1u) {{
            float d_0 = 0.0f;
{dn_m4_loop(tname, ld, False)}
{std_c1}
            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float w0  = (pr0 * sa_v) * d_0 + pr0 * bd_v;
            {dn_m4_accum(mmax, "t0_", "w0")}
        }} else {{
            float d_0 = 0.0f, d_1 = 0.0f, d_2 = 0.0f, d_3 = 0.0f;
{dn_m4_loop(tname, ld, True)}
{std_cm}
            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float pr1 = *(moe_cf32p_t)(probs + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2);
            float w0  = (pr0 * sa_v) * d_0 + pr0 * bd_v;
            float w1  = (pr1 * sa_v) * d_1 + pr1 * bd_v;
            {dn_m4_accum(mmax, "t0_", "w0")}
            {dn_m4_accum(mmax, "t1_", "w1")}
            if (cnt > 2u) {{
                float pr2 = *(moe_cf32p_t)(probs + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2);
                float w2  = (pr2 * sa_v) * d_2 + pr2 * bd_v;
                {dn_m4_accum(mmax, "t2_", "w2")}
            }}
            if (cnt > 3u) {{
                float pr3 = *(moe_cf32p_t)(probs + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2);
                float w3  = (pr3 * sa_v) * d_3 + pr3 * bd_v;
                {dn_m4_accum(mmax, "t3_", "w3")}
            }}
        }}
    }}
{tot_reds}
    if (sub_lane == 15u && (row_half == 0u || has1)) {{
{tot_sts}
    }}
"""
                out.append(emit_kernel(f"k_moe_down_wsum_m{mmax}_{tname}", core_dn_m4_params + ["u32 kfd_slc"], body, occ_64_w12))


    # =========================================================================
    # SECTION 3: PREFILL WMMA BK=32 A-LOADER CODEGEN FOR ALL 20 QUANTS!
    # =========================================================================
    MOE_NIBBLE_SPLIT = ("q5_1", "mxfp4", "q4_0", "q4_1", "q5_0", "iq4_nl", "iq4_xs")
    MOE_IQ_LDS_GRIDS = {
        "iq1_m":   ("moe_iq1s_grid_u32",   2048),  # 8192 B -> 24+8 = 32 KiB (2 WGs/CU!)
        "iq1_s":   ("moe_iq1s_grid_u32",   2048),  # 8192 B -> 24+8 = 32 KiB (2 WGs/CU!)
        "iq2_s":   ("moe_iq2s_grid_u32",   1024),  # 4096 B -> 24+4 = 28 KiB (2 WGs/CU!)
        "iq2_xs":  ("moe_iq2xs_grid_u32",  512),   # 2048 B -> 24+2 = 26 KiB (2 WGs/CU!)
        "iq2_xxs": ("moe_iq2xxs_grid_u32", 256),   # 1024 B -> 24+1 = 25 KiB (2 WGs/CU!)
        "iq3_s":   ("iq3s_grid",           512),   # 2048 B -> 24+2 = 26 KiB (2 WGs/CU!)
        "iq3_xxs": ("iq3xxs_grid",         256),   # 1024 B -> 24+1 = 25 KiB (2 WGs/CU!)
    }

    def _moe_iq_grid_lds(tname):
        if tname not in MOE_IQ_LDS_GRIDS:
            return "", ""
        gname, cnt = MOE_IQ_LDS_GRIDS[tname]
        iters = cnt // 256
        decl = f"    __attribute__((address_space(3), aligned(16))) static u32 lds_g[{cnt}];"
        init = f"""    #pragma unroll
    for (u32 _gi = 0u; _gi < {iters}u; ++_gi) lds_g[tid + _gi * 256u] = {gname}[tid + _gi * 256u];
    BARRIER();"""
        return decl, init

    def _moe_a_codegen(tname, base_nm, rsrc_nm, slc_nm, nb1_nm, pfx, use_lds_g=True):
        bsz, bby = BLK_INFO[tname]
        rb = f"(u64)(k >> {5 if bsz == 32 else 8}) * {bby}u"

        def _ld(kind, bo_e):
            if kind == "b8":
                return f"({slc_nm} ? moe_ld_slc_b8_({rsrc_nm}, (u32)({bo_e})) : *({base_nm} + ({bo_e})))"
            if kind == "b16":
                return f"({slc_nm} ? moe_ld_slc_b16_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + ({bo_e})))"
            if kind == "b32":
                return f"({slc_nm} ? moe_ld_slc_b32_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32_u *)({base_nm} + ({bo_e})))"
            if kind == "b64":
                return f"({slc_nm} ? moe_ld_slc_b64_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + ({bo_e})))"
            return f"({slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + ({bo_e})))"

        if tname == "q4_k":
            row_bytes = "(u64)(k >> 8) * 144u"
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}q0 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q0  = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""
            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 2304u : 144u);
                if ({c_hdr}) {{
                    const u64 ho_ = sbo_ + (u64)(is_soa_a ? (2048u + (sr2 & 15u) * 16u) : 0u);
                    {pfx}hdr = {slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)ho_)
                                        : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + ho_);
                }}
                if ({c_q0}) {{
                    const u64 qo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 16u) + ((u32)({ch_e}) >> 1) * 32u + g2 * 16u);
                    {pfx}q0 = {slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)qo_)
                                       : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + qo_);
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]);
                float dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 j_ = {ch_e};
                u32 sc_, mv_;
                if (is_soa_a) {{
                    u32 c_ = j_ >> 1;
                    u32 soa_sh_ = (0u - (c_ << 3)) & 31u;
                    u32 hi_ = (c_ >= 2u) ? {pfx}hdr[3] : {pfx}hdr[2];
                    u32 lo_ = (c_ < 2u) ? {pfx}hdr[1] : ((c_ == 2u) ? {pfx}hdr[2] : {pfx}hdr[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    if (j_ & 1u) pk_ >>= 12u;
                    sc_ = pk_ & 63u;
                    mv_ = (pk_ >> 6u) & 63u;
                }} else {{
                    u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                    u32 sh8_ = (j_ & 3u) * 8u;
                    if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                    else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 sh_ = (j_ & 1u) * 4u;
                u32x2 a0_ = w9b_pack_u8_fma_(({pfx}q0[0] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                u32x2 a1_ = w9b_pack_u8_fma_(({pfx}q0[1] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_u8_fma_(({pfx}q0[2] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                a1_ = w9b_pack_u8_fma_(({pfx}q0[3] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, True, decls, load_fn, commit_fn

        if tname == "q5_1":
            row_bytes = "(u64)(k >> 5) * 24u"
            decls = f"u32x2 {pfx}hdr = {{0,0}}, {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 ho_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 768u;
                    const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                    ho_ = tb_ + (u64)(512u + rl_ * 16u + sub_ * 8u);
                    qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 24u;
                    ho_ = bo_;
                    qo_ = bo_ + (u64)(8u + g2 * 8u);
                }}
                if ({slc_nm}) {{
                    {pfx}hdr = moe_ld_slc_b64_({rsrc_nm}, (u32)ho_);
                    {pfx}q0  = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}hdr = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + ho_);
                    {pfx}q0  = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}hdr = (u32x2){{0,0}}; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_, hm_;
                hd_.u = (u16){pfx}hdr[0]; hm_.u = (u16)({pfx}hdr[0] >> 16);
                f16x2 dl2_ = {{hd_.f, hd_.f}}, ml2_ = {{hm_.f, hm_.f}};
                u32 hlo_ = {pfx}hdr[1] >> (g2 * 8u), hhi_ = {pfx}hdr[1] >> (16u + g2 * 8u);
                u32x2 a0_ = w9b_pack_u8_fma_(({pfx}q0[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), dl2_, ml2_);
                u32x2 a1_ = w9b_pack_u8_fma_(({pfx}q0[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_u8_fma_((({pfx}q0[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), dl2_, ml2_);
                a1_ = w9b_pack_u8_fma_((({pfx}q0[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "mxfp4":
            row_bytes = "(u64)(k >> 5) * 17u"
            decls = f"u8 {pfx}e = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 eo_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 136u;
                    const u32 rl_ = sr2 & 3u, sub_ = kb_ & 1u;
                    eo_ = tb_ + (u64)(128u + rl_ * 2u + sub_);
                    qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 17u;
                    eo_ = bo_;
                    qo_ = bo_ + (u64)(1u + g2 * 8u);
                }}
                if ({slc_nm}) {{
                    {pfx}e  = moe_ld_slc_b8_({rsrc_nm}, (u32)eo_);
                    {pfx}q0 = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}e  = *({base_nm} + eo_);
                    {pfx}q0 = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}e = 0u; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                const u32 e8_ = {pfx}e;
                if (__builtin_expect(e8_ >= 114u && e8_ <= 141u, 1)) {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)((e8_ - 113u) << 10);
                    f16x2 dv_ = {{hd_.f, hd_.f}};
                    u32x2 a0_ = w13c_fp4_lo_f16x4_({pfx}q0[0], dv_), a1_ = w13c_fp4_lo_f16x4_({pfx}q0[1], dv_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    a0_ = w13c_fp4_hi_f16x4_({pfx}q0[0], dv_); a1_ = w13c_fp4_hi_f16x4_({pfx}q0[1], dv_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }} else {{
                    f16 dh_ = (f16)e8m0_half((u8)e8_);
                    f16x2 dv_ = {{dh_, dh_}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{
                        pack_fp4_pair_e_(e8_, dv_, {pfx}q0[0]&15u, ({pfx}q0[0]>>8)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>16)&15u, ({pfx}q0[0]>>24)&15u),
                        pack_fp4_pair_e_(e8_, dv_, {pfx}q0[1]&15u, ({pfx}q0[1]>>8)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>16)&15u, ({pfx}q0[1]>>24)&15u)}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>4)&15u, ({pfx}q0[0]>>12)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>20)&15u, ({pfx}q0[0]>>28)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>4)&15u, ({pfx}q0[1]>>12)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>20)&15u, ({pfx}q0[1]>>28)&15u)}};
                }}
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q8_0":
            row_bytes = "(u64)(k >> 5) * 34u"
            decls = f"u16 {pfx}d = 0u; u32x4 {pfx}q = {{0,0,0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 do_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 1088u;
                    const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                    do_ = tb_ + (u64)(1024u + rl_ * 4u + sub_ * 2u);
                    qo_ = tb_ + (u64)(rl_ * 64u + sub_ * 32u + g2 * 16u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 34u;
                    do_ = bo_;
                    qo_ = bo_ + (u64)(2u + g2 * 16u);
                }}
                if ({slc_nm}) {{
                    {pfx}d = moe_ld_slc_b16_({rsrc_nm}, (u32)do_);
                    {pfx}q = moe_ld_slc_b128_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}d = *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + do_);
                    {pfx}q = *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}d = 0u; {pfx}q = (u32x4){{0,0,0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 d2_ = {{hd_.f, hd_.f}};
                u32x2 a0_ = w9b_pack_q8_({pfx}q[0], d2_), a1_ = w9b_pack_q8_({pfx}q[1], d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_q8_({pfx}q[2], d2_); a1_ = w9b_pack_q8_({pfx}q[3], d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q4_0":
            row_bytes = "(u64)(k >> 5) * 18u"
            decls = f"u16 {pfx}d = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
                if (a_row_ok) {{
                    u64 do_, qo_;
                    if (is_soa_a) {{
                        const u32 kb_ = (u32)({kblk_e});
                        const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 576u;
                        const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                        do_ = tb_ + (u64)(512u + rl_ * 4u + sub_ * 2u);
                        qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                    }} else {{
                        const u64 bo_ = a_row_off + (u64)({kblk_e}) * 18u;
                        do_ = bo_;
                        qo_ = bo_ + (u64)(2u + g2 * 8u);
                    }}
                    if ({slc_nm}) {{
                        {pfx}d  = moe_ld_slc_b16_({rsrc_nm}, (u32)do_);
                        {pfx}q0 = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                    }} else {{
                        {pfx}d  = *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + do_);
                        {pfx}q0 = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                    }}
                }} else {{ {pfx}d = 0u; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
                if (a_row_ok) {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                    f16x2 d2_ = {{hd_.f, hd_.f}};
                    u32x2 a0_ = w9b_pack_q4_lo_({pfx}q0[0], d2_), a1_ = w9b_pack_q4_lo_({pfx}q0[1], d2_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    a0_ = w9b_pack_q4_hi_({pfx}q0[0], d2_); a1_ = w9b_pack_q4_hi_({pfx}q0[1], d2_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
                }}"""
            return row_bytes, False, decls, load_fn, commit_fn


        if tname == "q4_1":
            decls = f"u32 {pfx}dm = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 20u;
                {pfx}dm = {_ld("b32", "bo_")};
                {pfx}q0 = {_ld("b64", "bo_ + 4u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_, hm_;
                hd_.u = (u16){pfx}dm; hm_.u = (u16)({pfx}dm >> 16);
                f16x2 dl2_ = {{hd_.f, hd_.f}}, ml2_ = {{hm_.f, hm_.f}};
                u32x2 a0_ = moe_pack_u8_fma_f16_({pfx}q0[0] & 0x0f0f0f0fu, dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_({pfx}q0[1] & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu, dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "q5_0":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qh = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 22u;
                {pfx}d  = {_ld("b16", "bo_")};
                {pfx}qh = {_ld("b32", "bo_ + 2u")};
                {pfx}q0 = {_ld("b64", "bo_ + 6u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 dl2_ = {{hd_.f, hd_.f}}, off2_ = {{(f16)-1040.0f, (f16)-1040.0f}};
                u32 hlo_ = {pfx}qh >> (g2 * 8u), hhi_ = {pfx}qh >> (16u + g2 * 8u);
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(({pfx}q0[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(({pfx}q0[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q0[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q0[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "iq4_nl":
            decls = f"u16 {pfx}d = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 18u;
                {pfx}d  = {_ld("b16", "bo_")};
                {pfx}q0 = {_ld("b64", "bo_ + 2u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 dl2_ = {{hd_.f, hd_.f}}, off2_ = {{(f16)-1152.0f, (f16)-1152.0f}};
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[0] & 0x0f0f0f0fu), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[1] & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "iq4_xs":
            decls = f"u32x2 {pfx}hdr = {{0,0}}, {pfx}q0 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 136u;
                if ({c_hdr}) {{ {pfx}hdr = {_ld("b64", "sbo_")}; }}
                {pfx}q0 = {_ld("b64", f"sbo_ + 8u + (u64)({ch_e}) * 16u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                i32 ls_ = (i32)((({pfx}hdr[1] >> (4u * ib_)) & 15u) | ((({pfx}hdr[0] >> (16u + 2u * ib_)) & 3u) << 4)) - 32;
                f16 dh_ = (f16)(fp16_to_f32((u16){pfx}hdr[0]) * (float)ls_);
                f16x2 dl2_ = {{dh_, dh_}}, off2_ = {{(f16)-1152.0f, (f16)-1152.0f}};
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[0] & 0x0f0f0f0fu), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[1] & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq1_m":
            decls = f"u32x2 {pfx}scw = {{0,0}}; u32x4 {pfx}qh16 = {{0,0,0,0}}; u16 {pfx}qs = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 56u;
                if ({c_hdr}) {{ {pfx}scw = {_ld("b64", "sbo_ + 48u")}; {pfx}qh16 = {_ld("b128", "sbo_ + 32u")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u16 sc0_=(u16){pfx}scw[0], sc1_=(u16)({pfx}scw[0]>>16), sc2_=(u16){pfx}scw[1], sc3_=(u16)({pfx}scw[1]>>16);
                u16 sf_ = (u16)((sc0_>>12) | ((sc1_>>8)&0x00f0u) | ((sc2_>>4)&0x0f00u) | (sc3_&0xf000u));
                u32 sc_u_ = ({pfx}scw[ib_ >> 2] >> (((ib_ >> 1) & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32(sf_) * (float)(2u * ((sc_u_ >> (6u * (ib_ & 1u) + 3u * g2)) & 7u) + 1u);
                u32 qh_ = ({pfx}qh16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u)) & 0xffu;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs & 0xffu) | ((qh_ << 8) & 0x700u)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs >> 8)    | ((qh_ << 4) & 0x700u)];
                float m0_ = dl_ * ((qh_ & 0x08u) ? -1.125f : -0.875f);
                float m1_ = dl_ * ((qh_ & 0x80u) ? -1.125f : -0.875f);
                u32x2 a0_ = moe_pack_u8_fma_f32_(g0_ & 0x03030303u, dl_, m0_);
                u32x2 a1_ = moe_pack_u8_fma_f32_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f32_(g1_ & 0x03030303u, dl_, m1_);
                a1_ = moe_pack_u8_fma_f32_((g1_ >> 4) & 0x03030303u, dl_, m1_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq1_s":
            decls = f"u16 {pfx}d = 0u, {pfx}qs = 0u; u32x4 {pfx}qh16 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 50u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh16 = {_ld("b128", "sbo_ + 34u")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 qh_ = ({pfx}qh16[ib_ >> 1] >> ((ib_ & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32({pfx}d) * (float)(2u * ((qh_ >> 12) & 7u) + 1u);
                float m0_ = dl_ * ((qh_ & 0x8000u) ? -1.125f : -0.875f);
                u32 qh_sh_ = g2 * 6u;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs & 0xffu) | (((qh_ >> qh_sh_) & 7u) << 8)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs >> 8)    | (((qh_ >> (qh_sh_ + 3u)) & 7u) << 8)];
                u32x2 a0_ = moe_pack_u8_fma_f32_(g0_ & 0x03030303u, dl_, m0_);
                u32x2 a1_ = moe_pack_u8_fma_f32_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f32_(g1_ & 0x03030303u, dl_, m0_);
                a1_ = moe_pack_u8_fma_f32_((g1_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_xxs":
            decls = f"u16 {pfx}d = 0u, {pfx}qs = 0u; u32 {pfx}ax = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 66u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 2u")};
                {pfx}ax = {_ld("b32", f"sbo_ + 6u + (u64)({ch_e}) * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)({pfx}ax >> 28)) * 0.25f;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2xxs_grid_u32"}[(u32){pfx}qs & 0xffu], g1_ = {"lds_g" if use_lds_g else "moe_iq2xxs_grid_u32"}[(u32){pfx}qs >> 8];
                u32 s_sh_ = g2 * 14u;
                u32 s0_ = moe_ksigns7_(({pfx}ax >> s_sh_) & 127u), s1_ = moe_ksigns7_(({pfx}ax >> (s_sh_ + 7u)) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_xs":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qs = 0u; u32x2 {pfx}sc8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 74u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}sc8 = {_ld("b64", "sbo_ + 66u")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 sc_ = ({pfx}sc8[ib_ >> 2] >> ((ib_ & 3u) * 8u)) & 0xffu;
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)(g2 ? (sc_ >> 4) : (sc_ & 15u))) * 0.25f;
                u32 q0_ = {pfx}qs & 0xffffu, q1_ = {pfx}qs >> 16;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2xs_grid_u32"}[q0_ & 511u], g1_ = {"lds_g" if use_lds_g else "moe_iq2xs_grid_u32"}[q1_ & 511u];
                u32 s0_ = moe_ksigns7_((q0_ >> 9) & 127u), s1_ = moe_ksigns7_((q1_ >> 9) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_s":
            decls = f"u16 {pfx}d = 0u, {pfx}ql = 0u, {pfx}sg = 0u; u32x2 {pfx}qh8 = {{0,0}}, {pfx}sc8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 82u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh8 = {_ld("b64", "sbo_ + 66u")}; {pfx}sc8 = {_ld("b64", "sbo_ + 74u")}; }}
                {pfx}ql = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 4u + g2 * 2u")};
                {pfx}sg = {_ld("b16", f"sbo_ + 34u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 bsh_ = (ib_ & 3u) * 8u;
                u32 qh_ = ({pfx}qh8[ib_ >> 2] >> bsh_) & 0xffu;
                u32 sc_ = ({pfx}sc8[ib_ >> 2] >> bsh_) & 0xffu;
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)(g2 ? (sc_ >> 4) : (sc_ & 15u))) * 0.25f;
                u32 qhh_ = qh_ >> (g2 * 4u);
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2s_grid_u32"}[((u32){pfx}ql & 0xffu) | ((qhh_ << 8) & 0x300u)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq2s_grid_u32"}[((u32){pfx}ql >> 8)    | ((qhh_ << 6) & 0x300u)];
                u32 s0_ = (u32){pfx}sg & 0xffu, s1_ = (u32){pfx}sg >> 8;
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq3_xxs":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qs = 0u, {pfx}ss = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 98u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
                {pfx}ss = {_ld("b32", f"sbo_ + 66u + (u64)({ch_e}) * 4u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)({pfx}ss >> 28)) * 0.5f;
                u32 g0_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[{pfx}qs & 0xffu], g1_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[({pfx}qs >> 8) & 0xffu];
                u32 g2_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[({pfx}qs >> 16) & 0xffu], g3_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[{pfx}qs >> 24];
                u32 s_sh_ = g2 * 14u;
                u32 s0_ = moe_ksigns7_(({pfx}ss >> s_sh_) & 127u), s1_ = moe_ksigns7_(({pfx}ss >> (s_sh_ + 7u)) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(g0_, s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(g1_, s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(g2_, s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(g3_, s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq3_s":
            decls = f"u16 {pfx}d = 0u, {pfx}sg = 0u; u32 {pfx}qs = 0u, {pfx}sc4 = 0u; u32x2 {pfx}qh8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 110u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh8 = {_ld("b64", "sbo_ + 66u")}; {pfx}sc4 = {_ld("b32", "sbo_ + 106u")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
                {pfx}sg = {_ld("b16", f"sbo_ + 74u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 nib_ = ({pfx}sc4 >> (ib_ * 4u)) & 15u;
                float db_ = fp16_to_f32({pfx}d) * (1.0f + 2.0f * (float)nib_);
                u32 qh_ = ({pfx}qh8[ib_ >> 2] >> ((ib_ & 3u) * 8u)) & 0xffu;
                u32 qh4_ = qh_ >> (g2 * 4u);
                u32 g0_ = {"lds_g" if use_lds_g else "iq3s_grid"}[({pfx}qs & 0xffu)         | ((qh4_ & 1u) << 8)];
                u32 g1_ = {"lds_g" if use_lds_g else "iq3s_grid"}[(({pfx}qs >> 8) & 0xffu)  | (((qh4_ >> 1) & 1u) << 8)];
                u32 g2_ = {"lds_g" if use_lds_g else "iq3s_grid"}[(({pfx}qs >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)];
                u32 g3_ = {"lds_g" if use_lds_g else "iq3s_grid"}[({pfx}qs >> 24)           | (((qh4_ >> 3) & 1u) << 8)];
                u32 s0_ = (u32){pfx}sg & 0xffu, s1_ = (u32){pfx}sg >> 8;
                u32x2 a0_ = moe_pack_u8_sgn_f32_(g0_, s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(g1_, s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(g2_, s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(g3_, s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q2_k":
            decls = f"u32 {pfx}dm = 0u; u32x4 {pfx}sc16 = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 84u;
                if ({c_hdr}) {{ {pfx}dm = {_ld("b32", "sbo_ + 80u")}; {pfx}sc16 = {_ld("b128", "sbo_")}; }}
                if ({c_q})   {{ {pfx}q  = {_ld("b128", f"sbo_ + 16u + (u64)(({ch_e}) >> 2) * 32u + g2 * 16u")}; }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 sc_ = ({pfx}sc16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u)) & 0xffu;
                f16 dl_ = (f16)(fp16_to_f32((u16){pfx}dm) * (float)(sc_ & 15u));
                f16 ml_ = (f16)(-fp16_to_f32((u16)({pfx}dm >> 16)) * (float)(sc_ >> 4));
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 sh_ = (ib_ & 3u) * 2u;
                u32x2 a0_ = moe_pack_u8_fma_f16_(({pfx}q[0] >> sh_) & 0x03030303u, dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_(({pfx}q[1] >> sh_) & 0x03030303u, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_(({pfx}q[2] >> sh_) & 0x03030303u, dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_(({pfx}q[3] >> sh_) & 0x03030303u, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q3_k":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}ax0 = 0u, {pfx}ax1 = 0u, {pfx}tmp = 0u; u32x4 {pfx}hm = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 110u;
                if ({c_hdr}) {{
                    {pfx}d   = {_ld("b16", "sbo_ + 108u")};
                    {pfx}ax0 = {_ld("b32", "sbo_ + 96u")};
                    {pfx}ax1 = {_ld("b32", "sbo_ + 100u")};
                    {pfx}tmp = {_ld("b32", "sbo_ + 104u")};
                    {pfx}hm  = {_ld("b128", "sbo_ + g2 * 16u")};
                }}
                if ({c_q}) {{ {pfx}q = {_ld("b128", f"sbo_ + 32u + (u64)(({ch_e}) >> 2) * 32u + g2 * 16u")}; }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 g_ = ({ch_e}) * 2u + g2;
                u32 wlo_ = ((g_ & 4u) ? {pfx}ax1 : {pfx}ax0) >> ((g_ & 3u) * 8u);
                u32 slo_ = (g_ < 8u) ? (wlo_ & 15u) : ((wlo_ >> 4) & 15u);
                u32 shi_ = (({pfx}tmp >> ((g_ & 3u) * 8u)) >> (2u * (g_ >> 2))) & 3u;
                i32 sc_  = (i32)(slo_ | (shi_ << 4)) - 32;
                f16 dl_ = (f16)(fp16_to_f32({pfx}d) * (float)sc_);
                f16x2 dl2_ = {{dl_, dl_}}, off2_ = {{(f16)-1028.0f, (f16)-1028.0f}};
                u32 qsh_ = (({ch_e}) & 3u) * 2u, hsh_ = ({ch_e});
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q[0] >> qsh_) & 0x03030303u) | ((({pfx}hm[0] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q[1] >> qsh_) & 0x03030303u) | ((({pfx}hm[1] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q[2] >> qsh_) & 0x03030303u) | ((({pfx}hm[2] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q[3] >> qsh_) & 0x03030303u) | ((({pfx}hm[3] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q5_k":
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}hm = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 2816u : 176u);
                if ({c_hdr}) {{
                    const u64 ho_  = sbo_ + (u64)(is_soa_a ? (2560u + (sr2 & 15u) * 16u) : 0u);
                    const u64 hmo_ = sbo_ + (u64)((is_soa_a ? (2048u + (sr2 & 15u) * 32u) : 16u) + g2 * 16u);
                    {pfx}hdr = {_ld("b128", "ho_")};
                    {pfx}hm  = {_ld("b128", "hmo_")};
                }}
                if ({c_q}) {{
                    const u64 qo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 48u) + ((u32)({ch_e}) >> 1) * 32u + g2 * 16u);
                    {pfx}q = {_ld("b128", "qo_")};
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]), dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 j_ = ({ch_e}), sc_, mv_;
                if (is_soa_a) {{
                    u32 c_ = j_ >> 1;
                    u32 soa_sh_ = (0u - (c_ << 3)) & 31u;
                    u32 hi_ = (c_ >= 2u) ? {pfx}hdr[3] : {pfx}hdr[2];
                    u32 lo_ = (c_ < 2u) ? {pfx}hdr[1] : ((c_ == 2u) ? {pfx}hdr[2] : {pfx}hdr[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    if (j_ & 1u) pk_ >>= 12u;
                    sc_ = pk_ & 63u;
                    mv_ = (pk_ >> 6u) & 63u;
                }} else {{
                    u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                    u32 sh8_ = (j_ & 3u) * 8u;
                    if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                    else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 qsh_ = (j_ & 1u) * 4u;
                u32x2 a0_ = moe_pack_u8_fma_f16_((({pfx}q[0] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[0] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_((({pfx}q[1] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[1] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_((({pfx}q[2] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[2] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_((({pfx}q[3] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[3] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        decls = f"u16 {pfx}d = 0u; u32x4 {pfx}sc16 = {{0,0,0,0}}, {pfx}ql = {{0,0,0,0}}, {pfx}qh = {{0,0,0,0}};"
        def load_fn(sb_e, ch_e, is_pro):
            c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
            c_qh  = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
            return f"""            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 3360u : 210u);
                if ({c_hdr}) {{
                    const u64 do_  = sbo_ + (u64)(is_soa_a ? (3328u + (sr2 & 15u) * 2u) : 208u);
                    const u64 sco_ = sbo_ + (u64)(is_soa_a ? (3072u + (sr2 & 15u) * 16u) : 192u);
                    {pfx}d = {_ld("b16", "do_")};
                    {pfx}sc16 = {_ld("b128", "sco_")};
                }}
                if ({c_qh}) {{
                    const u64 qho_ = sbo_ + (u64)((is_soa_a ? (2048u + (sr2 & 15u) * 64u) : 128u) + ((u32)({ch_e}) >> 2) * 32u + g2 * 16u);
                    {pfx}qh = {_ld("b128", "qho_")};
                }}
                const u64 qlo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 0u) + ((u32)({ch_e}) >> 2) * 64u + ((u32)({ch_e}) & 1u) * 32u + g2 * 16u);
                {pfx}ql = {_ld("b128", "qlo_")};
            }}"""
        def commit_fn(lds_dst, ch_e):
            return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                i8 sc_ = (i8)({pfx}sc16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u));
                f16 dl_ = (f16)(fp16_to_f32({pfx}d) * (float)sc_);
                f16x2 dl2_ = {{dl_, dl_}}, off2_ = {{(f16)-1056.0f, (f16)-1056.0f}};
                u32 seg_ = ib_ & 3u, qlsh_ = (seg_ >= 2u) ? 4u : 0u, qhsh_ = seg_ * 2u;
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[0] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[0] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[1] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[1] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[2] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[2] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[3] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[3] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
        return rb, True, decls, load_fn, commit_fn

    # Dead _emit_moe_wmma_std removed (unified into k_moe_wmma_64_down_wsum_*)

    # =========================================================================
    # 3B. PREFILL WMMA FUSED MoE GATE + UP + (OPTIONAL BIAS) + ALL-7 GLU (BN=64, 2x2 paired)
    # =========================================================================
    wmma_glu_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b_f16", "moe_ptr_t c",
        "moe_cu32p_t meta", "moe_cu32p_t sorted_pairs", "moe_cu32p_t tile_desc",
        "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 m_tiles", "u32 flags", "u32 glu_op",
        "float alpha", "float limit",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2", "u64 b_nb1",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 bg_nb1", "u64 bu_nb1",
    ]
    def _emit_moe_wmma_glu(tname, bn):
        bx = 256
        is_nib = (tname in MOE_NIBBLE_SPLIT)
        sw_a_e = "((sr2 & 2u) | ((sr2 >> 2) & 1u))" if is_nib else "((sr2 >> 1) & 3u)"
        lf_a = "lds_load_f16x16_bk32_s2_" if is_nib else "lds_load_f16x16_bk32_s_"
        g_decl, g_init = _moe_iq_grid_lds(tname)
        row_bytes, is_sb, a_decl_all, a_load_all, da_commit = _moe_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1_my", "ta_", use_lds_g=True)
        a_commit_all = lambda buf_e, ch_e: da_commit(f"(lds_a[{buf_e}] + la_half)", ch_e)
        soa_setup = (
            "\n    const bool is_soa_a = (uni_u32_(flags & 16u) != 0u);"
            + ("\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 2) * (a_nb1_my * 4u)) : ((u64)sr2 * a_nb1_my);"
               if tname == "mxfp4" else
               "\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 4) * (a_nb1_my * 16u)) : ((u64)sr2 * a_nb1_my);")
            if tname in ("q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_1", "mxfp4") else ""
        )
        a_setup = f"""    const u32 wm = uni_u32_(wid & 3u), wn = uni_u32_(wid >> 2), n_base = uni_u32_(wn * 32u), tid_h = tid & 127u;
    const bool wave_active = (uni_u32_(n_base < m) != 0u);
    const bool has_tn1 = (uni_u32_(n_base + 16u < m) != 0u);
    const u32 sr2 = tid_h >> 1, g2 = tid_h & 1u, sw_a = {sw_a_e};
    const u32 la_o0 = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_lo = sr2 * 32u + (g2 ^ sw_a) * 8u;
    const u32 la_hi = sr2 * 32u + ((2u + g2) ^ sw_a) * 8u;
    const u32 la_half = wn * 2048u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u);
    const bool a_row_ok  = (valid_rows == 64u) || (sr2 < valid_rows);
    const u64 a_nb1_my   = (wn == 0u) ? ag_nb1 : au_nb1;
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1_my + row_bytes) : 0u;
    const bool use_slc_a = (uni_u32_(((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL)) != 0u);
    moe_cptr_t a_tile = (wn == 0u) ? (ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1)
                                    : (au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1);
    const __amdgpu_buffer_rsrc_t rsrc_a = moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);{soa_setup}"""
        acc_i = "    f32x8 ag_0 = {0,0,0,0,0,0,0,0}, au_0 = {0,0,0,0,0,0,0,0}, ag_1 = {0,0,0,0,0,0,0,0}, au_1 = {0,0,0,0,0,0,0,0};"
        has_d = ""
        def wmma_sw_block(buf_e):
            return f"""            if (wave_active) {{
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                    f16x16 fg  = {lf_a}(lds_a[{buf_e}], wm * 16u + lane_rc, ks);
                    f16x16 fu  = {lf_a}(lds_a[{buf_e}] + 2048u, wm * 16u + lane_rc, ks);
                    f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + lane_rc, ks);
                    if (has_tn1) {{
                        __builtin_amdgcn_s_setprio(1);
                        ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                        f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + 16u + lane_rc, ks);
                        au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                        ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                        au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                        __builtin_amdgcn_s_setprio(0);
                    }} else {{
                        __builtin_amdgcn_s_setprio(1);
                        ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                        au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                        __builtin_amdgcn_s_setprio(0);
                    }}
                }}
            }}"""
        epilogue = """    {
        const bool out_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b[0];
        if (!out_sorted_f16) {
            BARRIER();
            if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
            BARRIER();
        }
        const u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)exp_id * bg_nb1 + (u64)row * 4u) : 0.0f;
            const float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)exp_id * bu_nb1 + (u64)row * 4u) : 0.0f;
            __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = n_base + lane_half + ii * 2u;
                if (tok < m) {
                    float val = glu_eval_(ag_0[ii] + bg_v, au_0[ii] + bu_v, glu_op, alpha, limit);
                    if (out_sorted_f16) {
                        cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                    } else {
                        u32 pair = lds_pr[tok];
                        moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                        if (use_nt_c) __builtin_nontemporal_store(val, cp); else *cp = val;
                    }
                }
            }
            if (has_tn1) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 16u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_1[ii] + bg_v, au_1[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) __builtin_nontemporal_store(val, cp); else *cp = val;
                        }
                    }
                }
            }
        }
    }"""

        b_commit = lambda buf_e: f"            if (b_wr_wave) *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = pb0;"

        if is_sb:
            kloop = f"""    const u32 nsb = k >> 8;
    const u32 sb_off = uni_u32_((nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nsb > 0u) {{
        {a_decl_all}
        u32x4 pb0 = {{0,0,0,0}};
        {{
            const u32 sb0 = sb_off;
            {a_load_all("sb0", "0u", True)}
            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)(sb0 << 8) * 2u);
            {a_commit_all("0u", "0u")}
            {b_commit("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u, nxt = cur ^ 1u, ni = ci + 1u, ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {a_load_all("sb_n", "ch_n", False)}
            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb_n * 2u);
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {a_commit_all("nxt", "ch_n")}
            {b_commit("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""
        else:
            kloop = f"""    const u32 nk = k >> 5;
    const u32 k_off = uni_u32_((nk >= 32u) ? ((exp_id * 11u) & 31u) : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u));
    if (nk > 0u) {{
        {a_decl_all}
        u32x4 pb0 = {{0,0,0,0}};
        {{
            const u32 kb0 = k_off << 5;
            {a_load_all("k_off", "0u", True)}
            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb0 * 2u);
            {a_commit_all("0u", "0u")}
            {b_commit("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u, nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {a_load_all("kn", "0u", False)}
            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb_n * 2u);
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {a_commit_all("nxt", "0u")}
            {b_commit("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""

        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
{g_decl}
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    if (t_idx >= uni_u32_(meta[3])) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 64u);
    if (exp_id == 0xffffffffu) {{
        const float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
        const bool sf16_z = ((flags & 32u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += {bx // 16}u) {{
            if (sf16_z) {{
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)zv;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2;
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = zv;
                }}
            }}
        }}
        return;
    }}
{g_init}
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool use_nt_c = ((flags & 2u) != 0u);
    const bool b_is_uniq = ((flags & 4u) != 0u);
{a_setup}
{has_d}
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < {bn}u) && (sr4 < m);
    const u32 b_row0 = b_active ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    moe_cptr_t bp0 = b_active ? (b_f16 + (u64)b_row0 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
{acc_i}
{kloop}
{epilogue}
"""
        return emit_kernel(f"k_moe_wmma_{bn}_glu_{tname}", wmma_glu_params, body, occ_256)

    for bn in (64,):
        for tname in MOE_WMMA_GLU:
            out.append(_emit_moe_wmma_glu(tname, bn))

    # Universal rare-quant WMMA BN=64 GLU (replaces 13 rare wmma_64_glu_* = -12 kernels; uniform-SGPR u32 qtype)
    rare_wmma_glu_body = """
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 32];
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    if (t_idx >= uni_u32_(meta[3])) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 64u);
    if (exp_id == 0xffffffffu) {
        const float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
        const bool sf16_z = ((flags & 32u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {
            if (sf16_z) {
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)zv;
                }
            } else {
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2;
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = zv;
                }
            }
        }
        return;
    }
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool use_nt_c = ((flags & 2u) != 0u);
    const bool b_is_uniq = ((flags & 4u) != 0u);
    const u32 wm = uni_u32_(wid & 3u), wn = uni_u32_(wid >> 2), n_base = uni_u32_(wn * 32u), tid_h = tid & 127u;
    const bool wave_active = (uni_u32_(n_base < m) != 0u);
    const bool has_tn1 = (uni_u32_(n_base + 16u < m) != 0u);
    const u32 sr2 = tid_h >> 1, g2 = tid_h & 1u, sw_a = (sr2 >> 1) & 3u;
    const u32 la_o0 = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_half = wn * 2048u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u);
    const bool a_row_ok  = (valid_rows == 64u) || (sr2 < valid_rows);
    const u64 a_nb1_my   = (wn == 0u) ? ag_nb1 : au_nb1;
    const u8 * a_row_ptr = ((wn == 0u) ? (ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1)
                                       : (au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1)) + (u64)sr2 * a_nb1_my;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 bmask = BLK - 1u;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < 64u) && (sr4 < m);
    const u32 b_row0 = b_active ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    moe_cptr_t bp0 = b_active ? (b_f16 + (u64)b_row0 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    f32x8 ag_0 = {0,0,0,0,0,0,0,0}, au_0 = {0,0,0,0,0,0,0,0}, ag_1 = {0,0,0,0,0,0,0,0}, au_1 = {0,0,0,0,0,0,0,0};
    const u32 nk = k >> 5;
    #pragma clang loop unroll(disable)
    for (u32 ki = 0u; ki < nk; ++ki) {
        const u32 kb = ki << 5;
        __attribute__((address_space(3))) u32 * dst0 = (__attribute__((address_space(3))) u32 *)(lds_a + la_half + la_o0);
        __attribute__((address_space(3))) u32 * dst1 = (__attribute__((address_space(3))) u32 *)(lds_a + la_half + la_o1);
        if (a_row_ok) {
            const u32 k0 = kb + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst0[p] = pack_f16x2_(f0, f1);
            }
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + 8u + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst1[p] = pack_f16x2_(f0, f1);
            }
        } else {
            *(__attribute__((address_space(3))) u32x4 *)dst0 = (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)dst1 = (u32x4){0,0,0,0};
        }
        if (b_wr_wave) {
            u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = pb0;
        }
        BARRIER();
        if (wave_active) {
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fg  = lds_load_f16x16_bk32_s_(lds_a, wm * 16u + lane_rc, ks);
                f16x16 fu  = lds_load_f16x16_bk32_s_(lds_a + 2048u, wm * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b, n_base + lane_rc, ks);
                if (has_tn1) {
                    f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b, n_base + 16u + lane_rc, ks);
                    ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                    au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                    ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                    au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                } else {
                    ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                    au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                }
            }
        }
        BARRIER();
    }
    {
        const bool out_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b;
        if (!out_sorted_f16) {
            if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
            BARRIER();
        }
        const u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)exp_id * bg_nb1 + (u64)row * 4u) : 0.0f;
            const float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)exp_id * bu_nb1 + (u64)row * 4u) : 0.0f;
            __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = n_base + lane_half + ii * 2u;
                if (tok < m) {
                    float val = glu_eval_(ag_0[ii] + bg_v, au_0[ii] + bu_v, glu_op, alpha, limit);
                    if (out_sorted_f16) {
                        cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                    } else {
                        u32 pair = lds_pr[tok];
                        moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                        if (use_nt_c) __builtin_nontemporal_store(val, cp); else *cp = val;
                    }
                }
            }
            if (has_tn1) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 16u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_1[ii] + bg_v, au_1[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) __builtin_nontemporal_store(val, cp); else *cp = val;
                        }
                    }
                }
            }
        }
    }
"""
    out.append(emit_kernel("k_moe_wmma_64_glu_rare",
                           ["const u8 * ag", "const u8 * au"] + wmma_glu_params[2:] + ["u32 qtype"],
                           rare_wmma_glu_body, occ_256))

    # =========================================================================
    # 3C. PREFILL WMMA FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM (BN=64)
    # =========================================================================
    wmma_dn_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t meta", "moe_cu32p_t sorted_pairs", "moe_cu32p_t tile_desc",
        "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 m_tiles", "u32 b_ne1", "u32 flags", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    def _emit_moe_wmma_down(tname, bn):
        is_64 = (bn == 64)
        bm = 128 if is_64 else 64
        bx = 256 if is_64 else 128
        is_nib = (tname in MOE_NIBBLE_SPLIT)
        sw_a_e = "((sr2 & 2u) | ((sr2 >> 2) & 1u))" if is_nib else "((sr2 >> 1) & 3u)"
        lf_a = "lds_load_f16x16_bk32_s2_" if is_nib else "lds_load_f16x16_bk32_s_"
        g_decl, g_init = _moe_iq_grid_lds(tname)
        row_bytes, is_sb, da_decl, da_load, da_commit = _moe_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1", "ta_", use_lds_g=True)
        if is_64:
            acc_i = "    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0};"
            has_d = "    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u);"
            def wmma_dn_blk(buf_e):
                if tname == "q8_0":
                    return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{
                    fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks);
                    acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1);
                    if (has2) {{
                        fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks);
                        acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                        if (has3) {{
                            fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks);
                            acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3);
                        }}
                    }}
                }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                if (has1) {{
                    f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                    if (has2) fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks);
                    acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, acc_1);
                    if (has2) {{
                        if (has3) fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks);
                        acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                        if (has3) {{
                            acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, acc_3);
                        }}
                    }}
                    __builtin_amdgcn_s_setprio(0);
                }} else {{
                    __builtin_amdgcn_s_setprio(1);
                    acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                    __builtin_amdgcn_s_setprio(0);
                }}
            }}"""
            epi_body = """        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            if (probs) {
                #define MOE_DN_AT_(BASE_, ACC_) do { \\
                    _Pragma("unroll") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            __builtin_amdgcn_global_atomic_fadd_f32( \\
                                (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1), \\
                                ((ACC_)[ii] * sa_v + bd_v) * lds_pr[tok]); \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_AT_(0u, acc_0);
                if (has1) MOE_DN_AT_(16u, acc_1);
                if (has2) MOE_DN_AT_(32u, acc_2);
                if (has3) MOE_DN_AT_(48u, acc_3);
                #undef MOE_DN_AT_
            } else {
                const u32 act_op = uni_u32_((flags >> 8) & 7u);
                const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
                __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
                #define MOE_DN_ST_(BASE_, ACC_) do { \\
                    _Pragma("unroll") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            float val_ = moe_act_eval_((ACC_)[ii] * sa_v + bd_v, act_op); \\
                            if (out_sorted_f16) { \\
                                cf16[(u64)(t_start + tok) * n + row] = (f16)val_; \\
                            } else { \\
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = val_; \\
                            } \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_ST_(0u, acc_0);
                if (has1) MOE_DN_ST_(16u, acc_1);
                if (has2) MOE_DN_ST_(32u, acc_2);
                if (has3) MOE_DN_ST_(48u, acc_3);
                #undef MOE_DN_ST_
            }
        }"""
        else:
            acc_i = "    f32x8 acc_0 = {0,0,0,0,0,0,0,0};"
            has_d = ""
            def wmma_dn_blk(buf_e):
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = lds_load_f16x16_bk32_s_(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                __builtin_amdgcn_s_setprio(0);
            }}"""
            epi_body = """        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = lane_half + ii * 2u;
                if (tok < m) {
                    __builtin_amdgcn_global_atomic_fadd_f32(
                        (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1),
                        (acc_0[ii] * sa_v + bd_v) * lds_pr[tok]);
                }
            }
        }"""

        b_ld_step = lambda kb_e: f"""            if (bp0) {{
                if (b_sorted_f16) {{
                    b0a.u = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)({kb_e}) * 2u);
                }} else {{
                    moe_cptr_t p_ = bp0 + (u64)({kb_e}) * 4u;
                    b0a.f = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                    b0b   = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                }}
            }}"""
        b_cm_step = lambda buf_e: f"""            if (b_wr_wave) {{
                if (b_sorted_f16) {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = b0a.u;
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = (u32x4){{
                        pack_f16x2_(b0a.f[0], b0a.f[1]), pack_f16x2_(b0a.f[2], b0a.f[3]),
                        pack_f16x2_(b0b[0], b0b[1]), pack_f16x2_(b0b[2], b0b[3])}};
                }}
            }}"""


        if is_sb:
            kloop = f"""    const u32 nsb = k >> 8;
    const u32 sb_off = uni_u32_((nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nsb > 0u) {{
        {da_decl}
        union {{ f32x4 f; u32x4 u; }} b0a; b0a.u = (u32x4){{0,0,0,0}};
        f32x4 b0b = {{0,0,0,0}};
        {{
            const u32 sb0 = sb_off;
            {da_load("sb0", "0u", True)}
            {b_ld_step("(sb0 << 8)")}
            {da_commit("lds_a[0]", "0u")}
            {b_cm_step("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u, nxt = cur ^ 1u, ni = ci + 1u, ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {da_load("sb_n", "ch_n", False)}
            {b_ld_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_blk("cur")}
            {da_commit("lds_a[nxt]", "ch_n")}
            {b_cm_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_dn_blk("last")}
        }}
    }}"""
        else:
            kloop = f"""    const u32 nk = k >> 5;
    const u32 k_off = uni_u32_((nk >= 32u) ? ((exp_id * 11u) & 31u) : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u));
    if (nk > 0u) {{
        {da_decl}
        union {{ f32x4 f; u32x4 u; }} b0a; b0a.u = (u32x4){{0,0,0,0}};
        f32x4 b0b = {{0,0,0,0}};
        {{
            const u32 kb0 = k_off << 5;
            {da_load("k_off", "0u", True)}
            {b_ld_step("kb0")}
            {da_commit("lds_a[0]", "0u")}
            {b_cm_step("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u, nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {da_load("kn", "0u", False)}
            {b_ld_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_blk("cur")}
            {da_commit("lds_a[nxt]", "0u")}
            {b_cm_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_dn_blk("last")}
        }}
    }}"""

        soa_setup = (
            "\n    const bool is_soa_a = (uni_u32_(flags & 16u) != 0u);"
            + ("\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 2) * (a_nb1 * 4u)) : ((u64)sr2 * a_nb1);"
               if tname == "mxfp4" else
               "\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 4) * (a_nb1 * 16u)) : ((u64)sr2 * a_nb1);")
            if tname in ("q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_1", "mxfp4") else ""
        )
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][{bm} * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
{g_decl}
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * {bm}u);
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += {bx // 16}u) {{
            if (out_sorted_f16) {{
                for (u32 r = (tid & 15u); r < {bm}u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < {bm}u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
{g_init}
    const u32 wid     = uni_u32_(tid >> 5);
    const u32 lane    = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
{has_d}
    const u32 sr2     = tid >> 1, g2 = tid & 1u, sw_a = {sw_a_e};
    const u32 la_o0   = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1   = la_o0 ^ 8u;
    const u32 la_lo   = sr2 * 32u + (g2 ^ sw_a) * 8u;
    const u32 la_hi   = sr2 * 32u + ((2u + g2) ^ sw_a) * 8u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < {bm}u) ? (n - m0) : {bm}u) : 0u);
    const bool a_row_ok  = (valid_rows == {bm}u) || (sr2 < valid_rows);
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1 + row_bytes) : 0u;
    const bool use_slc_a = (uni_u32_(((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL)) != 0u);
    moe_cptr_t a_tile   = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_a = moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);{soa_setup}
    const bool b_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < {bn}u) && (sr4 < m);
    moe_cptr_t bp0 = (moe_cptr_t)0;
    if (b_active) {{
        if (b_sorted_f16) {{
            bp0 = b + (u64)(t_start + sr4) * ((u64)k * 2u) + (u64)g4 * 16u;
        }} else {{
            u32 pair = sorted_pairs[t_start + sr4];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }}
    }}
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
{acc_i}
{kloop}
    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b[0];
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn});
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + {bn});
        if (probs || (uni_u32_(flags & 64u) == 0u)) {{
            BARRIER();
            if (tid < m) {{
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }}
            BARRIER();
        }}
{epi_body}
    }}
"""
        return emit_kernel(f"k_moe_wmma_{bn}_down_wsum_{tname}", wmma_dn_params, body,
                           occ_256 if is_64 else occ_128)

    for bn in (64,):
        for tname in MOE_WMMA_DN:
            out.append(_emit_moe_wmma_down(tname, bn))

    # Universal rare-quant WMMA BN=64 DOWN+WSUM (replaces 13 rare wmma_64_down_wsum_* = -12 kernels; uniform-SGPR u32 qtype)
    rare_wmma_dn_body = """
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 32];
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 128u);
    if (!probs && exp_id == 0xffffffffu) {
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {
            if (out_sorted_f16) {
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }
            } else {
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }
            }
        }
        return;
    }
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u);
    const u32 sr2     = tid >> 1, g2 = tid & 1u, sw_a = (sr2 >> 1) & 3u;
    const u32 la_o0   = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1   = la_o0 ^ 8u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u);
    const bool a_row_ok  = (valid_rows == 128u) || (sr2 < valid_rows);
    const u8 * a_row_ptr = as + (u64)exp_id * a_nb2 + (u64)(m0 + sr2) * a_nb1;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 bmask = BLK - 1u;
    const bool b_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < 64u) && (sr4 < m);
    moe_cptr_t bp0 = (moe_cptr_t)0;
    if (b_active) {
        if (b_sorted_f16) {
            bp0 = b + (u64)(t_start + sr4) * ((u64)k * 2u) + (u64)g4 * 16u;
        } else {
            u32 pair = sorted_pairs[t_start + sr4];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }
    }
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0};
    const u32 nk = k >> 5;
    #pragma clang loop unroll(disable)
    for (u32 ki = 0u; ki < nk; ++ki) {
        const u32 kb = ki << 5;
        __attribute__((address_space(3))) u32 * dst0 = (__attribute__((address_space(3))) u32 *)(lds_a + la_o0);
        __attribute__((address_space(3))) u32 * dst1 = (__attribute__((address_space(3))) u32 *)(lds_a + la_o1);
        if (a_row_ok) {
            const u32 k0 = kb + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst0[p] = pack_f16x2_(f0, f1);
            }
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + 8u + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst1[p] = pack_f16x2_(f0, f1);
            }
        } else {
            *(__attribute__((address_space(3))) u32x4 *)dst0 = (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)dst1 = (u32x4){0,0,0,0};
        }
        if (b_wr_wave) {
            if (!bp0) {
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = (u32x4){0,0,0,0};
            } else if (b_sorted_f16) {
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb * 2u);
            } else {
                moe_cptr_t p_ = bp0 + (u64)kb * 4u;
                f32x4 b0a = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                f32x4 b0b = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = (u32x4){
                    pack_f16x2_(b0a[0], b0a[1]), pack_f16x2_(b0a[2], b0a[3]),
                    pack_f16x2_(b0b[0], b0b[1]), pack_f16x2_(b0b[2], b0b[3])};
            }
        }
        BARRIER();
        #pragma unroll
        for (u32 ks = 0u; ks < 32u; ks += 16u) {
            f16x16 fa  = lds_load_f16x16_bk32_s_(lds_a, wid * 16u + lane_rc, ks);
            f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b, lane_rc, ks);
            acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
            if (has1) {
                fb0 = lds_load_f16x16_bk32_s_(lds_b, 16u + lane_rc, ks);
                acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1);
                if (has2) {
                    fb0 = lds_load_f16x16_bk32_s_(lds_b, 32u + lane_rc, ks);
                    acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                    if (has3) {
                        fb0 = lds_load_f16x16_bk32_s_(lds_b, 48u + lane_rc, ks);
                        acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3);
                    }
                }
            }
        }
        BARRIER();
    }
    {
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b;
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + 64);
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + 64);
        if (probs || (uni_u32_(flags & 64u) == 0u)) {
            if (tid < m) {
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }
            BARRIER();
        }
        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            if (probs) {
                #define MOE_DN_AT_(BASE_, ACC_) do { \\
                    _Pragma("unroll") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            __builtin_amdgcn_global_atomic_fadd_f32( \\
                                (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1), \\
                                ((ACC_)[ii] * sa_v + bd_v) * lds_pr[tok]); \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_AT_(0u, acc_0);
                if (has1) MOE_DN_AT_(16u, acc_1);
                if (has2) MOE_DN_AT_(32u, acc_2);
                if (has3) MOE_DN_AT_(48u, acc_3);
                #undef MOE_DN_AT_
            } else {
                const u32 act_op = uni_u32_((flags >> 8) & 7u);
                const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
                __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
                #define MOE_DN_ST_(BASE_, ACC_) do { \\
                    _Pragma("unroll") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            float val_ = moe_act_eval_((ACC_)[ii] * sa_v + bd_v, act_op); \\
                            if (out_sorted_f16) { \\
                                cf16[(u64)(t_start + tok) * n + row] = (f16)val_; \\
                            } else { \\
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = val_; \\
                            } \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_ST_(0u, acc_0);
                if (has1) MOE_DN_ST_(16u, acc_1);
                if (has2) MOE_DN_ST_(32u, acc_2);
                if (has3) MOE_DN_ST_(48u, acc_3);
                #undef MOE_DN_ST_
            }
        }
    }
"""
    out.append(emit_kernel("k_moe_wmma_64_down_wsum_rare",
                           ["const u8 * as"] + wmma_dn_params[1:] + ["u32 qtype"],
                           rare_wmma_dn_body, occ_256))

    return out
