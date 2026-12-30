"""gfx1151 KFD kernel family module: norm_rope (consolidated <= 15 kernels)."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403
from .c11_common import C11_HELPERS_SRC, emit_c11_load_codes

# ---------------------------------------------------------------------------
# 1. Normalization (1 kernel: k_norm_generic)
#    Modes:
#      0 = rms_norm_f32 (bx=32, strided a_nb0/d_nb0)
#      1 = rms_norm_bf16 (bx=32, strided a_nb0/d_nb0)
#      2 = rms_norm_f32_v4_32 (bx=256, 8 rows/WG, contiguous f32x4)
#      3 = rms_norm_f32_v4_256 (bx=256, 1 row/WG, contiguous f32x4, single-pass <= 8192)
#      4 = rms_norm_bf16_256 (bx=256, 1 row/WG, contiguous bf16)
#      5 = norm_f32 (bx=32, strided a_nb0/d_nb0, LayerNorm)
#      6 = norm_f32_256 (bx=256, 1 row/WG, contiguous LayerNorm)
# ---------------------------------------------------------------------------

def emit_norm_kernels():
    out = []
    out.append(emit_kernel("k_norm_generic",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "float eps", "u32 mode"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 rows = ne1 * ne2 * ne3;

    if (__builtin_expect(mode == 3u, 1)) {
        // Fast F32 RMS norm: 256-thread (8 warps) f32x4, single-pass up to ne0 <= 8192
        const u32 row = WG_X();
        if (row >= rows) return;
        u32 i1 = row, i2 = 0u, i3 = 0u;
        if (ne2 > 1u || ne3 > 1u) {
            u32 t = row;
            i1 = t % ne1; t /= ne1;
            i2 = t % ne2;
            i3 = t / ne2;
        }
        const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
        f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
        const u32 n4 = ne0 >> 2;
        const float inv_ne0 = fast_rcpf_((float) ne0);
        if (n4 <= 1024u) {
            f32x4 v0 = (tid +   0u < n4) ? xp[tid +   0u] : (f32x4){0,0,0,0};
            f32x4 v1 = (tid + 256u < n4) ? xp[tid + 256u] : (f32x4){0,0,0,0};
            f32x4 v2 = (tid + 512u < n4) ? xp[tid + 512u] : (f32x4){0,0,0,0};
            f32x4 v3 = (tid + 768u < n4) ? xp[tid + 768u] : (f32x4){0,0,0,0};
            float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                      + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                      + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                      + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]);
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) * inv_ne0 + eps);
            if (tid +   0u < n4) yp[tid +   0u] = v0 * inv;
            if (tid + 256u < n4) yp[tid + 256u] = v1 * inv;
            if (tid + 512u < n4) yp[tid + 512u] = v2 * inv;
            if (tid + 768u < n4) yp[tid + 768u] = v3 * inv;
        } else if (n4 <= 2048u) {
            f32x4 v0 = xp[tid +    0u];
            f32x4 v1 = xp[tid +  256u];
            f32x4 v2 = xp[tid +  512u];
            f32x4 v3 = xp[tid +  768u];
            f32x4 v4 = (tid + 1024u < n4) ? xp[tid + 1024u] : (f32x4){0,0,0,0};
            f32x4 v5 = (tid + 1280u < n4) ? xp[tid + 1280u] : (f32x4){0,0,0,0};
            f32x4 v6 = (tid + 1536u < n4) ? xp[tid + 1536u] : (f32x4){0,0,0,0};
            f32x4 v7 = (tid + 1792u < n4) ? xp[tid + 1792u] : (f32x4){0,0,0,0};
            float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                      + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                      + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                      + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3])
                      + (v4[0]*v4[0]+v4[1]*v4[1]+v4[2]*v4[2]+v4[3]*v4[3])
                      + (v5[0]*v5[0]+v5[1]*v5[1]+v5[2]*v5[2]+v5[3]*v5[3])
                      + (v6[0]*v6[0]+v6[1]*v6[1]+v6[2]*v6[2]+v6[3]*v6[3])
                      + (v7[0]*v7[0]+v7[1]*v7[1]+v7[2]*v7[2]+v7[3]*v7[3]);
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) * inv_ne0 + eps);
            yp[tid +   0u] = v0 * inv;
            yp[tid + 256u] = v1 * inv;
            yp[tid + 512u] = v2 * inv;
            yp[tid + 768u] = v3 * inv;
            if (tid + 1024u < n4) yp[tid + 1024u] = v4 * inv;
            if (tid + 1280u < n4) yp[tid + 1280u] = v5 * inv;
            if (tid + 1536u < n4) yp[tid + 1536u] = v6 * inv;
            if (tid + 1792u < n4) yp[tid + 1792u] = v7 * inv;
        } else {
            float sum = 0.0f;
            for (u32 idx = tid; idx < n4; idx += 256u) {
                f32x4 v = xp[idx];
                sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            }
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) * inv_ne0 + eps);
            for (u32 idx = tid; idx < n4; idx += 256u) {
                yp[idx] = xp[idx] * inv;
            }
        }
        return;
    }

    if (mode == 2u) {
        // Fast F32 RMS norm: 1-wave register-cached single-pass (8 rows/WG, bx=256)
        const u32 row = WG_X() * 8u + wid;
        if (row >= rows) return;
        u32 i1 = row, i2 = 0u, i3 = 0u;
        if (ne2 > 1u || ne3 > 1u) {
            u32 t = row;
            i1 = t % ne1; t /= ne1;
            i2 = t % ne2;
            i3 = t / ne2;
        }
        const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
        f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
        const u32 n4 = ne0 >> 2;
        const float inv_ne0 = fast_rcpf_((float) ne0);
        if (n4 <= 32u) {
            f32x4 v0 = (lane < n4) ? xp[lane] : (f32x4){0,0,0,0};
            float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3];
            float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
            if (lane < n4) yp[lane] = v0 * inv;
        } else if (n4 <= 64u) {
            f32x4 v0 = xp[lane];
            f32x4 v1 = (lane + 32u < n4) ? xp[lane + 32u] : (f32x4){0,0,0,0};
            float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                      + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
            float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
            yp[lane] = v0 * inv;
            if (lane + 32u < n4) yp[lane + 32u] = v1 * inv;
        } else if (n4 <= 128u) {
            f32x4 v0 = xp[lane +  0u];
            f32x4 v1 = xp[lane + 32u];
            f32x4 v2 = (lane + 64u < n4) ? xp[lane + 64u] : (f32x4){0,0,0,0};
            f32x4 v3 = (lane + 96u < n4) ? xp[lane + 96u] : (f32x4){0,0,0,0};
            float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                      + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3]
                      + v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2] + v2[3]*v2[3]
                      + v3[0]*v3[0] + v3[1]*v3[1] + v3[2]*v3[2] + v3[3]*v3[3];
            float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
            yp[lane +  0u] = v0 * inv;
            yp[lane + 32u] = v1 * inv;
            if (lane + 64u < n4) yp[lane + 64u] = v2 * inv;
            if (lane + 96u < n4) yp[lane + 96u] = v3 * inv;
        } else if (n4 <= 256u) {
            f32x4 v0 = xp[lane +   0u], v1 = xp[lane +  32u], v2 = xp[lane +  64u], v3 = xp[lane +  96u];
            f32x4 v4 = (lane + 128u < n4) ? xp[lane + 128u] : (f32x4){0,0,0,0};
            f32x4 v5 = (lane + 160u < n4) ? xp[lane + 160u] : (f32x4){0,0,0,0};
            f32x4 v6 = (lane + 192u < n4) ? xp[lane + 192u] : (f32x4){0,0,0,0};
            f32x4 v7 = (lane + 224u < n4) ? xp[lane + 224u] : (f32x4){0,0,0,0};
            float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                      + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3]
                      + v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2] + v2[3]*v2[3]
                      + v3[0]*v3[0] + v3[1]*v3[1] + v3[2]*v3[2] + v3[3]*v3[3]
                      + v4[0]*v4[0] + v4[1]*v4[1] + v4[2]*v4[2] + v4[3]*v4[3]
                      + v5[0]*v5[0] + v5[1]*v5[1] + v5[2]*v5[2] + v5[3]*v5[3]
                      + v6[0]*v6[0] + v6[1]*v6[1] + v6[2]*v6[2] + v6[3]*v6[3]
                      + v7[0]*v7[0] + v7[1]*v7[1] + v7[2]*v7[2] + v7[3]*v7[3];
            float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
            yp[lane +  0u] = v0 * inv; yp[lane + 32u] = v1 * inv;
            yp[lane + 64u] = v2 * inv; yp[lane + 96u] = v3 * inv;
            if (lane + 128u < n4) yp[lane + 128u] = v4 * inv;
            if (lane + 160u < n4) yp[lane + 160u] = v5 * inv;
            if (lane + 192u < n4) yp[lane + 192u] = v6 * inv;
            if (lane + 224u < n4) yp[lane + 224u] = v7 * inv;
        } else {
            float sum = 0.0f;
            for (u32 idx = lane; idx < n4; idx += 32u) {
                f32x4 v = xp[idx];
                sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
            }
            float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
            for (u32 idx = lane; idx < n4; idx += 32u) yp[idx] = xp[idx] * inv;
        }
        return;
    }

    const u32 row = WG_X();
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xpb = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * ypb = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;

    if (mode == 4u) {
        // Fast BF16 RMS norm 256-thread
        const u16 * xp = (const u16 *) xpb;
        u16 * yp = (u16 *) ypb;
        if ((ne0 & 7u) == 0u && ((((u64)xp) | ((u64)yp)) & 15u) == 0u) {
            const u32x4 * xp8 = (const u32x4 *) xp;
            u32x4 * yp8 = (u32x4 *) yp;
            const u32 n8 = ne0 >> 3;
            if (n8 <= 512u) {
                u32x4 buf[2];
                float sum = 0.0f;
                u32 cnt = 0u;
                for (u32 idx = tid; idx < n8; idx += 256u) {
                    u32x4 v = xp8[idx];
                    buf[cnt++] = v;
                    float f0 = u32_as_f32_(v[0] << 16), f1 = u32_as_f32_(v[0] & 0xffff0000u);
                    float f2 = u32_as_f32_(v[1] << 16), f3 = u32_as_f32_(v[1] & 0xffff0000u);
                    float f4 = u32_as_f32_(v[2] << 16), f5 = u32_as_f32_(v[2] & 0xffff0000u);
                    float f6 = u32_as_f32_(v[3] << 16), f7 = u32_as_f32_(v[3] & 0xffff0000u);
                    sum += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
                }
                float ws = w12_23_warp_sum_dpp_(sum);
                if (lane == 0u) lds_s[wid] = ws;
                BARRIER();
                float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) / (float) ne0 + eps);
                u32 j = 0u;
                for (u32 idx = tid; idx < n8; idx += 256u) {
                    u32x4 v = buf[j++];
                    yp8[idx] = (u32x4){
                        pack_bf16x2_(u32_as_f32_(v[0] << 16) * inv, u32_as_f32_(v[0] & 0xffff0000u) * inv),
                        pack_bf16x2_(u32_as_f32_(v[1] << 16) * inv, u32_as_f32_(v[1] & 0xffff0000u) * inv),
                        pack_bf16x2_(u32_as_f32_(v[2] << 16) * inv, u32_as_f32_(v[2] & 0xffff0000u) * inv),
                        pack_bf16x2_(u32_as_f32_(v[3] << 16) * inv, u32_as_f32_(v[3] & 0xffff0000u) * inv)
                    };
                }
                return;
            }
            float sum = 0.0f;
            for (u32 idx = tid; idx < n8; idx += 256u) {
                u32x4 v = xp8[idx];
                float f0 = u32_as_f32_(v[0] << 16), f1 = u32_as_f32_(v[0] & 0xffff0000u);
                float f2 = u32_as_f32_(v[1] << 16), f3 = u32_as_f32_(v[1] & 0xffff0000u);
                float f4 = u32_as_f32_(v[2] << 16), f5 = u32_as_f32_(v[2] & 0xffff0000u);
                float f6 = u32_as_f32_(v[3] << 16), f7 = u32_as_f32_(v[3] & 0xffff0000u);
                sum += f0*f0 + f1*f1 + f2*f2 + f3*f3 + f4*f4 + f5*f5 + f6*f6 + f7*f7;
            }
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) / (float) ne0 + eps);
            for (u32 idx = tid; idx < n8; idx += 256u) {
                u32x4 v = xp8[idx];
                yp8[idx] = (u32x4){
                    pack_bf16x2_(u32_as_f32_(v[0] << 16) * inv, u32_as_f32_(v[0] & 0xffff0000u) * inv),
                    pack_bf16x2_(u32_as_f32_(v[1] << 16) * inv, u32_as_f32_(v[1] & 0xffff0000u) * inv),
                    pack_bf16x2_(u32_as_f32_(v[2] << 16) * inv, u32_as_f32_(v[2] & 0xffff0000u) * inv),
                    pack_bf16x2_(u32_as_f32_(v[3] << 16) * inv, u32_as_f32_(v[3] & 0xffff0000u) * inv)
                };
            }
            return;
        }
        float sum = 0.0f;
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            float x = bf16_to_f32(xp[idx]);
            sum += x * x;
        }
        float ws = w12_23_warp_sum_dpp_(sum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_s) / (float) ne0 + eps);
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            yp[idx] = f32_to_bf16(bf16_to_f32(xp[idx]) * inv);
        }
        return;
    }

    if (mode == 6u) {
        // LayerNorm F32 256-thread
        if ((ne0 & 3u) == 0u && ((((u64)xpb) | ((u64)ypb)) & 15u) == 0u) {
            const f32x4 * xp4 = (const f32x4 *) xpb;
            f32x4 * yp4 = (f32x4 *) ypb;
            const u32 n4 = ne0 >> 2;
            if (n4 <= 1024u) {
                f32x4 buf[4];
                float sum = 0.0f;
                u32 cnt = 0u;
                for (u32 idx = tid; idx < n4; idx += 256u) {
                    f32x4 v = xp4[idx];
                    buf[cnt++] = v;
                    sum += v[0] + v[1] + v[2] + v[3];
                }
                float ws = w12_23_warp_sum_dpp_(sum);
                if (lane == 0u) lds_s[wid] = ws;
                BARRIER();
                float mean = w12_23_lds8_sum_(lds_s) / (float) ne0;
                float var = 0.0f;
                for (u32 j = 0u; j < cnt; ++j) {
                    f32x4 d = buf[j] - mean;
                    buf[j] = d;
                    var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
                }
                float wv = w12_23_warp_sum_dpp_(var);
                if (lane == 0u) lds_v[wid] = wv;
                BARRIER();
                float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_v) / (float) ne0 + eps);
                u32 j = 0u;
                for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = buf[j++] * inv;
                return;
            }
            float sum = 0.0f;
            for (u32 idx = tid; idx < n4; idx += 256u) {
                f32x4 v = xp4[idx];
                sum += v[0] + v[1] + v[2] + v[3];
            }
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float mean = w12_23_lds8_sum_(lds_s) / (float) ne0;
            float var = 0.0f;
            for (u32 idx = tid; idx < n4; idx += 256u) {
                f32x4 d = xp4[idx] - mean;
                var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
            }
            float wv = w12_23_warp_sum_dpp_(var);
            if (lane == 0u) lds_v[wid] = wv;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_v) / (float) ne0 + eps);
            for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = (xp4[idx] - mean) * inv;
            return;
        }
        const float * xp = (const float *) xpb;
        float * yp = (float *) ypb;
        float sum = 0.0f;
        for (u32 idx = tid; idx < ne0; idx += 256u) sum += xp[idx];
        float ws = w12_23_warp_sum_dpp_(sum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float mean = w12_23_lds8_sum_(lds_s) / (float) ne0;
        float var = 0.0f;
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            float x = xp[idx] - mean;
            var += x * x;
        }
        float wv = w12_23_warp_sum_dpp_(var);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_v) / (float) ne0 + eps);
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            yp[idx] = (xp[idx] - mean) * inv;
        }
        return;
    }

    if (mode == 5u) {
        // LayerNorm F32 32-thread strided
        float sum = 0.0f;
        for (u32 idx = lane; idx < ne0; idx += 32u) sum += *(const float *) (xpb + (u64) idx * a_nb0);
        float mean = w12_23_warp_sum_dpp_(sum) / (float) ne0;
        float var = 0.0f;
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float x = *(const float *) (xpb + (u64) idx * a_nb0) - mean;
            var += x * x;
        }
        float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(var) / (float) ne0 + eps);
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float x = *(const float *) (xpb + (u64) idx * a_nb0) - mean;
            *(float *) (ypb + (u64) idx * d_nb0) = x * inv;
        }
        return;
    }

    if (mode == 1u) {
        // Generic RMS norm BF16 (32-thread strided)
        float sum = 0.0f;
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float x = bf16_to_f32(*(const u16 *) (xpb + (u64) idx * a_nb0));
            sum += x * x;
        }
        float tot = w12_23_warp_sum_dpp_(sum);
        float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float v = bf16_to_f32(*(const u16 *) (xpb + (u64) idx * a_nb0)) * inv;
            *(u16 *) (ypb + (u64) idx * d_nb0) = f32_to_bf16(v);
        }
        return;
    }

    // mode == 0u: Generic RMS norm F32 (32-thread strided)
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float x = *(const float *) (xpb + (u64) idx * a_nb0);
        sum += x * x;
    }
    float tot = w12_23_warp_sum_dpp_(sum);
    float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float v = *(const float *) (xpb + (u64) idx * a_nb0) * inv;
        *(float *) (ypb + (u64) idx * d_nb0) = v;
    }
""", attrs="amdgpu_flat_work_group_size(32, 256)"))
    return out


def emit_fused_decode_kernels():
    # Standalone hot 0-LDS 32-thread MoE router top-k kernel (n_exp <= 512, Radiance P-key selection);
    # remaining decode fusions live in k_decode_fused_op (emit_w14a_kernels).
    out = []
    out.append(r"""
static inline __attribute__((always_inline)) u32 rt_ord_f32_(float x) {
    union { float f; u32 u; } cv;
    cv.f = x;
    u32 u = cv.u;
    const bool is_nan = ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u);
    if (u == 0x80000000u) u = 0u;
    const u32 ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return is_nan ? 0u : ord;
}
static inline __attribute__((always_inline)) float rt_unord_f32_(u32 ord) {
    return u32_as_f32_((ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord);
}
static inline __attribute__((always_inline)) u64 rt_warp_min_u64_dpp_(u64 v) {
    u32 lo = (u32)v, hi = (u32)(v >> 32), olo, ohi;
    #define RT_MIN64_STEP_(OP_) do { \
        __asm__("v_mov_b32_dpp %0, %1 " OP_ " row_mask:0xf bank_mask:0xf" : "=v"(olo) : "v"(lo)); \
        __asm__("v_mov_b32_dpp %0, %1 " OP_ " row_mask:0xf bank_mask:0xf" : "=v"(ohi) : "v"(hi)); \
        const u64 ov_ = ((u64)ohi << 32) | (u64)olo; \
        if (ov_ < v) { v = ov_; lo = olo; hi = ohi; } \
    } while (0)
    RT_MIN64_STEP_("quad_perm:[1,0,3,2]");
    RT_MIN64_STEP_("quad_perm:[2,3,0,1]");
    RT_MIN64_STEP_("row_half_mirror");
    RT_MIN64_STEP_("row_mirror");
    #undef RT_MIN64_STEP_
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(olo) : "v"(lo));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(ohi) : "v"(hi));
    const u64 ov = ((u64)ohi << 32) | (u64)olo;
    return (ov < v) ? ov : v;
}
""")
    out.append(emit_kernel("k_moe_router_topk_f32",
        ["const float * logits", "const float * bias", "i32 * idx_dst", "float * probs_dst",
         "u32 n_exp", "u32 k_top", "u32 n_rows", "float sm_scale", "float clamp_min", "float clamp_max",
         "u64 l_nb1", "u64 i_nb1", "u64 p_nb1"], r"""
    const u32 lane = LID_X();
    const u32 row  = WG_X();
    if (row >= n_rows || n_exp == 0u || k_top == 0u) return;
    const float * lr = (const float *)((const u8 *)logits + (u64)row * l_nb1);
    i32 * ir = (i32 *)((u8 *)idx_dst + (u64)row * i_nb1);
    float * pr = (float *)((u8 *)probs_dst + (u64)row * p_nb1);
    const bool pre_sm = (clamp_min >= 0.0f);
    float out_v = 0.0f;
    u32   out_i = 0u;

    #define RT_SELECT_BODY_(MAXOWN_) do { \
        float v[MAXOWN_]; \
        _Pragma("unroll") \
        for (u32 i = 0u; i < (MAXOWN_); ++i) { \
            const u32 e = lane + i * 32u; \
            const u32 idx = (e < n_exp) ? e : 0u; \
            v[i] = lr[idx]; \
            if (bias) v[i] += bias[idx]; \
        } \
        if (pre_sm) { \
            float lmax = neg_inf_f(); \
            _Pragma("unroll") \
            for (u32 i = 0u; i < (MAXOWN_); ++i) { \
                const u32 e = lane + i * 32u; \
                if (e < n_exp) { v[i] *= sm_scale; if (v[i] > lmax) lmax = v[i]; } \
            } \
            const float gmax = w12_23_warp_max_dpp_(lmax); \
            float lsum = 0.0f; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < (MAXOWN_); ++i) { \
                const u32 e = lane + i * 32u; \
                const float ev = (e < n_exp && v[i] > neg_inf_f()) ? fast_expf_(v[i] - gmax) : 0.0f; \
                v[i] = ev; \
                lsum += ev; \
            } \
            const float gsum = w12_23_warp_sum_dpp_(lsum); \
            const float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < (MAXOWN_); ++i) { \
                const u32 e = lane + i * 32u; \
                v[i] = (e < n_exp && gsum > 0.0f) ? (v[i] * inv_g) : neg_inf_f(); \
            } \
        } \
        u32 ord[MAXOWN_]; \
        _Pragma("unroll") \
        for (u32 i = 0u; i < (MAXOWN_); ++i) { \
            const u32 e = lane + i * 32u; \
            ord[i] = (e < n_exp) ? rt_ord_f32_(v[i]) : 0u; \
        } \
        u64 P = 0xffffffffffffffffull; \
        for (u32 t = 0u; t < k_top; ++t) { \
            u64 d = 0xffffffffffffffffull; \
            _Pragma("unroll") \
            for (u32 i = 0u; i < (MAXOWN_); ++i) { \
                const u32 e = lane + i * 32u; \
                const u64 ki = (ord[i] != 0u) ? (((u64)ord[i] << 10) | ((~e) & 0x3ffu)) : 0ull; \
                const u64 diff = P - ki; \
                if (diff < d) d = diff; \
            } \
            const u64 best = P - rt_warp_min_u64_dpp_(d); \
            u32 bi; \
            float bv; \
            if (best == 0ull) { \
                bi = t % n_exp; \
                bv = pre_sm ? 0.0f : neg_inf_f(); \
            } else { \
                bi = (~(u32)best) & 0x3ffu; \
                if (bi >= n_exp) bi = t % n_exp; \
                bv = rt_unord_f32_((u32)(best >> 10)); \
                P = best - 1ull; \
            } \
            if (lane == t) { out_v = bv; out_i = bi; } \
        } \
    } while (0)

    if (n_exp <= 256u) {
        RT_SELECT_BODY_(8u);
    } else {
        RT_SELECT_BODY_(16u);
    }
    #undef RT_SELECT_BODY_

    if (pre_sm) {
        float gv = (lane < k_top && out_v > neg_inf_f()) ? out_v : 0.0f;
        float psum = w12_23_warp_sum_dpp_(gv);
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32) out_i;
            pr[lane] = gv * inv;
        }
    } else {
        float sv = (lane < k_top) ? (out_v * sm_scale) : neg_inf_f();
        float km = w12_23_warp_max_dpp_(sv);
        float ke = (lane < k_top && sv > neg_inf_f()) ? fast_expf_(sv - km) : 0.0f;
        float ks = w12_23_warp_sum_dpp_(ke);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32) out_i;
            pr[lane] = ke * kinv;
        }
    }
""", attrs="amdgpu_flat_work_group_size(32, 32)"))
    return out


# ---------------------------------------------------------------------------
# 2. RoPE (1 kernel: k_rope_generic)
#    dtype: 0=F32, 1=F16, 2=BF16; is_vision: 0=standard/NeoX/MROPE/IMROPE, 1=vision
#    Note: log2_ts = log2f(theta_scale) for BOTH standard and vision modes.
# ---------------------------------------------------------------------------

def emit_rope_kernels():
    out = []
    rope_body = r"""
    const u32 lane = LID_X() & 31u;
    const u32 warp_id = WG_X() * wpw + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (rows == 0u) return;

    u32 h_group = 1u;
    if (ne1 >= 2u && rows >= 320u) {
        u32 max_g = rows / 160u;
        if (max_g > ne1) max_g = ne1;
        if (max_g >= 16u) h_group = 16u;
        else if (max_g >= 8u) h_group = 8u;
        else if (max_g >= 4u) h_group = 4u;
        else if (max_g >= 2u) h_group = 2u;
    }
    const u32 h_chunks = (h_group == 1u) ? ne1 : ((ne1 + h_group - 1u) / h_group);
    const u32 active_warps = h_chunks * ne2 * ne3;
    if (warp_id >= active_warps) return;

    u32 hc = (h_chunks == 1u) ? 0u : (warp_id % h_chunks);
    u32 t  = (h_chunks == 1u) ? warp_id : (warp_id / h_chunks);
    u32 i2 = (ne2 == 1u) ? 0u : (t % ne2);
    u32 i3 = (ne2 == 1u) ? t : (t / ne2);
    const u32 h0 = hc * h_group;
    const u32 h1 = (h0 + h_group < ne1) ? (h0 + h_group) : ne1;

    const u8 * sp_tok = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u8 * dp_tok = dst + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;

    const bool mrope_used = (mode & 8u) != 0u;
    const bool is_imrope = (mode == 40u);
    const u32 npairs = n_dims >> 1;
    const float pos_t = (float) pos[i2];
    const float pos_h = mrope_used ? (float) pos[i2 + ne2] : 0.0f;
    const float pos_w = mrope_used ? (float) pos[i2 + 2u * ne2] : 0.0f;
    const float pos_e = mrope_used ? (float) pos[i2 + 3u * ne2] : 0.0f;
    const u32 sect_dims = s0 + s1 + s2 + s3;
    const u32 sec_w = s0 + s1;
    const float inv_corr = (ext_factor != 0.0f) ? fast_rcpf_(fmaxf_(0.001f, corr1 - corr0)) : 0.0f;

    for (u32 p = lane; p < npairs; p += 32u) {
        float pow_p = exp2f_hw_((float) p * log2_ts);
        float base_pos = pos_t;
        if (mrope_used) {
            u32 sector = (sect_dims == 0u || p < sect_dims) ? p : (p % sect_dims);
            if (is_imrope) {
                u32 q3 = (u32)(((u64)sector * 0xaaaaaaabull) >> 33);
                u32 r3 = sector - q3 * 3u;
                if (r3 == 1u && sector < 3u * s1) base_pos = pos_h;
                else if (r3 == 2u && sector < 3u * s2) base_pos = pos_w;
                else if (r3 == 0u && sector < 3u * s0) base_pos = pos_t;
                else base_pos = pos_e;
            } else {
                if (sector >= s0 && sector < sec_w) base_pos = pos_h;
                else if (sector >= sec_w && sector < sec_w + s2) base_pos = pos_w;
                else if (sector >= sec_w + s2) base_pos = pos_e;
                else base_pos = pos_t;
            }
        }
        float theta_raw = base_pos * pow_p;
        if (freq) theta_raw /= freq[p];
        float theta = freq_scale * theta_raw;
        if (ext_factor != 0.0f) {
            float y = ((float) p - corr0) * inv_corr;
            float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
            float mix = ramp * ext_factor;
            theta = theta * (1.0f - mix) + theta_raw * mix;
        }
        float c = cosf(theta) * mscale;
        float sn = sinf(theta) * mscale * sin_sign;
        if (mode == 0u) {
            u32 h = h0;
            for (; h + 15u < h1; h += 16u) {
                float a_[16], b_[16];
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                #pragma unroll
                for (u32 i_ = 0u; i_ < 16u; ++i_) {
                    LOAD_PAIR(n_offs + 2u * p, x0_, x1_);
                    a_[i_] = x0_; b_[i_] = x1_;
                    sp += s_nb1;
                }
                __builtin_amdgcn_sched_barrier(0);
                u8 * dp = dp_tok + (u64) h * d_nb1;
                #pragma unroll
                for (u32 i_ = 0u; i_ < 16u; ++i_) {
                    STORE_PAIR(n_offs + 2u * p, a_[i_] * c - b_[i_] * sn, a_[i_] * sn + b_[i_] * c);
                    dp += d_nb1;
                }
            }
            for (; h + 7u < h1; h += 8u) {
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                LOAD_PAIR(n_offs + 2u * p, x0_0, x1_0);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_1, x1_1);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_2, x1_2);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_3, x1_3);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_4, x1_4);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_5, x1_5);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_6, x1_6);
                sp += s_nb1; LOAD_PAIR(n_offs + 2u * p, x0_7, x1_7);
                __builtin_amdgcn_sched_barrier(0);
                u8 * dp = dp_tok + (u64) h * d_nb1;
                STORE_PAIR(n_offs + 2u * p, x0_0 * c - x1_0 * sn, x0_0 * sn + x1_0 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_1 * c - x1_1 * sn, x0_1 * sn + x1_1 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_2 * c - x1_2 * sn, x0_2 * sn + x1_2 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_3 * c - x1_3 * sn, x0_3 * sn + x1_3 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_4 * c - x1_4 * sn, x0_4 * sn + x1_4 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_5 * c - x1_5 * sn, x0_5 * sn + x1_5 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_6 * c - x1_6 * sn, x0_6 * sn + x1_6 * c);
                dp += d_nb1; STORE_PAIR(n_offs + 2u * p, x0_7 * c - x1_7 * sn, x0_7 * sn + x1_7 * c);
            }
            for (; h < h1; ++h) {
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                u8 * dp = dp_tok + (u64) h * d_nb1;
                LOAD_PAIR(n_offs + 2u * p, x0, x1);
                STORE_PAIR(n_offs + 2u * p, x0 * c - x1 * sn, x0 * sn + x1 * c);
            }
        } else {
            u32 h = h0;
            for (; h + 15u < h1; h += 16u) {
                float a_[16], b_[16];
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                #pragma unroll
                for (u32 i_ = 0u; i_ < 16u; ++i_) {
                    LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_, x1_);
                    a_[i_] = x0_; b_[i_] = x1_;
                    sp += s_nb1;
                }
                __builtin_amdgcn_sched_barrier(0);
                u8 * dp = dp_tok + (u64) h * d_nb1;
                #pragma unroll
                for (u32 i_ = 0u; i_ < 16u; ++i_) {
                    STORE_PAIR_STRIDE(n_offs + p, npairs, a_[i_] * c - b_[i_] * sn, a_[i_] * sn + b_[i_] * c);
                    dp += d_nb1;
                }
            }
            for (; h + 7u < h1; h += 8u) {
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_0, x1_0);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_1, x1_1);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_2, x1_2);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_3, x1_3);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_4, x1_4);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_5, x1_5);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_6, x1_6);
                sp += s_nb1; LOAD_PAIR_STRIDE(n_offs + p, npairs, x0_7, x1_7);
                __builtin_amdgcn_sched_barrier(0);
                u8 * dp = dp_tok + (u64) h * d_nb1;
                STORE_PAIR_STRIDE(n_offs + p, npairs, x0_0 * c - x1_0 * sn, x0_0 * sn + x1_0 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_1 * c - x1_1 * sn, x0_1 * sn + x1_1 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_2 * c - x1_2 * sn, x0_2 * sn + x1_2 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_3 * c - x1_3 * sn, x0_3 * sn + x1_3 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_4 * c - x1_4 * sn, x0_4 * sn + x1_4 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_5 * c - x1_5 * sn, x0_5 * sn + x1_5 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_6 * c - x1_6 * sn, x0_6 * sn + x1_6 * c);
                dp += d_nb1; STORE_PAIR_STRIDE(n_offs + p, npairs, x0_7 * c - x1_7 * sn, x0_7 * sn + x1_7 * c);
            }
            for (; h < h1; ++h) {
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                u8 * dp = dp_tok + (u64) h * d_nb1;
                LOAD_PAIR_STRIDE(n_offs + p, npairs, x0, x1);
                STORE_PAIR_STRIDE(n_offs + p, npairs, x0 * c - x1 * sn, x0 * sn + x1 * c);
            }
        }
    }
    for (u32 h = h0; h < h1; ++h) {
        const u8 * sp = sp_tok + (u64) h * s_nb1;
        u8 * dp = dp_tok + (u64) h * d_nb1;
        if (sp != dp) {
            if (n_offs == 0u) {
                COPY_TAIL(n_dims, ne0);
            } else {
                for (u32 idx = lane; idx < ne0; idx += 32u) {
                    if (idx < n_offs || idx >= n_offs + n_dims) {
                        LOAD_ONE(idx, v);
                        STORE_ONE(idx, v);
                    }
                }
            }
        }
    }
"""
    rope_vision_body = r"""
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * sp = src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u8 * dp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    const u32 npairs = n_dims;
    const float pos_t = (float) pos[i2];
    const float pos_h = (float) pos[i2 + ne2];
    const float pos_w = (float) pos[i2 + 2u * ne2];
    const float pos_e = (float) pos[i2 + 3u * ne2];
    const u32 sect_dims = s0 + s1 + s2 + s3;
    const u32 sec_w = s0 + s1;
    const u32 sec_e = sec_w + s2;
    const float inv_corr = (ext_factor != 0.0f) ? (1.0f / fmaxf_(0.001f, corr1 - corr0)) : 0.0f;
    const u32 es = (dtype == 0u) ? 4u : 2u;
    for (u32 p = lane; p < npairs; p += 32u) {
        const float ff = freq ? freq[p] : 1.0f;
        const u32 sector = (sect_dims > 0u) ? (p % sect_dims) : p;
        float pos_sel;
        u32 sub_sec;
        if (sector >= s0 && sector < sec_w) { pos_sel = pos_h; sub_sec = sector - s0; }
        else if (sector >= sec_w && sector < sec_e) { pos_sel = pos_w; sub_sec = sector - sec_w; }
        else if (sector >= sec_e) { pos_sel = pos_e; sub_sec = sector - sec_e; }
        else { pos_sel = pos_t; sub_sec = sector; }
        const float theta_v = pos_sel * exp2f_hw_(log2_ts * (float) sub_sec);
        const float theta_raw = theta_v / ff;
        const float theta_interp = freq_scale * theta_raw;
        float theta = theta_interp;
        if (ext_factor != 0.0f) {
            float y = ((float) p - corr0) * inv_corr;
            float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
            float mix = ramp * ext_factor;
            theta = theta_interp * (1.0f - mix) + theta_raw * mix;
        }
        const float c = cosf(theta) * mscale;
        const float sn = sinf(theta) * mscale * sin_sign;
        float x0 = load_float_type(sp, (u64)p * es, dtype);
        float x1 = load_float_type(sp, (u64)(p + n_dims) * es, dtype);
        store_float_type(dp, (u64)p * es, dtype, x0 * c - x1 * sn);
        store_float_type(dp, (u64)(p + n_dims) * es, dtype, x0 * sn + x1 * c);
    }
    if (sp != dp && 2u * n_dims < ne0) {
        for (u32 idx = 2u * n_dims + lane; idx < ne0; idx += 32u) {
            float v = load_float_type(sp, (u64)idx * es, dtype);
            store_float_type(dp, (u64)idx * es, dtype, v);
        }
    }
"""
    f32_macros = r"""
#define LOAD_PAIR(i, x0, x1) \
    float x0, x1; \
    if ((((u64)sp & 7u) == 0u) && (((i) & 1u) == 0u)) { \
        u32x2 _p = *(const u32x2 *)(((const float *)sp) + (i)); \
        x0 = u32_as_f32_(_p[0]); x1 = u32_as_f32_(_p[1]); \
    } else { \
        x0 = ((const float *) sp)[i]; x1 = ((const float *) sp)[(i) + 1u]; \
    }
#define STORE_PAIR(i, y0, y1) do { \
    if ((((u64)dp & 7u) == 0u) && (((i) & 1u) == 0u)) { \
        union { float f; u32 u; } _u0, _u1; _u0.f = (y0); _u1.f = (y1); \
        *(u32x2 *)(((float *)dp) + (i)) = (u32x2){_u0.u, _u1.u}; \
    } else { \
        ((float *) dp)[i] = (y0); ((float *) dp)[(i) + 1u] = (y1); \
    } \
} while (0)
#define LOAD_PAIR_STRIDE(i, st, x0, x1) float x0 = ((const float *) sp)[i]; float x1 = ((const float *) sp)[(i) + (st)]
#define STORE_PAIR_STRIDE(i, st, y0, y1) ((float *) dp)[i] = (y0); ((float *) dp)[(i) + (st)] = (y1)
#define LOAD_ONE(i, v) float v = ((const float *) sp)[i]
#define STORE_ONE(i, v) ((float *) dp)[i] = v
#define COPY_TAIL(start, end) do { \
    if ((((start) | (end)) & 3u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) { \
        for (u32 idx4 = ((start) >> 2) + lane; idx4 < ((end) >> 2); idx4 += 32u) \
            ((f32x4 *) dp)[idx4] = ((const f32x4 *) sp)[idx4]; \
    } else { \
        for (u32 idx = (start) + lane; idx < (end); idx += 32u) \
            ((float *) dp)[idx] = ((const float *) sp)[idx]; \
    } \
} while (0)
"""
    fp16_macros = r"""
#define LOAD_PAIR(i, x0, x1) \
    float x0 = is_bf16 ? bf16_to_f32(((const u16 *) sp)[i]) : fp16_to_f32(((const u16 *) sp)[i]); \
    float x1 = is_bf16 ? bf16_to_f32(((const u16 *) sp)[(i) + 1u]) : fp16_to_f32(((const u16 *) sp)[(i) + 1u])
#define STORE_PAIR(i, y0, y1) \
    ((u16 *) dp)[i] = is_bf16 ? f32_to_bf16(y0) : f32_to_fp16(y0); \
    ((u16 *) dp)[(i) + 1u] = is_bf16 ? f32_to_bf16(y1) : f32_to_fp16(y1)
#define LOAD_PAIR_STRIDE(i, st, x0, x1) \
    float x0 = is_bf16 ? bf16_to_f32(((const u16 *) sp)[i]) : fp16_to_f32(((const u16 *) sp)[i]); \
    float x1 = is_bf16 ? bf16_to_f32(((const u16 *) sp)[(i) + (st)]) : fp16_to_f32(((const u16 *) sp)[(i) + (st)])
#define STORE_PAIR_STRIDE(i, st, y0, y1) \
    ((u16 *) dp)[i] = is_bf16 ? f32_to_bf16(y0) : f32_to_fp16(y0); \
    ((u16 *) dp)[(i) + (st)] = is_bf16 ? f32_to_bf16(y1) : f32_to_fp16(y1)
#define LOAD_ONE(i, v) float v = is_bf16 ? bf16_to_f32(((const u16 *) sp)[i]) : fp16_to_f32(((const u16 *) sp)[i])
#define STORE_ONE(i, v) ((u16 *) dp)[i] = is_bf16 ? f32_to_bf16(v) : f32_to_fp16(v)
#define COPY_TAIL(start, end) do { \
    for (u32 idx = (start) + lane; idx < (end); idx += 32u) \
        ((u16 *) dp)[idx] = ((const u16 *) sp)[idx]; \
} while (0)
"""
    undef_macros = """
#undef LOAD_PAIR
#undef STORE_PAIR
#undef LOAD_PAIR_STRIDE
#undef STORE_PAIR_STRIDE
#undef LOAD_ONE
#undef STORE_ONE
#undef COPY_TAIL
"""
    rope_params = ["const u8 * src", "u8 * dst",
                   "const i32 * pos", "const float * freq",
                   "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                   "u32 n_dims", "u32 mode", "u32 n_offs",
                   "u32 s0", "u32 s1", "u32 s2", "u32 s3",
                   "float log2_ts", "float freq_scale",
                   "float ext_factor", "float mscale",
                   "float corr0", "float corr1", "float sin_sign",
                   "u32 wpw",
                   "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                   "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                   "u32 dtype", "u32 is_vision"]
    body = f"""
    if (__builtin_expect(is_vision == 0u, 1)) {{
        if (__builtin_expect(dtype == 0u, 1)) {{
{f32_macros}
{rope_body}
{undef_macros}
            return;
        }} else {{
            const u32 is_bf16 = (dtype == 2u) ? 1u : 0u;
{fp16_macros}
{rope_body}
{undef_macros}
            return;
        }}
    }} else {{
{rope_vision_body}
    }}
"""
    out.append(emit_kernel("k_rope_generic", rope_params, body, attrs="amdgpu_flat_work_group_size(32, 256)"))
    return out


# ---------------------------------------------------------------------------
# 3. Softmax (1 kernel: k_softmax; use_256=0 -> bx=32, use_256=1 -> bx=256)
# ---------------------------------------------------------------------------

def emit_softmax_kernel():
    params = ["const u8 * a", "const u8 * mask", "const float * sinks", "u8 * dst",
              "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
              "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
              "float scale", "float max_bias",
              "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
              "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
              "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
              "u32 use_256"]
    body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_m[8];
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * ap = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u8 * mp = mask ? (mask + (u64) i1 * m_nb1 + (u64) (i2 % mask_ne2) * m_nb2 + (u64) (i3 % mask_ne3) * m_nb3) : 0;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        float e = -max_bias / (float) n_head_log2;
        if (i2 < n_head_log2) slope = exp2f(e * (float) (i2 + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (i2 - n_head_log2) + 1u));
    }

    if (use_256 == 0u) {
        if (ne0 <= 256u) {
            const float sc_l2 = scale * 1.4426950408889634f;
            const float sl_l2 = slope * 1.4426950408889634f;
            float vals[8];
            float lmax = neg_inf_f();
            u32 cnt = 0u;
            for (u32 idx = lane; idx < ne0; idx += 32u) {
                float v = ap[idx] * sc_l2;
                if (mp) {
                    float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                                 : *(const float *) (mp + (u64) idx * 4u);
                    v += sl_l2 * mv;
                }
                vals[cnt++] = v;
                lmax = fmax_hw_(lmax, v);
            }
            float mx = w12_23_warp_max_dpp_(lmax);
            float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
            if (sinks && sink > mx) mx = sink;
            if (mx == neg_inf_f()) {
                for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] = 0.0f;
                return;
            }
            float lsum = 0.0f;
            for (u32 j = 0u; j < cnt; ++j) {
                float e = (vals[j] == neg_inf_f()) ? 0.0f : exp2f_hw_(vals[j] - mx);
                vals[j] = e;
                lsum += e;
            }
            float sum = w12_23_warp_sum_dpp_(lsum);
            if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
            float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
            u32 j = 0u;
            for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] = vals[j++] * inv;
            return;
        }
        const float sc_l2_g = scale * 1.4426950408889634f;
        const float sl_l2_g = slope * 1.4426950408889634f;
        float lmax = neg_inf_f();
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float v = ap[idx] * sc_l2_g;
            if (mp) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                             : *(const float *) (mp + (u64) idx * 4u);
                v += sl_l2_g * mv;
            }
            lmax = fmax_hw_(lmax, v);
        }
        float mx = w12_23_warp_max_dpp_(lmax);
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        if (mx == neg_inf_f()) {
            for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] = 0.0f;
            return;
        }
        float lsum = 0.0f;
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float v = ap[idx] * sc_l2_g;
            if (mp) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                             : *(const float *) (mp + (u64) idx * 4u);
                v += sl_l2_g * mv;
            }
            float e = (v == neg_inf_f()) ? 0.0f : exp2f_hw_(v - mx);
            dp[idx] = e;
            lsum += e;
        }
        float sum = w12_23_warp_sum_dpp_(lsum);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
        for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] *= inv;
        return;
    }

    // use_256 != 0: 256-thread softmax
    if (!mp && (ne0 & 3u) == 0u && ((((u64)ap) | ((u64)dp)) & 15u) == 0u) {
        const f32x4 * ap4 = (const f32x4 *) ap;
        f32x4 * dp4 = (f32x4 *) dp;
        const u32 n4 = ne0 >> 2;
        if (n4 <= 1024u) {
            const float sc_l2 = scale * 1.4426950408889634f;
            f32x4 buf[4];
            float lmax = neg_inf_f();
            u32 cnt = 0u;
            for (u32 idx = tid; idx < n4; idx += 256u) {
                f32x4 v = ap4[idx] * sc_l2;
                buf[cnt++] = v;
                float m01 = fmax_hw_(v[0], v[1]);
                float m23 = fmax_hw_(v[2], v[3]);
                lmax = fmax_hw_(lmax, fmax_hw_(m01, m23));
            }
            float wm = w12_23_warp_max_dpp_(lmax);
            if (lane == 0u) lds_m[wid] = wm;
            BARRIER();
            float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                                fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
            float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
            if (sinks && sink > mx) mx = sink;
            if (mx == neg_inf_f()) {
                for (u32 idx = tid; idx < n4; idx += 256u) dp4[idx] = (f32x4){0,0,0,0};
                return;
            }
            float lsum = 0.0f;
            for (u32 j = 0u; j < cnt; ++j) {
                f32x4 v = buf[j];
                f32x4 e = {
                    (v[0] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[0] - mx),
                    (v[1] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[1] - mx),
                    (v[2] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[2] - mx),
                    (v[3] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[3] - mx)
                };
                buf[j] = e;
                lsum += e[0] + e[1] + e[2] + e[3];
            }
            float ws = w12_23_warp_sum_dpp_(lsum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float sum = w12_23_lds8_sum_(lds_s);
            if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
            float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
            u32 j = 0u;
            for (u32 idx = tid; idx < n4; idx += 256u) dp4[idx] = buf[j++] * inv;
            return;
        }
        const float sc_l2 = scale * 1.4426950408889634f;
        float lmax = neg_inf_f();
        float lsum = 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = ap4[idx] * sc_l2;
            float m4 = fmax_hw_(fmax_hw_(v[0], v[1]), fmax_hw_(v[2], v[3]));
            if (m4 > lmax) {
                lsum = (lmax == neg_inf_f()) ? 0.0f : (lsum * exp2f_hw_(lmax - m4));
                lmax = m4;
            }
            if (lmax != neg_inf_f()) {
                lsum += ((v[0] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[0] - lmax))
                      + ((v[1] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[1] - lmax))
                      + ((v[2] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[2] - lmax))
                      + ((v[3] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[3] - lmax));
            }
        }
        float wm = w12_23_warp_max_dpp_(lmax);
        if (lane == 0u) lds_m[wid] = wm;
        BARRIER();
        float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                            fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        if (mx == neg_inf_f()) {
            for (u32 idx = tid; idx < n4; idx += 256u) dp4[idx] = (f32x4){0,0,0,0};
            return;
        }
        float adj = (lmax == neg_inf_f()) ? 0.0f : (lsum * exp2f_hw_(lmax - mx));
        float ws = w12_23_warp_sum_dpp_(adj);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sum = w12_23_lds8_sum_(lds_s);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = ap4[idx] * sc_l2;
            dp4[idx] = (f32x4){
                ((v[0] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[0] - mx)) * inv,
                ((v[1] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[1] - mx)) * inv,
                ((v[2] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[2] - mx)) * inv,
                ((v[3] == neg_inf_f()) ? 0.0f : exp2f_hw_(v[3] - mx)) * inv
            };
        }
        return;
    }
    const float sc_l2_g = scale * 1.4426950408889634f;
    const float sl_l2_g = slope * 1.4426950408889634f;
    if (ne0 <= 4096u) {
        float vals[16];
        float lmax = neg_inf_f();
        u32 cnt = 0u;
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            float v = ap[idx] * sc_l2_g;
            if (mp) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                             : *(const float *) (mp + (u64) idx * 4u);
                v += sl_l2_g * mv;
            }
            vals[cnt++] = v;
            lmax = fmax_hw_(lmax, v);
        }
        float wm = w12_23_warp_max_dpp_(lmax);
        if (lane == 0u) lds_m[wid] = wm;
        BARRIER();
        float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                            fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        if (mx == neg_inf_f()) {
            for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] = 0.0f;
            return;
        }
        float lsum = 0.0f;
        for (u32 j = 0u; j < cnt; ++j) {
            float e = (vals[j] == neg_inf_f()) ? 0.0f : exp2f_hw_(vals[j] - mx);
            vals[j] = e;
            lsum += e;
        }
        float ws = w12_23_warp_sum_dpp_(lsum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sum = w12_23_lds8_sum_(lds_s);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
        u32 j = 0u;
        for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] = vals[j++] * inv;
        return;
    }
    float lmax = neg_inf_f();
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float v = ap[idx] * sc_l2_g;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += sl_l2_g * mv;
        }
        lmax = fmax_hw_(lmax, v);
    }
    float wm = w12_23_warp_max_dpp_(lmax);
    if (lane == 0u) lds_m[wid] = wm;
    BARRIER();
    float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                        fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
    float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    if (mx == neg_inf_f()) {
        for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] = 0.0f;
        return;
    }
    float lsum = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float v = ap[idx] * sc_l2_g;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += sl_l2_g * mv;
        }
        float e = (v == neg_inf_f()) ? 0.0f : exp2f_hw_(v - mx);
        dp[idx] = e;
        lsum += e;
    }
    float ws = w12_23_warp_sum_dpp_(lsum);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float sum = w12_23_lds8_sum_(lds_s);
    if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
    for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] *= inv;
"""
    return emit_kernel("k_softmax", params, body, attrs="amdgpu_flat_work_group_size(32, 256)")


# ---------------------------------------------------------------------------
# 4. Wave 7B Flagship Hot Kernels (4 kernels):
#    - k_mv_hc_pre_packed_zip_bf16
#    - k_mv_hc_pre_packed_q8_0
#    - k_mv_sk2_bx64_zip3c_bf16_slc
#    - k_mv_sk_zip3c_bf16_slc (handles split_k=1 and split_k=4)
# ---------------------------------------------------------------------------

def emit_wave7b_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    occ16_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"

    out.append(r"""
typedef int w7_i32x2 __attribute__((ext_vector_type(2)));
typedef int w7_i32x4 __attribute__((ext_vector_type(4)));
static inline __amdgpu_buffer_rsrc_t w7_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w7_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 4);
    return u.uv;
}
static inline u32x2 w7_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, voff, 0, 4);
    return u.uv;
}
static inline u32 w7_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, voff, 0, 4);
}
static inline u16 w7_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, voff, 0, 4);
}
static inline u8 w7_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, voff, 0, 4);
}
typedef const __attribute__((address_space(1))) u32   * w7_cu32_p;
typedef const __attribute__((address_space(1))) float * w7_cf32_p;
typedef const __attribute__((address_space(1))) f32x4 * w7_cf32x4_p;
typedef       __attribute__((address_space(1))) float * w7_f32_p;
static inline u32x4 w7_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 0);
    return u.uv;
}
static inline f32x4 w7_ld_c_f32x4_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { u32x4 uv; f32x4 fv; } u;
    u.uv = w7_ld_c_b128_(r, voff);
    return u.fv;
}
static inline u32x2 w7_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32 w7_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 0);
}
static inline u16 w7_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 0);
}
static inline u8 w7_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 0);
}
static inline __attribute__((always_inline)) u32 w7_z3c_sload_u16_(w7_cu32_p p32, u32 idx) {
    u64 addr = (u64)uni_u32_((u32)(u64)p32) | ((u64)uni_u32_((u32)((u64)p32 >> 32)) << 32);
    u32 w = ((const __attribute__((address_space(4))) u32 *)addr)[uni_u32_(idx) >> 1];
    return (w >> ((idx & 1u) << 4)) & 0xffffu;
}
static inline void w7_z3c_pack_pal3_(w7_cu32_p zp, u32 * pal_lo, u32 * pal_hi) {
    *pal_lo = ((zp[0] >> 23) & 0xffu)
            | (((zp[1] >> 23) & 0xffu) << 8)
            | (((zp[2] >> 23) & 0xffu) << 16)
            | (((zp[3] >> 23) & 0xffu) << 24);
    *pal_hi = ((zp[4] >> 23) & 0xffu)
            | (((zp[5] >> 23) & 0xffu) << 8)
            | (((zp[6] >> 23) & 0xffu) << 16);
}
static inline u32 w7_z3c_bfi_exp_(u32 exp_sh, u32 sm_perm) {
    u32 r, m = 0x7f800000u;
    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(r) : "s"(m), "v"(exp_sh), "v"(sm_perm));
    return r;
}
static inline float w7_z3c_dot8_noesc_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    f32x4 ba, f32x4 bb)
{
    const u32 lo   = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    const u32 hi   = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    const u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    const u32 lo12 = ex24 & 0x0fffu;
    const u32 hi12 = (ex24 >> 12) & 0x0fffu;
    const u32 u0   = lo12 | (lo12 << 10);
    const u32 u1   = hi12 | (hi12 << 10);
    const u32 sel0 = (u0 & 0x00070007u) | ((u0 << 5) & 0x07000700u);
    const u32 sel1 = (u1 & 0x00070007u) | ((u1 << 5) & 0x07000700u);
    const u32 ep0  = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    const u32 ep1  = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    const u32 s0 = sm[0], s1 = sm[1];
    const u32 f0 = w7_z3c_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    const u32 f1 = w7_z3c_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    const u32 f2 = w7_z3c_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    const u32 f3 = w7_z3c_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    const float r0 = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
                   + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    const u32 f4 = w7_z3c_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    const u32 f5 = w7_z3c_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    const u32 f6 = w7_z3c_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    const u32 f7 = w7_z3c_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    return r0 + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
              + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}
static inline void w7_z3c_patch_esc8_(
    u32 * ep0_p, u32 * ep1_p, u32 is7, u32 n_esc,
    u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off, u32 is_slc)
{
    u32 ep0 = *ep0_p, ep1 = *ep1_p;
    if (__builtin_expect(eb_in_reg != 0u, 1)) {
        u32 cur = eb_base;
        const u32 cur_end = eb_base + n_esc;
        u32 bits = is7;
        #pragma clang loop unroll(disable)
        for (u32 j = 0u; j < 8u; ++j) {
            const bool hit = (bits & 1u) != 0u;
            const u32 m = (u32)__builtin_amdgcn_ballot_w32(hit);
            if (m) {
                const u32 idx = __builtin_amdgcn_mbcnt_lo(m, cur);
                const u32 w   = (u32)__builtin_amdgcn_ds_bpermute((int)(idx & 0x7cu), (int)eb4);
                const u32 r   = (w >> ((idx & 3u) << 3)) & 0xffu;
                if (hit) {
                    if (j < 4u) ep0 |= (r << (j << 3));
                    else        ep1 |= (r << ((j - 4u) << 3));
                }
                cur += (u32)__builtin_popcount(m);
                if (cur == cur_end) break;
            }
            bits >>= 3;
        }
    } else {
        u32 cur = 0u;
        u32 bits = is7;
        #pragma clang loop unroll(disable)
        for (u32 j = 0u; j < 8u; ++j) {
            const bool hit = (bits & 1u) != 0u;
            const u32 m = (u32)__builtin_amdgcn_ballot_w32(hit);
            if (m) {
                if (hit) {
                    const u32 off = esc_tile_off + __builtin_amdgcn_mbcnt_lo(m, cur);
                    const u32 r = is_slc ? (u32)w7_ld_slc_b8_(r_row, off) : (u32)w7_ld_c_b8_(r_row, off);
                    if (j < 4u) ep0 |= (r << (j << 3));
                    else        ep1 |= (r << ((j - 4u) << 3));
                }
                cur += (u32)__builtin_popcount(m);
                if (cur == n_esc) break;
            }
            bits >>= 3;
        }
    }
    *ep0_p = ep0; *ep1_p = ep1;
}
static inline float w7_z3c_dot8_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    f32x4 ba, f32x4 bb, u32 is_slc)
{
    const u32 lo   = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    const u32 hi   = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    const u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    const u32 lo12 = ex24 & 0x0fffu;
    const u32 hi12 = (ex24 >> 12) & 0x0fffu;
    const u32 u0   = lo12 | (lo12 << 10);
    const u32 u1   = hi12 | (hi12 << 10);
    const u32 sel0 = (u0 & 0x00070007u) | ((u0 << 5) & 0x07000700u);
    const u32 sel1 = (u1 & 0x00070007u) | ((u1 << 5) & 0x07000700u);
    u32 ep0 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 ep1 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        const u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        w7_z3c_patch_esc8_(&ep0, &ep1, is7, n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, is_slc);
    }
    const u32 s0 = sm[0], s1 = sm[1];
    const u32 f0 = w7_z3c_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    const u32 f1 = w7_z3c_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    const u32 f2 = w7_z3c_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    const u32 f3 = w7_z3c_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    const float r0 = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
                   + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    const u32 f4 = w7_z3c_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    const u32 f5 = w7_z3c_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    const u32 f6 = w7_z3c_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    const u32 f7 = w7_z3c_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    return r0 + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
              + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}
""")

    hc_zip_params = [
        "const u8 * zbuf", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "float scale", "u64 esc_off_byte", "u64 esc_dat_byte", "u64 x_nb1", "u32 kfd_slc"
    ]
    out.append(emit_kernel("k_mv_hc_pre_packed_zip_bf16", hc_zip_params, """
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const u32 pal_v = (lane < 16u) ? ((const u32 *) zbuf)[lane] : 0u;
    const u8 * p = zbuf + 256u + (u64) i0 * 1536u;
    u32x4 sm01 = LD_RT_U32X4_((const u32x4 *)(p + lane * 16u));
    u32x2 ex01 = LD_RT_U32X2_((const u32x2 *)(p + 512u + lane * 8u));
    u32x4 sm23 = LD_RT_U32X4_((const u32x4 *)(p + 768u + lane * 16u));
    u32x2 ex23 = LD_RT_U32X2_((const u32x2 *)(p + 1280u + lane * 8u));
    const float * hf = (const float *) h;
    const f32x4 * bv = (const f32x4 *) hf;
    f32x4 ba = bv[lane * 2u], bb = bv[lane * 2u + 1u];
    float a0 = zip_bf16_dot8_((u32x2){sm01[0], sm01[1]}, ex01[0], pal_v, ba, bb);
    float a1 = zip_bf16_dot8_((u32x2){sm01[2], sm01[3]}, ex01[1], pal_v, ba, bb);
    float a2 = zip_bf16_dot8_((u32x2){sm23[0], sm23[1]}, ex23[0], pal_v, ba, bb);
    float a3 = zip_bf16_dot8_((u32x2){sm23[2], sm23[3]}, ex23[1], pal_v, ba, bb);
    float s0, s1, s2, s3;
    warp_sum4_(&s0, &s1, &s2, &s3, a0, a1, a2, a3, lane);
    if (esc_off_byte) {
        float fix_l = 0.0f;
        if (lane < 4u) {
            fix_l = zip_bf16_esc_fixup_(zbuf, esc_off_byte, esc_dat_byte, i0 * 4u + lane, hf);
        }
        union { float f; u32 u; } fx_; fx_.f = fix_l;
        s0 += u32_as_f32_(shfl_u32_(fx_.u, 0u));
        s1 += u32_as_f32_(shfl_u32_(fx_.u, 1u));
        s2 += u32_as_f32_(shfl_u32_(fx_.u, 2u));
        s3 += u32_as_f32_(shfl_u32_(fx_.u, 3u));
    }
    if (lane == 0u) {
        float c0 = *(const float *)(x + 0u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s0));
        float c1 = *(const float *)(x + 1u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s1));
        float c2 = *(const float *)(x + 2u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s2));
        float c3 = *(const float *)(x + 3u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s3));
        u32 o0 = i0 & 3u;
        float r0 = (o0 == 0u) ? c0 : ((o0 == 1u) ? c1 : ((o0 == 2u) ? c2 : c3));
        float r1 = (o0 == 0u) ? c1 : ((o0 == 1u) ? c2 : ((o0 == 2u) ? c3 : c0));
        float r2 = (o0 == 0u) ? c2 : ((o0 == 1u) ? c3 : ((o0 == 2u) ? c0 : c1));
        float r3 = (o0 == 0u) ? c3 : ((o0 == 1u) ? c0 : ((o0 == 2u) ? c1 : c2));
        ((float *)dst)[i0] = (r0 + r1 + r2 + r3) * scale;
    }
""", occ16_128))

    hc_q8_params = [
        "const u8 * pbuf", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "float scale", "u64 x_nb1", "u32 kfd_slc"
    ]
    out.append(emit_kernel("k_mv_hc_pre_packed_q8_0", hc_q8_params, """
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const u32 bi = lane >> 2;
    const u32 g  = lane & 3u;
    const float * bf = (const float *) h;
    const f32x4 va = *(const f32x4 *)(bf + bi * 32u + g * 8u);
    const f32x4 vb = *(const f32x4 *)(bf + bi * 32u + g * 8u + 4u);
    const u8 * p = pbuf + (u64) i0 * 1088u;
    __amdgpu_buffer_rsrc_t rp = w7_buf_rsrc_(p, 1088u);
    const u32 loff = lane * 16u;
    const u32 soff = (lane < 16u) ? (512u + lane * 2u) : (1056u + (lane - 16u) * 2u);
    u32x4 q01, q23;
    u32 sc_v;
    if (__builtin_expect(kfd_slc != 0u, 1)) {
        q01  = w7_ld_slc_b128_(rp, loff);
        sc_v = (u32)w7_ld_slc_b16_(rp, soff);
        q23  = w7_ld_slc_b128_(rp, 544u + loff);
    } else {
        q01  = w7_ld_c_b128_(rp, loff);
        sc_v = (u32)w7_ld_c_b16_(rp, soff);
        q23  = w7_ld_c_b128_(rp, 544u + loff);
    }
    float vs = 128.0f * (va[0]+va[1]+va[2]+va[3]+vb[0]+vb[1]+vb[2]+vb[3]);
    u16 d0 = (u16)shfl_u32_(sc_v, bi);
    u16 d1 = (u16)shfl_u32_(sc_v, bi + 8u);
    u16 d2 = (u16)shfl_u32_(sc_v, bi + 16u);
    u16 d3 = (u16)shfl_u32_(sc_v, bi + 24u);
    float a0 = fp16_to_f32(d0) * dot8_i8_f32x4_(q01[0], q01[1], va, vb, vs);
    float a1 = fp16_to_f32(d1) * dot8_i8_f32x4_(q01[2], q01[3], va, vb, vs);
    float a2 = fp16_to_f32(d2) * dot8_i8_f32x4_(q23[0], q23[1], va, vb, vs);
    float a3 = fp16_to_f32(d3) * dot8_i8_f32x4_(q23[2], q23[3], va, vb, vs);
    float s0, s1, s2, s3;
    warp_sum4_dpp_(&s0, &s1, &s2, &s3, a0, a1, a2, a3);
    if (lane == 0u) {
        float c0 = *(const float *)(x + 0u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s0));
        float c1 = *(const float *)(x + 1u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s1));
        float c2 = *(const float *)(x + 2u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s2));
        float c3 = *(const float *)(x + 3u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s3));
        ((float *)dst)[i0] = (c0 + c1 + c2 + c3) * scale;
    }
""", occ16_128))

    z3c_params = ["const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
                  "u32 n", "u32 k", "u64 row_off_byte", "u32 rel_pad", "u64 c_nb0", "u32 kfd_slc"]
    def z3c_loop_body(is_slc):
        ld64 = "w7_ld_slc_b64_" if is_slc else "w7_ld_c_b64_"
        ld32 = "w7_ld_slc_b32_" if is_slc else "w7_ld_c_b32_"
        slc_u = "1u" if is_slc else "0u"
        return f"""
        if (__builtin_expect(e_cend == e_cbeg, 1)) {{
            u32 t = t_beg;
            #pragma clang loop unroll(disable)
            for (; t + 4u <= t_end; t += 4u) {{
                const u32 toff0 = t * 352u;
                const u32 boff0 = (t * 32u + lane) * 32u;
                const u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                const u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                const u32   ex_1 = {ld32}(r_row, toff0 + 352u + ex_off);
                const u32x2 sm_1 = {ld64}(r_row, toff0 + 352u + sm_off);
                const u32   ex_2 = {ld32}(r_row, toff0 + 704u + ex_off);
                const u32x2 sm_2 = {ld64}(r_row, toff0 + 704u + sm_off);
                const u32   ex_3 = {ld32}(r_row, toff0 + 1056u + ex_off);
                const u32x2 sm_3 = {ld64}(r_row, toff0 + 1056u + sm_off);
                const f32x4 ba_0 = w7_ld_c_f32x4_(r_b, boff0);
                const f32x4 bb_0 = w7_ld_c_f32x4_(r_b, boff0 + 16u);
                __builtin_amdgcn_sched_barrier(0);
                acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_0, bb_0);
                {{
                    const f32x4 ba_1 = w7_ld_c_f32x4_(r_b, boff0 + 1024u);
                    const f32x4 bb_1 = w7_ld_c_f32x4_(r_b, boff0 + 1040u);
                    acc += w7_z3c_dot8_noesc_(sm_1, ex_1, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_1, bb_1);
                }}
                {{
                    const f32x4 ba_2 = w7_ld_c_f32x4_(r_b, boff0 + 2048u);
                    const f32x4 bb_2 = w7_ld_c_f32x4_(r_b, boff0 + 2064u);
                    acc += w7_z3c_dot8_noesc_(sm_2, ex_2, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_2, bb_2);
                }}
                {{
                    const f32x4 ba_3 = w7_ld_c_f32x4_(r_b, boff0 + 3072u);
                    const f32x4 bb_3 = w7_ld_c_f32x4_(r_b, boff0 + 3088u);
                    acc += w7_z3c_dot8_noesc_(sm_3, ex_3, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_3, bb_3);
                }}
            }}
            const u32 rem = t_end - t;
            if (rem == 3u) {{
                const u32 toff0 = t * 352u;
                const u32 boff0 = (t * 32u + lane) * 32u;
                const u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                const u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                const u32   ex_1 = {ld32}(r_row, toff0 + 352u + ex_off);
                const u32x2 sm_1 = {ld64}(r_row, toff0 + 352u + sm_off);
                const u32   ex_2 = {ld32}(r_row, toff0 + 704u + ex_off);
                const u32x2 sm_2 = {ld64}(r_row, toff0 + 704u + sm_off);
                const f32x4 ba_0 = w7_ld_c_f32x4_(r_b, boff0);
                const f32x4 bb_0 = w7_ld_c_f32x4_(r_b, boff0 + 16u);
                __builtin_amdgcn_sched_barrier(0);
                acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_0, bb_0);
                {{
                    const f32x4 ba_1 = w7_ld_c_f32x4_(r_b, boff0 + 1024u);
                    const f32x4 bb_1 = w7_ld_c_f32x4_(r_b, boff0 + 1040u);
                    acc += w7_z3c_dot8_noesc_(sm_1, ex_1, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_1, bb_1);
                }}
                {{
                    const f32x4 ba_2 = w7_ld_c_f32x4_(r_b, boff0 + 2048u);
                    const f32x4 bb_2 = w7_ld_c_f32x4_(r_b, boff0 + 2064u);
                    acc += w7_z3c_dot8_noesc_(sm_2, ex_2, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_2, bb_2);
                }}
            }} else if (rem == 2u) {{
                const u32 toff0 = t * 352u;
                const u32 boff0 = (t * 32u + lane) * 32u;
                const u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                const u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                const u32   ex_1 = {ld32}(r_row, toff0 + 352u + ex_off);
                const u32x2 sm_1 = {ld64}(r_row, toff0 + 352u + sm_off);
                const f32x4 ba_0 = w7_ld_c_f32x4_(r_b, boff0);
                const f32x4 bb_0 = w7_ld_c_f32x4_(r_b, boff0 + 16u);
                __builtin_amdgcn_sched_barrier(0);
                acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_0, bb_0);
                {{
                    const f32x4 ba_1 = w7_ld_c_f32x4_(r_b, boff0 + 1024u);
                    const f32x4 bb_1 = w7_ld_c_f32x4_(r_b, boff0 + 1040u);
                    acc += w7_z3c_dot8_noesc_(sm_1, ex_1, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_1, bb_1);
                }}
            }} else if (rem == 1u) {{
                const u32 toff0 = t * 352u;
                const u32 boff0 = (t * 32u + lane) * 32u;
                const u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                const u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                const f32x4 ba_0 = w7_ld_c_f32x4_(r_b, boff0);
                const f32x4 bb_0 = w7_ld_c_f32x4_(r_b, boff0 + 16u);
                __builtin_amdgcn_sched_barrier(0);
                acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_0, bb_0);
            }}
        }} else {{
            u32 eb4 = 0u;
            if (eb_ok != 0u) {{
                const u32 nw = (e_span + 3u) >> 2;
                eb4 = {ld32}(r_row, esc_base + e_al + ((lane < nw) ? lane : 0u) * 4u);
            }}
            const u32 toff0 = t_beg * 352u;
            u32   ex_c = {ld32}(r_row, toff0 + ex_off);
            u32x2 sm_c = {ld64}(r_row, toff0 + sm_off);
            u32   e0_t = e_cbeg;
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 boff_c = (t * 32u + lane) * 32u;
                const u32 toff_n = (t + 1u) * 352u;
                const f32x4 ba_c = w7_ld_c_f32x4_(r_b, boff_c);
                const f32x4 bb_c = w7_ld_c_f32x4_(r_b, boff_c + 16u);
                const u32   ex_n = {ld32}(r_row, toff_n + ex_off);
                const u32x2 sm_n = {ld64}(r_row, toff_n + sm_off);
                const u32   e1_t = w7_z3c_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                acc += w7_z3c_dot8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                    e1_t - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                                    ba_c, bb_c, {slc_u});
                sm_c = sm_n; ex_c = ex_n; e0_t = e1_t;
            }}
            {{
                const u32 boff_e = ((t_end - 1u) * 32u + lane) * 32u;
                const f32x4 ba_e = w7_ld_c_f32x4_(r_b, boff_e);
                const f32x4 bb_e = w7_ld_c_f32x4_(r_b, boff_e + 16u);
                acc += w7_z3c_dot8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                    e_cend - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                                    ba_e, bb_e, {slc_u});
            }}
        }}
"""
    z3c_loop = f"""
    u32 pal_lo, pal_hi;
    w7_z3c_pack_pal3_((w7_cu32_p)(u64)zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w7_cu32_p)(u64)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w7_buf_rsrc_(row_ptr, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_b   = w7_buf_rsrc_(b, k << 2);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    w7_cu32_p rel_p32 = (w7_cu32_p)(u64)(row_ptr + rel_base);
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    float acc = 0.0f;
    if (t_beg < t_end) {{
        const u32 e_cbeg = w7_z3c_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w7_z3c_sload_u16_(rel_p32, t_end);
        const u32 e_al   = e_cbeg & ~3u;
        const u32 e_span = e_cend - e_al;
        const u32 eb_ok  = (e_span <= 128u) ? 1u : 0u;
        if (__builtin_expect(kfd_slc != 0u, 1)) {{
{z3c_loop_body(True)}
        }} else {{
{z3c_loop_body(False)}
        }}
    }}
"""
    out.append(emit_kernel("k_mv_sk2_bx64_zip3c_bf16_slc", z3c_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[2];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 mid    = nsteps >> 1;
    const u32 t_beg  = (wid == 0u) ? 0u : mid;
    const u32 t_end  = (wid == 0u) ? mid : nsteps;
{z3c_loop}
    float wsum = w12_23_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = lds_r[0] + lds_r[1];
        w7_cf32_p ap = (w7_cf32_p)(u64)add_p;
        *(w7_f32_p)(u64)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
""", occ16_64))

    def z3c_loop_body_sk4(is_slc):
        ld64 = "w7_ld_slc_b64_" if is_slc else "w7_ld_c_b64_"
        ld32 = "w7_ld_slc_b32_" if is_slc else "w7_ld_c_b32_"
        slc_u = "1u" if is_slc else "0u"
        return f"""
        u32 eb4 = 0u;
        if ((e_cend - e_cbeg) != 0u && eb_ok != 0u) {{
            const u32 nw = (e_span + 3u) >> 2;
            eb4 = {ld32}(r_row, esc_base + e_al + ((lane < nw) ? lane : 0u) * 4u);
        }}
        const u32 toff0 = t_beg * 352u;
        const u32 boff0 = (t_beg * 32u + lane) * 32u;
        u32   ex_c = {ld32}(r_row, toff0 + ex_off);
        u32x2 sm_c = {ld64}(r_row, toff0 + sm_off);
        f32x4 ba_c = w7_ld_c_f32x4_(r_b, boff0);
        f32x4 bb_c = w7_ld_c_f32x4_(r_b, boff0 + 16u);
        u32   e0_t = e_cbeg;
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t + 1u < t_end; ++t) {{
            const u32 toff_n = (t + 1u) * 352u;
            const u32 boff_n = ((t + 1u) * 32u + lane) * 32u;
            const u32   ex_n = {ld32}(r_row, toff_n + ex_off);
            const u32x2 sm_n = {ld64}(r_row, toff_n + sm_off);
            const f32x4 ba_n = w7_ld_c_f32x4_(r_b, boff_n);
            const f32x4 bb_n = w7_ld_c_f32x4_(r_b, boff_n + 16u);
            const u32   e1_t = w7_z3c_sload_u16_(rel_p32, t + 1u);
            __builtin_amdgcn_sched_barrier(0);
            acc += w7_z3c_dot8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                e1_t - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                                ba_c, bb_c, {slc_u});
            sm_c = sm_n; ex_c = ex_n; ba_c = ba_n; bb_c = bb_n; e0_t = e1_t;
        }}
        acc += w7_z3c_dot8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            e_cend - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                            ba_c, bb_c, {slc_u});
"""
    z3c_loop_sk4 = f"""
    u32 pal_lo, pal_hi;
    w7_z3c_pack_pal3_((w7_cu32_p)(u64)zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w7_cu32_p)(u64)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w7_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    w7_cu32_p rel_p32 = (w7_cu32_p)(u64)(row_ptr + rel_base);
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    __amdgpu_buffer_rsrc_t r_b = w7_buf_rsrc_(b, k << 2);
    float acc = 0.0f;
    if (t_beg < t_end) {{
        const u32 e_cbeg = w7_z3c_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w7_z3c_sload_u16_(rel_p32, t_end);
        const u32 e_al   = e_cbeg & ~3u;
        const u32 e_span = e_cend - e_al;
        const u32 eb_ok  = (e_span <= 128u) ? 1u : 0u;
        if (__builtin_expect(kfd_slc != 0u, 1)) {{
{z3c_loop_body_sk4(True)}
        }} else {{
{z3c_loop_body_sk4(False)}
        }}
    }}
"""
    # Handles split_k=1 (4 rows/WG, bx=128) AND split_k=4 (1 row/WG, bx=128)
    out.append(emit_kernel("k_mv_sk_zip3c_bf16_slc", z3c_params + ["u32 split_k"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_((split_k == 1u) ? (WG_X() * 4u + wid) : WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = (split_k == 1u) ? 0u     : ((wid * nsteps) >> 2);
    const u32 t_end  = (split_k == 1u) ? nsteps : (((wid + 1u) * nsteps) >> 2);
{z3c_loop_sk4}
    float wsum = w12_23_warp_sum_dpp_(acc);
    if (split_k == 1u) {{
        if (lane == 0u) {{
            w7_cf32_p ap = (w7_cf32_p)(u64)add_p;
            *(w7_f32_p)(u64)(c + (u64)row * c_nb0) = ap ? (wsum + ap[row]) : wsum;
        }}
        return;
    }}
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        w7_cf32_p ap = (w7_cf32_p)(u64)add_p;
        *(w7_f32_p)(u64)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
""", occ16_128))

    # =========================================================================
    # C11 entropy-coded BF16 (10.9 bpw, lossless vs F16-rounded BF16) GEMV M=1
    # Compact kUnroll=2 loop (~5.6 KiB I-cache), NT data loads, static stride.
    # =========================================================================
    out.append(C11_HELPERS_SRC)
    c11_params = [
        "const __attribute__((address_space(1))) u32 * data",
        "const __attribute__((address_space(1))) u8 * headers",
        "const __attribute__((address_space(1))) u32 * table_g",
        "__attribute__((address_space(1))) u32 * claims",
        "const __attribute__((address_space(1))) float * x",
        "__attribute__((address_space(1))) u8 * out",
        "const __attribute__((address_space(1))) float * add_p",
        "u32 units", "u32 min_len", "u64 c_nb0", "u32 kfd_slc", "u32 n_wg"
    ]
    for kchunks, kdim in ((1, 2048), (2, 4096)):
        x_steps = kchunks * 16
        xl_parts = x_steps // 8
        c11_body = f"""
    __attribute__((address_space(3), aligned(16))) static u32 table[1024];
    __attribute__((address_space(3), aligned(16))) static f32x4 xl[{x_steps * 32}];
    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 waves = n_wg * 8u;
    const u32 m_rows = (2u * units) / {kchunks}u;

    /* Load Huffman decode table (4 KiB) + input x into LDS cooperatively. */
    ((__attribute__((address_space(3))) u32x4 *)table)[tid] =
        ((const __attribute__((address_space(1))) u32x4 *)table_g)[tid];
    #pragma unroll
    for (u32 i = 0u; i < {xl_parts}u; ++i) {{
        xl[i * 256u + tid] = ((const __attribute__((address_space(1))) f32x4 *)x)[i * 256u + tid];
    }}

    const __amdgpu_buffer_rsrc_t r_data = c11_buf_rsrc_(data, 0x7fffffffu);
    u32 unit = uni_u32_(WG_X() * 8u + wid);
    u32 after = unit + waves;
    u32 later = 0u;
    u32 ha = 0u, hb = 0u, lens = 0u;
    u32 nha = 0u, nhb = 0u, nlens = 0u;
    c11_u32x16 ca, cb;
    if (unit < units) {{
        const __attribute__((address_space(1))) u8 * h = headers + (u64)unit * 72u;
        const __attribute__((address_space(1))) u32 * hp = (const __attribute__((address_space(1))) u32 *)h;
        ha = hp[0]; hb = hp[1];
        lens = (u32)(*(const __attribute__((address_space(1))) u16 *)(h + 8u + lane * 2u));
{emit_c11_load_codes("        ", slc_expr="kfd_slc", use_buf=True)}
        if (after < units) {{
            const __attribute__((address_space(1))) u8 * nh = headers + (u64)after * 72u;
            const __attribute__((address_space(1))) u32 * nhp = (const __attribute__((address_space(1))) u32 *)nh;
            nha = nhp[0]; nhb = nhp[1];
            nlens = (u32)(*(const __attribute__((address_space(1))) u16 *)(nh + 8u + lane * 2u));
        }}
    }}
    BARRIER();
    if (unit >= units) return;

    u32 wa[10], wb[10];
    u32 ata = 0u, atb = 0u;
    float sca = 0.0f, scb = 0.0f;
    c11_load_streams_r_(r_data, ha, hb, lens, min_len, lane, wa, wb, &ata, &atb, &sca, &scb, kfd_slc);
    if (after < units) {{
        u32 cv = 0u;
        if (lane == 0u) cv = __builtin_amdgcn_atomic_inc32(claims, units - waves - 1u, __ATOMIC_RELAXED, "");
        later = uni_u32_(2u * waves + (u32)__builtin_amdgcn_readfirstlane((int)cv));
    }}

    #pragma clang loop unroll(disable)
    while (true) {{
        float sum_a = 0.0f, sum_b = 0.0f;
        {"c11_u32x16 hi_b;" if kchunks == 2 else ""}
        #pragma clang loop unroll(disable)
        for (u32 s0 = 0u; s0 < 16u; s0 += 2u) {{
            f32x4 xv0 = xl[s0 * 32u + lane];
            f32x4 xv1 = xl[(s0 + 1u) * 32u + lane];
            #pragma unroll
            for (u32 ii = 0u; ii < 2u; ++ii) {{
                u32 si = s0 + ii;
                f32x4 xv = (ii == 0u) ? xv0 : xv1;
                u32 win_a = __builtin_amdgcn_alignbit(wa[1], wa[0], ata);
                u32 win_b = __builtin_amdgcn_alignbit(wb[1], wb[0], atb);
                u32 a0 = c11_entry_(table, win_a);
                u32 b0 = c11_entry_(table, win_b);
                u32 a1 = c11_entry_(table, win_a >> (a0 & 31u));
                u32 b1 = c11_entry_(table, win_b >> (b0 & 31u));
                if (__builtin_expect(((i32)(a0 | b0 | a1 | b1)) < 0, 0)) {{
                    a0 = c11_any_pair_(wa, &ata, table);
                    a1 = c11_any_pair_(wa, &ata, table);
                    b0 = c11_any_pair_(wb, &atb, table);
                    b1 = c11_any_pair_(wb, &atb, table);
                }} else {{
                    c11_adv_(wa, &ata, (a0 + a1) & 63u);
                    c11_adv_(wb, &atb, (b0 + b1) & 63u);
                }}
                u32 qal, qah, qbl, qbh;
                c11_join_(a0, a1, ca[si], &qal, &qah);
                c11_join_(b0, b1, cb[si], &qbl, &qbh);
                sum_a = c11_fma4_(sum_a, qal, qah, xv);
                {"sum_b = c11_fma4_(sum_b, qbl, qbh, xv);" if kchunks == 1 else "cb[si] = qbl; hi_b[si] = qbh;"}
            }}
        }}
        {"" if kchunks == 1 else f"""float sa_s = sca, sb_s = scb;
        u32 done_u = unit;
        bool more = (after < units);
        if (more) {{
            ha = nha; hb = nhb; lens = nlens;
{emit_c11_load_codes("            ", load_ca=True, load_cb=False, slc_expr="kfd_slc", use_buf=True)}
            c11_load_streams_r_(r_data, ha, hb, lens, min_len, lane, wa, wb, &ata, &atb, &sca, &scb, kfd_slc);
            if (later < units) {{
                const __attribute__((address_space(1))) u8 * nh = headers + (u64)later * 72u;
                const __attribute__((address_space(1))) u32 * nhp = (const __attribute__((address_space(1))) u32 *)nh;
                nha = nhp[0]; nhb = nhp[1];
                nlens = (u32)(*(const __attribute__((address_space(1))) u16 *)(nh + 8u + lane * 2u));
            }}
        }}
        #pragma clang loop unroll(disable)
        for (u32 s0 = 0u; s0 < 16u; s0 += 2u) {{
            f32x4 xv0 = xl[(16u + s0) * 32u + lane];
            f32x4 xv1 = xl[(17u + s0) * 32u + lane];
            sum_a = c11_fma4_(sum_a, cb[s0],      hi_b[s0],      xv0);
            sum_a = c11_fma4_(sum_a, cb[s0 + 1u], hi_b[s0 + 1u], xv1);
        }}"""}
        {"float sa_s = sca, sb_s = scb;\n        u32 done_u = unit;\n        bool more = (after < units);" if kchunks == 1 else ""}
        if (more) {{
            {"ha = nha; hb = nhb; lens = nlens;" if kchunks == 1 else ""}
{emit_c11_load_codes("            ", load_ca=(kchunks != 2), load_cb=True, slc_expr="kfd_slc", use_buf=True)}
            {"" if kchunks == 2 else """c11_load_streams_r_(r_data, ha, hb, lens, min_len, lane, wa, wb, &ata, &atb, &sca, &scb, kfd_slc);
            if (later < units) {
                const __attribute__((address_space(1))) u8 * nh = headers + (u64)later * 72u;
                const __attribute__((address_space(1))) u32 * nhp = (const __attribute__((address_space(1))) u32 *)nh;
                nha = nhp[0]; nhb = nhp[1];
                nlens = (u32)(*(const __attribute__((address_space(1))) u16 *)(nh + 8u + lane * 2u));
            }"""}
        }}
        float ta = w12_23_warp_sum_dpp_(sum_a) * sa_s;
        {"float tb = w12_23_warp_sum_dpp_(sum_b) * sb_s;" if kchunks == 1 else "(void)sb_s;"}
        if (lane == 0u) {{
            {"u32 r0 = 2u * done_u, r1 = r0 + 1u; if (r0 < m_rows) *(float *)(out + (u64)r0 * c_nb0) = add_p ? (ta + add_p[r0]) : ta; if (r1 < m_rows) *(float *)(out + (u64)r1 * c_nb0) = add_p ? (tb + add_p[r1]) : tb;" if kchunks == 1 else "if (done_u < m_rows) *(float *)(out + (u64)done_u * c_nb0) = add_p ? (ta + add_p[done_u]) : ta;"}
        }}
        if (!more) break;
        unit = after;
        after = later;
        if (after < units) {{
            u32 cv = 0u;
            if (lane == 0u) cv = __builtin_amdgcn_atomic_inc32(claims, units - waves - 1u, __ATOMIC_RELAXED, "");
            later = uni_u32_(2u * waves + (u32)__builtin_amdgcn_readfirstlane((int)cv));
        }}
    }}"""
        out.append(emit_kernel(f"k_mv_c11_bf16_k{kdim}", c11_params, c11_body,
                               "amdgpu_flat_work_group_size(256, 256)"))

    return out


# ---------------------------------------------------------------------------
# 6. Wave 12 HC-POST helpers (k_hc_post_op emitted in emit_w12_runtime_fusions_kernels
#    so w7_*/w8b_*/w12p_*/w12r_* are all defined in both monolithic & sharded builds)
# ---------------------------------------------------------------------------

def emit_w12_hc_post_kernels():
    out = []
    out.append(r"""
typedef const __attribute__((address_space(1))) u8 * w12p_cptr_t;
typedef __attribute__((address_space(1))) u8 * w12p_ptr_t;

static inline __amdgpu_buffer_rsrc_t w12p_hc_buf_rsrc_(w12p_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12p_hc_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline f32x4 w12p_hc_ld_slc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { u32x4 u; f32x4 f; } v;
    v.u = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return v.f;
}
static inline u16 w12p_hc_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline void w12p_hc_st_nt_f32x4_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline void w12p_hc_st_nt_u32x2_(u32x2 v, __attribute__((address_space(1))) u32x2 * p) {
    __asm__ volatile("global_store_b64 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline float w12p_hc_warp_sum16_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}
static inline float w12p_hc_warp_max16_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}
static inline i16x16 w12p_hc_lds_load_i16x16_bk64_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; i16x16 i; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.i;
}
static inline float w12p_hc_dot16_i8_lds_(u32x4 q, const __attribute__((address_space(3))) float * bp) {
    const __attribute__((address_space(3))) f32x4 * b4 = (const __attribute__((address_space(3))) f32x4 *)bp;
    f32x4 v0 = b4[0], v1 = b4[1], v2 = b4[2], v3 = b4[3];
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, v0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, v1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, v2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, v3);
    float bsum = (v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]);
    return s - 128.0f * bsum;
}
""")
    return out


# ---------------------------------------------------------------------------
# 7. Wave 12 Runtime Fusions & Flagship WMMA/MM Kernels (6 kernels):
#    - k_glu_swiglu_pack (bf16 & f16 via is_bf16)
#    - k_wmma_hc_pre_bf16_pack (flagship; absorbs k_hc_wmma_pre_bf16 when pad_bf16=pad_f16=NULL)
#    - k_wmma_64_sk_q8_0 (flagship)
#    - k_wmma_64x128_db_hc_down_q8_0 (flagship)
#    - k_mm_gdn_beta_alpha_q8_0_m4_slc (flagship)
#    - k_hc_post_op (consolidates all 14 HC-post / shexp / down kernels, incl. fa.py k_shexp_hc_post_rms_f32)
# ---------------------------------------------------------------------------

def _emit_hc_down_wmma_branch(tname, bn, use_nt):
    is_bf = (tname == "bf16")
    is_bn32 = (bn == 32)
    vt = "i16x16" if is_bf else "f16x16"
    lf = "w12p_hc_lds_load_i16x16_bk64_s_" if is_bf else "lds_load_f16x16_bk64_s_"
    wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
    max_mt = 5 if is_bn32 else 3
    rows_per_pass = 64 if is_bn32 else 128
    ep_stride = 65 if is_bn32 else 129
    wm_expr = "(wid & 3u)" if is_bn32 else "wid"
    wn_expr = "(wid >> 2)" if is_bn32 else "0u"

    r_ld = ("""f32x4 rv_ = res_srd_ok_ ? w12p_hc_ld_slc_f32x4_(r_res_s_, (u32)((u64)tl_ * r_nb2 + koff_b)) : *(const __attribute__((address_space(1))) f32x4 *)(rrow_ + koff_b);"""
            if use_nt else
            "f32x4 rv_ = *(const __attribute__((address_space(1))) f32x4 *)(rrow_ + koff_b);")
    h_st = ("if (kfd_slc) w12p_hc_st_nt_f32x4_(hv_, hp_); else *hp_ = hv_;" if use_nt else "*hp_ = hv_;")

    def emit_b_step(tok_expr, sq_var):
        pack_code = (
            "u32x2 pv_ = {pack_bf16x2_(hw[0], hw[1]), pack_bf16x2_(hw[2], hw[3])};"
            if is_bf else
            """float m_ = fmaxf_(fmaxf_(fabsf(hw[0]), fabsf(hw[1])), fmaxf_(fabsf(hw[2]), fabsf(hw[3])));
                m_ = w12p_hc_warp_max16_dpp_(m_);
                float inv_bs_ = 1.0f, bs_ = 1.0f;
                if (m_ > 0.0f && m_ <= 3.4028234e38f) {
                    inv_bs_ = (m_ > 1e-30f && m_ < 1e30f) ? fast_rcpf_(m_) : (1.0f / m_);
                    bs_ = m_;
                } else if (m_ == 0.0f) {
                    inv_bs_ = 0.0f; bs_ = 0.0f;
                }
                f32x4 hs_ = hw * inv_bs_;
                u32x2 pv_ = {pack_f16x2_(hs_[0], hs_[1]), pack_f16x2_(hs_[2], hs_[3])};
                if (c4 == 0u) lds_bs[tl_] = bs_;"""
        )
        return f"""
        {{
            const u32 tl_ = {tok_expr};
            u32x2 pv_out = {{0u, 0u}};
            if (tl_ < rem_tok) {{
                const u32 gt_ = t_base + tl_;
                const u32 koff_b = (kb + c4 * 4u) * 4u;
                f32x4 xv_ = *(const __attribute__((address_space(1))) f32x4 *)(x + (u64)gt_ * x_nb1 + koff_b);
                w12p_cptr_t rrow_ = residual + (u64)gt_ * r_nb2 + (u64)s * r_nb1;
                {r_ld}
                f32x4 hv_ = xv_ * lds_pv[s * {bn}u + tl_] + rv_;
                __attribute__((address_space(1))) f32x4 * hp_ = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)gt_ * d_nb2 + (u64)s * d_nb1 + koff_b);
                {h_st}
                {sq_var} += (hv_[0]*hv_[0] + hv_[1]*hv_[1]) + (hv_[2]*hv_[2] + hv_[3]*hv_[3]);
                f32x4 hw = hv_ * w_v4;
                {pack_code}
                pv_out = pv_;
            }} else {{
                {"if (c4 == 0u) lds_bs[tl_] = 0.0f;" if not is_bf else ""}
            }}
            *(__attribute__((address_space(3))) u32x2 *)(lb + tl_ * 64u + (((c4 >> 1) ^ (tl_ & 7u)) * 8u + (c4 & 1u) * 4u)) = pv_out;
        }}"""

    def emit_a_load_to(pass_expr, la_off_expr, row_sub_off):
        if is_bf:
            return f"""
            {{
                const u32 ar_ = (tid >> 3) + {row_sub_off}u;
                const u32 g8_ = tid & 7u;
                const u32 gr_ = ({pass_expr}) * {rows_per_pass}u + ar_;
                u32x4 va_ = (gr_ < n_out)
                    ? *(const __attribute__((address_space(1))) u32x4 *)(w_down + (u64)gr_ * wd_nb1 + (u64)(k_glob + g8_ * 8u) * 2u)
                    : (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)(la + ({la_off_expr}) + ar_ * 64u + (g8_ ^ (ar_ & 7u)) * 8u) = va_;
            }}"""
        else:
            return f"""
            {{
                const u32 ar_ = (tid >> 2) + {row_sub_off}u;
                const u32 aq_ = tid & 3u;
                const u32 gr_ = ({pass_expr}) * {rows_per_pass}u + ar_;
                u32x4 v0_ = {{0,0,0,0}}, v1_ = {{0,0,0,0}};
                if (gr_ < n_out) {{
                    const u32 bi_ = (k_glob >> 5) + (aq_ >> 1);
                    w12p_cptr_t bp_ = w_down + (u64)gr_ * wd_nb1 + (u64)bi_ * 34u;
                    u16 d_ = *(const __attribute__((address_space(1))) u16_u *)bp_;
                    u32x4 q_ = *(const __attribute__((address_space(1))) u32x4_u *)(bp_ + 2u + (aq_ & 1u) * 16u);
                    union {{ u16 u; f16 f; }} hd_; hd_.u = d_;
                    f16x2 d2_ = {{hd_.f, hd_.f}};
                    u32x2 p0_ = pack_q8_(q_[0], d2_), p1_ = pack_q8_(q_[1], d2_);
                    u32x2 p2_ = pack_q8_(q_[2], d2_), p3_ = pack_q8_(q_[3], d2_);
                    v0_ = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                    v1_ = (u32x4){{p2_[0], p2_[1], p3_[0], p3_[1]}};
                }}
                const u32 sw_ = ar_ & 7u;
                *(__attribute__((address_space(3))) u32x4 *)(la + ({la_off_expr}) + ar_ * 64u + ((aq_ * 2u) ^ sw_) * 8u) = v0_;
                *(__attribute__((address_space(3))) u32x4 *)(la + ({la_off_expr}) + ar_ * 64u + ((aq_ * 2u + 1u) ^ sw_) * 8u) = v1_;
            }}"""

    tot_decls  = "\n".join(f"        f32x8 tot_{j} = {{0,0,0,0,0,0,0,0}};" for j in range(max_mt))
    accs_decls = "\n".join(f"            f32x8 acc_{j} = {{0,0,0,0,0,0,0,0}};" for j in range(max_mt))
    acc_merge  = "\n".join(f"            tot_{j} += acc_{j} * inv_s;" for j in range(max_mt))
    upd_acc = (
        "\n".join(f"                    if (p == {j}u) acc_{j} += tmp_ * bs_t;" for j in range(max_mt))
        if not is_bf else
        "\n".join(f"                    if (p == {j}u) acc_{j} += tmp_;" for j in range(max_mt))
    )

    if is_bn32:
        load_p0 = (emit_a_load_to("0u", "0u", 0) + emit_a_load_to("0u", "0u", 32)) if is_bf else emit_a_load_to("0u", "0u", 0)
        if is_bf:
            pref_nxt = r"""
                u32x4 na0_ = {0,0,0,0}, na1_ = {0,0,0,0};
                if (p + 1u < n_passes) {
                    const u32 ar0_ = tid >> 3, g8_ = tid & 7u;
                    const u32 gr0_ = (p + 1u) * 64u + ar0_;
                    const u32 gr1_ = gr0_ + 32u;
                    const u64 koff_w = (u64)(k_glob + g8_ * 8u) * 2u;
                    if (gr0_ < n_out) na0_ = *(const __attribute__((address_space(1))) u32x4 *)(w_down + (u64)gr0_ * wd_nb1 + koff_w);
                    if (gr1_ < n_out) na1_ = *(const __attribute__((address_space(1))) u32x4 *)(w_down + (u64)gr1_ * wd_nb1 + koff_w);
                }"""
            commit_nxt = r"""
                if (p + 1u < n_passes) {
                    cur_buf ^= 1u;
                    const u32 nxt_off = cur_buf * 4096u;
                    const u32 ar0_ = tid >> 3, ar1_ = ar0_ + 32u, g8_ = tid & 7u;
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt_off + ar0_ * 64u + (g8_ ^ (ar0_ & 7u)) * 8u) = na0_;
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt_off + ar1_ * 64u + (g8_ ^ (ar1_ & 7u)) * 8u) = na1_;
                    BARRIER();
                }"""
        else:
            pref_nxt = r"""
                u16 nd_ = 0u; u32x4 nq_ = {0,0,0,0}; bool nok_ = false;
                if (p + 1u < n_passes) {
                    const u32 ar_ = tid >> 2, aq_ = tid & 3u;
                    const u32 gr_ = (p + 1u) * 64u + ar_;
                    if (gr_ < n_out) {
                        nok_ = true;
                        const u32 bi_ = (k_glob >> 5) + (aq_ >> 1);
                        w12p_cptr_t bp_ = w_down + (u64)gr_ * wd_nb1 + (u64)bi_ * 34u;
                        nd_ = *(const __attribute__((address_space(1))) u16_u *)bp_;
                        nq_ = *(const __attribute__((address_space(1))) u32x4_u *)(bp_ + 2u + (aq_ & 1u) * 16u);
                    }
                }"""
            commit_nxt = r"""
                if (p + 1u < n_passes) {
                    cur_buf ^= 1u;
                    const u32 nxt_off = cur_buf * 4096u;
                    const u32 ar_ = tid >> 2, aq_ = tid & 3u, sw_ = ar_ & 7u;
                    u32x4 v0_ = {0,0,0,0}, v1_ = {0,0,0,0};
                    if (nok_) {
                        union { u16 u; f16 f; } hd_; hd_.u = nd_;
                        f16x2 d2_ = {hd_.f, hd_.f};
                        u32x2 p0_ = pack_q8_(nq_[0], d2_), p1_ = pack_q8_(nq_[1], d2_);
                        u32x2 p2_ = pack_q8_(nq_[2], d2_), p3_ = pack_q8_(nq_[3], d2_);
                        v0_ = (u32x4){p0_[0], p0_[1], p1_[0], p1_[1]};
                        v1_ = (u32x4){p2_[0], p2_[1], p3_[0], p3_[1]};
                    }
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt_off + ar_ * 64u + ((aq_ * 2u) ^ sw_) * 8u) = v0_;
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt_off + ar_ * 64u + ((aq_ * 2u + 1u) ^ sw_) * 8u) = v1_;
                    BARRIER();
                }"""

        p_loop_code = f"""
{load_p0}
            BARRIER();
            {"const float bs_t = lds_bs[wn * 16u + lrc];" if not is_bf else ""}
            u32 cur_buf = 0u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < n_passes; ++p) {{
{pref_nxt}
                const __attribute__((address_space(3))) f16 * la_rd = la + cur_buf * 4096u;
                f32x8 tmp_ = {{0,0,0,0,0,0,0,0}};
                __builtin_amdgcn_s_setprio(1);
                #pragma unroll
                for (u32 ks_ = 0u; ks_ < 64u; ks_ += 16u) {{
                    {vt} fa_ = {lf}(la_rd, wm * 16u + lrc, ks_);
                    {vt} fb_ = {lf}(lb, wn * 16u + lrc, ks_);
                    tmp_ = {wi}(fa_, fb_, tmp_);
                }}
                __builtin_amdgcn_s_setprio(0);
{upd_acc}
{commit_nxt}
            }}
            BARRIER();"""
    else:
        a_loads_16 = (
            (emit_a_load_to("p", "0u", 0) + emit_a_load_to("p", "0u", 32) + emit_a_load_to("p", "0u", 64) + emit_a_load_to("p", "0u", 96))
            if is_bf else
            (emit_a_load_to("p", "0u", 0) + emit_a_load_to("p", "0u", 64))
        )
        p_loop_code = f"""
            BARRIER();
            {"const float bs_t = lds_bs[lrc];" if not is_bf else ""}
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < n_passes; ++p) {{
{a_loads_16}
                BARRIER();
                f32x8 tmp_ = {{0,0,0,0,0,0,0,0}};
                __builtin_amdgcn_s_setprio(1);
                #pragma unroll
                for (u32 ks_ = 0u; ks_ < 64u; ks_ += 16u) {{
                    {vt} fa_ = {lf}(la, wm * 16u + lrc, ks_);
                    {vt} fb_ = {lf}(lb, lrc, ks_);
                    tmp_ = {wi}(fa_, fb_, tmp_);
                }}
                __builtin_amdgcn_s_setprio(0);
{upd_acc}
                BARRIER();
            }}"""

    return f"""
        __attribute__((address_space(3))) f16   * la      = (__attribute__((address_space(3))) f16 *)(lds_raw + 0u);
        __attribute__((address_space(3))) f16   * lb      = (__attribute__((address_space(3))) f16 *)(lds_raw + 16384u);
        __attribute__((address_space(3))) float * lds_pv  = (__attribute__((address_space(3))) float *)(lds_raw + 20480u);
        __attribute__((address_space(3))) float * lds_inv = (__attribute__((address_space(3))) float *)(lds_raw + 20992u);
        {"__attribute__((address_space(3))) float * lds_bs = (__attribute__((address_space(3))) float *)(lds_raw + 21120u);" if not is_bf else ""}
        const u32 lrc  = lane & 15u;
        const u32 lh   = lane >> 4;
        const u32 wm   = {wm_expr};
        const u32 wn   = {wn_expr};
        const u32 t_base  = WG_X() * {bn}u;
        const u32 rem_tok = (nt > t_base) ? ((nt - t_base > {bn}u) ? {bn}u : (nt - t_base)) : 0u;
        if (rem_tok == 0u) return;
        const u32 n_passes = (n_out + {rows_per_pass - 1}u) / {rows_per_pass}u;
        const float inv_n = fast_rcpf_((float)n_embd);

        if (tid < {4 * bn}u) {{
            const u32 ps = tid / {bn}u;
            const u32 pt = tid - ps * {bn}u;
            float pv = 0.0f;
            if (pt < rem_tok) {{
                float raw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)(t_base + pt) * p_nb1 + (u64)ps * p_nb0);
                pv = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            }}
            lds_pv[tid] = pv;
        }}
        BARRIER();

        const u32 tok_l = tid >> 4;
        const u32 c4    = tid & 15u;
{tot_decls}

        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {{
{accs_decls}
            float sq0 = 0.0f;
            {"float sq1 = 0.0f;" if is_bn32 else ""}
            w12p_cptr_t w_s = rms_w + (u64)s * w_nb1;
            const u32 k_s_base = s * n_embd;
            {"const u64 res_span_ = (u64)rem_tok * r_nb2; const bool res_srd_ok_ = (kfd_slc != 0u) && (r_nb2 >= (u64)n_embd * 4u) && (res_span_ <= 0x7fffffffu); __amdgpu_buffer_rsrc_t r_res_s_ = w12p_hc_buf_rsrc_(residual + (u64)t_base * r_nb2 + (u64)s * r_nb1, res_srd_ok_ ? (u32)res_span_ : 0u);" if use_nt else ""}

            #pragma clang loop unroll(disable)
            for (u32 kb = 0u; kb < n_embd; kb += 64u) {{
                const u32 k_glob = k_s_base + kb;
                const f32x4 w_v4 = *(const __attribute__((address_space(1))) f32x4 *)(w_s + (u64)(kb + c4 * 4u) * 4u);
{emit_b_step("tok_l", "sq0")}
{emit_b_step("tok_l + 16u", "sq1") if is_bn32 else ""}
{p_loop_code}
            }}

            sq0 = w12p_hc_warp_sum16_dpp_(sq0);
            if (c4 == 0u) lds_inv[tok_l] = fast_rsqrtf_(sq0 * inv_n + eps);
            {"sq1 = w12p_hc_warp_sum16_dpp_(sq1); if (c4 == 0u) lds_inv[tok_l + 16u] = fast_rsqrtf_(sq1 * inv_n + eps);" if is_bn32 else ""}
            BARRIER();
            const float inv_s = lds_inv[wn * 16u + lrc];
{acc_merge}
            if (s + 1u < 4u) BARRIER();
        }}

        #pragma clang loop unroll(disable)
        for (u32 p = 0u; p < n_passes; ++p) {{
            f32x8 v_p = {{0,0,0,0,0,0,0,0}};
            {" ".join(f"if (p == {j}u) v_p = tot_{j};" for j in range(max_mt))}
            BARRIER();
            __attribute__((address_space(3))) float * ep = (__attribute__((address_space(3))) float *)la;
            const u32 ep_t = wn * 16u + lrc;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                ep[ep_t * {ep_stride}u + wm * 16u + lh + ii * 2u] = v_p[ii];
            }}
            BARRIER();
            const u32 er = tid & 15u;
            #pragma clang loop unroll(disable)
            for (u32 st = 0u; st < {2 if is_bn32 else 1}u; ++st) {{
                const u32 et = (tid >> 4) + st * 16u;
                if (et < rem_tok) {{
                    const u32 gt = t_base + et;
                    __attribute__((address_space(1))) float * sp = (__attribute__((address_space(1))) float *)(aux_dst + (u64)gt * aux_nb1);
                    __attribute__((address_space(1))) float * lp = silu_dst ? (__attribute__((address_space(1))) float *)(silu_dst + (u64)gt * silu_nb1) : (__attribute__((address_space(1))) float *)0;
                    #pragma unroll
                    for (u32 j = 0u; j < {4 if is_bn32 else 8}u; ++j) {{
                        const u32 r_loc = er * {4 if is_bn32 else 8}u + j;
                        const u32 gr = p * {rows_per_pass}u + r_loc;
                        if (gr < n_out) {{
                            float val = ep[et * {ep_stride}u + r_loc] * d_sc + d_bias;
                            sp[gr] = val;
                            if (lp && gr < silu_n) lp[gr] = val * fast_rcpf_(1.0f + fast_expf_(-val));
                        }}
                    }}
                }}
            }}
        }}
        return;
"""


def emit_w12_runtime_fusions_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"
    occ8_256  = "amdgpu_flat_work_group_size(256, 256)"

    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w12r_buf_rsrc_(w8b_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
typedef int w12r_i32x2 __attribute__((ext_vector_type(2)));
typedef int w12r_i32x4 __attribute__((ext_vector_type(4)));
static inline f32x4 w12r_ld_dlc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12r_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.fv;
}
static inline u32x2 w12r_ld_dlc_u32x2_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12r_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
    return u.uv;
}
static inline float w12r_dot16_i8_reg_(u32x4 q, f32x4 b0, f32x4 b1, f32x4 b2, f32x4 b3, float bsum128) {
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, b0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, b1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, b2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, b3);
    return s - bsum128;
}
""")

    # 1) SwiGLU + direct BF16 / F16 pack_slots write (is_bf16=1 -> bf16, 0 -> f16)
    #    Keep exact dispatch grid (grid_for(k_pad>>2,64), grid_for(m,4), bx=256) & 15-arg ABI:
    #    - 128 active lanes (4 waves x 32) handle 4 rows x 256 cols at col8 (2x f32x4/lane)
    #    - dlc (aux=4) read-once loads on a/b (58.7 MB >> 32 MiB MALL) so bp (14.7 MB) stays resident
    #    - NT store (slc) on unelided dst; cached global_store_b128 (u32x4) on bp (halves store txns)
    out.append(r"""
static inline f32x4 w12r_glu_vec4_(f32x4 vx, f32x4 vg, u32 glu_op, float alpha, float limit) {
    if (__builtin_expect(glu_op == 2u, 1)) {
        return (f32x4){
            vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])) * vg[0],
            vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])) * vg[1],
            vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])) * vg[2],
            vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])) * vg[3]
        };
    } else if (glu_op == 1u) {
        const float c0 = -1.5957691216057308f;
        return (f32x4){
            vx[0] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[0] * (1.0f + 0.044715f * vx[0] * vx[0]))) * vg[0],
            vx[1] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[1] * (1.0f + 0.044715f * vx[1] * vx[1]))) * vg[1],
            vx[2] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[2] * (1.0f + 0.044715f * vx[2] * vx[2]))) * vg[2],
            vx[3] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[3] * (1.0f + 0.044715f * vx[3] * vx[3]))) * vg[3]
        };
    } else if (glu_op == 3u) {
        float x0 = fminf_(vx[0], limit), g0 = fmax_hw_(fminf_(vg[0], limit), -limit);
        float x1 = fminf_(vx[1], limit), g1 = fmax_hw_(fminf_(vg[1], limit), -limit);
        float x2 = fminf_(vx[2], limit), g2 = fmax_hw_(fminf_(vg[2], limit), -limit);
        float x3 = fminf_(vx[3], limit), g3 = fmax_hw_(fminf_(vg[3], limit), -limit);
        return (f32x4){
            x0 * fast_rcpf_(1.0f + fast_expf_(-alpha * x0)) * (g0 + 1.0f),
            x1 * fast_rcpf_(1.0f + fast_expf_(-alpha * x1)) * (g1 + 1.0f),
            x2 * fast_rcpf_(1.0f + fast_expf_(-alpha * x2)) * (g2 + 1.0f),
            x3 * fast_rcpf_(1.0f + fast_expf_(-alpha * x3)) * (g3 + 1.0f)
        };
    } else if (glu_op == 5u) {
        return (f32x4){
            vx[0] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[0])) * vg[0],
            vx[1] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[1])) * vg[1],
            vx[2] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[2])) * vg[2],
            vx[3] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[3])) * vg[3]
        };
    } else if (glu_op == 0u) {
        return (f32x4){
            fmax_hw_(vx[0], 0.0f) * vg[0], fmax_hw_(vx[1], 0.0f) * vg[1],
            fmax_hw_(vx[2], 0.0f) * vg[2], fmax_hw_(vx[3], 0.0f) * vg[3]
        };
    } else if (glu_op == 6u) {
        float c0 = fmax_hw_(fminf_(vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])), limit), -limit);
        float c1 = fmax_hw_(fminf_(vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])), limit), -limit);
        float c2 = fmax_hw_(fminf_(vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])), limit), -limit);
        float c3 = fmax_hw_(fminf_(vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])), limit), -limit);
        return (f32x4){
            c0 * fmax_hw_(fminf_(vg[0], limit), -limit),
            c1 * fmax_hw_(fminf_(vg[1], limit), -limit),
            c2 * fmax_hw_(fminf_(vg[2], limit), -limit),
            c3 * fmax_hw_(fminf_(vg[3], limit), -limit)
        };
    }
    return (f32x4){
        glu_eval_(vx[0], vg[0], glu_op, alpha, limit),
        glu_eval_(vx[1], vg[1], glu_op, alpha, limit),
        glu_eval_(vx[2], vg[2], glu_op, alpha, limit),
        glu_eval_(vx[3], vg[3], glu_op, alpha, limit)
    };
}
static inline u32x2 w12r_pack_glu4_(f32x4 vr, u32 is_bf16) {
    return is_bf16 ? (u32x2){pack_bf16x2_(vr[0], vr[1]), pack_bf16x2_(vr[2], vr[3])}
                   : (u32x2){pack_f16x2_(vr[0], vr[1]),  pack_f16x2_(vr[2], vr[3])};
}
""")
    out.append(emit_kernel("k_glu_swiglu_pack",
        ["w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t dst", "w8b_ptr_t b_pad",
         "u32 nc", "u32 k_pad", "u32 m", "u32 glu_op", "float alpha", "float limit",
         "u64 a_nb1", "u64 b_nb1", "u64 d_nb1", "u64 pad_nb1", "u32 is_bf16"], r"""
    const u32 lid  = LID_X();
    if (lid >= 128u) return;
    const u32 col0 = WG_X() * 256u + (lid & 31u) * 8u;
    const u32 row  = uni_u32_(WG_Y() * 4u + (lid >> 5));
    if (row >= m || col0 >= k_pad) return;
    const u32 col1 = col0 + 4u;
    __attribute__((address_space(1))) u32x4 * bp8 = (__attribute__((address_space(1))) u32x4 *)(b_pad + (u64)row * pad_nb1 + (u64)col0 * 2u);
    if (__builtin_expect(col0 + 8u <= nc, 1)) {
        const __amdgpu_buffer_rsrc_t ra = w12r_buf_rsrc_(a + (u64)row * a_nb1, nc * 4u);
        const __amdgpu_buffer_rsrc_t rb = w12r_buf_rsrc_(b + (u64)row * b_nb1, nc * 4u);
        const u32 off0 = col0 * 4u;
        const u32 off1 = col1 * 4u;
        const f32x4 vx0 = w12r_ld_dlc_f32x4_(ra, off0);
        const f32x4 vx1 = w12r_ld_dlc_f32x4_(ra, off1);
        const f32x4 vg0 = w12r_ld_dlc_f32x4_(rb, off0);
        const f32x4 vg1 = w12r_ld_dlc_f32x4_(rb, off1);
        const f32x4 vr0 = w12r_glu_vec4_(vx0, vg0, glu_op, alpha, limit);
        const f32x4 vr1 = w12r_glu_vec4_(vx1, vg1, glu_op, alpha, limit);
        if (dst) {
            __attribute__((address_space(1))) f32x4 * dp = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1) + (col0 >> 2);
            w12p_hc_st_nt_f32x4_(vr0, dp);
            w12p_hc_st_nt_f32x4_(vr1, dp + 1u);
        }
        const u32x2 lo2 = w12r_pack_glu4_(vr0, is_bf16);
        const u32x2 hi2 = w12r_pack_glu4_(vr1, is_bf16);
        *bp8 = (u32x4){lo2[0], lo2[1], hi2[0], hi2[1]};
    } else {
        u32x2 lo2 = {0u, 0u}, hi2 = {0u, 0u};
        const __amdgpu_buffer_rsrc_t ra = w12r_buf_rsrc_(a + (u64)row * a_nb1, nc * 4u);
        const __amdgpu_buffer_rsrc_t rb = w12r_buf_rsrc_(b + (u64)row * b_nb1, nc * 4u);
        if (col0 + 4u <= nc) {
            const u32 off0 = col0 * 4u;
            const f32x4 vr0 = w12r_glu_vec4_(w12r_ld_dlc_f32x4_(ra, off0), w12r_ld_dlc_f32x4_(rb, off0), glu_op, alpha, limit);
            if (dst) {
                w12p_hc_st_nt_f32x4_(vr0, (__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1) + (col0 >> 2));
            }
            lo2 = w12r_pack_glu4_(vr0, is_bf16);
        } else if (col0 < nc) {
            const __attribute__((address_space(1))) float * ap = (const __attribute__((address_space(1))) float *)(a + (u64)row * a_nb1);
            const __attribute__((address_space(1))) float * gp = (const __attribute__((address_space(1))) float *)(b + (u64)row * b_nb1);
            __attribute__((address_space(1))) float * dp = dst ? (__attribute__((address_space(1))) float *)(dst + (u64)row * d_nb1) : (__attribute__((address_space(1))) float *)0;
            float r0 = (col0 + 0u < nc) ? glu_eval_(ap[col0 + 0u], gp[col0 + 0u], glu_op, alpha, limit) : 0.0f;
            float r1 = (col0 + 1u < nc) ? glu_eval_(ap[col0 + 1u], gp[col0 + 1u], glu_op, alpha, limit) : 0.0f;
            float r2 = (col0 + 2u < nc) ? glu_eval_(ap[col0 + 2u], gp[col0 + 2u], glu_op, alpha, limit) : 0.0f;
            float r3 = (col0 + 3u < nc) ? glu_eval_(ap[col0 + 3u], gp[col0 + 3u], glu_op, alpha, limit) : 0.0f;
            if (dp) {
                if (col0 + 0u < nc) dp[col0 + 0u] = r0;
                if (col0 + 1u < nc) dp[col0 + 1u] = r1;
                if (col0 + 2u < nc) dp[col0 + 2u] = r2;
                if (col0 + 3u < nc) dp[col0 + 3u] = r3;
            }
            lo2 = w12r_pack_glu4_((f32x4){r0, r1, r2, r3}, is_bf16);
        }
        if (col1 + 4u <= nc) {
            const u32 off1 = col1 * 4u;
            const f32x4 vr1 = w12r_glu_vec4_(w12r_ld_dlc_f32x4_(ra, off1), w12r_ld_dlc_f32x4_(rb, off1), glu_op, alpha, limit);
            if (dst) {
                w12p_hc_st_nt_f32x4_(vr1, (__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1) + (col1 >> 2));
            }
            hi2 = w12r_pack_glu4_(vr1, is_bf16);
        } else if (col1 < nc) {
            const __attribute__((address_space(1))) float * ap = (const __attribute__((address_space(1))) float *)(a + (u64)row * a_nb1);
            const __attribute__((address_space(1))) float * gp = (const __attribute__((address_space(1))) float *)(b + (u64)row * b_nb1);
            __attribute__((address_space(1))) float * dp = dst ? (__attribute__((address_space(1))) float *)(dst + (u64)row * d_nb1) : (__attribute__((address_space(1))) float *)0;
            float r0 = (col1 + 0u < nc) ? glu_eval_(ap[col1 + 0u], gp[col1 + 0u], glu_op, alpha, limit) : 0.0f;
            float r1 = (col1 + 1u < nc) ? glu_eval_(ap[col1 + 1u], gp[col1 + 1u], glu_op, alpha, limit) : 0.0f;
            float r2 = (col1 + 2u < nc) ? glu_eval_(ap[col1 + 2u], gp[col1 + 2u], glu_op, alpha, limit) : 0.0f;
            float r3 = (col1 + 3u < nc) ? glu_eval_(ap[col1 + 3u], gp[col1 + 3u], glu_op, alpha, limit) : 0.0f;
            if (dp) {
                if (col1 + 0u < nc) dp[col1 + 0u] = r0;
                if (col1 + 1u < nc) dp[col1 + 1u] = r1;
                if (col1 + 2u < nc) dp[col1 + 2u] = r2;
                if (col1 + 3u < nc) dp[col1 + 3u] = r3;
            }
            hi2 = w12r_pack_glu4_((f32x4){r0, r1, r2, r3}, is_bf16);
        }
        if (__builtin_expect(col0 + 8u <= k_pad, 1)) {
            *bp8 = (u32x4){lo2[0], lo2[1], hi2[0], hi2[1]};
        } else {
            __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)bp8;
            *bp = lo2;
            if (col1 < k_pad) bp[1] = hi2;
        }
    }
""", attrs=occ8_256))

    # 2) Flagship Prefill HC_PRE BF16 WMMA + optional direct BF16 &/or F16 pack_slots write
    out.append(emit_kernel("k_wmma_hc_pre_bf16_pack",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
         "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
         "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[32 * 256];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

    const bool x_is_f16 = (uni_u32_((u32)(x_nb1 >> 63)) != 0u);
    const u64 x_nb1_eff = x_nb1 & ~(1ULL << 63);

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 3u;
    const u32 wn   = wid >> 2;

    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg      = WG_X();
    const u32 n_tile  = wg / m_tiles;
    const u32 m_tile  = wg - n_tile * m_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 32u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 32u) ? 32u : (nt - t_base)) : 0u;

    const u32 br     = tid >> 3;
    const u32 g8     = tid & 7u;
    const u32 tok_ld = t_base + br;
    const u32 sw_br  = br & 7u;
    const u32 b_sw_c = (g8 ^ sw_br) * 8u;
    #pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < 4u; ++kb) {
        u32x4 vb = {0,0,0,0};
        if (tok_ld < nt) {
            w8b_cptr_t bp = lo + (u64)tok_ld * lo_nb1 + (u64)(kb * 64u + g8 * 8u) * 4u;
            f32x4 f0 = *(const __attribute__((address_space(1))) f32x4 *)(bp);
            f32x4 f1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + 16u);
            vb = (u32x4){pack_bf16x2_(f0[0], f0[1]), pack_bf16x2_(f0[2], f0[3]),
                         pack_bf16x2_(f1[0], f1[1]), pack_bf16x2_(f1[2], f1[3])};
        }
        *(__attribute__((address_space(3))) u32x4 *)(lb + (kb * 32u + br) * 64u + b_sw_c) = vb;
    }

    const u32 r0     = br;
    const u32 r1     = br + 32u;
    const u32 row0   = m_base + r0;
    const u32 row1   = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 em     = m_base + wm * 16u + lrc;
    const u32 lt_b   = wn * 16u + lh;

    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) &&
                           ((u64)n_embd * (x_is_f16 ? 2u : 4u) <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);
    const bool use_nt_p  = ((u64)n_embd * (u64)nt * 8ull > 31457280ull);

    f32x8 sum_acc = {0,0,0,0,0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        {
            u32x4 wa0 = (row0 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 wa1 = (row1 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
        }
        BARRIER();

        f32x8 g_acc = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                const u64 koff = (u64)((kb + 1u) * 64u + g8 * 8u) * 2u;
                if (row0 < n_embd) na0 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + koff);
                if (row1 < n_embd) na1 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + koff);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + kb * 2048u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 ks = 0u; ks < 64u; ks += 16u) {
                i16x16 fb = w8b_lds_load_i16x16_bk64_s_(lb_rd, wn * 16u + lrc, ks);
                i16x16 fa = w8b_lds_load_i16x16_bk64_s_(la_rd, wm * 16u + lrc, ks);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb, fa, g_acc);
            }
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                BARRIER();
            }
        }

        if (em < n_embd) {
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1_eff;
            __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, use_slc_x ? (u32)((u64)rem_tok * x_nb2) : 0u);
            if (x_is_f16) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt = lt_b + ii * 2u;
                    if (lt < rem_tok) {
                        const u64 xoff = (u64)lt * x_nb2 + (u64)em * 2u;
                        float xv;
                        if (use_slc_x) {
                            union { u16 u; f16 h; } _xh;
                            _xh.u = w11_ld_slc_b16_(rx, (u32)xoff);
                            xv = (float)_xh.h;
                        } else {
                            xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + xoff);
                        }
                        sum_acc[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g_acc[ii]));
                    }
                }
            } else {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt = lt_b + ii * 2u;
                    if (lt < rem_tok) {
                        const u64 xoff = (u64)lt * x_nb2 + (u64)em * 4u;
                        float xv = use_slc_x ? w11_ld_slc_f32_(rx, (u32)xoff)
                                             : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                        sum_acc[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g_acc[ii]));
                    }
                }
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    if (em < n_embd) {
        w8b_ptr_t d_em  = dst      ? (dst      + (u64)t_base * d_nb1        + (u64)em * 4u) : (w8b_ptr_t)0;
        w8b_ptr_t pb_em = pad_bf16 ? (pad_bf16 + (u64)t_base * pad_bf16_nb1 + (u64)em * 2u) : (w8b_ptr_t)0;
        w8b_ptr_t pf_em = pad_f16  ? (pad_f16  + (u64)t_base * pad_f16_nb1  + (u64)em * 2u) : (w8b_ptr_t)0;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 lt = lt_b + ii * 2u;
            if (lt < rem_tok) {
                float v = sum_acc[ii] * scale;
                if (d_em) {
                    __attribute__((address_space(1))) float * dp = (__attribute__((address_space(1))) float *)(d_em + (u64)lt * d_nb1);
                    if (use_nt_d) __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(dp), "v"(v) : "memory");
                    else *dp = v;
                }
                if (pb_em) {
                    u16 bv_ = f32_to_bf16_u16_(v);
                    __attribute__((address_space(1))) u16 * bp_ = (__attribute__((address_space(1))) u16 *)(pb_em + (u64)lt * pad_bf16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(bp_), "v"((u32)bv_) : "memory");
                    else *bp_ = bv_;
                }
                if (pf_em) {
                    u16 fv_ = f32_to_fp16(v);
                    __attribute__((address_space(1))) u16 * fp_ = (__attribute__((address_space(1))) u16 *)(pf_em + (u64)lt * pad_f16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(fp_), "v"((u32)fv_) : "memory");
                    else *fp_ = fv_;
                }
            }
        }
    }
""", attrs=occ8_256))

    # 2B) Flagship Prefill HC_PRE Q8_0 (AoS + SoA!) WMMA + optional direct BF16 &/or F16 pack_slots write
    # Eliminates writing 64 MiB FP32 mixes + reading 128 MiB back on Q4_K_XL / IQ4_XS!
    out.append(emit_kernel("k_wmma_hc_pre_q8_0_pack",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
         "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
         "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[32 * 256];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

    const bool is_soa = (uni_u32_((u32)(w_nb1 >> 63)) != 0u);
    const u64 w_nb1_eff = w_nb1 & ~(1ULL << 63);
    const bool x_is_f16 = (uni_u32_((u32)(x_nb1 >> 63)) != 0u);
    const u64 x_nb1_eff = x_nb1 & ~(1ULL << 63);
    const u64 w_rt_stride = 4ULL * 1088ULL; // k=256 -> 4 tiles of 64 elems!

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 3u;
    const u32 wn   = wid >> 2;

    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg      = WG_X();
    const u32 n_tile  = wg / m_tiles;
    const u32 m_tile  = wg - n_tile * m_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 32u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 32u) ? 32u : (nt - t_base)) : 0u;

    const u32 br     = tid >> 3;
    const u32 g8     = tid & 7u;
    const u32 tok_ld = t_base + br;
    const u32 sw_br  = br & 7u;
    const u32 b_sw_c = (g8 ^ sw_br) * 8u;
    #pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < 4u; ++kb) {
        u32x4 vb = {0,0,0,0};
        if (tok_ld < nt) {
            w8b_cptr_t bp = lo + (u64)tok_ld * lo_nb1 + (u64)(kb * 64u + g8 * 8u) * 4u;
            f32x4 f0 = *(const __attribute__((address_space(1))) f32x4 *)(bp);
            f32x4 f1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + 16u);
            vb = (u32x4){pack_f16x2_(f0[0], f0[1]), pack_f16x2_(f0[2], f0[3]),
                         pack_f16x2_(f1[0], f1[1]), pack_f16x2_(f1[2], f1[3])};
        }
        *(__attribute__((address_space(3))) u32x4 *)(lb + (kb * 32u + br) * 64u + b_sw_c) = vb;
    }

    const u32 r0     = br;
    const u32 r1     = br + 32u;
    const u32 row0   = m_base + r0;
    const u32 row1   = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 em     = m_base + wm * 16u + lrc;
    const u32 lt_b   = wn * 16u + lh;
    const u32 sub_q  = g8 >> 2;
    const u32 q_off  = (g8 & 3u) * 8u;

    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) &&
                           ((u64)n_embd * (x_is_f16 ? 2u : 4u) <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);
    const bool use_nt_p  = ((u64)n_embd * (u64)nt * 8ull > 31457280ull);

    #define HCQ8_LD_(DST_, ROW_ABS_, KB_I_) do { \
        const u64 _ra = (ROW_ABS_); \
        if (_ra >= (u64)n_embd * 4ULL) { (DST_) = (u32x4){0,0,0,0}; } \
        else { \
            f16 _dh; u32 _q0, _q1; \
            if (is_soa) { \
                const u32 _rl = (u32)(_ra & 15ULL); \
                w8b_cptr_t _tb = w_up + (_ra >> 4) * w_rt_stride + (u64)(KB_I_) * 1088ULL; \
                _dh = *(const __attribute__((address_space(1))) f16 *)(_tb + 1024u + _rl * 4u + sub_q * 2u); \
                u32x2 _qv = *(const __attribute__((address_space(1))) u32x2 *)(_tb + _rl * 64u + sub_q * 32u + q_off); \
                _q0 = _qv[0]; _q1 = _qv[1]; \
            } else { \
                w8b_cptr_t _bp = w_up + _ra * w_nb1_eff + (u64)((KB_I_) * 2u + sub_q) * 34ULL; \
                _dh = *(const __attribute__((address_space(1))) f16_u *)_bp; \
                _q0 = *(const __attribute__((address_space(1))) u32_u *)(_bp + 2u + q_off); \
                _q1 = *(const __attribute__((address_space(1))) u32_u *)(_bp + 6u + q_off); \
            } \
            f16x2 _d2 = {_dh, _dh}; \
            u32x2 _p0 = w9b_pack_q8_(_q0, _d2), _p1 = w9b_pack_q8_(_q1, _d2); \
            (DST_) = (u32x4){_p0[0], _p0[1], _p1[0], _p1[1]}; \
        } \
    } while (0)

    f32x8 sum_acc = {0,0,0,0,0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        {
            u32x4 wa0 = {0,0,0,0}, wa1 = {0,0,0,0};
            if (row0 < n_embd) HCQ8_LD_(wa0, w_s_base + row0, 0u);
            if (row1 < n_embd) HCQ8_LD_(wa1, w_s_base + row1, 0u);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
        }
        BARRIER();

        f32x8 g_acc = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                if (row0 < n_embd) HCQ8_LD_(na0, w_s_base + row0, kb + 1u);
                if (row1 < n_embd) HCQ8_LD_(na1, w_s_base + row1, kb + 1u);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + kb * 2048u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 ks = 0u; ks < 64u; ks += 16u) {
                f16x16 fb = lds_load_f16x16_bk64_s_(lb_rd, wn * 16u + lrc, ks);
                f16x16 fa = lds_load_f16x16_bk64_s_(la_rd, wm * 16u + lrc, ks);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb, fa, g_acc);
            }
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                BARRIER();
            }
        }

        if (em < n_embd) {
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1_eff;
            __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, use_slc_x ? (u32)((u64)rem_tok * x_nb2) : 0u);
            if (x_is_f16) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt = lt_b + ii * 2u;
                    if (lt < rem_tok) {
                        const u64 xoff = (u64)lt * x_nb2 + (u64)em * 2u;
                        float xv;
                        if (use_slc_x) {
                            union { u16 u; f16 h; } _xh;
                            _xh.u = w11_ld_slc_b16_(rx, (u32)xoff);
                            xv = (float)_xh.h;
                        } else {
                            xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + xoff);
                        }
                        sum_acc[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g_acc[ii]));
                    }
                }
            } else {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt = lt_b + ii * 2u;
                    if (lt < rem_tok) {
                        const u64 xoff = (u64)lt * x_nb2 + (u64)em * 4u;
                        float xv = use_slc_x ? w11_ld_slc_f32_(rx, (u32)xoff)
                                             : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                        sum_acc[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g_acc[ii]));
                    }
                }
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    if (em < n_embd) {
        w8b_ptr_t d_em  = dst      ? (dst      + (u64)t_base * d_nb1        + (u64)em * 4u) : (w8b_ptr_t)0;
        w8b_ptr_t pb_em = pad_bf16 ? (pad_bf16 + (u64)t_base * pad_bf16_nb1 + (u64)em * 2u) : (w8b_ptr_t)0;
        w8b_ptr_t pf_em = pad_f16  ? (pad_f16  + (u64)t_base * pad_f16_nb1  + (u64)em * 2u) : (w8b_ptr_t)0;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 lt = lt_b + ii * 2u;
            if (lt < rem_tok) {
                float v = sum_acc[ii] * scale;
                if (d_em) {
                    __attribute__((address_space(1))) float * dp = (__attribute__((address_space(1))) float *)(d_em + (u64)lt * d_nb1);
                    if (use_nt_d) __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(dp), "v"(v) : "memory");
                    else *dp = v;
                }
                if (pb_em) {
                    u16 bv_ = f32_to_bf16_u16_(v);
                    __attribute__((address_space(1))) u16 * bp_ = (__attribute__((address_space(1))) u16 *)(pb_em + (u64)lt * pad_bf16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(bp_), "v"((u32)bv_) : "memory");
                    else *bp_ = bv_;
                }
                if (pf_em) {
                    u16 fv_ = f32_to_fp16(v);
                    __attribute__((address_space(1))) u16 * fp_ = (__attribute__((address_space(1))) u16 *)(pf_em + (u64)lt * pad_f16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(fp_), "v"((u32)fv_) : "memory");
                    else *fp_ = fv_;
                }
            }
        }
    }
""", attrs=occ8_256))

    # 2C) TT=2 (64 tokens/WG) variant of HC_PRE Q8_0: same 32 KiB LDS, 2x fewer w_up loads & dequants!
    out.append(emit_kernel("k_wmma_hc_pre_q8_0_pack_tt2",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
         "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
         "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

    const bool is_soa = (uni_u32_((u32)(w_nb1 >> 63)) != 0u);
    const u64 w_nb1_eff = w_nb1 & ~(1ULL << 63);
    const bool x_is_f16 = (uni_u32_((u32)(x_nb1 >> 63)) != 0u);
    const u64 x_nb1_eff = x_nb1 & ~(1ULL << 63);
    const u64 w_rt_stride = 4ULL * 1088ULL;

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 3u;
    const u32 wn   = wid >> 2;

    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg      = WG_X();
    const u32 n_tile  = wg / m_tiles;
    const u32 m_tile  = wg - n_tile * m_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 64u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 64u) ? 64u : (nt - t_base)) : 0u;

    const u32 br     = tid >> 3;
    const u32 g8     = tid & 7u;
    const u32 r0     = br;
    const u32 r1     = br + 32u;
    const u32 row0   = m_base + r0;
    const u32 row1   = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 em     = m_base + wm * 16u + lrc;
    const u32 lt_b   = wn * 16u + lh;
    const u32 sub_q  = g8 >> 2;
    const u32 q_off  = (g8 & 3u) * 8u;
    const u32 tok_l0 = t_base + r0;
    const u32 tok_l1 = t_base + r1;
    const u32 r_t    = tid >> 4;
    const u32 c4     = tid & 15u;
    const u32 em_c4  = c4 * 4u;
    const u32 em_g   = m_base + em_c4;
    const bool em4_ok = (em_g + 3u < n_embd);
    (void)em;

    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) &&
                           ((u64)n_embd * (x_is_f16 ? 2u : 4u) <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);
    const bool d_vec_ok  = em4_ok && ((d_nb1 & 15u) == 0u) && (((u64)dst & 15u) == 0u);
    const bool pb_vec_ok = em4_ok && ((pad_bf16_nb1 & 7u) == 0u) && (((u64)pad_bf16 & 7u) == 0u);
    const bool pf_vec_ok = em4_ok && ((pad_f16_nb1 & 7u) == 0u) && (((u64)pad_f16 & 7u) == 0u);

    #define HCQ8T2_LDA_(DST_, ROW_ABS_, KB_I_) do { \
        const u64 _ra = (ROW_ABS_); \
        if (_ra >= (u64)n_embd * 4ULL) { (DST_) = (u32x4){0,0,0,0}; } \
        else { \
            f16 _dh; u32 _q0, _q1; \
            if (is_soa) { \
                const u32 _rl = (u32)(_ra & 15ULL); \
                w8b_cptr_t _tb = w_up + (_ra >> 4) * w_rt_stride + (u64)(KB_I_) * 1088ULL; \
                _dh = *(const __attribute__((address_space(1))) f16 *)(_tb + 1024u + _rl * 4u + sub_q * 2u); \
                u32x2 _qv = *(const __attribute__((address_space(1))) u32x2 *)(_tb + _rl * 64u + sub_q * 32u + q_off); \
                _q0 = _qv[0]; _q1 = _qv[1]; \
            } else { \
                w8b_cptr_t _bp = w_up + _ra * w_nb1_eff + (u64)((KB_I_) * 2u + sub_q) * 34ULL; \
                _dh = *(const __attribute__((address_space(1))) f16_u *)_bp; \
                _q0 = *(const __attribute__((address_space(1))) u32_u *)(_bp + 2u + q_off); \
                _q1 = *(const __attribute__((address_space(1))) u32_u *)(_bp + 6u + q_off); \
            } \
            f16x2 _d2 = {_dh, _dh}; \
            u32x2 _p0 = w9b_pack_q8_(_q0, _d2), _p1 = w9b_pack_q8_(_q1, _d2); \
            (DST_) = (u32x4){_p0[0], _p0[1], _p1[0], _p1[1]}; \
        } \
    } while (0)

    #define HCQ8T2_LDB_(D0_, D1_, KB_I_) do { \
        (D0_) = (u32x4){0,0,0,0}; (D1_) = (u32x4){0,0,0,0}; \
        const u64 _kc = (u64)((KB_I_) * 64u + g8 * 8u) * 4u; \
        if (tok_l0 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l0 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D0_) = (u32x4){pack_f16x2_(_f0[0], _f0[1]), pack_f16x2_(_f0[2], _f0[3]), pack_f16x2_(_f1[0], _f1[1]), pack_f16x2_(_f1[2], _f1[3])}; \
        } \
        if (tok_l1 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l1 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D1_) = (u32x4){pack_f16x2_(_f0[0], _f0[1]), pack_f16x2_(_f0[2], _f0[3]), pack_f16x2_(_f1[0], _f1[1]), pack_f16x2_(_f1[2], _f1[3])}; \
        } \
    } while (0)

    f32x4 acc_s0 = {0,0,0,0}, acc_s1 = {0,0,0,0}, acc_s2 = {0,0,0,0}, acc_s3 = {0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        {
            u32x4 wa0 = {0,0,0,0}, wa1 = {0,0,0,0}, wb0, wb1;
            if (row0 < n_embd) HCQ8T2_LDA_(wa0, w_s_base + row0, 0u);
            if (row1 < n_embd) HCQ8T2_LDA_(wa1, w_s_base + row1, 0u);
            HCQ8T2_LDB_(wb0, wb1, 0u);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off0) = wb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off1) = wb1;
        }
        BARRIER();

        f32x8 g0 = {0,0,0,0,0,0,0,0};
        f32x8 g1 = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0}, nb0 = {0,0,0,0}, nb1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                if (row0 < n_embd) HCQ8T2_LDA_(na0, w_s_base + row0, kb + 1u);
                if (row1 < n_embd) HCQ8T2_LDA_(na1, w_s_base + row1, kb + 1u);
                HCQ8T2_LDB_(nb0, nb1, kb + 1u);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + cur * 4096u;
            __builtin_amdgcn_s_setprio(1);
            #pragma clang loop unroll(disable)
            for (u32 ks = 0u; ks < 64u; ks += 16u) {
                f16x16 fa  = lds_load_f16x16_bk64_s_(la_rd, wm * 16u + lrc, ks);
                f16x16 fb0 = lds_load_f16x16_bk64_s_(lb_rd, wn * 16u + lrc, ks);
                f16x16 fb1 = lds_load_f16x16_bk64_s_(lb_rd, 32u + wn * 16u + lrc, ks);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, g0);
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, g1);
            }
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off0) = nb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off1) = nb1;
                BARRIER();
            }
        }
        BARRIER();
        __attribute__((address_space(3))) float * lg = (__attribute__((address_space(3))) float *)la;
        {
            const u32 em_loc = wm * 16u + lrc;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                lg[(lt_b + ii * 2u) * 64u + em_loc] = g0[ii];
                lg[(32u + lt_b + ii * 2u) * 64u + em_loc] = g1[ii];
            }
        }
        BARRIER();
        {
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1_eff;
            const bool m_full_u = (uni_u32_((m_base + 63u < n_embd) ? 1u : 0u) != 0u);
            const bool fast_f32_vec = (uni_u32_((!x_is_f16 && m_full_u && (rem_tok == 64u) && ((x_nb2 & 15u) == 0u) && (((u64)x_hc & 15u) == 0u) && ((x_nb1_eff & 15u) == 0u)) ? 1u : 0u) != 0u);
            const bool fast_f16_vec = (uni_u32_((x_is_f16 && m_full_u && (rem_tok == 64u) && ((x_nb2 & 7u) == 0u) && (((u64)x_hc & 7u) == 0u) && ((x_nb1_eff & 7u) == 0u)) ? 1u : 0u) != 0u);
            if (fast_f32_vec) {
                f32x4 _x0, _x1, _x2, _x3;
                if (use_slc_x) {
                    __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, (u32)(64ULL * x_nb2));
                    const u32 x_step_b = (u32)(16ULL * x_nb2);
                    const u32 xo0 = (u32)((u64)r_t * x_nb2 + (u64)em_g * 4u);
                    _x0 = w12r_ld_dlc_f32x4_(rx, xo0);
                    _x1 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b);
                    _x2 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b * 2u);
                    _x3 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b * 3u);
                } else {
                    const u64 x_step_b = 16ULL * x_nb2;
                    w8b_cptr_t xp = x_sb + (u64)r_t * x_nb2 + (u64)em_g * 4u;
                    _x0 = *(const __attribute__((address_space(1))) f32x4 *)xp;
                    _x1 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b);
                    _x2 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b * 2ULL);
                    _x3 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b * 3ULL);
                }
                #define HCQ8T2_AF32P_(LT_, XV_, ACC_) do { \
                    const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + ((LT_) + r_t) * 64u + em_c4); \
                    (ACC_)[0] += (XV_)[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[0])); \
                    (ACC_)[1] += (XV_)[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[1])); \
                    (ACC_)[2] += (XV_)[2] * fast_rcpf_(1.0f + fast_expf_(-_gv[2])); \
                    (ACC_)[3] += (XV_)[3] * fast_rcpf_(1.0f + fast_expf_(-_gv[3])); \
                } while (0)
                HCQ8T2_AF32P_(0u,  _x0, acc_s0);
                HCQ8T2_AF32P_(16u, _x1, acc_s1);
                HCQ8T2_AF32P_(32u, _x2, acc_s2);
                HCQ8T2_AF32P_(48u, _x3, acc_s3);
                #undef HCQ8T2_AF32P_
            } else if (fast_f16_vec) {
                u32x2 _x0, _x1, _x2, _x3;
                if (use_slc_x) {
                    __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, (u32)(64ULL * x_nb2));
                    const u32 x_step_b = (u32)(16ULL * x_nb2);
                    const u32 xo0 = (u32)((u64)r_t * x_nb2 + (u64)em_g * 2u);
                    _x0 = w12r_ld_dlc_u32x2_(rx, xo0);
                    _x1 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b);
                    _x2 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b * 2u);
                    _x3 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b * 3u);
                } else {
                    const u64 x_step_b = 16ULL * x_nb2;
                    w8b_cptr_t xp = x_sb + (u64)r_t * x_nb2 + (u64)em_g * 2u;
                    _x0 = *(const __attribute__((address_space(1))) u32x2 *)xp;
                    _x1 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b);
                    _x2 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b * 2ULL);
                    _x3 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b * 3ULL);
                }
                #define HCQ8T2_AF16P_(LT_, XH_, ACC_) do { \
                    const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + ((LT_) + r_t) * 64u + em_c4); \
                    union { u32 u; f16x2 h2; } _lo, _hi; _lo.u = (XH_)[0]; _hi.u = (XH_)[1]; \
                    (ACC_)[0] += (float)_lo.h2[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[0])); \
                    (ACC_)[1] += (float)_lo.h2[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[1])); \
                    (ACC_)[2] += (float)_hi.h2[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[2])); \
                    (ACC_)[3] += (float)_hi.h2[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[3])); \
                } while (0)
                HCQ8T2_AF16P_(0u,  _x0, acc_s0);
                HCQ8T2_AF16P_(16u, _x1, acc_s1);
                HCQ8T2_AF16P_(32u, _x2, acc_s2);
                HCQ8T2_AF16P_(48u, _x3, acc_s3);
                #undef HCQ8T2_AF16P_
            } else if (em_g < n_embd) {
                #define HCQ8T2_ACC_(LT_OFF_, ACC_) do { \
                    const u32 _lt = (LT_OFF_) + r_t; \
                    if (_lt < rem_tok) { \
                        const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + _lt * 64u + em_c4); \
                        if (x_is_f16) { \
                            for (u32 _j = 0u; _j < 4u; ++_j) { \
                                if (em_g + _j < n_embd) { \
                                    const u64 _xo = (u64)_lt * x_nb2 + (u64)(em_g + _j) * 2u; \
                                    float _xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + _xo); \
                                    (ACC_)[_j] += _xv * fast_rcpf_(1.0f + fast_expf_(-_gv[_j])); \
                                } \
                            } \
                        } else { \
                            for (u32 _j = 0u; _j < 4u; ++_j) { \
                                if (em_g + _j < n_embd) { \
                                    const u64 _xo = (u64)_lt * x_nb2 + (u64)(em_g + _j) * 4u; \
                                    float _xv = *(const __attribute__((address_space(1))) float *)(x_sb + _xo); \
                                    (ACC_)[_j] += _xv * fast_rcpf_(1.0f + fast_expf_(-_gv[_j])); \
                                } \
                            } \
                        } \
                    } \
                } while (0)
                HCQ8T2_ACC_(0u,  acc_s0);
                HCQ8T2_ACC_(16u, acc_s1);
                HCQ8T2_ACC_(32u, acc_s2);
                HCQ8T2_ACC_(48u, acc_s3);
                #undef HCQ8T2_ACC_
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    if (em_g < n_embd) {
        w8b_ptr_t d_em  = dst      ? (dst      + (u64)t_base * d_nb1        + (u64)em_g * 4u) : (w8b_ptr_t)0;
        w8b_ptr_t pb_em = pad_bf16 ? (pad_bf16 + (u64)t_base * pad_bf16_nb1 + (u64)em_g * 2u) : (w8b_ptr_t)0;
        w8b_ptr_t pf_em = pad_f16  ? (pad_f16  + (u64)t_base * pad_f16_nb1  + (u64)em_g * 2u) : (w8b_ptr_t)0;
        #define HCQ8T2_ST4_(LT_OFF_, ACC_) do { \
            const u32 _lt = (LT_OFF_) + r_t; \
            if (_lt < rem_tok) { \
                const f32x4 _v = (ACC_) * scale; \
                if (d_em) { \
                    if (d_vec_ok) { \
                        __attribute__((address_space(1))) f32x4 * _dp = (__attribute__((address_space(1))) f32x4 *)(d_em + (u64)_lt * d_nb1); \
                        if (use_nt_d) w12p_hc_st_nt_f32x4_(_v, _dp); \
                        else *_dp = _v; \
                    } else { \
                        __attribute__((address_space(1))) float * _dp = (__attribute__((address_space(1))) float *)(d_em + (u64)_lt * d_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _dp[_j] = _v[_j]; \
                    } \
                } \
                if (pb_em) { \
                    if (pb_vec_ok) { \
                        const u32x2 _bv = (u32x2){pack_bf16x2_(_v[0], _v[1]), pack_bf16x2_(_v[2], _v[3])}; \
                        *(__attribute__((address_space(1))) u32x2 *)(pb_em + (u64)_lt * pad_bf16_nb1) = _bv; \
                    } else { \
                        __attribute__((address_space(1))) u16 * _bp = (__attribute__((address_space(1))) u16 *)(pb_em + (u64)_lt * pad_bf16_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _bp[_j] = f32_to_bf16_u16_(_v[_j]); \
                    } \
                } \
                if (pf_em) { \
                    if (pf_vec_ok) { \
                        const u32x2 _fv = (u32x2){pack_f16x2_(_v[0], _v[1]), pack_f16x2_(_v[2], _v[3])}; \
                        *(__attribute__((address_space(1))) u32x2 *)(pf_em + (u64)_lt * pad_f16_nb1) = _fv; \
                    } else { \
                        __attribute__((address_space(1))) u16 * _fp = (__attribute__((address_space(1))) u16 *)(pf_em + (u64)_lt * pad_f16_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _fp[_j] = f32_to_fp16(_v[_j]); \
                    } \
                } \
            } \
        } while (0)
        HCQ8T2_ST4_(0u,  acc_s0);
        HCQ8T2_ST4_(16u, acc_s1);
        HCQ8T2_ST4_(32u, acc_s2);
        HCQ8T2_ST4_(48u, acc_s3);
        #undef HCQ8T2_ST4_
    }
    #undef HCQ8T2_LDA_
    #undef HCQ8T2_LDB_
""", attrs=occ8_256))

    # 2D) TT=2 (64 tokens/WG) variant of HC_PRE BF16: same 32 KiB LDS, 2x fewer w_up loads!
    out.append(emit_kernel("k_wmma_hc_pre_bf16_pack_tt2",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
         "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
         "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];
    const bool x_is_f16 = (uni_u32_((u32)(x_nb1 >> 63)) != 0u);
    const u64 x_nb1_eff = x_nb1 & ~(1ULL << 63);
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 lrc = lane & 15u, lh = lane >> 4, wm = wid & 3u, wn = wid >> 2;
    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg = WG_X(), n_tile = wg / m_tiles, m_tile = wg - n_tile * m_tiles;
    const u32 m_base = m_tile * 64u, t_base = n_tile * 64u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 64u) ? 64u : (nt - t_base)) : 0u;
    const u32 br = tid >> 3, g8 = tid & 7u, r0 = br, r1 = br + 32u;
    const u32 row0 = m_base + r0, row1 = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 r_t    = tid >> 4;
    const u32 c4     = tid & 15u;
    const u32 em_c4  = c4 * 4u;
    const u32 em_g   = m_base + em_c4;
    const bool em4_ok = (em_g + 3u < n_embd);
    const u32 em = m_base + wm * 16u + lrc, lt_b = wn * 16u + lh;
    const u32 tok_l0 = t_base + r0, tok_l1 = t_base + r1;
    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) &&
                           ((u64)n_embd * (x_is_f16 ? 2u : 4u) <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);
    const bool d_vec_ok  = em4_ok && ((d_nb1 & 15u) == 0u) && (((u64)dst & 15u) == 0u);
    const bool pb_vec_ok = em4_ok && ((pad_bf16_nb1 & 7u) == 0u) && (((u64)pad_bf16 & 7u) == 0u);
    const bool pf_vec_ok = em4_ok && ((pad_f16_nb1 & 7u) == 0u) && (((u64)pad_f16 & 7u) == 0u);
    (void)em;
    #define HCBFT2_LDB_(D0_, D1_, KB_I_) do { \
        (D0_) = (u32x4){0,0,0,0}; (D1_) = (u32x4){0,0,0,0}; \
        const u64 _kc = (u64)((KB_I_) * 64u + g8 * 8u) * 4u; \
        if (tok_l0 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l0 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D0_) = (u32x4){pack_bf16x2_(_f0[0], _f0[1]), pack_bf16x2_(_f0[2], _f0[3]), pack_bf16x2_(_f1[0], _f1[1]), pack_bf16x2_(_f1[2], _f1[3])}; \
        } \
        if (tok_l1 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l1 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D1_) = (u32x4){pack_bf16x2_(_f0[0], _f0[1]), pack_bf16x2_(_f0[2], _f0[3]), pack_bf16x2_(_f1[0], _f1[1]), pack_bf16x2_(_f1[2], _f1[3])}; \
        } \
    } while (0)
    f32x4 acc_s0 = {0,0,0,0}, acc_s1 = {0,0,0,0}, acc_s2 = {0,0,0,0}, acc_s3 = {0,0,0,0};
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        {
            u32x4 wa0 = (row0 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 wa1 = (row1 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 wb0, wb1; HCBFT2_LDB_(wb0, wb1, 0u);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off0) = wb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off1) = wb1;
        }
        BARRIER();
        f32x8 g0 = {0,0,0,0,0,0,0,0}, g1 = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0}, nb0 = {0,0,0,0}, nb1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                const u64 koff = (u64)((kb + 1u) * 64u + g8 * 8u) * 2u;
                if (row0 < n_embd) na0 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + koff);
                if (row1 < n_embd) na1 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + koff);
                HCBFT2_LDB_(nb0, nb1, kb + 1u);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + cur * 4096u;
            __builtin_amdgcn_s_setprio(1);
            #pragma clang loop unroll(disable)
            for (u32 ks = 0u; ks < 64u; ks += 16u) {
                i16x16 fa  = w8b_lds_load_i16x16_bk64_s_(la_rd, wm * 16u + lrc, ks);
                i16x16 fb0 = w8b_lds_load_i16x16_bk64_s_(lb_rd, wn * 16u + lrc, ks);
                i16x16 fb1 = w8b_lds_load_i16x16_bk64_s_(lb_rd, 32u + wn * 16u + lrc, ks);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb0, fa, g0);
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb1, fa, g1);
            }
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off0) = nb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off1) = nb1;
                BARRIER();
            }
        }
        BARRIER();
        __attribute__((address_space(3))) float * lg = (__attribute__((address_space(3))) float *)la;
        {
            const u32 em_loc = wm * 16u + lrc;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                lg[(lt_b + ii * 2u) * 64u + em_loc] = g0[ii];
                lg[(32u + lt_b + ii * 2u) * 64u + em_loc] = g1[ii];
            }
        }
        BARRIER();
        {
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1_eff;
            const bool m_full_u = (uni_u32_((m_base + 63u < n_embd) ? 1u : 0u) != 0u);
            const bool fast_f32_vec = (uni_u32_((!x_is_f16 && m_full_u && (rem_tok == 64u) && ((x_nb2 & 15u) == 0u) && (((u64)x_hc & 15u) == 0u) && ((x_nb1_eff & 15u) == 0u)) ? 1u : 0u) != 0u);
            const bool fast_f16_vec = (uni_u32_((x_is_f16 && m_full_u && (rem_tok == 64u) && ((x_nb2 & 7u) == 0u) && (((u64)x_hc & 7u) == 0u) && ((x_nb1_eff & 7u) == 0u)) ? 1u : 0u) != 0u);
            if (fast_f32_vec) {
                f32x4 _x0, _x1, _x2, _x3;
                if (use_slc_x) {
                    __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, (u32)(64ULL * x_nb2));
                    const u32 x_step_b = (u32)(16ULL * x_nb2);
                    const u32 xo0 = (u32)((u64)r_t * x_nb2 + (u64)em_g * 4u);
                    _x0 = w12r_ld_dlc_f32x4_(rx, xo0);
                    _x1 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b);
                    _x2 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b * 2u);
                    _x3 = w12r_ld_dlc_f32x4_(rx, xo0 + x_step_b * 3u);
                } else {
                    const u64 x_step_b = 16ULL * x_nb2;
                    w8b_cptr_t xp = x_sb + (u64)r_t * x_nb2 + (u64)em_g * 4u;
                    _x0 = *(const __attribute__((address_space(1))) f32x4 *)xp;
                    _x1 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b);
                    _x2 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b * 2ULL);
                    _x3 = *(const __attribute__((address_space(1))) f32x4 *)(xp + x_step_b * 3ULL);
                }
                #define HCBFT2_AF32P_(LT_, XV_, ACC_) do { \
                    const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + ((LT_) + r_t) * 64u + em_c4); \
                    (ACC_)[0] += (XV_)[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[0])); \
                    (ACC_)[1] += (XV_)[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[1])); \
                    (ACC_)[2] += (XV_)[2] * fast_rcpf_(1.0f + fast_expf_(-_gv[2])); \
                    (ACC_)[3] += (XV_)[3] * fast_rcpf_(1.0f + fast_expf_(-_gv[3])); \
                } while (0)
                HCBFT2_AF32P_(0u,  _x0, acc_s0);
                HCBFT2_AF32P_(16u, _x1, acc_s1);
                HCBFT2_AF32P_(32u, _x2, acc_s2);
                HCBFT2_AF32P_(48u, _x3, acc_s3);
                #undef HCBFT2_AF32P_
            } else if (fast_f16_vec) {
                u32x2 _x0, _x1, _x2, _x3;
                if (use_slc_x) {
                    __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, (u32)(64ULL * x_nb2));
                    const u32 x_step_b = (u32)(16ULL * x_nb2);
                    const u32 xo0 = (u32)((u64)r_t * x_nb2 + (u64)em_g * 2u);
                    _x0 = w12r_ld_dlc_u32x2_(rx, xo0);
                    _x1 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b);
                    _x2 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b * 2u);
                    _x3 = w12r_ld_dlc_u32x2_(rx, xo0 + x_step_b * 3u);
                } else {
                    const u64 x_step_b = 16ULL * x_nb2;
                    w8b_cptr_t xp = x_sb + (u64)r_t * x_nb2 + (u64)em_g * 2u;
                    _x0 = *(const __attribute__((address_space(1))) u32x2 *)xp;
                    _x1 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b);
                    _x2 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b * 2ULL);
                    _x3 = *(const __attribute__((address_space(1))) u32x2 *)(xp + x_step_b * 3ULL);
                }
                #define HCBFT2_AF16P_(LT_, XH_, ACC_) do { \
                    const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + ((LT_) + r_t) * 64u + em_c4); \
                    union { u32 u; f16x2 h2; } _lo, _hi; _lo.u = (XH_)[0]; _hi.u = (XH_)[1]; \
                    (ACC_)[0] += (float)_lo.h2[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[0])); \
                    (ACC_)[1] += (float)_lo.h2[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[1])); \
                    (ACC_)[2] += (float)_hi.h2[0] * fast_rcpf_(1.0f + fast_expf_(-_gv[2])); \
                    (ACC_)[3] += (float)_hi.h2[1] * fast_rcpf_(1.0f + fast_expf_(-_gv[3])); \
                } while (0)
                HCBFT2_AF16P_(0u,  _x0, acc_s0);
                HCBFT2_AF16P_(16u, _x1, acc_s1);
                HCBFT2_AF16P_(32u, _x2, acc_s2);
                HCBFT2_AF16P_(48u, _x3, acc_s3);
                #undef HCBFT2_AF16P_
            } else if (em_g < n_embd) {
                #define HCBFT2_ACC_(LT_OFF_, ACC_) do { \
                    const u32 _lt = (LT_OFF_) + r_t; \
                    if (_lt < rem_tok) { \
                        const f32x4 _gv = *(__attribute__((address_space(3))) const f32x4 *)(lg + _lt * 64u + em_c4); \
                        if (x_is_f16) { \
                            for (u32 _j = 0u; _j < 4u; ++_j) { \
                                if (em_g + _j < n_embd) { \
                                    const u64 _xo = (u64)_lt * x_nb2 + (u64)(em_g + _j) * 2u; \
                                    float _xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + _xo); \
                                    (ACC_)[_j] += _xv * fast_rcpf_(1.0f + fast_expf_(-_gv[_j])); \
                                } \
                            } \
                        } else { \
                            for (u32 _j = 0u; _j < 4u; ++_j) { \
                                if (em_g + _j < n_embd) { \
                                    const u64 _xo = (u64)_lt * x_nb2 + (u64)(em_g + _j) * 4u; \
                                    float _xv = *(const __attribute__((address_space(1))) float *)(x_sb + _xo); \
                                    (ACC_)[_j] += _xv * fast_rcpf_(1.0f + fast_expf_(-_gv[_j])); \
                                } \
                            } \
                        } \
                    } \
                } while (0)
                HCBFT2_ACC_(0u,  acc_s0);
                HCBFT2_ACC_(16u, acc_s1);
                HCBFT2_ACC_(32u, acc_s2);
                HCBFT2_ACC_(48u, acc_s3);
                #undef HCBFT2_ACC_
            }
        }
        if (s + 1u < 4u) BARRIER();
    }
    if (em_g < n_embd) {
        w8b_ptr_t d_em  = dst      ? (dst      + (u64)t_base * d_nb1        + (u64)em_g * 4u) : (w8b_ptr_t)0;
        w8b_ptr_t pb_em = pad_bf16 ? (pad_bf16 + (u64)t_base * pad_bf16_nb1 + (u64)em_g * 2u) : (w8b_ptr_t)0;
        w8b_ptr_t pf_em = pad_f16  ? (pad_f16  + (u64)t_base * pad_f16_nb1  + (u64)em_g * 2u) : (w8b_ptr_t)0;
        #define HCBFT2_ST4_(LT_OFF_, ACC_) do { \
            const u32 _lt = (LT_OFF_) + r_t; \
            if (_lt < rem_tok) { \
                const f32x4 _v = (ACC_) * scale; \
                if (d_em) { \
                    if (d_vec_ok) { \
                        __attribute__((address_space(1))) f32x4 * _dp = (__attribute__((address_space(1))) f32x4 *)(d_em + (u64)_lt * d_nb1); \
                        if (use_nt_d) w12p_hc_st_nt_f32x4_(_v, _dp); \
                        else *_dp = _v; \
                    } else { \
                        __attribute__((address_space(1))) float * _dp = (__attribute__((address_space(1))) float *)(d_em + (u64)_lt * d_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _dp[_j] = _v[_j]; \
                    } \
                } \
                if (pb_em) { \
                    if (pb_vec_ok) { \
                        const u32x2 _bv = (u32x2){pack_bf16x2_(_v[0], _v[1]), pack_bf16x2_(_v[2], _v[3])}; \
                        *(__attribute__((address_space(1))) u32x2 *)(pb_em + (u64)_lt * pad_bf16_nb1) = _bv; \
                    } else { \
                        __attribute__((address_space(1))) u16 * _bp = (__attribute__((address_space(1))) u16 *)(pb_em + (u64)_lt * pad_bf16_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _bp[_j] = f32_to_bf16_u16_(_v[_j]); \
                    } \
                } \
                if (pf_em) { \
                    if (pf_vec_ok) { \
                        const u32x2 _fv = (u32x2){pack_f16x2_(_v[0], _v[1]), pack_f16x2_(_v[2], _v[3])}; \
                        *(__attribute__((address_space(1))) u32x2 *)(pf_em + (u64)_lt * pad_f16_nb1) = _fv; \
                    } else { \
                        __attribute__((address_space(1))) u16 * _fp = (__attribute__((address_space(1))) u16 *)(pf_em + (u64)_lt * pad_f16_nb1); \
                        for (u32 _j = 0u; _j < 4u; ++_j) if (em_g + _j < n_embd) _fp[_j] = f32_to_fp16(_v[_j]); \
                    } \
                } \
            } \
        } while (0)
        HCBFT2_ST4_(0u,  acc_s0);
        HCBFT2_ST4_(16u, acc_s1);
        HCBFT2_ST4_(32u, acc_s2);
        HCBFT2_ST4_(48u, acc_s3);
        #undef HCBFT2_ST4_
    }
    #undef HCBFT2_LDB_
""", attrs=occ8_256))

    # 2E) TT=2 (64 tokens/WG) variant of HC_PRE Q6_K (k=256 = 1 superblock of 210 B/row; supports FP16 x_hc via bit 63 of x_nb1)
    hc_q6_params = [
        "w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
        "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
        "u32 n_embd", "u32 nt", "float scale",
        "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
        "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"]
    hc_q6_aos_lda = (
        "            w8b_cptr_t _bp = w_up + _ra * w_nb1_eff; \\\n"
        "            const u32 _off = (KB_I_) * 64u + g8 * 8u; \\\n"
        "            const u32 _h = _off >> 7, _rem = _off & 127u, _qi = _rem >> 5, _l0 = _rem & 31u; \\\n"
        "            const f16 _dsh = (*(const __attribute__((address_space(1))) hc_q6_f16_u *)(_bp + 208u)) * \\\n"
        "                             (f16)((const __attribute__((address_space(1))) i8 *)(_bp + 192u))[_h * 8u + (_rem >> 4)]; \\\n"
        "            const f16x2 _d2 = {_dsh, _dsh}, _m32 = {(f16)-1056.0f, (f16)-1056.0f}; \\\n"
        "            const u32x2 _qlv = *(const __attribute__((address_space(1))) hc_q6_u32x2_u *)(_bp + _h * 64u + ((_qi & 1u) ? 32u : 0u) + _l0); \\\n"
        "            const u32x2 _qhv = *(const __attribute__((address_space(1))) hc_q6_u32x2_u *)(_bp + 128u + _h * 32u + _l0); \\"
    )
    hc_q6_soa_lda = (
        "            const u64 _rt = _ra >> 4, _rl = _ra & 15ULL; \\\n"
        "            w8b_cptr_t _tb = w_up + _rt * 3360ULL; \\\n"
        "            const u32 _off = (KB_I_) * 64u + g8 * 8u; \\\n"
        "            const u32 _h = _off >> 7, _rem = _off & 127u, _qi = _rem >> 5, _l0 = _rem & 31u; \\\n"
        "            const f16 _dsh = (*(const __attribute__((address_space(1))) hc_q6_f16_u *)(_tb + 3328ULL + _rl * 2ULL)) * \\\n"
        "                             (f16)((const __attribute__((address_space(1))) i8 *)(_tb + 3072ULL + _rl * 16ULL))[_h * 8u + (_rem >> 4)]; \\\n"
        "            const f16x2 _d2 = {_dsh, _dsh}, _m32 = {(f16)-1056.0f, (f16)-1056.0f}; \\\n"
        "            const u32x2 _qlv = *(const __attribute__((address_space(1))) u32x2 *)(_tb + _rl * 128ULL + _h * 64u + ((_qi & 1u) ? 32u : 0u) + _l0); \\\n"
        "            const u32x2 _qhv = *(const __attribute__((address_space(1))) u32x2 *)(_tb + 2048ULL + _rl * 64ULL + _h * 32u + _l0); \\"
    )
    hc_q6_body_aos = r"""
    typedef u32x2 __attribute__((aligned(1))) hc_q6_u32x2_u;
    typedef f16   __attribute__((aligned(1))) hc_q6_f16_u;
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

    const u64 w_nb1_eff = w_nb1 & ~(1ULL << 63);
    const bool x_is_f16 = (uni_u32_((u32)(x_nb1 >> 63)) != 0u);
    const u64 x_nb1_eff = x_nb1 & ~(1ULL << 63);

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 3u;
    const u32 wn   = wid >> 2;

    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg      = WG_X();
    const u32 n_tile  = wg / m_tiles;
    const u32 m_tile  = wg - n_tile * m_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 64u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 64u) ? 64u : (nt - t_base)) : 0u;

    const u32 br     = tid >> 3;
    const u32 g8     = tid & 7u;
    const u32 r0     = br;
    const u32 r1     = br + 32u;
    const u32 row0   = m_base + r0;
    const u32 row1   = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 em     = m_base + wm * 16u + lrc;
    const u32 lt_b   = wn * 16u + lh;
    const u32 tok_l0 = t_base + r0;
    const u32 tok_l1 = t_base + r1;

    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) &&
                           ((u64)n_embd * (x_is_f16 ? 2u : 4u) <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);
    const bool use_nt_p  = ((u64)n_embd * (u64)nt * 8ull > 31457280ull);

    #define HCQ6_PACK4_(Q_, D2_, M32_, OUT_) do { \
        union { u32 u; f16x2 f; } _ua, _ub; \
        _ua.u = __builtin_amdgcn_perm(0x64006400u, (Q_), 0x05010500u); \
        _ub.u = __builtin_amdgcn_perm(0x64006400u, (Q_), 0x05030502u); \
        _ua.f = (_ua.f + (M32_)) * (D2_); \
        _ub.f = (_ub.f + (M32_)) * (D2_); \
        (OUT_) = (u32x2){_ua.u, _ub.u}; \
    } while (0)

    #define HCQ6T2_LDA_(DST_, ROW_ABS_, KB_I_) do { \
        const u64 _ra = (ROW_ABS_); \
        if (_ra >= (u64)n_embd * 4ULL) { (DST_) = (u32x4){0,0,0,0}; } \
        else { \
            w8b_cptr_t _bp = w_up + _ra * w_nb1_eff; \
            const u32 _off = (KB_I_) * 64u + g8 * 8u; \
            const u32 _h = _off >> 7, _rem = _off & 127u, _qi = _rem >> 5, _l0 = _rem & 31u; \
            const f16 _dsh = (*(const __attribute__((address_space(1))) hc_q6_f16_u *)(_bp + 208u)) * \
                             (f16)((const __attribute__((address_space(1))) i8 *)(_bp + 192u))[_h * 8u + (_rem >> 4)]; \
            const f16x2 _d2 = {_dsh, _dsh}, _m32 = {(f16)-1056.0f, (f16)-1056.0f}; \
            const u32x2 _qlv = *(const __attribute__((address_space(1))) hc_q6_u32x2_u *)(_bp + _h * 64u + ((_qi & 1u) ? 32u : 0u) + _l0); \
            const u32x2 _qhv = *(const __attribute__((address_space(1))) hc_q6_u32x2_u *)(_bp + 128u + _h * 32u + _l0); \
            const u32 _ql_sh = (_qi >= 2u) ? 4u : 0u, _qh_sh = _qi * 2u; \
            const u32 _q0 = ((_qlv[0] >> _ql_sh) & 0x0f0f0f0fu) | (((_qhv[0] >> _qh_sh) & 0x03030303u) << 4); \
            const u32 _q1 = ((_qlv[1] >> _ql_sh) & 0x0f0f0f0fu) | (((_qhv[1] >> _qh_sh) & 0x03030303u) << 4); \
            u32x2 _p0, _p1; \
            HCQ6_PACK4_(_q0, _d2, _m32, _p0); \
            HCQ6_PACK4_(_q1, _d2, _m32, _p1); \
            (DST_) = (u32x4){_p0[0], _p0[1], _p1[0], _p1[1]}; \
        } \
    } while (0)

    #define HCQ6T2_LDB_(D0_, D1_, KB_I_) do { \
        (D0_) = (u32x4){0,0,0,0}; (D1_) = (u32x4){0,0,0,0}; \
        const u64 _kc = (u64)((KB_I_) * 64u + g8 * 8u) * 4u; \
        if (tok_l0 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l0 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D0_) = (u32x4){pack_f16x2_(_f0[0], _f0[1]), pack_f16x2_(_f0[2], _f0[3]), pack_f16x2_(_f1[0], _f1[1]), pack_f16x2_(_f1[2], _f1[3])}; \
        } \
        if (tok_l1 < nt) { \
            w8b_cptr_t _bp = lo + (u64)tok_l1 * lo_nb1 + _kc; \
            f32x4 _f0 = *(const __attribute__((address_space(1))) f32x4 *)_bp; \
            f32x4 _f1 = *(const __attribute__((address_space(1))) f32x4 *)(_bp + 16u); \
            (D1_) = (u32x4){pack_f16x2_(_f0[0], _f0[1]), pack_f16x2_(_f0[2], _f0[3]), pack_f16x2_(_f1[0], _f1[1]), pack_f16x2_(_f1[2], _f1[3])}; \
        } \
    } while (0)

    f32x8 sum0 = {0,0,0,0,0,0,0,0};
    f32x8 sum1 = {0,0,0,0,0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        {
            u32x4 wa0 = {0,0,0,0}, wa1 = {0,0,0,0}, wb0, wb1;
            if (row0 < n_embd) HCQ6T2_LDA_(wa0, w_s_base + row0, 0u);
            if (row1 < n_embd) HCQ6T2_LDA_(wa1, w_s_base + row1, 0u);
            HCQ6T2_LDB_(wb0, wb1, 0u);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off0) = wb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off1) = wb1;
        }
        BARRIER();

        f32x8 g0 = {0,0,0,0,0,0,0,0};
        f32x8 g1 = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0}, nb0 = {0,0,0,0}, nb1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                if (row0 < n_embd) HCQ6T2_LDA_(na0, w_s_base + row0, kb + 1u);
                if (row1 < n_embd) HCQ6T2_LDA_(na1, w_s_base + row1, kb + 1u);
                HCQ6T2_LDB_(nb0, nb1, kb + 1u);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + cur * 4096u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 ks = 0u; ks < 64u; ks += 16u) {
                f16x16 fa  = lds_load_f16x16_bk64_s_(la_rd, wm * 16u + lrc, ks);
                f16x16 fb0 = lds_load_f16x16_bk64_s_(lb_rd, wn * 16u + lrc, ks);
                f16x16 fb1 = lds_load_f16x16_bk64_s_(lb_rd, 32u + wn * 16u + lrc, ks);
                g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, g0);
                g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, g1);
            }
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off0) = nb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + cur * 4096u + s_off1) = nb1;
                BARRIER();
            }
        }

        if (em < n_embd) {
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1_eff;
            __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, use_slc_x ? (u32)((u64)rem_tok * x_nb2) : 0u);
            if (x_is_f16) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt0 = lt_b + ii * 2u, lt1 = lt0 + 32u;
                    if (lt0 < rem_tok) {
                        const u64 xoff = (u64)lt0 * x_nb2 + (u64)em * 2u;
                        float xv;
                        if (use_slc_x) {
                            union { u16 u; f16 h; } _xh;
                            _xh.u = w11_ld_slc_b16_(rx, (u32)xoff);
                            xv = (float)_xh.h;
                        } else {
                            xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + xoff);
                        }
                        sum0[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g0[ii]));
                    }
                    if (lt1 < rem_tok) {
                        const u64 xoff = (u64)lt1 * x_nb2 + (u64)em * 2u;
                        float xv;
                        if (use_slc_x) {
                            union { u16 u; f16 h; } _xh;
                            _xh.u = w11_ld_slc_b16_(rx, (u32)xoff);
                            xv = (float)_xh.h;
                        } else {
                            xv = (float)*(const __attribute__((address_space(1))) f16 *)(x_sb + xoff);
                        }
                        sum1[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g1[ii]));
                    }
                }
            } else {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 lt0 = lt_b + ii * 2u, lt1 = lt0 + 32u;
                    if (lt0 < rem_tok) {
                        const u64 xoff = (u64)lt0 * x_nb2 + (u64)em * 4u;
                        float xv = use_slc_x ? w11_ld_slc_f32_(rx, (u32)xoff)
                                             : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                        sum0[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g0[ii]));
                    }
                    if (lt1 < rem_tok) {
                        const u64 xoff = (u64)lt1 * x_nb2 + (u64)em * 4u;
                        float xv = use_slc_x ? w11_ld_slc_f32_(rx, (u32)xoff)
                                             : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                        sum1[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g1[ii]));
                    }
                }
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    if (em < n_embd) {
        w8b_ptr_t d_em  = dst      ? (dst      + (u64)t_base * d_nb1        + (u64)em * 4u) : (w8b_ptr_t)0;
        w8b_ptr_t pb_em = pad_bf16 ? (pad_bf16 + (u64)t_base * pad_bf16_nb1 + (u64)em * 2u) : (w8b_ptr_t)0;
        w8b_ptr_t pf_em = pad_f16  ? (pad_f16  + (u64)t_base * pad_f16_nb1  + (u64)em * 2u) : (w8b_ptr_t)0;
        #define HCQ6T2_ST_(SUM_, BASE_) do { \
            _Pragma("unroll") \
            for (u32 ii = 0u; ii < 8u; ++ii) { \
                const u32 lt = (BASE_) + lt_b + ii * 2u; \
                if (lt < rem_tok) { \
                    float v = (SUM_)[ii] * scale; \
                    if (d_em) { \
                        __attribute__((address_space(1))) float * dp = (__attribute__((address_space(1))) float *)(d_em + (u64)lt * d_nb1); \
                        if (use_nt_d) __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(dp), "v"(v) : "memory"); \
                        else *dp = v; \
                    } \
                    if (pb_em) { \
                        u16 bv_ = f32_to_bf16_u16_(v); \
                        __attribute__((address_space(1))) u16 * bp_ = (__attribute__((address_space(1))) u16 *)(pb_em + (u64)lt * pad_bf16_nb1); \
                        if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(bp_), "v"((u32)bv_) : "memory"); \
                        else *bp_ = bv_; \
                    } \
                    if (pf_em) { \
                        u16 fv_ = f32_to_fp16(v); \
                        __attribute__((address_space(1))) u16 * fp_ = (__attribute__((address_space(1))) u16 *)(pf_em + (u64)lt * pad_f16_nb1); \
                        if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(fp_), "v"((u32)fv_) : "memory"); \
                        else *fp_ = fv_; \
                    } \
                } \
            } \
        } while (0)
        HCQ6T2_ST_(sum0, 0u);
        HCQ6T2_ST_(sum1, 32u);
        #undef HCQ6T2_ST_
    }
    #undef HCQ6_PACK4_
    #undef HCQ6T2_LDA_
    #undef HCQ6T2_LDB_
"""
    assert hc_q6_aos_lda in hc_q6_body_aos
    out.append(emit_kernel("k_wmma_hc_pre_q6_k_pack_tt2", hc_q6_params, hc_q6_body_aos, attrs=occ8_256))
    out.append(emit_kernel("k_wmma_hc_pre_q6_k_soa_pack_tt2", hc_q6_params,
                           hc_q6_body_aos.replace(hc_q6_aos_lda, hc_q6_soa_lda, 1), attrs=occ8_256))

    # k_wmma_64_sk_q8_0 and k_wmma_64x128_db_hc_down_q8_0 removed (unused)

    # 5) Flagship GDN beta_alpha M=2..8 Q8_0 Split-K
    ba_m_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_cptr_t dt_bias", "w8b_cptr_t a_log",
        "w8b_ptr_t beta_dst", "w8b_ptr_t gate_dst",
        "u32 n_half", "u32 m", "u32 k", "u32 b_n", "u32 c_n", "u32 beta_first",
        "u64 a_nb1", "u64 b_nb1", "u64 beta_nb1", "u64 gate_nb1"
    ]
    out.append(emit_kernel("k_mm_gdn_beta_alpha_q8_0_m4_slc", ba_m_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[16];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_half * 2u) return;
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    const __attribute__((address_space(1))) float * bp0 = (const __attribute__((address_space(1))) float *)(b + (u64)(m_off + 0u < m ? (m_off + 0u) : 0u) * b_nb1);
    const __attribute__((address_space(1))) float * bp1 = (const __attribute__((address_space(1))) float *)(b + (u64)(m_off + 1u < m ? (m_off + 1u) : 0u) * b_nb1);
    const __attribute__((address_space(1))) float * bp2 = (const __attribute__((address_space(1))) float *)(b + (u64)(m_off + 2u < m ? (m_off + 2u) : 0u) * b_nb1);
    const __attribute__((address_space(1))) float * bp3 = (const __attribute__((address_space(1))) float *)(b + (u64)(m_off + 3u < m ? (m_off + 3u) : 0u) * b_nb1);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    __amdgpu_buffer_rsrc_t r_a = w12r_buf_rsrc_(a + (u64)row * a_nb1, nblocks * 34u);
    #pragma clang loop unroll(disable)
    for (u32 s = wid; s < nsteps; s += 4u) {
        const u32 b_c = s * 16u + bi_l;
        const u32 off = b_c * 34u;
        const float df = fp16_to_f32(w7_ld_slc_b16_(r_a, off));
        const float n128 = -128.0f * df;
        const u32x4 q_c = w7_ld_slc_b128_(r_a, off + q_add);
        const u32 kb_ = b_c * 32u + g2 * 16u;
        #pragma unroll
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            u32 u_ = q_c[w_] ^ 0x80808080u;
            float f0_ = (float)(u_ & 0xffu) * df + n128;
            float f1_ = (float)((u_ >> 8) & 0xffu) * df + n128;
            float f2_ = (float)((u_ >> 16) & 0xffu) * df + n128;
            float f3_ = (float)(u_ >> 24) * df + n128;
            { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp0 + kb_ + w_ * 4u); acc0 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
            { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp1 + kb_ + w_ * 4u); acc1 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
            { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp2 + kb_ + w_ * 4u); acc2 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
            { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp3 + kb_ + w_ * 4u); acc3 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
        }
    }
    if (wid == 0u) {
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {
            const u32 off = b_c * 34u;
            const float df = fp16_to_f32(w7_ld_slc_b16_(r_a, off));
            const float n128 = -128.0f * df;
            const u32x4 q_c = w7_ld_slc_b128_(r_a, off + q_add);
            const u32 kb_ = b_c * 32u + g2 * 16u;
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_ = (float)(u_ & 0xffu) * df + n128;
                float f1_ = (float)((u_ >> 8) & 0xffu) * df + n128;
                float f2_ = (float)((u_ >> 16) & 0xffu) * df + n128;
                float f3_ = (float)(u_ >> 24) * df + n128;
                { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp0 + kb_ + w_ * 4u); acc0 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
                { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp1 + kb_ + w_ * 4u); acc1 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
                { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp2 + kb_ + w_ * 4u); acc2 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
                { f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp3 + kb_ + w_ * 4u); acc3 += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }
            }
        }
    }
    acc0 = w12_23_warp_sum_dpp_(acc0);
    acc1 = w12_23_warp_sum_dpp_(acc1);
    acc2 = w12_23_warp_sum_dpp_(acc2);
    acc3 = w12_23_warp_sum_dpp_(acc3);
    if (lane == 0u) {
        lds_r[wid * 4u + 0u] = acc0;
        lds_r[wid * 4u + 1u] = acc1;
        lds_r[wid * 4u + 2u] = acc2;
        lds_r[wid * 4u + 3u] = acc3;
    }
    BARRIER();
    if (LID_X() < 4u && (m_off + LID_X()) < m) {
        const u32 lt = LID_X();
        const u32 t  = m_off + lt;
        const float val = (lds_r[lt] + lds_r[4u + lt]) + (lds_r[8u + lt] + lds_r[12u + lt]);
        const bool is_beta = beta_first ? (row < n_half) : (row >= n_half);
        const u32 h = (row < n_half) ? row : (row - n_half);
        if (is_beta) {
            *(__attribute__((address_space(1))) float *)(beta_dst + (u64)t * beta_nb1 + (u64)h * 4u) = fast_rcpf_(1.0f + fast_expf_(-val));
        } else {
            const float dt = ((const __attribute__((address_space(1))) float *)dt_bias)[h % b_n];
            const float al = ((const __attribute__((address_space(1))) float *)a_log)[h % c_n];
            *(__attribute__((address_space(1))) float *)(gate_dst + (u64)t * gate_nb1 + (u64)h * 4u) = softplusf_(val + dt) * al;
        }
    }
""", attrs=occ16_128))

    # 6) Consolidated HC-POST / SHEXP / HC-DOWN Dispatcher: k_hc_post_op
    #    Single shared 32 KiB LDS buffer (lds_raw[32768]) -> 2 WGs/CU on gfx1151!
    #    Modes:
    #      0  = k_dsv4_hc_post_sig_rms_small_f32 (gx=4, gy=nt, bx=256)
    #      1  = k_dsv4_hc_post_hc4_small_f32     (gx=ceil(n4/32), gy=nt, bx=32)
    #      2  = k_dsv4_hc_post_hc4_f32           (gx=ceil(n4/512), gy=nt, bx=256; kfd_slc)
    #      3  = k_hc_post_sig_rms_pack_f16       (gx=nt, bx=256; aux_dst=b_pad, n_out=k_pad, aux_nb1=pad_nb1)
    #      4  = k_shexp_gate_add_f32             (gx=nt, bx=256; x=gw, h_dst=dst, x_nb1=gx_nb1)
    #      5  = k_shexp_hc_post_rms_f32          (from fa.py; gx=4, bx=256, nt=1; x=gw)
    #      6  = k_shexp_hc_post_sig_rms[_pack_f16] (gx=nt, bx=256; x=gw, aux_dst=b_pad optional, norm_dst optional)
    #      7  = k_hc_post_sig_rms_down_{q8_0,bf16}_nt1 (gx=ceil(n_out/4), bx=256; kfd_slc&1=bf16, aux_dst=scale_dst)
    #      8  = k_hc_post_down_{q8_0,bf16}_slc          (gx=ceil(n_out/4), bx=128; kfd_slc&1=bf16, aux_dst=scale_dst)
    #      9  = k_shexp_hc_post_down_{q8_0,bf16}_slc    (gx=ceil(n_out/4), bx=128; kfd_slc&1=bf16, x=gw, aux_dst=scale_dst)
    #      10 = k_hc_post_sig_rms_down_q8_0_bn16 (gx=ceil(nt/16), bx=256; aux_dst=scale_dst, aux_nb1=s_nb1, silu_nb1=l_nb1)
    #      11 = k_hc_post_sig_rms_down_q8_0_bn32 (gx=ceil(nt/32), bx=256; kfd_slc, aux_dst=scale_dst)
    #      12 = k_hc_post_sig_rms_down_bf16_bn16 (gx=ceil(nt/16), bx=256; aux_dst=scale_dst)
    #      13 = k_hc_post_sig_rms_down_bf16_bn32 (gx=ceil(nt/32), bx=256; kfd_slc, aux_dst=scale_dst)
    hc_post_params = [
        "w12p_cptr_t x", "w12p_cptr_t gx", "w12p_cptr_t shexp", "w12p_cptr_t moe",
        "w12p_cptr_t residual", "w12p_cptr_t post_in", "w12p_cptr_t rms_w", "w12p_cptr_t w_down",
        "w12p_ptr_t h_dst", "w12p_ptr_t norm_dst", "w12p_ptr_t aux_dst", "w12p_ptr_t silu_dst",
        "u32 mode", "u32 n_embd", "u32 nt", "u32 n_out", "u32 silu_n", "u32 kfd_slc",
        "float p_sc", "float p_bias", "float eps", "float d_sc", "float d_bias",
        "u64 x_nb1", "u64 sh_nb1", "u64 mo_nb1",
        "u64 r_nb1", "u64 r_nb2", "u64 p_nb0", "u64 p_nb1",
        "u64 d_nb1", "u64 d_nb2", "u64 w_nb1", "u64 n_nb1", "u64 n_nb2",
        "u64 wd_nb1", "u64 aux_nb1", "u64 silu_nb1"
    ]
    hc_post_body = f"""
    __attribute__((address_space(3), aligned(16))) static u8 lds_raw[32768];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;

    if (mode == 0u) {{
        // k_dsv4_hc_post_sig_rms_small_f32
        __attribute__((address_space(3))) float * lds_sq = (__attribute__((address_space(3))) float *)lds_raw;
        const u32 idst = WG_X();
        const u32 it   = WG_Y();
        if (it >= nt) return;
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const float inv_n = fast_rcpf_((float)n_embd);
        const bool use_nt = ((u64)n_embd * (u64)nt >= 1572864ull);
        const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
        const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)idst * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)idst * w_nb1);
        __attribute__((address_space(1))) f32x4 * h4  = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)idst * d_nb1);
        __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)idst * n_nb1);
        float raw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)it * p_nb1 + (u64)idst * p_nb0);
        float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
        __amdgpu_buffer_rsrc_t r_r4 = w12p_hc_buf_rsrc_((w12p_cptr_t)r4, use_nt ? (n4 * 16u) : 0u);
        #define HC0_LD_(IDX_) (use_nt ? w12p_hc_ld_slc_f32x4_(r_r4, (IDX_) * 16u) : r4[(IDX_)])
        #define HC0_ST_(V_, P_) do {{ if (use_nt) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); }} while (0)
        if (n4 == 512u) {{
            f32x4 xa = x4[tid], xb = x4[tid2];
            f32x4 ra = HC0_LD_(tid), rb = HC0_LD_(tid2);
            f32x4 wa = w4[tid], wb = w4[tid2];
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            HC0_ST_(ca, h4 + tid); HC0_ST_(cb, h4 + tid2);
            float sq = (ca[0]*ca[0] + ca[1]*ca[1]) + (ca[2]*ca[2] + ca[3]*ca[3])
                     + (cb[0]*cb[0] + cb[1]*cb[1]) + (cb[2]*cb[2] + cb[3]*cb[3]);
            float ws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[wid] = ws;
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            HC0_ST_(ca * (wa * inv), nd4 + tid);
            HC0_ST_(cb * (wb * inv), nd4 + tid2);
        }} else {{
            const bool ok1 = tid < n4, ok2 = tid2 < n4;
            f32x4 xa = ok1 ? x4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 xb = ok2 ? x4[tid2] : (f32x4){{0,0,0,0}};
            f32x4 ra = ok1 ? HC0_LD_(tid)  : (f32x4){{0,0,0,0}};
            f32x4 rb = ok2 ? HC0_LD_(tid2) : (f32x4){{0,0,0,0}};
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){{0,0,0,0}};
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) {{ HC0_ST_(ca, h4 + tid);  sq += (ca[0]*ca[0]+ca[1]*ca[1]) + (ca[2]*ca[2]+ca[3]*ca[3]); }}
            if (ok2) {{ HC0_ST_(cb, h4 + tid2); sq += (cb[0]*cb[0]+cb[1]*cb[1]) + (cb[2]*cb[2]+cb[3]*cb[3]); }}
            float ws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[wid] = ws;
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            if (ok1) HC0_ST_(ca * (wa * inv), nd4 + tid);
            if (ok2) HC0_ST_(cb * (wb * inv), nd4 + tid2);
        }}
        #undef HC0_LD_
        #undef HC0_ST_
        return;
    }}

    if (mode == 1u) {{
        // k_dsv4_hc_post_hc4_small_f32 (bx=32)
        const u32 n4 = n_embd >> 2;
        const u32 i0 = WG_X() * 32u + tid;
        const u32 it = WG_Y();
        if (i0 >= n4 || it >= nt) return;
        w12p_cptr_t pt = post_in + (u64)it * p_nb1;
        float p0 = *(const __attribute__((address_space(1))) float *)(pt + 0u * p_nb0);
        float p1 = *(const __attribute__((address_space(1))) float *)(pt + 1u * p_nb0);
        float p2 = *(const __attribute__((address_space(1))) float *)(pt + 2u * p_nb0);
        float p3 = *(const __attribute__((address_space(1))) float *)(pt + 3u * p_nb0);
        w12p_cptr_t rt = residual + (u64)it * r_nb2;
        w12p_ptr_t  dt = h_dst + (u64)it * d_nb2;
        f32x4 xv = ((const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1))[i0];
        f32x4 r0 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 0u * r_nb1))[i0];
        f32x4 r1 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 1u * r_nb1))[i0];
        f32x4 r2 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 2u * r_nb1))[i0];
        f32x4 r3 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 3u * r_nb1))[i0];
        ((__attribute__((address_space(1))) f32x4 *)(dt + 0u * d_nb1))[i0] = xv * p0 + r0;
        ((__attribute__((address_space(1))) f32x4 *)(dt + 1u * d_nb1))[i0] = xv * p1 + r1;
        ((__attribute__((address_space(1))) f32x4 *)(dt + 2u * d_nb1))[i0] = xv * p2 + r2;
        ((__attribute__((address_space(1))) f32x4 *)(dt + 3u * d_nb1))[i0] = xv * p3 + r3;
        return;
    }}

    if (mode == 2u) {{
        // k_dsv4_hc_post_hc4_f32 (bx=256, kfd_slc)
        const u32 n4  = n_embd >> 2;
        const u32 i0a = WG_X() * 512u + tid;
        const u32 i0b = i0a + 256u;
        const u32 it  = WG_Y();
        if (it >= nt || i0a >= n4) return;
        w12p_cptr_t pt = post_in + (u64)it * p_nb1;
        float p0 = *(const __attribute__((address_space(1))) float *)(pt + 0u * p_nb0);
        float p1 = *(const __attribute__((address_space(1))) float *)(pt + 1u * p_nb0);
        float p2 = *(const __attribute__((address_space(1))) float *)(pt + 2u * p_nb0);
        float p3 = *(const __attribute__((address_space(1))) float *)(pt + 3u * p_nb0);
        const __attribute__((address_space(1))) f32x4 * xp  = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
        w12p_cptr_t rt = residual + (u64)it * r_nb2;
        w12p_ptr_t  dt = h_dst + (u64)it * d_nb2;
        const __attribute__((address_space(1))) f32x4 * r0p = (const __attribute__((address_space(1))) f32x4 *)(rt + 0u * r_nb1);
        const __attribute__((address_space(1))) f32x4 * r1p = (const __attribute__((address_space(1))) f32x4 *)(rt + 1u * r_nb1);
        const __attribute__((address_space(1))) f32x4 * r2p = (const __attribute__((address_space(1))) f32x4 *)(rt + 2u * r_nb1);
        const __attribute__((address_space(1))) f32x4 * r3p = (const __attribute__((address_space(1))) f32x4 *)(rt + 3u * r_nb1);
        __attribute__((address_space(1))) f32x4 * d0p = (__attribute__((address_space(1))) f32x4 *)(dt + 0u * d_nb1);
        __attribute__((address_space(1))) f32x4 * d1p = (__attribute__((address_space(1))) f32x4 *)(dt + 1u * d_nb1);
        __attribute__((address_space(1))) f32x4 * d2p = (__attribute__((address_space(1))) f32x4 *)(dt + 2u * d_nb1);
        __attribute__((address_space(1))) f32x4 * d3p = (__attribute__((address_space(1))) f32x4 *)(dt + 3u * d_nb1);
        const u32 nb_row = kfd_slc ? (n4 * 16u) : 0u;
        __amdgpu_buffer_rsrc_t r_x  = w12p_hc_buf_rsrc_((w12p_cptr_t)xp,  nb_row);
        __amdgpu_buffer_rsrc_t r_r0 = w12p_hc_buf_rsrc_((w12p_cptr_t)r0p, nb_row);
        __amdgpu_buffer_rsrc_t r_r1 = w12p_hc_buf_rsrc_((w12p_cptr_t)r1p, nb_row);
        __amdgpu_buffer_rsrc_t r_r2 = w12p_hc_buf_rsrc_((w12p_cptr_t)r2p, nb_row);
        __amdgpu_buffer_rsrc_t r_r3 = w12p_hc_buf_rsrc_((w12p_cptr_t)r3p, nb_row);
        #define HC_LD4_(R_, P_, IDX_) (kfd_slc ? w12p_hc_ld_slc_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
        #define HC_ST4_(V_, P_) do {{ if (kfd_slc) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); }} while (0)
        if (i0b < n4) {{
            f32x4 xa = HC_LD4_(r_x, xp, i0a), xb = HC_LD4_(r_x, xp, i0b);
            f32x4 r0a = HC_LD4_(r_r0, r0p, i0a), r1a = HC_LD4_(r_r1, r1p, i0a), r2a = HC_LD4_(r_r2, r2p, i0a), r3a = HC_LD4_(r_r3, r3p, i0a);
            f32x4 r0b = HC_LD4_(r_r0, r0p, i0b), r1b = HC_LD4_(r_r1, r1p, i0b), r2b = HC_LD4_(r_r2, r2p, i0b), r3b = HC_LD4_(r_r3, r3p, i0b);
            HC_ST4_(xa * p0 + r0a, d0p + i0a); HC_ST4_(xa * p1 + r1a, d1p + i0a);
            HC_ST4_(xa * p2 + r2a, d2p + i0a); HC_ST4_(xa * p3 + r3a, d3p + i0a);
            HC_ST4_(xb * p0 + r0b, d0p + i0b); HC_ST4_(xb * p1 + r1b, d1p + i0b);
            HC_ST4_(xb * p2 + r2b, d2p + i0b); HC_ST4_(xb * p3 + r3b, d3p + i0b);
        }} else {{
            f32x4 xa = HC_LD4_(r_x, xp, i0a);
            HC_ST4_(xa * p0 + HC_LD4_(r_r0, r0p, i0a), d0p + i0a); HC_ST4_(xa * p1 + HC_LD4_(r_r1, r1p, i0a), d1p + i0a);
            HC_ST4_(xa * p2 + HC_LD4_(r_r2, r2p, i0a), d2p + i0a); HC_ST4_(xa * p3 + HC_LD4_(r_r3, r3p, i0a), d3p + i0a);
        }}
        #undef HC_LD4_
        #undef HC_ST4_
        return;
    }}

    if (mode == 3u) {{
        // k_hc_post_sig_rms_pack_f16 (gx=nt, bx=256)
        __attribute__((address_space(3))) float * lds_sq = (__attribute__((address_space(3))) float *)lds_raw;
        const u32 it = WG_X();
        if (it >= nt) return;
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const bool use_nt = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_embd * (u64)nt >= 1572864ull));
        const float inv_n = fast_rcpf_((float)n_embd);
        const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
        #define HC3_LD_(R_, P_, IDX_) (use_nt ? w12p_hc_ld_slc_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
        #define HC3_ST_(V_, P_) do {{ if (use_nt) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); }} while (0)
        const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
        __amdgpu_buffer_rsrc_t r_x4 = w12p_hc_buf_rsrc_((w12p_cptr_t)x4, nb_row);
        const f32x4 xa = ok1 ? HC3_LD_(r_x4, x4, tid)  : (f32x4){{0,0,0,0}};
        const f32x4 xb = ok2 ? HC3_LD_(r_x4, x4, tid2) : (f32x4){{0,0,0,0}};
        w12p_cptr_t p_row = post_in + (u64)it * p_nb1;
        w12p_ptr_t  pad_row = aux_dst ? (aux_dst + (u64)it * aux_nb1) : (w12p_ptr_t)0;
        const __attribute__((address_space(1))) f32x4 * r4_0 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2);
        __amdgpu_buffer_rsrc_t r_r0 = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_0, nb_row);
        f32x4 ra = ok1 ? HC3_LD_(r_r0, r4_0, tid)  : (f32x4){{0,0,0,0}};
        f32x4 rb = ok2 ? HC3_LD_(r_r0, r4_0, tid2) : (f32x4){{0,0,0,0}};
        float raw = *(const __attribute__((address_space(1))) float *)p_row;

        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {{
            const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){{0,0,0,0}};
            float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) {{ HC3_ST_(ca, h4 + tid);  sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3]; }}
            if (ok2) {{ HC3_ST_(cb, h4 + tid2); sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]; }}
            float ws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[s * 8u + wid] = ws;
            f32x4 ra_n = {{0,0,0,0}}, rb_n = {{0,0,0,0}};
            float raw_n = 0.0f;
            if (s + 1u < 4u) {{
                const __attribute__((address_space(1))) f32x4 * r4_n = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)(s + 1u) * r_nb1);
                __amdgpu_buffer_rsrc_t r_rn = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_n, nb_row);
                if (ok1) ra_n = HC3_LD_(r_rn, r4_n, tid);
                if (ok2) rb_n = HC3_LD_(r_rn, r4_n, tid2);
                raw_n = *(const __attribute__((address_space(1))) float *)(p_row + (u64)(s + 1u) * p_nb0);
            }}
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq + s * 8u);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            f32x4 na = ca * (wa * inv);
            f32x4 nb = cb * (wb * inv);
            if (norm_dst) {{
                __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
                if (ok1) HC3_ST_(na, nd4 + tid);
                if (ok2) HC3_ST_(nb, nd4 + tid2);
            }}
            if (pad_row) {{
                __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
                if (use_nt) {{
                    if (ok1) w12p_hc_st_nt_u32x2_((u32x2){{pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}}, bp + tid);
                    if (ok2) w12p_hc_st_nt_u32x2_((u32x2){{pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}}, bp + tid2);
                }} else {{
                    if (ok1) bp[tid]  = (u32x2){{pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}};
                    if (ok2) bp[tid2] = (u32x2){{pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}};
                }}
            }}
            ra = ra_n; rb = rb_n; raw = raw_n;
        }}
        if (pad_row && n_out > 4u * n_embd) {{
            const u32 k0 = 4u * n_embd + tid * 4u;
            if (k0 < n_out) {{
                __attribute__((address_space(1))) u32x2 * zp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u);
                if (use_nt) w12p_hc_st_nt_u32x2_((u32x2){{0u, 0u}}, zp);
                else *zp = (u32x2){{0u, 0u}};
            }}
        }}
        #undef HC3_LD_
        #undef HC3_ST_
        return;
    }}

    if (mode == 4u) {{
        // k_shexp_gate_add_f32 (gx=nt, bx=256; x=gw, h_dst=dst, x_nb1=gx_nb1)
        __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)lds_raw;
        const u32 it = WG_X();
        if (it >= nt) return;
        const u32 n4 = n_embd >> 2;
        const bool use_nt = ((u64)n_embd * (u64)nt >= 6291456ull);
        const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * x_nb1);
        const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
        const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
        __attribute__((address_space(1))) f32x4 * d4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb1);
        __amdgpu_buffer_rsrc_t r_gx = w12p_hc_buf_rsrc_((w12p_cptr_t)gx4, nb_row);
        __amdgpu_buffer_rsrc_t r_sh = w12p_hc_buf_rsrc_((w12p_cptr_t)sh4, nb_row);
        __amdgpu_buffer_rsrc_t r_mo = w12p_hc_buf_rsrc_((w12p_cptr_t)mo4, nb_row);
        float dacc = 0.0f;
        for (u32 i4 = tid; i4 < n4; i4 += 256u) {{
            f32x4 a = gw4[i4];
            f32x4 b = use_nt ? w12p_hc_ld_slc_f32x4_(r_gx, i4 * 16u) : gx4[i4];
            dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
        }}
        float ws = w12_23_warp_sum_dpp_(dacc);
        if (lane == 0u) lds_dot[wid] = ws;
        BARRIER();
        float dot = w12_23_lds8_sum_(lds_dot);
        float g = fast_rcpf_(1.0f + fast_expf_(-dot));
        for (u32 i4 = tid; i4 < n4; i4 += 256u) {{
            f32x4 mo = use_nt ? w12p_hc_ld_slc_f32x4_(r_mo, i4 * 16u) : mo4[i4];
            f32x4 sh = use_nt ? w12p_hc_ld_slc_f32x4_(r_sh, i4 * 16u) : sh4[i4];
            f32x4 ov = mo + sh * g;
            if (use_nt) w12p_hc_st_nt_f32x4_(ov, d4 + i4);
            else d4[i4] = ov;
        }}
        return;
    }}

    if (mode == 5u) {{
        // k_shexp_hc_post_rms_f32 (absorbed from fa.py; gx=4, bx=256, nt=1; x=gw)
        __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
        __attribute__((address_space(3))) float * lds_sq  = (__attribute__((address_space(3))) float *)(lds_raw + 32u);
        const u32 idst = WG_X();
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)gx;
        const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)shexp;
        const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)moe;
        const __attribute__((address_space(1))) f32x4 * r4  = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)idst * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4  = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)idst * w_nb1);
        f32x4 gwa = ok1 ? gw4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 gxa = ok1 ? gx4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 gwb = ok2 ? gw4[tid2] : (f32x4){{0,0,0,0}};
        f32x4 gxb = ok2 ? gx4[tid2] : (f32x4){{0,0,0,0}};
        float dacc = gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3]
                   + gwb[0]*gxb[0] + gwb[1]*gxb[1] + gwb[2]*gxb[2] + gwb[3]*gxb[3];
        float dws = w12_23_warp_sum_dpp_(dacc);
        if (lane == 0u) lds_dot[wid] = dws;
        f32x4 sha = ok1 ? sh4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 moa = ok1 ? mo4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 ra  = ok1 ? r4[tid]   : (f32x4){{0,0,0,0}};
        f32x4 wa  = ok1 ? w4[tid]   : (f32x4){{0,0,0,0}};
        f32x4 shb = ok2 ? sh4[tid2] : (f32x4){{0,0,0,0}};
        f32x4 mob = ok2 ? mo4[tid2] : (f32x4){{0,0,0,0}};
        f32x4 rb  = ok2 ? r4[tid2]  : (f32x4){{0,0,0,0}};
        f32x4 wb  = ok2 ? w4[tid2]  : (f32x4){{0,0,0,0}};
        float praw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)idst * p_nb0);
        const float inv_n = fast_rcpf_((float)n_embd);
        BARRIER();
        float dot = w12_23_lds8_sum_(lds_dot);
        float g  = fast_rcpf_(1.0f + fast_expf_(-dot));
        float pv = fast_rcpf_(1.0f + fast_expf_(-praw)) * p_sc + p_bias;
        __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)idst * d_nb1);
        f32x4 ca = (moa + sha * g) * pv + ra;
        f32x4 cb = (mob + shb * g) * pv + rb;
        float sq = 0.0f;
        if (ok1) {{ h4[tid]  = ca; sq += (ca[0]*ca[0] + ca[1]*ca[1]) + (ca[2]*ca[2] + ca[3]*ca[3]); }}
        if (ok2) {{ h4[tid2] = cb; sq += (cb[0]*cb[0] + cb[1]*cb[1]) + (cb[2]*cb[2] + cb[3]*cb[3]); }}
        float sws = w12_23_warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[wid] = sws;
        BARRIER();
        float tot = w12_23_lds8_sum_(lds_sq);
        float inv = fast_rsqrtf_(tot * inv_n + eps);
        __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)idst * n_nb1);
        if (ok1) nd4[tid]  = ca * (wa * inv);
        if (ok2) nd4[tid2] = cb * (wb * inv);
        return;
    }}

    if (mode == 6u) {{
        // k_shexp_hc_post_sig_rms[_pack_f16] (gx=nt, bx=256; x=gw, aux_dst=b_pad optional)
        __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
        __attribute__((address_space(3))) float * lds_sq  = (__attribute__((address_space(3))) float *)(lds_raw + 32u);
        const u32 it = WG_X();
        if (it >= nt) return;
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const bool use_nt = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_embd * (u64)nt >= 1572864ull));
        const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
        #define HC6_LD_(R_, P_, IDX_) (use_nt ? w12p_hc_ld_slc_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
        #define HC6_ST_(V_, P_) do {{ if (use_nt) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); }} while (0)
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * x_nb1);
        const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
        const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
        __amdgpu_buffer_rsrc_t r_gx = w12p_hc_buf_rsrc_((w12p_cptr_t)gx4, nb_row);
        __amdgpu_buffer_rsrc_t r_sh = w12p_hc_buf_rsrc_((w12p_cptr_t)sh4, nb_row);
        __amdgpu_buffer_rsrc_t r_mo = w12p_hc_buf_rsrc_((w12p_cptr_t)mo4, nb_row);
        f32x4 gwa = ok1 ? gw4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 gxa = ok1 ? HC6_LD_(r_gx, gx4, tid)  : (f32x4){{0,0,0,0}};
        f32x4 gwb = ok2 ? gw4[tid2] : (f32x4){{0,0,0,0}};
        f32x4 gxb = ok2 ? HC6_LD_(r_gx, gx4, tid2) : (f32x4){{0,0,0,0}};
        float dacc = gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3]
                   + gwb[0]*gxb[0] + gwb[1]*gxb[1] + gwb[2]*gxb[2] + gwb[3]*gxb[3];
        float dws = w12_23_warp_sum_dpp_(dacc);
        if (lane == 0u) lds_dot[wid] = dws;
        f32x4 sha = ok1 ? HC6_LD_(r_sh, sh4, tid)  : (f32x4){{0,0,0,0}};
        f32x4 moa = ok1 ? HC6_LD_(r_mo, mo4, tid)  : (f32x4){{0,0,0,0}};
        f32x4 shb = ok2 ? HC6_LD_(r_sh, sh4, tid2) : (f32x4){{0,0,0,0}};
        f32x4 mob = ok2 ? HC6_LD_(r_mo, mo4, tid2) : (f32x4){{0,0,0,0}};
        w12p_cptr_t p_row   = post_in + (u64)it * p_nb1;
        w12p_ptr_t  pad_row = aux_dst ? (aux_dst + (u64)it * aux_nb1) : (w12p_ptr_t)0;
        const __attribute__((address_space(1))) f32x4 * r4_0 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2);
        __amdgpu_buffer_rsrc_t r_r0 = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_0, nb_row);
        f32x4 ra = ok1 ? HC6_LD_(r_r0, r4_0, tid)  : (f32x4){{0,0,0,0}};
        f32x4 rb = ok2 ? HC6_LD_(r_r0, r4_0, tid2) : (f32x4){{0,0,0,0}};
        float raw = *(const __attribute__((address_space(1))) float *)p_row;
        BARRIER();
        const float inv_n = fast_rcpf_((float)n_embd);
        float dot = w12_23_lds8_sum_(lds_dot);
        float g = fast_rcpf_(1.0f + fast_expf_(-dot));
        const f32x4 xa = moa + sha * g;
        const f32x4 xb = mob + shb * g;

        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {{
            const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){{0,0,0,0}};
            float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) {{ HC6_ST_(ca, h4 + tid);  sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3]; }}
            if (ok2) {{ HC6_ST_(cb, h4 + tid2); sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]; }}
            float sws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[s * 8u + wid] = sws;
            f32x4 ra_n = {{0,0,0,0}}, rb_n = {{0,0,0,0}};
            float raw_n = 0.0f;
            if (s + 1u < 4u) {{
                const __attribute__((address_space(1))) f32x4 * r4_n = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)(s + 1u) * r_nb1);
                __amdgpu_buffer_rsrc_t r_rn = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_n, nb_row);
                if (ok1) ra_n = HC6_LD_(r_rn, r4_n, tid);
                if (ok2) rb_n = HC6_LD_(r_rn, r4_n, tid2);
                raw_n = *(const __attribute__((address_space(1))) float *)(p_row + (u64)(s + 1u) * p_nb0);
            }}
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq + s * 8u);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            f32x4 na = ca * (wa * inv);
            f32x4 nb = cb * (wb * inv);
            if (norm_dst) {{
                __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
                if (ok1) HC6_ST_(na, nd4 + tid);
                if (ok2) HC6_ST_(nb, nd4 + tid2);
            }}
            if (pad_row) {{
                __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
                if (use_nt) {{
                    if (ok1) w12p_hc_st_nt_u32x2_((u32x2){{pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}}, bp + tid);
                    if (ok2) w12p_hc_st_nt_u32x2_((u32x2){{pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}}, bp + tid2);
                }} else {{
                    if (ok1) bp[tid]  = (u32x2){{pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}};
                    if (ok2) bp[tid2] = (u32x2){{pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}};
                }}
            }}
            ra = ra_n; rb = rb_n; raw = raw_n;
        }}
        if (pad_row && n_out > 4u * n_embd) {{
            const u32 k0 = 4u * n_embd + tid * 4u;
            if (k0 < n_out) {{
                __attribute__((address_space(1))) u32x2 * zp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u);
                if (use_nt) w12p_hc_st_nt_u32x2_((u32x2){{0u, 0u}}, zp);
                else *zp = (u32x2){{0u, 0u}};
            }}
        }}
        #undef HC6_LD_
        #undef HC6_ST_
        return;
    }}

    if (mode == 7u) {{
        // k_hc_post_sig_rms_down_{{q8_0,bf16}}_nt1 (gx=ceil(n_out/4), bx=256; kfd_slc&1=bf16)
        __attribute__((address_space(3))) float * lds_norm = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
        __attribute__((address_space(3))) float * lds_sq   = (__attribute__((address_space(3))) float *)(lds_raw + 9216u);
        const u32 wg   = WG_X();
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const bool is_bf16 = (kfd_slc & 1u) != 0u;
        const float inv_n = 1.0f / (float)n_embd;
        const u32 nblk_s = n_embd >> 5;
        const u32 n8     = n_embd >> 3;
        const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const f32x4 xa = ok1 ? x4[tid]  : (f32x4){{0,0,0,0}};
        const f32x4 xb = ok2 ? x4[tid2] : (f32x4){{0,0,0,0}};
        const u32 r_loc = wid >> 1;
        const u32 sk    = wid & 1u;
        const u32 row   = wg * 4u + r_loc;
        const bool row_ok = (row < n_out);
        w12p_cptr_t arow = row_ok ? (w_down + (u64)row * wd_nb1) : w_down;
        __amdgpu_buffer_rsrc_t r_a = w12p_hc_buf_rsrc_(arow, is_bf16 ? (n_embd * 8u) : (u32)((u64)nblk_s * 4u * 34u));
        const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
        const u32 nsteps_s = nblk_s >> 4;
        const u32 blk1 = tid >> 3, off1 = (tid & 7u) * 4u;
        const u32 blk2 = tid2 >> 3, off2 = (tid2 & 7u) * 4u;
        const bool write_h = (wg == 0u);
        float acc = 0.0f;

        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {{
            const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)s * r_nb1);
            const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
            f32x4 ra = ok1 ? r4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 rb = ok2 ? r4[tid2] : (f32x4){{0,0,0,0}};
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){{0,0,0,0}};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){{0,0,0,0}};
            float raw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)s * p_nb0);
            float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) sq += (ca[0]*ca[0]+ca[1]*ca[1]) + (ca[2]*ca[2]+ca[3]*ca[3]);
            if (ok2) sq += (cb[0]*cb[0]+cb[1]*cb[1]) + (cb[2]*cb[2]+cb[3]*cb[3]);
            if (write_h) {{
                __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)s * d_nb1);
                if (ok1) h4[tid]  = ca;
                if (ok2) h4[tid2] = cb;
            }}
            float ws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[wid] = ws;
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            if (is_bf16) {{
                if (ok1) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + tid * 4u)  = ca * (wa * inv);
                if (ok2) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + tid2 * 4u) = cb * (wb * inv);
            }} else {{
                if (ok1) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + blk1 * 36u + off1) = ca * (wa * inv);
                if (ok2) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + blk2 * 36u + off2) = cb * (wb * inv);
            }}
            BARRIER();

            if (row_ok) {{
                if (is_bf16) {{
                    const __attribute__((address_space(3))) f32x4 * ln4 = (const __attribute__((address_space(3))) f32x4 *)lds_norm;
                    const u32 s_off = s * n8 * 16u;
                    #pragma clang loop unroll(disable)
                    for (u32 i8 = lane + sk * 32u; i8 < n8; i8 += 64u) {{
                        const u32x4 wv = w12p_hc_ld_slc_b128_(r_a, s_off + i8 * 16u);
                        const f32x4 b0 = ln4[i8 * 2u + 0u];
                        const f32x4 b1 = ln4[i8 * 2u + 1u];
                        acc += (u32_as_f32_(wv[0] << 16) * b0[0] + u32_as_f32_(wv[0] & 0xffff0000u) * b0[1])
                             + (u32_as_f32_(wv[1] << 16) * b0[2] + u32_as_f32_(wv[1] & 0xffff0000u) * b0[3])
                             + (u32_as_f32_(wv[2] << 16) * b1[0] + u32_as_f32_(wv[2] & 0xffff0000u) * b1[1])
                             + (u32_as_f32_(wv[3] << 16) * b1[2] + u32_as_f32_(wv[3] & 0xffff0000u) * b1[3]);
                    }}
                }} else {{
                    const u32 s_blk_base = s * nblk_s;
                    u32 st = sk;
                    if (st < nsteps_s) {{
                        u32 bc = st * 16u + bi_l;
                        u32 off_c = (s_blk_base + bc) * 34u;
                        u16 d_c = w12p_hc_ld_slc_b16_(r_a, off_c);
                        u32x4 q_c = w12p_hc_ld_slc_b128_(r_a, off_c + q_add);
                        #pragma clang loop unroll(disable)
                        for (st += 2u; st < nsteps_s; st += 2u) {{
                            u32 bn = st * 16u + bi_l;
                            u32 off_n = (s_blk_base + bn) * 34u;
                            u16 d_n = w12p_hc_ld_slc_b16_(r_a, off_n);
                            u32x4 q_n = w12p_hc_ld_slc_b128_(r_a, off_n + q_add);
                            acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
                            bc = bn; d_c = d_n; q_c = q_n;
                        }}
                        acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
                    }}
                    if (sk == 0u) {{
                        for (u32 bc = (nsteps_s << 4) + bi_l; bc < nblk_s; bc += 16u) {{
                            u32 off_c = (s_blk_base + bc) * 34u;
                            u16 d_c = w12p_hc_ld_slc_b16_(r_a, off_c);
                            u32x4 q_c = w12p_hc_ld_slc_b128_(r_a, off_c + q_add);
                            acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
                        }}
                    }}
                }}
            }}
            if (s + 1u < 4u) BARRIER();
        }}
        float wacc = w12_23_warp_sum_dpp_(acc);
        if (lane == 0u) lds_sq[wid] = wacc;
        BARRIER();
        if (lane == 0u && sk == 0u && row_ok) {{
            float val = (lds_sq[wid] + lds_sq[wid + 1u]) * d_sc + d_bias;
            ((__attribute__((address_space(1))) float *)aux_dst)[row] = val;
            if (silu_dst && row < silu_n) {{
                ((__attribute__((address_space(1))) float *)silu_dst)[row] = val / (1.0f + fast_expf_(-val));
            }}
        }}
        return;
    }}

    if (mode == 8u || mode == 9u) {{
        // mode 8 = k_hc_post_down_q8_0_slc, mode 9 = k_shexp_hc_post_down_q8_0_slc (bx=128)
        __attribute__((address_space(3))) float * lds_norm = (__attribute__((address_space(3))) float *)lds_raw;
        const u32 wid_u = uni_u32_(wid);
        const u32 wg    = uni_u32_(WG_X());
        const u32 rbase = wg * 4u;
        if (rbase >= n_out) return;
        const u32 n4 = n_embd >> 2;
        float g_sh = 0.0f;
        if (mode == 9u) {{
            const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
            const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)gx;
            float dacc = 0.0f;
            for (u32 i4 = tid; i4 < n4; i4 += 128u) {{
                f32x4 a = gw4[i4], b = gx4[i4];
                dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
            }}
            float dws = w12_23_warp_sum_dpp_(dacc);
            if (lane == 0u) lds_norm[wid_u] = dws;
            BARRIER();
            g_sh = fast_rcpf_(1.0f + fast_expf_(-(lds_norm[0] + lds_norm[1] + lds_norm[2] + lds_norm[3])));
            BARRIER();
        }}
        const __attribute__((address_space(1))) f32x4 * x4  = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)shexp;
        const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)moe;
        const __attribute__((address_space(1))) f32x4 * r4  = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)wid_u * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4  = (const __attribute__((address_space(1))) f32x4 *)(rms_w    + (u64)wid_u * w_nb1);
        __attribute__((address_space(1))) f32x4 * h4  = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)wid_u * d_nb1);
        __attribute__((address_space(1))) f32x4 * nd4 = norm_dst ? (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)wid_u * n_nb1) : (__attribute__((address_space(1))) f32x4 *)0;
        __attribute__((address_space(3))) f32x4 * lds_s4 = (__attribute__((address_space(3))) f32x4 *)(lds_norm + wid_u * 2048u);
        const float praw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)wid_u * p_nb0);
        const float pv   = fast_rcpf_(1.0f + fast_expf_(-praw)) * p_sc + p_bias;

        float sq = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 i4 = lane; i4 < n4; i4 += 32u) {{
            f32x4 xv = (mode == 9u) ? (mo4[i4] + sh4[i4] * g_sh) : x4[i4];
            f32x4 ca = xv * pv + r4[i4];
            lds_s4[i4] = ca;
            if (wg == 0u) h4[i4] = ca;
            sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
        }}
        const float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sq) * fast_rcpf_((float)n_embd) + eps);
        #pragma clang loop unroll(disable)
        for (u32 i4 = lane; i4 < n4; i4 += 32u) {{
            f32x4 na = lds_s4[i4] * (w4[i4] * inv);
            lds_s4[i4] = na;
            if (wg == 0u && nd4) nd4[i4] = na;
        }}

        const u32 r0 = rbase;
        const u32 r1 = (rbase + 1u < n_out) ? (rbase + 1u) : rbase;
        const u32 r2 = (rbase + 2u < n_out) ? (rbase + 2u) : rbase;
        const u32 r3 = (rbase + 3u < n_out) ? (rbase + 3u) : rbase;
        const bool is_bf16 = (kfd_slc & 1u) != 0u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (is_bf16) {{
            const u32 n8      = n_embd >> 3;
            const u32 s_bytes = n8 * 16u;
            const u64 s_off   = (u64)wid_u * s_bytes;
            __amdgpu_buffer_rsrc_t ra0 = w12r_buf_rsrc_(w_down + (u64)r0 * wd_nb1 + s_off, s_bytes);
            __amdgpu_buffer_rsrc_t ra1 = w12r_buf_rsrc_(w_down + (u64)r1 * wd_nb1 + s_off, s_bytes);
            __amdgpu_buffer_rsrc_t ra2 = w12r_buf_rsrc_(w_down + (u64)r2 * wd_nb1 + s_off, s_bytes);
            __amdgpu_buffer_rsrc_t ra3 = w12r_buf_rsrc_(w_down + (u64)r3 * wd_nb1 + s_off, s_bytes);
            #define HC8_BF16_DOT_(W_, B0_, B1_) ( \
                (u32_as_f32_((W_)[0] << 16) * (B0_)[0] + u32_as_f32_((W_)[0] & 0xffff0000u) * (B0_)[1]) + \
                (u32_as_f32_((W_)[1] << 16) * (B0_)[2] + u32_as_f32_((W_)[1] & 0xffff0000u) * (B0_)[3]) + \
                (u32_as_f32_((W_)[2] << 16) * (B1_)[0] + u32_as_f32_((W_)[2] & 0xffff0000u) * (B1_)[1]) + \
                (u32_as_f32_((W_)[3] << 16) * (B1_)[2] + u32_as_f32_((W_)[3] & 0xffff0000u) * (B1_)[3]))
            #pragma clang loop unroll(disable)
            for (u32 i8 = lane; i8 < n8; i8 += 32u) {{
                const f32x4 b0 = lds_s4[i8 * 2u + 0u];
                const f32x4 b1 = lds_s4[i8 * 2u + 1u];
                const u32 off = i8 * 16u;
                const u32x4 w0 = w7_ld_slc_b128_(ra0, off);
                const u32x4 w1 = w7_ld_slc_b128_(ra1, off);
                const u32x4 w2 = w7_ld_slc_b128_(ra2, off);
                const u32x4 w3 = w7_ld_slc_b128_(ra3, off);
                acc0 += HC8_BF16_DOT_(w0, b0, b1);
                acc1 += HC8_BF16_DOT_(w1, b0, b1);
                acc2 += HC8_BF16_DOT_(w2, b0, b1);
                acc3 += HC8_BF16_DOT_(w3, b0, b1);
            }}
            #undef HC8_BF16_DOT_
        }} else {{
            const u32 n_blk_s   = n_embd >> 5;
            const u32 blk_bytes = n_blk_s * 34u;
            const u64 s_off     = (u64)(wid_u * n_blk_s) * 34u;
            __amdgpu_buffer_rsrc_t ra0 = w12r_buf_rsrc_(w_down + (u64)r0 * wd_nb1 + s_off, blk_bytes);
            __amdgpu_buffer_rsrc_t ra1 = w12r_buf_rsrc_(w_down + (u64)r1 * wd_nb1 + s_off, blk_bytes);
            __amdgpu_buffer_rsrc_t ra2 = w12r_buf_rsrc_(w_down + (u64)r2 * wd_nb1 + s_off, blk_bytes);
            __amdgpu_buffer_rsrc_t ra3 = w12r_buf_rsrc_(w_down + (u64)r3 * wd_nb1 + s_off, blk_bytes);
            const u32 bi_l  = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 b_loc = bi_l; b_loc < n_blk_s; b_loc += 16u) {{
                const u32 l4 = (b_loc * 8u) + g2 * 4u;
                const f32x4 b0 = lds_s4[l4 + 0u], b1 = lds_s4[l4 + 1u], b2 = lds_s4[l4 + 2u], b3 = lds_s4[l4 + 3u];
                const float bsum128 = 128.0f * ((b0[0]+b0[1]+b0[2]+b0[3]) + (b1[0]+b1[1]+b1[2]+b1[3])
                                              + (b2[0]+b2[1]+b2[2]+b2[3]) + (b3[0]+b3[1]+b3[2]+b3[3]));
                const u32 off = b_loc * 34u;
                u16 d0 = w7_ld_slc_b16_(ra0, off); u32x4 q0 = w7_ld_slc_b128_(ra0, off + q_add);
                u16 d1 = w7_ld_slc_b16_(ra1, off); u32x4 q1 = w7_ld_slc_b128_(ra1, off + q_add);
                acc0 += fp16_to_f32(d0) * w12r_dot16_i8_reg_(q0, b0, b1, b2, b3, bsum128);
                acc1 += fp16_to_f32(d1) * w12r_dot16_i8_reg_(q1, b0, b1, b2, b3, bsum128);
                u16 d2 = w7_ld_slc_b16_(ra2, off); u32x4 q2 = w7_ld_slc_b128_(ra2, off + q_add);
                u16 d3 = w7_ld_slc_b16_(ra3, off); u32x4 q3 = w7_ld_slc_b128_(ra3, off + q_add);
                acc2 += fp16_to_f32(d2) * w12r_dot16_i8_reg_(q2, b0, b1, b2, b3, bsum128);
                acc3 += fp16_to_f32(d3) * w12r_dot16_i8_reg_(q3, b0, b1, b2, b3, bsum128);
            }}
        }}
        acc0 = w12_23_warp_sum_dpp_(acc0); acc1 = w12_23_warp_sum_dpp_(acc1);
        acc2 = w12_23_warp_sum_dpp_(acc2); acc3 = w12_23_warp_sum_dpp_(acc3);
        BARRIER();
        if (lane == 0u) {{
            lds_norm[wid_u * 4u + 0u] = acc0; lds_norm[wid_u * 4u + 1u] = acc1;
            lds_norm[wid_u * 4u + 2u] = acc2; lds_norm[wid_u * 4u + 3u] = acc3;
        }}
        BARRIER();
        if (tid < 4u) {{
            const u32 r = rbase + tid;
            if (r < n_out) {{
                const float val = ((lds_norm[tid] + lds_norm[4u + tid]) + (lds_norm[8u + tid] + lds_norm[12u + tid])) * d_sc + d_bias;
                ((__attribute__((address_space(1))) float *)aux_dst)[r] = val;
                if (silu_dst && r < silu_n) ((__attribute__((address_space(1))) float *)silu_dst)[r] = val * fast_rcpf_(1.0f + fast_expf_(-val));
            }}
        }}
        return;
    }}

    if (mode == 10u) {{
{_emit_hc_down_wmma_branch("q8_0", 16, False)}
    }}
    if (mode == 11u) {{
{_emit_hc_down_wmma_branch("q8_0", 32, True)}
    }}
    if (mode == 12u) {{
{_emit_hc_down_wmma_branch("bf16", 16, False)}
    }}
    if (mode == 13u) {{
{_emit_hc_down_wmma_branch("bf16", 32, True)}
    }}
"""
    out.append(emit_kernel("k_hc_post_op", hc_post_params, hc_post_body,
                           attrs="amdgpu_flat_work_group_size(32, 256)"))

    # Read-only 1-word/64B-line MALL prefetch helper for Wave 3A side_stream overlap.
    out.append(emit_kernel("k_prefetch_64b", ["w12p_cptr_t ptr", "u32 n_lines", "u32 n_wg"], r"""
    if (n_wg == 0u || !ptr || n_lines == 0u) return;
    const u32 step = n_wg * 256u;
    u32 acc = 0u;
    for (u32 i = WG_X() * 256u + LID_X(); i < n_lines; i += step) {
        w12p_cptr_t p = ptr + (u64)i * 64ULL;
        u32 v_;
        __asm__ volatile("global_load_b32 %0, %1, off" : "=&v"(v_) : "v"(p) : "memory");
        acc ^= v_;
    }
    __asm__ volatile("s_waitcnt vmcnt(0)" :: "v"(acc) : "memory");
""", attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # Dedicated low-VGPR kernel for decode HC-post + HC-down M=1 (modes 8 & 9):
    # avoids inheriting 222 VGPR (1 WG/CU!) from WMMA prefill modes 10..13!
    hc_down_m1_body = """
    __attribute__((address_space(3), aligned(16))) static u8 lds_raw[32768];
    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wid_u = uni_u32_(tid >> 5);
    __attribute__((address_space(3))) float * lds_norm = (__attribute__((address_space(3))) float *)lds_raw;
    const u32 wg    = uni_u32_(WG_X());
    const u32 rbase = wg * 4u;
    if (rbase >= n_out) return;
    const u32 n4 = n_embd >> 2;
    const u32 r0 = rbase;
    const u32 r1 = (rbase + 1u < n_out) ? (rbase + 1u) : rbase;
    const u32 r2 = (rbase + 2u < n_out) ? (rbase + 2u) : rbase;
    const u32 r3 = (rbase + 3u < n_out) ? (rbase + 3u) : rbase;
    const bool is_bf16 = (kfd_slc & 1u) != 0u;
    float g_sh = 0.0f;
    if (mode == 9u) {
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)gx;
        float dacc = 0.0f;
        for (u32 i4 = tid; i4 < n4; i4 += 128u) {
            f32x4 a = gw4[i4], b = gx4[i4];
            dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
        }
        float dws = w12_23_warp_sum_dpp_(dacc);
        if (lane == 0u) lds_norm[wid_u] = dws;
        BARRIER();
        g_sh = fast_rcpf_(1.0f + fast_expf_(-(lds_norm[0] + lds_norm[1] + lds_norm[2] + lds_norm[3])));
        BARRIER();
    }
    const __attribute__((address_space(1))) f32x4 * x4  = (const __attribute__((address_space(1))) f32x4 *)x;
    const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)shexp;
    const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)moe;
    const __attribute__((address_space(1))) f32x4 * r4  = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)wid_u * r_nb1);
    const __attribute__((address_space(1))) f32x4 * w4  = (const __attribute__((address_space(1))) f32x4 *)(rms_w    + (u64)wid_u * w_nb1);
    __attribute__((address_space(1))) f32x4 * h4  = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)wid_u * d_nb1);
    __attribute__((address_space(1))) f32x4 * nd4 = norm_dst ? (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)wid_u * n_nb1) : (__attribute__((address_space(1))) f32x4 *)0;
    __attribute__((address_space(3))) f32x4 * lds_s4 = (__attribute__((address_space(3))) f32x4 *)(lds_norm + wid_u * 2048u);
    const float praw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)wid_u * p_nb0);
    const float pv   = fast_rcpf_(1.0f + fast_expf_(-praw)) * p_sc + p_bias;

    /* Preload first Q8_0 w_down step (16 blocks/warp x 2 halves = 32 steps across rows r0..r3)
     * BEFORE the 2-pass RMSNorm so cold weight DRAM latency overlaps the combine+norm. */
    const u32 n_blk_s   = n_embd >> 5;
    const u32 blk_bytes = n_blk_s * 34u;
    const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
    const bool has_pre0 = (!is_bf16) && (bi_l < n_blk_s);
    __amdgpu_buffer_rsrc_t pre_ra0, pre_ra1, pre_ra2, pre_ra3;
    u16 pre_d0 = 0u, pre_d1 = 0u, pre_d2 = 0u, pre_d3 = 0u;
    u32x4 pre_q0 = {0u,0u,0u,0u}, pre_q1 = {0u,0u,0u,0u}, pre_q2 = {0u,0u,0u,0u}, pre_q3 = {0u,0u,0u,0u};
    if (!is_bf16) {
        const u64 s_off = (u64)(wid_u * n_blk_s) * 34u;
        pre_ra0 = w12r_buf_rsrc_(w_down + (u64)r0 * wd_nb1 + s_off, blk_bytes);
        pre_ra1 = w12r_buf_rsrc_(w_down + (u64)r1 * wd_nb1 + s_off, blk_bytes);
        pre_ra2 = w12r_buf_rsrc_(w_down + (u64)r2 * wd_nb1 + s_off, blk_bytes);
        pre_ra3 = w12r_buf_rsrc_(w_down + (u64)r3 * wd_nb1 + s_off, blk_bytes);
        if (has_pre0) {
            const u32 off0 = bi_l * 34u;
            pre_d0 = w7_ld_slc_b16_(pre_ra0, off0); pre_q0 = w7_ld_slc_b128_(pre_ra0, off0 + q_add);
            pre_d1 = w7_ld_slc_b16_(pre_ra1, off0); pre_q1 = w7_ld_slc_b128_(pre_ra1, off0 + q_add);
            pre_d2 = w7_ld_slc_b16_(pre_ra2, off0); pre_q2 = w7_ld_slc_b128_(pre_ra2, off0 + q_add);
            pre_d3 = w7_ld_slc_b16_(pre_ra3, off0); pre_q3 = w7_ld_slc_b128_(pre_ra3, off0 + q_add);
        }
    }

    float sq = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 i4 = lane; i4 < n4; i4 += 32u) {
        f32x4 xv = (mode == 9u) ? (mo4[i4] + sh4[i4] * g_sh) : x4[i4];
        f32x4 ca = xv * pv + r4[i4];
        lds_s4[i4] = ca;
        if (wg == 0u) h4[i4] = ca;
        sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
    }
    const float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(sq) * fast_rcpf_((float)n_embd) + eps);
    #pragma clang loop unroll(disable)
    for (u32 i4 = lane; i4 < n4; i4 += 32u) {
        f32x4 na = lds_s4[i4] * (w4[i4] * inv);
        lds_s4[i4] = na;
        if (wg == 0u && nd4) nd4[i4] = na;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (is_bf16) {
        const u32 n8      = n_embd >> 3;
        const u32 s_bytes = n8 * 16u;
        const u64 s_off   = (u64)wid_u * s_bytes;
        __amdgpu_buffer_rsrc_t ra0 = w12r_buf_rsrc_(w_down + (u64)r0 * wd_nb1 + s_off, s_bytes);
        __amdgpu_buffer_rsrc_t ra1 = w12r_buf_rsrc_(w_down + (u64)r1 * wd_nb1 + s_off, s_bytes);
        __amdgpu_buffer_rsrc_t ra2 = w12r_buf_rsrc_(w_down + (u64)r2 * wd_nb1 + s_off, s_bytes);
        __amdgpu_buffer_rsrc_t ra3 = w12r_buf_rsrc_(w_down + (u64)r3 * wd_nb1 + s_off, s_bytes);
        #define HC8D_BF16_DOT_(W_, B0_, B1_) ( \
            (u32_as_f32_((W_)[0] << 16) * (B0_)[0] + u32_as_f32_((W_)[0] & 0xffff0000u) * (B0_)[1]) + \
            (u32_as_f32_((W_)[1] << 16) * (B0_)[2] + u32_as_f32_((W_)[1] & 0xffff0000u) * (B0_)[3]) + \
            (u32_as_f32_((W_)[2] << 16) * (B1_)[0] + u32_as_f32_((W_)[2] & 0xffff0000u) * (B1_)[1]) + \
            (u32_as_f32_((W_)[3] << 16) * (B1_)[2] + u32_as_f32_((W_)[3] & 0xffff0000u) * (B1_)[3]))
        #pragma clang loop unroll(disable)
        for (u32 i8 = lane; i8 < n8; i8 += 32u) {
            const f32x4 b0 = lds_s4[i8 * 2u + 0u];
            const f32x4 b1 = lds_s4[i8 * 2u + 1u];
            const u32 off = i8 * 16u;
            const u32x4 w0 = w7_ld_slc_b128_(ra0, off);
            const u32x4 w1 = w7_ld_slc_b128_(ra1, off);
            acc0 += HC8D_BF16_DOT_(w0, b0, b1);
            acc1 += HC8D_BF16_DOT_(w1, b0, b1);
            const u32x4 w2 = w7_ld_slc_b128_(ra2, off);
            const u32x4 w3 = w7_ld_slc_b128_(ra3, off);
            acc2 += HC8D_BF16_DOT_(w2, b0, b1);
            acc3 += HC8D_BF16_DOT_(w3, b0, b1);
        }
        #undef HC8D_BF16_DOT_
    } else {
        if (has_pre0) {
            u32 b_loc = bi_l;
            u16 d0 = pre_d0, d1 = pre_d1, d2 = pre_d2, d3 = pre_d3;
            u32x4 q0 = pre_q0, q1 = pre_q1, q2 = pre_q2, q3 = pre_q3;
            #pragma clang loop unroll(disable)
            for (; b_loc < n_blk_s; b_loc += 16u) {
                const u32 bn = b_loc + 16u;
                const bool has_n = (bn < n_blk_s);
                u16 nd0 = 0u, nd1 = 0u, nd2 = 0u, nd3 = 0u;
                u32x4 nq0 = {0u,0u,0u,0u}, nq1 = {0u,0u,0u,0u}, nq2 = {0u,0u,0u,0u}, nq3 = {0u,0u,0u,0u};
                if (has_n) {
                    const u32 noff = bn * 34u;
                    nd0 = w7_ld_slc_b16_(pre_ra0, noff); nq0 = w7_ld_slc_b128_(pre_ra0, noff + q_add);
                    nd1 = w7_ld_slc_b16_(pre_ra1, noff); nq1 = w7_ld_slc_b128_(pre_ra1, noff + q_add);
                    nd2 = w7_ld_slc_b16_(pre_ra2, noff); nq2 = w7_ld_slc_b128_(pre_ra2, noff + q_add);
                    nd3 = w7_ld_slc_b16_(pre_ra3, noff); nq3 = w7_ld_slc_b128_(pre_ra3, noff + q_add);
                }
                const u32 l4 = (b_loc * 8u) + g2 * 4u;
                const f32x4 b0 = lds_s4[l4 + 0u], b1 = lds_s4[l4 + 1u], b2 = lds_s4[l4 + 2u], b3 = lds_s4[l4 + 3u];
                const float bsum128 = 128.0f * ((b0[0]+b0[1]+b0[2]+b0[3]) + (b1[0]+b1[1]+b1[2]+b1[3])
                                              + (b2[0]+b2[1]+b2[2]+b2[3]) + (b3[0]+b3[1]+b3[2]+b3[3]));
                acc0 += fp16_to_f32(d0) * w12r_dot16_i8_reg_(q0, b0, b1, b2, b3, bsum128);
                acc1 += fp16_to_f32(d1) * w12r_dot16_i8_reg_(q1, b0, b1, b2, b3, bsum128);
                acc2 += fp16_to_f32(d2) * w12r_dot16_i8_reg_(q2, b0, b1, b2, b3, bsum128);
                acc3 += fp16_to_f32(d3) * w12r_dot16_i8_reg_(q3, b0, b1, b2, b3, bsum128);
                d0 = nd0; d1 = nd1; d2 = nd2; d3 = nd3;
                q0 = nq0; q1 = nq1; q2 = nq2; q3 = nq3;
            }
        }
    }
    acc0 = w12_23_warp_sum_dpp_(acc0); acc1 = w12_23_warp_sum_dpp_(acc1);
    acc2 = w12_23_warp_sum_dpp_(acc2); acc3 = w12_23_warp_sum_dpp_(acc3);
    BARRIER();
    if (lane == 0u) {
        lds_norm[wid_u * 4u + 0u] = acc0; lds_norm[wid_u * 4u + 1u] = acc1;
        lds_norm[wid_u * 4u + 2u] = acc2; lds_norm[wid_u * 4u + 3u] = acc3;
    }
    BARRIER();
    if (tid < 4u) {
        const u32 r = rbase + tid;
        if (r < n_out) {
            const float val = ((lds_norm[tid] + lds_norm[4u + tid]) + (lds_norm[8u + tid] + lds_norm[12u + tid])) * d_sc + d_bias;
            ((__attribute__((address_space(1))) float *)aux_dst)[r] = val;
            if (silu_dst && r < silu_n) ((__attribute__((address_space(1))) float *)silu_dst)[r] = val * fast_rcpf_(1.0f + fast_expf_(-val));
        }
    }
"""
    out.append(emit_kernel("k_hc_post_down_m1_q8_0", hc_post_params, hc_down_m1_body,
                           attrs="amdgpu_flat_work_group_size(128, 128)"))

    # Dedicated low-VGPR / tiny-LDS kernel for prefill HC-post mode 3 & 6 (avoids
    # inheriting 222 VGPR / 32 KiB LDS from WMMA down modes 10..13!).
    hc_pack_body = """
    __attribute__((address_space(3), aligned(16))) static u8 lds_raw[256];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    if (mode == 3u) {
        __attribute__((address_space(3))) float * lds_sq = (__attribute__((address_space(3))) float *)lds_raw;
        const u32 it = WG_X();
        if (it >= nt) return;
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const bool use_nt = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_embd * (u64)nt >= 1572864ull));
        const float inv_n = fast_rcpf_((float)n_embd);
        const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
        #define HC3_LD_(R_, P_, IDX_) (use_nt ? w12p_hc_ld_slc_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
        #define HC3_ST_(V_, P_) do { if (use_nt) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); } while (0)
        const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
        __amdgpu_buffer_rsrc_t r_x4 = w12p_hc_buf_rsrc_((w12p_cptr_t)x4, nb_row);
        const f32x4 xa = ok1 ? HC3_LD_(r_x4, x4, tid)  : (f32x4){0,0,0,0};
        const f32x4 xb = ok2 ? HC3_LD_(r_x4, x4, tid2) : (f32x4){0,0,0,0};
        w12p_cptr_t p_row = post_in + (u64)it * p_nb1;
        w12p_ptr_t  pad_row = aux_dst ? (aux_dst + (u64)it * aux_nb1) : (w12p_ptr_t)0;
        const __attribute__((address_space(1))) f32x4 * r4_0 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2);
        __amdgpu_buffer_rsrc_t r_r0 = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_0, nb_row);
        f32x4 ra = ok1 ? HC3_LD_(r_r0, r4_0, tid)  : (f32x4){0,0,0,0};
        f32x4 rb = ok2 ? HC3_LD_(r_r0, r4_0, tid2) : (f32x4){0,0,0,0};
        float raw = *(const __attribute__((address_space(1))) float *)p_row;
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {
            const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){0,0,0,0};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){0,0,0,0};
            float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) { HC3_ST_(ca, h4 + tid);  sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3]; }
            if (ok2) { HC3_ST_(cb, h4 + tid2); sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]; }
            float ws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[s * 8u + wid] = ws;
            f32x4 ra_n = {0,0,0,0}, rb_n = {0,0,0,0};
            float raw_n = 0.0f;
            if (s + 1u < 4u) {
                const __attribute__((address_space(1))) f32x4 * r4_n = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)(s + 1u) * r_nb1);
                __amdgpu_buffer_rsrc_t r_rn = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_n, nb_row);
                if (ok1) ra_n = HC3_LD_(r_rn, r4_n, tid);
                if (ok2) rb_n = HC3_LD_(r_rn, r4_n, tid2);
                raw_n = *(const __attribute__((address_space(1))) float *)(p_row + (u64)(s + 1u) * p_nb0);
            }
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq + s * 8u);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            f32x4 na = ca * (wa * inv);
            f32x4 nb = cb * (wb * inv);
            if (norm_dst) {
                __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
                if (ok1) HC3_ST_(na, nd4 + tid);
                if (ok2) HC3_ST_(nb, nd4 + tid2);
            }
            if (pad_row) {
                __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
                if (use_nt) {
                    if (ok1) w12p_hc_st_nt_u32x2_((u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}, bp + tid);
                    if (ok2) w12p_hc_st_nt_u32x2_((u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}, bp + tid2);
                } else {
                    if (ok1) bp[tid]  = (u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])};
                    if (ok2) bp[tid2] = (u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])};
                }
            }
            ra = ra_n; rb = rb_n; raw = raw_n;
        }
        if (pad_row && n_out > 4u * n_embd) {
            const u32 k0 = 4u * n_embd + tid * 4u;
            if (k0 < n_out) {
                __attribute__((address_space(1))) u32x2 * zp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u);
                if (use_nt) w12p_hc_st_nt_u32x2_((u32x2){0u, 0u}, zp);
                else *zp = (u32x2){0u, 0u};
            }
        }
        #undef HC3_LD_
        #undef HC3_ST_
        return;
    }
    if (mode == 6u) {
        __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
        __attribute__((address_space(3))) float * lds_sq  = (__attribute__((address_space(3))) float *)(lds_raw + 32u);
        const u32 it = WG_X();
        if (it >= nt) return;
        const u32 n4   = n_embd >> 2;
        const u32 tid2 = tid + 256u;
        const bool ok1 = tid < n4, ok2 = tid2 < n4;
        const bool use_nt = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_embd * (u64)nt >= 1572864ull));
        const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
        #define HC6_LD_(R_, P_, IDX_) (use_nt ? w12p_hc_ld_slc_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
        #define HC6_ST_(V_, P_) do { if (use_nt) w12p_hc_st_nt_f32x4_((V_), (P_)); else *(P_) = (V_); } while (0)
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * x_nb1);
        const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
        const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
        __amdgpu_buffer_rsrc_t r_gx = w12p_hc_buf_rsrc_((w12p_cptr_t)gx4, nb_row);
        __amdgpu_buffer_rsrc_t r_sh = w12p_hc_buf_rsrc_((w12p_cptr_t)sh4, nb_row);
        __amdgpu_buffer_rsrc_t r_mo = w12p_hc_buf_rsrc_((w12p_cptr_t)mo4, nb_row);
        f32x4 gwa = ok1 ? gw4[tid]  : (f32x4){0,0,0,0};
        f32x4 gxa = ok1 ? HC6_LD_(r_gx, gx4, tid)  : (f32x4){0,0,0,0};
        f32x4 gwb = ok2 ? gw4[tid2] : (f32x4){0,0,0,0};
        f32x4 gxb = ok2 ? HC6_LD_(r_gx, gx4, tid2) : (f32x4){0,0,0,0};
        float dacc = gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3]
                   + gwb[0]*gxb[0] + gwb[1]*gxb[1] + gwb[2]*gxb[2] + gwb[3]*gxb[3];
        float dws = w12_23_warp_sum_dpp_(dacc);
        if (lane == 0u) lds_dot[wid] = dws;
        f32x4 sha = ok1 ? HC6_LD_(r_sh, sh4, tid)  : (f32x4){0,0,0,0};
        f32x4 moa = ok1 ? HC6_LD_(r_mo, mo4, tid)  : (f32x4){0,0,0,0};
        f32x4 shb = ok2 ? HC6_LD_(r_sh, sh4, tid2) : (f32x4){0,0,0,0};
        f32x4 mob = ok2 ? HC6_LD_(r_mo, mo4, tid2) : (f32x4){0,0,0,0};
        w12p_cptr_t p_row   = post_in + (u64)it * p_nb1;
        w12p_ptr_t  pad_row = aux_dst ? (aux_dst + (u64)it * aux_nb1) : (w12p_ptr_t)0;
        const __attribute__((address_space(1))) f32x4 * r4_0 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2);
        __amdgpu_buffer_rsrc_t r_r0 = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_0, nb_row);
        f32x4 ra = ok1 ? HC6_LD_(r_r0, r4_0, tid)  : (f32x4){0,0,0,0};
        f32x4 rb = ok2 ? HC6_LD_(r_r0, r4_0, tid2) : (f32x4){0,0,0,0};
        float raw = *(const __attribute__((address_space(1))) float *)p_row;
        BARRIER();
        const float inv_n = fast_rcpf_((float)n_embd);
        float dot = w12_23_lds8_sum_(lds_dot);
        float g = fast_rcpf_(1.0f + fast_expf_(-dot));
        const f32x4 xa = moa + sha * g;
        const f32x4 xb = mob + shb * g;
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < 4u; ++s) {
            const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
            f32x4 wa = ok1 ? w4[tid]  : (f32x4){0,0,0,0};
            f32x4 wb = ok2 ? w4[tid2] : (f32x4){0,0,0,0};
            float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
            __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
            f32x4 ca = xa * pv + ra;
            f32x4 cb = xb * pv + rb;
            float sq = 0.0f;
            if (ok1) { HC6_ST_(ca, h4 + tid);  sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3]; }
            if (ok2) { HC6_ST_(cb, h4 + tid2); sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]; }
            float sws = w12_23_warp_sum_dpp_(sq);
            if (lane == 0u) lds_sq[s * 8u + wid] = sws;
            f32x4 ra_n = {0,0,0,0}, rb_n = {0,0,0,0};
            float raw_n = 0.0f;
            if (s + 1u < 4u) {
                const __attribute__((address_space(1))) f32x4 * r4_n = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)(s + 1u) * r_nb1);
                __amdgpu_buffer_rsrc_t r_rn = w12p_hc_buf_rsrc_((w12p_cptr_t)r4_n, nb_row);
                if (ok1) ra_n = HC6_LD_(r_rn, r4_n, tid);
                if (ok2) rb_n = HC6_LD_(r_rn, r4_n, tid2);
                raw_n = *(const __attribute__((address_space(1))) float *)(p_row + (u64)(s + 1u) * p_nb0);
            }
            BARRIER();
            float tot = w12_23_lds8_sum_(lds_sq + s * 8u);
            float inv = fast_rsqrtf_(tot * inv_n + eps);
            f32x4 na = ca * (wa * inv);
            f32x4 nb = cb * (wb * inv);
            if (norm_dst) {
                __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
                if (ok1) HC6_ST_(na, nd4 + tid);
                if (ok2) HC6_ST_(nb, nd4 + tid2);
            }
            if (pad_row) {
                __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
                if (use_nt) {
                    if (ok1) w12p_hc_st_nt_u32x2_((u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])}, bp + tid);
                    if (ok2) w12p_hc_st_nt_u32x2_((u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])}, bp + tid2);
                } else {
                    if (ok1) bp[tid]  = (u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])};
                    if (ok2) bp[tid2] = (u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])};
                }
            }
            ra = ra_n; rb = rb_n; raw = raw_n;
        }
        if (pad_row && n_out > 4u * n_embd) {
            const u32 k0 = 4u * n_embd + tid * 4u;
            if (k0 < n_out) {
                __attribute__((address_space(1))) u32x2 * zp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u);
                if (use_nt) w12p_hc_st_nt_u32x2_((u32x2){0u, 0u}, zp);
                else *zp = (u32x2){0u, 0u};
            }
        }
        #undef HC6_LD_
        #undef HC6_ST_
        return;
    }
"""
    out.append(emit_kernel("k_hc_post_sig_rms_pack", hc_post_params, hc_pack_body,
                           attrs="amdgpu_flat_work_group_size(256, 256)"))

    # Persistent single-barrier-per-token FP32 HC_POST (mode 3/6):
    # Keeps all 4 streams' rms_w resident in registers, computes all 4 sum-of-squares in parallel
    # with ONE barrier/token (4x -> 1x), double-buffered lds_sq_db, gated aux=4/0 loads + slc/normal stores.
    # Selected & grid-sized (10/20/40/80 CTAs) per (mode, nt, n_embd, hc=4) by TUNE_HC_POST_KERN=10.
    hc_p1bar_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_sq_db[2][5 * 8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 n4   = n_embd >> 2;
    const u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4, ok2 = tid2 < n4;
    if (mode != 3u && mode != 6u) return;
    const float inv_n  = fast_rcpf_((float)n_embd);
    const u32 nb_row   = n4 * 16u;
    const bool use_slc = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_embd * (u64)nt >= 1572864ull));
    const bool use_nt_pad = (kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((u64)n_out * (u64)nt * 2ull >= (30ULL << 20)));
    #define K_P1B_LD_(R_, IDX_) ({ union { u32x4 u; f32x4 f; } _u; _u.u = use_slc ? (u32x4)__builtin_amdgcn_raw_buffer_load_b128((R_), (int)((IDX_) * 16u), 0, 4) : (u32x4)__builtin_amdgcn_raw_buffer_load_b128((R_), (int)((IDX_) * 16u), 0, 0); _u.f; })
    #define K_P1B_ST_(V_, P_) do { f32x4 _v = (V_); __attribute__((address_space(1))) f32x4 * _p = (P_); if (use_slc) { __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(_p), "v"(_v) : "memory"); } else { *_p = _v; } } while (0)
    #define K_P1B_STP_(V_, P_) do { u32x2 _v = (V_); __attribute__((address_space(1))) u32x2 * _p = (P_); if (use_nt_pad) w12p_hc_st_nt_u32x2_(_v, _p); else *_p = _v; } while (0)
    f32x4 wa0={0,0,0,0}, wb0={0,0,0,0}, wa1={0,0,0,0}, wb1={0,0,0,0};
    f32x4 wa2={0,0,0,0}, wb2={0,0,0,0}, wa3={0,0,0,0}, wb3={0,0,0,0};
    {
        const __attribute__((address_space(1))) f32x4 * wp;
        wp = (const __attribute__((address_space(1))) f32x4 *)(rms_w + 0ULL * w_nb1);
        if (ok1) wa0 = wp[tid]; if (ok2) wb0 = wp[tid2];
        wp = (const __attribute__((address_space(1))) f32x4 *)(rms_w + 1ULL * w_nb1);
        if (ok1) wa1 = wp[tid]; if (ok2) wb1 = wp[tid2];
        wp = (const __attribute__((address_space(1))) f32x4 *)(rms_w + 2ULL * w_nb1);
        if (ok1) wa2 = wp[tid]; if (ok2) wb2 = wp[tid2];
        wp = (const __attribute__((address_space(1))) f32x4 *)(rms_w + 3ULL * w_nb1);
        if (ok1) wa3 = wp[tid]; if (ok2) wb3 = wp[tid2];
    }
    f32x4 gwa = {0,0,0,0}, gwb = {0,0,0,0};
    if (mode == 6u) {
        const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)x;
        if (ok1) gwa = gw4[tid];
        if (ok2) gwb = gw4[tid2];
    }
    // NOTE: on gfx1151 HSA/KFD dispatch, __builtin_amdgcn_grid_size_x() returns THREADS (bx=256 * n_wgs)!
    // Shift by 8 (bx=256) to get workgroup count for the persistent token stride.
    const u32 grid = __builtin_amdgcn_grid_size_x() >> 8;
    u32 sq_buf = 0u;
    for (u32 it = WG_X(); it < nt; it += grid) {
        __attribute__((address_space(3))) float * lds_sq = lds_sq_db[sq_buf];
        sq_buf ^= 1u;
        f32x4 xa = {0,0,0,0}, xb = {0,0,0,0};
        if (mode == 3u) {
            const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
            __amdgpu_buffer_rsrc_t rx = w12p_hc_buf_rsrc_((w12p_cptr_t)x4, nb_row);
            if (ok1) xa = K_P1B_LD_(rx, tid);
            if (ok2) xb = K_P1B_LD_(rx, tid2);
        } else {
            const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * x_nb1);
            const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
            const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
            __amdgpu_buffer_rsrc_t rgx = w12p_hc_buf_rsrc_((w12p_cptr_t)gx4, nb_row);
            __amdgpu_buffer_rsrc_t rsh = w12p_hc_buf_rsrc_((w12p_cptr_t)sh4, nb_row);
            __amdgpu_buffer_rsrc_t rmo = w12p_hc_buf_rsrc_((w12p_cptr_t)mo4, nb_row);
            f32x4 gxa = ok1 ? K_P1B_LD_(rgx, tid)  : (f32x4){0,0,0,0};
            f32x4 gxb = ok2 ? K_P1B_LD_(rgx, tid2) : (f32x4){0,0,0,0};
            float dws = w12_23_warp_sum_dpp_(gwa[0]*gxa[0]+gwa[1]*gxa[1]+gwa[2]*gxa[2]+gwa[3]*gxa[3]
                                           + gwb[0]*gxb[0]+gwb[1]*gxb[1]+gwb[2]*gxb[2]+gwb[3]*gxb[3]);
            if (lane == 0u) lds_sq[32u + wid] = dws;
            f32x4 sha = ok1 ? K_P1B_LD_(rsh, tid)  : (f32x4){0,0,0,0};
            f32x4 moa = ok1 ? K_P1B_LD_(rmo, tid)  : (f32x4){0,0,0,0};
            f32x4 shb = ok2 ? K_P1B_LD_(rsh, tid2) : (f32x4){0,0,0,0};
            f32x4 mob = ok2 ? K_P1B_LD_(rmo, tid2) : (f32x4){0,0,0,0};
            BARRIER();
            float g = fast_rcpf_(1.0f + fast_expf_(-w12_23_lds8_sum_(lds_sq + 32u)));
            xa = moa + sha * g;
            xb = mob + shb * g;
        }
        w12p_cptr_t p_row   = post_in + (u64)it * p_nb1;
        w12p_ptr_t  pad_row = aux_dst ? (aux_dst + (u64)it * aux_nb1) : (w12p_ptr_t)0;
        const float pv0 = fast_rcpf_(1.0f + fast_expf_(-*(const __attribute__((address_space(1))) float *)(p_row + 0ULL * p_nb0))) * p_sc + p_bias;
        const float pv1 = fast_rcpf_(1.0f + fast_expf_(-*(const __attribute__((address_space(1))) float *)(p_row + 1ULL * p_nb0))) * p_sc + p_bias;
        const float pv2 = fast_rcpf_(1.0f + fast_expf_(-*(const __attribute__((address_space(1))) float *)(p_row + 2ULL * p_nb0))) * p_sc + p_bias;
        const float pv3 = fast_rcpf_(1.0f + fast_expf_(-*(const __attribute__((address_space(1))) float *)(p_row + 3ULL * p_nb0))) * p_sc + p_bias;
        const __attribute__((address_space(1))) f32x4 * r4;
        __attribute__((address_space(1))) f32x4 * h4;
        f32x4 ca0={0,0,0,0}, cb0={0,0,0,0}, ca1={0,0,0,0}, cb1={0,0,0,0};
        f32x4 ca2={0,0,0,0}, cb2={0,0,0,0}, ca3={0,0,0,0}, cb3={0,0,0,0};
        float sq;
        r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + 0ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + 0ULL * d_nb1);
        sq = 0.0f;
        { __amdgpu_buffer_rsrc_t rr = w12p_hc_buf_rsrc_((w12p_cptr_t)r4, nb_row);
          if (ok1) { ca0 = xa * pv0 + K_P1B_LD_(rr, tid);  K_P1B_ST_(ca0, h4 + tid);  sq += ca0[0]*ca0[0]+ca0[1]*ca0[1]+ca0[2]*ca0[2]+ca0[3]*ca0[3]; }
          if (ok2) { cb0 = xb * pv0 + K_P1B_LD_(rr, tid2); K_P1B_ST_(cb0, h4 + tid2); sq += cb0[0]*cb0[0]+cb0[1]*cb0[1]+cb0[2]*cb0[2]+cb0[3]*cb0[3]; } }
        { float ws = w12_23_warp_sum_dpp_(sq); if (lane == 0u) lds_sq[0u + wid] = ws; }
        r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + 1ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + 1ULL * d_nb1);
        sq = 0.0f;
        { __amdgpu_buffer_rsrc_t rr = w12p_hc_buf_rsrc_((w12p_cptr_t)r4, nb_row);
          if (ok1) { ca1 = xa * pv1 + K_P1B_LD_(rr, tid);  K_P1B_ST_(ca1, h4 + tid);  sq += ca1[0]*ca1[0]+ca1[1]*ca1[1]+ca1[2]*ca1[2]+ca1[3]*ca1[3]; }
          if (ok2) { cb1 = xb * pv1 + K_P1B_LD_(rr, tid2); K_P1B_ST_(cb1, h4 + tid2); sq += cb1[0]*cb1[0]+cb1[1]*cb1[1]+cb1[2]*cb1[2]+cb1[3]*cb1[3]; } }
        { float ws = w12_23_warp_sum_dpp_(sq); if (lane == 0u) lds_sq[8u + wid] = ws; }
        r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + 2ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + 2ULL * d_nb1);
        sq = 0.0f;
        { __amdgpu_buffer_rsrc_t rr = w12p_hc_buf_rsrc_((w12p_cptr_t)r4, nb_row);
          if (ok1) { ca2 = xa * pv2 + K_P1B_LD_(rr, tid);  K_P1B_ST_(ca2, h4 + tid);  sq += ca2[0]*ca2[0]+ca2[1]*ca2[1]+ca2[2]*ca2[2]+ca2[3]*ca2[3]; }
          if (ok2) { cb2 = xb * pv2 + K_P1B_LD_(rr, tid2); K_P1B_ST_(cb2, h4 + tid2); sq += cb2[0]*cb2[0]+cb2[1]*cb2[1]+cb2[2]*cb2[2]+cb2[3]*cb2[3]; } }
        { float ws = w12_23_warp_sum_dpp_(sq); if (lane == 0u) lds_sq[16u + wid] = ws; }
        r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + 3ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + 3ULL * d_nb1);
        sq = 0.0f;
        { __amdgpu_buffer_rsrc_t rr = w12p_hc_buf_rsrc_((w12p_cptr_t)r4, nb_row);
          if (ok1) { ca3 = xa * pv3 + K_P1B_LD_(rr, tid);  K_P1B_ST_(ca3, h4 + tid);  sq += ca3[0]*ca3[0]+ca3[1]*ca3[1]+ca3[2]*ca3[2]+ca3[3]*ca3[3]; }
          if (ok2) { cb3 = xb * pv3 + K_P1B_LD_(rr, tid2); K_P1B_ST_(cb3, h4 + tid2); sq += cb3[0]*cb3[0]+cb3[1]*cb3[1]+cb3[2]*cb3[2]+cb3[3]*cb3[3]; } }
        { float ws = w12_23_warp_sum_dpp_(sq); if (lane == 0u) lds_sq[24u + wid] = ws; }
        BARRIER();
        float inv0 = fast_rsqrtf_(w12_23_lds8_sum_(lds_sq +  0u) * inv_n + eps);
        float inv1 = fast_rsqrtf_(w12_23_lds8_sum_(lds_sq +  8u) * inv_n + eps);
        float inv2 = fast_rsqrtf_(w12_23_lds8_sum_(lds_sq + 16u) * inv_n + eps);
        float inv3 = fast_rsqrtf_(w12_23_lds8_sum_(lds_sq + 24u) * inv_n + eps);
        #define K_P1B_EMIT_(S_, CA_, CB_, WA_, WB_, INV_) do { \
            f32x4 na_ = (CA_) * ((WA_) * (INV_)); \
            f32x4 nb_ = (CB_) * ((WB_) * (INV_)); \
            if (norm_dst) { \
                __attribute__((address_space(1))) f32x4 * nd4_ = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)(S_) * n_nb1); \
                if (ok1) K_P1B_ST_(na_, nd4_ + tid); \
                if (ok2) K_P1B_ST_(nb_, nd4_ + tid2); \
            } \
            if (pad_row) { \
                __attribute__((address_space(1))) u32x2 * bp_ = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)((S_) * n_embd) * 2u); \
                if (ok1) K_P1B_STP_(((u32x2){pack_f16x2_(na_[0], na_[1]), pack_f16x2_(na_[2], na_[3])}), bp_ + tid); \
                if (ok2) K_P1B_STP_(((u32x2){pack_f16x2_(nb_[0], nb_[1]), pack_f16x2_(nb_[2], nb_[3])}), bp_ + tid2); \
            } \
        } while (0)
        K_P1B_EMIT_(0u, ca0, cb0, wa0, wb0, inv0);
        K_P1B_EMIT_(1u, ca1, cb1, wa1, wb1, inv1);
        K_P1B_EMIT_(2u, ca2, cb2, wa2, wb2, inv2);
        K_P1B_EMIT_(3u, ca3, cb3, wa3, wb3, inv3);
        #undef K_P1B_EMIT_
        if (pad_row && n_out > 4u * n_embd) {
            const u32 k0 = 4u * n_embd + tid * 4u;
            if (k0 < n_out) K_P1B_STP_(((u32x2){0u, 0u}), (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u));
        }
    }
    #undef K_P1B_STP_
    #undef K_P1B_ST_
    #undef K_P1B_LD_
"""
    out.append(emit_kernel("k_hc_post_p1bar", hc_post_params, hc_p1bar_body,
                           attrs="amdgpu_flat_work_group_size(256, 256)"))

    return out


# ---------------------------------------------------------------------------
# 8. Wave 14A Kernels (2 kernels):
#    - k_mv_sk_swiglu_zip3c_bf16_slc (flagship; handles split_k=1, 2, 4)
#    - k_decode_fused_op (consolidates all 18 decode/prefill fused ops)
# ---------------------------------------------------------------------------

def emit_w14a_kernels():
    out = []
    occ16_64_128 = "amdgpu_flat_work_group_size(64, 128), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
typedef const __attribute__((address_space(1))) u8    * w14a_cptr_t;
typedef       __attribute__((address_space(1))) u8    * w14a_ptr_t;
typedef const __attribute__((address_space(1))) float * w14a_cf32_p;
typedef       __attribute__((address_space(1))) float * w14a_f32_p;
typedef const __attribute__((address_space(1))) f32x4 * w14a_cf32x4_p;
typedef       __attribute__((address_space(1))) f32x4 * w14a_f32x4_p;
typedef const __attribute__((address_space(1))) u32   * w14a_cu32_p;
typedef const __attribute__((address_space(1))) u16   * w14a_cu16_p;
typedef const __attribute__((address_space(1))) u32x4 * w14a_cu32x4_p;
typedef       __attribute__((address_space(1))) u32x2 * w14a_u32x2_p;
typedef const __attribute__((address_space(1), aligned(1))) u16   * w14a_cu16_u_p;
typedef const __attribute__((address_space(1), aligned(1))) u32   * w14a_cu32_u_p;
typedef const __attribute__((address_space(1), aligned(1))) u32x2 * w14a_cu32x2_u_p;
typedef const __attribute__((address_space(1), aligned(1))) u32x4 * w14a_cu32x4_u_p;

static inline __amdgpu_buffer_rsrc_t w14a_buf_rsrc_(w14a_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline void w14a_pack_pal3_sh23_(w14a_cptr_t zbuf, u32 * pal_lo, u32 * pal_hi) {
    w14a_cu32_p zp = (w14a_cu32_p)zbuf;
    *pal_lo = ((zp[0] >> 23) & 0xffu)
            | (((zp[1] >> 23) & 0xffu) << 8)
            | (((zp[2] >> 23) & 0xffu) << 16)
            | (((zp[3] >> 23) & 0xffu) << 24);
    *pal_hi = ((zp[4] >> 23) & 0xffu)
            | (((zp[5] >> 23) & 0xffu) << 8)
            | (((zp[6] >> 23) & 0xffu) << 16);
}
static inline float w14a_act_f32_(float x, u32 act_op) {
    if (act_op == 1u) return gelu_f32_(x);
    if (act_op == 2u) return gelu_quick_f32_(x);
    if (act_op == 3u) return silu_f32_(x);
    if (act_op == 4u) return (x > 0.0f) ? x : 0.0f;
    return x;
}
static inline f32x4 w14a_act_f32x4_(f32x4 v, u32 act_op) {
    if (act_op == 0u) return v;
    return (f32x4){
        w14a_act_f32_(v[0], act_op),
        w14a_act_f32_(v[1], act_op),
        w14a_act_f32_(v[2], act_op),
        w14a_act_f32_(v[3], act_op)
    };
}
static inline u32 w14a_divmod_u32_(u32 x, u32 d, u32 mul, u32 sh, u32 * rem_out) {
    if (d <= 1u) { *rem_out = 0u; return x; }
    u32 t = (u32)(((u64)x * (u64)mul) >> 32);
    u32 q = (t + ((x - t) >> 1)) >> sh;
    *rem_out = x - q * d;
    return q;
}
static inline f32x4 w14a_ld_f32x4_ca_(const __attribute__((address_space(1))) f32x4 * p) { return *p; }
static inline f32x4 w14a_ld_f32x4_nt_(const __attribute__((address_space(1))) f32x4 * p) { return *p; }
static inline f32x4 w14a_ld_slc_b128_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { u32x4 u; f32x4 f; } v;
    v.u = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return v.f;
}
static inline void  w14a_st_f32x4_ca_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) { *p = v; }
static inline void  w14a_st_f32x4_nt_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline u32x2 w14a_pack_f32x4_(f32x4 v, u32 pack_fmt) {
    if (pack_fmt == 2u) {
        return (u32x2){pack_bf16x2_(v[0], v[1]), pack_bf16x2_(v[2], v[3])};
    }
    return (u32x2){pack_f16x2_(v[0], v[1]), pack_f16x2_(v[2], v[3])};
}
""")

    # 1) Flagship M=1 Dense BF16 Zip3c SwiGLU (handles split_k=1 [bx=128, 4 rows/WG], split_k=2 [bx=64, 1 row/WG], split_k=4 [bx=128, 1 row/WG])
    z3c_sw_params = [
        "w14a_cptr_t zg", "w14a_cptr_t zu", "w14a_cptr_t b", "w14a_ptr_t c",
        "u32 n", "u32 k",
        "u64 row_off_g", "u32 rel_pad_g",
        "u64 row_off_u", "u32 rel_pad_u",
        "u64 c_nb0", "u32 kfd_slc", "u32 split_k"
    ]
    def z3c_sw_loop_body(is_slc):
        ld64 = "w7_ld_slc_b64_" if is_slc else "w7_ld_c_b64_"
        ld32 = "w7_ld_slc_b32_" if is_slc else "w7_ld_c_b32_"
        slc_u = "1u" if is_slc else "0u"
        return f"""
        u32 eb4_g = 0u, eb4_u = 0u;
        if ((eg_e - eg_b) != 0u && ebg_ok != 0u) {{
            const u32 nw = (eg_sp + 3u) >> 2;
            eb4_g = {ld32}(r_g, esc_bg + eg_al + ((lane < nw) ? lane : 0u) * 4u);
        }}
        if ((eu_e - eu_b) != 0u && ebu_ok != 0u) {{
            const u32 nw = (eu_sp + 3u) >> 2;
            eb4_u = {ld32}(r_u, esc_bu + eu_al + ((lane < nw) ? lane : 0u) * 4u);
        }}
        const u32 toff0 = t_beg * 352u;
        const u32 boff0 = (t_beg * 32u + lane) * 32u;
        u32   exg_c = {ld32}(r_g, toff0 + ex_off);
        u32x2 smg_c = {ld64}(r_g, toff0 + sm_off);
        f32x4 ba_c  = w7_ld_c_f32x4_(r_b, boff0);
        f32x4 bb_c  = w7_ld_c_f32x4_(r_b, boff0 + 16u);
        u32   exu_c = {ld32}(r_u, toff0 + ex_off);
        u32x2 smu_c = {ld64}(r_u, toff0 + sm_off);
        u32 eg0 = eg_b, eu0 = eu_b;
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t + 1u < t_end; ++t) {{
            const u32 toff_n = (t + 1u) * 352u;
            const u32 boff_n = ((t + 1u) * 32u + lane) * 32u;
            const u32   exg_n = {ld32}(r_g, toff_n + ex_off);
            const u32x2 smg_n = {ld64}(r_g, toff_n + sm_off);
            const f32x4 ba_n  = w7_ld_c_f32x4_(r_b, boff_n);
            const f32x4 bb_n  = w7_ld_c_f32x4_(r_b, boff_n + 16u);
            const u32   exu_n = {ld32}(r_u, toff_n + ex_off);
            const u32x2 smu_n = {ld64}(r_u, toff_n + sm_off);
            const u32 eg1 = w7_z3c_sload_u16_(rel_g, t + 1u);
            const u32 eu1 = w7_z3c_sload_u16_(rel_u, t + 1u);
            __builtin_amdgcn_sched_barrier(0);
            g0 += w7_z3c_dot8_(smg_c, exg_c, pgl, pgh, w_lo, w_hi, b_sh,
                               eg1 - eg0, ebg_ok, eb4_g, eg0 - eg_al, r_g, esc_bg + eg0, ba_c, bb_c, {slc_u});
            u0 += w7_z3c_dot8_(smu_c, exu_c, pul, puh, w_lo, w_hi, b_sh,
                               eu1 - eu0, ebu_ok, eb4_u, eu0 - eu_al, r_u, esc_bu + eu0, ba_c, bb_c, {slc_u});
            smg_c = smg_n; exg_c = exg_n; smu_c = smu_n; exu_c = exu_n;
            ba_c  = ba_n;  bb_c  = bb_n;  eg0   = eg1;   eu0   = eu1;
        }}
        g0 += w7_z3c_dot8_(smg_c, exg_c, pgl, pgh, w_lo, w_hi, b_sh,
                           eg_e - eg0, ebg_ok, eb4_g, eg0 - eg_al, r_g, esc_bg + eg0, ba_c, bb_c, {slc_u});
        u0 += w7_z3c_dot8_(smu_c, exu_c, pul, puh, w_lo, w_hi, b_sh,
                           eu_e - eu0, ebu_ok, eb4_u, eu0 - eu_al, r_u, esc_bu + eu0, ba_c, bb_c, {slc_u});
"""
    z3c_sw_core = f"""
    u32 pgl, pgh, pul, puh;
    w14a_pack_pal3_sh23_(zg, &pgl, &pgh);
    w14a_pack_pal3_sh23_(zu, &pul, &puh);
    const u32 roff_g = uni_u32_(((w14a_cu32_p)(zg + row_off_g))[row]);
    const u32 roff_u = uni_u32_(((w14a_cu32_p)(zu + row_off_u))[row]);
    w14a_cptr_t gp = zg + ((u64)roff_g << 5);
    w14a_cptr_t up = zu + ((u64)roff_u << 5);
    __amdgpu_buffer_rsrc_t r_g = w14a_buf_rsrc_(gp, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t r_u = w14a_buf_rsrc_(up, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_bg = rel_base + rel_pad_g;
    const u32 esc_bu = rel_base + rel_pad_u;
    w7_cu32_p rel_g = (w7_cu32_p)(gp + rel_base);
    w7_cu32_p rel_u = (w7_cu32_p)(up + rel_base);
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    __amdgpu_buffer_rsrc_t r_b = w14a_buf_rsrc_(b, k << 2);
    float g0 = 0.0f, u0 = 0.0f;
    if (t_beg < t_end) {{
        const u32 eg_b = w7_z3c_sload_u16_(rel_g, t_beg), eg_e = w7_z3c_sload_u16_(rel_g, t_end);
        const u32 eu_b = w7_z3c_sload_u16_(rel_u, t_beg), eu_e = w7_z3c_sload_u16_(rel_u, t_end);
        const u32 eg_al = eg_b & ~3u, eu_al = eu_b & ~3u;
        const u32 eg_sp = eg_e - eg_al, eu_sp = eu_e - eu_al;
        const u32 ebg_ok = (eg_sp <= 128u) ? 1u : 0u;
        const u32 ebu_ok = (eu_sp <= 128u) ? 1u : 0u;
        if (__builtin_expect(kfd_slc != 0u, 1)) {{
{z3c_sw_loop_body(True)}
        }} else {{
{z3c_sw_loop_body(False)}
        }}
    }}
"""
    out.append(emit_kernel("k_mv_sk_swiglu_zip3c_bf16_slc", z3c_sw_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_((split_k == 1u) ? (WG_X() * 4u + wid) : WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    u32 t_beg, t_end;
    if (split_k == 1u) {{
        t_beg = 0u; t_end = nsteps;
    }} else if (split_k == 2u) {{
        const u32 mid = nsteps >> 1;
        t_beg = (wid == 0u) ? 0u : mid;
        t_end = (wid == 0u) ? mid : nsteps;
    }} else {{
        t_beg = (wid * nsteps) >> 2;
        t_end = ((wid + 1u) * nsteps) >> 2;
    }}
{z3c_sw_core}
    float sg = w12_23_warp_sum_dpp_(g0), su = w12_23_warp_sum_dpp_(u0);
    if (split_k == 1u) {{
        if (lane == 0u) {{
            *(w14a_f32_p)(c + (u64)row * c_nb0) = (sg * fast_rcpf_(1.0f + fast_expf_(-sg))) * su;
        }}
        return;
    }}
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = (split_k == 2u) ? (lds_g[0] + lds_g[1]) : ((lds_g[0] + lds_g[1]) + (lds_g[2] + lds_g[3]));
        float tu = (split_k == 2u) ? (lds_u[0] + lds_u[1]) : ((lds_u[0] + lds_u[1]) + (lds_u[2] + lds_u[3]));
        *(w14a_f32_p)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}
""", occ16_64_128))

    # 2) Consolidated Decode/Prefill Fused Op Dispatcher: k_decode_fused_op
    #    Single shared 768 B LDS buffer (lds_f[192])!
    #    Opcodes (op):
    #      0  = k_act_mul_f32_v4                        (bx=256)
    #      1  = k_moe_router_topk_f32                   (bx=32)
    #      2  = k_add_softplus_mul_f32                  (bx=256)
    #      3  = k_add_multi_f32_v4                      (bx=256)
    #      4  = k_rms_norm_mul_gate_pack_bf16           (bx=256)
    #      5  = k_splitk_reduce_scale_silu_f32          (bx=256)
    #      6  = k_gdn_beta_alpha_act_f32                (bx=256)
    #      7  = k_norm_mul_add_f32_v4_256               (bx=256; u8=kfd_slc)
    #      8  = k_norm_mul_add_f32_v4_32                (bx=256; 8 rows/WG)
    #      9  = k_norm_mul_add_pack_f32_v4_256          (bx=256)
    #      10 = k_rms_norm_mul_pack_f32_v4_256          (bx=256)
    #      11 = k_add_rms_norm_mul_pack_f32_v4_256      (bx=256)
    #      12 = k_add_bias_act_f32_v4                   (bx=128)
    #      13 = k_add_bias_act_pack_f32_v4              (bx=128)
    #      14 = k_add_bias_res_f32_v4                   (bx=128)
    #      15 = k_conv_state_ssm_bias_silu_f32_nt1      (bx=64)
    #      16 = k_concat_ssm_conv_bias_silu_inplace_f32 (bx=64)
    #      17 = k_concat_ssm_conv_bias_silu_f32         (bx=64)
    def _ln256_inner(ld_f4, st_f4):
        return f"""
            if (n4 <= 256u) {{
                f32x4 v = (tid < n4) ? {ld_f4}(sp + tid) : (f32x4){{0,0,0,0}};
                float ws = w12_23_warp_sum_dpp_(v[0] + v[1] + v[2] + v[3]);
                if (lane == 0u) lds_w[wid] = ws;
                BARRIER();
                float mean = w12_23_lds8_sum_(lds_w) * inv_ne0;
                f32x4 d = (tid < n4) ? (v - mean) : (f32x4){{0,0,0,0}};
                float wv = w12_23_warp_sum_dpp_(d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3]);
                if (lane == 0u) lds_v[wid] = wv;
                BARRIER();
                float var = (lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0;
                float inv = fast_rsqrtf_(var + eps);
                if (tid < n4) {{
                    f32x4 o = d * (wp[tid] * inv);
                    if (bp) o += bp[tid];
                    {st_f4}(o, dp + tid);
                }}
                return;
            }}
            if (n4 <= 512u) {{
                f32x4 v0 = {ld_f4}(sp + tid);
                f32x4 v1 = (tid + 256u < n4) ? {ld_f4}(sp + tid + 256u) : (f32x4){{0,0,0,0}};
                float ws = w12_23_warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3]));
                if (lane == 0u) lds_w[wid] = ws;
                BARRIER();
                float mean = w12_23_lds8_sum_(lds_w) * inv_ne0;
                f32x4 d0 = v0 - mean;
                f32x4 d1 = (tid + 256u < n4) ? (v1 - mean) : (f32x4){{0,0,0,0}};
                float wv = w12_23_warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                                       + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]);
                if (lane == 0u) lds_v[wid] = wv;
                BARRIER();
                float var = (lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0;
                float inv = fast_rsqrtf_(var + eps);
                f32x4 o0 = d0 * (wp[tid] * inv);
                if (bp) o0 += bp[tid];
                {st_f4}(o0, dp + tid);
                if (tid + 256u < n4) {{
                    f32x4 o1 = d1 * (wp[tid + 256u] * inv);
                    if (bp) o1 += bp[tid + 256u];
                    {st_f4}(o1, dp + tid + 256u);
                }}
                return;
            }}
            if (n4 <= 1024u) {{
                f32x4 v0 = {ld_f4}(sp + tid);
                f32x4 v1 = {ld_f4}(sp + tid + 256u);
                f32x4 v2 = (tid + 512u < n4) ? {ld_f4}(sp + tid + 512u) : (f32x4){{0,0,0,0}};
                f32x4 v3 = (tid + 768u < n4) ? {ld_f4}(sp + tid + 768u) : (f32x4){{0,0,0,0}};
                float ws = w12_23_warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
                                       + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]));
                if (lane == 0u) lds_w[wid] = ws;
                BARRIER();
                float mean = w12_23_lds8_sum_(lds_w) * inv_ne0;
                f32x4 d0 = v0 - mean, d1 = v1 - mean;
                f32x4 d2 = (tid + 512u < n4) ? (v2 - mean) : (f32x4){{0,0,0,0}};
                f32x4 d3 = (tid + 768u < n4) ? (v3 - mean) : (f32x4){{0,0,0,0}};
                float wv = w12_23_warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                                       + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]
                                       + d2[0]*d2[0]+d2[1]*d2[1]+d2[2]*d2[2]+d2[3]*d2[3]
                                       + d3[0]*d3[0]+d3[1]*d3[1]+d3[2]*d3[2]+d3[3]*d3[3]);
                if (lane == 0u) lds_v[wid] = wv;
                BARRIER();
                float var = (lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0;
                float inv = fast_rsqrtf_(var + eps);
                f32x4 o0 = d0 * (wp[tid] * inv), o1 = d1 * (wp[tid + 256u] * inv);
                if (bp) {{ o0 += bp[tid]; o1 += bp[tid + 256u]; }}
                {st_f4}(o0, dp + tid);
                {st_f4}(o1, dp + tid + 256u);
                if (tid + 512u < n4) {{
                    f32x4 o2 = d2 * (wp[tid + 512u] * inv);
                    if (bp) o2 += bp[tid + 512u];
                    {st_f4}(o2, dp + tid + 512u);
                }}
                if (tid + 768u < n4) {{
                    f32x4 o3 = d3 * (wp[tid + 768u] * inv);
                    if (bp) o3 += bp[tid + 768u];
                    {st_f4}(o3, dp + tid + 768u);
                }}
                return;
            }}
            float sum = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{ f32x4 v = sp[i]; sum += v[0]+v[1]+v[2]+v[3]; }}
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float mean = w12_23_lds8_sum_(lds_w) * inv_ne0;
            float var = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{ f32x4 d = sp[i] - mean; var += d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+d[3]*d[3]; }}
            float wv = w12_23_warp_sum_dpp_(var);
            if (lane == 0u) lds_v[wid] = wv;
            BARRIER();
            float tot_v = (lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0;
            float inv = fast_rsqrtf_(tot_v + eps);
            for (u32 i = tid; i < n4; i += 256u) {{
                f32x4 o = ({ld_f4}(sp + i) - mean) * (wp[i] * inv);
                if (bp) o += bp[i];
                {st_f4}(o, dp + i);
            }}
"""

    decode_fused_params = [
        "w14a_cptr_t p0", "w14a_cptr_t p1", "w14a_cptr_t p2", "w14a_cptr_t p3",
        "w14a_cptr_t p4", "w14a_cptr_t p5", "w14a_cptr_t p6", "w14a_cptr_t p7",
        "w14a_ptr_t d0", "w14a_ptr_t d1", "w14a_ptr_t d2",
        "u32 op", "u32 u0", "u32 u1", "u32 u2", "u32 u3",
        "u32 u4", "u32 u5", "u32 u6", "u32 u7", "u32 u8",
        "float f0", "float f1", "float f2",
        "u64 s0", "u64 s1", "u64 s2", "u64 s3",
        "u64 s4", "u64 s5", "u64 s6", "u64 s7",
        "u64 s8", "u64 s9", "u64 s10", "u64 s11", "u64 s12"
    ]
    decode_fused_body = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_f[192];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;

    if (op == 0u) {{
        // k_act_mul_f32_v4: p0=x, p1=y, d0=dst, u0=n, u1=is_silu
        const u32 idx = WG_X() * 256u + tid;
        if (idx >= (u0 >> 2)) return;
        f32x4 vx = ((w14a_cf32x4_p)p0)[idx];
        f32x4 vy = ((w14a_cf32x4_p)p1)[idx];
        f32x4 vr;
        #pragma unroll
        for (u32 k = 0; k < 4u; ++k) {{
            float s = 1.0f / (1.0f + fast_expf_(-vx[k]));
            vr[k] = (u1 ? (vx[k] * s) : s) * vy[k];
        }}
        ((w14a_f32x4_p)d0)[idx] = vr;
        return;
    }}

    if (op == 1u) {{
        // k_moe_router_topk_f32: p0=logits, p1=bias, d0=idx_dst, d1=probs_dst,
        // u0=n_exp, u1=k_top, u2=n_rows, f0=sm_scale, f1=clamp_min, f2=clamp_max, s0=l_nb1, s1=i_nb1, s2=p_nb1
        const u32 row = WG_X();
        if (row >= u2) return;
        w14a_cf32_p lr   = (w14a_cf32_p)(p0 + (u64)row * s0);
        w14a_cf32_p bias = (w14a_cf32_p)p1;
        __attribute__((address_space(1))) i32 * ir = (__attribute__((address_space(1))) i32 *)(d0 + (u64)row * s1);
        w14a_f32_p pr = (w14a_f32_p)(d1 + (u64)row * s2);
        const u32 n_exp = u0, k_top = u1;
        const u32 base = lane * 8u;
        const bool pre_sm = (f1 >= 0.0f);
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (base + 7u < n_exp && (((u64)lr) & 15u) == 0u) {{
            f32x4 a = *(w14a_cf32x4_p)(lr + base);
            f32x4 b = *(w14a_cf32x4_p)(lr + base + 4u);
            if (bias) {{
                if ((((u64)bias) & 15u) == 0u) {{
                    a += *(w14a_cf32x4_p)(bias + base);
                    b += *(w14a_cf32x4_p)(bias + base + 4u);
                }} else {{
                    a[0]+=bias[base+0u]; a[1]+=bias[base+1u]; a[2]+=bias[base+2u]; a[3]+=bias[base+3u];
                    b[0]+=bias[base+4u]; b[1]+=bias[base+5u]; b[2]+=bias[base+6u]; b[3]+=bias[base+7u];
                }}
            }}
            v0 = a[0]; v1 = a[1]; v2 = a[2]; v3 = a[3];
            v4 = b[0]; v5 = b[1]; v6 = b[2]; v7 = b[3];
        }} else {{
            v0 = (base + 0u < n_exp) ? (lr[base + 0u] + (bias ? bias[base + 0u] : 0.0f)) : neg_inf_f();
            v1 = (base + 1u < n_exp) ? (lr[base + 1u] + (bias ? bias[base + 1u] : 0.0f)) : neg_inf_f();
            v2 = (base + 2u < n_exp) ? (lr[base + 2u] + (bias ? bias[base + 2u] : 0.0f)) : neg_inf_f();
            v3 = (base + 3u < n_exp) ? (lr[base + 3u] + (bias ? bias[base + 3u] : 0.0f)) : neg_inf_f();
            v4 = (base + 4u < n_exp) ? (lr[base + 4u] + (bias ? bias[base + 4u] : 0.0f)) : neg_inf_f();
            v5 = (base + 5u < n_exp) ? (lr[base + 5u] + (bias ? bias[base + 5u] : 0.0f)) : neg_inf_f();
            v6 = (base + 6u < n_exp) ? (lr[base + 6u] + (bias ? bias[base + 6u] : 0.0f)) : neg_inf_f();
            v7 = (base + 7u < n_exp) ? (lr[base + 7u] + (bias ? bias[base + 7u] : 0.0f)) : neg_inf_f();
        }}
        if (pre_sm) {{
            if (base + 0u < n_exp) v0 *= f0;
            if (base + 1u < n_exp) v1 *= f0;
            if (base + 2u < n_exp) v2 *= f0;
            if (base + 3u < n_exp) v3 *= f0;
            if (base + 4u < n_exp) v4 *= f0;
            if (base + 5u < n_exp) v5 *= f0;
            if (base + 6u < n_exp) v6 *= f0;
            if (base + 7u < n_exp) v7 *= f0;
            float m01 = v0 > v1 ? v0 : v1, m23 = v2 > v3 ? v2 : v3;
            float m45 = v4 > v5 ? v4 : v5, m67 = v6 > v7 ? v6 : v7;
            float lmax = (m01 > m23 ? m01 : m23), rmax = (m45 > m67 ? m45 : m67);
            float gmax = w12_23_warp_max_dpp_(lmax > rmax ? lmax : rmax);
            float e0 = (base + 0u < n_exp && v0 > neg_inf_f()) ? fast_expf_(v0 - gmax) : 0.0f;
            float e1 = (base + 1u < n_exp && v1 > neg_inf_f()) ? fast_expf_(v1 - gmax) : 0.0f;
            float e2 = (base + 2u < n_exp && v2 > neg_inf_f()) ? fast_expf_(v2 - gmax) : 0.0f;
            float e3 = (base + 3u < n_exp && v3 > neg_inf_f()) ? fast_expf_(v3 - gmax) : 0.0f;
            float e4 = (base + 4u < n_exp && v4 > neg_inf_f()) ? fast_expf_(v4 - gmax) : 0.0f;
            float e5 = (base + 5u < n_exp && v5 > neg_inf_f()) ? fast_expf_(v5 - gmax) : 0.0f;
            float e6 = (base + 6u < n_exp && v6 > neg_inf_f()) ? fast_expf_(v6 - gmax) : 0.0f;
            float e7 = (base + 7u < n_exp && v7 > neg_inf_f()) ? fast_expf_(v7 - gmax) : 0.0f;
            float gsum = w12_23_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
            float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            v0 = (base + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
            v1 = (base + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
            v2 = (base + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
            v3 = (base + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
            v4 = (base + 4u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
            v5 = (base + 5u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
            v6 = (base + 6u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
            v7 = (base + 7u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();
        }}
        float lm = v0; u32 li = base;
        if (v1 > lm) {{ lm = v1; li = base + 1u; }}
        if (v2 > lm) {{ lm = v2; li = base + 2u; }}
        if (v3 > lm) {{ lm = v3; li = base + 3u; }}
        if (v4 > lm) {{ lm = v4; li = base + 4u; }}
        if (v5 > lm) {{ lm = v5; li = base + 5u; }}
        if (v6 > lm) {{ lm = v6; li = base + 6u; }}
        if (v7 > lm) {{ lm = v7; li = base + 7u; }}
        float out_v = 0.0f; u32 out_i = 0u;
        for (u32 t = 0u; t < k_top; ++t) {{
            float gbv = w12_23_warp_max_dpp_(lm);
            u32 mask = (u32)__builtin_amdgcn_ballot_w32(lm == gbv);
            u32 win_lane = mask ? (u32)__builtin_ctz(mask) : 0u;
            u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
            if (bi >= n_exp) bi = t % n_exp;
            if (lane == t) {{ out_v = gbv; out_i = bi; }}
            if (lane == win_lane && base < n_exp) {{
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
                if (v1 > lm) {{ lm = v1; li = base + 1u; }}
                if (v2 > lm) {{ lm = v2; li = base + 2u; }}
                if (v3 > lm) {{ lm = v3; li = base + 3u; }}
                if (v4 > lm) {{ lm = v4; li = base + 4u; }}
                if (v5 > lm) {{ lm = v5; li = base + 5u; }}
                if (v6 > lm) {{ lm = v6; li = base + 6u; }}
                if (v7 > lm) {{ lm = v7; li = base + 7u; }}
            }}
        }}
        if (pre_sm) {{
            float gv = (lane < k_top && out_v > neg_inf_f()) ? out_v : 0.0f;
            float psum = w12_23_warp_sum_dpp_(gv);
            float denom = psum;
            if (denom < f1) denom = f1;
            if (denom > f2) denom = f2;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            if (lane < k_top) {{ ir[lane] = (i32)out_i; pr[lane] = gv * inv; }}
        }} else {{
            float sv = (lane < k_top) ? (out_v * f0) : neg_inf_f();
            float km = w12_23_warp_max_dpp_(sv);
            float ke = (lane < k_top && sv > neg_inf_f()) ? fast_expf_(sv - km) : 0.0f;
            float ks = w12_23_warp_sum_dpp_(ke);
            float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
            if (lane < k_top) {{ ir[lane] = (i32)out_i; pr[lane] = ke * kinv; }}
        }}
        return;
    }}

    if (op == 2u) {{
        // k_add_softplus_mul_f32: p0=a, p1=b, p2=c, d0=dst, u0=n, u1=b_ne0, u2=c_ne0
        const u32 i = WG_X() * 256u + tid;
        if (i >= u0) return;
        float x = ((w14a_cf32_p)p0)[i] + ((w14a_cf32_p)p1)[i % u1];
        float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
        ((w14a_f32_p)d0)[i] = sp * ((w14a_cf32_p)p2)[i % u2];
        return;
    }}

    if (op == 3u) {{
        // k_add_multi_f32_v4: p0..p7=s0..s7, d0=dst, u0=n, u1=cnt
        const u32 i = WG_X() * 256u + tid;
        if (i * 4u >= u0) return;
        f32x4 sum = ((w14a_cf32x4_p)p0)[i] + ((w14a_cf32x4_p)p1)[i] + ((w14a_cf32x4_p)p2)[i];
        if (u1 > 3u) sum += ((w14a_cf32x4_p)p3)[i];
        if (u1 > 4u) sum += ((w14a_cf32x4_p)p4)[i];
        if (u1 > 5u) sum += ((w14a_cf32x4_p)p5)[i];
        if (u1 > 6u) sum += ((w14a_cf32x4_p)p6)[i];
        if (u1 > 7u) sum += ((w14a_cf32x4_p)p7)[i];
        ((w14a_f32x4_p)d0)[i] = sum;
        return;
    }}

    if (op == 4u) {{
        // k_rms_norm_mul_gate_pack_bf16:
        // p0=src, p1=w, p2=z, d0=dst(opt), d1=b_pad
        // u0=ne0, u1=ne1, u2=ne2, u3=ne3, u4=k_pad, u5=umode, f0=eps
        // s0..s2=nb1..3, s3..s5=w_nb1..3, s6..s8=z_nb1..3, s9..s11=d_nb1..3, s12=pad_nb1
        const u32 row  = WG_X() * 8u + wid;
        const u64 rows = (u64)u1 * u2 * u3;
        if ((u64)row >= rows) return;
        const u32 i1 = row % u1, tmp = row / u1, i2 = tmp % u2, i3 = tmp / u2;
        w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        w14a_cf32x4_p zp = (w14a_cf32x4_p)(p2 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8);
        w14a_f32x4_p  dp = d0 ? (w14a_f32x4_p)(d0 + (u64)i1*s9 + (u64)i2*s10 + (u64)i3*s11) : 0;
        const u32 k_row = i2 + i3 * u2;
        w14a_u32x2_p bp = (w14a_u32x2_p)(d1 + (u64)k_row * s12 + (u64)(i1 * u0) * 2u);
        const u32 n4 = u0 >> 2;
        const bool is_f16 = (u5 & 2u) != 0u;
        const u32 gop = u5 & 1u;
        #define W12_GATE_(Z_, U_) ((U_) == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
        #define W12_PACK4_(V_) (is_f16 ? (u32x2){{pack_f16x2_((V_)[0], (V_)[1]), pack_f16x2_((V_)[2], (V_)[3])}} : (u32x2){{pack_bf16x2_((V_)[0], (V_)[1]), pack_bf16x2_((V_)[2], (V_)[3])}})
        if (n4 <= 32u) {{
            f32x4 v  = (lane < n4) ? sp[lane] : (f32x4){{0,0,0,0}};
            f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){{0,0,0,0}};
            f32x4 zv = (lane < n4) ? zp[lane] : (f32x4){{0,0,0,0}};
            float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
            float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
            if (lane < n4) {{
                f32x4 ov = {{
                    v[0]*scale*wv[0]*W12_GATE_(zv[0], gop), v[1]*scale*wv[1]*W12_GATE_(zv[1], gop),
                    v[2]*scale*wv[2]*W12_GATE_(zv[2], gop), v[3]*scale*wv[3]*W12_GATE_(zv[3], gop)}};
                if (dp) dp[lane] = ov;
                bp[lane] = W12_PACK4_(ov);
            }}
        }} else if (n4 <= 64u) {{
            f32x4 v0 = sp[lane], w0 = wp[lane], z0 = zp[lane];
            f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){{0,0,0,0}};
            f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){{0,0,0,0}};
            f32x4 z1 = (lane + 32u < n4) ? zp[lane + 32u] : (f32x4){{0,0,0,0}};
            float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                      + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
            float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
            f32x4 o0 = {{
                v0[0]*scale*w0[0]*W12_GATE_(z0[0], gop), v0[1]*scale*w0[1]*W12_GATE_(z0[1], gop),
                v0[2]*scale*w0[2]*W12_GATE_(z0[2], gop), v0[3]*scale*w0[3]*W12_GATE_(z0[3], gop)}};
            if (dp) dp[lane] = o0;
            bp[lane] = W12_PACK4_(o0);
            if (lane + 32u < n4) {{
                f32x4 o1 = {{
                    v1[0]*scale*w1[0]*W12_GATE_(z1[0], gop), v1[1]*scale*w1[1]*W12_GATE_(z1[1], gop),
                    v1[2]*scale*w1[2]*W12_GATE_(z1[2], gop), v1[3]*scale*w1[3]*W12_GATE_(z1[3], gop)}};
                if (dp) dp[lane + 32u] = o1;
                bp[lane + 32u] = W12_PACK4_(o1);
            }}
        }} else {{
            float sum = 0.0f;
            for (u32 i4 = lane; i4 < n4; i4 += 32u) {{ f32x4 v = sp[i4]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }}
            float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
            for (u32 i4 = lane; i4 < n4; i4 += 32u) {{
                f32x4 v = sp[i4], wv = wp[i4], zv = zp[i4];
                f32x4 ov = {{
                    v[0]*scale*wv[0]*W12_GATE_(zv[0], gop), v[1]*scale*wv[1]*W12_GATE_(zv[1], gop),
                    v[2]*scale*wv[2]*W12_GATE_(zv[2], gop), v[3]*scale*wv[3]*W12_GATE_(zv[3], gop)}};
                if (dp) dp[i4] = ov;
                bp[i4] = W12_PACK4_(ov);
            }}
        }}
        if (i1 + 1u == u1 && u4 > u0 * u1) {{
            const u32 k_base = u0 * u1;
            for (u32 kk = k_base + lane * 4u; kk < u4; kk += 128u) {{
                *(w14a_u32x2_p)(d1 + (u64)k_row * s12 + (u64)kk * 2u) = (u32x2){{0u, 0u}};
            }}
        }}
        #undef W12_PACK4_
        #undef W12_GATE_
        return;
    }}

    if (op == 5u) {{
        // k_splitk_reduce_scale_silu_f32:
        // p0=scratch, d0=scale_dst, d1=silu_dst, u0=n, u1=m, u2=silu_n, u3=split_k, f0=sc, f1=bias, s0=scale_nb1, s1=silu_nb1
        const u64 idx = (u64)WG_X() * 256u + tid;
        const u64 plane = (u64)u0 * u1;
        if (idx >= plane) return;
        w14a_cf32_p sp = (w14a_cf32_p)p0;
        float acc = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 sk = 0u; sk < u3; ++sk) acc += sp[(u64)sk * plane + idx];
        const float val = acc * f0 + f1;
        const u32 tok = (u32)(idx / u0);
        const u32 col = (u32)(idx - (u64)tok * u0);
        *(w14a_f32_p)(d0 + (u64)tok * s0 + (u64)col * 4u) = val;
        if (col < u2) *(w14a_f32_p)(d1 + (u64)tok * s1 + (u64)col * 4u) = val * fast_rcpf_(1.0f + fast_expf_(-val));
        return;
    }}

    if (op == 6u) {{
        // k_gdn_beta_alpha_act_f32:
        // p0=ba_in, p1=dt_bias, p2=a_log, d0=beta_dst, d1=gate_dst
        // u0=n_half, u1=m, u2=b_n, u3=c_n, u4=beta_first, s0=ba_nb1, s1=beta_nb1, s2=gate_nb1
        const u64 idx = (u64)WG_X() * 256u + tid;
        const u64 tot = (u64)u0 * u1;
        if (idx >= tot) return;
        const u32 t = (u32)(idx / u0);
        const u32 h = (u32)(idx - (u64)t * u0);
        w14a_cf32_p row_p = (w14a_cf32_p)(p0 + (u64)t * s0);
        const float b_raw = row_p[u4 ? h : (h + u0)];
        const float a_raw = row_p[u4 ? (h + u0) : h];
        const float dt = ((w14a_cf32_p)p1)[h % u2];
        const float al = ((w14a_cf32_p)p2)[h % u3];
        *(w14a_f32_p)(d0 + (u64)t * s1 + (u64)h * 4u) = fast_rcpf_(1.0f + fast_expf_(-b_raw));
        *(w14a_f32_p)(d1 + (u64)t * s2 + (u64)h * 4u) = softplusf_(a_raw + dt) * al;
        return;
    }}

    if (op == 7u) {{
        // k_norm_mul_add_f32_v4_256:
        // p0=src, p1=w, p2=b(opt), d0=dst
        // u0=ne0, u1=ne1, u2=ne2, u3=ne3, u4=m_ne1, u5=sh_ne1, u6=m_ne2, u7=sh_ne2, u8=kfd_slc
        // f0=eps, f1=inv_ne0; s0..s2=nb1..3, s3..s5=w_nb1..3, s6..s8=b_nb1..3, s9..s11=d_nb1..3
        __attribute__((address_space(3))) float * lds_w = lds_f;
        __attribute__((address_space(3))) float * lds_v = lds_f + 8u;
        const u32 row  = WG_X();
        const u32 rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 i1, i2, i3;
        u32 tmp = w14a_divmod_u32_(row, u1, u4, u5, &i1);
        i3      = w14a_divmod_u32_(tmp, u2, u6, u7, &i2);
        w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        w14a_cf32x4_p bp = p2 ? (w14a_cf32x4_p)(p2 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8) : 0;
        w14a_f32x4_p  dp = (w14a_f32x4_p)(d0 + (u64)i1*s9 + (u64)i2*s10 + (u64)i3*s11);
        const u32 n4 = u0 >> 2;
        const float eps = f0, inv_ne0 = f1;
        if (__builtin_expect(u8 == 0u, 1)) {{
{_ln256_inner("w14a_ld_f32x4_ca_", "w14a_st_f32x4_ca_")}
        }} else {{
{_ln256_inner("w14a_ld_f32x4_nt_", "w14a_st_f32x4_nt_")}
        }}
        return;
    }}

    if (op == 8u) {{
        // k_norm_mul_add_f32_v4_32 (8 rows/WG, bx=256): same args as op 7
        const u32 row  = WG_X() * 8u + wid;
        const u32 rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 i1, i2, i3;
        u32 tmp = w14a_divmod_u32_(row, u1, u4, u5, &i1);
        i3      = w14a_divmod_u32_(tmp, u2, u6, u7, &i2);
        w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        w14a_cf32x4_p bp = p2 ? (w14a_cf32x4_p)(p2 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8) : 0;
        w14a_f32x4_p  dp = (w14a_f32x4_p)(d0 + (u64)i1*s9 + (u64)i2*s10 + (u64)i3*s11);
        const u32 n4 = u0 >> 2;
        const float eps = f0, inv_ne0 = f1;
        if (n4 <= 32u) {{
            f32x4 v = (lane < n4) ? sp[lane] : (f32x4){{0,0,0,0}};
            float mean = w12_23_warp_sum_dpp_(v[0] + v[1] + v[2] + v[3]) * inv_ne0;
            f32x4 d = (lane < n4) ? (v - mean) : (f32x4){{0,0,0,0}};
            float var = w12_23_warp_sum_dpp_(d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3]) * inv_ne0;
            float inv = fast_rsqrtf_(var + eps);
            if (lane < n4) {{ f32x4 o = d * (wp[lane] * inv); if (bp) o += bp[lane]; dp[lane] = o; }}
            return;
        }}
        if (n4 <= 64u) {{
            f32x4 v0 = sp[lane];
            f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){{0,0,0,0}};
            float mean = w12_23_warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])) * inv_ne0;
            f32x4 d0 = v0 - mean, d1 = (lane + 32u < n4) ? (v1 - mean) : (f32x4){{0,0,0,0}};
            float var = w12_23_warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                                    + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]) * inv_ne0;
            float inv = fast_rsqrtf_(var + eps);
            f32x4 o0 = d0 * (wp[lane] * inv); if (bp) o0 += bp[lane]; dp[lane] = o0;
            if (lane + 32u < n4) {{ f32x4 o1 = d1 * (wp[lane + 32u] * inv); if (bp) o1 += bp[lane + 32u]; dp[lane + 32u] = o1; }}
            return;
        }}
        float sum = 0.0f;
        for (u32 i = lane; i < n4; i += 32u) {{ f32x4 v = sp[i]; sum += v[0]+v[1]+v[2]+v[3]; }}
        float mean = w12_23_warp_sum_dpp_(sum) * inv_ne0;
        float var = 0.0f;
        for (u32 i = lane; i < n4; i += 32u) {{ f32x4 d = sp[i] - mean; var += d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+d[3]*d[3]; }}
        float inv = fast_rsqrtf_(w12_23_warp_sum_dpp_(var) * inv_ne0 + eps);
        for (u32 i = lane; i < n4; i += 32u) {{ f32x4 o = (sp[i] - mean) * (wp[i] * inv); if (bp) o += bp[i]; dp[i] = o; }}
        return;
    }}

    if (op == 9u) {{
        // k_norm_mul_add_pack_f32_v4_256:
        // p0=src, p1=w, p2=b(opt), d0=dst(opt), d1=b_pad
        // u0=ne0, u1=m, u2=k_pad, u3=pack_fmt, f0=eps, f1=inv_ne0
        // s0=nb1, s1=w_nb1, s2=b_nb1, s3=d_nb1, s4=pad_nb1
        __attribute__((address_space(3))) float * lds_w = lds_f;
        __attribute__((address_space(3))) float * lds_v = lds_f + 8u;
        const u32 row = WG_X();
        if (row >= u1) return;
        w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)row * s0);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)row * s1);
        w14a_cf32x4_p bp = p2 ? (w14a_cf32x4_p)(p2 + (u64)row * s2) : 0;
        w14a_f32x4_p  dp = d0 ? (w14a_f32x4_p)(d0 + (u64)row * s3) : 0;
        w14a_u32x2_p  pp = (w14a_u32x2_p)(d1 + (u64)row * s4);
        const u32 n4 = u0 >> 2, kp4 = u2 >> 2;
        if (n4 <= 1024u) {{
            f32x4 v0 = (tid < n4)        ? sp[tid]        : (f32x4){{0,0,0,0}};
            f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){{0,0,0,0}};
            f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){{0,0,0,0}};
            f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){{0,0,0,0}};
            float ws = w12_23_warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
                                   + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]));
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float mean = w12_23_lds8_sum_(lds_w) * f1;
            f32x4 d0v = (tid < n4)        ? (v0 - mean) : (f32x4){{0,0,0,0}};
            f32x4 d1v = (tid + 256u < n4) ? (v1 - mean) : (f32x4){{0,0,0,0}};
            f32x4 d2v = (tid + 512u < n4) ? (v2 - mean) : (f32x4){{0,0,0,0}};
            f32x4 d3v = (tid + 768u < n4) ? (v3 - mean) : (f32x4){{0,0,0,0}};
            float wv = w12_23_warp_sum_dpp_(d0v[0]*d0v[0]+d0v[1]*d0v[1]+d0v[2]*d0v[2]+d0v[3]*d0v[3]
                                   + d1v[0]*d1v[0]+d1v[1]*d1v[1]+d1v[2]*d1v[2]+d1v[3]*d1v[3]
                                   + d2v[0]*d2v[0]+d2v[1]*d2v[1]+d2v[2]*d2v[2]+d2v[3]*d2v[3]
                                   + d3v[0]*d3v[0]+d3v[1]*d3v[1]+d3v[2]*d3v[2]+d3v[3]*d3v[3]);
            if (lane == 0u) lds_v[wid] = wv;
            BARRIER();
            float inv = fast_rsqrtf_((lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * f1 + f0);
            #define W14A_LN_EMIT_(IDX_, DV_) do {{ \
                if ((IDX_) < n4) {{ \
                    f32x4 o_ = (DV_) * (wp[(IDX_)] * inv); \
                    if (bp) o_ += bp[(IDX_)]; \
                    if (dp) dp[(IDX_)] = o_; \
                    pp[(IDX_)] = w14a_pack_f32x4_(o_, u3); \
                }} \
            }} while (0)
            W14A_LN_EMIT_(tid, d0v); W14A_LN_EMIT_(tid + 256u, d1v);
            W14A_LN_EMIT_(tid + 512u, d2v); W14A_LN_EMIT_(tid + 768u, d3v);
            #undef W14A_LN_EMIT_
        }} else {{
            float sum = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{ f32x4 v = sp[i]; sum += v[0]+v[1]+v[2]+v[3]; }}
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float mean = w12_23_lds8_sum_(lds_w) * f1;
            float var = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{ f32x4 d = sp[i] - mean; var += d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+d[3]*d[3]; }}
            float wv = w12_23_warp_sum_dpp_(var);
            if (lane == 0u) lds_v[wid] = wv;
            BARRIER();
            float inv = fast_rsqrtf_((lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * f1 + f0);
            for (u32 i = tid; i < n4; i += 256u) {{
                f32x4 o = (sp[i] - mean) * (wp[i] * inv);
                if (bp) o += bp[i];
                if (dp) dp[i] = o;
                pp[i] = w14a_pack_f32x4_(o, u3);
            }}
        }}
        for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){{0u, 0u}};
        return;
    }}

    if (op == 10u) {{
        // k_rms_norm_mul_pack_f32_v4_256:
        // p0=src, p1=w, d0=dst(opt), d1=b_pad
        // u0=ne0, u1=m, u2=k_pad, u3=pack_fmt, f0=eps, f1=inv_ne0
        // s0=nb1, s1=w_nb1, s2=d_nb1, s3=pad_nb1
        __attribute__((address_space(3))) float * lds_w = lds_f;
        const u32 row = WG_X();
        if (row >= u1) return;
        w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)row * s0);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)row * s1);
        w14a_f32x4_p  dp = d0 ? (w14a_f32x4_p)(d0 + (u64)row * s2) : 0;
        w14a_u32x2_p  pp = (w14a_u32x2_p)(d1 + (u64)row * s3);
        const u32 n4 = u0 >> 2, kp4 = u2 >> 2;
        if (n4 <= 1024u) {{
            f32x4 v0 = (tid < n4)        ? sp[tid]        : (f32x4){{0,0,0,0}};
            f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){{0,0,0,0}};
            f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){{0,0,0,0}};
            f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){{0,0,0,0}};
            float ws = w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                                   + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                                   + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                                   + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
            #define W14A_RN_EMIT_(IDX_, VV_) do {{ \
                if ((IDX_) < n4) {{ \
                    f32x4 o_ = (VV_) * (wp[(IDX_)] * inv); \
                    if (dp) dp[(IDX_)] = o_; \
                    pp[(IDX_)] = w14a_pack_f32x4_(o_, u3); \
                }} \
            }} while (0)
            W14A_RN_EMIT_(tid, v0); W14A_RN_EMIT_(tid + 256u, v1);
            W14A_RN_EMIT_(tid + 512u, v2); W14A_RN_EMIT_(tid + 768u, v3);
            #undef W14A_RN_EMIT_
        }} else {{
            float sum = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{ f32x4 v = sp[i]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }}
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
            for (u32 i = tid; i < n4; i += 256u) {{
                f32x4 o = sp[i] * (wp[i] * inv);
                if (dp) dp[i] = o;
                pp[i] = w14a_pack_f32x4_(o, u3);
            }}
        }}
        for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){{0u, 0u}};
        return;
    }}

    if (op == 11u) {{
        // k_add_rms_norm_mul_pack_f32_v4_256:
        // p0=a, p1=b, p2=w, d0=h_dst(opt), d1=n_dst(opt), d2=b_pad
        // u0=ne0, u1=m, u2=k_pad, u3=pack_fmt, f0=eps, f1=inv_ne0
        // s0=a_nb1, s1=b_nb1, s2=w_nb1, s3=h_nb1, s4=n_nb1, s5=pad_nb1
        __attribute__((address_space(3))) float * lds_w = lds_f;
        const u32 row = WG_X();
        if (row >= u1) return;
        w14a_cf32x4_p ap = (w14a_cf32x4_p)(p0 + (u64)row * s0);
        w14a_cf32x4_p bp = (w14a_cf32x4_p)(p1 + (u64)row * s1);
        w14a_cf32x4_p wp = (w14a_cf32x4_p)(p2 + (u64)row * s2);
        w14a_f32x4_p  hp = d0 ? (w14a_f32x4_p)(d0 + (u64)row * s3) : 0;
        w14a_f32x4_p  np = d1 ? (w14a_f32x4_p)(d1 + (u64)row * s4) : 0;
        w14a_u32x2_p  pp = (w14a_u32x2_p)(d2 + (u64)row * s5);
        const u32 n4 = u0 >> 2, kp4 = u2 >> 2;
        if (n4 <= 1024u) {{
            f32x4 h0 = (tid < n4)        ? (ap[tid]        + bp[tid])        : (f32x4){{0,0,0,0}};
            f32x4 h1 = (tid + 256u < n4) ? (ap[tid + 256u] + bp[tid + 256u]) : (f32x4){{0,0,0,0}};
            f32x4 h2 = (tid + 512u < n4) ? (ap[tid + 512u] + bp[tid + 512u]) : (f32x4){{0,0,0,0}};
            f32x4 h3 = (tid + 768u < n4) ? (ap[tid + 768u] + bp[tid + 768u]) : (f32x4){{0,0,0,0}};
            if (hp) {{
                if (tid < n4)        hp[tid]        = h0;
                if (tid + 256u < n4) hp[tid + 256u] = h1;
                if (tid + 512u < n4) hp[tid + 512u] = h2;
                if (tid + 768u < n4) hp[tid + 768u] = h3;
            }}
            float ws = w12_23_warp_sum_dpp_(h0[0]*h0[0]+h0[1]*h0[1]+h0[2]*h0[2]+h0[3]*h0[3]
                                   + h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]+h1[3]*h1[3]
                                   + h2[0]*h2[0]+h2[1]*h2[1]+h2[2]*h2[2]+h2[3]*h2[3]
                                   + h3[0]*h3[0]+h3[1]*h3[1]+h3[2]*h3[2]+h3[3]*h3[3]);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
            #define W14A_ARN_EMIT_(IDX_, HV_) do {{ \
                if ((IDX_) < n4) {{ \
                    f32x4 o_ = (HV_) * (wp[(IDX_)] * inv); \
                    if (np) np[(IDX_)] = o_; \
                    pp[(IDX_)] = w14a_pack_f32x4_(o_, u3); \
                }} \
            }} while (0)
            W14A_ARN_EMIT_(tid, h0); W14A_ARN_EMIT_(tid + 256u, h1);
            W14A_ARN_EMIT_(tid + 512u, h2); W14A_ARN_EMIT_(tid + 768u, h3);
            #undef W14A_ARN_EMIT_
        }} else {{
            float sum = 0.0f;
            for (u32 i = tid; i < n4; i += 256u) {{
                f32x4 h = ap[i] + bp[i];
                if (hp) hp[i] = h;
                sum += h[0]*h[0] + h[1]*h[1] + h[2]*h[2] + h[3]*h[3];
            }}
            float ws = w12_23_warp_sum_dpp_(sum);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
            for (u32 i = tid; i < n4; i += 256u) {{
                f32x4 h = hp ? hp[i] : (ap[i] + bp[i]);
                f32x4 o = h * (wp[i] * inv);
                if (np) np[i] = o;
                pp[i] = w14a_pack_f32x4_(o, u3);
            }}
        }}
        for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){{0u, 0u}};
        return;
    }}

    if (op == 12u) {{
        // k_add_bias_act_f32_v4 (bx=128):
        // p0=a, p1=bias, d0=dst, u0=ne0, u1=ne1, u2=ne2, u3=ne3, u4=act_op
        // s0..s2=a_nb1..3, s3..s5=d_nb1..3
        const u32 c4   = WG_X() * 128u + tid;
        const u32 n4   = u0 >> 2;
        const u32 r0   = WG_Y() * 4u;
        const u32 rows = u1 * u2 * u3;
        if (c4 >= n4 || r0 >= rows) return;
        const u64 col_b = (u64)c4 * 16u;
        const f32x4 bv = *(w14a_cf32x4_p)(p1 + col_b);
        if (u2 == 1u && u3 == 1u) {{
            if (r0 + 3u < u1) {{
                w14a_cptr_t ap0 = p0 + (u64)r0 * s0 + col_b;
                w14a_ptr_t  dp0 = d0 + (u64)r0 * s3 + col_b;
                f32x4 x0 = *(w14a_cf32x4_p)(ap0);
                f32x4 x1 = *(w14a_cf32x4_p)(ap0 + s0);
                f32x4 x2 = *(w14a_cf32x4_p)(ap0 + s0 * 2u);
                f32x4 x3 = *(w14a_cf32x4_p)(ap0 + s0 * 3u);
                *(w14a_f32x4_p)(dp0)           = w14a_act_f32x4_(x0 + bv, u4);
                *(w14a_f32x4_p)(dp0 + s3)      = w14a_act_f32x4_(x1 + bv, u4);
                *(w14a_f32x4_p)(dp0 + s3 * 2u) = w14a_act_f32x4_(x2 + bv, u4);
                *(w14a_f32x4_p)(dp0 + s3 * 3u) = w14a_act_f32x4_(x3 + bv, u4);
            }} else {{
                for (u32 k = 0u; k < 4u && (r0 + k) < u1; ++k) {{
                    f32x4 x = *(w14a_cf32x4_p)(p0 + (u64)(r0 + k) * s0 + col_b);
                    *(w14a_f32x4_p)(d0 + (u64)(r0 + k) * s3 + col_b) = w14a_act_f32x4_(x + bv, u4);
                }}
            }}
            return;
        }}
        for (u32 k = 0u; k < 4u && (r0 + k) < rows; ++k) {{
            u32 rw = r0 + k;
            u32 i1 = rw % u1; u32 rt = rw / u1; u32 i2 = rt % u2; u32 i3 = rt / u2;
            f32x4 x = *(w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2 + col_b);
            *(w14a_f32x4_p)(d0 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5 + col_b) = w14a_act_f32x4_(x + bv, u4);
        }}
        return;
    }}

    if (op == 13u) {{
        // k_add_bias_act_pack_f32_v4 (bx=128):
        // p0=a, p1=bias, d0=dst(opt), d1=b_pad
        // u0=ne0, u1=k_pad, u2=m, u3=act_op, u4=pack_fmt, s0=a_nb1, s1=d_nb1, s2=pad_nb1
        const u32 c4  = WG_X() * 128u + tid;
        const u32 kp4 = u1 >> 2;
        const u32 r0  = WG_Y() * 4u;
        if (c4 >= kp4 || r0 >= u2) return;
        const u32 n4  = u0 >> 2;
        const u64 col_b = (u64)c4 * 16u;
        const u64 pad_c = (u64)c4 * 8u;
        if (c4 < n4) {{
            const f32x4 bv = *(w14a_cf32x4_p)(p1 + col_b);
            for (u32 k = 0u; k < 4u && (r0 + k) < u2; ++k) {{
                u32 rw = r0 + k;
                f32x4 x = *(w14a_cf32x4_p)(p0 + (u64)rw * s0 + col_b);
                f32x4 y = w14a_act_f32x4_(x + bv, u3);
                if (d0) *(w14a_f32x4_p)(d0 + (u64)rw * s1 + col_b) = y;
                *(w14a_u32x2_p)(d1 + (u64)rw * s2 + pad_c) = w14a_pack_f32x4_(y, u4);
            }}
        }} else {{
            for (u32 k = 0u; k < 4u && (r0 + k) < u2; ++k) {{
                *(w14a_u32x2_p)(d1 + (u64)(r0 + k) * s2 + pad_c) = (u32x2){{0u, 0u}};
            }}
        }}
        return;
    }}

    if (op == 14u) {{
        // k_add_bias_res_f32_v4 (bx=128):
        // p0=a, p1=bias, p2=res, d0=dst, u0=ne0, u1=ne1, u2=ne2, u3=ne3
        // s0..s2=a_nb1..3, s3..s5=r_nb1..3, s6..s8=d_nb1..3
        const u32 c4   = WG_X() * 128u + tid;
        const u32 n4   = u0 >> 2;
        const u32 r0   = WG_Y() * 4u;
        const u32 rows = u1 * u2 * u3;
        if (c4 >= n4 || r0 >= rows) return;
        const u64 col_b = (u64)c4 * 16u;
        const f32x4 bv = *(w14a_cf32x4_p)(p1 + col_b);
        if (u2 == 1u && u3 == 1u) {{
            if (r0 + 3u < u1) {{
                w14a_cptr_t ap0 = p0 + (u64)r0 * s0 + col_b;
                w14a_cptr_t rp0 = p2 + (u64)r0 * s3 + col_b;
                w14a_ptr_t  dp0 = d0 + (u64)r0 * s6 + col_b;
                *(w14a_f32x4_p)(dp0)           = (*(w14a_cf32x4_p)(ap0)           + bv) + *(w14a_cf32x4_p)(rp0);
                *(w14a_f32x4_p)(dp0 + s6)      = (*(w14a_cf32x4_p)(ap0 + s0)      + bv) + *(w14a_cf32x4_p)(rp0 + s3);
                *(w14a_f32x4_p)(dp0 + s6 * 2u) = (*(w14a_cf32x4_p)(ap0 + s0 * 2u) + bv) + *(w14a_cf32x4_p)(rp0 + s3 * 2u);
                *(w14a_f32x4_p)(dp0 + s6 * 3u) = (*(w14a_cf32x4_p)(ap0 + s0 * 3u) + bv) + *(w14a_cf32x4_p)(rp0 + s3 * 3u);
            }} else {{
                for (u32 k = 0u; k < 4u && (r0 + k) < u1; ++k) {{
                    f32x4 x = *(w14a_cf32x4_p)(p0 + (u64)(r0 + k) * s0 + col_b);
                    f32x4 r = *(w14a_cf32x4_p)(p2 + (u64)(r0 + k) * s3 + col_b);
                    *(w14a_f32x4_p)(d0 + (u64)(r0 + k) * s6 + col_b) = (x + bv) + r;
                }}
            }}
            return;
        }}
        for (u32 k = 0u; k < 4u && (r0 + k) < rows; ++k) {{
            u32 rw = r0 + k;
            u32 i1 = rw % u1; u32 rt = rw / u1; u32 i2 = rt % u2; u32 i3 = rt / u2;
            f32x4 x = *(w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2 + col_b);
            f32x4 r = *(w14a_cf32x4_p)(p2 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5 + col_b);
            *(w14a_f32x4_p)(d0 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8 + col_b) = (x + bv) + r;
        }}
        return;
    }}

    if (op == 15u) {{
        // k_conv_state_ssm_bias_silu_f32_nt1 (bx=64):
        // p0=state_in, p1=x_in, p2=coef, p3=bias(opt), d0=state_dst, d1=dst
        // u0=nr, u1=ns, u2=apply_silu
        // s0=si_nb0, s1=si_nb1, s2=si_nb2, s3=x_nb1, s4=x_nb2, s5=c_nb1, s6=sd_nb0, s7=sd_nb1, s8=sd_nb2, s9=d_nb2
        const u32 base_ch = WG_X() * 64u;
        const u32 i0 = base_ch + tid;
        const u32 i3 = WG_Y();
        if (i3 >= u1) return;
        w14a_cf32_p bias = (w14a_cf32_p)p3;
        w14a_cptr_t si_seq = p0 + (u64)i3 * s2;
        w14a_ptr_t  sd_seq = d0 + (u64)i3 * s8;
        if (base_ch + 64u <= u0 && s0 == 4u && s1 == 12u && s6 == 4u && s7 == 12u &&
            s5 == 16u && ((((u64)si_seq | (u64)sd_seq | (u64)p2) & 15u) == 0u)) {{
            if (tid < 48u) {{
                ((__attribute__((address_space(3))) f32x4 *)lds_f)[tid] =
                    ((w14a_cf32x4_p)(si_seq + (u64)base_ch * 12u))[tid];
            }}
            BARRIER();
            const float st0 = lds_f[tid * 3u + 0u], st1 = lds_f[tid * 3u + 1u], st2 = lds_f[tid * 3u + 2u];
            const float st3 = *(w14a_cf32_p)(p1 + (u64)i0 * s3 + (u64)i3 * s4);
            const f32x4 cv  = *(w14a_cf32x4_p)(p2 + (u64)i0 * 16u);
            lds_f[tid * 3u + 0u] = st1; lds_f[tid * 3u + 1u] = st2; lds_f[tid * 3u + 2u] = st3;
            float sum = st0 * cv[0] + st1 * cv[1] + st2 * cv[2] + st3 * cv[3];
            if (bias) sum += bias[i0];
            if (u2) sum = sum * fast_rcpf_(1.0f + fast_expf_(-sum));
            ((w14a_f32_p)(d1 + (u64)i3 * s9))[i0] = sum;
            BARRIER();
            if (tid < 48u) {{
                ((w14a_f32x4_p)(sd_seq + (u64)base_ch * 12u))[tid] =
                    ((__attribute__((address_space(3))) f32x4 *)lds_f)[tid];
            }}
            return;
        }}
        if (i0 >= u0) return;
        w14a_cptr_t sip = si_seq + (u64)i0 * s1;
        float st0 = *(w14a_cf32_p)(sip + 0u * s0);
        float st1 = *(w14a_cf32_p)(sip + 1u * s0);
        float st2 = *(w14a_cf32_p)(sip + 2u * s0);
        float st3 = *(w14a_cf32_p)(p1 + (u64)i0 * s3 + (u64)i3 * s4);
        w14a_ptr_t sdp = sd_seq + (u64)i0 * s7;
        *(w14a_f32_p)(sdp + 0u * s6) = st1;
        *(w14a_f32_p)(sdp + 1u * s6) = st2;
        *(w14a_f32_p)(sdp + 2u * s6) = st3;
        w14a_cf32_p cp = (w14a_cf32_p)(p2 + (u64)i0 * s5);
        float sum = st0 * cp[0] + st1 * cp[1] + st2 * cp[2] + st3 * cp[3];
        if (bias) sum += bias[i0];
        if (u2) sum = sum * fast_rcpf_(1.0f + fast_expf_(-sum));
        ((w14a_f32_p)(d1 + (u64)i3 * s9))[i0] = sum;
        return;
    }}

    if (op == 16u) {{
        // k_concat_ssm_conv_bias_silu_inplace_f32 (bx=64):
        // p0=s0, p1=s1, p2=coef, p3=bias(opt), d0=state_dst, d1=dst
        // u0=nr, u1=nt, u2=ns, u3=apply_silu
        // s0=s0_nb1, s1=s0_nb2, s2=s1_nb0, s3=s1_nb2, s4=c_nb1, s5=sd_nb2, s6=d_nb1, s7=d_nb2
        const u32 ch  = WG_X() * 64u + tid;
        const u32 seq = WG_Y();
        if (ch >= u0 || seq >= u2) return;
        w14a_cf32_p bias   = (w14a_cf32_p)p3;
        w14a_cptr_t s0_seq = p0 + (u64)seq * s1;
        w14a_cptr_t s1_seq = p1 + (u64)seq * s3 + (u64)ch * 4u;
        w14a_ptr_t  d_seq  = d1 + (u64)seq * s7 + (u64)ch * 4u;
        w14a_cf32_p cp = (w14a_cf32_p)(p2 + (u64)ch * s4);
        const float k0 = cp[0], k1 = cp[1], k2 = cp[2], k3 = cp[3];
        const float bv = bias ? bias[ch] : 0.0f;
        w14a_cf32_p r0 = (w14a_cf32_p)(s0_seq + (u64)ch * s0);
        float xm3 = r0[0], xm2 = r0[1], xm1 = r0[2];
        for (u32 t = 0u; t < u1; ++t) {{
            const float xc = *(w14a_cf32_p)(s1_seq + (u64)t * s2);
            float sv = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
            if (u3) sv = sv * fast_rcpf_(1.0f + fast_expf_(-sv));
            *(w14a_f32_p)(d_seq + (u64)t * s6) = sv;
            xm3 = xm2; xm2 = xm1; xm1 = xc;
        }}
        w14a_f32_p sd = (w14a_f32_p)(d0 + (u64)seq * s5) + (u64)ch * 3u;
        sd[0] = xm3; sd[1] = xm2; sd[2] = xm1;
        return;
    }}

    if (op == 17u) {{
        // k_concat_ssm_conv_bias_silu_f32 (bx=64): same args as op 16
        const u32 c4  = (WG_X() * 64u + tid) * 4u;
        const u32 t0  = WG_Y() * 32u;
        const u32 seq = WG_Z();
        if (c4 >= u0 || t0 >= u1 || seq >= u2) return;
        w14a_cf32_p bias   = (w14a_cf32_p)p3;
        w14a_cptr_t s0_seq = p0 + (u64)seq * s1;
        w14a_cptr_t s1_seq = p1 + (u64)seq * s3;
        w14a_ptr_t  d_seq  = d1 + (u64)seq * s7;
        const f32x4 cf0 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 0u) * s4);
        const f32x4 cf1 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 1u) * s4);
        const f32x4 cf2 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 2u) * s4);
        const f32x4 cf3 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 3u) * s4);
        const f32x4 k0 = {{cf0[0], cf1[0], cf2[0], cf3[0]}};
        const f32x4 k1 = {{cf0[1], cf1[1], cf2[1], cf3[1]}};
        const f32x4 k2 = {{cf0[2], cf1[2], cf2[2], cf3[2]}};
        const f32x4 k3 = {{cf0[3], cf1[3], cf2[3], cf3[3]}};
        const f32x4 bv = bias ? *(w14a_cf32x4_p)(bias + c4) : (f32x4){{0,0,0,0}};
        f32x4 xm3, xm2, xm1;
        if (t0 >= 3u) {{
            xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 3u) * s2 + (u64)c4 * 4u);
            xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 2u) * s2 + (u64)c4 * 4u);
            xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 1u) * s2 + (u64)c4 * 4u);
        }} else {{
            w14a_cf32_p r0 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 0u) * s0);
            w14a_cf32_p r1 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 1u) * s0);
            w14a_cf32_p r2 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 2u) * s0);
            w14a_cf32_p r3 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 3u) * s0);
            xm3 = (f32x4){{r0[0], r1[0], r2[0], r3[0]}};
            xm2 = (f32x4){{r0[1], r1[1], r2[1], r3[1]}};
            xm1 = (f32x4){{r0[2], r1[2], r2[2], r3[2]}};
        }}
        const u32 tend = (t0 + 32u <= u1) ? (t0 + 32u) : u1;
        const bool use_nt17 = ((u64)u0 * (u64)u1 * 8ull > 31457280ull) && (s2 == (u64)u0 * 4ull) && (s6 == (u64)u0 * 4ull) && ((u64)u1 * s2 <= 0x7fffffffULL);
        if (use_nt17) {{
            const __amdgpu_buffer_rsrc_t r_s1 = w12p_hc_buf_rsrc_(s1_seq, (u32)((u64)u1 * s2));
            u32 t = t0;
            for (; t + 3u < tend; t += 4u) {{
                const u64 c_off = (u64)c4 * 4u;
                const f32x4 xc0 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 0u) * s2 + c_off));
                const f32x4 xc1 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 1u) * s2 + c_off));
                const f32x4 xc2 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 2u) * s2 + c_off));
                const f32x4 xc3 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 3u) * s2 + c_off));
                f32x4 o0 = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc0 * k3 + bv;
                f32x4 o1 = xm2 * k0 + xm1 * k1 + xc0 * k2 + xc1 * k3 + bv;
                f32x4 o2 = xm1 * k0 + xc0 * k1 + xc1 * k2 + xc2 * k3 + bv;
                f32x4 o3 = xc0 * k0 + xc1 * k1 + xc2 * k2 + xc3 * k3 + bv;
                if (u3) {{
                    o0 = (f32x4){{o0[0]*fast_rcpf_(1.0f+fast_expf_(-o0[0])), o0[1]*fast_rcpf_(1.0f+fast_expf_(-o0[1])), o0[2]*fast_rcpf_(1.0f+fast_expf_(-o0[2])), o0[3]*fast_rcpf_(1.0f+fast_expf_(-o0[3]))}};
                    o1 = (f32x4){{o1[0]*fast_rcpf_(1.0f+fast_expf_(-o1[0])), o1[1]*fast_rcpf_(1.0f+fast_expf_(-o1[1])), o1[2]*fast_rcpf_(1.0f+fast_expf_(-o1[2])), o1[3]*fast_rcpf_(1.0f+fast_expf_(-o1[3]))}};
                    o2 = (f32x4){{o2[0]*fast_rcpf_(1.0f+fast_expf_(-o2[0])), o2[1]*fast_rcpf_(1.0f+fast_expf_(-o2[1])), o2[2]*fast_rcpf_(1.0f+fast_expf_(-o2[2])), o2[3]*fast_rcpf_(1.0f+fast_expf_(-o2[3]))}};
                    o3 = (f32x4){{o3[0]*fast_rcpf_(1.0f+fast_expf_(-o3[0])), o3[1]*fast_rcpf_(1.0f+fast_expf_(-o3[1])), o3[2]*fast_rcpf_(1.0f+fast_expf_(-o3[2])), o3[3]*fast_rcpf_(1.0f+fast_expf_(-o3[3]))}};
                }}
                w12p_hc_st_nt_f32x4_(o0, (w14a_f32x4_p)(d_seq + (u64)(t + 0u) * s6 + c_off));
                w12p_hc_st_nt_f32x4_(o1, (w14a_f32x4_p)(d_seq + (u64)(t + 1u) * s6 + c_off));
                w12p_hc_st_nt_f32x4_(o2, (w14a_f32x4_p)(d_seq + (u64)(t + 2u) * s6 + c_off));
                w12p_hc_st_nt_f32x4_(o3, (w14a_f32x4_p)(d_seq + (u64)(t + 3u) * s6 + c_off));
                xm3 = xc1; xm2 = xc2; xm1 = xc3;
            }}
            for (; t < tend; ++t) {{
                const f32x4 xc = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)t * s2 + (u64)c4 * 4u));
                f32x4 sum = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
                if (u3) {{
                    sum = (f32x4){{
                        sum[0] * fast_rcpf_(1.0f + fast_expf_(-sum[0])),
                        sum[1] * fast_rcpf_(1.0f + fast_expf_(-sum[1])),
                        sum[2] * fast_rcpf_(1.0f + fast_expf_(-sum[2])),
                        sum[3] * fast_rcpf_(1.0f + fast_expf_(-sum[3]))
                    }};
                }}
                w12p_hc_st_nt_f32x4_(sum, (w14a_f32x4_p)(d_seq + (u64)t * s6 + (u64)c4 * 4u));
                xm3 = xm2; xm2 = xm1; xm1 = xc;
            }}
        }} else {{
            for (u32 t = t0; t < tend; ++t) {{
                const f32x4 xc = *(w14a_cf32x4_p)(s1_seq + (u64)t * s2 + (u64)c4 * 4u);
                f32x4 sum = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
                if (u3) {{
                    sum = (f32x4){{
                        sum[0] * fast_rcpf_(1.0f + fast_expf_(-sum[0])),
                        sum[1] * fast_rcpf_(1.0f + fast_expf_(-sum[1])),
                        sum[2] * fast_rcpf_(1.0f + fast_expf_(-sum[2])),
                        sum[3] * fast_rcpf_(1.0f + fast_expf_(-sum[3]))
                    }};
                }}
                *(w14a_f32x4_p)(d_seq + (u64)t * s6 + (u64)c4 * 4u) = sum;
                xm3 = xm2; xm2 = xm1; xm1 = xc;
            }}
        }}
        if (t0 == 0u) {{
            if (tend < u1) {{
                xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 3u) * s2 + (u64)c4 * 4u);
                xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 2u) * s2 + (u64)c4 * 4u);
                xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 1u) * s2 + (u64)c4 * 4u);
            }}
            w14a_f32_p sd = (w14a_f32_p)(d0 + (u64)seq * s5) + (u64)c4 * 3u;
            sd[0] = xm3[0]; sd[1] = xm2[0]; sd[2] = xm1[0];
            sd[3] = xm3[1]; sd[4] = xm2[1]; sd[5] = xm1[1];
            sd[6] = xm3[2]; sd[7] = xm2[2]; sd[8] = xm1[2];
            sd[9] = xm3[3]; sd[10] = xm2[3]; sd[11] = xm1[3];
        }}
        return;
    }}
"""
    # Standalone hot RMSNorm+mul+pack (extracted from 13.7k-ins k_decode_fused_op megaswitch!)
    rn_pack_params = [
        "const u8 * p0", "const u8 * p1", "u8 * d0", "u8 * d1",
        "u32 u0", "u32 u1", "u32 u2", "u32 u3",
        "float f0", "float f1",
        "u64 s0", "u64 s1", "u64 s2", "u64 s3",
    ]
    rn_pack_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    if (row >= u1) return;
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(p0 + (u64)row * s0);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(p1 + (u64)row * s1);
    __attribute__((address_space(1))) f32x4 * dp = d0 ? (__attribute__((address_space(1))) f32x4 *)(d0 + (u64)row * s2) : 0;
    __attribute__((address_space(1))) u32x2 * pp = (__attribute__((address_space(1))) u32x2 *)(d1 + (u64)row * s3);
    const u32 n4 = u0 >> 2, kp4 = u2 >> 2;
    if (n4 <= 1024u) {
        f32x4 v0 = (tid < n4)        ? sp[tid]        : (f32x4){0,0,0,0};
        f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){0,0,0,0};
        f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){0,0,0,0};
        float ws = w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                               + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                               + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                               + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
        #define RN_PK_EMIT_(IDX_, VV_) do { \
            if ((IDX_) < n4) { \
                f32x4 o_ = (VV_) * (wp[(IDX_)] * inv); \
                if (dp) dp[(IDX_)] = o_; \
                pp[(IDX_)] = (u3 == 2u) ? (u32x2){pack_bf16x2_(o_[0], o_[1]), pack_bf16x2_(o_[2], o_[3])} \
                                        : (u32x2){pack_f16x2_(o_[0], o_[1]), pack_f16x2_(o_[2], o_[3])}; \
            } \
        } while (0)
        RN_PK_EMIT_(tid, v0); RN_PK_EMIT_(tid + 256u, v1);
        RN_PK_EMIT_(tid + 512u, v2); RN_PK_EMIT_(tid + 768u, v3);
        #undef RN_PK_EMIT_
    } else {
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) { f32x4 v = sp[i]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }
        float ws = w12_23_warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 o_ = sp[i] * (wp[i] * inv);
            if (dp) dp[i] = o_;
            pp[i] = (u3 == 2u) ? (u32x2){pack_bf16x2_(o_[0], o_[1]), pack_bf16x2_(o_[2], o_[3])}
                               : (u32x2){pack_f16x2_(o_[0], o_[1]), pack_f16x2_(o_[2], o_[3])};
        }
    }
    for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){0u, 0u};
"""
    out.append(emit_kernel("k_rms_norm_mul_pack_f32_v4_256", rn_pack_params, rn_pack_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # Standalone hot RMSNorm+mul+gate+pack (extracted from k_decode_fused_op op=4)
    rn_gate_pack_params = [
        "w14a_cptr_t p0", "w14a_cptr_t p1", "w14a_cptr_t p2",
        "w14a_ptr_t d0", "w14a_ptr_t d1",
        "u32 u0", "u32 u1", "u32 u2", "u32 u3", "u32 u4", "u32 u5",
        "float f0",
        "u64 s0", "u64 s1", "u64 s2", "u64 s3", "u64 s4", "u64 s5",
        "u64 s6", "u64 s7", "u64 s8", "u64 s9", "u64 s10", "u64 s11", "u64 s12",
    ]
    rn_gate_pack_body = r"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X() * 8u + wid;
    const u64 rows = (u64)u1 * u2 * u3;
    if ((u64)row >= rows) return;
    const u32 i1 = row % u1, tmp = row / u1, i2 = tmp % u2, i3 = tmp / u2;
    w14a_cf32x4_p sp = (w14a_cf32x4_p)(p0 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(p1 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
    w14a_cf32x4_p zp = (w14a_cf32x4_p)(p2 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8);
    w14a_f32x4_p  dp = d0 ? (w14a_f32x4_p)(d0 + (u64)i1*s9 + (u64)i2*s10 + (u64)i3*s11) : 0;
    const u32 k_row = i2 + i3 * u2;
    w14a_u32x2_p bp = (w14a_u32x2_p)(d1 + (u64)k_row * s12 + (u64)(i1 * u0) * 2u);
    const u32 n4 = u0 >> 2;
    const bool is_f16 = (u5 & 2u) != 0u;
    const u32 gop = u5 & 1u;
    const bool use_nt = (rows * (u64)u0 * 4ull) >= (24ull << 20);
    const u32 nb_row = use_nt ? (n4 * 16u) : 0u;
    const __amdgpu_buffer_rsrc_t r_sp = w12p_hc_buf_rsrc_((w12p_cptr_t)sp, nb_row);
    const __amdgpu_buffer_rsrc_t r_zp = w12p_hc_buf_rsrc_((w12p_cptr_t)zp, nb_row);
    #define RNMG_LD_(R_, P_, IDX_) (use_nt ? w14a_ld_slc_b128_f32x4_((R_), (IDX_) * 16u) : (P_)[(IDX_)])
    #define W12_GATE_(Z_, U_) ((U_) == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
    #define W12_PACK4_(V_) (is_f16 ? (u32x2){pack_f16x2_((V_)[0], (V_)[1]), pack_f16x2_((V_)[2], (V_)[3])} : (u32x2){pack_bf16x2_((V_)[0], (V_)[1]), pack_bf16x2_((V_)[2], (V_)[3])})
    if (n4 <= 32u) {
        f32x4 v  = (lane < n4) ? RNMG_LD_(r_sp, sp, lane) : (f32x4){0,0,0,0};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){0,0,0,0};
        f32x4 zv = (lane < n4) ? RNMG_LD_(r_zp, zp, lane) : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
        if (lane < n4) {
            f32x4 ov = {
                v[0]*scale*wv[0]*W12_GATE_(zv[0], gop), v[1]*scale*wv[1]*W12_GATE_(zv[1], gop),
                v[2]*scale*wv[2]*W12_GATE_(zv[2], gop), v[3]*scale*wv[3]*W12_GATE_(zv[3], gop)};
            if (dp) dp[lane] = ov;
            bp[lane] = W12_PACK4_(ov);
        }
    } else if (n4 <= 64u) {
        f32x4 v0 = RNMG_LD_(r_sp, sp, lane), w0 = wp[lane], z0 = RNMG_LD_(r_zp, zp, lane);
        f32x4 v1 = (lane + 32u < n4) ? RNMG_LD_(r_sp, sp, lane + 32u) : (f32x4){0,0,0,0};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 z1 = (lane + 32u < n4) ? RNMG_LD_(r_zp, zp, lane + 32u) : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
        f32x4 o0 = {
            v0[0]*scale*w0[0]*W12_GATE_(z0[0], gop), v0[1]*scale*w0[1]*W12_GATE_(z0[1], gop),
            v0[2]*scale*w0[2]*W12_GATE_(z0[2], gop), v0[3]*scale*w0[3]*W12_GATE_(z0[3], gop)};
        if (dp) dp[lane] = o0;
        bp[lane] = W12_PACK4_(o0);
        if (lane + 32u < n4) {
            f32x4 o1 = {
                v1[0]*scale*w1[0]*W12_GATE_(z1[0], gop), v1[1]*scale*w1[1]*W12_GATE_(z1[1], gop),
                v1[2]*scale*w1[2]*W12_GATE_(z1[2], gop), v1[3]*scale*w1[3]*W12_GATE_(z1[3], gop)};
            if (dp) dp[lane + 32u] = o1;
            bp[lane + 32u] = W12_PACK4_(o1);
        }
    } else {
        float sum = 0.0f;
        for (u32 i4 = lane; i4 < n4; i4 += 32u) { f32x4 v = sp[i4]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }
        float scale = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) / (float)u0 + f0);
        for (u32 i4 = lane; i4 < n4; i4 += 32u) {
            f32x4 v = sp[i4], wv = wp[i4], zv = RNMG_LD_(r_zp, zp, i4);
            f32x4 ov = {
                v[0]*scale*wv[0]*W12_GATE_(zv[0], gop), v[1]*scale*wv[1]*W12_GATE_(zv[1], gop),
                v[2]*scale*wv[2]*W12_GATE_(zv[2], gop), v[3]*scale*wv[3]*W12_GATE_(zv[3], gop)};
            if (dp) dp[i4] = ov;
            bp[i4] = W12_PACK4_(ov);
        }
    }
    if (i1 + 1u == u1 && u4 > u0 * u1) {
        const u32 k_base = u0 * u1;
        for (u32 kk = k_base + lane * 4u; kk < u4; kk += 128u) {
            *(w14a_u32x2_p)(d1 + (u64)k_row * s12 + (u64)kk * 2u) = (u32x2){0u, 0u};
        }
    }
    #undef W12_PACK4_
    #undef W12_GATE_
    #undef RNMG_LD_
"""
    out.append(emit_kernel("k_rms_norm_mul_gate_pack_bf16", rn_gate_pack_params, rn_gate_pack_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # Standalone hot Add+RMSNorm+mul+pack (extracted from k_decode_fused_op op=11)
    arn_pack_params = [
        "w14a_cptr_t p0", "w14a_cptr_t p1", "w14a_cptr_t p2",
        "w14a_ptr_t d0", "w14a_ptr_t d1", "w14a_ptr_t d2",
        "u32 u0", "u32 u1", "u32 u2", "u32 u3",
        "float f0", "float f1",
        "u64 s0", "u64 s1", "u64 s2", "u64 s3", "u64 s4", "u64 s5",
    ]
    arn_pack_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    if (row >= u1) return;
    w14a_cf32x4_p ap = (w14a_cf32x4_p)(p0 + (u64)row * s0);
    w14a_cf32x4_p bp = (w14a_cf32x4_p)(p1 + (u64)row * s1);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(p2 + (u64)row * s2);
    w14a_f32x4_p  hp = d0 ? (w14a_f32x4_p)(d0 + (u64)row * s3) : 0;
    w14a_f32x4_p  np = d1 ? (w14a_f32x4_p)(d1 + (u64)row * s4) : 0;
    w14a_u32x2_p  pp = (w14a_u32x2_p)(d2 + (u64)row * s5);
    const u32 n4 = u0 >> 2, kp4 = u2 >> 2;
    if (n4 <= 1024u) {
        f32x4 h0 = (tid < n4)        ? (ap[tid]        + bp[tid])        : (f32x4){0,0,0,0};
        f32x4 h1 = (tid + 256u < n4) ? (ap[tid + 256u] + bp[tid + 256u]) : (f32x4){0,0,0,0};
        f32x4 h2 = (tid + 512u < n4) ? (ap[tid + 512u] + bp[tid + 512u]) : (f32x4){0,0,0,0};
        f32x4 h3 = (tid + 768u < n4) ? (ap[tid + 768u] + bp[tid + 768u]) : (f32x4){0,0,0,0};
        if (hp) {
            if (tid < n4)        hp[tid]        = h0;
            if (tid + 256u < n4) hp[tid + 256u] = h1;
            if (tid + 512u < n4) hp[tid + 512u] = h2;
            if (tid + 768u < n4) hp[tid + 768u] = h3;
        }
        float ws = w12_23_warp_sum_dpp_(h0[0]*h0[0]+h0[1]*h0[1]+h0[2]*h0[2]+h0[3]*h0[3]
                               + h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]+h1[3]*h1[3]
                               + h2[0]*h2[0]+h2[1]*h2[1]+h2[2]*h2[2]+h2[3]*h2[3]
                               + h3[0]*h3[0]+h3[1]*h3[1]+h3[2]*h3[2]+h3[3]*h3[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
        #define W14A_ARN_EMIT_(IDX_, HV_) do { \
            if ((IDX_) < n4) { \
                f32x4 o_ = (HV_) * (wp[(IDX_)] * inv); \
                if (np) np[(IDX_)] = o_; \
                pp[(IDX_)] = w14a_pack_f32x4_(o_, u3); \
            } \
        } while (0)
        W14A_ARN_EMIT_(tid, h0); W14A_ARN_EMIT_(tid + 256u, h1);
        W14A_ARN_EMIT_(tid + 512u, h2); W14A_ARN_EMIT_(tid + 768u, h3);
        #undef W14A_ARN_EMIT_
    } else {
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 h = ap[i] + bp[i];
            if (hp) hp[i] = h;
            sum += h[0]*h[0] + h[1]*h[1] + h[2]*h[2] + h[3]*h[3];
        }
        float ws = w12_23_warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * f1 + f0);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 h = hp ? hp[i] : (ap[i] + bp[i]);
            f32x4 o = h * (wp[i] * inv);
            if (np) np[i] = o;
            pp[i] = w14a_pack_f32x4_(o, u3);
        }
    }
    for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){0u, 0u};
"""
    out.append(emit_kernel("k_add_rms_norm_mul_pack_f32_v4_256", arn_pack_params, arn_pack_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # Standalone hot Concat+SSM_CONV+bias+SiLU (extracted from k_decode_fused_op op=17)
    ssm_conv17_params = [
        "w14a_cptr_t p0", "w14a_cptr_t p1", "w14a_cptr_t p2", "w14a_cptr_t p3",
        "w14a_ptr_t d0", "w14a_ptr_t d1",
        "u32 u0", "u32 u1", "u32 u2", "u32 u3",
        "u64 s0", "u64 s1", "u64 s2", "u64 s3",
        "u64 s4", "u64 s5", "u64 s6", "u64 s7",
    ]
    ssm_conv17_body = r"""
    const u32 tid = LID_X();
    const u32 c4  = (WG_X() * 64u + tid) * 4u;
    const u32 t0  = WG_Y() * 32u;
    const u32 seq = WG_Z();
    if (c4 >= u0 || t0 >= u1 || seq >= u2) return;
    w14a_cf32_p bias   = (w14a_cf32_p)p3;
    w14a_cptr_t s0_seq = p0 + (u64)seq * s1;
    w14a_cptr_t s1_seq = p1 + (u64)seq * s3;
    w14a_ptr_t  d_seq  = d1 + (u64)seq * s7;
    const f32x4 cf0 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 0u) * s4);
    const f32x4 cf1 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 1u) * s4);
    const f32x4 cf2 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 2u) * s4);
    const f32x4 cf3 = *(w14a_cf32x4_p)(p2 + (u64)(c4 + 3u) * s4);
    const f32x4 k0 = {cf0[0], cf1[0], cf2[0], cf3[0]};
    const f32x4 k1 = {cf0[1], cf1[1], cf2[1], cf3[1]};
    const f32x4 k2 = {cf0[2], cf1[2], cf2[2], cf3[2]};
    const f32x4 k3 = {cf0[3], cf1[3], cf2[3], cf3[3]};
    const f32x4 bv = bias ? *(w14a_cf32x4_p)(bias + c4) : (f32x4){0,0,0,0};
    f32x4 xm3, xm2, xm1;
    if (t0 >= 3u) {
        xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 3u) * s2 + (u64)c4 * 4u);
        xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 2u) * s2 + (u64)c4 * 4u);
        xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 1u) * s2 + (u64)c4 * 4u);
    } else {
        w14a_cf32_p r0 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 0u) * s0);
        w14a_cf32_p r1 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 1u) * s0);
        w14a_cf32_p r2 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 2u) * s0);
        w14a_cf32_p r3 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 3u) * s0);
        xm3 = (f32x4){r0[0], r1[0], r2[0], r3[0]};
        xm2 = (f32x4){r0[1], r1[1], r2[1], r3[1]};
        xm1 = (f32x4){r0[2], r1[2], r2[2], r3[2]};
    }
    const u32 tend = (t0 + 32u <= u1) ? (t0 + 32u) : u1;
    const bool use_nt17 = ((u64)u0 * (u64)u1 * 8ull > 31457280ull) && (s2 == (u64)u0 * 4ull) && (s6 == (u64)u0 * 4ull) && ((u64)u1 * s2 <= 0x7fffffffULL);
    if (use_nt17) {
        const __amdgpu_buffer_rsrc_t r_s1 = w12p_hc_buf_rsrc_(s1_seq, (u32)((u64)u1 * s2));
        u32 t = t0;
        for (; t + 3u < tend; t += 4u) {
            const u64 c_off = (u64)c4 * 4u;
            const f32x4 xc0 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 0u) * s2 + c_off));
            const f32x4 xc1 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 1u) * s2 + c_off));
            const f32x4 xc2 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 2u) * s2 + c_off));
            const f32x4 xc3 = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)(t + 3u) * s2 + c_off));
            f32x4 o0 = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc0 * k3 + bv;
            f32x4 o1 = xm2 * k0 + xm1 * k1 + xc0 * k2 + xc1 * k3 + bv;
            f32x4 o2 = xm1 * k0 + xc0 * k1 + xc1 * k2 + xc2 * k3 + bv;
            f32x4 o3 = xc0 * k0 + xc1 * k1 + xc2 * k2 + xc3 * k3 + bv;
            if (u3) {
                o0 = (f32x4){o0[0]*fast_rcpf_(1.0f+fast_expf_(-o0[0])), o0[1]*fast_rcpf_(1.0f+fast_expf_(-o0[1])), o0[2]*fast_rcpf_(1.0f+fast_expf_(-o0[2])), o0[3]*fast_rcpf_(1.0f+fast_expf_(-o0[3]))};
                o1 = (f32x4){o1[0]*fast_rcpf_(1.0f+fast_expf_(-o1[0])), o1[1]*fast_rcpf_(1.0f+fast_expf_(-o1[1])), o1[2]*fast_rcpf_(1.0f+fast_expf_(-o1[2])), o1[3]*fast_rcpf_(1.0f+fast_expf_(-o1[3]))};
                o2 = (f32x4){o2[0]*fast_rcpf_(1.0f+fast_expf_(-o2[0])), o2[1]*fast_rcpf_(1.0f+fast_expf_(-o2[1])), o2[2]*fast_rcpf_(1.0f+fast_expf_(-o2[2])), o2[3]*fast_rcpf_(1.0f+fast_expf_(-o2[3]))};
                o3 = (f32x4){o3[0]*fast_rcpf_(1.0f+fast_expf_(-o3[0])), o3[1]*fast_rcpf_(1.0f+fast_expf_(-o3[1])), o3[2]*fast_rcpf_(1.0f+fast_expf_(-o3[2])), o3[3]*fast_rcpf_(1.0f+fast_expf_(-o3[3]))};
            }
            w12p_hc_st_nt_f32x4_(o0, (w14a_f32x4_p)(d_seq + (u64)(t + 0u) * s6 + c_off));
            w12p_hc_st_nt_f32x4_(o1, (w14a_f32x4_p)(d_seq + (u64)(t + 1u) * s6 + c_off));
            w12p_hc_st_nt_f32x4_(o2, (w14a_f32x4_p)(d_seq + (u64)(t + 2u) * s6 + c_off));
            w12p_hc_st_nt_f32x4_(o3, (w14a_f32x4_p)(d_seq + (u64)(t + 3u) * s6 + c_off));
            xm3 = xc1; xm2 = xc2; xm1 = xc3;
        }
        for (; t < tend; ++t) {
            const f32x4 xc = w12p_hc_ld_slc_f32x4_(r_s1, (u32)((u64)t * s2 + (u64)c4 * 4u));
            f32x4 sum = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
            if (u3) {
                sum = (f32x4){
                    sum[0] * fast_rcpf_(1.0f + fast_expf_(-sum[0])),
                    sum[1] * fast_rcpf_(1.0f + fast_expf_(-sum[1])),
                    sum[2] * fast_rcpf_(1.0f + fast_expf_(-sum[2])),
                    sum[3] * fast_rcpf_(1.0f + fast_expf_(-sum[3]))
                };
            }
            w12p_hc_st_nt_f32x4_(sum, (w14a_f32x4_p)(d_seq + (u64)t * s6 + (u64)c4 * 4u));
            xm3 = xm2; xm2 = xm1; xm1 = xc;
        }
    } else {
        for (u32 t = t0; t < tend; ++t) {
            const f32x4 xc = *(w14a_cf32x4_p)(s1_seq + (u64)t * s2 + (u64)c4 * 4u);
            f32x4 sum = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
            if (u3) {
                sum = (f32x4){
                    sum[0] * fast_rcpf_(1.0f + fast_expf_(-sum[0])),
                    sum[1] * fast_rcpf_(1.0f + fast_expf_(-sum[1])),
                    sum[2] * fast_rcpf_(1.0f + fast_expf_(-sum[2])),
                    sum[3] * fast_rcpf_(1.0f + fast_expf_(-sum[3]))
                };
            }
            *(w14a_f32x4_p)(d_seq + (u64)t * s6 + (u64)c4 * 4u) = sum;
            xm3 = xm2; xm2 = xm1; xm1 = xc;
        }
    }
    if (t0 == 0u) {
        if (tend < u1) {
            xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 3u) * s2 + (u64)c4 * 4u);
            xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 2u) * s2 + (u64)c4 * 4u);
            xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(u1 - 1u) * s2 + (u64)c4 * 4u);
        }
        w14a_f32_p sd = (w14a_f32_p)(d0 + (u64)seq * s5) + (u64)c4 * 3u;
        sd[0] = xm3[0]; sd[1] = xm2[0]; sd[2] = xm1[0];
        sd[3] = xm3[1]; sd[4] = xm2[1]; sd[5] = xm1[1];
        sd[6] = xm3[2]; sd[7] = xm2[2]; sd[8] = xm1[2];
        sd[9] = xm3[3]; sd[10] = xm2[3]; sd[11] = xm1[3];
    }
"""
    out.append(emit_kernel("k_concat_ssm_conv_bias_silu_f32", ssm_conv17_params, ssm_conv17_body,
                           "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"))

    out.append(emit_kernel("k_decode_fused_op", decode_fused_params, decode_fused_body,
                           attrs="amdgpu_flat_work_group_size(32, 256)"))

    # Flattened 1D-grid variant of k_concat_contig0_u32x4 for small d_ne0 (eliminates up to 255/256 wasted threads & 256x WG bloat).
    out.append(emit_kernel("k_concat_contig0_u32x4_flat",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 dim", "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3", "u32 n4",
         "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    typedef u32x4 u32x4_a4 __attribute__((aligned(4)));
    const u32 idx = WG_X() * 256u + LID_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (idx >= rows * n4) return;
    const u32 row = idx / n4;
    const u32 i0  = (idx - row * n4) * 4u;
    u32 i1 = row, i2 = 0u, i3 = 0u;
    if (ne2 > 1u || ne3 > 1u) {
        i1 = row % ne1;
        const u32 rt = row / ne1;
        i2 = rt % ne2;
        i3 = rt / ne2;
    }
    u8 * dp = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    if (dim == 0u) {
        if (i0 + 4u <= split_at) {
            const u8 * sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
        } else if (i0 >= split_at && i0 + 4u <= d_ne0) {
            const u8 * sp = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)(i0 - split_at) * 4u);
        } else {
            const u8 * sp0 = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            const u8 * sp1 = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
            const u32 end = (i0 + 4u < d_ne0) ? (i0 + 4u) : d_ne0;
            for (u32 k = i0; k < end; ++k) {
                ((u32 *)dp)[k] = (k < split_at) ? ((const u32 *)sp0)[k] : ((const u32 *)sp1)[k - split_at];
            }
        }
    } else {
        const u32 coord = (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
        const u8 * sp;
        if (coord < split_at) {
            sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
        } else {
            const u32 j1 = i1 - (dim == 1u ? split_at : 0u);
            const u32 j2 = i2 - (dim == 2u ? split_at : 0u);
            const u32 j3 = i3 - (dim == 3u ? split_at : 0u);
            sp = s1 + (u64)j1 * s1_nb1 + (u64)j2 * s1_nb2 + (u64)j3 * s1_nb3;
        }
        if (i0 + 4u <= d_ne0) {
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
        } else {
            for (u32 k = i0; k < d_ne0; ++k) ((u32 *)dp)[k] = ((const u32 *)sp)[k];
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # Dedicated bx=768 (24 warps across BOTH CUs of a WGP, 1 f32x4/thread, ZERO loops, ZERO else-branch VGPR bloat)
    # for ne0 <= 3072 (medgemma ne0=2816 -> 22/24 active warps, exact FP32).
    out.append(emit_kernel("k_rms_norm_post_add_pre_norm_f32_bx768",
        ["const u8 * x", "const u8 * w1", "const u8 * res", "const u8 * w2",
         "u8 * h_dst", "u8 * dst",
         "u32 ne0", "u32 ne1",
         "u64 x_nb1", "u64 r_nb1", "u64 h_nb1", "u64 d_nb1",
         "float eps1", "float eps2", "float inv_ne0", "float scale1", "float scale2"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[2][32];
    const u32 row  = WG_X();
    if (row >= ne1) return;
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 n4   = ne0 >> 2;
    const bool act = (tid < n4);
    f32x4 v = {0,0,0,0}, a = {0,0,0,0}, r = {0,0,0,0}, b = {0,0,0,0};
    if (act) {
        v = ((const __attribute__((address_space(1))) f32x4 *)(x + (u64)row * x_nb1))[tid];
        a = ((const __attribute__((address_space(1))) f32x4 *)w1)[tid];
        r = ((const __attribute__((address_space(1))) f32x4 *)(res + (u64)row * r_nb1))[tid];
        b = ((const __attribute__((address_space(1))) f32x4 *)w2)[tid];
    }
    const float ws1 = w12_23_warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (lane == 0u) lds_w[0][wid] = ws1;
    BARRIER();
    const float t1 = (lane < 24u) ? lds_w[0][lane] : 0.0f;
    const float s1 = scale1 * fast_rsqrtf_(w12_23_warp_sum_dpp_(t1) * inv_ne0 + eps1);
    const f32x4 h = v * (a * s1) + r;
    const float ss2 = act ? (h[0]*h[0] + h[1]*h[1] + h[2]*h[2] + h[3]*h[3]) : 0.0f;
    const float ws2 = w12_23_warp_sum_dpp_(ss2);
    if (lane == 0u) lds_w[1][wid] = ws2;
    BARRIER();
    const float t2 = (lane < 24u) ? lds_w[1][lane] : 0.0f;
    const float s2 = scale2 * fast_rsqrtf_(w12_23_warp_sum_dpp_(t2) * inv_ne0 + eps2);
    if (act) {
        if (h_dst) ((__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)row * h_nb1))[tid] = h;
        ((__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1))[tid] = h * (b * s2);
    }
""", attrs="amdgpu_flat_work_group_size(768, 768)"))

    # Dedicated bx=768 single-load rms_norm*w[*scale + aux] (mode 0/2) or pre-add rms_norm*w (mode 4 + optional aux_dst)
    # for ne1=1, 2048 < ne0 <= 3072 (exact FP32, 2 CUs/WGP).
    out.append(emit_kernel("k_rms_norm_mul_f32_bx768",
        ["const u8 * src", "const u8 * w", "const u8 * aux", "u8 * aux_dst", "u8 * dst",
         "u32 ne0", "float eps", "float inv_ne0", "float scale_mult", "u32 mode"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[32];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 n4   = ne0 >> 2;
    const bool act = (tid < n4);
    const bool pre_add = (mode == 4u);
    f32x4 v = {0,0,0,0}, wv = {0,0,0,0}, av = {0,0,0,0};
    if (act) {
        v  = ((const __attribute__((address_space(1))) f32x4 *)src)[tid];
        wv = ((const __attribute__((address_space(1))) f32x4 *)w)[tid];
        if (aux) av = ((const __attribute__((address_space(1))) f32x4 *)aux)[tid];
        if (pre_add) {
            v += av;
            if (aux_dst) ((__attribute__((address_space(1))) f32x4 *)aux_dst)[tid] = v;
        }
    }
    const float ws = w12_23_warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    const float t = (lane < 24u) ? lds_w[lane] : 0.0f;
    const float sc = scale_mult * fast_rsqrtf_(w12_23_warp_sum_dpp_(t) * inv_ne0 + eps);
    if (act) {
        f32x4 o = v * (wv * sc);
        if (!pre_add && aux) o += av;
        ((__attribute__((address_space(1))) f32x4 *)dst)[tid] = o;
    }
""", attrs="amdgpu_flat_work_group_size(768, 768)"))

    # Fused sandwich norm (f49(aux=1) + f1 / f49(aux=0) -> fuse_kind 70) for 3072 < ne0 <= 4096.
    out.append(emit_kernel("k_rms_norm_post_add_pre_norm_f32",
        ["const u8 * x", "const u8 * w1", "const u8 * res", "const u8 * w2",
         "u8 * h_dst", "u8 * dst",
         "u32 ne0", "u32 ne1",
         "u64 x_nb1", "u64 r_nb1", "u64 h_nb1", "u64 d_nb1",
         "float eps1", "float eps2", "float inv_ne0", "float scale1", "float scale2"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[2][8];
    const u32 row  = WG_X();
    if (row >= ne1) return;
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 n4   = ne0 >> 2;
    const __attribute__((address_space(1))) f32x4 * sp  = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)row * x_nb1);
    const __attribute__((address_space(1))) f32x4 * w1p = (const __attribute__((address_space(1))) f32x4 *)w1;
    const __attribute__((address_space(1))) f32x4 * rp  = (const __attribute__((address_space(1))) f32x4 *)(res + (u64)row * r_nb1);
    const __attribute__((address_space(1))) f32x4 * w2p = (const __attribute__((address_space(1))) f32x4 *)w2;
    __attribute__((address_space(1))) f32x4 * hp        = h_dst ? (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)row * h_nb1) : 0;
    __attribute__((address_space(1))) f32x4 * dp        = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1);
    f32x4 v[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 a[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 r[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 b[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 idx = tid + j * 256u;
        if (idx < n4) {
            v[j] = sp[idx];
            a[j] = w1p[idx];
            r[j] = rp[idx];
            b[j] = w2p[idx];
        }
    }
    float ss1 = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        ss1 += v[j][0]*v[j][0] + v[j][1]*v[j][1] + v[j][2]*v[j][2] + v[j][3]*v[j][3];
    }
    const float ws1 = w12_23_warp_sum_dpp_(ss1);
    if (lane == 0u) lds_w[0][wid] = ws1;
    BARRIER();
    const float s1 = scale1 * fast_rsqrtf_(w12_23_lds8_sum_(lds_w[0]) * inv_ne0 + eps1);
    float ss2 = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 idx = tid + j * 256u;
        if (idx < n4) {
            const f32x4 hj = v[j] * (a[j] * s1) + r[j];
            v[j] = hj;
            ss2 += hj[0]*hj[0] + hj[1]*hj[1] + hj[2]*hj[2] + hj[3]*hj[3];
        }
    }
    const float ws2 = w12_23_warp_sum_dpp_(ss2);
    if (lane == 0u) lds_w[1][wid] = ws2;
    BARRIER();
    const float s2 = scale2 * fast_rsqrtf_(w12_23_lds8_sum_(lds_w[1]) * inv_ne0 + eps2);
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 idx = tid + j * 256u;
        if (idx < n4) {
            if (hp) hp[idx] = v[j];
            dp[idx] = v[j] * (b[j] * s2);
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # Fused dual post-norm residual chain (f49(aux=1) + f49(aux=1) where res2 == h -> fuse_kind 71):
    #   h = rms_norm(x1, eps1) * w1 * scale1 + res1   (optionally written to h_dst)
    #   y = rms_norm(x2, eps2) * w2 * scale2 + h      (1 BARRIER total! Exact FP32!)
    out.append(emit_kernel("k_rms_norm_post_add_post_add_f32",
        ["const u8 * x1", "const u8 * w1", "const u8 * res1",
         "const u8 * x2", "const u8 * w2",
         "u8 * h_dst", "u8 * dst",
         "u32 ne0", "u32 ne1",
         "u64 x1_nb1", "u64 r1_nb1", "u64 x2_nb1", "u64 h_nb1", "u64 d_nb1",
         "float eps1", "float eps2", "float inv_ne0", "float scale1", "float scale2"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[2][8];
    const u32 row  = WG_X();
    if (row >= ne1) return;
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 n4   = ne0 >> 2;
    const __attribute__((address_space(1))) f32x4 * s1p = (const __attribute__((address_space(1))) f32x4 *)(x1 + (u64)row * x1_nb1);
    const __attribute__((address_space(1))) f32x4 * w1p = (const __attribute__((address_space(1))) f32x4 *)w1;
    const __attribute__((address_space(1))) f32x4 * r1p = (const __attribute__((address_space(1))) f32x4 *)(res1 + (u64)row * r1_nb1);
    const __attribute__((address_space(1))) f32x4 * s2p = (const __attribute__((address_space(1))) f32x4 *)(x2 + (u64)row * x2_nb1);
    const __attribute__((address_space(1))) f32x4 * w2p = (const __attribute__((address_space(1))) f32x4 *)w2;
    __attribute__((address_space(1))) f32x4 * hp        = h_dst ? (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)row * h_nb1) : 0;
    __attribute__((address_space(1))) f32x4 * dp        = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1);
    f32x4 v1[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 v2[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 a1[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 r1[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    f32x4 a2[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 idx = tid + j * 256u;
        if (idx < n4) {
            v1[j] = s1p[idx];
            v2[j] = s2p[idx];
            a1[j] = w1p[idx];
            r1[j] = r1p[idx];
            a2[j] = w2p[idx];
        }
    }
    float ss1 = 0.0f, ss2 = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        ss1 += v1[j][0]*v1[j][0] + v1[j][1]*v1[j][1] + v1[j][2]*v1[j][2] + v1[j][3]*v1[j][3];
        ss2 += v2[j][0]*v2[j][0] + v2[j][1]*v2[j][1] + v2[j][2]*v2[j][2] + v2[j][3]*v2[j][3];
    }
    const float ws1 = w12_23_warp_sum_dpp_(ss1);
    const float ws2 = w12_23_warp_sum_dpp_(ss2);
    if (lane == 0u) { lds_w[0][wid] = ws1; lds_w[1][wid] = ws2; }
    BARRIER();
    const float s1 = scale1 * fast_rsqrtf_(w12_23_lds8_sum_(lds_w[0]) * inv_ne0 + eps1);
    const float s2 = scale2 * fast_rsqrtf_(w12_23_lds8_sum_(lds_w[1]) * inv_ne0 + eps2);
    #pragma unroll
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 idx = tid + j * 256u;
        if (idx < n4) {
            const f32x4 hj = v1[j] * (a1[j] * s1) + r1[j];
            if (hp) hp[idx] = hj;
            dp[idx] = v2[j] * (a2[j] * s2) + hj;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 1-launch 3-way dim=0 rows=1 concat (fallback when MUL_MAT->CONCAT elision cannot absorb a leaf)
    out.append(emit_kernel("k_concat3_row1_u32x4",
        ["const u8 * s0", "const u8 * s1", "const u8 * s2", "u8 * dst",
         "u32 n4_0", "u32 n4_1", "u32 n4_tot"], r"""
    typedef u32x4 u32x4_a4 __attribute__((aligned(4)));
    const u32 idx = WG_X() * 256u + LID_X();
    if (idx >= n4_tot) return;
    u32x4 v;
    if (idx < n4_0) {
        v = ((const u32x4_a4 *)s0)[idx];
    } else if (idx < n4_1) {
        v = ((const u32x4_a4 *)s1)[idx - n4_0];
    } else {
        v = ((const u32x4_a4 *)s2)[idx - n4_1];
    }
    ((u32x4_a4 *)dst)[idx] = v;
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    return out
