"""gfx1151 KFD kernel family module: norm_rope."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

# ---------------------------------------------------------------------------
# Copy / normalization / rope / softmax / flash attention
# ---------------------------------------------------------------------------

def emit_norm_kernels():
    out = []
    # Generic RMS norm (f32 / bf16): warp_sum_ (zero LDS barriers!)
    for tname, ctype, off, _ in FLOAT_TYPES:
        if tname == "f16":
            continue
        load_expr = "*(const float *) (xp + (u64) idx * a_nb0)" if tname == "f32" else \
                    "bf16_to_f32(*(const u16 *) (xp + (u64) idx * a_nb0))"
        store_expr = "*(float *) (yp + (u64) idx * d_nb0) = v;" if tname == "f32" else \
                     "*(u16 *) (yp + (u64) idx * d_nb0) = f32_to_bf16(v);"
        body = f"""
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xp = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * yp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {{
        float x = {load_expr};
        sum += x * x;
    }}
    float tot = warp_sum_(sum, lane);
    float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
    for (u32 idx = lane; idx < ne0; idx += 32u) {{
        float v = {load_expr} * inv;
        {store_expr}
    }}
"""
        out.append(emit_kernel(f"k_rms_norm_{tname}",
                               ["const u8 * a", "u8 * dst",
                                "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                                "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                                "float eps"], body))
    # Fast F32 RMS norm: 1-wave register-cached single-pass for ne0 <= 1024 (0 barriers, 0 LDS)
    out.append(emit_kernel("k_rms_norm_f32_v4_32",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v0 = (lane < n4) ? xp[lane] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3];
        float inv = fast_rsqrtf_(warp_sum_dpp_(sum) / (float) ne0 + eps);
        if (lane < n4) yp[lane] = v0 * inv;
    } else if (n4 <= 64u) {
        f32x4 v0 = xp[lane];
        f32x4 v1 = (lane + 32u < n4) ? xp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                  + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
        float inv = fast_rsqrtf_(warp_sum_dpp_(sum) / (float) ne0 + eps);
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
        float inv = fast_rsqrtf_(warp_sum_dpp_(sum) / (float) ne0 + eps);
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
        float inv = fast_rsqrtf_(warp_sum_dpp_(sum) / (float) ne0 + eps);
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
        float inv = fast_rsqrtf_(warp_sum_dpp_(sum) / (float) ne0 + eps);
        for (u32 idx = lane; idx < n4; idx += 32u) yp[idx] = xp[idx] * inv;
    }
"""))
    # Fast F32 RMS norm: 256-thread (8 warps) f32x4, single-pass up to ne0 <= 4096 (32B LDS!)
    out.append(emit_kernel("k_rms_norm_f32_v4_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 1024u) {
        f32x4 v0 = (tid +   0u < n4) ? xp[tid +   0u] : (f32x4){0,0,0,0};
        f32x4 v1 = (tid + 256u < n4) ? xp[tid + 256u] : (f32x4){0,0,0,0};
        f32x4 v2 = (tid + 512u < n4) ? xp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 v3 = (tid + 768u < n4) ? xp[tid + 768u] : (f32x4){0,0,0,0};
        float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                  + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                  + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                  + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]);
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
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
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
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
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
        for (u32 idx = tid; idx < n4; idx += 256u) {
            yp[idx] = xp[idx] * inv;
        }
    }
"""))
    # Fast BF16 RMS norm 256-thread (8 warps, 32B LDS)
    out.append(emit_kernel("k_rms_norm_bf16_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u16 * xp = (const u16 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    u16 * yp = (u16 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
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
            float ws = warp_sum_dpp_(sum);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                      + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
            float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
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
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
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
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
              + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
    float inv = fast_rsqrtf_(tot / (float) ne0 + eps);
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        yp[idx] = f32_to_bf16(bf16_to_f32(xp[idx]) * inv);
    }
"""))
    # LayerNorm F32 (warp_sum_dpp_ zero barriers) + 256-thread variant
    out.append(emit_kernel("k_norm_f32",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xp = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * yp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) sum += *(const float *) (xp + (u64) idx * a_nb0);
    float mean = warp_sum_dpp_(sum) / (float) ne0;
    float var = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float x = *(const float *) (xp + (u64) idx * a_nb0) - mean;
        var += x * x;
    }
    float inv = fast_rsqrtf_(warp_sum_dpp_(var) / (float) ne0 + eps);
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float x = *(const float *) (xp + (u64) idx * a_nb0) - mean;
        *(float *) (yp + (u64) idx * d_nb0) = x * inv;
    }
"""))
    out.append(emit_kernel("k_norm_f32_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xpb = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * ypb = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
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
            float ws = warp_sum_dpp_(sum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float mean = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                        + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]) / (float) ne0;
            float var = 0.0f;
            for (u32 j = 0u; j < cnt; ++j) {
                f32x4 d = buf[j] - mean;
                buf[j] = d;
                var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
            }
            float wv = warp_sum_dpp_(var);
            if (lane == 0u) lds_v[wid] = wv;
            BARRIER();
            float tot_v = lds_v[0] + lds_v[1] + lds_v[2] + lds_v[3]
                        + lds_v[4] + lds_v[5] + lds_v[6] + lds_v[7];
            float inv = fast_rsqrtf_(tot_v / (float) ne0 + eps);
            u32 j = 0u;
            for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = buf[j++] * inv;
            return;
        }
        float sum = 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = xp4[idx];
            sum += v[0] + v[1] + v[2] + v[3];
        }
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float mean = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                    + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]) / (float) ne0;
        float var = 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 d = xp4[idx] - mean;
            var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
        }
        float wv = warp_sum_dpp_(var);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float tot_v = lds_v[0] + lds_v[1] + lds_v[2] + lds_v[3]
                    + lds_v[4] + lds_v[5] + lds_v[6] + lds_v[7];
        float inv = fast_rsqrtf_(tot_v / (float) ne0 + eps);
        for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = (xp4[idx] - mean) * inv;
        return;
    }
    const float * xp = (const float *) xpb;
    float * yp = (float *) ypb;
    float sum = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) sum += xp[idx];
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float mean = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]) / (float) ne0;
    float var = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float x = xp[idx] - mean;
        var += x * x;
    }
    float wv = warp_sum_dpp_(var);
    if (lane == 0u) lds_v[wid] = wv;
    BARRIER();
    float tot_v = lds_v[0] + lds_v[1] + lds_v[2] + lds_v[3]
                + lds_v[4] + lds_v[5] + lds_v[6] + lds_v[7];
    float inv = fast_rsqrtf_(tot_v / (float) ne0 + eps);
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        yp[idx] = (xp[idx] - mean) * inv;
    }
"""))
    return out

def emit_fused_decode_kernels():
    out = []
    # Fused RMS_NORM(x, eps) * w (supports row-broadcast w or full-shape w via w_nb1/w_nb2/w_nb3)
    out.append(emit_kernel("k_rms_norm_mul_f32_v4_32",
        ["const u8 * src", "const u8 * w", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "float eps"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u64 rows = (u64) ne1 * ne2 * ne3;
    if ((u64) row >= rows) return;
    u32 i1 = row % ne1;
    u32 tmp = row / ne1;
    u32 i2 = tmp % ne2;
    u32 i3 = tmp / ne2;
    const f32x4 * sp = (const f32x4 *) (src + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3);
    const f32x4 * wp = (const f32x4 *) (w   + (u64) i1 * w_nb1 + (u64) i2 * w_nb2 + (u64) i3 * w_nb3);
    f32x4 * dp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float) ne0 + eps);
        if (lane < n4) dp[lane] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane], w0 = wp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float) ne0 + eps);
        dp[lane] = (f32x4){v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]};
        if (lane + 32u < n4) dp[lane + 32u] = (f32x4){v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]};
        return;
    }
    if (n4 <= 256u) {
        f32x4 vc[8];
        float sum = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 idx = lane + c * 32u;
            f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
            vc[c] = v;
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float) ne0 + eps);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 idx = lane + c * 32u;
            if (idx < n4) {
                f32x4 wv = wp[idx], v = vc[c];
                dp[idx] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
            }
        }
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float total = warp_sum_dpp_(sum);
    float scale = fast_rsqrtf_(total / (float) ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        f32x4 wv = wp[i];
        dp[i] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
    }
"""))
    out.append(emit_kernel("k_act_mul_f32_v4",
        ["const float * x", "const float * y", "float * dst", "u32 n", "u32 is_silu"], """
    const u32 idx = WG_X() * 256u + LID_X();
    if (idx >= (n >> 2)) return;
    f32x4 vx = ((const f32x4 *) x)[idx];
    f32x4 vy = ((const f32x4 *) y)[idx];
    f32x4 vr;
    #pragma unroll
    for (u32 k = 0; k < 4u; ++k) {
        float s = 1.0f / (1.0f + fast_expf_(-vx[k]));
        vr[k] = (is_silu ? (vx[k] * s) : s) * vy[k];
    }
    ((f32x4 *) dst)[idx] = vr;
"""))
    out.append(emit_kernel("k_moe_router_topk_f32",
        ["const float * logits", "const float * bias", "i32 * idx_dst", "float * probs_dst",
         "u32 n_exp", "u32 k_top", "u32 n_rows", "float sm_scale", "float clamp_min", "float clamp_max",
         "u64 l_nb1", "u64 i_nb1", "u64 p_nb1"], r"""
    const u32 lane = LID_X();
    const u32 row  = WG_X();
    if (row >= n_rows) return;
    const float * lr = (const float *)((const u8 *)logits + (u64)row * l_nb1);
    i32 * ir = (i32 *)((u8 *)idx_dst + (u64)row * i_nb1);
    float * pr = (float *)((u8 *)probs_dst + (u64)row * p_nb1);
    // Each lane owns 8 CONTIGUOUS experts [base .. base+7] so lane_a < lane_b => idx_a < idx_b!
    const u32 base = lane * 8u;
    const bool pre_sm = (clamp_min >= 0.0f);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (base + 7u < n_exp && (((u64)lr) & 15u) == 0u) {
        f32x4 a = *(const f32x4 *)(lr + base);
        f32x4 b = *(const f32x4 *)(lr + base + 4u);
        if (bias) {
            if ((((u64)bias) & 15u) == 0u) {
                a += *(const f32x4 *)(bias + base);
                b += *(const f32x4 *)(bias + base + 4u);
            } else {
                a[0]+=bias[base+0u]; a[1]+=bias[base+1u]; a[2]+=bias[base+2u]; a[3]+=bias[base+3u];
                b[0]+=bias[base+4u]; b[1]+=bias[base+5u]; b[2]+=bias[base+6u]; b[3]+=bias[base+7u];
            }
        }
        v0 = a[0]; v1 = a[1]; v2 = a[2]; v3 = a[3];
        v4 = b[0]; v5 = b[1]; v6 = b[2]; v7 = b[3];
    } else {
        v0 = (base + 0u < n_exp) ? (lr[base + 0u] + (bias ? bias[base + 0u] : 0.0f)) : neg_inf_f();
        v1 = (base + 1u < n_exp) ? (lr[base + 1u] + (bias ? bias[base + 1u] : 0.0f)) : neg_inf_f();
        v2 = (base + 2u < n_exp) ? (lr[base + 2u] + (bias ? bias[base + 2u] : 0.0f)) : neg_inf_f();
        v3 = (base + 3u < n_exp) ? (lr[base + 3u] + (bias ? bias[base + 3u] : 0.0f)) : neg_inf_f();
        v4 = (base + 4u < n_exp) ? (lr[base + 4u] + (bias ? bias[base + 4u] : 0.0f)) : neg_inf_f();
        v5 = (base + 5u < n_exp) ? (lr[base + 5u] + (bias ? bias[base + 5u] : 0.0f)) : neg_inf_f();
        v6 = (base + 6u < n_exp) ? (lr[base + 6u] + (bias ? bias[base + 6u] : 0.0f)) : neg_inf_f();
        v7 = (base + 7u < n_exp) ? (lr[base + 7u] + (bias ? bias[base + 7u] : 0.0f)) : neg_inf_f();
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

    // Find initial local max (lm, li) with smaller-index tie-breaking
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
        float gbv = warp_max_dpp_(lm);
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
        float inv = 1.0f / denom;
        if (lane < k_top) {
            ir[lane] = (i32) out_i;
            pr[lane] = out_v * inv;
        }
    } else {
        float sv = (lane < k_top) ? (out_v * sm_scale) : neg_inf_f();
        float km = warp_max_dpp_(sv);
        float ke = (lane < k_top) ? fast_expf_(sv - km) : 0.0f;
        float ks = warp_sum_dpp_(ke);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32) out_i;
            pr[lane] = ke * kinv;
        }
    }
"""))

    out.append(emit_kernel("k_add_softplus_mul_f32",
        ["const float * a", "const float * b", "const float * c", "float * dst", "u32 n", "u32 b_ne0", "u32 c_ne0"], r"""
    const u32 i = WG_X() * 256u + LID_X();
    if (i >= n) return;
    float x = a[i] + b[i % b_ne0];
    float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
    dst[i] = sp * c[i % c_ne0];
"""))
    out.append(emit_kernel("k_add_multi_f32_v4",
        ["const u8 * s0", "const u8 * s1", "const u8 * s2", "const u8 * s3",
         "const u8 * s4", "const u8 * s5", "const u8 * s6", "const u8 * s7",
         "u8 * dst", "u32 n", "u32 cnt"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i * 4u >= n) return;
    f32x4 sum = ((const f32x4 *)s0)[i] + ((const f32x4 *)s1)[i] + ((const f32x4 *)s2)[i];
    if (cnt > 3u) sum += ((const f32x4 *)s3)[i];
    if (cnt > 4u) sum += ((const f32x4 *)s4)[i];
    if (cnt > 5u) sum += ((const f32x4 *)s5)[i];
    if (cnt > 6u) sum += ((const f32x4 *)s6)[i];
    if (cnt > 7u) sum += ((const f32x4 *)s7)[i];
    ((f32x4 *)dst)[i] = sum;
"""))
    return out

def emit_rope_kernels():
    out = []
    rope_body = r"""
    const u32 lane = LID_X() & 31u;
    const u32 warp_id = WG_X() * wpw + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (rows == 0u) return;

    // Hoist (cos, sin) across heads: all RoPE modes in this kernel (normal, NeoX,
    // MROPE, IMROPE, freq_factors, YaRN ext_factor) depend only on (pos[i2], p), never on head i1!
    // Keep >= 160 active warps (>= 4 waves/CU across 40 CUs) so decode keeps full parallelism.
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
            u32 sector = (p < sect_dims) ? p : (p % sect_dims);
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
            for (u32 h = h0; h < h1; ++h) {
                const u8 * sp = sp_tok + (u64) h * s_nb1;
                u8 * dp = dp_tok + (u64) h * d_nb1;
                LOAD_PAIR(n_offs + 2u * p, x0, x1);
                STORE_PAIR(n_offs + 2u * p, x0 * c - x1 * sn, x0 * sn + x1 * c);
            }
        } else {
            for (u32 h = h0; h < h1; ++h) {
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
    const float log2_ts = log2f(theta_scale);
    const float inv_corr = (ext_factor != 0.0f) ? (1.0f / fmaxf_(0.001f, corr1 - corr0)) : 0.0f;
    for (u32 p = lane; p < npairs; p += 32u) {
        const float ff = freq ? freq[p] : 1.0f;
        const u32 sector = p % sect_dims;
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
        LOAD_PAIR_STRIDE(p, n_dims, x0, x1);
        STORE_PAIR_STRIDE(p, n_dims, x0 * c - x1 * sn, x0 * sn + x1 * c);
    }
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
                   "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    rope_vision_params = ["const u8 * src", "u8 * dst",
                          "const i32 * pos", "const float * freq",
                          "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                          "u32 n_dims", "u32 mode", "u32 n_offs",
                          "u32 s0", "u32 s1", "u32 s2", "u32 s3",
                          "float theta_scale", "float freq_scale",
                          "float ext_factor", "float mscale",
                          "float corr0", "float corr1", "float sin_sign",
                          "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                          "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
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
    undef_macros = """
#undef LOAD_PAIR
#undef STORE_PAIR
#undef LOAD_PAIR_STRIDE
#undef STORE_PAIR_STRIDE
#undef LOAD_ONE
#undef STORE_ONE
#undef COPY_TAIL
"""
    out.append(emit_kernel("k_rope_f32", rope_params, f32_macros + rope_body + undef_macros))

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
    out.append(emit_kernel("k_rope_fp16", rope_params + ["u32 is_bf16"], fp16_macros + rope_body + undef_macros))

    vis_macros = r"""
#define LOAD_PAIR_STRIDE(i, st, x0, x1) \
    u32 _es = (dtype == 0u) ? 4u : 2u; \
    float x0 = load_float_type(sp, (u64)(i) * _es, dtype); \
    float x1 = load_float_type(sp, (u64)((i) + (st)) * _es, dtype)
#define STORE_PAIR_STRIDE(i, st, y0, y1) \
    store_float_type(dp, (u64)(i) * _es, dtype, (y0)); \
    store_float_type(dp, (u64)((i) + (st)) * _es, dtype, (y1))
"""
    out.append(emit_kernel("k_rope_vision", rope_vision_params + ["u32 dtype"],
                           vis_macros + rope_vision_body + "\n#undef LOAD_PAIR_STRIDE\n#undef STORE_PAIR_STRIDE\n"))
    return out

def emit_softmax_kernel():
    params = ["const u8 * a", "const u8 * mask", "const float * sinks", "u8 * dst",
              "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
              "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
              "float scale", "float max_bias",
              "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
              "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
              "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    body32 = r"""
    const u32 lane = LID_X();
    const u32 row = WG_X();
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
        float mx = warp_max_dpp_(lmax);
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
        float sum = warp_sum_dpp_(lsum);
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
    float mx = warp_max_dpp_(lmax);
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
    float sum = warp_sum_dpp_(lsum);
    if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
    for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] *= inv;
"""
    body256 = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_m[8];
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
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
            float wm = warp_max_dpp_(lmax);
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
            float ws = warp_sum_dpp_(lsum);
            if (lane == 0u) lds_s[wid] = ws;
            BARRIER();
            float sum = lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                      + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7];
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
        float wm = warp_max_dpp_(lmax);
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
        float ws = warp_sum_dpp_(adj);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sum = lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                  + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7];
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
        float wm = warp_max_dpp_(lmax);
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
        float ws = warp_sum_dpp_(lsum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sum = lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                  + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7];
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
    float wm = warp_max_dpp_(lmax);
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
    float ws = warp_sum_dpp_(lsum);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float sum = lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
              + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7];
    if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = sum == 0.0f ? 0.0f : fast_rcpf_(sum);
    for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] *= inv;
"""
    return emit_kernel("k_softmax", params, body32) + "\n" + emit_kernel("k_softmax_256", params, body256)

def emit_wave7b_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    occ16_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"

    # Safe compiler-tracked GFX1151 slc-only (SLC=1, DLC=0) raw buffer helpers (CK_BUFFER_RESOURCE_3RD_DWORD=0x31004000u)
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
static inline float w7_zip4_dot8_(
    u32x2 sm, u32 ex, u32 p0, u32 p1, u32 p2, u32 p3,
    f32x4 ba, f32x4 bb)
{
    const u32 s0   = (ex & 0x000fu) | ((ex & 0x00f0u) << 4) | ((ex & 0x0f00u) << 8) | ((ex & 0xf000u) << 12);
    const u32 idx0 = s0 & 0x07070707u;
    const u32 lo0  = __builtin_amdgcn_perm(p1, p0, idx0);
    const u32 hi0  = __builtin_amdgcn_perm(p3, p2, idx0);
    const u32 m0   = ((s0 >> 3) & 0x01010101u) * 0xffu;
    const u32 ep0  = (lo0 & ~m0) | (hi0 & m0);
    const u32 exh  = ex >> 16;
    const u32 s1   = (exh & 0x000fu) | ((exh & 0x00f0u) << 4) | ((exh & 0x0f00u) << 8) | ((exh & 0xf000u) << 12);
    const u32 idx1 = s1 & 0x07070707u;
    const u32 lo1  = __builtin_amdgcn_perm(p1, p0, idx1);
    const u32 hi1  = __builtin_amdgcn_perm(p3, p2, idx1);
    const u32 m1   = ((s1 >> 3) & 0x01010101u) * 0xffu;
    const u32 ep1  = (lo1 & ~m1) | (hi1 & m1);
    const u32 sm0 = sm[0], sm1 = sm[1];
    const u32 f0 = w7_z3c_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, sm0, 0x00000c0cu));
    const u32 f1 = w7_z3c_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, sm0, 0x01010c0cu));
    const u32 f2 = w7_z3c_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, sm0, 0x02020c0cu));
    const u32 f3 = w7_z3c_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, sm0, 0x03030c0cu));
    const float r0 = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
                   + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    const u32 f4 = w7_z3c_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, sm1, 0x00000c0cu));
    const u32 f5 = w7_z3c_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, sm1, 0x01010c0cu));
    const u32 f6 = w7_z3c_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, sm1, 0x02020c0cu));
    const u32 f7 = w7_z3c_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, sm1, 0x03030c0cu));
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

    # ------------------------------------------------------------------
    # Target 3: Safe slc-only (SLC=1, DLC=0) MALL-bypass kernels
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Target 1A: Contiguous 4-row interleaved HC_UP ([half0: sm01(512B)+ex01(256B)][half1: sm23(512B)+ex23(256B)])
    # ------------------------------------------------------------------
    hc_zip_params = [
        "const u8 * zbuf", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "float scale", "u64 esc_off_byte", "u64 esc_dat_byte", "u64 x_nb1"
    ]
    for mode, sfx in (("rt", ""),):
        ld_blk = """
    const u8 * p = zbuf + 256u + (u64) i0 * 1536u;
    u32x4 sm01 = LD_RT_U32X4_((const u32x4 *)(p + lane * 16u));
    u32x2 ex01 = LD_RT_U32X2_((const u32x2 *)(p + 512u + lane * 8u));
    u32x4 sm23 = LD_RT_U32X4_((const u32x4 *)(p + 768u + lane * 16u));
    u32x2 ex23 = LD_RT_U32X2_((const u32x2 *)(p + 1280u + lane * 8u));
"""
        out.append(emit_kernel("k_mv_hc_pre_packed_zip_bf16", hc_zip_params + ["u32 kfd_slc"], f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const u32 pal_v = (lane < 16u) ? ((const u32 *) zbuf)[lane] : 0u;
{ld_blk}
    const float * hf = (const float *) h;
    const f32x4 * bv = (const f32x4 *) hf;
    f32x4 ba = bv[lane * 2u], bb = bv[lane * 2u + 1u];
    float a0 = zip_bf16_dot8_((u32x2){{sm01[0], sm01[1]}}, ex01[0], pal_v, ba, bb);
    float a1 = zip_bf16_dot8_((u32x2){{sm01[2], sm01[3]}}, ex01[1], pal_v, ba, bb);
    float a2 = zip_bf16_dot8_((u32x2){{sm23[0], sm23[1]}}, ex23[0], pal_v, ba, bb);
    float a3 = zip_bf16_dot8_((u32x2){{sm23[2], sm23[3]}}, ex23[1], pal_v, ba, bb);
    float s0, s1, s2, s3;
    warp_sum4_(&s0, &s1, &s2, &s3, a0, a1, a2, a3, lane);
    if (esc_off_byte) {{
        float fix_l = 0.0f;
        if (lane < 4u) {{
            fix_l = zip_bf16_esc_fixup_(zbuf, esc_off_byte, esc_dat_byte, i0 * 4u + lane, hf);
        }}
        union {{ float f; u32 u; }} fx_; fx_.f = fix_l;
        s0 += u32_as_f32_(shfl_u32_(fx_.u, 0u));
        s1 += u32_as_f32_(shfl_u32_(fx_.u, 1u));
        s2 += u32_as_f32_(shfl_u32_(fx_.u, 2u));
        s3 += u32_as_f32_(shfl_u32_(fx_.u, 3u));
    }}
    if (lane == 0u) {{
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
    }}
""", occ16_128))

    # Contiguous 4-row interleaved HC_UP Q8_0 ([half0: q01(512B)+sc01(32B)][half1: q23(512B)+sc23(32B)] = 1088B, 64B-aligned!)
    hc_q8_params = [
        "const u8 * pbuf", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "float scale", "u64 x_nb1"
    ]
    for mode, sfx in (("rt", ""),):
        out.append(emit_kernel("k_mv_hc_pre_packed_q8_0", hc_q8_params + ["u32 kfd_slc"], """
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


    # ------------------------------------------------------------------
    # Target 2: Contiguous-Row ZipBF16-3 (fmt=3: [tiles][rel_off][esc_bytes], v_perm_b32 + v_bfi_b32, pipelined, runtime kfd_slc aux=4/0)
    # ------------------------------------------------------------------
    z3c_params = ["const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
                  "u32 n", "u32 k", "u64 row_off_byte", "u32 rel_pad", "u64 c_nb0", "u32 kfd_slc"]
    def z3c_loop_body(is_slc):
        ld64 = "w7_ld_slc_b64_" if is_slc else "w7_ld_c_b64_"
        ld32 = "w7_ld_slc_b32_" if is_slc else "w7_ld_c_b32_"
        slc_u = "1u" if is_slc else "0u"
        return f"""
        if (__builtin_expect(e_cend == e_cbeg, 1)) {{
            const u32 n_t = t_end - t_beg;
            if (n_t == 1u) {{
                const u32 toff0 = t_beg * 352u;
                const u32 bi0   = (t_beg * 32u + lane) * 2u;
                const f32x4 ba_0 = bv[bi0];
                const f32x4 bb_0 = bv[bi0 + 1u];
                const u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                const u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_0, bb_0);
            }} else {{
                const u32 toff0 = t_beg * 352u;
                const u32 toff1 = (t_beg + 1u) * 352u;
                u32   ex_0 = {ld32}(r_row, toff0 + ex_off);
                u32x2 sm_0 = {ld64}(r_row, toff0 + sm_off);
                u32   ex_1 = {ld32}(r_row, toff1 + ex_off);
                u32x2 sm_1 = {ld64}(r_row, toff1 + sm_off);
                #pragma clang loop unroll(disable)
                for (u32 t = t_beg; t + 2u < t_end; ++t) {{
                    const u32 bi_c   = (t * 32u + lane) * 2u;
                    const u32 toff_2 = (t + 2u) * 352u;
                    const f32x4 ba_c = bv[bi_c];
                    const f32x4 bb_c = bv[bi_c + 1u];
                    const u32   ex_2 = {ld32}(r_row, toff_2 + ex_off);
                    const u32x2 sm_2 = {ld64}(r_row, toff_2 + sm_off);
                    __builtin_amdgcn_sched_barrier(0);
                    acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_c, bb_c);
                    sm_0 = sm_1; ex_0 = ex_1;
                    sm_1 = sm_2; ex_1 = ex_2;
                }}
                {{
                    const u32 bi_a = ((t_end - 2u) * 32u + lane) * 2u;
                    const f32x4 ba_a = bv[bi_a];
                    const f32x4 bb_a = bv[bi_a + 1u];
                    const u32 bi_b = ((t_end - 1u) * 32u + lane) * 2u;
                    const f32x4 ba_b = bv[bi_b];
                    const f32x4 bb_b = bv[bi_b + 1u];
                    acc += w7_z3c_dot8_noesc_(sm_0, ex_0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_a, bb_a);
                    acc += w7_z3c_dot8_noesc_(sm_1, ex_1, pal_lo, pal_hi, w_lo, w_hi, b_sh, ba_b, bb_b);
                }}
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
                const u32 bi_c   = (t * 32u + lane) * 2u;
                const u32 toff_n = (t + 1u) * 352u;
                const f32x4 ba_c = bv[bi_c];
                const f32x4 bb_c = bv[bi_c + 1u];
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
                const u32 bi_e   = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba_e = bv[bi_e];
                const f32x4 bb_e = bv[bi_e + 1u];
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
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    w7_cu32_p rel_p32 = (w7_cu32_p)(u64)(row_ptr + rel_base);
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    w7_cf32x4_p bv = (w7_cf32x4_p)(u64)b;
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
    out.append(emit_kernel("k_mv1_zip3c_bf16_slc", z3c_params, f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = 0u, t_end = nsteps;
{z3c_loop}
    float res = warp_sum_dpp_(acc);
    if (lane == 0u) {{
        w7_cf32_p ap = (w7_cf32_p)(u64)add_p;
        *(w7_f32_p)(u64)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
""", occ16_128))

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
    float wsum = warp_sum_dpp_(acc);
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
        const u32 bi0   = (t_beg * 32u + lane) * 2u;
        u32   ex_c = {ld32}(r_row, toff0 + ex_off);
        u32x2 sm_c = {ld64}(r_row, toff0 + sm_off);
        f32x4 ba_c = bv[bi0];
        f32x4 bb_c = bv[bi0 + 1u];
        u32   e0_t = e_cbeg;
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t + 1u < t_end; ++t) {{
            const u32 toff_n = (t + 1u) * 352u;
            const u32 bi_n   = ((t + 1u) * 32u + lane) * 2u;
            const u32   ex_n = {ld32}(r_row, toff_n + ex_off);
            const u32x2 sm_n = {ld64}(r_row, toff_n + sm_off);
            const f32x4 ba_n = bv[bi_n];
            const f32x4 bb_n = bv[bi_n + 1u];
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
    w7_cf32x4_p bv = (w7_cf32x4_p)(u64)b;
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
    out.append(emit_kernel("k_mv_sk_zip3c_bf16_slc", z3c_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = (wid * nsteps) >> 2;
    const u32 t_end  = ((wid + 1u) * nsteps) >> 2;
{z3c_loop_sk4}
    float wsum = warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        w7_cf32_p ap = (w7_cf32_p)(u64)add_p;
        *(w7_f32_p)(u64)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
""", occ16_128))

    return out

# === WAVE-11B DEFAULT F16 KV CACHE KERNELS END ===



# === WAVE-12 06_hc_pre_wmma ===
# === WAVE-12 (06_hc_pre_and_dsv4_ops) KERNELS START ===
def emit_w12_06_hc_pre_and_dsv4_ops_kernels():
    out = []

    # Local address_space(1)-clean helpers (uniquely prefixed w12_hc_ to prevent collisions)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w12_hc_buf_rsrc_(w8b_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        (short)0, (int)nbytes, 0x31004000u);
}
static inline u32x4 w12_hc_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32x2 w12_hc_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.uv;
}
static inline f32x2 w12_hc_ld_slc_f32x2_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x2 iv; f32x2 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.fv;
}
static inline f32x4 w12_hc_ld_slc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w7_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.fv;
}
static inline void w12_hc_st_nt_f32x4_(f32x4 v, w8b_ptr_t p) {
    __builtin_nontemporal_store(v, (__attribute__((address_space(1))) f32x4 *)p);
}
static inline void w12_hc_st_nt_f32x2_(f32x2 v, w8b_ptr_t p) {
    union { f32x2 f; u64 u; } cv;
    cv.f = v;
    __builtin_nontemporal_store(cv.u, (__attribute__((address_space(1))) u64 *)p);
}
static inline u32 w12_hc_pack_bf16x2_(float a, float b) {
    union { float f; u32 u; } va, vb;
    va.f = a; vb.f = b;
    u32 ua = va.u, ub = vb.u;
    u32 ra = ((ua & 0x7fffffffu) > 0x7f800000u) ? (ua | 0x00400000u) : (ua + 0x7fffu + ((ua >> 16) & 1u));
    u32 rb = ((ub & 0x7fffffffu) > 0x7f800000u) ? (ub | 0x00400000u) : (ub + 0x7fffu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}
static inline i16x16 w12_hc_lds_load_a_bk64_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; i16x16 i; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.i;
}
""")

    # ------------------------------------------------------------------
    # 1. k_hc_wmma_pre_bf16:
    #    BM=64, BN=64, BK=64, bx=256 (wm=0..1 x 32, wn=0..3 x 16),
    #    kb-OUTER / s-INNER double-buffered la[2*64*64] (16KB) + lb[2*64*64] (16KB) = 32KB LDS (2 WGs/CU),
    #    8 f32x8 accumulators (64 VGPRs, ~136-148 peak VGPRs <= 192, 0 spills, 0 priv),
    #    stride-2 M-interleaved fa0/fa1 -> 100% 128B full-cacheline f32x2 x_hc reads & dst stores!
    # ------------------------------------------------------------------
    def _w12_wmma_stage(s_idx):
        la_cur_slot = s_idx & 1
        la_nxt_slot = la_cur_slot ^ 1
        g0 = f"g{s_idx}_0"
        g1 = f"g{s_idx}_1"
        if s_idx < 3:
            w_prefetch = f"""
            u32x4 na0 = (row0 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s{s_idx + 1} + row0) * w_nb1 + k_off) : (u32x4){{0,0,0,0}};
            u32x4 na1 = (row1 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s{s_idx + 1} + row1) * w_nb1 + k_off) : (u32x4){{0,0,0,0}};"""
            w_store = f"""
            *(__attribute__((address_space(3))) u32x4 *)(la + {la_nxt_slot * 4096}u + a_off0) = na0;
            *(__attribute__((address_space(3))) u32x4 *)(la + {la_nxt_slot * 4096}u + a_off1) = na1;"""
            bar_str = "            BARRIER();"
        else:
            w_prefetch = """
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                if (row0 < n_embd) na0 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s0 + row0) * w_nb1 + k_nxt_a);
                if (row1 < n_embd) na1 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s0 + row1) * w_nb1 + k_nxt_a);
            }"""
            w_store = """
            if (kb + 1u < 4u) {
                *(__attribute__((address_space(3))) u32x4 *)(la + a_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + a_off1) = na1;
                BARRIER();
            }"""
            bar_str = ""

        if s_idx == 0:
            b_prefetch = """
            f32x4 bf0 = {0.0f,0.0f,0.0f,0.0f}, bf1 = {0.0f,0.0f,0.0f,0.0f};
            if (kb + 1u < 4u && tok0 < nt) {
                w8b_cptr_t bp0 = lo + (u64)tok0 * lo_nb1 + k_nxt_b;
                bf0 = *(const __attribute__((address_space(1))) f32x4 *)(bp0);
                bf1 = *(const __attribute__((address_space(1))) f32x4 *)(bp0 + 16u);
            }"""
            b_store = """
            if (kb + 1u < 4u) {
                u32x4 vb0 = (tok0 < nt) ? (u32x4){
                    w12_hc_pack_bf16x2_(bf0[0], bf0[1]), w12_hc_pack_bf16x2_(bf0[2], bf0[3]),
                    w12_hc_pack_bf16x2_(bf1[0], bf1[1]), w12_hc_pack_bf16x2_(bf1[2], bf1[3])
                } : (u32x4){0,0,0,0};
                *(__attribute__((address_space(3))) u32x4 *)(lb + nxt_b * 4096u + b_off0) = vb0;
            }"""
        elif s_idx == 1:
            b_prefetch = """
            f32x4 bf0 = {0.0f,0.0f,0.0f,0.0f}, bf1 = {0.0f,0.0f,0.0f,0.0f};
            if (kb + 1u < 4u && tok1 < nt) {
                w8b_cptr_t bp1 = lo + (u64)tok1 * lo_nb1 + k_nxt_b;
                bf0 = *(const __attribute__((address_space(1))) f32x4 *)(bp1);
                bf1 = *(const __attribute__((address_space(1))) f32x4 *)(bp1 + 16u);
            }"""
            b_store = """
            if (kb + 1u < 4u) {
                u32x4 vb1 = (tok1 < nt) ? (u32x4){
                    w12_hc_pack_bf16x2_(bf0[0], bf0[1]), w12_hc_pack_bf16x2_(bf0[2], bf0[3]),
                    w12_hc_pack_bf16x2_(bf1[0], bf1[1]), w12_hc_pack_bf16x2_(bf1[2], bf1[3])
                } : (u32x4){0,0,0,0};
                *(__attribute__((address_space(3))) u32x4 *)(lb + nxt_b * 4096u + b_off1) = vb1;
            }"""
        else:
            b_prefetch = ""
            b_store = ""

        return f"""        {{
{w_prefetch}{b_prefetch}
            const __attribute__((address_space(3))) f16 * la_rd = la + {la_cur_slot * 4096}u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 ks = 0u; ks < 64u; ks += 16u) {{
                i16x16 fb  = w8b_lds_load_i16x16_bk64_s_(lb_rd, b_r, ks);
                i16x16 fa0 = w12_hc_lds_load_a_bk64_(la_rd, a_r0, ks);
                i16x16 fa1 = w12_hc_lds_load_a_bk64_(la_rd, a_r1, ks);
                {g0} = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb, fa0, {g0});
                {g1} = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb, fa1, {g1});
            }}
            __builtin_amdgcn_s_setprio(0);{w_store}{b_store}
{bar_str}
        }}"""

    def _w12_epilogue_pairs(slc_mode):
        blocks = []
        for p in range(4):
            ii0 = 2 * p
            ii1 = 2 * p + 1
            if slc_mode:
                ld0 = """
                const u32 o0 = (u32)((u64)lt0 * x_nb2 + (u64)em2 * 4u);
                x0a = w12_hc_ld_slc_f32x2_(rx0, o0);
                x1a = w12_hc_ld_slc_f32x2_(rx1, o0);
                x2a = w12_hc_ld_slc_f32x2_(rx2, o0);
                x3a = w12_hc_ld_slc_f32x2_(rx3, o0);"""
                ld1 = """
                const u32 o1 = (u32)((u64)lt1 * x_nb2 + (u64)em2 * 4u);
                x0b = w12_hc_ld_slc_f32x2_(rx0, o1);
                x1b = w12_hc_ld_slc_f32x2_(rx1, o1);
                x2b = w12_hc_ld_slc_f32x2_(rx2, o1);
                x3b = w12_hc_ld_slc_f32x2_(rx3, o1);"""
            else:
                ld0 = """
                const u64 o0 = (u64)lt0 * x_nb2 + (u64)em2 * 4u;
                x0a = *(const __attribute__((address_space(1))) f32x2 *)(x_s0 + o0);
                x1a = *(const __attribute__((address_space(1))) f32x2 *)(x_s1 + o0);
                x2a = *(const __attribute__((address_space(1))) f32x2 *)(x_s2 + o0);
                x3a = *(const __attribute__((address_space(1))) f32x2 *)(x_s3 + o0);"""
                ld1 = """
                const u64 o1 = (u64)lt1 * x_nb2 + (u64)em2 * 4u;
                x0b = *(const __attribute__((address_space(1))) f32x2 *)(x_s0 + o1);
                x1b = *(const __attribute__((address_space(1))) f32x2 *)(x_s1 + o1);
                x2b = *(const __attribute__((address_space(1))) f32x2 *)(x_s2 + o1);
                x3b = *(const __attribute__((address_space(1))) f32x2 *)(x_s3 + o1);"""

            blocks.append(f"""            {{
                const u32 lt0 = lt_b + {ii0 * 2}u;
                const u32 lt1 = lt_b + {ii1 * 2}u;
                const bool v0 = (lt0 < rem_tok);
                const bool v1 = (lt1 < rem_tok);
                f32x2 x0a = {{0.0f, 0.0f}}, x1a = {{0.0f, 0.0f}}, x2a = {{0.0f, 0.0f}}, x3a = {{0.0f, 0.0f}};
                f32x2 x0b = {{0.0f, 0.0f}}, x1b = {{0.0f, 0.0f}}, x2b = {{0.0f, 0.0f}}, x3b = {{0.0f, 0.0f}};
                if (v0) {{{ld0}
                }}
                if (v1) {{{ld1}
                }}
                // Compute all 16 sigmoids while x0a..x3b are in flight from DRAM/MALL!
                float s0a0 = fast_rcpf_(1.0f + fast_expf_(-g0_0[{ii0}]));
                float s1a0 = fast_rcpf_(1.0f + fast_expf_(-g1_0[{ii0}]));
                float s2a0 = fast_rcpf_(1.0f + fast_expf_(-g2_0[{ii0}]));
                float s3a0 = fast_rcpf_(1.0f + fast_expf_(-g3_0[{ii0}]));
                float s0a1 = fast_rcpf_(1.0f + fast_expf_(-g0_1[{ii0}]));
                float s1a1 = fast_rcpf_(1.0f + fast_expf_(-g1_1[{ii0}]));
                float s2a1 = fast_rcpf_(1.0f + fast_expf_(-g2_1[{ii0}]));
                float s3a1 = fast_rcpf_(1.0f + fast_expf_(-g3_1[{ii0}]));
                float s0b0 = fast_rcpf_(1.0f + fast_expf_(-g0_0[{ii1}]));
                float s1b0 = fast_rcpf_(1.0f + fast_expf_(-g1_0[{ii1}]));
                float s2b0 = fast_rcpf_(1.0f + fast_expf_(-g2_0[{ii1}]));
                float s3b0 = fast_rcpf_(1.0f + fast_expf_(-g3_0[{ii1}]));
                float s0b1 = fast_rcpf_(1.0f + fast_expf_(-g0_1[{ii1}]));
                float s1b1 = fast_rcpf_(1.0f + fast_expf_(-g1_1[{ii1}]));
                float s2b1 = fast_rcpf_(1.0f + fast_expf_(-g2_1[{ii1}]));
                float s3b1 = fast_rcpf_(1.0f + fast_expf_(-g3_1[{ii1}]));
                if (v0) {{
                    f32x2 dv0 = {{
                        (x0a[0] * s0a0 + x1a[0] * s1a0 + x2a[0] * s2a0 + x3a[0] * s3a0) * scale,
                        (x0a[1] * s0a1 + x1a[1] * s1a1 + x2a[1] * s2a1 + x3a[1] * s3a1) * scale
                    }};
                    w8b_ptr_t dp0 = d_em + (u64)lt0 * d_nb1;
                    if (use_nt_d) w12_hc_st_nt_f32x2_(dv0, dp0);
                    else *(__attribute__((address_space(1))) f32x2 *)dp0 = dv0;
                }}
                if (v1) {{
                    f32x2 dv1 = {{
                        (x0b[0] * s0b0 + x1b[0] * s1b0 + x2b[0] * s2b0 + x3b[0] * s3b0) * scale,
                        (x0b[1] * s0b1 + x1b[1] * s1b1 + x2b[1] * s2b1 + x3b[1] * s3b1) * scale
                    }};
                    w8b_ptr_t dp1 = d_em + (u64)lt1 * d_nb1;
                    if (use_nt_d) w12_hc_st_nt_f32x2_(dv1, dp1);
                    else *(__attribute__((address_space(1))) f32x2 *)dp1 = dv1;
                }}
            }}""")
        return "\n".join(blocks)

    odd_tail_stmts = "\n".join(
        f"""        {{
            const u32 lt = lt_b + {ii * 2}u;
            if (lt < rem_tok) {{
                const u64 xo = (u64)lt * x_nb2 + (u64)em2 * 4u;
                float x0 = *(const __attribute__((address_space(1))) float *)(x_s0 + xo);
                float x1 = *(const __attribute__((address_space(1))) float *)(x_s1 + xo);
                float x2 = *(const __attribute__((address_space(1))) float *)(x_s2 + xo);
                float x3 = *(const __attribute__((address_space(1))) float *)(x_s3 + xo);
                float sv = (x0 * fast_rcpf_(1.0f + fast_expf_(-g0_0[{ii}])) +
                            x1 * fast_rcpf_(1.0f + fast_expf_(-g1_0[{ii}])) +
                            x2 * fast_rcpf_(1.0f + fast_expf_(-g2_0[{ii}])) +
                            x3 * fast_rcpf_(1.0f + fast_expf_(-g3_0[{ii}]))) * scale;
                *(__attribute__((address_space(1))) float *)(d_em + (u64)lt * d_nb1) = sv;
            }}
        }}"""
        for ii in range(8)
    )

    wmma_hc_pre_body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64]; // 16,384 B
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 64]; // 16,384 B (32,768 B exact -> 2 WGs/CU!)

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 1u;   // 2 M-warps x 32 = 64
    const u32 wn   = wid >> 1;   // 4 N-warps x 16 = 64

    // n_tile OUTER, m_tile INNER: keeps w_up (4MB) pinned in 32MB MALL, lo slice in L2,
    // and streams x_hc & dst sequentially ONCE across all m_tiles!
    const u32 m_tiles = (n_embd + 63u) >> 6;
    const u32 wg      = WG_X();
    const u32 n_tile  = wg / m_tiles;
    const u32 m_tile  = wg - n_tile * m_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 64u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > 64u) ? 64u : (nt - t_base)) : 0u;

    const u32 br   = tid >> 3;   // 0..31
    const u32 g8   = tid & 7u;   // 0..7 (8 bf16 = 16 B per load)
    const u32 row0 = m_base + br;
    const u32 row1 = m_base + br + 32u;
    const u32 tok0 = t_base + br;
    const u32 tok1 = t_base + br + 32u;

    // Bank-conflict-free swizzles: sw_a(r)=(r>>1)&7 matches stride-2 M-interleaved reads; sw_b(r)=r&7 matches linear B reads.
    const u32 sw_a   = (br >> 1) & 7u;
    const u32 sw_b   = br & 7u;
    const u32 a_off0 = br * 64u + (g8 ^ sw_a) * 8u;
    const u32 a_off1 = a_off0 + 2048u;
    const u32 b_off0 = br * 64u + (g8 ^ sw_b) * 8u;
    const u32 b_off1 = b_off0 + 2048u;

    const u32 a_r0 = wm * 32u + lrc * 2u;
    const u32 a_r1 = a_r0 + 1u;
    const u32 b_r  = wn * 16u + lrc;

    const u64 w_s0 = 0ULL;
    const u64 w_s1 = (u64)n_embd;
    const u64 w_s2 = (u64)n_embd * 2ULL;
    const u64 w_s3 = (u64)n_embd * 3ULL;

    // Prologue: load kb=0 of lb[0] (64 tokens x 64 K) and (kb=0, s=0) of la[0] (64 channels x 64 K)
    {{
        const u64 k0_a = (u64)(g8 * 8u) * 2u;
        const u64 k0_b = (u64)(g8 * 8u) * 4u;
        u32x4 wa0 = (row0 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s0 + row0) * w_nb1 + k0_a) : (u32x4){{0,0,0,0}};
        u32x4 wa1 = (row1 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s0 + row1) * w_nb1 + k0_a) : (u32x4){{0,0,0,0}};
        u32x4 vb0 = {{0,0,0,0}}, vb1 = {{0,0,0,0}};
        if (tok0 < nt) {{
            w8b_cptr_t bp0 = lo + (u64)tok0 * lo_nb1 + k0_b;
            f32x4 f0 = *(const __attribute__((address_space(1))) f32x4 *)(bp0);
            f32x4 f1 = *(const __attribute__((address_space(1))) f32x4 *)(bp0 + 16u);
            vb0 = (u32x4){{w12_hc_pack_bf16x2_(f0[0], f0[1]), w12_hc_pack_bf16x2_(f0[2], f0[3]),
                           w12_hc_pack_bf16x2_(f1[0], f1[1]), w12_hc_pack_bf16x2_(f1[2], f1[3])}};
        }}
        if (tok1 < nt) {{
            w8b_cptr_t bp1 = lo + (u64)tok1 * lo_nb1 + k0_b;
            f32x4 f0 = *(const __attribute__((address_space(1))) f32x4 *)(bp1);
            f32x4 f1 = *(const __attribute__((address_space(1))) f32x4 *)(bp1 + 16u);
            vb1 = (u32x4){{w12_hc_pack_bf16x2_(f0[0], f0[1]), w12_hc_pack_bf16x2_(f0[2], f0[3]),
                           w12_hc_pack_bf16x2_(f1[0], f1[1]), w12_hc_pack_bf16x2_(f1[2], f1[3])}};
        }}
        *(__attribute__((address_space(3))) u32x4 *)(la + a_off0) = wa0;
        *(__attribute__((address_space(3))) u32x4 *)(la + a_off1) = wa1;
        *(__attribute__((address_space(3))) u32x4 *)(lb + b_off0) = vb0;
        *(__attribute__((address_space(3))) u32x4 *)(lb + b_off1) = vb1;
    }}
    BARRIER();

    f32x8 g0_0 = {{0,0,0,0,0,0,0,0}}, g0_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 g1_0 = {{0,0,0,0,0,0,0,0}}, g1_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 g2_0 = {{0,0,0,0,0,0,0,0}}, g2_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 g3_0 = {{0,0,0,0,0,0,0,0}}, g3_1 = {{0,0,0,0,0,0,0,0}};

    #pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < 4u; ++kb) {{
        const u32 cur_b = kb & 1u;
        const u32 nxt_b = cur_b ^ 1u;
        const __attribute__((address_space(3))) f16 * lb_rd = lb + cur_b * 4096u;
        const u64 k_off   = (u64)(kb * 64u + g8 * 8u) * 2u;
        const u64 k_nxt_a = (u64)((kb + 1u) * 64u + g8 * 8u) * 2u;
        const u64 k_nxt_b = (u64)((kb + 1u) * 64u + g8 * 8u) * 4u;
{_w12_wmma_stage(0)}
{_w12_wmma_stage(1)}
{_w12_wmma_stage(2)}
{_w12_wmma_stage(3)}
    }}

    // Zero-barrier 128B full-cacheline coalesced f32x2 epilogue (8-load burst per token pair!)
    const u32 em2  = m_base + wm * 32u + lrc * 2u;
    const u32 lt_b = wn * 16u + lh;
    w8b_cptr_t x_t0 = x_hc + (u64)t_base * x_nb2;
    w8b_cptr_t x_s0 = x_t0;
    w8b_cptr_t x_s1 = x_t0 + x_nb1;
    w8b_cptr_t x_s2 = x_t0 + 2ULL * x_nb1;
    w8b_cptr_t x_s3 = x_t0 + 3ULL * x_nb1;
    w8b_ptr_t  d_em = dst + (u64)t_base * d_nb1 + (u64)em2 * 4u;

    const bool large_x   = ((u64)nt * (u64)n_embd * 16ULL >= (24ULL << 20));
    const bool use_slc_x = large_x && (rem_tok > 0u) && ((u64)n_embd * 4ULL <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = large_x && ((n_embd & 31u) == 0u);

    if (em2 + 1u < n_embd) {{
        if (use_slc_x) {{
            const u32 x_lim = (u32)((u64)rem_tok * x_nb2);
            __amdgpu_buffer_rsrc_t rx0 = w12_hc_buf_rsrc_(x_s0, x_lim);
            __amdgpu_buffer_rsrc_t rx1 = w12_hc_buf_rsrc_(x_s1, x_lim);
            __amdgpu_buffer_rsrc_t rx2 = w12_hc_buf_rsrc_(x_s2, x_lim);
            __amdgpu_buffer_rsrc_t rx3 = w12_hc_buf_rsrc_(x_s3, x_lim);
{_w12_epilogue_pairs(True)}
        }} else {{
{_w12_epilogue_pairs(False)}
        }}
    }} else if (em2 < n_embd) {{
{odd_tail_stmts}
    }}
"""
    out.append(emit_kernel("k_hc_wmma_pre_bf16",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc", "w8b_ptr_t dst",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2", "u64 d_nb1"],
        wmma_hc_pre_body, attrs="amdgpu_flat_work_group_size(256, 256)"))


    return out

# === WAVE-12 HC-POST + SIGMOID + RMS (+ HC-DOWN) KERNELS START ===
def emit_w12_hc_post_kernels():
    out = []
    attr_256 = "amdgpu_flat_work_group_size(256, 256)"
    attr_32  = "amdgpu_flat_work_group_size(32, 32)"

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
    __builtin_nontemporal_store(v, p);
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

    # 1. Small-nt (1 <= nt < 20) 5-in-1 HC_POST_SIG_RMS (gx=4, gy=nt, bx=256)
    #    Branchless n4==512 fast path -> s_clause bursts, vmcnt(2) overlaps cold rms_w behind h_dst + DPP + BARRIER!
    out.append(emit_kernel("k_dsv4_hc_post_sig_rms_small_f32",
        ["w12p_cptr_t x", "w12p_cptr_t residual", "w12p_cptr_t post_in", "w12p_cptr_t rms_w",
         "w12p_ptr_t h_dst", "w12p_ptr_t norm_dst",
         "u32 n_embd", "u32 nt", "float p_sc", "float p_bias", "float eps",
         "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1",
         "u64 d_nb1", "u64 d_nb2",
         "u64 w_nb1", "u64 n_nb1", "u64 n_nb2"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_sq[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 idst = WG_X();
    const u32 it   = WG_Y();
    if (it >= nt) return;
    const u32 n4   = n_embd >> 2;
    const u32 tid2 = tid + 256u;
    const float inv_n = fast_rcpf_((float)n_embd);
    const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
    const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)idst * r_nb1);
    const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)idst * w_nb1);
    __attribute__((address_space(1))) f32x4 * h4  = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)idst * d_nb1);
    __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)idst * n_nb1);
    float raw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)it * p_nb1 + (u64)idst * p_nb0);
    float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
    if (n4 == 512u) {
        f32x4 xa = x4[tid];
        f32x4 xb = x4[tid2];
        f32x4 ra = r4[tid];
        f32x4 rb = r4[tid2];
        f32x4 wa = w4[tid];
        f32x4 wb = w4[tid2];
        f32x4 ca = xa * pv + ra;
        f32x4 cb = xb * pv + rb;
        h4[tid]  = ca;
        h4[tid2] = cb;
        float sq = (ca[0]*ca[0] + ca[1]*ca[1]) + (ca[2]*ca[2] + ca[3]*ca[3])
                 + (cb[0]*cb[0] + cb[1]*cb[1]) + (cb[2]*cb[2] + cb[3]*cb[3]);
        float ws = warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[wid] = ws;
        BARRIER();
        float tot = (lds_sq[0]+lds_sq[1]+lds_sq[2]+lds_sq[3]) + (lds_sq[4]+lds_sq[5]+lds_sq[6]+lds_sq[7]);
        float inv = fast_rsqrtf_(tot * inv_n + eps);
        nd4[tid]  = ca * (wa * inv);
        nd4[tid2] = cb * (wb * inv);
    } else {
        const bool ok1 = tid < n4;
        const bool ok2 = tid2 < n4;
        f32x4 xa = ok1 ? x4[tid]  : (f32x4){0,0,0,0};
        f32x4 xb = ok2 ? x4[tid2] : (f32x4){0,0,0,0};
        f32x4 ra = ok1 ? r4[tid]  : (f32x4){0,0,0,0};
        f32x4 rb = ok2 ? r4[tid2] : (f32x4){0,0,0,0};
        f32x4 wa = ok1 ? w4[tid]  : (f32x4){0,0,0,0};
        f32x4 wb = ok2 ? w4[tid2] : (f32x4){0,0,0,0};
        f32x4 ca = xa * pv + ra;
        f32x4 cb = xb * pv + rb;
        float sq = 0.0f;
        if (ok1) { h4[tid]  = ca; sq += (ca[0]*ca[0]+ca[1]*ca[1]) + (ca[2]*ca[2]+ca[3]*ca[3]); }
        if (ok2) { h4[tid2] = cb; sq += (cb[0]*cb[0]+cb[1]*cb[1]) + (cb[2]*cb[2]+cb[3]*cb[3]); }
        float ws = warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[wid] = ws;
        BARRIER();
        float tot = (lds_sq[0]+lds_sq[1]+lds_sq[2]+lds_sq[3]) + (lds_sq[4]+lds_sq[5]+lds_sq[6]+lds_sq[7]);
        float inv = fast_rsqrtf_(tot * inv_n + eps);
        if (ok1) nd4[tid]  = ca * (wa * inv);
        if (ok2) nd4[tid2] = cb * (wb * inv);
    }
""", attrs=attr_256))

    # 2. (k_dsv4_hc_post_sig_rms_hc4_f32 pruned: strictly dominated by V=31 k_dsv4_hc_post_sig_rms_small_f32 at all nt!)

    # 3. 8-in-1 Decode (nt=1): HC_POST_SIG_RMS + HC_DOWN Q8_0 + SCALE + SILU (gx=ceil(N/4), bx=256)
    #    Zero norm_dst DRAM traffic, 4 rows/WG x sk2, 0-bank-conflict 36-float padded lds_norm (9.0 KiB LDS), 71 VGPR!
    out.append(emit_kernel("k_hc_post_sig_rms_down_q8_0_nt1",
        ["w12p_cptr_t x", "w12p_cptr_t residual", "w12p_cptr_t post_in", "w12p_cptr_t rms_w",
         "w12p_cptr_t w_down", "w12p_ptr_t h_dst", "w12p_ptr_t scale_dst", "w12p_ptr_t silu_dst",
         "u32 n_embd", "u32 n_out", "u32 silu_n",
         "float p_sc", "float p_bias", "float eps", "float d_sc", "float d_bias",
         "u64 r_nb1", "u64 p_nb0", "u64 d_nb1", "u64 w_nb1", "u64 wd_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_norm[64 * 36];
    __attribute__((address_space(3), aligned(16))) static float lds_sq[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 wg   = WG_X();
    const u32 n4   = n_embd >> 2;
    const u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4;
    const bool ok2 = tid2 < n4;
    const float inv_n = 1.0f / (float)n_embd;
    const u32 nblk_s = n_embd >> 5;

    const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)x;
    const f32x4 xa = ok1 ? x4[tid]  : (f32x4){0,0,0,0};
    const f32x4 xb = ok2 ? x4[tid2] : (f32x4){0,0,0,0};

    const u32 r_loc = wid >> 1;
    const u32 sk    = wid & 1u;
    const u32 row   = wg * 4u + r_loc;
    const bool row_ok = (row < n_out);
    w12p_cptr_t arow = row_ok ? (w_down + (u64)row * wd_nb1) : w_down;
    __amdgpu_buffer_rsrc_t r_a = w12p_hc_buf_rsrc_(arow, (u32)((u64)nblk_s * 4u * 34u));
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 nsteps_s = nblk_s >> 4;
    const u32 blk1 = tid >> 3, off1 = (tid & 7u) * 4u;
    const u32 blk2 = tid2 >> 3, off2 = (tid2 & 7u) * 4u;
    const bool write_h = (wg == 0u);
    float acc = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)s * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
        f32x4 ra = ok1 ? r4[tid]  : (f32x4){0,0,0,0};
        f32x4 rb = ok2 ? r4[tid2] : (f32x4){0,0,0,0};
        f32x4 wa = ok1 ? w4[tid]  : (f32x4){0,0,0,0};
        f32x4 wb = ok2 ? w4[tid2] : (f32x4){0,0,0,0};
        float raw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)s * p_nb0);
        float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
        f32x4 ca = xa * pv + ra;
        f32x4 cb = xb * pv + rb;
        float sq = 0.0f;
        if (ok1) sq += (ca[0]*ca[0]+ca[1]*ca[1]) + (ca[2]*ca[2]+ca[3]*ca[3]);
        if (ok2) sq += (cb[0]*cb[0]+cb[1]*cb[1]) + (cb[2]*cb[2]+cb[3]*cb[3]);
        if (write_h) {
            __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)s * d_nb1);
            if (ok1) h4[tid]  = ca;
            if (ok2) h4[tid2] = cb;
        }
        float ws = warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[wid] = ws;
        BARRIER();
        float tot = (lds_sq[0]+lds_sq[1]+lds_sq[2]+lds_sq[3]) + (lds_sq[4]+lds_sq[5]+lds_sq[6]+lds_sq[7]);
        float inv = fast_rsqrtf_(tot * inv_n + eps);
        if (ok1) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + blk1 * 36u + off1) = ca * (wa * inv);
        if (ok2) *(__attribute__((address_space(3))) f32x4 *)(lds_norm + blk2 * 36u + off2) = cb * (wb * inv);
        BARRIER();

        if (row_ok) {
            const u32 s_blk_base = s * nblk_s;
            u32 st = sk;
            if (st < nsteps_s) {
                u32 bc = st * 16u + bi_l;
                u32 off_c = (s_blk_base + bc) * 34u;
                u16 d_c = w12p_hc_ld_slc_b16_(r_a, off_c);
                u32x4 q_c = w12p_hc_ld_slc_b128_(r_a, off_c + q_add);
                #pragma clang loop unroll(disable)
                for (st += 2u; st < nsteps_s; st += 2u) {
                    u32 bn = st * 16u + bi_l;
                    u32 off_n = (s_blk_base + bn) * 34u;
                    u16 d_n = w12p_hc_ld_slc_b16_(r_a, off_n);
                    u32x4 q_n = w12p_hc_ld_slc_b128_(r_a, off_n + q_add);
                    acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
                    bc = bn; d_c = d_n; q_c = q_n;
                }
                acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
            }
            if (sk == 0u) {
                for (u32 bc = (nsteps_s << 4) + bi_l; bc < nblk_s; bc += 16u) {
                    u32 off_c = (s_blk_base + bc) * 34u;
                    u16 d_c = w12p_hc_ld_slc_b16_(r_a, off_c);
                    u32x4 q_c = w12p_hc_ld_slc_b128_(r_a, off_c + q_add);
                    acc += fp16_to_f32(d_c) * w12p_hc_dot16_i8_lds_(q_c, lds_norm + bc * 36u + g2 * 16u);
                }
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    float wacc = warp_sum_dpp_(acc);
    if (lane == 0u) lds_sq[wid] = wacc;
    BARRIER();
    if (lane == 0u && sk == 0u && row_ok) {
        float val = (lds_sq[wid] + lds_sq[wid + 1u]) * d_sc + d_bias;
        ((__attribute__((address_space(1))) float *)scale_dst)[row] = val;
        if (silu_dst && row < silu_n) {
            ((__attribute__((address_space(1))) float *)silu_dst)[row] = val / (1.0f + fast_expf_(-val));
        }
    }
""", attrs=attr_256))

    # 4. 8-in-1 Prefill WMMA: HC_POST_SIG_RMS + HC_DOWN ({q8_0, bf16}) + SCALE + SILU
    #    Eliminates norm_dst (128 MiB w+r) AND pack_b_f16 (64 MiB w+r) at pp4096 via exact RMS factorization!
    def _emit_hc_down_wmma(tname, bn, use_nt):
        is_bf = (tname == "bf16")
        is_bn32 = (bn == 32)
        vt = "i16x16" if is_bf else "f16x16"
        lf = "w12p_hc_lds_load_i16x16_bk64_s_" if is_bf else "lds_load_f16x16_bk64_s_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        max_mt = 5 if is_bn32 else 3
        rows_per_pass = 64 if is_bn32 else 128
        ep_stride = 65 if is_bn32 else 129
        la_elems = (2 * 64 * 64) if is_bn32 else (128 * 64)
        wm_expr = "(wid & 3u)" if is_bn32 else "wid"
        wn_expr = "(wid >> 2)" if is_bn32 else "0u"
        suf = ""

        r_ld = ("""__amdgpu_buffer_rsrc_t rr_ = w12p_hc_buf_rsrc_(rrow_, row_bytes);
                    f32x4 rv_ = kfd_slc ? w12p_hc_ld_slc_f32x4_(rr_, koff_b) : *(const __attribute__((address_space(1))) f32x4 *)(rrow_ + koff_b);"""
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

        tot_decls  = "\n".join(f"    f32x8 tot_{j} = {{0,0,0,0,0,0,0,0}};" for j in range(max_mt))
        accs_decls = "\n".join(f"        f32x8 acc_{j} = {{0,0,0,0,0,0,0,0}};" for j in range(max_mt))
        acc_merge  = "\n".join(f"        tot_{j} += acc_{j} * inv_s;" for j in range(max_mt))
        upd_acc = (
            "\n".join(f"                if (p == {j}u) acc_{j} += tmp_ * bs_t;" for j in range(max_mt))
            if not is_bf else
            "\n".join(f"                if (p == {j}u) acc_{j} += tmp_;" for j in range(max_mt))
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
                #pragma clang loop unroll(disable)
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
                #pragma clang loop unroll(disable)
                for (u32 ks_ = 0u; ks_ < 64u; ks_ += 16u) {{
                    {vt} fa_ = {lf}(la, wm * 16u + lrc, ks_);
                    {vt} fb_ = {lf}(lb, lrc, ks_);
                    tmp_ = {wi}(fa_, fb_, tmp_);
                }}
                __builtin_amdgcn_s_setprio(0);
{upd_acc}
                BARRIER();
            }}"""

        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[{la_elems}];
    __attribute__((address_space(3), aligned(16))) static f16 lb[{bn} * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_pv[4 * {bn}];
    __attribute__((address_space(3), aligned(16))) static float lds_inv[{bn}];
    {"__attribute__((address_space(3), aligned(16))) static float lds_bs[" + str(bn) + "];" if not is_bf else ""}

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = {wm_expr};
    const u32 wn   = {wn_expr};
    const u32 t_base  = WG_X() * {bn}u;
    const u32 rem_tok = (nt > t_base) ? ((nt - t_base > {bn}u) ? {bn}u : (nt - t_base)) : 0u;
    if (rem_tok == 0u) return;
    const u32 n_passes = (n_out + {rows_per_pass - 1}u) / {rows_per_pass}u;
    {"const u32 row_bytes = n_embd * 4u;" if use_nt else ""}
    const float inv_n = 1.0f / (float)n_embd;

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

    // Bank-conflict-free padded epilogue reusing la (16 KiB >= 8.3 KiB)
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
                __attribute__((address_space(1))) float * sp = (__attribute__((address_space(1))) float *)(scale_dst + (u64)gt * s_nb1);
                __attribute__((address_space(1))) float * lp = silu_dst ? (__attribute__((address_space(1))) float *)(silu_dst + (u64)gt * l_nb1) : (__attribute__((address_space(1))) float *)0;
                #pragma unroll
                for (u32 j = 0u; j < {4 if is_bn32 else 8}u; ++j) {{
                    const u32 r_loc = er * {4 if is_bn32 else 8}u + j;
                    const u32 gr = p * {rows_per_pass}u + r_loc;
                    if (gr < n_out) {{
                        float val = ep[et * {ep_stride}u + r_loc] * d_sc + d_bias;
                        sp[gr] = val;
                        if (lp && gr < silu_n) lp[gr] = val / (1.0f + fast_expf_(-val));
                    }}
                }}
            }}
        }}
    }}
"""
        return emit_kernel(f"k_hc_post_sig_rms_down_{tname}_bn{bn}{suf}",
            ["w12p_cptr_t x", "w12p_cptr_t residual", "w12p_cptr_t post_in", "w12p_cptr_t rms_w",
             "w12p_cptr_t w_down", "w12p_ptr_t h_dst", "w12p_ptr_t scale_dst", "w12p_ptr_t silu_dst",
             "u32 n_embd", "u32 n_out", "u32 silu_n", "u32 nt",
             "float p_sc", "float p_bias", "float eps", "float d_sc", "float d_bias",
             "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
             "u64 p_nb0", "u64 p_nb1",
             "u64 d_nb1", "u64 d_nb2",
             "u64 w_nb1", "u64 wd_nb1",
             "u64 s_nb1", "u64 l_nb1"] + (["u32 kfd_slc"] if use_nt else []),
            body, attrs=attr_256)

    for tname in ("q8_0", "bf16"):
        out.append(_emit_hc_down_wmma(tname, 16, False))
        out.append(_emit_hc_down_wmma(tname, 32, True))

    # 5. Standalone DSV4_HC_POST (hc=4, has_comb=0): T1 small (bx=32) + T512+ (bx=256, 2x4 MLP, cached + _nt)
    out.append(emit_kernel("k_dsv4_hc_post_hc4_small_f32",
        ["w12p_cptr_t x", "w12p_cptr_t residual", "w12p_cptr_t post", "w12p_ptr_t dst",
         "u32 n_embd", "u32 nt",
         "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1", "u64 d_nb1", "u64 d_nb2"], r"""
    const u32 n4 = n_embd >> 2;
    const u32 i0 = WG_X() * 32u + LID_X();
    const u32 it = WG_Y();
    if (i0 >= n4 || it >= nt) return;
    w12p_cptr_t pt = post + (u64)it * p_nb1;
    float p0 = *(const __attribute__((address_space(1))) float *)(pt + 0u * p_nb0);
    float p1 = *(const __attribute__((address_space(1))) float *)(pt + 1u * p_nb0);
    float p2 = *(const __attribute__((address_space(1))) float *)(pt + 2u * p_nb0);
    float p3 = *(const __attribute__((address_space(1))) float *)(pt + 3u * p_nb0);
    w12p_cptr_t rt = residual + (u64)it * r_nb2;
    w12p_ptr_t  dt = dst + (u64)it * d_nb2;
    f32x4 xv = ((const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1))[i0];
    f32x4 r0 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 0u * r_nb1))[i0];
    f32x4 r1 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 1u * r_nb1))[i0];
    f32x4 r2 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 2u * r_nb1))[i0];
    f32x4 r3 = ((const __attribute__((address_space(1))) f32x4 *)(rt + 3u * r_nb1))[i0];
    ((__attribute__((address_space(1))) f32x4 *)(dt + 0u * d_nb1))[i0] = xv * p0 + r0;
    ((__attribute__((address_space(1))) f32x4 *)(dt + 1u * d_nb1))[i0] = xv * p1 + r1;
    ((__attribute__((address_space(1))) f32x4 *)(dt + 2u * d_nb1))[i0] = xv * p2 + r2;
    ((__attribute__((address_space(1))) f32x4 *)(dt + 3u * d_nb1))[i0] = xv * p3 + r3;
""", attrs=attr_32))

    for nt_suf, use_nt in [("", True)]:
        def st4(val, ptr):
            return f"if (kfd_slc) w12p_hc_st_nt_f32x4_({val}, {ptr}); else *({ptr}) = {val};"
        out.append(emit_kernel("k_dsv4_hc_post_hc4_f32",
            ["w12p_cptr_t x", "w12p_cptr_t residual", "w12p_cptr_t post", "w12p_ptr_t dst",
             "u32 n_embd", "u32 nt",
             "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
             "u64 p_nb0", "u64 p_nb1", "u64 d_nb1", "u64 d_nb2", "u32 kfd_slc"], f"""
    const u32 n4  = n_embd >> 2;
    const u32 i0a = WG_X() * 512u + LID_X();
    const u32 i0b = i0a + 256u;
    const u32 it  = WG_Y();
    if (it >= nt || i0a >= n4) return;
    w12p_cptr_t pt = post + (u64)it * p_nb1;
    float p0 = *(const __attribute__((address_space(1))) float *)(pt + 0u * p_nb0);
    float p1 = *(const __attribute__((address_space(1))) float *)(pt + 1u * p_nb0);
    float p2 = *(const __attribute__((address_space(1))) float *)(pt + 2u * p_nb0);
    float p3 = *(const __attribute__((address_space(1))) float *)(pt + 3u * p_nb0);
    const __attribute__((address_space(1))) f32x4 * xp  = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
    w12p_cptr_t rt = residual + (u64)it * r_nb2;
    w12p_ptr_t  dt = dst + (u64)it * d_nb2;
    const __attribute__((address_space(1))) f32x4 * r0p = (const __attribute__((address_space(1))) f32x4 *)(rt + 0u * r_nb1);
    const __attribute__((address_space(1))) f32x4 * r1p = (const __attribute__((address_space(1))) f32x4 *)(rt + 1u * r_nb1);
    const __attribute__((address_space(1))) f32x4 * r2p = (const __attribute__((address_space(1))) f32x4 *)(rt + 2u * r_nb1);
    const __attribute__((address_space(1))) f32x4 * r3p = (const __attribute__((address_space(1))) f32x4 *)(rt + 3u * r_nb1);
    __attribute__((address_space(1))) f32x4 * d0p = (__attribute__((address_space(1))) f32x4 *)(dt + 0u * d_nb1);
    __attribute__((address_space(1))) f32x4 * d1p = (__attribute__((address_space(1))) f32x4 *)(dt + 1u * d_nb1);
    __attribute__((address_space(1))) f32x4 * d2p = (__attribute__((address_space(1))) f32x4 *)(dt + 2u * d_nb1);
    __attribute__((address_space(1))) f32x4 * d3p = (__attribute__((address_space(1))) f32x4 *)(dt + 3u * d_nb1);
    if (i0b < n4) {{
        f32x4 xa = xp[i0a], xb = xp[i0b];
        f32x4 r0a = r0p[i0a], r1a = r1p[i0a], r2a = r2p[i0a], r3a = r3p[i0a];
        f32x4 r0b = r0p[i0b], r1b = r1p[i0b], r2b = r2p[i0b], r3b = r3p[i0b];
        {st4("xa * p0 + r0a", "d0p + i0a")} {st4("xa * p1 + r1a", "d1p + i0a")}
        {st4("xa * p2 + r2a", "d2p + i0a")} {st4("xa * p3 + r3a", "d3p + i0a")}
        {st4("xb * p0 + r0b", "d0p + i0b")} {st4("xb * p1 + r1b", "d1p + i0b")}
        {st4("xb * p2 + r2b", "d2p + i0b")} {st4("xb * p3 + r3b", "d3p + i0b")}
    }} else {{
        f32x4 xa = xp[i0a];
        {st4("xa * p0 + r0p[i0a]", "d0p + i0a")} {st4("xa * p1 + r1p[i0a]", "d1p + i0a")}
        {st4("xa * p2 + r2p[i0a]", "d2p + i0a")} {st4("xa * p3 + r3p[i0a]", "d3p + i0a")}
    }}
""", attrs=attr_256))

    return out

# === WAVE-12 RUNTIME FUSIONS & DISPATCH KERNELS START ===
def emit_w12_runtime_fusions_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"
    occ8_256  = "amdgpu_flat_work_group_size(256, 256)"

    # Wave-12 local helpers (0 flat_*; explicit address_space(1) & register-only Q8_0/ZipBF16-4 math)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w12r_buf_rsrc_(w8b_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline float w12r_dot16_i8_reg_(u32x4 q, f32x4 b0, f32x4 b1, f32x4 b2, f32x4 b3, float bsum128) {
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, b0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, b1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, b2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, b3);
    return s - bsum128;
}
static inline void w12r_zip4_unpack8_(u32x2 sm, u32 ex, u32 pal_v, f32x4 * wa, f32x4 * wb) {
    u32 s0 = sm[0], s1 = sm[1];
    u32 e0 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex << 2)  & 0x3cu), (int)pal_v);
    u32 e1 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 2)  & 0x3cu), (int)pal_v);
    u32 e2 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 6)  & 0x3cu), (int)pal_v);
    u32 e3 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 10) & 0x3cu), (int)pal_v);
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    *wa = (f32x4){u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3)};
    u32 e4 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 14) & 0x3cu), (int)pal_v);
    u32 e5 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 18) & 0x3cu), (int)pal_v);
    u32 e6 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 22) & 0x3cu), (int)pal_v);
    u32 e7 = (u32)__builtin_amdgcn_ds_bpermute((int)((ex >> 26) & 0x3cu), (int)pal_v);
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    *wb = (f32x4){u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7)};
}
static inline float w12r_zip4_esc_fixup_(w8b_cptr_t zbuf, u64 esc_off_byte, u64 esc_dat_byte, u32 row,
                                        const __attribute__((address_space(1))) float * bf) {
    if (!esc_off_byte) return 0.0f;
    const __attribute__((address_space(1))) u32 * eoff = (const __attribute__((address_space(1))) u32 *)(zbuf + esc_off_byte);
    const u32 e0 = eoff[row], e1 = eoff[row + 1u];
    if (e0 == e1) return 0.0f;
    const __attribute__((address_space(1))) u32x2 * edat = (const __attribute__((address_space(1))) u32x2 *)(zbuf + esc_dat_byte);
    float fix = 0.0f;
    for (u32 e = e0; e < e1; ++e) {
        u32x2 p = edat[e];
        fix += u32_as_f32_(p[1]) * bf[p[0]];
    }
    return fix;
}
""")

    # -------------------------------------------------------------------------
    # 1) Prefill Fusion 22 (1 WG/token, reads x[it] ONCE) + optional direct F16 pack_slots write
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_hc_post_sig_rms_pack_f16",
        ["w8b_cptr_t x", "w8b_cptr_t residual", "w8b_cptr_t post_in", "w8b_cptr_t rms_w",
         "w8b_ptr_t h_dst", "w8b_ptr_t norm_dst", "w8b_ptr_t b_pad",
         "u32 n_embd", "u32 nt", "u32 k_pad", "float p_sc", "float p_bias", "float eps",
         "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1",
         "u64 d_nb1", "u64 d_nb2",
         "u64 w_nb1", "u64 n_nb1", "u64 n_nb2", "u64 pad_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_sq[4][8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 it   = WG_X();
    if (it >= nt) return;
    const u32 n4   = n_embd >> 2;
    const u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4;
    const bool ok2 = tid2 < n4;
    const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)(x + (u64)it * x_nb1);
    const f32x4 xa = ok1 ? x4[tid]  : (f32x4){0,0,0,0};
    const f32x4 xb = ok2 ? x4[tid2] : (f32x4){0,0,0,0};
    w8b_cptr_t p_row = post_in + (u64)it * p_nb1;
    w8b_ptr_t  pad_row = b_pad ? (b_pad + (u64)it * pad_nb1) : (w8b_ptr_t)0;

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)s * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
        f32x4 ra = ok1 ? r4[tid]  : (f32x4){0,0,0,0};
        f32x4 rb = ok2 ? r4[tid2] : (f32x4){0,0,0,0};
        f32x4 wa = ok1 ? w4[tid]  : (f32x4){0,0,0,0};
        f32x4 wb = ok2 ? w4[tid2] : (f32x4){0,0,0,0};
        float raw = *(const __attribute__((address_space(1))) float *)(p_row + (u64)s * p_nb0);
        float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
        __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
        f32x4 ca = xa * pv + ra;
        f32x4 cb = xb * pv + rb;
        float sq = 0.0f;
        if (ok1) {
            h4[tid] = ca;
            sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
        }
        if (ok2) {
            h4[tid2] = cb;
            sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3];
        }
        float ws = warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[s][wid] = ws;
        BARRIER();
        float tot = (lds_sq[s][0] + lds_sq[s][1]) + (lds_sq[s][2] + lds_sq[s][3])
                  + (lds_sq[s][4] + lds_sq[s][5]) + (lds_sq[s][6] + lds_sq[s][7]);
        float inv = fast_rsqrtf_(tot / (float)n_embd + eps);
        f32x4 na = ca * (wa * inv);
        f32x4 nb = cb * (wb * inv);
        if (norm_dst) {
            __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
            if (ok1) nd4[tid]  = na;
            if (ok2) nd4[tid2] = nb;
        }
        if (pad_row) {
            __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
            if (ok1) bp[tid]  = (u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])};
            if (ok2) bp[tid2] = (u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])};
        }
    }
    if (pad_row && k_pad > 4u * n_embd) {
        const u32 k0 = 4u * n_embd + tid * 4u;
        if (k0 < k_pad) {
            *(__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u) = (u32x2){0u, 0u};
        }
    }
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 2) Generalized Fusion 19 (nt >= 2): MUL_MAT(gw, gx) + SIGMOID + MUL(shexp) + ADD(moe)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_shexp_gate_add_f32",
        ["w8b_cptr_t gw", "w8b_cptr_t gx", "w8b_cptr_t shexp", "w8b_cptr_t moe", "w8b_ptr_t dst",
         "u32 n_embd", "u32 nt", "u64 gx_nb1", "u64 sh_nb1", "u64 mo_nb1", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_dot[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 it   = WG_X();
    if (it >= nt) return;
    const u32 n4   = n_embd >> 2;
    const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)gw;
    const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * gx_nb1);
    const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
    const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
    __attribute__((address_space(1))) f32x4 * d4 = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)it * d_nb1);
    float dacc = 0.0f;
    for (u32 i4 = tid; i4 < n4; i4 += 256u) {
        f32x4 a = gw4[i4], b = gx4[i4];
        dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }
    float ws = warp_sum_dpp_(dacc);
    if (lane == 0u) lds_dot[wid] = ws;
    BARRIER();
    float dot = (lds_dot[0] + lds_dot[1]) + (lds_dot[2] + lds_dot[3])
              + (lds_dot[4] + lds_dot[5]) + (lds_dot[6] + lds_dot[7]);
    float g = fast_rcpf_(1.0f + fast_expf_(-dot));
    for (u32 i4 = tid; i4 < n4; i4 += 256u) {
        d4[i4] = mo4[i4] + sh4[i4] * g;
    }
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 3) Generalized Fusion 23 (nt >= 2, hc=4, n_embd<=2048): 9-in-1 + optional direct F16 pack
    # -------------------------------------------------------------------------
    f23_base_params = [
        "w8b_cptr_t gw", "w8b_cptr_t gx", "w8b_cptr_t shexp", "w8b_cptr_t moe",
        "w8b_cptr_t residual", "w8b_cptr_t post_in", "w8b_cptr_t rms_w",
        "w8b_ptr_t h_dst", "w8b_ptr_t norm_dst",
    ]
    def _emit_f23(kname, with_pack):
        params = f23_base_params + (["w8b_ptr_t b_pad"] if with_pack else []) + [
            "u32 n_embd", "u32 nt",
        ] + (["u32 k_pad"] if with_pack else []) + [
            "float p_sc", "float p_bias", "float eps",
            "u64 gx_nb1", "u64 sh_nb1", "u64 mo_nb1",
            "u64 r_nb1", "u64 r_nb2", "u64 p_nb0", "u64 p_nb1",
            "u64 d_nb1", "u64 d_nb2", "u64 w_nb1", "u64 n_nb1", "u64 n_nb2",
        ] + (["u64 pad_nb1"] if with_pack else [])
        pad_init = "    w8b_ptr_t pad_row = b_pad ? (b_pad + (u64)it * pad_nb1) : (w8b_ptr_t)0;\n" if with_pack else ""
        pad_store = """        if (pad_row) {
            __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)(s * n_embd) * 2u);
            if (ok1) bp[tid]  = (u32x2){pack_f16x2_(na[0], na[1]), pack_f16x2_(na[2], na[3])};
            if (ok2) bp[tid2] = (u32x2){pack_f16x2_(nb[0], nb[1]), pack_f16x2_(nb[2], nb[3])};
        }""" if with_pack else ""
        pad_tail = """    if (pad_row && k_pad > 4u * n_embd) {
        const u32 k0 = 4u * n_embd + tid * 4u;
        if (k0 < k_pad) {
            *(__attribute__((address_space(1))) u32x2 *)(pad_row + (u64)k0 * 2u) = (u32x2){0u, 0u};
        }
    }""" if with_pack else ""
        norm_guard_open  = "        if (norm_dst) {\n" if with_pack else ""
        norm_guard_close = "        }\n" if with_pack else ""
        body = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_dot[8];
    __attribute__((address_space(3), aligned(16))) static float lds_sq[4][8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 it   = WG_X();
    if (it >= nt) return;
    const u32 n4   = n_embd >> 2;
    const u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4;
    const bool ok2 = tid2 < n4;
    const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)gw;
    const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)(gx + (u64)it * gx_nb1);
    const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)(shexp + (u64)it * sh_nb1);
    const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)(moe + (u64)it * mo_nb1);
    f32x4 gwa = ok1 ? gw4[tid]  : (f32x4){{0,0,0,0}};
    f32x4 gxa = ok1 ? gx4[tid]  : (f32x4){{0,0,0,0}};
    f32x4 gwb = ok2 ? gw4[tid2] : (f32x4){{0,0,0,0}};
    f32x4 gxb = ok2 ? gx4[tid2] : (f32x4){{0,0,0,0}};
    float dacc = gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3]
               + gwb[0]*gxb[0] + gwb[1]*gxb[1] + gwb[2]*gxb[2] + gwb[3]*gxb[3];
    float dws = warp_sum_dpp_(dacc);
    if (lane == 0u) lds_dot[wid] = dws;
    f32x4 sha = ok1 ? sh4[tid]  : (f32x4){{0,0,0,0}};
    f32x4 moa = ok1 ? mo4[tid]  : (f32x4){{0,0,0,0}};
    f32x4 shb = ok2 ? sh4[tid2] : (f32x4){{0,0,0,0}};
    f32x4 mob = ok2 ? mo4[tid2] : (f32x4){{0,0,0,0}};
    BARRIER();
    float dot = (lds_dot[0] + lds_dot[1]) + (lds_dot[2] + lds_dot[3])
              + (lds_dot[4] + lds_dot[5]) + (lds_dot[6] + lds_dot[7]);
    float g = fast_rcpf_(1.0f + fast_expf_(-dot));
    const f32x4 xa = moa + sha * g;
    const f32x4 xb = mob + shb * g;
    w8b_cptr_t p_row = post_in + (u64)it * p_nb1;
{pad_init}
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {{
        const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)it * r_nb2 + (u64)s * r_nb1);
        const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w + (u64)s * w_nb1);
        f32x4 ra = ok1 ? r4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 rb = ok2 ? r4[tid2] : (f32x4){{0,0,0,0}};
        f32x4 wa = ok1 ? w4[tid]  : (f32x4){{0,0,0,0}};
        f32x4 wb = ok2 ? w4[tid2] : (f32x4){{0,0,0,0}};
        float raw = *(const __attribute__((address_space(1))) float *)(p_row + (u64)s * p_nb0);
        float pv  = fast_rcpf_(1.0f + fast_expf_(-raw)) * p_sc + p_bias;
        __attribute__((address_space(1))) f32x4 * h4 = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)it * d_nb2 + (u64)s * d_nb1);
        f32x4 ca = xa * pv + ra;
        f32x4 cb = xb * pv + rb;
        float sq = 0.0f;
        if (ok1) {{
            h4[tid] = ca;
            sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
        }}
        if (ok2) {{
            h4[tid2] = cb;
            sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3];
        }}
        float sws = warp_sum_dpp_(sq);
        if (lane == 0u) lds_sq[s][wid] = sws;
        BARRIER();
        float tot = (lds_sq[s][0] + lds_sq[s][1]) + (lds_sq[s][2] + lds_sq[s][3])
                  + (lds_sq[s][4] + lds_sq[s][5]) + (lds_sq[s][6] + lds_sq[s][7]);
        float inv = fast_rsqrtf_(tot / (float)n_embd + eps);
        f32x4 na = ca * (wa * inv);
        f32x4 nb = cb * (wb * inv);
{norm_guard_open}            __attribute__((address_space(1))) f32x4 * nd4 = (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)it * n_nb2 + (u64)s * n_nb1);
            if (ok1) nd4[tid]  = na;
            if (ok2) nd4[tid2] = nb;
{norm_guard_close}{pad_store}
    }}
{pad_tail}
"""
        out.append(emit_kernel(kname, params, body, attrs=occ8_256))

    _emit_f23("k_shexp_hc_post_sig_rms_f32", False)
    _emit_f23("k_shexp_hc_post_sig_rms_pack_f16", True)

    # -------------------------------------------------------------------------
    # 4) Prefill Fusion 28 (GDN RMS_NORM + MUL + GATE) + direct BF16 pack_slots write
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_rms_norm_mul_gate_pack_bf16",
        ["w8b_cptr_t src", "w8b_cptr_t w", "w8b_cptr_t z", "w8b_ptr_t dst", "w8b_ptr_t b_pad",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3", "u32 k_pad",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 z_nb1", "u64 z_nb2", "u64 z_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "u64 pad_nb1",
         "float eps", "u32 umode"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 row  = WG_X() * 8u + (LID_X() >> 5);
    const u64 rows = (u64)ne1 * ne2 * ne3;
    if ((u64)row >= rows) return;
    const u32 i1  = row % ne1;
    const u32 tmp = row / ne1;
    const u32 i2  = tmp % ne2;
    const u32 i3  = tmp / ne2;
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1 * nb1   + (u64)i2 * nb2   + (u64)i3 * nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1 * w_nb1 + (u64)i2 * w_nb2 + (u64)i3 * w_nb3);
    const __attribute__((address_space(1))) f32x4 * zp = (const __attribute__((address_space(1))) f32x4 *)(z   + (u64)i1 * z_nb1 + (u64)i2 * z_nb2 + (u64)i3 * z_nb3);
    __attribute__((address_space(1))) f32x4 * dp = dst ? (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3) : (__attribute__((address_space(1))) f32x4 *)0;
    const u32 k_row = i2 + i3 * ne2;
    __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(b_pad + (u64)k_row * pad_nb1 + (u64)(i1 * ne0) * 2u);
    const u32 n4 = ne0 >> 2;
    #define W12_GATE_(Z_, U_) ((U_) == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
    if (n4 <= 32u) {
        f32x4 v  = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){0,0,0,0};
        f32x4 zv = (lane < n4) ? zp[lane] : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float)ne0 + eps);
        if (lane < n4) {
            f32x4 ov = {
                v[0]*scale*wv[0]*W12_GATE_(zv[0], umode),
                v[1]*scale*wv[1]*W12_GATE_(zv[1], umode),
                v[2]*scale*wv[2]*W12_GATE_(zv[2], umode),
                v[3]*scale*wv[3]*W12_GATE_(zv[3], umode)};
            if (dp) dp[lane] = ov;
            bp[lane] = (u32x2){pack_bf16x2_(ov[0], ov[1]), pack_bf16x2_(ov[2], ov[3])};
        }
    } else if (n4 <= 64u) {
        f32x4 v0 = sp[lane], w0 = wp[lane], z0 = zp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 z1 = (lane + 32u < n4) ? zp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float)ne0 + eps);
        f32x4 o0 = {
            v0[0]*scale*w0[0]*W12_GATE_(z0[0], umode),
            v0[1]*scale*w0[1]*W12_GATE_(z0[1], umode),
            v0[2]*scale*w0[2]*W12_GATE_(z0[2], umode),
            v0[3]*scale*w0[3]*W12_GATE_(z0[3], umode)};
        if (dp) dp[lane] = o0;
        bp[lane] = (u32x2){pack_bf16x2_(o0[0], o0[1]), pack_bf16x2_(o0[2], o0[3])};
        if (lane + 32u < n4) {
            f32x4 o1 = {
                v1[0]*scale*w1[0]*W12_GATE_(z1[0], umode),
                v1[1]*scale*w1[1]*W12_GATE_(z1[1], umode),
                v1[2]*scale*w1[2]*W12_GATE_(z1[2], umode),
                v1[3]*scale*w1[3]*W12_GATE_(z1[3], umode)};
            if (dp) dp[lane + 32u] = o1;
            bp[lane + 32u] = (u32x2){pack_bf16x2_(o1[0], o1[1]), pack_bf16x2_(o1[2], o1[3])};
        }
    } else {
        float sum = 0.0f;
        for (u32 i4 = lane; i4 < n4; i4 += 32u) {
            f32x4 v = sp[i4];
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float total = warp_sum_dpp_(sum);
        float scale = fast_rsqrtf_(total / (float)ne0 + eps);
        for (u32 i4 = lane; i4 < n4; i4 += 32u) {
            f32x4 v = sp[i4], wv = wp[i4], zv = zp[i4];
            f32x4 ov = {
                v[0]*scale*wv[0]*W12_GATE_(zv[0], umode),
                v[1]*scale*wv[1]*W12_GATE_(zv[1], umode),
                v[2]*scale*wv[2]*W12_GATE_(zv[2], umode),
                v[3]*scale*wv[3]*W12_GATE_(zv[3], umode)};
            if (dp) dp[i4] = ov;
            bp[i4] = (u32x2){pack_bf16x2_(ov[0], ov[1]), pack_bf16x2_(ov[2], ov[3])};
        }
    }
    if (i1 + 1u == ne1 && k_pad > ne0 * ne1) {
        const u32 k_base = ne0 * ne1;
        for (u32 kk = k_base + lane * 4u; kk < k_pad; kk += 128u) {
            *(__attribute__((address_space(1))) u32x2 *)(b_pad + (u64)k_row * pad_nb1 + (u64)kk * 2u) = (u32x2){0u, 0u};
        }
    }
    #undef W12_GATE_
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 5) SwiGLU + direct BF16 / F16 pack_slots write (optional F32 dst elision)
    # -------------------------------------------------------------------------
    for ptag, pfn in (("bf16", "pack_bf16x2_"), ("f16", "pack_f16x2_")):
        out.append(emit_kernel(f"k_glu_swiglu_pack_{ptag}",
            ["w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t dst", "w8b_ptr_t b_pad",
             "u32 nc", "u32 k_pad", "u32 m", "u32 glu_op", "float alpha", "float limit",
             "u64 a_nb1", "u64 b_nb1", "u64 d_nb1", "u64 pad_nb1"], f"""
    const u32 col4 = WG_X() * 64u + (LID_X() & 63u);
    const u32 row  = WG_Y() * 4u  + (LID_X() >> 6);
    const u32 col  = col4 << 2;
    if (row >= m || col >= k_pad) return;
    __attribute__((address_space(1))) u32x2 * bp = (__attribute__((address_space(1))) u32x2 *)(b_pad + (u64)row * pad_nb1 + (u64)col * 2u);
    if (col < nc) {{
        const f32x4 vx = ((const __attribute__((address_space(1))) f32x4 *)(a + (u64)row * a_nb1))[col4];
        const f32x4 vg = ((const __attribute__((address_space(1))) f32x4 *)(b + (u64)row * b_nb1))[col4];
        f32x4 vr;
        if (__builtin_expect(glu_op == 2u, 1)) {{
            vr = (f32x4){{
                vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])) * vg[0],
                vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])) * vg[1],
                vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])) * vg[2],
                vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])) * vg[3]
            }};
        }} else if (glu_op == 1u) {{
            const float c0 = -1.5957691216057308f;
            vr = (f32x4){{
                vx[0] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[0] * (1.0f + 0.044715f * vx[0] * vx[0]))) * vg[0],
                vx[1] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[1] * (1.0f + 0.044715f * vx[1] * vx[1]))) * vg[1],
                vx[2] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[2] * (1.0f + 0.044715f * vx[2] * vx[2]))) * vg[2],
                vx[3] * fast_rcpf_(1.0f + fast_expf_(c0 * vx[3] * (1.0f + 0.044715f * vx[3] * vx[3]))) * vg[3]
            }};
        }} else if (glu_op == 3u) {{
            float x0 = fminf_(vx[0], limit), g0 = fmax_hw_(fminf_(vg[0], limit), -limit);
            float x1 = fminf_(vx[1], limit), g1 = fmax_hw_(fminf_(vg[1], limit), -limit);
            float x2 = fminf_(vx[2], limit), g2 = fmax_hw_(fminf_(vg[2], limit), -limit);
            float x3 = fminf_(vx[3], limit), g3 = fmax_hw_(fminf_(vg[3], limit), -limit);
            vr = (f32x4){{
                x0 * fast_rcpf_(1.0f + fast_expf_(-alpha * x0)) * (g0 + 1.0f),
                x1 * fast_rcpf_(1.0f + fast_expf_(-alpha * x1)) * (g1 + 1.0f),
                x2 * fast_rcpf_(1.0f + fast_expf_(-alpha * x2)) * (g2 + 1.0f),
                x3 * fast_rcpf_(1.0f + fast_expf_(-alpha * x3)) * (g3 + 1.0f)
            }};
        }} else if (glu_op == 5u) {{
            vr = (f32x4){{
                vx[0] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[0])) * vg[0],
                vx[1] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[1])) * vg[1],
                vx[2] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[2])) * vg[2],
                vx[3] * fast_rcpf_(1.0f + fast_expf_(-1.702f * vx[3])) * vg[3]
            }};
        }} else if (glu_op == 0u) {{
            vr = (f32x4){{
                fmax_hw_(vx[0], 0.0f) * vg[0], fmax_hw_(vx[1], 0.0f) * vg[1],
                fmax_hw_(vx[2], 0.0f) * vg[2], fmax_hw_(vx[3], 0.0f) * vg[3]
            }};
        }} else if (glu_op == 6u) {{
            float c0 = fmax_hw_(fminf_(vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])), limit), -limit);
            float c1 = fmax_hw_(fminf_(vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])), limit), -limit);
            float c2 = fmax_hw_(fminf_(vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])), limit), -limit);
            float c3 = fmax_hw_(fminf_(vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])), limit), -limit);
            vr = (f32x4){{
                c0 * fmax_hw_(fminf_(vg[0], limit), -limit),
                c1 * fmax_hw_(fminf_(vg[1], limit), -limit),
                c2 * fmax_hw_(fminf_(vg[2], limit), -limit),
                c3 * fmax_hw_(fminf_(vg[3], limit), -limit)
            }};
        }} else {{
            vr = (f32x4){{
                glu_eval_(vx[0], vg[0], glu_op, alpha, limit),
                glu_eval_(vx[1], vg[1], glu_op, alpha, limit),
                glu_eval_(vx[2], vg[2], glu_op, alpha, limit),
                glu_eval_(vx[3], vg[3], glu_op, alpha, limit)
            }};
        }}
        if (dst) ((__attribute__((address_space(1))) f32x4 *)(dst + (u64)row * d_nb1))[col4] = vr;
        *bp = (u32x2){{{pfn}(vr[0], vr[1]), {pfn}(vr[2], vr[3])}};
    }} else {{
        *bp = (u32x2){{0u, 0u}};
    }}
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 6) Prefill Fusion 17 (HC_PRE BF16 WMMA) + direct BF16 &/or F16 pack_slots write
    #    Requires (n_embd & 63u) == 0u so k_pad == n_embd.
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_wmma_hc_pre_bf16_pack",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc",
         "w8b_ptr_t dst", "w8b_ptr_t pad_bf16", "w8b_ptr_t pad_f16",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2",
         "u64 d_nb1", "u64 pad_bf16_nb1", "u64 pad_f16_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[32 * 256];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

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

    const bool use_slc_x = (nt >= 1024u) && (rem_tok > 0u) && ((u64)n_embd * 4u <= x_nb2) &&
                           ((u64)rem_tok * x_nb2 <= 0x70000000ULL);
    const bool use_nt_d  = (nt >= 1024u);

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
            w8b_cptr_t x_sb = x_hc + (u64)t_base * x_nb2 + (u64)s * x_nb1;
            __amdgpu_buffer_rsrc_t rx = w12r_buf_rsrc_(x_sb, use_slc_x ? (u32)((u64)rem_tok * x_nb2) : 0u);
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
                    if (use_nt_d) __builtin_nontemporal_store(v, dp); else *dp = v;
                }
                if (pb_em) *(__attribute__((address_space(1))) u16 *)(pb_em + (u64)lt * pad_bf16_nb1) = f32_to_bf16_u16_(v);
                if (pf_em) *(__attribute__((address_space(1))) u16 *)(pf_em + (u64)lt * pad_f16_nb1)  = f32_to_fp16(v);
            }
        }
    }
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 7) Decode Megafusions F38 & F39 (tg32): 100% Deadlock-Free HC_POST_SIG_RMS + HC_DOWN Q8_0
    #    65 WGs x 128 threads (4 waves = 4 streams), 32,768 B LDS EXACT -> 2 WGs/CU (80 concurrent WGs)!
    #    Zero WG barrier between Stage 1 (RMS per stream) and Stage 2 (Q8_0 4-row matvec per stream)!
    # -------------------------------------------------------------------------
    def _emit_tg_hc_post_down(kname, with_shexp):
        params = (["w8b_cptr_t gw", "w8b_cptr_t gx", "w8b_cptr_t shexp", "w8b_cptr_t moe"]
                  if with_shexp else ["w8b_cptr_t x"]) + [
            "w8b_cptr_t residual", "w8b_cptr_t post_in", "w8b_cptr_t rms_w",
            "w8b_cptr_t w_down",
            "w8b_ptr_t h_dst", "w8b_ptr_t norm_dst",
            "w8b_ptr_t scale_dst", "w8b_ptr_t silu_dst",
            "u32 n_embd", "u32 n_down", "u32 silu_n",
            "float p_sc", "float p_bias", "float eps",
            "float d_sc", "float d_bias",
            "u64 r_nb1", "u64 p_nb0", "u64 d_nb1", "u64 w_nb1", "u64 n_nb1", "u64 wd_nb1"
        ]
        stage0 = r"""
    const __attribute__((address_space(1))) f32x4 * gw4 = (const __attribute__((address_space(1))) f32x4 *)gw;
    const __attribute__((address_space(1))) f32x4 * gx4 = (const __attribute__((address_space(1))) f32x4 *)gx;
    float dacc = 0.0f;
    for (u32 i4 = tid; i4 < n4; i4 += 128u) {
        f32x4 a = gw4[i4], b = gx4[i4];
        dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }
    float dws = warp_sum_dpp_(dacc);
    if (lane == 0u) lds_norm[wid] = dws;
    BARRIER();
    const float g_sh = fast_rcpf_(1.0f + fast_expf_(-(lds_norm[0] + lds_norm[1] + lds_norm[2] + lds_norm[3])));
    BARRIER();
    const __attribute__((address_space(1))) f32x4 * sh4 = (const __attribute__((address_space(1))) f32x4 *)shexp;
    const __attribute__((address_space(1))) f32x4 * mo4 = (const __attribute__((address_space(1))) f32x4 *)moe;
""" if with_shexp else r"""
    const __attribute__((address_space(1))) f32x4 * x4 = (const __attribute__((address_space(1))) f32x4 *)x;
"""
        load_xa = "mo4[i4] + sh4[i4] * g_sh" if with_shexp else "x4[i4]"
        body = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_norm[4 * 2048];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 wg   = uni_u32_(WG_X());
    const u32 rbase = wg * 4u;
    if (rbase >= n_down) return;
    const u32 n4 = n_embd >> 2;
{stage0}
    // Stage 1: Wave wid owns stream s = wid (ZERO WG barrier inside Stage 1 or before Stage 2!)
    const __attribute__((address_space(1))) f32x4 * r4 = (const __attribute__((address_space(1))) f32x4 *)(residual + (u64)wid * r_nb1);
    const __attribute__((address_space(1))) f32x4 * w4 = (const __attribute__((address_space(1))) f32x4 *)(rms_w    + (u64)wid * w_nb1);
    __attribute__((address_space(1))) f32x4 * h4  = (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)wid * d_nb1);
    __attribute__((address_space(1))) f32x4 * nd4 = norm_dst ? (__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)wid * n_nb1) : (__attribute__((address_space(1))) f32x4 *)0;
    __attribute__((address_space(3))) f32x4 * lds_s4 = (__attribute__((address_space(3))) f32x4 *)(lds_norm + wid * 2048u);
    const float praw = *(const __attribute__((address_space(1))) float *)(post_in + (u64)wid * p_nb0);
    const float pv   = fast_rcpf_(1.0f + fast_expf_(-praw)) * p_sc + p_bias;

    float sq = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 i4 = lane; i4 < n4; i4 += 32u) {{
        f32x4 ca = ({load_xa}) * pv + r4[i4];
        lds_s4[i4] = ca;
        if (wg == 0u) h4[i4] = ca;
        sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
    }}
    const float inv = fast_rsqrtf_(warp_sum_dpp_(sq) / (float)n_embd + eps);
    #pragma clang loop unroll(disable)
    for (u32 i4 = lane; i4 < n4; i4 += 32u) {{
        f32x4 na = lds_s4[i4] * (w4[i4] * inv);
        lds_s4[i4] = na;
        if (wg == 0u && nd4) nd4[i4] = na;
    }}

    // Stage 2: Wave wid dots its OWN stream [wid*n_embd .. (wid+1)*n_embd-1] against 4 rows of w_down Q8_0 (SLC=1)!
    const u32 r0 = rbase;
    const u32 r1 = (rbase + 1u < n_down) ? (rbase + 1u) : rbase;
    const u32 r2 = (rbase + 2u < n_down) ? (rbase + 2u) : rbase;
    const u32 r3 = (rbase + 3u < n_down) ? (rbase + 3u) : rbase;
    const u32 n_blk_s   = n_embd >> 5;
    const u32 blk_bytes = n_blk_s * 34u;
    const u64 s_off     = (u64)(wid * n_blk_s) * 34u;
    __amdgpu_buffer_rsrc_t ra0 = w12r_buf_rsrc_(w_down + (u64)r0 * wd_nb1 + s_off, blk_bytes);
    __amdgpu_buffer_rsrc_t ra1 = w12r_buf_rsrc_(w_down + (u64)r1 * wd_nb1 + s_off, blk_bytes);
    __amdgpu_buffer_rsrc_t ra2 = w12r_buf_rsrc_(w_down + (u64)r2 * wd_nb1 + s_off, blk_bytes);
    __amdgpu_buffer_rsrc_t ra3 = w12r_buf_rsrc_(w_down + (u64)r3 * wd_nb1 + s_off, blk_bytes);
    const u32 bi_l  = lane >> 1;
    const u32 g2    = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 b_loc = bi_l; b_loc < n_blk_s; b_loc += 16u) {{
        const u32 l4 = (b_loc * 8u) + g2 * 4u;
        const f32x4 b0 = lds_s4[l4 + 0u];
        const f32x4 b1 = lds_s4[l4 + 1u];
        const f32x4 b2 = lds_s4[l4 + 2u];
        const f32x4 b3 = lds_s4[l4 + 3u];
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
    acc0 = warp_sum_dpp_(acc0);
    acc1 = warp_sum_dpp_(acc1);
    acc2 = warp_sum_dpp_(acc2);
    acc3 = warp_sum_dpp_(acc3);
    BARRIER();
    if (lane == 0u) {{
        lds_norm[wid * 4u + 0u] = acc0;
        lds_norm[wid * 4u + 1u] = acc1;
        lds_norm[wid * 4u + 2u] = acc2;
        lds_norm[wid * 4u + 3u] = acc3;
    }}
    BARRIER();
    if (tid < 4u) {{
        const u32 r = rbase + tid;
        if (r < n_down) {{
            const float val = ((lds_norm[tid] + lds_norm[4u + tid]) + (lds_norm[8u + tid] + lds_norm[12u + tid])) * d_sc + d_bias;
            ((__attribute__((address_space(1))) float *)scale_dst)[r] = val;
            if (r < silu_n) ((__attribute__((address_space(1))) float *)silu_dst)[r] = val * fast_rcpf_(1.0f + fast_expf_(-val));
        }}
    }}
"""
        out.append(emit_kernel(kname, params, body, attrs="amdgpu_flat_work_group_size(128, 128)"))

    _emit_tg_hc_post_down("k_hc_post_down_q8_0_slc", False)
    _emit_tg_hc_post_down("k_shexp_hc_post_down_q8_0_slc", True)

    # -------------------------------------------------------------------------
    # 8) Prefill Fusion 21 (HC_DOWN Q8_0 + SCALE + SILU):
    #    8A: Always-double-buffered 64x64 Split-K Q8_0 WMMA (fixes m_tile tail straggler!)
    #    8B: Fused Split-K Reduce + SCALE + SILU (m < 1024)
    #    8C: 2-WG/CU Double-Buffered 64x128 Q8_0 WMMA + epilogue SCALE + SILU (m >= 1024; gx=160 = exact 2 waves!)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_wmma_64_sk_q8_0",
        ["w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c_scr",
         "u32 n", "u32 m", "u32 k", "u32 n_tiles", "u32 split_k", "u32 bz_tot",
         "u32 batch2", "u32 r2", "u32 r3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 32];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0  = tid >> 2;
    const u32 g4   = tid & 3u;
    const u32 sw_s = (sr0 >> 1) & 3u;
    const u32 s_off = sr0 * 32u + (g4 ^ sw_s) * 8u;

    const u32 wg     = WG_X();
    const u32 m_tile = wg / n_tiles;
    const u32 n_tile = wg - m_tile * n_tiles;
    const u32 sk_id  = WG_Y();
    const u32 bz     = WG_Z();
    const u32 b2     = bz % batch2;
    const u32 b3     = bz / batch2;
    w8b_cptr_t a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    w8b_cptr_t b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;

    const u32 k_blks     = k >> 5;
    const u32 blk_per_sk = (k_blks + split_k - 1u) / split_k;
    const u32 blk_lo     = sk_id * blk_per_sk;
    const u32 blk_hi     = (blk_lo + blk_per_sk < k_blks) ? (blk_lo + blk_per_sk) : k_blks;

    const u32 wm  = wid & 1u;
    const u32 wn  = wid >> 1;
    const u32 lrc = lane & 15u;
    const u32 lh  = lane >> 4;
    f32x8 acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
    f32x8 acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};

    const u32 row0 = m_tile * 64u + sr0;
    const u32 row1 = row0 + 32u;
    const u32 tok0 = n_tile * 64u + sr0;
    const u32 tok1 = tok0 + 32u;
    const bool ok_r0 = row0 < n, ok_r1 = row1 < n;
    const bool ok_t0 = tok0 < m, ok_t1 = tok1 < m;

    #define W12_LD_Q8_(DST_, ROW_, OK_, BI_) do { \
        if (OK_) { \
            w8b_cptr_t bp_ = a_b + (u64)(ROW_) * a_nb1 + (u64)(BI_) * 34u; \
            f16 dh_ = *(const __attribute__((address_space(1))) f16_u *)bp_; \
            f16x2 d2_ = {dh_, dh_}; \
            u32 q0_ = *(const __attribute__((address_space(1))) u32_u *)(bp_ + 2u + g4 * 8u); \
            u32 q1_ = *(const __attribute__((address_space(1))) u32_u *)(bp_ + 6u + g4 * 8u); \
            u32x2 p0_ = w9b_pack_q8_(q0_, d2_), p1_ = w9b_pack_q8_(q1_, d2_); \
            (DST_) = (u32x4){p0_[0], p0_[1], p1_[0], p1_[1]}; \
        } else { (DST_) = (u32x4){0,0,0,0}; } \
    } while (0)
    #define W12_SK64_SLICE_(BUF_, KS_) do { \
        f16x16 fa0 = lds_load_f16x16_bk32_s_(la + (BUF_) * 2048u, wm * 32u +  0u + lrc, (KS_)); \
        f16x16 fa1 = lds_load_f16x16_bk32_s_(la + (BUF_) * 2048u, wm * 32u + 16u + lrc, (KS_)); \
        f16x16 fb0 = lds_load_f16x16_bk32_s_(lb + (BUF_) * 2048u, wn * 32u +  0u + lrc, (KS_)); \
        f16x16 fb1 = lds_load_f16x16_bk32_s_(lb + (BUF_) * 2048u, wn * 32u + 16u + lrc, (KS_)); \
        __builtin_amdgcn_s_setprio(1); \
        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa0, acc00); \
        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa1, acc01); \
        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa0, acc10); \
        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa1, acc11); \
        __builtin_amdgcn_s_setprio(0); \
    } while (0)

    if (blk_lo < blk_hi) {
        {
            u32x4 pa0, pa1;
            W12_LD_Q8_(pa0, row0, ok_r0, blk_lo);
            W12_LD_Q8_(pa1, row1, ok_r1, blk_lo);
            const u32 kb0 = blk_lo << 5;
            u32x4 pb0 = ok_t0 ? *(const __attribute__((address_space(1))) u32x4 *)(b_b + (u64)tok0 * b_nb1 + (u64)(kb0 + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 pb1 = ok_t1 ? *(const __attribute__((address_space(1))) u32x4 *)(b_b + (u64)tok1 * b_nb1 + (u64)(kb0 + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u) = pa1;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u) = pb1;
        }
        BARRIER();
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 bi = blk_lo; bi + 1u < blk_hi; ++bi) {
            const u32 bn  = bi + 1u;
            const u32 kbn = bn << 5;
            u32x4 pa0, pa1;
            W12_LD_Q8_(pa0, row0, ok_r0, bn);
            W12_LD_Q8_(pa1, row1, ok_r1, bn);
            u32x4 pb0 = ok_t0 ? *(const __attribute__((address_space(1))) u32x4 *)(b_b + (u64)tok0 * b_nb1 + (u64)(kbn + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 pb1 = ok_t1 ? *(const __attribute__((address_space(1))) u32x4 *)(b_b + (u64)tok1 * b_nb1 + (u64)(kbn + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            W12_SK64_SLICE_(cur, 0u);
            W12_SK64_SLICE_(cur, 16u);
            const u32 nxt = 1u - cur;
            *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off)           = pa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off + 32u*32u) = pa1;
            *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off)           = pb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off + 32u*32u) = pb1;
            BARRIER();
            cur = nxt;
        }
        W12_SK64_SLICE_(cur, 0u);
        W12_SK64_SLICE_(cur, 16u);
    }
    #undef W12_LD_Q8_
    #undef W12_SK64_SLICE_

    const u64 plane = (u64)n * m * bz_tot;
    __attribute__((address_space(1))) float * sp = (__attribute__((address_space(1))) float *)c_scr + (u64)sk_id * plane + (u64)bz * m * n;
    const u32 r_0 = m_tile * 64u + wm * 32u +  0u + lrc;
    const u32 r_1 = m_tile * 64u + wm * 32u + 16u + lrc;
    const u32 tb  = n_tile * 64u + wn * 32u + lh;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        const u32 t0 = tb +  0u + ii * 2u;
        const u32 t1 = tb + 16u + ii * 2u;
        if (t0 < m) { if (r_0 < n) sp[(u64)t0 * n + r_0] = acc00[ii]; if (r_1 < n) sp[(u64)t0 * n + r_1] = acc01[ii]; }
        if (t1 < m) { if (r_0 < n) sp[(u64)t1 * n + r_0] = acc10[ii]; if (r_1 < n) sp[(u64)t1 * n + r_1] = acc11[ii]; }
    }
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    out.append(emit_kernel("k_splitk_reduce_scale_silu_f32",
        ["w8b_cptr_t scratch", "w8b_ptr_t scale_dst", "w8b_ptr_t silu_dst",
         "u32 n", "u32 m", "u32 silu_n", "u32 split_k",
         "float sc", "float bias", "u64 scale_nb1", "u64 silu_nb1"], r"""
    const u64 idx   = (u64)WG_X() * 256u + LID_X();
    const u64 plane = (u64)n * m;
    if (idx >= plane) return;
    const __attribute__((address_space(1))) float * sp = (const __attribute__((address_space(1))) float *)scratch;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sk = 0u; sk < split_k; ++sk) {
        acc += sp[(u64)sk * plane + idx];
    }
    const float val = acc * sc + bias;
    const u32 tok = (u32)(idx / n);
    const u32 col = (u32)(idx - (u64)tok * n);
    *(__attribute__((address_space(1))) float *)(scale_dst + (u64)tok * scale_nb1 + (u64)col * 4u) = val;
    if (col < silu_n) {
        *(__attribute__((address_space(1))) float *)(silu_dst + (u64)tok * silu_nb1 + (u64)col * 4u) = val * fast_rcpf_(1.0f + fast_expf_(-val));
    }
""", attrs=occ8_256))

    out.append(emit_kernel("k_wmma_64x128_db_hc_down_q8_0",
        ["w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t scale_dst", "w8b_ptr_t silu_dst",
         "u32 n", "u32 m", "u32 k", "u32 silu_n", "u32 n_tiles",
         "float sc", "float bias",
         "u64 a_nb1", "u64 b_nb1", "u64 scale_nb1", "u64 silu_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32];  // 8192 B
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 128 * 32]; // 16384 B (24576 B -> 2 WGs/CU!)
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0  = tid >> 2;   // 0..63 (ALL 64 A rows in 1 pass!)
    const u32 g4   = tid & 3u;
    const u32 sw_s = (sr0 >> 2) & 3u;
    const u32 s_off = sr0 * 32u + (g4 ^ sw_s) * 8u;

    const u32 wg      = WG_X();
    const u32 m_tile  = wg / n_tiles;
    const u32 n_tile  = wg - m_tile * n_tiles;

    const u32 wm  = wid & 1u;   // 2 M-warps x 32 = 64
    const u32 wn  = wid >> 1;   // 4 N-warps x 32 = 128
    const u32 lrc = lane & 15u;
    const u32 lh  = lane >> 4;
    f32x8 acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
    f32x8 acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};

    const u32 row0 = m_tile * 64u + sr0;
    const u32 tok0 = n_tile * 128u + sr0;
    const u32 tok1 = tok0 + 64u;
    const bool ok_r0 = row0 < n;
    const bool ok_t0 = tok0 < m, ok_t1 = tok1 < m;
    const u32 nk = k >> 5;

    #define W12_LD_Q8_64_(DST_, BI_) do { \
        if (ok_r0) { \
            w8b_cptr_t bp_ = a + (u64)row0 * a_nb1 + (u64)(BI_) * 34u; \
            f16 dh_ = *(const __attribute__((address_space(1))) f16_u *)bp_; \
            u32 q0_ = *(const __attribute__((address_space(1))) u32_u *)(bp_ + 2u + g4 * 8u); \
            u32 q1_ = *(const __attribute__((address_space(1))) u32_u *)(bp_ + 6u + g4 * 8u); \
            (DST_) = (u32x4){ \
                pack_f16_mul_i8_(dh_,(i8)(q0_&255),(i8)((q0_>>8)&255)), pack_f16_mul_i8_(dh_,(i8)((q0_>>16)&255),(i8)(q0_>>24)), \
                pack_f16_mul_i8_(dh_,(i8)(q1_&255),(i8)((q1_>>8)&255)), pack_f16_mul_i8_(dh_,(i8)((q1_>>16)&255),(i8)(q1_>>24))}; \
        } else { (DST_) = (u32x4){0,0,0,0}; } \
    } while (0)
    #define W12_64X128_SLICE_(BUF_, KS_) do { \
        f16x16 fa0 = lds_load_f16x16_bk32_(la + (BUF_) * 2048u, wm * 32u +  0u + lrc, (KS_)); \
        f16x16 fa1 = lds_load_f16x16_bk32_(la + (BUF_) * 2048u, wm * 32u + 16u + lrc, (KS_)); \
        f16x16 fb0 = lds_load_f16x16_bk32_(lb + (BUF_) * 4096u, wn * 32u +  0u + lrc, (KS_)); \
        f16x16 fb1 = lds_load_f16x16_bk32_(lb + (BUF_) * 4096u, wn * 32u + 16u + lrc, (KS_)); \
        __builtin_amdgcn_s_setprio(1); \
        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa0, acc00); \
        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa1, acc01); \
        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa0, acc10); \
        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa1, acc11); \
        __builtin_amdgcn_s_setprio(0); \
    } while (0)

    if (nk > 0u) {
        const u32 k_off = (nk >= 32u) ? ((n_tile * 7u) & 31u) : 0u;
        {
            u32x4 pa0;
            W12_LD_Q8_64_(pa0, k_off);
            const u32 kb0 = k_off << 5;
            u32x4 pb0 = ok_t0 ? *(const __attribute__((address_space(1))) u32x4 *)(b + (u64)tok0 * b_nb1 + (u64)(kb0 + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 pb1 = ok_t1 ? *(const __attribute__((address_space(1))) u32x4 *)(b + (u64)tok1 * b_nb1 + (u64)(kb0 + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 64u*32u) = pb1;
        }
        BARRIER();
        u32 kc = k_off, cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {
            u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const u32 kbn = kn << 5;
            u32x4 pa0;
            W12_LD_Q8_64_(pa0, kn);
            u32x4 pb0 = ok_t0 ? *(const __attribute__((address_space(1))) u32x4 *)(b + (u64)tok0 * b_nb1 + (u64)(kbn + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 pb1 = ok_t1 ? *(const __attribute__((address_space(1))) u32x4 *)(b + (u64)tok1 * b_nb1 + (u64)(kbn + g4 * 8u) * 2u) : (u32x4){0,0,0,0};
            W12_64X128_SLICE_(cur, 0u);
            W12_64X128_SLICE_(cur, 16u);
            const u32 nxt = 1u - cur;
            *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off)           = pa0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 4096u + s_off)           = pb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 4096u + s_off + 64u*32u) = pb1;
            BARRIER();
            kc = kn; cur = nxt;
        }
        W12_64X128_SLICE_(cur, 0u);
        W12_64X128_SLICE_(cur, 16u);
    }
    #undef W12_LD_Q8_64_
    #undef W12_64X128_SLICE_

    const u32 r_0 = m_tile * 64u + wm * 32u +  0u + lrc;
    const u32 r_1 = m_tile * 64u + wm * 32u + 16u + lrc;
    const u32 tb  = n_tile * 128u + wn * 32u + lh;
    #define W12_ST_HC_(T_, R_, V_) do { \
        float val_ = (V_) * sc + bias; \
        *(__attribute__((address_space(1))) float *)(scale_dst + (u64)(T_) * scale_nb1 + (u64)(R_) * 4u) = val_; \
        if ((R_) < silu_n) *(__attribute__((address_space(1))) float *)(silu_dst + (u64)(T_) * silu_nb1 + (u64)(R_) * 4u) = val_ * fast_rcpf_(1.0f + fast_expf_(-val_)); \
    } while (0)
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        const u32 t0 = tb +  0u + ii * 2u;
        const u32 t1 = tb + 16u + ii * 2u;
        if (t0 < m) { if (r_0 < n) W12_ST_HC_(t0, r_0, acc00[ii]); if (r_1 < n) W12_ST_HC_(t0, r_1, acc01[ii]); }
        if (t1 < m) { if (r_0 < n) W12_ST_HC_(t1, r_0, acc10[ii]); if (r_1 < n) W12_ST_HC_(t1, r_1, acc11[ii]); }
    }
    #undef W12_ST_HC_
""", attrs=occ8_256))

    # -------------------------------------------------------------------------
    # 10) GDN beta_alpha Fusions for m >= 2:
    #     10A: Fusion 27 M=2..8 (Q8_0 Split-K + SIGMOID(beta) + ADD/SOFTPLUS/MUL(alpha->gate))
    #     10B: Fusion 40 M>=2 4-in-1 post-activation (after WMMA beta_alpha)
    # -------------------------------------------------------------------------
    ba_m_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_cptr_t dt_bias", "w8b_cptr_t a_log",
        "w8b_ptr_t beta_dst", "w8b_ptr_t gate_dst",
        "u32 n_half", "u32 m", "u32 k", "u32 b_n", "u32 c_n", "u32 beta_first",
        "u64 a_nb1", "u64 b_nb1", "u64 beta_nb1", "u64 gate_nb1"
    ]
    for mmax in (4,):
        bp_init = "    const u32 m_off = uni_u32_(WG_Y() * 4u);\n" + "\n".join(
            [f"    const __attribute__((address_space(1))) float * bp{t} = (const __attribute__((address_space(1))) float *)(b + (u64)(m_off + {t}u < m ? (m_off + {t}u) : 0u) * b_nb1);"
             for t in range(mmax)]
        )
        acc_init = "    " + " ".join(f"float acc{t} = 0.0f;" for t in range(mmax))
        fma4_m = "\n".join(
            f"            {{ f32x4 bt_ = *(const __attribute__((address_space(1))) f32x4 *)(bp{t} + kb_ + w_ * 4u); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(mmax)
        )
        red_m = "\n".join(f"    acc{t} = warp_sum_dpp_(acc{t});" for t in range(mmax)) + "\n    if (lane == 0u) {\n" + "\n".join(
            f"        lds_r[wid * {mmax}u + {t}u] = acc{t};" for t in range(mmax)
        ) + "\n    }"
        body_ba = f"""    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_half * 2u) return;
{bp_init}
{acc_init}
    const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    __amdgpu_buffer_rsrc_t r_a = w12r_buf_rsrc_(a + (u64)row * a_nb1, nblocks * 34u);
    #pragma clang loop unroll(disable)
    for (u32 s = wid; s < nsteps; s += 4u) {{
        const u32 b_c = s * 16u + bi_l;
        const u32 off = b_c * 34u;
        const float df = fp16_to_f32(w7_ld_slc_b16_(r_a, off));
        const float n128 = -128.0f * df;
        const u32x4 q_c = w7_ld_slc_b128_(r_a, off + q_add);
        const u32 kb_ = b_c * 32u + g2 * 16u;
        _Pragma("unroll")
        for (u32 w_ = 0u; w_ < 4u; ++w_) {{
            u32 u_ = q_c[w_] ^ 0x80808080u;
            float f0_ = (float)(u_ & 0xffu) * df + n128;
            float f1_ = (float)((u_ >> 8) & 0xffu) * df + n128;
            float f2_ = (float)((u_ >> 16) & 0xffu) * df + n128;
            float f3_ = (float)(u_ >> 24) * df + n128;
{fma4_m}
        }}
    }}
    if (wid == 0u) {{
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            const u32 off = b_c * 34u;
            const float df = fp16_to_f32(w7_ld_slc_b16_(r_a, off));
            const float n128 = -128.0f * df;
            const u32x4 q_c = w7_ld_slc_b128_(r_a, off + q_add);
            const u32 kb_ = b_c * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_ = (float)(u_ & 0xffu) * df + n128;
                float f1_ = (float)((u_ >> 8) & 0xffu) * df + n128;
                float f2_ = (float)((u_ >> 16) & 0xffu) * df + n128;
                float f3_ = (float)(u_ >> 24) * df + n128;
{fma4_m}
            }}
        }}
    }}
{red_m}
    BARRIER();
    if (LID_X() < 4u && (m_off + LID_X()) < m) {{
        const u32 lt = LID_X();
        const u32 t  = m_off + lt;
        const float val = (lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt]);
        const bool is_beta = beta_first ? (row < n_half) : (row >= n_half);
        const u32 h = (row < n_half) ? row : (row - n_half);
        if (is_beta) {{
            *(__attribute__((address_space(1))) float *)(beta_dst + (u64)t * beta_nb1 + (u64)h * 4u) = fast_rcpf_(1.0f + fast_expf_(-val));
        }} else {{
            const float dt = ((const __attribute__((address_space(1))) float *)dt_bias)[h % b_n];
            const float al = ((const __attribute__((address_space(1))) float *)a_log)[h % c_n];
            *(__attribute__((address_space(1))) float *)(gate_dst + (u64)t * gate_nb1 + (u64)h * 4u) = softplusf_(val + dt) * al;
        }}
    }}
"""
        out.append(emit_kernel(f"k_mm_gdn_beta_alpha_q8_0_m{mmax}_slc", ba_m_params, body_ba, attrs=occ16_128))

    out.append(emit_kernel("k_gdn_beta_alpha_act_f32",
        ["w8b_cptr_t ba_in", "w8b_cptr_t dt_bias", "w8b_cptr_t a_log",
         "w8b_ptr_t beta_dst", "w8b_ptr_t gate_dst",
         "u32 n_half", "u32 m", "u32 b_n", "u32 c_n", "u32 beta_first",
         "u64 ba_nb1", "u64 beta_nb1", "u64 gate_nb1"], r"""
    const u64 idx = (u64)WG_X() * 256u + LID_X();
    const u64 tot = (u64)n_half * m;
    if (idx >= tot) return;
    const u32 t = (u32)(idx / n_half);
    const u32 h = (u32)(idx - (u64)t * n_half);
    const __attribute__((address_space(1))) float * row_p = (const __attribute__((address_space(1))) float *)(ba_in + (u64)t * ba_nb1);
    const float b_raw = row_p[beta_first ? h : (h + n_half)];
    const float a_raw = row_p[beta_first ? (h + n_half) : h];
    const float dt = ((const __attribute__((address_space(1))) float *)dt_bias)[h % b_n];
    const float al = ((const __attribute__((address_space(1))) float *)a_log)[h % c_n];
    *(__attribute__((address_space(1))) float *)(beta_dst + (u64)t * beta_nb1 + (u64)h * 4u) = fast_rcpf_(1.0f + fast_expf_(-b_raw));
    *(__attribute__((address_space(1))) float *)(gate_dst + (u64)t * gate_nb1 + (u64)h * 4u) = softplusf_(a_raw + dt) * al;
""", attrs=occ8_256))

    # 11) Vectorized 64B FILL utility
    out.append(emit_kernel("k_fill_f32_v4x4",
        ["w8b_ptr_t dst", "float v", "u64 n4"], r"""
    const u64 base = ((u64)WG_X() * 256u + LID_X()) * 4u;
    if (base >= n4) return;
    __attribute__((address_space(1))) f32x4 * dp = (__attribute__((address_space(1))) f32x4 *)dst;
    const f32x4 fv = {v, v, v, v};
    if (base + 4u <= n4) {
        dp[base + 0u] = fv;
        dp[base + 1u] = fv;
        dp[base + 2u] = fv;
        dp[base + 3u] = fv;
    } else {
        for (u64 i = base; i < n4; ++i) dp[i] = fv;
    }
""", attrs=occ8_256))

    return out

# === WAVE-14B: UNIVERSAL HIGH-d_state (nc <= 256+ / ARBITRARY nc) SSM_SCAN KERNELS END ===
# === WAVE-14A: UNIVERSAL BF16 ZIP3C SWIGLU, LAYERNORM/BIAS/ACT/CONV FUSIONS & DIRECT B-PACK ===
def emit_w14a_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
    occ16_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"
    occ8_256  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 16)"
    wg64_attr = "amdgpu_flat_work_group_size(64, 64)"
    wg128_attr = "amdgpu_flat_work_group_size(128, 128)"
    wg256_attr = "amdgpu_flat_work_group_size(256, 256)"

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
static inline u32x2 w14a_pack_f32x4_(f32x4 v, u32 pack_fmt) {
    if (pack_fmt == 2u) {
        return (u32x2){pack_bf16x2_(v[0], v[1]), pack_bf16x2_(v[2], v[3])};
    }
    return (u32x2){pack_f16x2_(v[0], v[1]), pack_f16x2_(v[2], v[3])};
}
""")

    # -------------------------------------------------------------------------
    # GROUP A: M=1 Dense BF16 Zip3c (fmt == 3) Fused Gate+Up+SwiGLU (pipelined, runtime kfd_slc aux=4/0)
    # -------------------------------------------------------------------------
    z3c_sw_params = [
        "w14a_cptr_t zg", "w14a_cptr_t zu", "w14a_cptr_t b", "w14a_ptr_t c",
        "u32 n", "u32 k",
        "u64 row_off_g", "u32 rel_pad_g",
        "u64 row_off_u", "u32 rel_pad_u",
        "u64 c_nb0", "u32 kfd_slc"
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
        const u32 bi0   = (t_beg * 32u + lane) * 2u;
        u32   exg_c = {ld32}(r_g, toff0 + ex_off);
        u32x2 smg_c = {ld64}(r_g, toff0 + sm_off);
        f32x4 ba_c  = bv[bi0];
        f32x4 bb_c  = bv[bi0 + 1u];
        u32   exu_c = {ld32}(r_u, toff0 + ex_off);
        u32x2 smu_c = {ld64}(r_u, toff0 + sm_off);
        u32 eg0 = eg_b, eu0 = eu_b;
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t + 1u < t_end; ++t) {{
            const u32 toff_n = (t + 1u) * 352u;
            const u32 bi_n   = ((t + 1u) * 32u + lane) * 2u;
            const u32   exg_n = {ld32}(r_g, toff_n + ex_off);
            const u32x2 smg_n = {ld64}(r_g, toff_n + sm_off);
            const f32x4 ba_n  = bv[bi_n];
            const f32x4 bb_n  = bv[bi_n + 1u];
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
    w14a_cf32x4_p bv = (w14a_cf32x4_p)b;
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
    out.append(emit_kernel("k_mv_swiglu_zip3c_bf16_slc", z3c_sw_params, f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = 0u, t_end = nsteps;
{z3c_sw_core}
    float sg = warp_sum_dpp_(g0), su = warp_sum_dpp_(u0);
    if (lane == 0u) {{
        *(w14a_f32_p)(c + (u64)row * c_nb0) = (sg * fast_rcpf_(1.0f + fast_expf_(-sg))) * su;
    }}
""", occ16_128))
    out.append(emit_kernel("k_mv_sk2_bx64_swiglu_zip3c_bf16_slc", z3c_sw_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[2];
    __attribute__((address_space(3), aligned(16))) static float lds_u[2];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 mid    = nsteps >> 1;
    const u32 t_beg  = (wid == 0u) ? 0u : mid;
    const u32 t_end  = (wid == 0u) ? mid : nsteps;
{z3c_sw_core}
    float sg = warp_sum_dpp_(g0), su = warp_sum_dpp_(u0);
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = lds_g[0] + lds_g[1];
        float tu = lds_u[0] + lds_u[1];
        *(w14a_f32_p)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}
""", occ16_64))
    out.append(emit_kernel("k_mv_sk_swiglu_zip3c_bf16_slc", z3c_sw_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = (wid * nsteps) >> 2;
    const u32 t_end  = ((wid + 1u) * nsteps) >> 2;
{z3c_sw_core}
    float sg = warp_sum_dpp_(g0), su = warp_sum_dpp_(u0);
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = (lds_g[0] + lds_g[1]) + (lds_g[2] + lds_g[3]);
        float tu = (lds_u[0] + lds_u[1]) + (lds_u[2] + lds_u[3]);
        *(w14a_f32_p)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}
""", occ16_128))

    # -------------------------------------------------------------------------
    # GROUP B: Universal LayerNorm NORM + MUL(w) [+ ADD(b)] (+ Direct Prefill B-Pack)
    # -------------------------------------------------------------------------
    ln_params = [
        "w14a_cptr_t src", "w14a_cptr_t w", "w14a_cptr_t b", "w14a_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"
    ]
    def _ln256_body(ld_f4, st_f4):
        return f"""
    if (n4 <= 256u) {{
        f32x4 v = (tid < n4) ? {ld_f4}(sp + tid) : (f32x4){{0,0,0,0}};
        float ws = warp_sum_dpp_(v[0] + v[1] + v[2] + v[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
        f32x4 d = (tid < n4) ? (v - mean) : (f32x4){{0,0,0,0}};
        float wv = warp_sum_dpp_(d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3]);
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
        float ws = warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3]));
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
        f32x4 d0 = v0 - mean;
        f32x4 d1 = (tid + 256u < n4) ? (v1 - mean) : (f32x4){{0,0,0,0}};
        float wv = warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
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
        float ws = warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
                               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]));
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
        f32x4 d0 = v0 - mean;
        f32x4 d1 = v1 - mean;
        f32x4 d2 = (tid + 512u < n4) ? (v2 - mean) : (f32x4){{0,0,0,0}};
        f32x4 d3 = (tid + 768u < n4) ? (v3 - mean) : (f32x4){{0,0,0,0}};
        float wv = warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                               + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]
                               + d2[0]*d2[0]+d2[1]*d2[1]+d2[2]*d2[2]+d2[3]*d2[3]
                               + d3[0]*d3[0]+d3[1]*d3[1]+d3[2]*d3[2]+d3[3]*d3[3]);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float var = (lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0;
        float inv = fast_rsqrtf_(var + eps);
        f32x4 o0 = d0 * (wp[tid] * inv);
        f32x4 o1 = d1 * (wp[tid + 256u] * inv);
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
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = sp[i];
        sum += v[0] + v[1] + v[2] + v[3];
    }}
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
    float var = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 d = sp[i] - mean;
        var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
    }}
    float wv = warp_sum_dpp_(var);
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
    out.append(emit_kernel("k_norm_mul_add_f32_v4_256", ln_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    w14a_cf32x4_p sp = (w14a_cf32x4_p)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    w14a_cf32x4_p bp = b ? (w14a_cf32x4_p)(b + (u64)i1*b_nb1 + (u64)i2*b_nb2 + (u64)i3*b_nb3) : 0;
    w14a_f32x4_p  dp = (w14a_f32x4_p)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (__builtin_expect(kfd_slc == 0u, 1)) {{
{_ln256_body("w12_23_ld_f32x4_ca_", "w12_23_st_f32x4_ca_")}
    }} else {{
{_ln256_body("w12_23_ld_f32x4_nt_", "w12_23_st_f32x4_nt_")}
    }}
""", attrs=wg256_attr))

    out.append(emit_kernel("k_norm_mul_add_f32_v4_32", ln_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 row  = WG_X() * 8u + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    w14a_cf32x4_p sp = (w14a_cf32x4_p)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    w14a_cf32x4_p bp = b ? (w14a_cf32x4_p)(b + (u64)i1*b_nb1 + (u64)i2*b_nb2 + (u64)i3*b_nb3) : 0;
    w14a_f32x4_p  dp = (w14a_f32x4_p)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        float mean = warp_sum_dpp_(v[0] + v[1] + v[2] + v[3]) * inv_ne0;
        f32x4 d = (lane < n4) ? (v - mean) : (f32x4){0,0,0,0};
        float var = warp_sum_dpp_(d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3]) * inv_ne0;
        float inv = fast_rsqrtf_(var + eps);
        if (lane < n4) {
            f32x4 o = d * (wp[lane] * inv);
            if (bp) o += bp[lane];
            dp[lane] = o;
        }
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        float mean = warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])) * inv_ne0;
        f32x4 d0 = v0 - mean;
        f32x4 d1 = (lane + 32u < n4) ? (v1 - mean) : (f32x4){0,0,0,0};
        float var = warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                                + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]) * inv_ne0;
        float inv = fast_rsqrtf_(var + eps);
        f32x4 o0 = d0 * (wp[lane] * inv);
        if (bp) o0 += bp[lane];
        dp[lane] = o0;
        if (lane + 32u < n4) {
            f32x4 o1 = d1 * (wp[lane + 32u] * inv);
            if (bp) o1 += bp[lane + 32u];
            dp[lane + 32u] = o1;
        }
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0] + v[1] + v[2] + v[3];
    }
    float mean = warp_sum_dpp_(sum) * inv_ne0;
    float var = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 d = sp[i] - mean;
        var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
    }
    float inv = fast_rsqrtf_(warp_sum_dpp_(var) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 o = (sp[i] - mean) * (wp[i] * inv);
        if (bp) o += bp[i];
        dp[i] = o;
    }
""", attrs=wg256_attr))

    # Prefill Direct B-Pack Norm Kernels (LayerNorm, RMSNorm, Add+RMSNorm -> F16/BF16 pack_slots + optional F32 elision)
    out.append(emit_kernel("k_norm_mul_add_pack_f32_v4_256",
        ["w14a_cptr_t src", "w14a_cptr_t w", "w14a_cptr_t b", "w14a_ptr_t dst", "w14a_ptr_t b_pad",
         "u32 ne0", "u32 m", "u32 k_pad", "u32 pack_fmt",
         "u64 nb1", "u64 w_nb1", "u64 b_nb1", "u64 d_nb1", "u64 pad_nb1",
         "float eps", "float inv_ne0"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    if (row >= m) return;
    w14a_cf32x4_p sp = (w14a_cf32x4_p)(src + (u64)row * nb1);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(w   + (u64)row * w_nb1);
    w14a_cf32x4_p bp = b ? (w14a_cf32x4_p)(b + (u64)row * b_nb1) : 0;
    w14a_f32x4_p  dp = dst ? (w14a_f32x4_p)(dst + (u64)row * d_nb1) : 0;
    w14a_u32x2_p  pp = (w14a_u32x2_p)(b_pad + (u64)row * pad_nb1);
    const u32 n4 = ne0 >> 2;
    const u32 kp4 = k_pad >> 2;
    if (n4 <= 1024u) {
        f32x4 v0 = (tid < n4)        ? sp[tid]        : (f32x4){0,0,0,0};
        f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){0,0,0,0};
        f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){0,0,0,0};
        float ws = warp_sum_dpp_((v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
                               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]));
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
        f32x4 d0 = (tid < n4)        ? (v0 - mean) : (f32x4){0,0,0,0};
        f32x4 d1 = (tid + 256u < n4) ? (v1 - mean) : (f32x4){0,0,0,0};
        f32x4 d2 = (tid + 512u < n4) ? (v2 - mean) : (f32x4){0,0,0,0};
        f32x4 d3 = (tid + 768u < n4) ? (v3 - mean) : (f32x4){0,0,0,0};
        float wv = warp_sum_dpp_(d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]
                               + d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]
                               + d2[0]*d2[0]+d2[1]*d2[1]+d2[2]*d2[2]+d2[3]*d2[3]
                               + d3[0]*d3[0]+d3[1]*d3[1]+d3[2]*d3[2]+d3[3]*d3[3]);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float inv = fast_rsqrtf_((lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0 + eps);
        #define W14A_LN_EMIT_(IDX_, DV_) do { \
            if ((IDX_) < n4) { \
                f32x4 o_ = (DV_) * (wp[(IDX_)] * inv); \
                if (bp) o_ += bp[(IDX_)]; \
                if (dp) dp[(IDX_)] = o_; \
                pp[(IDX_)] = w14a_pack_f32x4_(o_, pack_fmt); \
            } \
        } while (0)
        W14A_LN_EMIT_(tid, d0);
        W14A_LN_EMIT_(tid + 256u, d1);
        W14A_LN_EMIT_(tid + 512u, d2);
        W14A_LN_EMIT_(tid + 768u, d3);
        #undef W14A_LN_EMIT_
    } else {
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 v = sp[i];
            sum += v[0] + v[1] + v[2] + v[3];
        }
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float mean = (lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0;
        float var = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 d = sp[i] - mean;
            var += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
        }
        float wv = warp_sum_dpp_(var);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float inv = fast_rsqrtf_((lds_v[0]+lds_v[1]+lds_v[2]+lds_v[3]+lds_v[4]+lds_v[5]+lds_v[6]+lds_v[7]) * inv_ne0 + eps);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 o = (sp[i] - mean) * (wp[i] * inv);
            if (bp) o += bp[i];
            if (dp) dp[i] = o;
            pp[i] = w14a_pack_f32x4_(o, pack_fmt);
        }
    }
    for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){0u, 0u};
""", attrs=occ8_256))

    out.append(emit_kernel("k_rms_norm_mul_pack_f32_v4_256",
        ["w14a_cptr_t src", "w14a_cptr_t w", "w14a_ptr_t dst", "w14a_ptr_t b_pad",
         "u32 ne0", "u32 m", "u32 k_pad", "u32 pack_fmt",
         "u64 nb1", "u64 w_nb1", "u64 d_nb1", "u64 pad_nb1",
         "float eps", "float inv_ne0"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    if (row >= m) return;
    w14a_cf32x4_p sp = (w14a_cf32x4_p)(src + (u64)row * nb1);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(w   + (u64)row * w_nb1);
    w14a_f32x4_p  dp = dst ? (w14a_f32x4_p)(dst + (u64)row * d_nb1) : 0;
    w14a_u32x2_p  pp = (w14a_u32x2_p)(b_pad + (u64)row * pad_nb1);
    const u32 n4 = ne0 >> 2;
    const u32 kp4 = k_pad >> 2;
    if (n4 <= 1024u) {
        f32x4 v0 = (tid < n4)        ? sp[tid]        : (f32x4){0,0,0,0};
        f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){0,0,0,0};
        f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){0,0,0,0};
        float ws = warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                               + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                               + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                               + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_((lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0 + eps);
        #define W14A_RN_EMIT_(IDX_, VV_) do { \
            if ((IDX_) < n4) { \
                f32x4 o_ = (VV_) * (wp[(IDX_)] * inv); \
                if (dp) dp[(IDX_)] = o_; \
                pp[(IDX_)] = w14a_pack_f32x4_(o_, pack_fmt); \
            } \
        } while (0)
        W14A_RN_EMIT_(tid, v0);
        W14A_RN_EMIT_(tid + 256u, v1);
        W14A_RN_EMIT_(tid + 512u, v2);
        W14A_RN_EMIT_(tid + 768u, v3);
        #undef W14A_RN_EMIT_
    } else {
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 v = sp[i];
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_((lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0 + eps);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 o = sp[i] * (wp[i] * inv);
            if (dp) dp[i] = o;
            pp[i] = w14a_pack_f32x4_(o, pack_fmt);
        }
    }
    for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){0u, 0u};
""", attrs=occ8_256))

    out.append(emit_kernel("k_add_rms_norm_mul_pack_f32_v4_256",
        ["w14a_cptr_t a", "w14a_cptr_t b", "w14a_cptr_t w", "w14a_ptr_t h_dst", "w14a_ptr_t n_dst", "w14a_ptr_t b_pad",
         "u32 ne0", "u32 m", "u32 k_pad", "u32 pack_fmt",
         "u64 a_nb1", "u64 b_nb1", "u64 w_nb1", "u64 h_nb1", "u64 n_nb1", "u64 pad_nb1",
         "float eps", "float inv_ne0"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    if (row >= m) return;
    w14a_cf32x4_p ap = (w14a_cf32x4_p)(a + (u64)row * a_nb1);
    w14a_cf32x4_p bp = (w14a_cf32x4_p)(b + (u64)row * b_nb1);
    w14a_cf32x4_p wp = (w14a_cf32x4_p)(w + (u64)row * w_nb1);
    w14a_f32x4_p  hp = h_dst ? (w14a_f32x4_p)(h_dst + (u64)row * h_nb1) : 0;
    w14a_f32x4_p  np = n_dst ? (w14a_f32x4_p)(n_dst + (u64)row * n_nb1) : 0;
    w14a_u32x2_p  pp = (w14a_u32x2_p)(b_pad + (u64)row * pad_nb1);
    const u32 n4 = ne0 >> 2;
    const u32 kp4 = k_pad >> 2;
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
        float ws = warp_sum_dpp_(h0[0]*h0[0]+h0[1]*h0[1]+h0[2]*h0[2]+h0[3]*h0[3]
                               + h1[0]*h1[0]+h1[1]*h1[1]+h1[2]*h1[2]+h1[3]*h1[3]
                               + h2[0]*h2[0]+h2[1]*h2[1]+h2[2]*h2[2]+h2[3]*h2[3]
                               + h3[0]*h3[0]+h3[1]*h3[1]+h3[2]*h3[2]+h3[3]*h3[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_((lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0 + eps);
        #define W14A_ARN_EMIT_(IDX_, HV_) do { \
            if ((IDX_) < n4) { \
                f32x4 o_ = (HV_) * (wp[(IDX_)] * inv); \
                if (np) np[(IDX_)] = o_; \
                pp[(IDX_)] = w14a_pack_f32x4_(o_, pack_fmt); \
            } \
        } while (0)
        W14A_ARN_EMIT_(tid, h0);
        W14A_ARN_EMIT_(tid + 256u, h1);
        W14A_ARN_EMIT_(tid + 512u, h2);
        W14A_ARN_EMIT_(tid + 768u, h3);
        #undef W14A_ARN_EMIT_
    } else {
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 h = ap[i] + bp[i];
            if (hp) hp[i] = h;
            sum += h[0]*h[0] + h[1]*h[1] + h[2]*h[2] + h[3]*h[3];
        }
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float inv = fast_rsqrtf_((lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7]) * inv_ne0 + eps);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 h = hp ? hp[i] : (ap[i] + bp[i]);
            f32x4 o = h * (wp[i] * inv);
            if (np) np[i] = o;
            pp[i] = w14a_pack_f32x4_(o, pack_fmt);
        }
    }
    for (u32 i = n4 + tid; i < kp4; i += 256u) pp[i] = (u32x2){0u, 0u};
""", attrs=occ8_256))

    # GROUP C (29 *_act_* MV/MM kernels) consolidated into fast MV/MM + k_add_bias_act_f32_v4

    # -------------------------------------------------------------------------
    # GROUP D: Universal ADD(x, bias1d) + UNARY(act) [+ Direct B-Pack] & ADD(x, bias1d) + ADD(res)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_add_bias_act_f32_v4",
        ["w14a_cptr_t a", "w14a_cptr_t bias", "w14a_ptr_t dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 act_op"], r"""
    const u32 c4   = WG_X() * 128u + LID_X();
    const u32 n4   = ne0 >> 2;
    const u32 r0   = WG_Y() * 4u;
    const u32 rows = ne1 * ne2 * ne3;
    if (c4 >= n4 || r0 >= rows) return;
    const u64 col_b = (u64)c4 * 16u;
    const f32x4 bv = *(w14a_cf32x4_p)(bias + col_b);
    if (ne2 == 1u && ne3 == 1u) {
        if (r0 + 3u < ne1) {
            w14a_cptr_t ap0 = a + (u64)r0 * a_nb1 + col_b;
            w14a_ptr_t  dp0 = dst + (u64)r0 * d_nb1 + col_b;
            f32x4 x0 = *(w14a_cf32x4_p)(ap0);
            f32x4 x1 = *(w14a_cf32x4_p)(ap0 + a_nb1);
            f32x4 x2 = *(w14a_cf32x4_p)(ap0 + a_nb1 * 2u);
            f32x4 x3 = *(w14a_cf32x4_p)(ap0 + a_nb1 * 3u);
            *(w14a_f32x4_p)(dp0)              = w14a_act_f32x4_(x0 + bv, act_op);
            *(w14a_f32x4_p)(dp0 + d_nb1)      = w14a_act_f32x4_(x1 + bv, act_op);
            *(w14a_f32x4_p)(dp0 + d_nb1 * 2u) = w14a_act_f32x4_(x2 + bv, act_op);
            *(w14a_f32x4_p)(dp0 + d_nb1 * 3u) = w14a_act_f32x4_(x3 + bv, act_op);
        } else {
            for (u32 k = 0u; k < 4u && (r0 + k) < ne1; ++k) {
                f32x4 x = *(w14a_cf32x4_p)(a + (u64)(r0 + k) * a_nb1 + col_b);
                *(w14a_f32x4_p)(dst + (u64)(r0 + k) * d_nb1 + col_b) = w14a_act_f32x4_(x + bv, act_op);
            }
        }
        return;
    }
    for (u32 k = 0u; k < 4u && (r0 + k) < rows; ++k) {
        u32 rw = r0 + k;
        u32 i1 = rw % ne1; u32 rt = rw / ne1; u32 i2 = rt % ne2; u32 i3 = rt / ne2;
        f32x4 x = *(w14a_cf32x4_p)(a + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3 + col_b);
        *(w14a_f32x4_p)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3 + col_b) = w14a_act_f32x4_(x + bv, act_op);
    }
""", wg128_attr))

    out.append(emit_kernel("k_add_bias_act_pack_f32_v4",
        ["w14a_cptr_t a", "w14a_cptr_t bias", "w14a_ptr_t dst", "w14a_ptr_t b_pad",
         "u32 ne0", "u32 k_pad", "u32 m", "u32 act_op", "u32 pack_fmt",
         "u64 a_nb1", "u64 d_nb1", "u64 pad_nb1"], r"""
    const u32 c4  = WG_X() * 128u + LID_X();
    const u32 kp4 = k_pad >> 2;
    const u32 r0  = WG_Y() * 4u;
    if (c4 >= kp4 || r0 >= m) return;
    const u32 n4  = ne0 >> 2;
    const u64 col_b = (u64)c4 * 16u;
    const u64 pad_c = (u64)c4 * 8u;
    if (c4 < n4) {
        const f32x4 bv = *(w14a_cf32x4_p)(bias + col_b);
        for (u32 k = 0u; k < 4u && (r0 + k) < m; ++k) {
            u32 rw = r0 + k;
            f32x4 x = *(w14a_cf32x4_p)(a + (u64)rw * a_nb1 + col_b);
            f32x4 y = w14a_act_f32x4_(x + bv, act_op);
            if (dst) *(w14a_f32x4_p)(dst + (u64)rw * d_nb1 + col_b) = y;
            *(w14a_u32x2_p)(b_pad + (u64)rw * pad_nb1 + pad_c) = w14a_pack_f32x4_(y, pack_fmt);
        }
    } else {
        for (u32 k = 0u; k < 4u && (r0 + k) < m; ++k) {
            *(w14a_u32x2_p)(b_pad + (u64)(r0 + k) * pad_nb1 + pad_c) = (u32x2){0u, 0u};
        }
    }
""", wg128_attr))

    out.append(emit_kernel("k_add_bias_res_f32_v4",
        ["w14a_cptr_t a", "w14a_cptr_t bias", "w14a_cptr_t res", "w14a_ptr_t dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 r_nb1", "u64 r_nb2", "u64 r_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 c4   = WG_X() * 128u + LID_X();
    const u32 n4   = ne0 >> 2;
    const u32 r0   = WG_Y() * 4u;
    const u32 rows = ne1 * ne2 * ne3;
    if (c4 >= n4 || r0 >= rows) return;
    const u64 col_b = (u64)c4 * 16u;
    const f32x4 bv = *(w14a_cf32x4_p)(bias + col_b);
    if (ne2 == 1u && ne3 == 1u) {
        if (r0 + 3u < ne1) {
            w14a_cptr_t ap0 = a   + (u64)r0 * a_nb1 + col_b;
            w14a_cptr_t rp0 = res + (u64)r0 * r_nb1 + col_b;
            w14a_ptr_t  dp0 = dst + (u64)r0 * d_nb1 + col_b;
            f32x4 y0 = (*(w14a_cf32x4_p)(ap0)              + bv) + *(w14a_cf32x4_p)(rp0);
            f32x4 y1 = (*(w14a_cf32x4_p)(ap0 + a_nb1)      + bv) + *(w14a_cf32x4_p)(rp0 + r_nb1);
            f32x4 y2 = (*(w14a_cf32x4_p)(ap0 + a_nb1 * 2u) + bv) + *(w14a_cf32x4_p)(rp0 + r_nb1 * 2u);
            f32x4 y3 = (*(w14a_cf32x4_p)(ap0 + a_nb1 * 3u) + bv) + *(w14a_cf32x4_p)(rp0 + r_nb1 * 3u);
            *(w14a_f32x4_p)(dp0)              = y0;
            *(w14a_f32x4_p)(dp0 + d_nb1)      = y1;
            *(w14a_f32x4_p)(dp0 + d_nb1 * 2u) = y2;
            *(w14a_f32x4_p)(dp0 + d_nb1 * 3u) = y3;
        } else {
            for (u32 k = 0u; k < 4u && (r0 + k) < ne1; ++k) {
                f32x4 x = *(w14a_cf32x4_p)(a   + (u64)(r0 + k) * a_nb1 + col_b);
                f32x4 r = *(w14a_cf32x4_p)(res + (u64)(r0 + k) * r_nb1 + col_b);
                *(w14a_f32x4_p)(dst + (u64)(r0 + k) * d_nb1 + col_b) = (x + bv) + r;
            }
        }
        return;
    }
    for (u32 k = 0u; k < 4u && (r0 + k) < rows; ++k) {
        u32 rw = r0 + k;
        u32 i1 = rw % ne1; u32 rt = rw / ne1; u32 i2 = rt % ne2; u32 i3 = rt / ne2;
        f32x4 x = *(w14a_cf32x4_p)(a   + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3 + col_b);
        f32x4 r = *(w14a_cf32x4_p)(res + (u64)i1*r_nb1 + (u64)i2*r_nb2 + (u64)i3*r_nb3 + col_b);
        *(w14a_f32x4_p)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3 + col_b) = (x + bv) + r;
    }
""", wg128_attr))

    # -------------------------------------------------------------------------
    # GROUP E: Universal CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) [+ ADD(bias)] [+ SILU]
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_conv_state_ssm_bias_silu_f32_nt1",
        ["w14a_cptr_t state_in", "w14a_cptr_t x_in", "w14a_cptr_t coef", "w14a_cf32_p bias",
         "w14a_ptr_t state_dst", "w14a_ptr_t dst",
         "u32 nr", "u32 ns", "u32 apply_silu",
         "u64 si_nb0", "u64 si_nb1", "u64 si_nb2",
         "u64 x_nb1", "u64 x_nb2",
         "u64 c_nb1",
         "u64 sd_nb0", "u64 sd_nb1", "u64 sd_nb2",
         "u64 d_nb2"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_s[192];
    const u32 tid = LID_X();
    const u32 base_ch = WG_X() * 64u;
    const u32 i0 = base_ch + tid;
    const u32 i3 = WG_Y();
    if (i3 >= ns) return;
    w14a_cptr_t si_seq = state_in  + (u64)i3 * si_nb2;
    w14a_ptr_t  sd_seq = state_dst + (u64)i3 * sd_nb2;
    if (base_ch + 64u <= nr && si_nb0 == 4u && si_nb1 == 12u && sd_nb0 == 4u && sd_nb1 == 12u &&
        c_nb1 == 16u && ((((u64)si_seq | (u64)sd_seq | (u64)coef) & 15u) == 0u)) {
        if (tid < 48u) {
            ((__attribute__((address_space(3))) f32x4 *)lds_s)[tid] =
                ((w14a_cf32x4_p)(si_seq + (u64)base_ch * 12u))[tid];
        }
        BARRIER();
        const float s0 = lds_s[tid * 3u + 0u];
        const float s1 = lds_s[tid * 3u + 1u];
        const float s2 = lds_s[tid * 3u + 2u];
        const float s3 = *(w14a_cf32_p)(x_in + (u64)i0 * x_nb1 + (u64)i3 * x_nb2);
        const f32x4 cv = *(w14a_cf32x4_p)(coef + (u64)i0 * 16u);
        lds_s[tid * 3u + 0u] = s1;
        lds_s[tid * 3u + 1u] = s2;
        lds_s[tid * 3u + 2u] = s3;
        float sum = s0 * cv[0] + s1 * cv[1] + s2 * cv[2] + s3 * cv[3];
        if (bias) sum += bias[i0];
        if (apply_silu) sum = sum * fast_rcpf_(1.0f + fast_expf_(-sum));
        ((w14a_f32_p)(dst + (u64)i3 * d_nb2))[i0] = sum;
        BARRIER();
        if (tid < 48u) {
            ((w14a_f32x4_p)(sd_seq + (u64)base_ch * 12u))[tid] =
                ((__attribute__((address_space(3))) f32x4 *)lds_s)[tid];
        }
        return;
    }
    if (i0 >= nr) return;
    w14a_cptr_t sip = si_seq + (u64)i0 * si_nb1;
    float s0 = *(w14a_cf32_p)(sip + 0u * si_nb0);
    float s1 = *(w14a_cf32_p)(sip + 1u * si_nb0);
    float s2 = *(w14a_cf32_p)(sip + 2u * si_nb0);
    float s3 = *(w14a_cf32_p)(x_in + (u64)i0 * x_nb1 + (u64)i3 * x_nb2);
    w14a_ptr_t sdp = sd_seq + (u64)i0 * sd_nb1;
    *(w14a_f32_p)(sdp + 0u * sd_nb0) = s1;
    *(w14a_f32_p)(sdp + 1u * sd_nb0) = s2;
    *(w14a_f32_p)(sdp + 2u * sd_nb0) = s3;
    w14a_cf32_p cp = (w14a_cf32_p)(coef + (u64)i0 * c_nb1);
    float sum = s0 * cp[0] + s1 * cp[1] + s2 * cp[2] + s3 * cp[3];
    if (bias) sum += bias[i0];
    if (apply_silu) sum = sum * fast_rcpf_(1.0f + fast_expf_(-sum));
    ((w14a_f32_p)(dst + (u64)i3 * d_nb2))[i0] = sum;
""", wg64_attr))

    out.append(emit_kernel("k_concat_ssm_conv_bias_silu_inplace_f32",
        ["w14a_cptr_t s0", "w14a_cptr_t s1", "w14a_cptr_t coef", "w14a_cf32_p bias",
         "w14a_ptr_t state_dst", "w14a_ptr_t dst",
         "u32 nr", "u32 nt", "u32 ns", "u32 apply_silu",
         "u64 s0_nb1", "u64 s0_nb2",
         "u64 s1_nb0", "u64 s1_nb2",
         "u64 c_nb1", "u64 sd_nb2",
         "u64 d_nb1", "u64 d_nb2"], r"""
    const u32 ch  = WG_X() * 64u + LID_X();
    const u32 seq = WG_Y();
    if (ch >= nr || seq >= ns) return;
    w14a_cptr_t s0_seq = s0  + (u64)seq * s0_nb2;
    w14a_cptr_t s1_seq = s1  + (u64)seq * s1_nb2 + (u64)ch * 4u;
    w14a_ptr_t  d_seq  = dst + (u64)seq * d_nb2  + (u64)ch * 4u;
    w14a_cf32_p cp = (w14a_cf32_p)(coef + (u64)ch * c_nb1);
    const float k0 = cp[0], k1 = cp[1], k2 = cp[2], k3 = cp[3];
    const float bv = bias ? bias[ch] : 0.0f;
    w14a_cf32_p r0 = (w14a_cf32_p)(s0_seq + (u64)ch * s0_nb1);
    float xm3 = r0[0], xm2 = r0[1], xm1 = r0[2];
    for (u32 t = 0u; t < nt; ++t) {
        const float xc = *(w14a_cf32_p)(s1_seq + (u64)t * s1_nb0);
        float s = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
        if (apply_silu) s = s * fast_rcpf_(1.0f + fast_expf_(-s));
        *(w14a_f32_p)(d_seq + (u64)t * d_nb1) = s;
        xm3 = xm2; xm2 = xm1; xm1 = xc;
    }
    w14a_f32_p sd = (w14a_f32_p)(state_dst + (u64)seq * sd_nb2) + (u64)ch * 3u;
    sd[0] = xm3; sd[1] = xm2; sd[2] = xm1;
""", wg64_attr))

    out.append(emit_kernel("k_concat_ssm_conv_bias_silu_f32",
        ["w14a_cptr_t s0", "w14a_cptr_t s1", "w14a_cptr_t coef", "w14a_cf32_p bias",
         "w14a_ptr_t state_dst", "w14a_ptr_t dst",
         "u32 nr", "u32 nt", "u32 ns", "u32 apply_silu",
         "u64 s0_nb1", "u64 s0_nb2",
         "u64 s1_nb0", "u64 s1_nb2",
         "u64 c_nb1", "u64 sd_nb2",
         "u64 d_nb1", "u64 d_nb2"], r"""
    const u32 c4  = (WG_X() * 64u + LID_X()) * 4u;
    const u32 t0  = WG_Y() * 32u;
    const u32 seq = WG_Z();
    if (c4 >= nr || t0 >= nt || seq >= ns) return;
    w14a_cptr_t s0_seq = s0  + (u64)seq * s0_nb2;
    w14a_cptr_t s1_seq = s1  + (u64)seq * s1_nb2;
    w14a_ptr_t  d_seq  = dst + (u64)seq * d_nb2;
    const f32x4 cf0 = *(w14a_cf32x4_p)(coef + (u64)(c4 + 0u) * c_nb1);
    const f32x4 cf1 = *(w14a_cf32x4_p)(coef + (u64)(c4 + 1u) * c_nb1);
    const f32x4 cf2 = *(w14a_cf32x4_p)(coef + (u64)(c4 + 2u) * c_nb1);
    const f32x4 cf3 = *(w14a_cf32x4_p)(coef + (u64)(c4 + 3u) * c_nb1);
    const f32x4 k0 = {cf0[0], cf1[0], cf2[0], cf3[0]};
    const f32x4 k1 = {cf0[1], cf1[1], cf2[1], cf3[1]};
    const f32x4 k2 = {cf0[2], cf1[2], cf2[2], cf3[2]};
    const f32x4 k3 = {cf0[3], cf1[3], cf2[3], cf3[3]};
    const f32x4 bv = bias ? *(w14a_cf32x4_p)(bias + c4) : (f32x4){0,0,0,0};
    f32x4 xm3, xm2, xm1;
    if (t0 >= 3u) {
        xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 3u) * s1_nb0 + (u64)c4 * 4u);
        xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 2u) * s1_nb0 + (u64)c4 * 4u);
        xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(t0 - 1u) * s1_nb0 + (u64)c4 * 4u);
    } else {
        w14a_cf32_p r0 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 0u) * s0_nb1);
        w14a_cf32_p r1 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 1u) * s0_nb1);
        w14a_cf32_p r2 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 2u) * s0_nb1);
        w14a_cf32_p r3 = (w14a_cf32_p)(s0_seq + (u64)(c4 + 3u) * s0_nb1);
        xm3 = (f32x4){r0[0], r1[0], r2[0], r3[0]};
        xm2 = (f32x4){r0[1], r1[1], r2[1], r3[1]};
        xm1 = (f32x4){r0[2], r1[2], r2[2], r3[2]};
    }
    const u32 tend = (t0 + 32u <= nt) ? (t0 + 32u) : nt;
    for (u32 t = t0; t < tend; ++t) {
        const f32x4 xc = *(w14a_cf32x4_p)(s1_seq + (u64)t * s1_nb0 + (u64)c4 * 4u);
        f32x4 sum = xm3 * k0 + xm2 * k1 + xm1 * k2 + xc * k3 + bv;
        if (apply_silu) {
            sum = (f32x4){
                sum[0] * fast_rcpf_(1.0f + fast_expf_(-sum[0])),
                sum[1] * fast_rcpf_(1.0f + fast_expf_(-sum[1])),
                sum[2] * fast_rcpf_(1.0f + fast_expf_(-sum[2])),
                sum[3] * fast_rcpf_(1.0f + fast_expf_(-sum[3]))
            };
        }
        *(w14a_f32x4_p)(d_seq + (u64)t * d_nb1 + (u64)c4 * 4u) = sum;
        xm3 = xm2; xm2 = xm1; xm1 = xc;
    }
    if (t0 == 0u) {
        if (tend < nt) {
            xm3 = *(w14a_cf32x4_p)(s1_seq + (u64)(nt - 3u) * s1_nb0 + (u64)c4 * 4u);
            xm2 = *(w14a_cf32x4_p)(s1_seq + (u64)(nt - 2u) * s1_nb0 + (u64)c4 * 4u);
            xm1 = *(w14a_cf32x4_p)(s1_seq + (u64)(nt - 1u) * s1_nb0 + (u64)c4 * 4u);
        }
        w14a_f32_p sd = (w14a_f32_p)(state_dst + (u64)seq * sd_nb2) + (u64)c4 * 3u;
        sd[0] = xm3[0]; sd[1] = xm2[0]; sd[2] = xm1[0];
        sd[3] = xm3[1]; sd[4] = xm2[1]; sd[5] = xm1[1];
        sd[6] = xm3[2]; sd[7] = xm2[2]; sd[8] = xm1[2];
        sd[9] = xm3[3]; sd[10] = xm2[3]; sd[11] = xm1[3];
    }
""", wg64_attr))

    return out
