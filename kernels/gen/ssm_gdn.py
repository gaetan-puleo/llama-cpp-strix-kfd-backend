"""gfx1151 KFD kernel family module: ssm_gdn."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

def emit_recurrent_kernels():
    out = []

    # SSM_CONV unified: mode=0 generic, mode=1 f32_nt1, mode=2 f32_nt1_silu, mode=3 f32_tiled (32x32, nc<=16)
    out.append(emit_kernel("k_ssm_conv",
        ["const u8 * src", "const u8 * coef", "u8 * dst", "u32 type",
         "u32 nc", "u32 nr", "u32 nt", "u32 ns",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2",
         "u64 c_nb0", "u64 c_nb1",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u32 mode"], """
    __attribute__((address_space(3), aligned(16))) static float tile[32 * 49];
    if (mode == 3u) {
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 r0 = WG_X() * 32u;
        const u32 t0 = WG_Y() * 32u;
        const u32 i3 = WG_Z();
        if (r0 >= nr || t0 >= nt || i3 >= ns) return;
        const u8 * sb = src + (u64) i3 * s_nb2;
        u8 * db = dst + (u64) i3 * d_nb2;
        const u32 t_limit = nt + nc - 1u;
        const u32 halo = nc - 1u;
        for (u32 p = 0u; p < 4u; ++p) {
            u32 rl = wid + p * 8u;
            u32 rr = r0 + rl;
            if (rr < nr) {
                const float * sp = (const float *) (sb + (u64) rr * s_nb1);
                if (t0 + lane < t_limit) tile[rl * 49u + lane] = sp[t0 + lane];
                if (lane < halo && t0 + 32u + lane < t_limit) {
                    tile[rl * 49u + 32u + lane] = sp[t0 + 32u + lane];
                }
            }
        }
        BARRIER();
        const u32 rr = r0 + lane;
        if (rr < nr) {
            const float * cp = (const float *) (coef + (u64) rr * c_nb1);
            if (nc == 4u) {
                float c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
                for (u32 p = 0u; p < 4u; ++p) {
                    u32 tl = wid + p * 8u;
                    u32 tt = t0 + tl;
                    if (tt < nt) {
                        const u32 base = lane * 49u + tl;
                        float s = tile[base + 0u] * c0 + tile[base + 1u] * c1
                                + tile[base + 2u] * c2 + tile[base + 3u] * c3;
                        ((float *) (db + (u64) tt * d_nb1))[rr] = s;
                    }
                }
            } else {
                float creg[16];
                for (u32 k = 0u; k < nc; ++k) creg[k] = cp[k];
                for (u32 p = 0u; p < 4u; ++p) {
                    u32 tl = wid + p * 8u;
                    u32 tt = t0 + tl;
                    if (tt < nt) {
                        const u32 base = lane * 49u + tl;
                        float s = 0.0f;
                        for (u32 k = 0u; k < nc; ++k) s += tile[base + k] * creg[k];
                        ((float *) (db + (u64) tt * d_nb1))[rr] = s;
                    }
                }
            }
        }
        return;
    }
    if (mode >= 1u) {
        u32 i0 = WG_X() * 256u + LID_X();
        u32 i3 = WG_Y();
        if (i0 >= nr || i3 >= ns) return;
        const float * sp = (const float *) (src + (u64) i0 * s_nb1 + (u64) i3 * s_nb2);
        const float * cp = (const float *) (coef + (u64) i0 * c_nb1);
        float sum = 0.0f;
        if (nc == 4u) {
            if ((((u64)sp | (u64)cp) & 15u) == 0u) {
                f32x4 sv = *(const f32x4 *)sp;
                f32x4 cv = *(const f32x4 *)cp;
                sum = sv[0]*cv[0] + sv[1]*cv[1] + sv[2]*cv[2] + sv[3]*cv[3];
            } else {
                sum = sp[0] * cp[0] + sp[1] * cp[1] + sp[2] * cp[2] + sp[3] * cp[3];
            }
        } else {
            for (u32 k = 0u; k < nc; ++k) sum += sp[k] * cp[k];
        }
        if (mode == 2u) {
            sum = sum * fast_rcpf_(1.0f + fast_expf_(-sum));
        }
        ((float *) (dst + (u64) i3 * d_nb2))[i0] = sum;
        return;
    }
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) nr * nt * ns;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % nr); t /= nr;
    u32 i2 = (u32) (t % nt); t /= nt;
    u32 i3 = (u32) t;
    float sum = 0.0f;
    for (u32 k = 0u; k < nc; ++k) {
        float sv = load_float_type(src, (u64) (i2 + k) * s_nb0 + (u64) i0 * s_nb1 + (u64) i3 * s_nb2, type);
        float cv = *(const float *) (coef + (u64) k * c_nb0 + (u64) i0 * c_nb1);
        sum += sv * cv;
    }
    u64 doff = (u64) i0 * d_nb0 + (u64) i2 * d_nb1 + (u64) i3 * d_nb2;
    store_float_type(dst, doff, type, sum);
"""))

    # SSM_SCAN F32 unified: is_dec_wide=0 generic (32T), is_dec_wide=1 wide decode (128T)
    out.append(emit_kernel("k_ssm_scan_f32",
        ["const u8 * s_in", "const u8 * x", "const u8 * dt", "const u8 * A",
         "const u8 * B", "const u8 * C", "const u8 * ids", "u8 * dst", "u8 * state_dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns", "u32 K", "u32 a_ne0",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3", "u32 kfd_slc", "u32 is_dec_wide"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    if (is_dec_wide) {
        typedef int ssm_w_i32x4 __attribute__((ext_vector_type(4)));
        const u32 i1  = WG_X();
        const u32 h   = WG_Y();
        const u32 seq = WG_Z();
        if (i1 >= nr || h >= nh || seq >= ns) return;
        const u32 tid  = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid  = tid >> 5;
        const i32 slot_in = ((const i32 *)ids)[seq];
        const bool has_in = (slot_in >= 0);
        const u64 row_off = (u64)i1 * nc * 4u;
        const u8 * sp_in_b  = has_in ? (s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + row_off) : s_in;
        u8       * st_base  = state_dst ? state_dst : (dst + s_off);
        u8       * sp_out_b = st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + row_off;
        const float * sp_in  = (const float *)sp_in_b;
        float       * sp_out = (float *)sp_out_b;
        const u32 g  = h / (nh / ng);
        const u32 ii = i1 + h * nr;
        const float * Ap = (const float *)A;
        const float ah_scalar = (a_ne0 == 1u) ? Ap[h] : 0.0f;
        const bool align16_ok = (((u64)sp_in_b | (u64)sp_out_b | (u64)B | (u64)C | b_nb2 | b_nb3 | c_nb2 | c_nb3) & 15u) == 0u
                                && ((nc & 3u) == 0u);
        #pragma clang loop unroll(disable)
        for (u32 c_blk = 0u; c_blk < nc; c_blk += 512u) {
            const bool vec_ok = align16_ok && (c_blk + 512u <= nc) && (a_ne0 == 1u);
            if (vec_ok) {
                const u32 c4 = c_blk + tid * 4u;
                f32x4 st = {0.0f, 0.0f, 0.0f, 0.0f};
                if (has_in) {
                    if (kfd_slc) {
                        __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)(sp_in_b + (u64)c_blk * 4u), (short)0, 2048, 0x31004000u);
                        union { ssm_w_i32x4 iv; f32x4 fv; } u0;
                        u0.iv = __builtin_amdgcn_raw_buffer_load_b128(rs, (int)(tid * 16u), 0, 4);
                        st = u0.fv;
                    } else {
                        st = *(const f32x4 *)(sp_in_b + (u64)c4 * 4u);
                    }
                }
                const u64 b_g = (u64)g * nc * 4u + (u64)c4 * 4u;
                for (u32 i2 = 0u; i2 < nt; ++i2) {
                    const float xv    = *(const float *)(x  + (u64)i2 * x_nb2  + (u64)seq * x_nb3  + (u64)ii * 4u);
                    const float dt_raw = *(const float *)(dt + (u64)i2 * dt_nb1 + (u64)seq * dt_nb2 + (u64)h * 4u);
                    const float dt_sp = (dt_raw > 20.0f) ? dt_raw : log1pf_(fast_expf_(dt_raw));
                    const float x_dt  = xv * dt_sp;
                    const float dA    = fast_expf_(dt_sp * ah_scalar);
                    const f32x4 bv = *(const f32x4 *)(B + (u64)i2 * b_nb2 + (u64)seq * b_nb3 + b_g);
                    const f32x4 cv = *(const f32x4 *)(C + (u64)i2 * c_nb2 + (u64)seq * c_nb3 + b_g);
                    st = st * dA + bv * x_dt;
                    const float wsum = ssm_warp_sum_dpp_(st[0]*cv[0] + st[1]*cv[1] + st[2]*cv[2] + st[3]*cv[3]);
                    if (lane == 0u) lds_red[wid] = wsum;
                    BARRIER();
                    if (tid == 0u) {
                        const float y_part = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
                        const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                        float * yp = (float *)(dst + yoff);
                        if (c_blk == 0u) *yp = y_part;
                        else             *yp += y_part;
                    }
                    BARRIER();
                }
                if (kfd_slc) {
                    __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)(sp_out_b + (u64)c_blk * 4u), (short)0, 2048, 0x31004000u);
                    ssm_gdn_st_dlc_f32x4_(rs_o, tid * 16u, st);
                } else {
                    *(f32x4 *)(sp_out_b + (u64)c4 * 4u) = st;
                }
            } else {
                const u32 c0 = c_blk + tid;
                float st0 = (has_in && c0 +   0u < nc) ? sp_in[c0 +   0u] : 0.0f;
                float st1 = (has_in && c0 + 128u < nc) ? sp_in[c0 + 128u] : 0.0f;
                float st2 = (has_in && c0 + 256u < nc) ? sp_in[c0 + 256u] : 0.0f;
                float st3 = (has_in && c0 + 384u < nc) ? sp_in[c0 + 384u] : 0.0f;
                float a0 = ah_scalar, a1 = ah_scalar, a2 = ah_scalar, a3 = ah_scalar;
                if (a_ne0 != 1u) {
                    const float * ahp = Ap + (u64)h * nc;
                    a0 = (c0 +   0u < nc) ? ahp[c0 +   0u] : 0.0f;
                    a1 = (c0 + 128u < nc) ? ahp[c0 + 128u] : 0.0f;
                    a2 = (c0 + 256u < nc) ? ahp[c0 + 256u] : 0.0f;
                    a3 = (c0 + 384u < nc) ? ahp[c0 + 384u] : 0.0f;
                }
                for (u32 i2 = 0u; i2 < nt; ++i2) {
                    const float xv    = *(const float *)(x  + (u64)i2 * x_nb2  + (u64)seq * x_nb3  + (u64)ii * 4u);
                    const float dt_raw = *(const float *)(dt + (u64)i2 * dt_nb1 + (u64)seq * dt_nb2 + (u64)h * 4u);
                    const float dt_sp = (dt_raw > 20.0f) ? dt_raw : log1pf_(fast_expf_(dt_raw));
                    const float x_dt  = xv * dt_sp;
                    const float * Bp = (const float *)(B + (u64)i2 * b_nb2 + (u64)seq * b_nb3) + (u64)g * nc;
                    const float * Cp = (const float *)(C + (u64)i2 * c_nb2 + (u64)seq * c_nb3) + (u64)g * nc;
                    float psum = 0.0f;
                    if (a_ne0 == 1u) {
                        const float dA = fast_expf_(dt_sp * ah_scalar);
                        if (c0 +   0u < nc) { st0 = st0 * dA + Bp[c0 +   0u] * x_dt; psum += st0 * Cp[c0 +   0u]; }
                        if (c0 + 128u < nc) { st1 = st1 * dA + Bp[c0 + 128u] * x_dt; psum += st1 * Cp[c0 + 128u]; }
                        if (c0 + 256u < nc) { st2 = st2 * dA + Bp[c0 + 256u] * x_dt; psum += st2 * Cp[c0 + 256u]; }
                        if (c0 + 384u < nc) { st3 = st3 * dA + Bp[c0 + 384u] * x_dt; psum += st3 * Cp[c0 + 384u]; }
                    } else {
                        if (c0 +   0u < nc) { st0 = st0 * fast_expf_(dt_sp * a0) + Bp[c0 +   0u] * x_dt; psum += st0 * Cp[c0 +   0u]; }
                        if (c0 + 128u < nc) { st1 = st1 * fast_expf_(dt_sp * a1) + Bp[c0 + 128u] * x_dt; psum += st1 * Cp[c0 + 128u]; }
                        if (c0 + 256u < nc) { st2 = st2 * fast_expf_(dt_sp * a2) + Bp[c0 + 256u] * x_dt; psum += st2 * Cp[c0 + 256u]; }
                        if (c0 + 384u < nc) { st3 = st3 * fast_expf_(dt_sp * a3) + Bp[c0 + 384u] * x_dt; psum += st3 * Cp[c0 + 384u]; }
                    }
                    const float wsum = ssm_warp_sum_dpp_(psum);
                    if (lane == 0u) lds_red[wid] = wsum;
                    BARRIER();
                    if (tid == 0u) {
                        const float y_part = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
                        const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                        float * yp = (float *)(dst + yoff);
                        if (c_blk == 0u) *yp = y_part;
                        else             *yp += y_part;
                    }
                    BARRIER();
                }
                if (c0 +   0u < nc) sp_out[c0 +   0u] = st0;
                if (c0 + 128u < nc) sp_out[c0 + 128u] = st1;
                if (c0 + 256u < nc) sp_out[c0 + 256u] = st2;
                if (c0 + 384u < nc) sp_out[c0 + 384u] = st3;
            }
        }
        return;
    }
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % nh;
    u32 seq = wg / nh;
    if (seq >= ns) return;
    const i32* idsp = (const i32*) ids;
    i32 slot_in = idsp[seq];
    const bool has_in = (slot_in >= 0);
    u64 head_nb2 = s_nb2;
    u64 slot_bytes = s_nb3;
    u64 in_base = has_in ? ((u64) (u32) slot_in * slot_bytes + (u64) h * head_nb2) : 0u;
    u64 out_final = s_off + (u64) seq * slot_bytes + (u64) h * head_nb2;
    u64 state_elems = (u64) nc * nr;
    u32 g_rep = nh / ng;
    u32 g = h / g_rep;
    for (u32 i1 = lane; i1 < nr; i1 += 32u) {
        for (u32 i0 = 0; i0 < nc; ++i0) {
            u64 eoff = ((u64) i1 * nc + i0) * 4u;
            *(float *) (dst + out_final + eoff) = has_in ? *(const float *) (s_in + in_base + eoff) : 0.0f;
        }
    }
    const float* Ap = (const float*) A;
    for (u32 i2 = 0; i2 < nt; ++i2) {
        const u8* xp = x + (u64) i2 * x_nb2 + (u64) seq * x_nb3;
        const u8* dtp = dt + (u64) i2 * dt_nb1 + (u64) seq * dt_nb2;
        const u8* Bp = B + (u64) i2 * b_nb2 + (u64) seq * b_nb3;
        const u8* Cp = C + (u64) i2 * c_nb2 + (u64) seq * c_nb3;
        float dt_raw = *(const float*) (dtp + (u64) h * 4u);
        float dt_sp = (dt_raw > 20.0f) ? dt_raw : log1pf_(expf(dt_raw));
        u64 y_token_base = ((u64) seq * nt + i2) * (u64) nh * nr * 4u;
        for (u32 i1 = lane; i1 < nr; i1 += 32u) {
            u32 ii = i1 + h * nr;
            float xv = *(const float*) (xp + (u64) ii * 4u);
            float x_dt = xv * dt_sp;
            float sumf = 0.0f;
            u64 row_base = ((u64) i1 * nc) * 4u;
            if (a_ne0 == 1u) {
                float dA = expf(dt_sp * Ap[h]);
                for (u32 i0 = 0; i0 < nc; ++i0) {
                    u64 eoff = out_final + row_base + (u64) i0 * 4u;
                    float prev = *(const float*) (dst + eoff);
                    float bv = *(const float*) (Bp + (u64) (g * nc + i0) * 4u);
                    float cv = *(const float*) (Cp + (u64) (g * nc + i0) * 4u);
                    float state = prev * dA + bv * x_dt;
                    sumf += state * cv;
                    *(float*) (dst + eoff) = state;
                }
            } else {
                for (u32 i0 = 0; i0 < nc; ++i0) {
                    u64 eoff = out_final + row_base + (u64) i0 * 4u;
                    float prev = *(const float*) (dst + eoff);
                    float bv = *(const float*) (Bp + (u64) (g * nc + i0) * 4u);
                    float cv = *(const float*) (Cp + (u64) (g * nc + i0) * 4u);
                    float dA = expf(dt_sp * Ap[(u64) h * nc + i0]);
                    float state = prev * dA + bv * x_dt;
                    sumf += state * cv;
                    *(float*) (dst + eoff) = state;
                }
            }
            u64 yoff = y_token_base + ((u64) h * nr + i1) * 4u;
            *(float*) (dst + yoff) = sumf;
        }
        if (K > 1u) {
            u32 slot = nt - 1u - i2;
            if (slot > 0u && slot < K) {
                u64 snap_base = s_off + ((u64) slot * ns + seq) * slot_bytes + (u64) h * head_nb2;
                for (u32 i1 = lane; i1 < nr; i1 += 32u) {
                    u64 row_base = ((u64) i1 * nc) * 4u;
                    for (u32 i0 = 0; i0 < nc; ++i0) {
                        u64 eoff = row_base + (u64) i0 * 4u;
                        *(float *) (dst + snap_base + eoff) = *(const float *) (dst + out_final + eoff);
                    }
                }
            }
        }
    }
    (void) state_elems;
"""))

    # Unified RWKV_WKV6 F32: mode=0 generic, 1=fast64_lds, 2=fast64, 3=fast128
    def _wkv6_fast_body(S_val):
        C_val = S_val // 32
        return f"""
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 wg = WG_X();
        const u32 j_tiles = {S_val // 16}u;
        const u32 j_tile = wg % j_tiles;
        const u32 h = (wg / j_tiles) % H;
        const u32 seq = wg / (j_tiles * H);
        if (seq >= ns) return;
        const u32 jbase = j_tile * 16u + wid * 4u;
        const u64 C = (u64) {S_val}u * H;
        const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
        const float * sin_p = state_in + state_head;
        float * scur_p = dst + C * T + state_head;
        const float * tf_h = tf + (u64) h * {S_val}u;
        float s0[{C_val}], s1[{C_val}], s2[{C_val}], s3[{C_val}], tf_r[{C_val}];
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 i = lane + c * 32u;
            tf_r[c] = tf_h[i];
            s0[c] = sin_p[(u64)i * {S_val}u + jbase + 0u];
            s1[c] = sin_p[(u64)i * {S_val}u + jbase + 1u];
            s2[c] = sin_p[(u64)i * {S_val}u + jbase + 2u];
            s3[c] = sin_p[(u64)i * {S_val}u + jbase + 3u];
        }}
        const u64 t0 = (u64) seq * tseq;
        for (u32 tl = 0u; tl < tseq; ++tl) {{
            const u64 off = (t0 + tl) * C + (u64) h * {S_val}u;
            const float v0 = v[off + jbase + 0u], v1 = v[off + jbase + 1u];
            const float v2 = v[off + jbase + 2u], v3 = v[off + jbase + 3u];
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < {C_val}u; ++c) {{
                u32 i = lane + c * 32u;
                float ki = k[off + i], ri = r[off + i], tdi = td[off + i], tfi = tf_r[c];
                float kv0 = v0 * ki, kv1 = v1 * ki, kv2 = v2 * ki, kv3 = v3 * ki;
                p0 += (kv0 * tfi + s0[c]) * ri; s0[c] = s0[c] * tdi + kv0;
                p1 += (kv1 * tfi + s1[c]) * ri; s1[c] = s1[c] * tdi + kv1;
                p2 += (kv2 * tfi + s2[c]) * ri; s2[c] = s2[c] * tdi + kv2;
                p3 += (kv3 * tfi + s3[c]) * ri; s3[c] = s3[c] * tdi + kv3;
            }}
            float y0, y1, y2, y3;
            ssm_warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0, p1, p2, p3);
            if (lane == 0u) {{
                dst[off + jbase + 0u] = y0; dst[off + jbase + 1u] = y1;
                dst[off + jbase + 2u] = y2; dst[off + jbase + 3u] = y3;
            }}
        }}
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 i = lane + c * 32u;
            scur_p[(u64)i * {S_val}u + jbase + 0u] = s0[c];
            scur_p[(u64)i * {S_val}u + jbase + 1u] = s1[c];
            scur_p[(u64)i * {S_val}u + jbase + 2u] = s2[c];
            scur_p[(u64)i * {S_val}u + jbase + 3u] = s3[c];
        }}
        return;
"""

    # Unified Recurrent F32 (op=0: RWKV_WKV6, op=1: GLA, op=2: RWKV_WKV7; mode=0..3)
    # op=0 (wkv6): p0=k, p1=v, p2=r, p3=tf, p4=td, p5=null
    # op=1 (gla):  p0=k, p1=v, p2=q, p3=g,  p4=null, p5=null, scale=scale
    # op=2 (wkv7): p0=r, p1=w, p2=k, p3=v,  p4=a, p5=b
    wkv6_body = r"""
        const float * k = p0;
        const float * v = p1;
        const float * r = p2;
        const float * tf = p3;
        const float * td = p4;
        __attribute__((address_space(3))) float * lds_k  = lds_rec + 0u;
        __attribute__((address_space(3))) float * lds_r  = lds_rec + 2048u;
        __attribute__((address_space(3))) float * lds_td = lds_rec + 4096u;
        __attribute__((address_space(3))) float * lds_y  = lds_rec + 6144u;
        if (mode == 1u) {
            const u32 tid  = LID_X();
            const u32 lane = tid & 31u;
            const u32 wid  = tid >> 5;
            const u32 wg   = WG_X();
            const u32 jwg  = wg & 1u;
            const u32 hs   = wg >> 1;
            const u32 h    = hs % H;
            const u32 seq  = hs / H;
            if (seq >= ns) return;
            const u32 jbase_wg = jwg * 32u;
            const u32 jbase = jbase_wg + wid * 8u;
            const u64 C = (u64)64u * H;
            const u64 state_head = (u64)seq * 64u * C + (u64)h * 4096u;
            const float * sin_p = state_in + state_head;
            const float * tf_h  = tf + (u64)h * 64u;
            const float tfa = tf_h[lane], tfb = tf_h[lane + 32u];
            const float * r_a = sin_p + (u64)lane * 64u + jbase;
            const float * r_b = sin_p + (u64)(lane + 32u) * 64u + jbase;
            f32x4 sa0 = *(const f32x4 *)r_a, sa1 = *(const f32x4 *)(r_a + 4u);
            f32x4 sb0 = *(const f32x4 *)r_b, sb1 = *(const f32x4 *)(r_b + 4u);
            const u64 t0_seq = (u64)seq * tseq;
            const u32 ld_t0 = tid >> 4;
            const u32 ld_c  = (tid & 15u) * 4u;
            for (u32 tl0 = 0u; tl0 < tseq; tl0 += 32u) {
                const u32 clen = (tl0 + 32u <= tseq) ? 32u : (tseq - tl0);
                #pragma unroll
                for (u32 p = 0u; p < 4u; ++p) {
                    u32 bt = ld_t0 + p * 8u;
                    if (bt < clen) {
                        const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ld_c;
                        *(__attribute__((address_space(3))) f32x4 *)(lds_k  + bt * 64u + ld_c) = *(const f32x4 *)(k  + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_r  + bt * 64u + ld_c) = *(const f32x4 *)(r  + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_td + bt * 64u + ld_c) = *(const f32x4 *)(td + off);
                    }
                }
                BARRIER();
                for (u32 bt = 0u; bt < clen; ++bt) {
                    const u64 voff = (t0_seq + tl0 + bt) * C + (u64)h * 64u + jbase;
                    const f32x4 v0 = *(const f32x4 *)(v + voff);
                    const f32x4 v1 = *(const f32x4 *)(v + voff + 4u);
                    const float ka = lds_k[bt * 64u + lane],       kb = lds_k[bt * 64u + lane + 32u];
                    const float ra = lds_r[bt * 64u + lane],       rb = lds_r[bt * 64u + lane + 32u];
                    const float da = lds_td[bt * 64u + lane],      db = lds_td[bt * 64u + lane + 32u];
                    const f32x4 kva0 = v0 * ka, kva1 = v1 * ka;
                    const f32x4 kvb0 = v0 * kb, kvb1 = v1 * kb;
                    const f32x4 p0 = (kva0 * tfa + sa0) * ra + (kvb0 * tfb + sb0) * rb;
                    const f32x4 p1 = (kva1 * tfa + sa1) * ra + (kvb1 * tfb + sb1) * rb;
                    sa0 = sa0 * da + kva0; sa1 = sa1 * da + kva1;
                    sb0 = sb0 * db + kvb0; sb1 = sb1 * db + kvb1;
                    float y0, y1, y2, y3, y4, y5, y6, y7;
                    ssm_warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0[0], p0[1], p0[2], p0[3]);
                    ssm_warp_sum4_dpp_(&y4, &y5, &y6, &y7, p1[0], p1[1], p1[2], p1[3]);
                    if (lane == 0u) {
                        *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u)      = (f32x4){y0, y1, y2, y3};
                        *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u + 4u) = (f32x4){y4, y5, y6, y7};
                    }
                }
                BARRIER();
                {
                    u32 ft0 = tid >> 3;
                    u32 fc  = (tid & 7u) * 4u;
                    #pragma unroll
                    for (u32 p = 0u; p < 2u; ++p) {
                        u32 bt = ft0 + p * 16u;
                        if (bt < clen) {
                            const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + jbase_wg + fc;
                            *(f32x4 *)(dst + off) = *(const __attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + fc);
                        }
                    }
                }
                BARRIER();
            }
            float * scur_p = dst + C * T + state_head;
            *(f32x4 *)(scur_p + (u64)lane * 64u + jbase)              = sa0;
            *(f32x4 *)(scur_p + (u64)lane * 64u + jbase + 4u)         = sa1;
            *(f32x4 *)(scur_p + (u64)(lane + 32u) * 64u + jbase)      = sb0;
            *(f32x4 *)(scur_p + (u64)(lane + 32u) * 64u + jbase + 4u) = sb1;
            return;
        }
        if (mode == 2u) {""" + _wkv6_fast_body(64) + """        }
        if (mode == 3u) {""" + _wkv6_fast_body(128) + """        }
        u32 lane = LID_X();
        u32 wg = WG_X();
        u32 h = wg % H;
        u32 seq = wg / H;
        if (seq >= ns) return;
        u64 C = (u64) S * H;
        u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;
        float * state_cur = dst + C * T + state_head;
        u64 t0 = (u64) seq * tseq;
        for (u32 j = lane; j < S; j += 32u) {
            for (u32 tl = 0; tl < tseq; ++tl) {
                u64 t = t0 + tl;
                const float * kp = k + t * C + (u64) h * S;
                const float * vp = v + t * C + (u64) h * S;
                const float * rp = r + t * C + (u64) h * S;
                const float * tdp = td + t * C + (u64) h * S;
                float * yp = dst + t * C + (u64) h * S;
                float yacc = 0.0f;
                float vj = vp[j];
                for (u32 i = 0; i < S; ++i) {
                    float ki = kp[i];
                    float ri = rp[i];
                    float decay = tdp[i];
                    float fan = tf[(u64) h * S + i];
                    u64 sidx = (u64) i * S + j;
                    float prev = (tl == 0u) ? state_in[state_head + sidx] : state_cur[sidx];
                    float kv = vj * ki;
                    float temp = kv * fan + prev;
                    yacc += temp * ri;
                    state_cur[sidx] = prev * decay + kv;
                }
                yp[j] = yacc;
            }
        }
        return;
"""

    def _gla_fast_body(S_val):
        R_val = S_val // 4
        return f"""
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 wg = WG_X();
        const u32 j_tiles = {S_val // 32}u;
        const u32 j_tile = wg % j_tiles;
        const u32 h = (wg / j_tiles) % H;
        const u32 seq = wg / (j_tiles * H);
        if (seq >= ns) return;
        const u32 j = j_tile * 32u + lane;
        const u32 i_base = wid * {R_val}u;
        const u64 C = (u64) {S_val}u * H;
        const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
        const float * sin_p = state_in + state_head;
        float * scur_p = dst + C * T + state_head;
        float st[{R_val}];
        #pragma unroll
        for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
            st[ri] = sin_p[(u64)(i_base + ri) * {S_val}u + j];
        }}
        const u64 t0 = (u64) seq * tseq;
        for (u32 tl = 0u; tl < tseq; ++tl) {{
            const u64 off = (t0 + tl) * C + (u64) h * {S_val}u;
            const float * kp = k + off + i_base;
            const float * qp = q + off + i_base;
            const float * gp = g + off + i_base;
            const float vj = v[off + j];
            float yacc = 0.0f;
            #pragma unroll 4
            for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
                float ns_ = st[ri] * gp[ri] + vj * kp[ri];
                st[ri] = ns_;
                yacc += ns_ * qp[ri];
            }}
            lds_y[wid * 32u + lane] = yacc * scale;
            BARRIER();
            if (wid == 0u) {{
                dst[off + j] = lds_y[lane] + lds_y[32u + lane] + lds_y[64u + lane] + lds_y[96u + lane];
            }}
            BARRIER();
        }}
        #pragma unroll
        for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
            scur_p[(u64)(i_base + ri) * {S_val}u + j] = st[ri];
        }}
        return;
"""

    gla_body = r"""
        const float * k = p0;
        const float * v = p1;
        const float * q = p2;
        const float * g = p3;
        __attribute__((address_space(3))) float * lds_y = lds_rec;
        if (mode == 3u) {
            const u32 lane = LID_X() & 31u;
            const u32 wid = LID_X() >> 5;
            const u32 wg = WG_X();
            const u32 jwg = wg & 7u;
            const u32 hs = wg >> 3;
            const u32 h = hs % H;
            const u32 seq = hs / H;
            if (seq >= ns) return;
            const u32 jbase = (jwg * 4u + wid) * 4u;
            const u32 c4 = lane * 4u;
            const u64 out_elems = (u64)128u * H * T;
            const float * s0_in = state_in + ((u64)seq * H + h) * 16384u;
            float * s0_out = dst + out_elems + ((u64)seq * H + h) * 16384u;
            f32x4 r0 = *(const f32x4 *)(s0_in + (u64)(c4 + 0u) * 128u + jbase);
            f32x4 r1 = *(const f32x4 *)(s0_in + (u64)(c4 + 1u) * 128u + jbase);
            f32x4 r2 = *(const f32x4 *)(s0_in + (u64)(c4 + 2u) * 128u + jbase);
            f32x4 r3 = *(const f32x4 *)(s0_in + (u64)(c4 + 3u) * 128u + jbase);
            f32x4 s0 = {r0[0], r1[0], r2[0], r3[0]};
            f32x4 s1 = {r0[1], r1[1], r2[1], r3[1]};
            f32x4 s2 = {r0[2], r1[2], r2[2], r3[2]};
            f32x4 s3 = {r0[3], r1[3], r2[3], r3[3]};
            const u32 t0 = seq * tseq;
            for (u32 dt = 0u; dt < tseq; ++dt) {
                const u64 base = ((u64)(t0 + dt) * H + h) * 128u;
                const f32x4 kv = *(const f32x4 *)(k + base + c4);
                const f32x4 qv = *(const f32x4 *)(q + base + c4);
                const f32x4 gv = *(const f32x4 *)(g + base + c4);
                const f32x4 vv = *(const f32x4 *)(v + base + jbase);
                s0 = s0 * gv + kv * vv[0];
                s1 = s1 * gv + kv * vv[1];
                s2 = s2 * gv + kv * vv[2];
                s3 = s3 * gv + kv * vv[3];
                float p0_ = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
                float p1_ = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
                float p2_ = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
                float p3_ = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
                float y0, y1, y2, y3;
                ssm_warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0_, p1_, p2_, p3_);
                if (lane == 0u) {
                    *(f32x4 *)(dst + base + jbase) = (f32x4){y0 * scale, y1 * scale, y2 * scale, y3 * scale};
                }
            }
            *(f32x4 *)(s0_out + (u64)(c4 + 0u) * 128u + jbase) = (f32x4){s0[0], s1[0], s2[0], s3[0]};
            *(f32x4 *)(s0_out + (u64)(c4 + 1u) * 128u + jbase) = (f32x4){s0[1], s1[1], s2[1], s3[1]};
            *(f32x4 *)(s0_out + (u64)(c4 + 2u) * 128u + jbase) = (f32x4){s0[2], s1[2], s2[2], s3[2]};
            *(f32x4 *)(s0_out + (u64)(c4 + 3u) * 128u + jbase) = (f32x4){s0[3], s1[3], s2[3], s3[3]};
            return;
        }
        if (mode == 1u) {""" + _gla_fast_body(64) + """        }
        if (mode == 2u) {""" + _gla_fast_body(128) + """        }
        u32 lane = LID_X();
        u32 wg = WG_X();
        u32 h = wg % H;
        u32 seq = wg / H;
        if (seq >= ns) return;
        u64 C = (u64) S * H;
        u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;
        float * state_cur = dst + C * T + state_head;
        u64 t0 = (u64) seq * tseq;
        for (u32 j = lane; j < S; j += 32u) {
            for (u32 tl = 0; tl < tseq; ++tl) {
                u64 t = t0 + tl;
                const float * kp = k + t * C + (u64) h * S;
                const float * vp = v + t * C + (u64) h * S;
                const float * qp = q + t * C + (u64) h * S;
                const float * gp = g + t * C + (u64) h * S;
                float * yp = dst + t * C + (u64) h * S;
                float yacc = 0.0f;
                float vj = vp[j];
                for (u32 i = 0; i < S; ++i) {
                    float kv = vj * kp[i];
                    float qv = qp[i] * scale;
                    float gv = gp[i];
                    u64 sidx = (u64) i * S + j;
                    float prev = (tl == 0u) ? state_in[state_head + sidx] : state_cur[sidx];
                    float temp = prev * gv + kv;
                    yacc += temp * qv;
                    state_cur[sidx] = temp;
                }
                yp[j] = yacc;
            }
        }
        return;
"""

    def _wkv7_fast_body(S_val):
        C_val = S_val // 32
        return f"""
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 wg = WG_X();
        const u32 r_tiles = {S_val // 16}u;
        const u32 r_tile = wg % r_tiles;
        const u32 h = (wg / r_tiles) % H;
        const u32 seq = wg / (r_tiles * H);
        if (seq >= ns) return;
        const u32 ibase = r_tile * 16u + wid * 4u;
        const u64 C = (u64) {S_val}u * H;
        const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
        const float * sin_p = state_in + state_head;
        float * scur_p = dst + C * T + state_head;
        float s0[{C_val}], s1[{C_val}], s2[{C_val}], s3[{C_val}];
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 j = lane + c * 32u;
            s0[c] = sin_p[(u64)(ibase + 0u) * {S_val}u + j];
            s1[c] = sin_p[(u64)(ibase + 1u) * {S_val}u + j];
            s2[c] = sin_p[(u64)(ibase + 2u) * {S_val}u + j];
            s3[c] = sin_p[(u64)(ibase + 3u) * {S_val}u + j];
        }}
        const u64 t0 = (u64) seq * tseq;
        for (u32 tl = 0u; tl < tseq; ++tl) {{
            const u64 base = (t0 + tl) * C + (u64) h * {S_val}u;
            const float v0 = v[base + ibase + 0u], v1 = v[base + ibase + 1u];
            const float v2 = v[base + ibase + 2u], v3 = v[base + ibase + 3u];
            float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < {C_val}u; ++c) {{
                float aj = a[base + lane + c * 32u];
                pa0 += aj * s0[c]; pa1 += aj * s1[c]; pa2 += aj * s2[c]; pa3 += aj * s3[c];
            }}
            float sa0, sa1, sa2, sa3;
            ssm_warp_sum4_dpp_(&sa0, &sa1, &sa2, &sa3, pa0, pa1, pa2, pa3);
            float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f, pr3 = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < {C_val}u; ++c) {{
                u32 j = lane + c * 32u;
                float wj = w[base + j], kj = k[base + j], bj = b[base + j], rj = r[base + j];
                s0[c] = s0[c] * wj + v0 * kj + sa0 * bj; pr0 += s0[c] * rj;
                s1[c] = s1[c] * wj + v1 * kj + sa1 * bj; pr1 += s1[c] * rj;
                s2[c] = s2[c] * wj + v2 * kj + sa2 * bj; pr2 += s2[c] * rj;
                s3[c] = s3[c] * wj + v3 * kj + sa3 * bj; pr3 += s3[c] * rj;
            }}
            float y0, y1, y2, y3;
            ssm_warp_sum4_dpp_(&y0, &y1, &y2, &y3, pr0, pr1, pr2, pr3);
            if (lane == 0u) {{
                dst[base + ibase + 0u] = y0; dst[base + ibase + 1u] = y1;
                dst[base + ibase + 2u] = y2; dst[base + ibase + 3u] = y3;
            }}
        }}
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 j = lane + c * 32u;
            scur_p[(u64)(ibase + 0u) * {S_val}u + j] = s0[c];
            scur_p[(u64)(ibase + 1u) * {S_val}u + j] = s1[c];
            scur_p[(u64)(ibase + 2u) * {S_val}u + j] = s2[c];
            scur_p[(u64)(ibase + 3u) * {S_val}u + j] = s3[c];
        }}
        return;
"""

    wkv7_body = r"""
        const float * r = p0;
        const float * w = p1;
        const float * k = p2;
        const float * v = p3;
        const float * a = p4;
        const float * b = p5;
        __attribute__((address_space(3))) float * lds_a = lds_rec + 0u;
        __attribute__((address_space(3))) float * lds_w = lds_rec + 1024u;
        __attribute__((address_space(3))) float * lds_k = lds_rec + 2048u;
        __attribute__((address_space(3))) float * lds_b = lds_rec + 3072u;
        __attribute__((address_space(3))) float * lds_r = lds_rec + 4096u;
        __attribute__((address_space(3))) float * lds_y = lds_rec + 5120u;
        if (mode == 1u) {
            const u32 tid  = LID_X();
            const u32 lane = tid & 31u;
            const u32 wid  = tid >> 5;
            const u32 wg   = WG_X();
            const u32 iwg  = wg & 1u;
            const u32 hs   = wg >> 1;
            const u32 h    = hs % H;
            const u32 seq  = hs / H;
            if (seq >= ns) return;
            const u32 ibase_wg = iwg * 32u;
            const u32 ibase = ibase_wg + wid * 8u;
            const u64 C = (u64)64u * H;
            const u64 state_head = (u64)seq * 64u * C + (u64)h * 4096u;
            const float * sin_p = state_in + state_head;
            const u32 j2 = lane * 2u;
            float s0a = sin_p[(ibase+0u)*64u+j2], s0b = sin_p[(ibase+0u)*64u+j2+1u];
            float s1a = sin_p[(ibase+1u)*64u+j2], s1b = sin_p[(ibase+1u)*64u+j2+1u];
            float s2a = sin_p[(ibase+2u)*64u+j2], s2b = sin_p[(ibase+2u)*64u+j2+1u];
            float s3a = sin_p[(ibase+3u)*64u+j2], s3b = sin_p[(ibase+3u)*64u+j2+1u];
            float s4a = sin_p[(ibase+4u)*64u+j2], s4b = sin_p[(ibase+4u)*64u+j2+1u];
            float s5a = sin_p[(ibase+5u)*64u+j2], s5b = sin_p[(ibase+5u)*64u+j2+1u];
            float s6a = sin_p[(ibase+6u)*64u+j2], s6b = sin_p[(ibase+6u)*64u+j2+1u];
            float s7a = sin_p[(ibase+7u)*64u+j2], s7b = sin_p[(ibase+7u)*64u+j2+1u];
            const u64 t0_seq = (u64)seq * tseq;
            const u32 ld_t0 = tid >> 4;
            const u32 ld_c  = (tid & 15u) * 4u;
            for (u32 tl0 = 0u; tl0 < tseq; tl0 += 16u) {
                const u32 clen = (tl0 + 16u <= tseq) ? 16u : (tseq - tl0);
                #pragma unroll
                for (u32 p = 0u; p < 2u; ++p) {
                    u32 bt = ld_t0 + p * 8u;
                    if (bt < clen) {
                        const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ld_c;
                        *(__attribute__((address_space(3))) f32x4 *)(lds_a + bt * 64u + ld_c) = *(const f32x4 *)(a + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_w + bt * 64u + ld_c) = *(const f32x4 *)(w + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_k + bt * 64u + ld_c) = *(const f32x4 *)(k + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_b + bt * 64u + ld_c) = *(const f32x4 *)(b + off);
                        *(__attribute__((address_space(3))) f32x4 *)(lds_r + bt * 64u + ld_c) = *(const f32x4 *)(r + off);
                    }
                }
                BARRIER();
                for (u32 bt = 0u; bt < clen; ++bt) {
                    const u64 voff = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ibase;
                    const f32x4 v0 = *(const f32x4 *)(v + voff);
                    const f32x4 v1 = *(const f32x4 *)(v + voff + 4u);
                    const u32 lidx = bt * 64u + j2;
                    const float aa = lds_a[lidx], ab = lds_a[lidx + 1u];
                    float sa0, sa1, sa2, sa3, sa4, sa5, sa6, sa7;
                    ssm_warp_sum4_dpp_(&sa0, &sa1, &sa2, &sa3, aa*s0a + ab*s0b, aa*s1a + ab*s1b, aa*s2a + ab*s2b, aa*s3a + ab*s3b);
                    ssm_warp_sum4_dpp_(&sa4, &sa5, &sa6, &sa7, aa*s4a + ab*s4b, aa*s5a + ab*s5b, aa*s6a + ab*s6b, aa*s7a + ab*s7b);
                    const float wa = lds_w[lidx], wb = lds_w[lidx + 1u];
                    const float ka = lds_k[lidx], kb = lds_k[lidx + 1u];
                    const float ba = lds_b[lidx], bb = lds_b[lidx + 1u];
                    const float ra = lds_r[lidx], rb = lds_r[lidx + 1u];
                    s0a = s0a*wa + v0[0]*ka + sa0*ba; s0b = s0b*wb + v0[0]*kb + sa0*bb;
                    s1a = s1a*wa + v0[1]*ka + sa1*ba; s1b = s1b*wb + v0[1]*kb + sa1*bb;
                    s2a = s2a*wa + v0[2]*ka + sa2*ba; s2b = s2b*wb + v0[2]*kb + sa2*bb;
                    s3a = s3a*wa + v0[3]*ka + sa3*ba; s3b = s3b*wb + v0[3]*kb + sa3*bb;
                    s4a = s4a*wa + v1[0]*ka + sa4*ba; s4b = s4b*wb + v1[0]*kb + sa4*bb;
                    s5a = s5a*wa + v1[1]*ka + sa5*ba; s5b = s5b*wb + v1[1]*kb + sa5*bb;
                    s6a = s6a*wa + v1[2]*ka + sa6*ba; s6b = s6b*wb + v1[2]*kb + sa6*bb;
                    s7a = s7a*wa + v1[3]*ka + sa7*ba; s7b = s7b*wb + v1[3]*kb + sa7*bb;
                    float y0, y1, y2, y3, y4, y5, y6, y7;
                    ssm_warp_sum4_dpp_(&y0, &y1, &y2, &y3, s0a*ra + s0b*rb, s1a*ra + s1b*rb, s2a*ra + s2b*rb, s3a*ra + s3b*rb);
                    ssm_warp_sum4_dpp_(&y4, &y5, &y6, &y7, s4a*ra + s4b*rb, s5a*ra + s5b*rb, s6a*ra + s6b*rb, s7a*ra + s7b*rb);
                    if (lane == 0u) {
                        *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u)      = (f32x4){y0, y1, y2, y3};
                        *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u + 4u) = (f32x4){y4, y5, y6, y7};
                    }
                }
                BARRIER();
                {
                    u32 ft = tid >> 3;
                    u32 fc = (tid & 7u) * 4u;
                    if (ft < clen) {
                        const u64 off = (t0_seq + tl0 + ft) * C + (u64)h * 64u + ibase_wg + fc;
                        *(f32x4 *)(dst + off) = *(const __attribute__((address_space(3))) f32x4 *)(lds_y + ft * 32u + fc);
                    }
                }
                BARRIER();
            }
            float * scur_p = dst + C * T + state_head;
            scur_p[(ibase+0u)*64u+j2] = s0a; scur_p[(ibase+0u)*64u+j2+1u] = s0b;
            scur_p[(ibase+1u)*64u+j2] = s1a; scur_p[(ibase+1u)*64u+j2+1u] = s1b;
            scur_p[(ibase+2u)*64u+j2] = s2a; scur_p[(ibase+2u)*64u+j2+1u] = s2b;
            scur_p[(ibase+3u)*64u+j2] = s3a; scur_p[(ibase+3u)*64u+j2+1u] = s3b;
            scur_p[(ibase+4u)*64u+j2] = s4a; scur_p[(ibase+4u)*64u+j2+1u] = s4b;
            scur_p[(ibase+5u)*64u+j2] = s5a; scur_p[(ibase+5u)*64u+j2+1u] = s5b;
            scur_p[(ibase+6u)*64u+j2] = s6a; scur_p[(ibase+6u)*64u+j2+1u] = s6b;
            scur_p[(ibase+7u)*64u+j2] = s7a; scur_p[(ibase+7u)*64u+j2+1u] = s7b;
            return;
        }
        if (mode == 2u) {""" + _wkv7_fast_body(64) + """        }
        if (mode == 3u) {""" + _wkv7_fast_body(128) + """        }
        u32 lane = LID_X();
        u32 wg = WG_X();
        u32 h = wg % H;
        u32 seq = wg / H;
        if (seq >= ns) return;
        u64 C = (u64) S * H;
        u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;
        float * state_cur = dst + C * T + state_head;
        u64 t0 = (u64) seq * tseq;
        for (u32 i = lane; i < S; i += 32u) {
            for (u32 tl = 0; tl < tseq; ++tl) {
                u64 t = t0 + tl;
                u64 base = t * C + (u64) h * S;
                const float * rp = r + base;
                const float * wp = w + base;
                const float * kp = k + base;
                const float * vp = v + base;
                const float * ap = a + base;
                const float * bp = b + base;
                float * yp = dst + base;
                u64 row = (u64) i * S;
                float vi = vp[i];
                float sa = 0.0f;
                for (u32 j = 0; j < S; ++j) {
                    float prev = (tl == 0u) ? state_in[state_head + row + j] : state_cur[row + j];
                    sa += ap[j] * prev;
                }
                float result = 0.0f;
                for (u32 j = 0; j < S; ++j) {
                    float prev = (tl == 0u) ? state_in[state_head + row + j] : state_cur[row + j];
                    float kv = vi * kp[j];
                    float st = prev * wp[j] + kv + sa * bp[j];
                    state_cur[row + j] = st;
                    result += st * rp[j];
                }
                yp[i] = result;
            }
        }
        return;
"""

    out.append(emit_kernel("k_recurrent_f32",
        ["const float * p0", "const float * p1", "const float * p2",
         "const float * p3", "const float * p4", "const float * p5",
         "const float * state_in", "float * dst",
         "u32 S", "u32 H", "u32 T", "u32 ns", "u32 tseq", "float scale",
         "u32 op", "u32 mode"],
        "    __attribute__((address_space(3), aligned(16))) static float lds_rec[7168];\n"
        "    if (op == 0u) {" + wkv6_body + "    }\n"
        "    if (op == 1u) {" + gla_body + "    }\n"
        "    if (op == 2u) {" + wkv7_body + "    }\n"))
    return out

def emit_gdn_fast_kernel():
    # Unified fast GDN (fast_mode: 0=s128 [+opt L2 norm], 1=s64, 2=s64_kda, 3=s128_kda; 37 args, 0 SGPR spills)
    params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * g", "const u8 * beta", "const float * state_in",
        "u8 * dst", "float * state_dst",
        "u32 H", "u32 nt", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
        "u64 state_seq_stride",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "float q_eps", "float q_sc", "float k_eps", "float k_sc", "u32 kfd_slc",
        "u32 fast_mode",
    ]
    body = (
        "    if (fast_mode == 1u) {" + _gdn_fast_branch(64, 0) + "    }\n"
        "    if (fast_mode == 2u) {" + _gdn_fast_branch(64, 1) + "    }\n"
        "    if (fast_mode == 3u) {" + _gdn_fast_branch(128, 1) + "    }\n"
        + _gdn_fast_s128_branch()
    )
    return [emit_kernel("k_gated_delta_net_fast", params, body),
            emit_kernel("k_gdp_r3_v64_s128", params, _gdp_r3_v64_s128_body(),
                        "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(6, 6)"),
            emit_kernel("k_gdp_r3_v64_s128_asm", params, _gdp_r3_v64_s128_asm_body(),
                        "amdgpu_flat_work_group_size(128, 128)")] + _emit_gdn_wmma_c64_kernels() + _emit_gdn_tree_wy_kernels()


def _emit_gdn_tree_wy_kernels():
    """Pure-FP32 TreeWY speculative tree verification & commit for Gated DeltaNet (S=128, !kda, K=1, B<=32).
    - k_gdn_tree_wy_verify: grid=(4, H, ns), bx=128, LDS=29,440 B (<32 KiB -> 2 WGs/CU).
      Reads state_in exactly once; solves (I - L) U = Dm directly in FP32 (zero per-node state copies);
      outputs O[ns, B, H, 128], U_buf[ns, H, B, 128], optional K_norm_buf[ns, nek1, B, 128], G_buf[ns, H, B].
    - k_gdn_tree_commit: grid=(8, H, ns), bx=128, LDS=0 B.
      Applies rank-L accepted path update to state_in -> state_out (100% in-place safe).
    """
    helpers = r"""
typedef struct {
    float k_f[32][128];   // 16,384 B
    float L[32][32];      //  4,096 B
    float P[32][32];      //  4,096 B
    float U[32][33];      //  4,224 B (padded +1 for conflict-free dv_loc reads)
    float G[32];          //    128 B
    float eg[32];         //    128 B
    float bt[32];         //    128 B
    u32   anc[32];        //    128 B
    i32   par[32];        //    128 B
} gdn_twy_lds_t;          // 29,440 B (< 32 KiB)

static inline float gdn_twy_quad_sum_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}
"""
    verify_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * g", "const u8 * beta", "const float * state_in",
        "const i32 * parent", "const u64 * anc_mask",
        "float * dst", "float * u_out", "float * k_norm_out", "float * g_out",
        "u64 state_seq_stride",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u32 H", "u32 B", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
        "float q_eps", "float q_sc", "float k_eps", "float k_sc", "u32 flags",
    ]
    verify_body = r"""
    (void)flags;
    const u32 dv_blk = uni_u32_(WG_X());
    const u32 h      = uni_u32_(WG_Y());
    const u32 seq    = uni_u32_(WG_Z());
    if (B == 0u || B > 32u || seq >= ns || h >= H || dv_blk >= 4u) return;

    const u32 tid   = LID_X();
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 lane  = tid & 31u;
    const u32 dv0   = dv_blk * 32u;
    const u32 iq1   = h % neq1;
    const u32 ik1   = h % nek1;
    const u32 iq3   = seq / rq3;
    const u32 ik3   = seq / rk3;
    const bool has_q_l2 = (q_sc != 0.0f);
    const bool has_k_l2 = (k_sc != 0.0f);
    const float q_scale = 0.08838834764831845f;

    const u8 * const q_base = q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1;
    const u8 * const k_base = k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1;
    const u8 * const v_base = v + (u64)seq * v_nb3 + (u64)h * v_nb1;
    const u8 * const g_base = g + (u64)seq * g_nb3 + (u64)h * g_nb1;
    const u8 * const b_base = beta + (u64)seq * b_nb3 + (u64)h * b_nb1;
    const float * const s_in_f = state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;
    float * const u_seq_h = u_out + (u64)(seq * H + h) * (u64)B * 128u;
    const bool write_g  = (g_out != 0) && (dv_blk == 0u);
    const bool write_kn = (k_norm_out != 0) && (dv_blk == 0u) && (h == ik1);
    const u64 out_t_stride = (u64)H * 128u;
    float * const out_seq_h = dst + ((u64)seq * B * H + h) * 128u;

    __attribute__((address_space(3), aligned(16))) static gdn_twy_lds_t s;

    // Phase 1a: Normalize and stage k_f[0..B-1][0..127]; wave 0 computes tree prefix decay G & eg.
    const u32 c4 = lane * 4u;
    #pragma clang loop unroll(disable)
    for (u32 i = wid; i < B; i += 4u) {
        const float * kp = (const float *)(k_base + (u64)i * k_nb2) + c4;
        f32x4 kl = {kp[0], kp[1], kp[2], kp[3]};
        if (has_k_l2) {
            const float ksq = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2] + kl[3]*kl[3];
            kl *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
        }
        *(__attribute__((address_space(3))) f32x4 *)(&s.k_f[i][c4]) = kl;
        if (write_kn) {
            float * knp = k_norm_out + (u64)(seq * nek1 + ik1) * (u64)B * 128u + (u64)i * 128u + c4;
            knp[0] = kl[0]; knp[1] = kl[1]; knp[2] = kl[2]; knp[3] = kl[3];
        }
    }
    if (wid == 0u) {
        if (lane < B) {
            s.G[lane]   = *(const float *)(g_base + (u64)lane * g_nb2);
            s.bt[lane]  = *(const float *)(b_base + (u64)lane * b_nb2);
            s.par[lane] = parent[lane];
            s.anc[lane] = (u32)anc_mask[lane];
        }
        WAVE_LDS_SYNC();
        if (lane == 0u) {
            #pragma clang loop unroll(disable)
            for (u32 i = 0u; i < B; ++i) {
                const i32 p = s.par[i];
                const float gi = s.G[i] + ((p >= 0 && (u32)p < i) ? s.G[(u32)p] : 0.0f);
                s.G[i]  = gi;
                s.eg[i] = fast_expf_(gi);
                if (write_g) g_out[(u64)(seq * H + h) * (u64)B + i] = gi;
            }
        }
    }
    BARRIER();

    // Phase 1b: Build tree-masked strictly-lower L[i][j] and inclusive P[i][j] in pure FP32.
    #pragma clang loop unroll(disable)
    for (u32 i = wid; i < B; i += 4u) {
        const float * qp = (const float *)(q_base + (u64)i * q_nb2) + c4;
        f32x4 ql = {qp[0], qp[1], qp[2], qp[3]};
        if (has_q_l2) {
            const float qsq = ql[0]*ql[0] + ql[1]*ql[1] + ql[2]*ql[2] + ql[3]*ql[3];
            ql *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc * q_scale, q_eps));
        } else {
            ql *= q_scale;
        }
        const f32x4 ki = *(const __attribute__((address_space(3))) f32x4 *)(&s.k_f[i][c4]);
        const float bi = s.bt[i];
        const float gi = s.G[i];
        u32 am = uni_u32_(s.anc[i]) & ((i == 31u) ? 0xffffffffu : ((1u << (i + 1u)) - 1u));
        while (am) {
            const u32 j = (u32)__builtin_ctz(am);
            am &= am - 1u;
            const f32x4 kj = *(const __attribute__((address_space(3))) f32x4 *)(&s.k_f[j][c4]);
            const float dqk = ssm_warp_sum_dpp_(ql[0]*kj[0] + ql[1]*kj[1] + ql[2]*kj[2] + ql[3]*kj[3]);
            const float dkk = (j < i) ? ssm_warp_sum_dpp_(ki[0]*kj[0] + ki[1]*kj[1] + ki[2]*kj[2] + ki[3]*kj[3]) : 0.0f;
            if (lane == 0u) {
                const float ed = fast_expf_(gi - s.G[j]);
                s.P[i][j] = ed * dqk;
                if (j < i) s.L[i][j] = -bi * ed * dkk;
            }
        }
    }
    BARRIER();

    // Phase 2: 32 independent dv rows (dv_loc = tid >> 2, 4 lanes/row x 32 dk/lane = 8 f32x4).
    const u32 dv_loc = tid >> 2;
    const u32 l4     = tid & 3u;
    const u32 dv     = dv0 + dv_loc;
    const float * const sr = s_in_f + (u64)dv * 128u + l4 * 4u;
    f32x4 S[8];
    #pragma unroll
    for (u32 t = 0u; t < 8u; ++t) {
        S[t] = *(const f32x4 *)(sr + t * 16u);
    }

    #pragma clang loop unroll(disable)
    for (u32 i = 0u; i < B; ++i) {
        const __attribute__((address_space(3))) float * const kp_i =
            (const __attribute__((address_space(3))) float *)(&s.k_f[i][l4 * 4u]);
        const float * const qp_i = (const float *)(q_base + (u64)i * q_nb2) + l4 * 4u;
        float sk_p = 0.0f, sq_p = 0.0f, qsq_p = 0.0f;
        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            const f32x4 st = S[t];
            const f32x4 kt = *(const __attribute__((address_space(3))) f32x4 *)(kp_i + t * 16u);
            const f32x4 qt = {qp_i[t*16u+0u], qp_i[t*16u+1u], qp_i[t*16u+2u], qp_i[t*16u+3u]};
            sk_p += st[0]*kt[0] + st[1]*kt[1] + st[2]*kt[2] + st[3]*kt[3];
            sq_p += st[0]*qt[0] + st[1]*qt[1] + st[2]*qt[2] + st[3]*qt[3];
            if (has_q_l2) qsq_p += qt[0]*qt[0] + qt[1]*qt[1] + qt[2]*qt[2] + qt[3]*qt[3];
        }
        const float sk = gdn_twy_quad_sum_(sk_p);
        float sq = gdn_twy_quad_sum_(sq_p);
        if (has_q_l2) {
            const float qsq = gdn_twy_quad_sum_(qsq_p);
            sq *= ssm_norm_scale_(qsq, q_sc * q_scale, q_eps);
        } else {
            sq *= q_scale;
        }
        if (l4 == 0u) {
            const float eg_i = s.eg[i];
            const float vi   = *(const float *)(v_base + (u64)i * v_nb2 + (u64)dv * 4u);
            float u_i = s.bt[i] * (vi - eg_i * sk);
            const u32 am_i = uni_u32_(s.anc[i]) & ((i == 31u) ? 0xffffffffu : ((1u << (i + 1u)) - 1u));
            u32 sa = am_i & ~(1u << i);
            while (sa) {
                const u32 j = (u32)__builtin_ctz(sa);
                sa &= sa - 1u;
                u_i = __builtin_fmaf(s.L[i][j], s.U[j][dv_loc], u_i);
            }
            s.U[i][dv_loc] = u_i;
            u_seq_h[(u64)i * 128u + dv] = u_i;

            float o_i = eg_i * sq;
            u32 am = am_i;
            while (am) {
                const u32 j = (u32)__builtin_ctz(am);
                am &= am - 1u;
                o_i = __builtin_fmaf(s.P[i][j], s.U[j][dv_loc], o_i);
            }
            out_seq_h[(u64)i * out_t_stride + dv] = o_i;
        }
    }
"""
    commit_params = [
        "const float * state_in", "float * state_out",
        "const float * u_buf", "const float * k_norm_buf", "const float * g_buf",
        "const i32 * path_ids",
        "u64 state_seq_stride",
        "u32 H", "u32 B", "u32 ns", "u32 nek1", "u32 path_len", "u32 flags",
    ]
    commit_body = r"""
    (void)flags;
    const u32 dv_blk = uni_u32_(WG_X());
    const u32 h      = uni_u32_(WG_Y());
    const u32 seq    = uni_u32_(WG_Z());
    if (seq >= ns || h >= H || dv_blk >= 8u) return;

    const u32 tid    = LID_X();
    const u32 dv     = dv_blk * 16u + (tid >> 3);
    const u32 l8     = tid & 7u;
    const u32 dk4    = l8 * 4u;
    const u64 st_off = (u64)seq * state_seq_stride + (u64)h * 16384u + (u64)dv * 128u + dk4;
    const float * const s_in_p = state_in + st_off;
    float * const s_out_p = state_out + st_off;

    f32x4 s0 = *(const f32x4 *)(s_in_p +  0u);
    f32x4 s1 = *(const f32x4 *)(s_in_p + 32u);
    f32x4 s2 = *(const f32x4 *)(s_in_p + 64u);
    f32x4 s3 = *(const f32x4 *)(s_in_p + 96u);

    if (path_len > 0u) {
        const u32 ik1 = h % nek1;
        const float * const g_h  = g_buf + (u64)(seq * H + h) * (u64)B;
        const float * const u_h  = u_buf + (u64)(seq * H + h) * (u64)B * 128u + dv;
        const float * const kn_h = k_norm_buf + (u64)(seq * nek1 + ik1) * (u64)B * 128u + dk4;
        const u32 leaf = uni_u32_((u32)path_ids[path_len - 1u]);
        if (leaf < B) {
            const float g_leaf = g_h[leaf];
            const float ec = fast_expf_(g_leaf);
            s0 *= ec; s1 *= ec; s2 *= ec; s3 *= ec;
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t < path_len; ++t) {
                const u32 p = uni_u32_((u32)path_ids[t]);
                if (p < B) {
                    const float u_sc = fast_expf_(g_leaf - g_h[p]) * u_h[(u64)p * 128u];
                    const float * const kp = kn_h + (u64)p * 128u;
                    s0 += u_sc * (*(const f32x4 *)(kp +  0u));
                    s1 += u_sc * (*(const f32x4 *)(kp + 32u));
                    s2 += u_sc * (*(const f32x4 *)(kp + 64u));
                    s3 += u_sc * (*(const f32x4 *)(kp + 96u));
                }
            }
        }
    }

    // In-place safe: all reads of state_in complete before any write to state_out.
    if (path_len > 0u || state_out != state_in) {
        *(f32x4 *)(s_out_p +  0u) = s0;
        *(f32x4 *)(s_out_p + 32u) = s1;
        *(f32x4 *)(s_out_p + 64u) = s2;
        *(f32x4 *)(s_out_p + 96u) = s3;
    }
"""
    # Fused tree-conv ancestor gather (nc=4): replaces 4*B launch_copy calls per conv layer.
    # grid=(grid_for(nr, 256), B, 4), bx=256. conv_src is stride-4 [B][4] i32 (tap=3 self-token).
    conv_gather_params = [
        "const float * pre_state",
        "const float * x_tokens",
        "const i32 * conv_src",
        "float * out",
        "u32 nr",
        "u32 B",
    ]
    conv_gather_body = r"""
    const u32 c   = WG_X() * 256u + LID_X();
    const u32 u   = uni_u32_(WG_Y());
    const u32 tap = uni_u32_(WG_Z());
    if (c >= nr || u >= B || tap >= 4u) return;
    const i32 s = (tap == 3u) ? (i32)u : conv_src[u * 4u + tap];
    if (s < -3 || s >= (i32)B) return;
    const float * src = (s < 0)
        ? (pre_state + (u64)(3 + s) * (u64)nr)
        : (x_tokens  + (u64)s       * (u64)nr);
    out[(u64)(u * 4u + tap) * (u64)nr + (u64)c] = src[c];
"""
    return [
        helpers,
        emit_kernel("k_gdn_tree_wy_verify", verify_params, verify_body,
                    attrs="amdgpu_flat_work_group_size(128, 128)"),
        emit_kernel("k_gdn_tree_commit", commit_params, commit_body,
                    attrs="amdgpu_flat_work_group_size(128, 128)"),
        emit_kernel("k_tree_conv_gather", conv_gather_params, conv_gather_body,
                    attrs="amdgpu_flat_work_group_size(256, 256)"),
    ]

def _gdp_r3_v64_s128_body():
    # Fast 2-WG/head double-buffered GDP recurrence for S_k=128, v_valid=64, r=3 (4D K/V, query on r=2).
    # Stage=4 tokens (12 sub-steps), 128 threads (4 waves), 8 lanes/row (16 keys/lane, 3-step DPP row_xmask:4,2,1),
    # 2 value rows/lane (32 state regs/lane). Stride 34 f32x4 eliminates bank conflicts on BOTH LDS writes and reads.
    return r"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 h    = uni_u32_(WG_Y());
    const u32 seq  = uni_u32_(WG_Z());
    const u32 j0   = uni_u32_(WG_X() * 32u);
    if (seq >= ns || h >= H || j0 >= 64u) return;
    const u32 n_tok = uni_u32_(nt / 3u);
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 iq3 = seq / rq3;
    const u32 ik3 = seq / rk3;
    const u64 attn_elems = (u64)128u * H * nt * ns;
    float * out_p = (float *)dst;
    float * s_out = state_dst ? (state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
                              : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    const float * s_in_f = (const float *)state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;
    const u8 * q_seq = q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1;
    const u8 * k_seq = k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1;
    const u8 * v_seq = v + (u64)seq * v_nb3 + (u64)h * v_nb1;
    const u8 * g_seq = g + (u64)seq * g_nb3 + (u64)h * g_nb1;
    const u8 * b_seq = beta + (u64)seq * b_nb3 + (u64)h * b_nb1;
    const bool has_q_l2 = (q_sc != 0.0f);
    const bool has_k_l2 = (k_sc != 0.0f);
    const float qscale = 0.08838834764831845f;

    // Double-buffered stage: kq[4][4][34] f32x4 (8704 B) + v[4][3][32] f32 (1536 B) + coef[4][8] f32 (128 B) = 10368 B/stage
    __attribute__((address_space(3), aligned(16))) static f32x4 lds_kq[2][4][4][34];
    __attribute__((address_space(3), aligned(16))) static float lds_v[2][4][3][32];
    __attribute__((address_space(3), aligned(16))) static float lds_coef[2][4][8];

    const u32 sub = lane & 7u;
    const u32 jb  = (wid * 4u + (lane >> 3)) * 2u; // 0, 2, ..., 30
    const u32 row0 = j0 + jb;
    const u32 row1 = row0 + 1u;

    // Load lane's state: 2 rows x 16 keys (4 x f32x4 per row)
    f32x4 s00, s01, s02, s03;
    f32x4 s10, s11, s12, s13;
    const u32 kbase_f = sub * 4u; // f32x4 index in 128-key row (0, 4, ..., 28)
    {
        const __attribute__((address_space(1))) f32x4 * sr0 = (const __attribute__((address_space(1))) f32x4 *)(s_in_f + (u64)row0 * 128u);
        const __attribute__((address_space(1))) f32x4 * sr1 = (const __attribute__((address_space(1))) f32x4 *)(s_in_f + (u64)row1 * 128u);
        s00 = sr0[kbase_f + 0u]; s01 = sr0[kbase_f + 1u]; s02 = sr0[kbase_f + 2u]; s03 = sr0[kbase_f + 3u];
        s10 = sr1[kbase_f + 0u]; s11 = sr1[kbase_f + 1u]; s12 = sr1[kbase_f + 2u]; s13 = sr1[kbase_f + 3u];
    }

    // Loader indices: wave wid loads token wid's k[0..2] and q (lane = 4*sub_ld + f_ld)
    const u32 sub_ld = lane >> 2;
    const u32 f_ld   = lane & 3u;
    const u32 lane_off_b = lane * 16u;
    // V loader: tid < 96 loads 1 f32x4 (4 rows)
    const bool ld_v_ok = (tid < 96u);
    const u32 vd = tid / 24u;
    const u32 va = (tid / 8u) % 3u;
    const u32 vf = tid & 7u;

    f32x4 lk0 = {0,0,0,0}, lk1 = {0,0,0,0}, lk2 = {0,0,0,0}, lq = {0,0,0,0};
    f32x4 lv = {0,0,0,0};
    float lb0 = 0.0f, lb1 = 0.0f, lb2 = 0.0f;
    float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f;

    #define GDP_L2_NORM_(V_, EP_, SC_) do { \
        float _sq = (V_)[0]*(V_)[0] + (V_)[1]*(V_)[1] + (V_)[2]*(V_)[2] + (V_)[3]*(V_)[3]; \
        float _m = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(_sq), (SC_), (EP_))); \
        (V_) *= _m; \
    } while (0)

    #define GDP_LOAD_STAGE_(T0_) do { \
        const u32 _t_kq = ((T0_) + wid < n_tok) ? ((T0_) + wid) : (n_tok - 1u); \
        const u8 * _kb = k_seq + (u64)_t_kq * k_nb3 + lane_off_b; \
        lk0 = *(const __attribute__((address_space(1))) f32x4 *)(_kb + 0ULL * k_nb2); \
        lk1 = *(const __attribute__((address_space(1))) f32x4 *)(_kb + 1ULL * k_nb2); \
        lk2 = *(const __attribute__((address_space(1))) f32x4 *)(_kb + 2ULL * k_nb2); \
        lq  = *(const __attribute__((address_space(1))) f32x4 *)(q_seq + (u64)_t_kq * q_nb2 + lane_off_b); \
        if (ld_v_ok) { \
            const u32 _tv = ((T0_) + vd < n_tok) ? ((T0_) + vd) : (n_tok - 1u); \
            lv = *(const __attribute__((address_space(1))) f32x4 *)(v_seq + (u64)_tv * v_nb3 + (u64)va * v_nb2 + (u64)(j0 + vf * 4u) * 4u); \
        } \
        if (tid < 4u) { \
            const u32 _tc = ((T0_) + tid < n_tok) ? ((T0_) + tid) : (n_tok - 1u); \
            const u32 _ts = _tc * 3u; \
            lb0 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 0u) * b_nb2); \
            lb1 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 1u) * b_nb2); \
            lb2 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 2u) * b_nb2); \
            lg0 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 0u) * g_nb2); \
            lg1 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 1u) * g_nb2); \
            lg2 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 2u) * g_nb2); \
        } \
    } while (0)

    #define GDP_STORE_STAGE_(BUF_) do { \
        if (has_k_l2) { GDP_L2_NORM_(lk0, k_eps, k_sc); GDP_L2_NORM_(lk1, k_eps, k_sc); GDP_L2_NORM_(lk2, k_eps, k_sc); } \
        if (has_q_l2) { GDP_L2_NORM_(lq,  q_eps, q_sc); } \
        lds_kq[(BUF_)][wid][f_ld][0u * 8u + sub_ld] = lk0; \
        lds_kq[(BUF_)][wid][f_ld][1u * 8u + sub_ld] = lk1; \
        lds_kq[(BUF_)][wid][f_ld][2u * 8u + sub_ld] = lk2; \
        lds_kq[(BUF_)][wid][f_ld][3u * 8u + sub_ld] = lq;  \
        if (ld_v_ok) { \
            *(__attribute__((address_space(3))) f32x4 *)(&lds_v[(BUF_)][vd][va][vf * 4u]) = lv; \
        } \
        if (tid < 4u) { \
            lds_coef[(BUF_)][tid][0] = lb0; \
            lds_coef[(BUF_)][tid][1] = lb1; \
            lds_coef[(BUF_)][tid][2] = lb2; \
            lds_coef[(BUF_)][tid][3] = fast_expf_(lg0); \
            lds_coef[(BUF_)][tid][4] = fast_expf_(lg1); \
            lds_coef[(BUF_)][tid][5] = fast_expf_(lg2); \
        } \
    } while (0)

    #define GDP_SUM8_2_(X0_, X1_) do { \
        __asm__ volatile( \
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t" \
            "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t" \
            "v_add_f32_dpp %1, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf\n\t" \
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t" \
            "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t" \
            "v_add_f32_dpp %1, %1, %1 row_xmask:2 row_mask:0xf bank_mask:0xf\n\t" \
            "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n\t" \
            "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf\n\t" \
            "v_add_f32_dpp %1, %1, %1 row_xmask:1 row_mask:0xf bank_mask:0xf" \
            : "+v"(X0_), "+v"(X1_)); \
    } while (0)

    #define GDP_DOT16_(R0_, R1_, R2_, R3_, K0_, K1_, K2_, K3_, P0_, P1_) do { \
        (P0_) = ((R0_)[0]*(K0_)[0] + (R0_)[1]*(K0_)[1] + (R0_)[2]*(K0_)[2] + (R0_)[3]*(K0_)[3]) \
              + ((R1_)[0]*(K1_)[0] + (R1_)[1]*(K1_)[1] + (R1_)[2]*(K1_)[2] + (R1_)[3]*(K1_)[3]) \
              + ((R2_)[0]*(K2_)[0] + (R2_)[1]*(K2_)[1] + (R2_)[2]*(K2_)[2] + (R2_)[3]*(K2_)[3]) \
              + ((R3_)[0]*(K3_)[0] + (R3_)[1]*(K3_)[1] + (R3_)[2]*(K3_)[2] + (R3_)[3]*(K3_)[3]); \
    } while (0)

    #define GDP_BARRIER_() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

    #define GDP_STEP_(BUF_, D_, A_) do { \
        const f32x4 _k0 = lds_kq[(BUF_)][(D_)][0u][(A_) * 8u + sub]; \
        const f32x4 _k1 = lds_kq[(BUF_)][(D_)][1u][(A_) * 8u + sub]; \
        const f32x4 _k2 = lds_kq[(BUF_)][(D_)][2u][(A_) * 8u + sub]; \
        const f32x4 _k3 = lds_kq[(BUF_)][(D_)][3u][(A_) * 8u + sub]; \
        const float _gs = lds_coef[(BUF_)][(D_)][3u + (A_)]; \
        const float _bv = lds_coef[(BUF_)][(D_)][(A_)]; \
        const float _v0 = lds_v[(BUF_)][(D_)][(A_)][jb + 0u]; \
        const float _v1 = lds_v[(BUF_)][(D_)][(A_)][jb + 1u]; \
        s00 *= _gs; s01 *= _gs; s02 *= _gs; s03 *= _gs; \
        s10 *= _gs; s11 *= _gs; s12 *= _gs; s13 *= _gs; \
        float _p0, _p1; \
        _p0 = (s00[0]*_k0[0]+s00[1]*_k0[1]+s00[2]*_k0[2]+s00[3]*_k0[3]) \
            + (s01[0]*_k1[0]+s01[1]*_k1[1]+s01[2]*_k1[2]+s01[3]*_k1[3]) \
            + (s02[0]*_k2[0]+s02[1]*_k2[1]+s02[2]*_k2[2]+s02[3]*_k2[3]) \
            + (s03[0]*_k3[0]+s03[1]*_k3[1]+s03[2]*_k3[2]+s03[3]*_k3[3]); \
        _p1 = (s10[0]*_k0[0]+s10[1]*_k0[1]+s10[2]*_k0[2]+s10[3]*_k0[3]) \
            + (s11[0]*_k1[0]+s11[1]*_k1[1]+s11[2]*_k1[2]+s11[3]*_k1[3]) \
            + (s12[0]*_k2[0]+s12[1]*_k2[1]+s12[2]*_k2[2]+s12[3]*_k2[3]) \
            + (s13[0]*_k3[0]+s13[1]*_k3[1]+s13[2]*_k3[2]+s13[3]*_k3[3]); \
        GDP_SUM8_2_(_p0, _p1); \
        const float _d0 = (_v0 - _p0) * _bv; \
        const float _d1 = (_v1 - _p1) * _bv; \
        s00 += _k0 * _d0; s01 += _k1 * _d0; s02 += _k2 * _d0; s03 += _k3 * _d0; \
        s10 += _k0 * _d1; s11 += _k1 * _d1; s12 += _k2 * _d1; s13 += _k3 * _d1; \
    } while (0)

    if (n_tok > 0u) {
        float * yp_cur = out_p + ((u64)seq * nt * H + h) * 128u + row0 + (u64)2u * H * 128u;
        const u64 y_stride = (u64)3u * H * 128u;
        GDP_LOAD_STAGE_(0u);
        GDP_STORE_STAGE_(0u);
        if (n_tok > 4u) GDP_LOAD_STAGE_(4u);
        GDP_BARRIER_();
        u32 buf = 0u;
        for (u32 t0 = 0u; t0 < n_tok; t0 += 4u, buf ^= 1u) {
            if (t0 + 4u < n_tok) GDP_STORE_STAGE_(buf ^ 1u);
            if (t0 + 8u < n_tok) GDP_LOAD_STAGE_(t0 + 8u);
            const u32 cnt = (n_tok - t0 < 4u) ? (n_tok - t0) : 4u;
            for (u32 d = 0u; d < cnt; ++d) {
                GDP_STEP_(buf, d, 0u);
                GDP_STEP_(buf, d, 1u);
                GDP_STEP_(buf, d, 2u);
                const f32x4 _q0 = lds_kq[buf][d][0u][3u * 8u + sub];
                const f32x4 _q1 = lds_kq[buf][d][1u][3u * 8u + sub];
                const f32x4 _q2 = lds_kq[buf][d][2u][3u * 8u + sub];
                const f32x4 _q3 = lds_kq[buf][d][3u][3u * 8u + sub];
                float _y0 = (s00[0]*_q0[0]+s00[1]*_q0[1]+s00[2]*_q0[2]+s00[3]*_q0[3])
                          + (s01[0]*_q1[0]+s01[1]*_q1[1]+s01[2]*_q1[2]+s01[3]*_q1[3])
                          + (s02[0]*_q2[0]+s02[1]*_q2[1]+s02[2]*_q2[2]+s02[3]*_q2[3])
                          + (s03[0]*_q3[0]+s03[1]*_q3[1]+s03[2]*_q3[2]+s03[3]*_q3[3]);
                float _y1 = (s10[0]*_q0[0]+s10[1]*_q0[1]+s10[2]*_q0[2]+s10[3]*_q0[3])
                          + (s11[0]*_q1[0]+s11[1]*_q1[1]+s11[2]*_q1[2]+s11[3]*_q1[3])
                          + (s12[0]*_q2[0]+s12[1]*_q2[1]+s12[2]*_q2[2]+s12[3]*_q2[3])
                          + (s13[0]*_q3[0]+s13[1]*_q3[1]+s13[2]*_q3[2]+s13[3]*_q3[3]);
                GDP_SUM8_2_(_y0, _y1);
                if (sub == 0u) {
                    yp_cur[0] = _y0 * qscale;
                    yp_cur[1] = _y1 * qscale;
                }
                yp_cur += y_stride;
            }
            GDP_BARRIER_();
        }
    }

    #undef GDP_STEP_
    #undef GDP_DOT16_
    #undef GDP_SUM8_2_
    #undef GDP_STORE_STAGE_
    #undef GDP_LOAD_STAGE_
    #undef GDP_L2_NORM_
    #undef GDP_BARRIER_

    // Store active state rows [0..63] and zero padded state rows [64..127]
    {
        __attribute__((address_space(1))) f32x4 * dr0 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)row0 * 128u);
        __attribute__((address_space(1))) f32x4 * dr1 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)row1 * 128u);
        dr0[kbase_f + 0u] = s00; dr0[kbase_f + 1u] = s01; dr0[kbase_f + 2u] = s02; dr0[kbase_f + 3u] = s03;
        dr1[kbase_f + 0u] = s10; dr1[kbase_f + 1u] = s11; dr1[kbase_f + 2u] = s12; dr1[kbase_f + 3u] = s13;
        const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
        __attribute__((address_space(1))) f32x4 * zr0 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(row0 + 64u) * 128u);
        __attribute__((address_space(1))) f32x4 * zr1 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(row1 + 64u) * 128u);
        zr0[kbase_f + 0u] = z4; zr0[kbase_f + 1u] = z4; zr0[kbase_f + 2u] = z4; zr0[kbase_f + 3u] = z4;
        zr1[kbase_f + 0u] = z4; zr1[kbase_f + 1u] = z4; zr1[kbase_f + 2u] = z4; zr1[kbase_f + 3u] = z4;
    }
    return;
"""

def _gdp_r3_v64_s128_asm_body():
    # Inline-AMDGCN GDP recurrence (ported from MIT Gufo RecurStage, adapted for per-sub-step decay/beta).
    # Same params and grid=(2, H, ns), block=(128, 1, 1) as k_gdp_r3_v64_s128.
    # Stage=8 tokens double-buffered: kq[8][4][32] f32x4 (16384 B) + v[8][3][32] f32 (3072 B) + coef[8][8] f32 (256 B)
    # = 19712 B/buf x 2 = 39424 B LDS.
    # VGPR bank mod-4 map:
    #   v[40:43]   x / t scratch
    #   v[44:47]   beta0, beta1, beta2, exp(g0)
    #   v[48:53]   v0[r0,r1], v1[r0,r1], v2[r0,r1]
    #   v[54:55]   exp(g1), exp(g2)
    #   v[64:95]   state (row0 keys 0..15, row1 keys 0..15)
    #   v[98:161]  k0, k1, k2, q (16 keys each at 98 + 16*a)
    # Note: k_gdp_r3_v64_s128 applies state *= exp(g_a) on every sub-step a=0,1,2.
    #   a=0: exp(g0) in v47 (bank 3), copied to v40 (bank 0)
    #   a=1: exp(g1) in v54 (bank 2), copied to v44 (bank 0; beta0 already consumed)
    #   a=2: exp(g2) in v55 (bank 3), copied to v44 (bank 0; beta0 already consumed)
    return r"""
    typedef float gdp_v16f_ __attribute__((ext_vector_type(16)));
    typedef float gdp_v32f_ __attribute__((ext_vector_type(32)));
    typedef struct {
        f32x4 kq[8][4][32];  // 16384 B
        float v[8][3][32];   //  3072 B
        float coef[8][8];    //   256 B (beta0, beta1, beta2, exp(g0), exp(g1), exp(g2), pad, pad)
    } gdp_asm_stage_;        // 19712 B

    _Static_assert(sizeof(((gdp_asm_stage_ *)0)->kq[0]) == 2048 &&
                  sizeof(((gdp_asm_stage_ *)0)->kq[0][0]) == 512 &&
                  sizeof(((gdp_asm_stage_ *)0)->v[0]) == 384 &&
                  sizeof(((gdp_asm_stage_ *)0)->v[0][0]) == 128 &&
                  sizeof(((gdp_asm_stage_ *)0)->coef[0]) == 32,
                  "GDP asm LDS offsets");

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 h    = uni_u32_(WG_Y());
    const u32 seq  = uni_u32_(WG_Z());
    const u32 j0   = uni_u32_(WG_X() * 32u);
    if (seq >= ns || h >= H || j0 >= 64u) return;
    const u32 n_tok = uni_u32_(nt / 3u);
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 iq3 = seq / rq3;
    const u32 ik3 = seq / rk3;
    const u64 attn_elems = (u64)128u * H * nt * ns;
    float * out_p = (float *)dst;
    float * s_out = state_dst ? (state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
                              : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    const float * s_in_f = (const float *)state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;
    const u8 * q_seq = q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1;
    const u8 * k_seq = k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1;
    const u8 * v_seq = v + (u64)seq * v_nb3 + (u64)h * v_nb1;
    const u8 * g_seq = g + (u64)seq * g_nb3 + (u64)h * g_nb1;
    const u8 * b_seq = beta + (u64)seq * b_nb3 + (u64)h * b_nb1;
    const bool has_q_l2 = (q_sc != 0.0f);
    const bool has_k_l2 = (k_sc != 0.0f);
    const float qscale = 0.08838834764831845f;

    __attribute__((address_space(3), aligned(16))) static gdp_asm_stage_ lds_st[2];

    const u32 sub  = lane & 7u;
    const u32 jb   = (wid * 4u + (lane >> 3)) * 2u; // 0, 2, ..., 30
    const u32 row0 = j0 + jb;
    const u32 row1 = row0 + 1u;

    // Load lane's state: 2 rows x 16 keys -> v[64:95]
    gdp_v32f_ s;
    const u32 kbase_f = sub * 4u;
    {
        const __attribute__((address_space(1))) f32x4 * sr0 = (const __attribute__((address_space(1))) f32x4 *)(s_in_f + (u64)row0 * 128u);
        const __attribute__((address_space(1))) f32x4 * sr1 = (const __attribute__((address_space(1))) f32x4 *)(s_in_f + (u64)row1 * 128u);
        const f32x4 r00 = sr0[kbase_f + 0u], r01 = sr0[kbase_f + 1u], r02 = sr0[kbase_f + 2u], r03 = sr0[kbase_f + 3u];
        const f32x4 r10 = sr1[kbase_f + 0u], r11 = sr1[kbase_f + 1u], r12 = sr1[kbase_f + 2u], r13 = sr1[kbase_f + 3u];
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            s[0u  + i] = r00[i]; s[4u  + i] = r01[i]; s[8u  + i] = r02[i]; s[12u + i] = r03[i];
            s[16u + i] = r10[i]; s[20u + i] = r11[i]; s[24u + i] = r12[i]; s[28u + i] = r13[i];
        }
    }

    // Loader indices: kStage=8, 4 waves, kOwn=2 tokens/wave
    const u32 sub_ld     = lane >> 2;
    const u32 f_ld       = lane & 3u;
    const u32 lane_off_b = lane * 16u;
    const u32 wtok0      = wid * 2u;
    const u32 wtok1      = wtok0 + 1u;
    // V loader: kV4 = 8 * 3 * 32 / 4 = 192 float4s -> pass 0 for all tid, pass 1 for tid < 64
    const u32 vd0 = tid / 24u;
    const u32 va0 = (tid / 8u) % 3u;
    const u32 vf0 = tid & 7u;
    const bool ld_v1_ok = (tid < 64u);
    const u32 i1  = ld_v1_ok ? (tid + 128u) : 191u;
    const u32 vd1 = i1 / 24u;
    const u32 va1 = (i1 / 8u) % 3u;
    const u32 vf1 = i1 & 7u;

    f32x4 lk00 = {0,0,0,0}, lk01 = {0,0,0,0}, lk02 = {0,0,0,0}, lq0 = {0,0,0,0};
    f32x4 lk10 = {0,0,0,0}, lk11 = {0,0,0,0}, lk12 = {0,0,0,0}, lq1 = {0,0,0,0};
    f32x4 lv0  = {0,0,0,0}, lv1  = {0,0,0,0};
    float lb0 = 0.0f, lb1 = 0.0f, lb2 = 0.0f;
    float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f;

    #define GDP_ASM_L2_NORM_(V_, EP_, SC_) do { \
        float _sq = (V_)[0]*(V_)[0] + (V_)[1]*(V_)[1] + (V_)[2]*(V_)[2] + (V_)[3]*(V_)[3]; \
        float _m = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(_sq), (SC_), (EP_))); \
        (V_) *= _m; \
    } while (0)

    #define GDP_ASM_LOAD_STAGE_(T0_) do { \
        const u32 _t0 = ((T0_) + wtok0 < n_tok) ? ((T0_) + wtok0) : (n_tok - 1u); \
        const u32 _t1 = ((T0_) + wtok1 < n_tok) ? ((T0_) + wtok1) : (n_tok - 1u); \
        const u8 * _kb0 = k_seq + (u64)_t0 * k_nb3 + lane_off_b; \
        const u8 * _kb1 = k_seq + (u64)_t1 * k_nb3 + lane_off_b; \
        lk00 = *(const __attribute__((address_space(1))) f32x4 *)(_kb0 + 0ULL * k_nb2); \
        lk01 = *(const __attribute__((address_space(1))) f32x4 *)(_kb0 + 1ULL * k_nb2); \
        lk02 = *(const __attribute__((address_space(1))) f32x4 *)(_kb0 + 2ULL * k_nb2); \
        lq0  = *(const __attribute__((address_space(1))) f32x4 *)(q_seq + (u64)_t0 * q_nb2 + lane_off_b); \
        lk10 = *(const __attribute__((address_space(1))) f32x4 *)(_kb1 + 0ULL * k_nb2); \
        lk11 = *(const __attribute__((address_space(1))) f32x4 *)(_kb1 + 1ULL * k_nb2); \
        lk12 = *(const __attribute__((address_space(1))) f32x4 *)(_kb1 + 2ULL * k_nb2); \
        lq1  = *(const __attribute__((address_space(1))) f32x4 *)(q_seq + (u64)_t1 * q_nb2 + lane_off_b); \
        { \
            const u32 _tv0 = ((T0_) + vd0 < n_tok) ? ((T0_) + vd0) : (n_tok - 1u); \
            lv0 = *(const __attribute__((address_space(1))) f32x4 *)(v_seq + (u64)_tv0 * v_nb3 + (u64)va0 * v_nb2 + (u64)(j0 + vf0 * 4u) * 4u); \
        } \
        if (ld_v1_ok) { \
            const u32 _tv1 = ((T0_) + vd1 < n_tok) ? ((T0_) + vd1) : (n_tok - 1u); \
            lv1 = *(const __attribute__((address_space(1))) f32x4 *)(v_seq + (u64)_tv1 * v_nb3 + (u64)va1 * v_nb2 + (u64)(j0 + vf1 * 4u) * 4u); \
        } \
        if (tid < 8u) { \
            const u32 _tc = ((T0_) + tid < n_tok) ? ((T0_) + tid) : (n_tok - 1u); \
            const u32 _ts = _tc * 3u; \
            lb0 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 0u) * b_nb2); \
            lb1 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 1u) * b_nb2); \
            lb2 = *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(_ts + 2u) * b_nb2); \
            lg0 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 0u) * g_nb2); \
            lg1 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 1u) * g_nb2); \
            lg2 = *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(_ts + 2u) * g_nb2); \
        } \
    } while (0)

    #define GDP_ASM_STORE_STAGE_(BUF_) do { \
        if (has_k_l2) { \
            GDP_ASM_L2_NORM_(lk00, k_eps, k_sc); GDP_ASM_L2_NORM_(lk01, k_eps, k_sc); GDP_ASM_L2_NORM_(lk02, k_eps, k_sc); \
            GDP_ASM_L2_NORM_(lk10, k_eps, k_sc); GDP_ASM_L2_NORM_(lk11, k_eps, k_sc); GDP_ASM_L2_NORM_(lk12, k_eps, k_sc); \
        } \
        if (has_q_l2) { \
            GDP_ASM_L2_NORM_(lq0, q_eps, q_sc); \
            GDP_ASM_L2_NORM_(lq1, q_eps, q_sc); \
        } \
        lds_st[(BUF_)].kq[wtok0][f_ld][0u * 8u + sub_ld] = lk00; \
        lds_st[(BUF_)].kq[wtok0][f_ld][1u * 8u + sub_ld] = lk01; \
        lds_st[(BUF_)].kq[wtok0][f_ld][2u * 8u + sub_ld] = lk02; \
        lds_st[(BUF_)].kq[wtok0][f_ld][3u * 8u + sub_ld] = lq0;  \
        lds_st[(BUF_)].kq[wtok1][f_ld][0u * 8u + sub_ld] = lk10; \
        lds_st[(BUF_)].kq[wtok1][f_ld][1u * 8u + sub_ld] = lk11; \
        lds_st[(BUF_)].kq[wtok1][f_ld][2u * 8u + sub_ld] = lk12; \
        lds_st[(BUF_)].kq[wtok1][f_ld][3u * 8u + sub_ld] = lq1;  \
        *(__attribute__((address_space(3))) f32x4 *)(&lds_st[(BUF_)].v[vd0][va0][vf0 * 4u]) = lv0; \
        if (ld_v1_ok) { \
            *(__attribute__((address_space(3))) f32x4 *)(&lds_st[(BUF_)].v[vd1][va1][vf1 * 4u]) = lv1; \
        } \
        if (tid < 8u) { \
            *(__attribute__((address_space(3))) f32x4 *)(&lds_st[(BUF_)].coef[tid][0]) = (f32x4){lb0, lb1, lb2, fast_expf_(lg0)}; \
            lds_st[(BUF_)].coef[tid][4] = fast_expf_(lg1); \
            lds_st[(BUF_)].coef[tid][5] = fast_expf_(lg2); \
        } \
    } while (0)

    #define GDP_ASM_BARRIER_() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")

    #define GDP_ASM_PAIRS ".irp i,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n"
    #define GDP_ASM_LOAD_KEYS(a, token) \
        ".irp i,0,1,2,3\n" \
        "ds_load_b128 v[98+16*" #a "+4*\\i:101+16*" #a "+4*\\i], %[keys] " \
        "offset:" token "*2048+512*\\i+128*" #a "\n" \
        ".endr\n"
    #define GDP_ASM_LOAD_V(a, token) \
        "ds_load_b64 v[48+2*" #a ":49+2*" #a "], %[v] " \
        "offset:" token "*384+128*" #a "\n"
    // 2 lgkm ops per token: v[44:47]={beta0,beta1,beta2,exp(g0)}, v[54:55]={exp(g1),exp(g2)}
    #define GDP_ASM_LOAD_COEF(token) \
        "ds_load_b128 v[44:47], %[coef] offset:" token "*32\n" \
        "ds_load_b64 v[54:55], %[coef] offset:" token "*32+16\n"
    #define GDP_ASM_ZERO(x) \
        "v_dual_mov_b32 v[" #x "], 0 :: v_dual_mov_b32 v[" #x "+1], 0\n"
    #define GDP_ASM_DOT_FIRST(a, x) \
        "s_delay_alu instid0(VALU_DEP_2)\n" \
        "v_fmac_f32_e32 v[" #x "], v[64], v[98+16*" #a "]\n"
    #define GDP_ASM_DOT(i, a, x) \
        "v_dual_fmac_f32 v[" #x "], v[64+" i "], v[98+16*" #a "+" i "] :: " \
        "v_dual_fmac_f32 v[" #x "+1], v[79+" i "], v[97+16*" #a "+" i "]\n"
    #define GDP_ASM_DOT_LAST(a, x) \
        "s_delay_alu instid0(VALU_DEP_1)\n" GDP_ASM_DOT("15", a, x) \
        "s_delay_alu instid0(VALU_DEP_1)\n" \
        "v_fmac_f32_e32 v[" #x "+1], v[95], v[113+16*" #a "]\n"
    #define GDP_ASM_SUM(x) \
        ".irp n,4,2,1\n" \
        "s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)\n" \
        "v_add_f32_dpp v[" #x "], v[" #x "], v[" #x "] row_xmask:\\n\n" \
        "v_add_f32_dpp v[" #x "+1], v[" #x "+1], v[" #x "+1] row_xmask:\\n\n" \
        ".endr\n"
    #define GDP_ASM_FACTOR(a, x, t) \
        "s_delay_alu instid0(VALU_DEP_1)\n" \
        "v_dual_sub_f32 v[" #t "], v[48+2*" #a "], v[" #x "] :: " \
        "v_dual_sub_f32 v[" #t "+1], v[49+2*" #a "], v[" #x "+1]\n" \
        "s_delay_alu instid0(VALU_DEP_1)\n" \
        "v_dual_mul_f32 v[" #t "], v[44+" #a "], v[" #t "] :: " \
        "v_dual_mul_f32 v[" #t "+1], v[" #t "+1], v[44+" #a "]\n"
    // ge (bank 2 or 3) serves i&2==0 (state banks 0,1); go (bank 0) serves i&2!=0 (state banks 2,3).
    #define GDP_ASM_DECAY_G(i, ge, go) \
        ".if (" i "&2)\n" \
        "v_dual_mul_f32 v[64+" i "], v[" #go "], v[64+" i "] :: " \
        "v_dual_mul_f32 v[80+(" i "^1)], v[80+(" i "^1)], v[" #go "]\n" \
        ".else\n" \
        "v_dual_mul_f32 v[64+" i "], v[" #ge "], v[64+" i "] :: " \
        "v_dual_mul_f32 v[80+(" i "^1)], v[80+(" i "^1)], v[" #ge "]\n" \
        ".endif\n"
    #define GDP_ASM_DECAY_DOT(x) \
        "v_mov_b32_e32 v[40], v[47]\n" GDP_ASM_ZERO(x) \
        GDP_ASM_DECAY_G("0", 47, 40) GDP_ASM_DECAY_G("1", 47, 40) GDP_ASM_DOT_FIRST(0, x) \
        GDP_ASM_PAIRS GDP_ASM_DECAY_G("\\i", 47, 40) \
        "s_delay_alu instid0(VALU_DEP_2)\n" GDP_ASM_DOT("(\\i-1)", 0, x) ".endr\n" \
        GDP_ASM_DOT_LAST(0, x) GDP_ASM_SUM(x)
    #define GDP_ASM_UPDATE(i, a, t) \
        "v_dual_fmac_f32 v[64+" i "], v[98+16*" #a "+" i "], v[" #t "] :: " \
        "v_dual_fmac_f32 v[80+(" i "^1)], v[98+16*" #a "+(" i "^1)], v[" #t "+1]\n"
    // Update with step a, decay with exp(g_{a+1}) (ge, copied to go=44), then dot with step b.
    #define GDP_ASM_UPDATE_DECAY_DOT(a, t, b, x, ge, go) \
        "v_mov_b32_e32 v[" #go "], v[" #ge "]\n" GDP_ASM_ZERO(x) \
        GDP_ASM_UPDATE("0", a, t) "s_delay_alu instid0(VALU_DEP_1)\n" GDP_ASM_DECAY_G("0", ge, go) \
        GDP_ASM_UPDATE("1", a, t) "s_delay_alu instid0(VALU_DEP_1)\n" GDP_ASM_DECAY_G("1", ge, go) \
        "s_delay_alu instid0(VALU_DEP_3)\n" \
        "v_fmac_f32_e32 v[" #x "], v[64], v[98+16*" #b "]\n" \
        GDP_ASM_PAIRS GDP_ASM_UPDATE("\\i", a, t) \
        "s_delay_alu instid0(VALU_DEP_1)\n" GDP_ASM_DECAY_G("\\i", ge, go) \
        "s_delay_alu instid0(VALU_DEP_2)\n" GDP_ASM_DOT("(\\i-1)", b, x) ".endr\n" \
        GDP_ASM_DOT_LAST(b, x)
    #define GDP_ASM_UPDATE_DOT(a, t, b, x) \
        GDP_ASM_ZERO(x) GDP_ASM_UPDATE("0", a, t) GDP_ASM_UPDATE("1", a, t) GDP_ASM_DOT_FIRST(b, x) \
        GDP_ASM_PAIRS GDP_ASM_UPDATE("\\i", a, t) \
        "s_delay_alu instid0(VALU_DEP_2)\n" GDP_ASM_DOT("(\\i-1)", b, x) ".endr\n" \
        GDP_ASM_DOT_LAST(b, x)
    // lgkmcnt queue (21 ops/tok: V0=1, K0=4, V1=1, K1=4, V2=1, COEF=2, K2=4, K3=4):
    //   wait0: after COEF(t) -> K2(t)+K3(t) = 8 remaining (both loop and last).
    //   wait2: after K2(t)   -> K3(t)+V0+K0+V1 = 4+1+4+1 = 10 (loop), 4 (last).
    //   wait3: after K3(t)   -> V0+K0+V1+K1+V2+COEF = 1+4+1+4+1+2 = 13 (loop), 0 (last).
    #define GDP_ASM_TOKEN(wait0, wait2, wait3, next0, next1, next2, next3) \
        "s_waitcnt lgkmcnt(" wait0 ")\n" \
        GDP_ASM_DECAY_DOT(42) GDP_ASM_FACTOR(0, 42, 42) next0 \
        GDP_ASM_UPDATE_DECAY_DOT(0, 42, 1, 40, 54, 44) GDP_ASM_SUM(40) GDP_ASM_FACTOR(1, 40, 42) next1 \
        "s_waitcnt lgkmcnt(" wait2 ")\n" \
        GDP_ASM_UPDATE_DECAY_DOT(1, 42, 2, 40, 55, 44) GDP_ASM_SUM(40) GDP_ASM_FACTOR(2, 40, 40) next2 \
        "s_waitcnt lgkmcnt(" wait3 ")\n" \
        GDP_ASM_UPDATE_DOT(2, 40, 3, 42) next3 GDP_ASM_SUM(42) \
        "s_delay_alu instid0(VALU_DEP_1)\n" \
        "v_dual_mul_f32 v42, %[scale], v42 :: v_dual_mul_f32 v43, %[scale], v43\n" \
        "s_mov_b32 exec_lo, %[writers]\n" \
        "global_store_b64 %[column], v[42:43], s[40:41]\n" \
        "s_mov_b32 exec_lo, -1\n" \
        "s_add_u32 s40, s40, %[stride]\n" \
        "s_addc_u32 s41, s41, 0\n"

    if (n_tok > 0u) {
        float * out_base = out_p + ((u64)seq * nt * H + h) * 128u + j0 + (u64)2u * H * 128u;
        const u64 y_stride = (u64)3u * H * 128u;
        const u32 y_stride_b = (u32)(y_stride * 4u);
        const u32 column = jb * 4u;
        GDP_ASM_LOAD_STAGE_(0u);
        GDP_ASM_STORE_STAGE_(0u);
        if (n_tok > 8u) GDP_ASM_LOAD_STAGE_(8u);
        GDP_ASM_BARRIER_();
        u32 buf = 0u;
        for (u32 t0 = 0u; t0 < n_tok; t0 += 8u, buf ^= 1u) {
            if (t0 + 8u < n_tok) GDP_ASM_STORE_STAGE_(buf ^ 1u);
            if (t0 + 16u < n_tok) GDP_ASM_LOAD_STAGE_(t0 + 16u);
            u32 cnt = (n_tok - t0 < 8u) ? (n_tok - t0) : 8u;
            float * out_tok = out_base + (u64)t0 * y_stride;
            u32 a_keys = (u32)(__UINTPTR_TYPE__)(&lds_st[buf].kq[0][0][sub]);
            u32 a_v    = (u32)(__UINTPTR_TYPE__)(&lds_st[buf].v[0][0][jb]);
            u32 a_coef = (u32)(__UINTPTR_TYPE__)(&lds_st[buf].coef[0][0]);
            gdp_v16f_ small;
            gdp_v32f_ k01, k23;
            __asm__ volatile(
                GDP_ASM_LOAD_V(0, "0") GDP_ASM_LOAD_KEYS(0, "0")
                GDP_ASM_LOAD_V(1, "0") GDP_ASM_LOAD_KEYS(1, "0")
                GDP_ASM_LOAD_V(2, "0") GDP_ASM_LOAD_COEF("0")
                GDP_ASM_LOAD_KEYS(2, "0") GDP_ASM_LOAD_KEYS(3, "0")
                "s_cmp_eq_u32 %[n], 1\n"
                "s_cbranch_scc1 .Lgdp_last%=\n"
                ".Lgdp_token%=:\n"
                GDP_ASM_TOKEN("8", "10", "13",
                              GDP_ASM_LOAD_V(0, "1"),
                              GDP_ASM_LOAD_KEYS(0, "1") GDP_ASM_LOAD_V(1, "1"),
                              GDP_ASM_LOAD_KEYS(1, "1") GDP_ASM_LOAD_V(2, "1") GDP_ASM_LOAD_COEF("1"),
                              GDP_ASM_LOAD_KEYS(2, "1") GDP_ASM_LOAD_KEYS(3, "1"))
                "v_add_nc_u32_e32 %[keys], 2048, %[keys]\n"
                "v_add_nc_u32_e32 %[v], 384, %[v]\n"
                "v_add_nc_u32_e32 %[coef], 32, %[coef]\n"
                "s_add_i32 %[n], %[n], -1\n"
                "s_cmp_gt_i32 %[n], 1\n"
                "s_cbranch_scc1 .Lgdp_token%=\n"
                ".Lgdp_last%=:\n"
                GDP_ASM_TOKEN("8", "4", "0", "", "", "", "")
                : "+{v[64:95]}"(s), "=&{v[40:55]}"(small), "=&{v[98:129]}"(k01),
                  "=&{v[130:161]}"(k23), "+{s[40:41]}"(out_tok), [n] "+s"(cnt),
                  [keys] "+v"(a_keys), [v] "+v"(a_v), [coef] "+v"(a_coef)
                : [column] "v"(column),
                  [stride] "s"(y_stride_b),
                  [writers] "s"(0x01010101u),
                  [scale] "s"(qscale)
                : "memory", "scc");
            GDP_ASM_BARRIER_();
        }
    }

    #undef GDP_ASM_TOKEN
    #undef GDP_ASM_UPDATE_DOT
    #undef GDP_ASM_UPDATE
    #undef GDP_ASM_UPDATE_DECAY_DOT
    #undef GDP_ASM_DECAY_DOT
    #undef GDP_ASM_DECAY_G
    #undef GDP_ASM_FACTOR
    #undef GDP_ASM_SUM
    #undef GDP_ASM_DOT_LAST
    #undef GDP_ASM_DOT
    #undef GDP_ASM_DOT_FIRST
    #undef GDP_ASM_ZERO
    #undef GDP_ASM_LOAD_COEF
    #undef GDP_ASM_LOAD_V
    #undef GDP_ASM_LOAD_KEYS
    #undef GDP_ASM_PAIRS
    #undef GDP_ASM_BARRIER_
    #undef GDP_ASM_STORE_STAGE_
    #undef GDP_ASM_LOAD_STAGE_
    #undef GDP_ASM_L2_NORM_

    // Store active state rows [0..63] and zero padded state rows [64..127]
    {
        __attribute__((address_space(1))) f32x4 * dr0 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)row0 * 128u);
        __attribute__((address_space(1))) f32x4 * dr1 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)row1 * 128u);
        dr0[kbase_f + 0u] = (f32x4){s[0],  s[1],  s[2],  s[3]};
        dr0[kbase_f + 1u] = (f32x4){s[4],  s[5],  s[6],  s[7]};
        dr0[kbase_f + 2u] = (f32x4){s[8],  s[9],  s[10], s[11]};
        dr0[kbase_f + 3u] = (f32x4){s[12], s[13], s[14], s[15]};
        dr1[kbase_f + 0u] = (f32x4){s[16], s[17], s[18], s[19]};
        dr1[kbase_f + 1u] = (f32x4){s[20], s[21], s[22], s[23]};
        dr1[kbase_f + 2u] = (f32x4){s[24], s[25], s[26], s[27]};
        dr1[kbase_f + 3u] = (f32x4){s[28], s[29], s[30], s[31]};
        const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
        __attribute__((address_space(1))) f32x4 * zr0 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(row0 + 64u) * 128u);
        __attribute__((address_space(1))) f32x4 * zr1 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(row1 + 64u) * 128u);
        zr0[kbase_f + 0u] = z4; zr0[kbase_f + 1u] = z4; zr0[kbase_f + 2u] = z4; zr0[kbase_f + 3u] = z4;
        zr1[kbase_f + 0u] = z4; zr1[kbase_f + 1u] = z4; zr1[kbase_f + 2u] = z4; zr1[kbase_f + 3u] = z4;
    }
    return;
"""

def _emit_gdn_wmma_c64_kernels():
    # Radiance libhalo-style BT=64 FP16-WMMA chunked GDN prefill for S=128 (0 spills, 100% generic):
    #   Pass 1: k_gdn_kkt_solve_c64  (128 thr, 17.5 KiB LDS) -> FP16 A_out[ns, H, nt, 64]
    #   Pass 2: k_gdn_chunk_scan_c64 (256 thr, 63.1 KiB LDS) -> FP32 dst + state_dst
    helpers = r"""
static inline u16 gdn_w_f2h_(float f) {
    union { f16 h; u16 u; } v; v.h = (f16)f;
    return v.u;
}
static inline u32 gdn_w_f2h2_(float a, float b) {
    union { f16 h[2]; u32 u; } p;
    p.h[0] = (f16)a;
    p.h[1] = (f16)b;
    return p.u;
}
static inline float gdn_w_h2f_(u16 h) {
    union { f16 h; u16 u; } v; v.u = h;
    return (float)v.h;
}
static inline u32 gdn_w_xor16_u32_(u32 v) {
    u32 r, lo, hi;
    __asm__(
        "s_mov_b32 %1, 0x76543210\n\t"
        "s_mov_b32 %2, 0xfedcba98\n\t"
        "v_permlanex16_b32 %0, %3, %1, %2"
        : "=v"(r), "=&s"(lo), "=&s"(hi) : "v"(v));
    return r;
}
static inline float gdn_w_xor16_f32_(float v) {
    union { float f; u32 u; } x; x.f = v;
    x.u = gdn_w_xor16_u32_(x.u);
    return x.f;
}
static inline __attribute__((always_inline)) float gdn_w_lane_(float v, u32 src) {
    union { float f; int i; } x; x.f = v;
    x.i = __builtin_amdgcn_readlane(x.i, (int)src);
    return x.f;
}
static inline __attribute__((always_inline)) float gdn_w_opaque_(float v) {
    __asm__("" : "+v"(v));
    return v;
}
static inline __attribute__((always_inline)) f16x16 gdn_w_c_to_b_(f32x8 c, u32 hi) {
    union { u32 w[8]; f16x16 f; } out;
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        const u32 own = gdn_w_f2h2_(c[2u * p], c[2u * p + 1u]);
        const u32 oth = gdn_w_xor16_u32_(own);
        const u32 a = hi ? oth : own;
        const u32 b = hi ? own : oth;
        out.w[2u * p]      = __builtin_amdgcn_perm(b, a, 0x05040100u);
        out.w[2u * p + 1u] = __builtin_amdgcn_perm(b, a, 0x07060302u);
    }
    return out.f;
}
typedef struct {
    u16 k_s[16][136];    // 4,352 B
    u16 q_s[16][136];    // 4,352 B
    u16 kb_s[16][136];   // 4,352 B
    u16 kdT[128][16];    // 4,096 B
    float vb_s[16][132]; // 8,448 B
    u16 t_s[16][16];     //   512 B
    u16 p_s[16][16];     //   512 B
    float g_s[16];       //    64 B
    float bt_s[16];      //    64 B
} gdn_b16_lds_t;         // 26,752 B (overlays 64,512 B s!)
typedef struct {
    u16 k_s[16][136];    // 4,352 B
    u16 q_s[16][136];    // 4,352 B
    u16 kb_s[16][136];   // 4,352 B
    u16 kdT[128][24];    // 6,144 B (48 B stride cuts 8-way ds_write_b16 bank conflicts)
    float vb_s[16][132]; // 8,448 B
    u16 t_s[16][16];     //   512 B
    u16 p_s[16][16];     //   512 B
    float g_s[2][16];    //   128 B (double-buffered for next-chunk g/beta overlap)
    float bt_s[2][16];   //   128 B
} gdn_b16p_lds_t;        // 28,928 B (< 32 KiB -> 2 WGs/CU!)
static inline f16x16 gdn_w_frag_lds_(const __attribute__((address_space(3))) u16 * p) {
    union { u32x4 w[2]; f16x16 f; } u;
    u.w[0] = ((const __attribute__((address_space(3))) u32x4 *)p)[0];
    u.w[1] = ((const __attribute__((address_space(3))) u32x4 *)p)[1];
    return u.f;
}
static inline f16x16 gdn_w_frag_lds_off_(const __attribute__((address_space(3))) u8 * sb, u32 off) {
    return gdn_w_frag_lds_((const __attribute__((address_space(3))) u16 *)(sb + off));
}
static inline f16x16 gdn_w_frag_lds_t_(const __attribute__((address_space(3))) u16 * src, u32 pitch, u32 base, u32 kbase, u32 lane) {
    const u32 idx = base + (lane & 15u);
    union { u16 h[16]; f16x16 f; } u;
    #pragma unroll
    for (u32 e = 0u; e < 16u; ++e) u.h[e] = src[(kbase + e) * pitch + idx];
    return u.f;
}
static inline f16x16 gdn_w_frag_glob_(const u16 * p) {
    union { u32x4 w[2]; f16x16 f; } u;
    u.w[0] = ((const u32x4 *)p)[0];
    u.w[1] = ((const u32x4 *)p)[1];
    return u.f;
}
static inline u32x4 gdn_w_acc_pack_x_(const float v[8], u32 lane) {
    const bool hi = (lane >> 4) != 0u;
    u32 p[4];
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) p[i] = gdn_w_f2h2_(v[2u * i], v[2u * i + 1u]);
    const u32 k0 = hi ? p[2] : p[0], k1 = hi ? p[3] : p[1];
    const u32 g0 = gdn_w_xor16_u32_(hi ? p[0] : p[2]);
    const u32 g1 = gdn_w_xor16_u32_(hi ? p[1] : p[3]);
    const u32 sl = hi ? 0x01000504u : 0x05040100u;
    const u32 sh = hi ? 0x03020706u : 0x07060302u;
    return (u32x4){
        __builtin_amdgcn_perm(g0, k0, sl), __builtin_amdgcn_perm(g0, k0, sh),
        __builtin_amdgcn_perm(g1, k1, sl), __builtin_amdgcn_perm(g1, k1, sh)
    };
}
static inline void gdn_w_acc_st_lds_f8_(__attribute__((address_space(3))) u16 * dst, const float v[8], u32 lane) {
    const u32x4 w = gdn_w_acc_pack_x_(v, lane);
    *(__attribute__((address_space(3))) u32x2 *)(dst)      = (u32x2){w[0], w[1]};
    *(__attribute__((address_space(3))) u32x2 *)(dst + 4u) = (u32x2){w[2], w[3]};
}
static inline void gdn_w_acc_st_lds_v8_(__attribute__((address_space(3))) u16 * dst, f32x8 v, u32 lane) {
    float s[8] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    gdn_w_acc_st_lds_f8_(dst, s, lane);
}
static inline void gdn_w_kkt_tile_(u32 ti, u32 * mt, u32 * nt) {
    u32 m = 0u, n = ti;
    while (n >= 4u - m) { n -= (4u - m); ++m; }
    *mt = m; *nt = n + m;
}
#define GDN_W_BARRIER_() do { __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); } while (0)
#define GDN_W_LDSOPAQUE_(x) __asm__("" : "+v"(x))
"""

    kkt_params = [
        "const u8 * k", "const u8 * g", "const u8 * beta", "u16 * A_out",
        "u32 H", "u32 nt", "u32 ns", "u32 nek1", "u32 rk3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "float k_eps", "float k_sc", "u32 fast_mode",
    ]
    kkt_body = r"""
    const u32 ci  = WG_X();
    const u32 hg  = WG_Y();
    const u32 seq = WG_Z();
    const u32 c0  = ci * 64u;
    if (c0 >= nt || hg >= nek1 || seq >= ns) return;
    const u32 rows = (c0 + 64u <= nt) ? 64u : (nt - c0);
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lo   = lane & 15u;
    const u32 hi   = lane >> 4;

    __attribute__((address_space(3), aligned(16))) static union {
        u16 K[64][136]; // 17,408 B
        struct {
            u16 A[64][72];   // 9,216 B
            u16 TMP[32][40]; // 2,560 B
        } s;
    } lds_u;
    __attribute__((address_space(3), aligned(16))) static float lds_gb[64];
    __attribute__((address_space(3), aligned(16))) static float lds_bt[64];

    // 1. Stage K[64][128] FP32 -> BF16 into lds_u.K (with optional fused K L2-norm & 4D strided K)
    const u32 r_val = (((fast_mode >> 16) & 0xfu) >= 2u) ? ((fast_mode >> 16) & 0xfu) : 0u;
    const bool k4d  = (r_val != 0u) && (ns == 1u) && (((fast_mode >> 22) & 1u) != 0u);
    const bool has_k_l2 = (k_sc != 0.0f);
    const u32 ik3 = seq / rk3;
    const u8 * k_seq = k + (u64)ik3 * k_nb3 + (u64)hg * k_nb1;
    #pragma unroll
    for (u32 u = 0u; u < 16u; ++u) {
        const u32 r = wid + u * 4u;
        u32x2 pk = {0u, 0u};
        if (r < rows) {
            const u32 t = c0 + r;
            const u8 * kp = k4d
                ? (k_seq + (u64)(t / r_val) * k_nb3 + (u64)(t % r_val) * k_nb2)
                : (k_seq + (u64)t * k_nb2);
            f32x4 kv = *(const f32x4 *)(kp + lane * 16u);
            if (has_k_l2) {
                float ksq = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
                const float km = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                kv *= km;
            }
            pk = (u32x2){gdn_w_f2h2_(kv[0], kv[1]), gdn_w_f2h2_(kv[2], kv[3])};
        }
        *(__attribute__((address_space(3))) u32x2 *)(&lds_u.K[r][lane * 4u]) = pk;
    }
    GDN_W_BARRIER_();

    // 2. Upper-triangular Gram P = K @ K^T (10 tiles of 16x16 across 4 warps -> <= 3 tiles/warp)
    f32x8 P[3];
    #pragma unroll
    for (u32 t = 0u; t < 3u; ++t) P[t] = (f32x8){0,0,0,0,0,0,0,0};
    #pragma unroll
    for (u32 t = 0u; t < 3u; ++t) {
        const u32 ti = wid + t * 4u;
        if (ti < 10u) {
            u32 mt, nt_t; gdn_w_kkt_tile_(ti, &mt, &nt_t);
            const __attribute__((address_space(3))) u16 * pm = &lds_u.K[mt * 16u + lo][0];
            const __attribute__((address_space(3))) u16 * pn = &lds_u.K[nt_t * 16u + lo][0];
            #pragma unroll
            for (u32 sk = 0u; sk < 8u; ++sk) {
                P[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    gdn_w_frag_lds_(pm + sk * 16u), gdn_w_frag_lds_(pn + sk * 16u), P[t]);
            }
        }
    }
    GDN_W_BARRIER_();

    // Zero A once (upper triangle stays 0 across all v-heads)
    for (u32 i = tid; i < (64u * 72u) / 8u; i += 128u) {
        ((__attribute__((address_space(3))) u32x4 *)&lds_u.s.A[0][0])[i] = (u32x4){0u, 0u, 0u, 0u};
    }

    const u32 hg_ratio = H / nek1;
    for (u32 hh = 0u; hh < hg_ratio; ++hh) {
        const u32 hv = hg + hh * nek1;
        const u8 * g_seq = g + (u64)seq * g_nb3 + (u64)hv * g_nb1;
        const u8 * b_seq = beta + (u64)seq * b_nb3 + (u64)hv * b_nb1;

        // Per-head inclusive 64-elem prefix sum of g & load beta (warp 0, 2 elems/lane)
        if (wid == 0u) {
            const u32 i0 = lane * 2u, i1 = i0 + 1u;
            const float g0 = (i0 < rows) ? *(const float *)(g_seq + (u64)(c0 + i0) * g_nb2) : 0.0f;
            const float g1 = (i1 < rows) ? *(const float *)(g_seq + (u64)(c0 + i1) * g_nb2) : 0.0f;
            const float b0 = (i0 < rows) ? *(const float *)(b_seq + (u64)(c0 + i0) * b_nb2) : 0.0f;
            const float b1 = (i1 < rows) ? *(const float *)(b_seq + (u64)(c0 + i1) * b_nb2) : 0.0f;
            lds_bt[i0] = b0;
            lds_bt[i1] = b1;
            float psum = g0 + g1;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1) {
                union { float f; u32 u; } gu, pu; gu.f = psum;
                const u32 src_l = (lane >= off) ? (lane - off) : lane;
                pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
                if (lane >= off) psum += pu.f;
            }
            union { float f; u32 u; } pru; pru.f = psum;
            pru.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane > 0u ? (lane - 1u) : 0u) * 4u), (int)pru.u);
            const float prev = (lane > 0u) ? pru.f : 0.0f;
            lds_gb[i0] = prev + g0;
            lds_gb[i1] = prev + g0 + g1;
        }
        GDN_W_BARRIER_();

        // Scale, mask and place strictly lower half of A
        #pragma unroll
        for (u32 t = 0u; t < 3u; ++t) {
            const u32 ti = wid + t * 4u;
            if (ti < 10u) {
                u32 mt, nt_t; gdn_w_kkt_tile_(ti, &mt, &nt_t);
                const u32 i = nt_t * 16u + lo;
                const u32 j0 = mt * 16u + 8u * hi;
                const bool live = (i < rows);
                const float bi = live ? lds_bt[i] : 0.0f;
                const float gi = live ? lds_gb[i] : 0.0f;
                float vv[8];
                #pragma unroll
                for (u32 e = 0u; e < 8u; ++e) {
                    const u32 j = mt * 16u + 2u * e + hi;
                    vv[e] = (live && i > j && j < rows) ? (bi * fast_expf_(gi - lds_gb[j]) * P[t][e]) : 0.0f;
                }
                gdn_w_acc_st_lds_f8_(&lds_u.s.A[i][j0], vv, lane);
            }
        }
        GDN_W_BARRIER_();

        // Step 1: Four 16x16 diagonal blocks by exact FP32 forward substitution
        {
            const u32 b0 = wid * 16u;
            float d[16];
            #pragma unroll
            for (u32 i = 0u; i < 16u; ++i) {
                float acc = 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < 16u; ++j) {
                    if (j < i) acc += gdn_w_h2f_(lds_u.s.A[b0 + i][b0 + j]) * d[j];
                }
                d[i] = ((lo == i) ? 1.0f : 0.0f) - acc;
            }
            if (lane < 16u) {
                #pragma unroll
                for (u32 i = 0u; i < 16u; ++i) lds_u.s.A[b0 + i][b0 + lo] = gdn_w_f2h_(d[i]);
            }
        }
        GDN_W_BARRIER_();

        // Step 2: Two 32-merges: M10 = -D1 A10 D0
        if (wid < 2u) {
            const u32 r0 = wid * 32u;
            f32x8 X = {0,0,0,0,0,0,0,0};
            X = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                gdn_w_frag_lds_(&lds_u.s.A[r0 + 16u + lo][r0]),
                gdn_w_frag_lds_t_(&lds_u.s.A[0][0], 72u, r0, r0, lane), X);
            gdn_w_acc_st_lds_v8_(&lds_u.s.TMP[wid * 16u + lo][8u * hi], X, lane);
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            f32x8 Y = {0,0,0,0,0,0,0,0};
            Y = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                gdn_w_frag_lds_(&lds_u.s.TMP[wid * 16u + lo][0]),
                gdn_w_frag_lds_(&lds_u.s.A[r0 + 16u + lo][r0 + 16u]), Y);
            float yv[8];
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) yv[e] = -Y[e];
            gdn_w_acc_st_lds_f8_(&lds_u.s.A[r0 + 16u + lo][r0 + 8u * hi], yv, lane);
        }
        GDN_W_BARRIER_();

        // Step 3: 64-merge: M[32:,:32] = -Q^-1 (R P^-1)
        {
            const u32 mt = wid >> 1, nt_t = wid & 1u;
            f32x8 Y = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (u32 sk = 0u; sk < 2u; ++sk) {
                Y = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    gdn_w_frag_lds_(&lds_u.s.A[32u + mt * 16u + lo][sk * 16u]),
                    gdn_w_frag_lds_t_(&lds_u.s.A[0][0], 72u, nt_t * 16u, sk * 16u, lane), Y);
            }
            gdn_w_acc_st_lds_v8_(&lds_u.s.TMP[nt_t * 16u + lo][mt * 16u + 8u * hi], Y, lane);
            GDN_W_BARRIER_();
            f32x8 Z = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (u32 sk = 0u; sk < 2u; ++sk) {
                Z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    gdn_w_frag_lds_(&lds_u.s.TMP[nt_t * 16u + lo][sk * 16u]),
                    gdn_w_frag_lds_(&lds_u.s.A[32u + mt * 16u + lo][32u + sk * 16u]), Z);
            }
            float zv[8];
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) zv[e] = -Z[e];
            gdn_w_acc_st_lds_f8_(&lds_u.s.A[32u + mt * 16u + lo][nt_t * 16u + 8u * hi], zv, lane);
            GDN_W_BARRIER_();
        }

        // Store A_out[seq, hv, c0..c0+rows-1, 0..63] (contiguous BF16, 16-byte stores)
        u16 * op = A_out + (((u64)seq * H + hv) * nt + c0) * 64u;
        const u32 c8 = (tid & 7u) * 8u;
        for (u32 r = tid >> 3; r < rows; r += 16u) {
            *(u32x4 *)(op + (u64)r * 64u + c8) = *(const __attribute__((address_space(3))) u32x4 *)(&lds_u.s.A[r][c8]);
        }
        if (hh + 1u < hg_ratio) GDN_W_BARRIER_();
    }
"""

    cs_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * g", "const u8 * beta", "const float * state_in",
        "u8 * dst", "float * state_dst", "const u16 * A_in",
        "u32 H", "u32 nt", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
        "u64 state_seq_stride",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "float q_eps", "float q_sc", "float k_eps", "float k_sc", "u32 kfd_slc",
        "u32 fast_mode",
    ]
    cs_body = r"""
    const u32 bv  = WG_X();
    const u32 h   = WG_Y();
    const u32 seq = WG_Z();
    (void)kfd_slc;
    if (bv >= 2u || h >= H || seq >= ns) return;
    const u32 v0   = bv * 64u;
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 w    = uni_u32_(tid >> 5);
    const u32 lo   = lane & 15u;
    const u32 hi   = lane >> 4;

    const u64 attn_elems = (u64)128u * H * nt * ns;
    float * out_p = (float *)dst;
    float * s_out = state_dst ? (state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
                              : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    const float * s_in_f = state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;

    const u32 v_valid_raw = (fast_mode >> 8) & 0xffu;
    const u32 v_valid = (v_valid_raw && ((v_valid_raw & 15u) == 0u)) ? v_valid_raw : 128u;
    const bool out_v_only = ((fast_mode >> 20) & 1u) != 0u;
    const bool out_q_only = ((fast_mode >> 21) & 1u) != 0u;
    const u32 r_val = (((fast_mode >> 16) & 0xfu) >= 2u) ? ((fast_mode >> 16) & 0xfu) : 0u;
    const bool k4d = (r_val != 0u) && (ns == 1u) && (((fast_mode >> 22) & 1u) != 0u);
    const bool v4d = (r_val != 0u) && (ns == 1u) && (((fast_mode >> 23) & 1u) != 0u);

    // Early exit when this 64-row V-block is entirely >= v_valid (100% WG-uniform)
    if (v0 >= v_valid) {
        const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
        float * s_out_v = s_out + (u64)v0 * 128u;
        #pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            *(f32x4 *)(s_out_v + (u64)(w + 8u * u) * 128u + lane * 4u) = z4;
        }
        if (!out_v_only) {
            float * o_seq = out_p + ((u64)seq * nt * H + h) * 128u + v0;
            const u32 r_t = tid >> 4;
            const u32 c4  = (tid & 15u) * 4u;
            for (u32 t = r_t; t < nt; t += 16u) {
                *(f32x4 *)(o_seq + (u64)t * H * 128u + c4) = z4;
            }
        }
        return;
    }

    // 63.1 KiB LDS (64,632 B <= 65,536 B): Q overlays A+W, KT overlays S, F[64][132] overlays s
    __attribute__((address_space(3), aligned(16))) static struct {
        u16 k[64][136];              // 17,408 B
        union {
            struct {
                u16 A[64][72];       //  9,216 B
                u16 W[64][72];       //  9,216 B
            } aw;                    // 18,432 B
            u16 Q[64][136];          // 17,408 B
        } u1;
        union {
            u16 S[64][136];          // 17,408 B
            u16 KT[128][72];         // 18,432 B
        } u2;
        u16 D[64][72];               //  9,216 B
        float ge[64], gv[64], gg[64], bt[64]; // 1,024 B
    } s;
    __attribute__((address_space(3), aligned(8))) static u64 lds_meta[15];

    {
        const u32 iq1 = h % neq1;
        const u32 ik1 = h % nek1;
        const u32 iq3 = seq / rq3;
        const u32 ik3 = seq / rk3;
        if (tid == 0u) {
            lds_meta[0]  = (u64)(q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1);
            lds_meta[1]  = q_nb2;
            lds_meta[2]  = (u64)(k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1);
            lds_meta[3]  = k_nb2;
            lds_meta[4]  = k_nb3;
            lds_meta[5]  = (u64)(v + (u64)seq * v_nb3 + (u64)h * v_nb1);
            lds_meta[6]  = v_nb2;
            lds_meta[7]  = v_nb3;
            lds_meta[8]  = (u64)(g + (u64)seq * g_nb3 + (u64)h * g_nb1);
            lds_meta[9]  = g_nb2;
            lds_meta[10] = (u64)(beta + (u64)seq * b_nb3 + (u64)h * b_nb1);
            lds_meta[11] = b_nb2;
            lds_meta[12] = (u64)(out_p + ((u64)seq * nt * H + h) * 128u + v0);
            lds_meta[13] = (u64)(A_in + ((u64)seq * H + h) * nt * 64u);
            lds_meta[14] = (u64)s_out;
        }
    }
    // Pack all loop-live flags into 1 SGPR (fm_flags):
    //   bits 0..3: r_val, bit 4: out_v_only, bit 5: out_q_only, bit 6: k4d, bit 7: v4d, bits 8..15: v_valid
    const u32 fm_flags = r_val
        | (out_v_only ? 16u : 0u)
        | (out_q_only ? 32u : 0u)
        | (k4d ? 64u : 0u)
        | (v4d ? 128u : 0u)
        | ((v_valid & 0xffu) << 8);
    const bool has_q_l2 = (q_sc != 0.0f);
    const bool has_k_l2 = (k_sc != 0.0f);
    const float scale = 0.08838834764831845f;
    const float lgs   = -2.426015131959808f; // logf(1 / sqrt(128))

    // Wave 15: Single-launch BT=16 register-resident WMMA GDN prefill (fast_mode & (1u << 24)).
    // Grid: (1, H, ns), Block: 256 (8 waves x 16 V-cols/wave = all 128 V-cols, ZERO A_buf, ZERO S->LDS).
    if ((fast_mode & (1u << 24)) != 0u) {
        GDN_W_BARRIER_();
        __attribute__((address_space(3))) gdn_b16_lds_t * const b16 =
            (__attribute__((address_space(3))) gdn_b16_lds_t *)&s;
        const u32 dv0 = w * 16u;
        // Load initial FP32 state S[8] (GGML layout: state[seq, h, v, k] -> S[t][r] = state[dv0+lo, 16*t+2*r+hi])
        f32x8 S[8];
        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                S[t][r] = s_in_f[(u64)(dv0 + lo) * 128u + (16u * t + 2u * r + hi)];
            }
        }
        const u8 * const q_base = (const u8 *)lds_meta[0] + lane * 16u;
        const u64 q_s2 = lds_meta[1];
        const u8 * const k_base = (const u8 *)lds_meta[2] + lane * 16u;
        const u64 k_s2 = lds_meta[3];
        const u8 * const v_base = (const u8 *)lds_meta[5] + lane * 16u;
        const u64 v_s2 = lds_meta[6];
        const u8 * const g_base = (const u8 *)lds_meta[8];
        const u64 g_s2 = lds_meta[9];
        const u8 * const b_base = (const u8 *)lds_meta[10];
        const u64 b_s2 = lds_meta[11];
        float * const out_seq = (float *)lds_meta[12];
        const u64 out_t_stride = (u64)H * 128u;
        const bool use_nt_vo = ((u64)nt * out_t_stride >= 6291456ull);

        #pragma clang loop unroll(disable)
        for (u32 c0 = 0u; c0 < nt; c0 += 16u) {
            const u32 nval = (c0 + 16u <= nt) ? 16u : (nt - c0);
            // 1. Load Q, K, V (2 rows/wave, 4 floats/lane = 128 dims) + fuse L2-norm + prefix-sum g/beta
            f32x4 qv[2], kv[2], vv[2];
            #pragma unroll
            for (u32 u = 0u; u < 2u; ++u) {
                const u32 r = w + u * 8u;
                if (r < nval) {
                    const u32 t = c0 + r;
                    f32x4 ql = *(const f32x4 *)(q_base + (u64)t * q_s2);
                    if (has_q_l2) {
                        const float qsq = ql[0]*ql[0] + ql[1]*ql[1] + ql[2]*ql[2] + ql[3]*ql[3];
                        ql *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc * scale, q_eps));
                    } else {
                        ql *= scale;
                    }
                    f32x4 kl = *(const f32x4 *)(k_base + (u64)t * k_s2);
                    if (has_k_l2) {
                        const float ksq = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2] + kl[3]*kl[3];
                        kl *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                    }
                    qv[u] = ql;
                    kv[u] = kl;
                    if (use_nt_vo) {
                        __amdgpu_buffer_rsrc_t rv_r = __builtin_amdgcn_make_buffer_rsrc(
                            (__attribute__((address_space(1))) void *)(u64)((const u8 *)lds_meta[5] + (u64)t * v_s2),
                            (short)0, 512, 0x31004000u);
                        typedef int gdn_i32x4 __attribute__((ext_vector_type(4)));
                        union { gdn_i32x4 iv; f32x4 fv; } vu;
                        vu.iv = __builtin_amdgcn_raw_buffer_load_b128(rv_r, (int)(lane * 16u), 0, 4);
                        vv[u] = vu.fv;
                    } else {
                        vv[u] = *(const f32x4 *)(v_base + (u64)t * v_s2);
                    }
                } else {
                    qv[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
                    kv[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
                    vv[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            if (w == 0u && lane < 16u) {
                float G = (lane < nval) ? *(const float *)(g_base + (u64)(c0 + lane) * g_s2) : 0.0f;
                const float bv = (lane < nval) ? *(const float *)(b_base + (u64)(c0 + lane) * b_s2) : 0.0f;
                #pragma unroll
                for (u32 o = 1u; o < 16u; o <<= 1) {
                    union { float f; u32 u; } gu, pu; gu.f = G;
                    const u32 src_l = (lane >= o) ? (lane - o) : lane;
                    pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
                    if (lane >= o) G += pu.f;
                }
                b16->g_s[lane]  = G;
                b16->bt_s[lane] = bv;
            }
            GDN_W_BARRIER_();
            // 2. Stage k_s, q_s, kb_s, kdT, vb_s into LDS
            {
                const float g_last = b16->g_s[15];
                #pragma unroll
                for (u32 u = 0u; u < 2u; ++u) {
                    const u32 r = w + u * 8u;
                    const float bv = b16->bt_s[r];
                    const float gr = b16->g_s[r];
                    const float eg = fast_expf_(gr);
                    const float ed = (r < nval) ? fast_expf_(g_last - gr) : 0.0f;
                    const float be = bv * eg;
                    *(__attribute__((address_space(3))) u32x2 *)(&b16->k_s[r][lane * 4u]) =
                        (u32x2){gdn_w_f2h2_(kv[u][0], kv[u][1]), gdn_w_f2h2_(kv[u][2], kv[u][3])};
                    *(__attribute__((address_space(3))) u32x2 *)(&b16->q_s[r][lane * 4u]) =
                        (u32x2){gdn_w_f2h2_(qv[u][0], qv[u][1]), gdn_w_f2h2_(qv[u][2], qv[u][3])};
                    *(__attribute__((address_space(3))) u32x2 *)(&b16->kb_s[r][lane * 4u]) =
                        (u32x2){gdn_w_f2h2_(kv[u][0] * be, kv[u][1] * be), gdn_w_f2h2_(kv[u][2] * be, kv[u][3] * be)};
                    *(__attribute__((address_space(3))) f32x4 *)(&b16->vb_s[r][lane * 4u]) = vv[u] * bv;
                    #pragma unroll
                    for (u32 e = 0u; e < 4u; ++e) {
                        b16->kdT[lane * 4u + e][r] = gdn_w_f2h_(kv[u][e] * ed);
                    }
                }
            }
            GDN_W_BARRIER_();
            // 3. Wave 0: T = (I - L)^-1 in F32; Wave 1: P = tril(Q K^T e^{G_i - G_j})
            if (w == 0u) {
                f32x8 c = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (u32 sk = 0u; sk < 8u; ++sk) {
                    const f16x16 kf = gdn_w_frag_lds_(&b16->k_s[lo][16u * sk]);
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, kf, c);
                }
                float Lr[8];
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    const u32 i = 2u * r + hi;
                    Lr[r] = (lo < i) ? (-b16->bt_s[i] * c[r] * fast_expf_(b16->g_s[i] - b16->g_s[lo])) : 0.0f;
                }
                float Tc[16];
                #pragma unroll
                for (u32 i = 0u; i < 16u; ++i) {
                    float acc = (i == lo) ? 1.0f : 0.0f;
                    #pragma unroll
                    for (u32 m = 0u; m < i; ++m) {
                        acc = __builtin_fmaf(gdn_w_lane_(Lr[i >> 1], m + 16u * (i & 1u)), Tc[m], acc);
                    }
                    Tc[i] = acc;
                    b16->t_s[i][lo] = gdn_w_f2h_(i < 15u ? gdn_w_opaque_(acc) : acc);
                }
            } else if (w == 1u) {
                f32x8 c = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (u32 sk = 0u; sk < 8u; ++sk) {
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        gdn_w_frag_lds_(&b16->q_s[lo][16u * sk]),
                        gdn_w_frag_lds_(&b16->k_s[lo][16u * sk]), c);
                }
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    const u32 i = 2u * r + hi;
                    b16->p_s[i][lo] = gdn_w_f2h_((lo <= i) ? (c[r] * fast_expf_(b16->g_s[i] - b16->g_s[lo])) : 0.0f);
                }
            }
            // 4. All 8 waves: Ks = kb_s @ S, Oi = q_s @ S (S stays register-resident via gdn_w_c_to_b_!)
            f32x8 Ks = {0,0,0,0,0,0,0,0}, Oi = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (u32 t = 0u; t < 8u; ++t) {
                const f16x16 sb = gdn_w_c_to_b_(S[t], hi);
                Ks = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(&b16->kb_s[lo][16u * t]), sb, Ks);
                Oi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(&b16->q_s[lo][16u * t]),  sb, Oi);
            }
            f32x8 Dm;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                Dm[r] = b16->vb_s[2u * r + hi][dv0 + lo] - Ks[r];
            }
            GDN_W_BARRIER_();
            // 5. Vn = T @ Dm; O = P @ Vn + exp(G) * Oi; S = exp(G[15]) * S + kdT @ Vn
            f32x8 Vn = {0,0,0,0,0,0,0,0};
            Vn = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                gdn_w_frag_lds_(&b16->t_s[lo][0]), gdn_w_c_to_b_(Dm, hi), Vn);
            const f16x16 vb = gdn_w_c_to_b_(Vn, hi);
            f32x8 O = {0,0,0,0,0,0,0,0};
            O = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                gdn_w_frag_lds_(&b16->p_s[lo][0]), vb, O);
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                const u32 i = 2u * r + hi;
                if (i < nval) {
                    const float oval = O[r] + fast_expf_(b16->g_s[i]) * Oi[r];
                    __attribute__((address_space(1))) float * op =
                        (__attribute__((address_space(1))) float *)(out_seq + (u64)(c0 + i) * out_t_stride + dv0 + lo);
                    *op = oval;
                }
            }
            const float eGL = fast_expf_(b16->g_s[15]);
            #pragma unroll
            for (u32 t = 0u; t < 8u; ++t) {
                S[t] *= eGL;
                S[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    gdn_w_frag_lds_(&b16->kdT[16u * t + lo][0]), vb, S[t]);
            }
            if (c0 + 16u < nt) GDN_W_BARRIER_();
        }
        // Store final FP32 state S[8] -> s_out (GGML layout: state[seq, h, v, k])
        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                s_out[(u64)(dv0 + lo) * 128u + (16u * t + 2u * r + hi)] = S[t][r];
            }
        }
        return;
    }

    // [BT=64][BV=64]: 8 waves, 2 tiles/wave (paired so waves w and w+4 balance triangular work)
    const u32 mt  = (w >> 1) ^ (w >> 2);
    const u32 ntb = ((w ^ (w >> 2)) & 1u) * 2u;
    // State tiles per wave: 2 k-tiles x 2 v-tiles = 4 x f32x8 (32 VGPRs)
    const u32 kt0 = (w >> 1) * 2u;
    const u32 vt0 = (w & 1u) * 2u;

    // 1. Load initial FP32 state h0 -> St[4] via LDS F[64][132] (coalesced f32x4)
    f32x8 St[4];
    {
        __attribute__((address_space(3))) float * F = (__attribute__((address_space(3))) float *)&s;
        const float * p = s_in_f + (u64)v0 * 128u;
        f32x4 r_st[8];
        #pragma unroll
        for (u32 u = 0u; u < 8u; ++u) r_st[u] = *(const f32x4 *)(p + (u64)(w + 8u * u) * 128u + lane * 4u);
        #pragma unroll
        for (u32 u = 0u; u < 8u; ++u) *(__attribute__((address_space(3))) f32x4 *)(F + (w + 8u * u) * 132u + lane * 4u) = r_st[u];
        GDN_W_BARRIER_();
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            const u32 v_r = (vt0 + (t & 1u)) * 16u + lo;
            const u32 k_c = (kt0 + (t >> 1)) * 16u + hi;
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) St[t][e] = F[v_r * 132u + k_c + 2u * e];
        }
        GDN_W_BARRIER_();
    }

    const __attribute__((address_space(3))) u8 * const sbase = (const __attribute__((address_space(3))) u8 *)&s;
    const u32 nchunk = (nt + 63u) >> 6;
    const u32 off_k  = (u32)((const __attribute__((address_space(3))) u8 *)&s.k[0][0]    - sbase);
    const u32 off_Q  = (u32)((const __attribute__((address_space(3))) u8 *)&s.u1.Q[0][0] - sbase);
    const u32 off_S  = (u32)((const __attribute__((address_space(3))) u8 *)&s.u2.S[0][0] - sbase);
    const u32 np_tri = (mt >= ntb) ? ((mt - ntb + 1u < 2u) ? (mt - ntb + 1u) : 2u) : 0u;

    #pragma clang loop unroll(disable)
    for (u32 ci = 0u; ci < nchunk; ++ci) {
        const u32 c0   = ci * 64u;
        const u32 nval = (c0 + 64u <= nt) ? 64u : (nt - c0);
        const u32 lim  = nval - 1u;

        // Stage BF16 state St[0..3] -> s.u2.S
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            gdn_w_acc_st_lds_v8_(&s.u2.S[(vt0 + (t & 1u)) * 16u + lo][(kt0 + (t >> 1)) * 16u + 8u * hi], St[t], lane);
        }

        // Stage Q, K, V (FP32 -> BF16, 8 warps x 8 rows/warp = 64 rows, fused Q/K L2-norm + pad/4D)
        {
            const u32 rv = fm_flags & 0xfu;
            const u32 vv_lim = (fm_flags >> 8) & 0xffu;
            const __attribute__((address_space(1))) u8 * q_base = (const __attribute__((address_space(1))) u8 *)lds_meta[0] + lane * 16u;
            const u64 q_s2    = lds_meta[1];
            const __attribute__((address_space(1))) u8 * k_base = (const __attribute__((address_space(1))) u8 *)lds_meta[2] + lane * 16u;
            const u64 k_s2    = lds_meta[3];
            const u64 k_s3    = (fm_flags & 64u) ? lds_meta[4] : 0u;
            const __attribute__((address_space(1))) u8 * v_base = (const __attribute__((address_space(1))) u8 *)lds_meta[5] + (v0 + lane * 4u) * 4u;
            const u64 v_s2    = lds_meta[6];
            const u64 v_s3    = (fm_flags & 128u) ? lds_meta[7] : 0u;
            #pragma unroll
            for (u32 u = 0u; u < 8u; ++u) {
                const u32 r = w + u * 8u;
                u32x2 pq = {0u, 0u}, pk = {0u, 0u}, pv = {0u, 0u};
                if (r < nval) {
                    const u32 t = c0 + r;
                    const bool q_live = (!rv) || ((t % rv) == (rv - 1u));
                    if (q_live) {
                        const u32 qt = rv ? (t / rv) : t;
                        f32x4 qv = *(const __attribute__((address_space(1))) f32x4 *)(q_base + (u64)qt * q_s2);
                        if (has_q_l2) {
                            float qsq = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
                            const float qm = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc, q_eps));
                            qv *= qm;
                        }
                        pq = (u32x2){gdn_w_f2h2_(qv[0], qv[1]), gdn_w_f2h2_(qv[2], qv[3])};
                    }
                    const __attribute__((address_space(1))) u8 * kp = (fm_flags & 64u)
                        ? (k_base + (u64)(t / rv) * k_s3 + (u64)(t % rv) * k_s2)
                        : (k_base + (u64)t * k_s2);
                    f32x4 kv = *(const __attribute__((address_space(1))) f32x4 *)kp;
                    if (has_k_l2) {
                        float ksq = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
                        const float km = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                        kv *= km;
                    }
                    pk = (u32x2){gdn_w_f2h2_(kv[0], kv[1]), gdn_w_f2h2_(kv[2], kv[3])};
                    if (lane < 16u && (v0 + lane * 4u) < vv_lim) {
                        const __attribute__((address_space(1))) u8 * vp = (fm_flags & 128u)
                            ? (v_base + (u64)(t / rv) * v_s3 + (u64)(t % rv) * v_s2)
                            : (v_base + (u64)t * v_s2);
                        const f32x4 vv = *(const __attribute__((address_space(1))) f32x4 *)vp;
                        pv = (u32x2){gdn_w_f2h2_(vv[0], vv[1]), gdn_w_f2h2_(vv[2], vv[3])};
                    }
                }
                *(__attribute__((address_space(3))) u32x2 *)(&s.u1.Q[r][lane * 4u]) = pq;
                *(__attribute__((address_space(3))) u32x2 *)(&s.k[r][lane * 4u])    = pk;
                if (lane < 16u) *(__attribute__((address_space(3))) u32x2 *)(&s.D[r][lane * 4u]) = pv;
            }
        }

        // In-LDS 64-elem inclusive prefix sum of g & load beta (warp 0, 2 elems/lane)
        if (w == 0u) {
            const __attribute__((address_space(1))) u8 * g_base = (const __attribute__((address_space(1))) u8 *)lds_meta[8];
            const u64 g_s2    = lds_meta[9];
            const __attribute__((address_space(1))) u8 * b_base = (const __attribute__((address_space(1))) u8 *)lds_meta[10];
            const u64 b_s2    = lds_meta[11];
            const u32 i0 = lane * 2u, i1 = i0 + 1u;
            const float g0 = (i0 < nval) ? *(const __attribute__((address_space(1))) float *)(g_base + (u64)(c0 + i0) * g_s2) : 0.0f;
            const float g1 = (i1 < nval) ? *(const __attribute__((address_space(1))) float *)(g_base + (u64)(c0 + i1) * g_s2) : 0.0f;
            const float b0 = (i0 < nval) ? *(const __attribute__((address_space(1))) float *)(b_base + (u64)(c0 + i0) * b_s2) : 0.0f;
            const float b1 = (i1 < nval) ? *(const __attribute__((address_space(1))) float *)(b_base + (u64)(c0 + i1) * b_s2) : 0.0f;
            s.bt[i0] = b0;
            s.bt[i1] = b1;
            float psum = g0 + g1;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1) {
                union { float f; u32 u; } gu, pu; gu.f = psum;
                const u32 src_l = (lane >= off) ? (lane - off) : lane;
                pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
                if (lane >= off) psum += pu.f;
            }
            union { float f; u32 u; } pru; pru.f = psum;
            pru.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane > 0u ? (lane - 1u) : 0u) * 4u), (int)pru.u);
            const float prev = (lane > 0u) ? pru.f : 0.0f;
            const float gg0 = prev + g0;
            const float gg1 = prev + g0 + g1;
            // Broadcast gl = gg[lim] = psum of lane 31 (since g=0 for i >= nval!)
            union { float f; u32 u; } glu; glu.f = psum;
            glu.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)glu.u);
            const float gl = glu.f;
            s.gg[i0] = gg0; s.gg[i1] = gg1;
            s.ge[i0] = fast_expf_(gg0); s.ge[i1] = fast_expf_(gg1);
            s.gv[i0] = (i0 < nval) ? fast_expf_(gl - gg0) : 0.0f;
            s.gv[i1] = (i1 < nval) ? fast_expf_(gl - gg1) : 0.0f;
        }
        GDN_W_BARRIER_(); // (1)

        // 2. Main loop: U = K@S, O^T = S@Q^T, P^T = K@Q^T (all 3 operands from LDS!)
        f32x8 O[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        f32x8 u[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        f32x8 p[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        {
            u32 okm = off_k + (mt * 16u + lo) * 136u * 2u;
            u32 oqm = off_Q + (mt * 16u + lo) * 136u * 2u;
            u32 oSn = off_S + (ntb * 16u + lo) * 136u * 2u;
            u32 okn = off_k + (ntb * 16u + lo) * 136u * 2u;
            GDN_W_LDSOPAQUE_(okm); GDN_W_LDSOPAQUE_(oqm);
            GDN_W_LDSOPAQUE_(oSn); GDN_W_LDSOPAQUE_(okn);
            #pragma unroll
            for (u32 sk = 0u; sk < 8u; ++sk) {
                const u32 ko = sk * 32u;
                const f16x16 ak = gdn_w_frag_lds_off_(sbase, okm + ko);
                const f16x16 aq = gdn_w_frag_lds_off_(sbase, oqm + ko);
                #pragma unroll
                for (u32 i = 0u; i < 2u; ++i) {
                    const f16x16 b = gdn_w_frag_lds_off_(sbase, oSn + i * (16u * 136u * 2u) + ko);
                    u[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, b, u[i]);
                    O[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, aq, O[i]);
                    if (i < np_tri) {
                        p[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                            gdn_w_frag_lds_off_(sbase, okn + i * (16u * 136u * 2u) + ko), aq, p[i]);
                    }
                }
            }
        }
        {
            const float g_o = scale * s.ge[mt * 16u + lo];
            O[0] *= g_o; O[1] *= g_o;
        }
        // Prefetch A_in fragments from HBM ahead of barrier (1b) + W/sA epilogue
        f16x16 af[4];
        {
            const u32 ar = (mt * 16u + lo <= lim) ? (mt * 16u + lo) : lim;
            const __attribute__((address_space(1))) u16 * ap = (const __attribute__((address_space(1))) u16 *)lds_meta[13] + (u64)(c0 + ar) * 64u;
            #pragma unroll
            for (u32 sk = 0u; sk < 4u; ++sk) af[sk] = gdn_w_frag_glob_(ap + sk * 16u);
        }
        GDN_W_BARRIER_(); // (1b) retire s.u1.Q reads before s.u1.aw.{W,A} overwrite s.u1

        // 3. W = beta * (V - ge * U) -> s.u1.aw.W
        {
            const __attribute__((address_space(3))) u16 * dv = &s.D[mt * 16u + hi][ntb * 16u + lo];
            const __attribute__((address_space(3))) float * bp = &s.bt[mt * 16u + hi];
            const __attribute__((address_space(3))) float * gp = &s.ge[mt * 16u + hi];
            float wa[2][8];
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) {
                const float f = bp[2u * e], ge_v = gp[2u * e];
                wa[0][e] = f * (gdn_w_h2f_(dv[2u * e * 72u +  0u]) - ge_v * u[0][e]);
                wa[1][e] = f * (gdn_w_h2f_(dv[2u * e * 72u + 16u]) - ge_v * u[1][e]);
            }
            gdn_w_acc_st_lds_f8_(&s.u1.aw.W[(ntb + 0u) * 16u + lo][mt * 16u + 8u * hi], wa[0], lane);
            gdn_w_acc_st_lds_f8_(&s.u1.aw.W[(ntb + 1u) * 16u + lo][mt * 16u + 8u * hi], wa[1], lane);
        }

        // 4. sA = scale * exp(g_i - g_j) * tril(P) -> s.u1.aw.A
        {
            const u32 ii = mt * 16u + lo;
            const float gis = s.gg[ii] + lgs;
            const __attribute__((address_space(3))) float * gj = &s.gg[ntb * 16u + hi];
            #pragma unroll
            for (u32 i = 0u; i < 2u; ++i) {
                float a[8], x[8];
                #pragma unroll
                for (u32 e = 0u; e < 8u; ++e) {
                    x[e] = p[i][e] * fast_expf_(gis - gj[i * 16u + 2u * e]);
                    __asm__ volatile("" : "+v"(x[e]));
                }
                #pragma unroll
                for (u32 e = 0u; e < 8u; ++e) {
                    const u32 j = (ntb + i) * 16u + 2u * e + hi;
                    a[e] = (j <= ii) ? x[e] : 0.0f;
                }
                gdn_w_acc_st_lds_f8_(&s.u1.aw.A[ii][(ntb + i) * 16u + 8u * hi], a, lane);
            }
        }
        GDN_W_BARRIER_(); // (2)

        // 5. V' = A @ W -> s.D (lower triangular: sk <= mt)
        {
            f32x8 d[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
            const __attribute__((address_space(3))) u16 * pwn = &s.u1.aw.W[ntb * 16u + lo][0];
            #pragma unroll
            for (u32 sk = 0u; sk < 4u; ++sk) {
                if (sk <= mt) {
                    const u32 ko = sk * 16u;
                    d[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[sk], gdn_w_frag_lds_(pwn +  0u * 72u + ko), d[0]);
                    d[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[sk], gdn_w_frag_lds_(pwn + 16u * 72u + ko), d[1]);
                }
            }
            gdn_w_acc_st_lds_v8_(&s.D[(ntb + 0u) * 16u + lo][mt * 16u + 8u * hi], d[0], lane);
            gdn_w_acc_st_lds_v8_(&s.D[(ntb + 1u) * 16u + lo][mt * 16u + 8u * hi], d[1], lane);
        }

        // 6. KT = (gs * K)^T -> s.u2.KT (reusing s.u2 after s.u2.S retired at barrier 2)
        {
            const u32 t0 = 2u * lane;
            const float f0 = s.gv[t0], f1 = s.gv[t0 + 1u];
            #pragma unroll
            for (u32 it = 0u; it < 2u; ++it) {
                const u32 c = (it * 8u + w) * 8u;
                const u32x4 a = *(const __attribute__((address_space(3))) u32x4 *)&s.k[t0][c];
                const u32x4 b = *(const __attribute__((address_space(3))) u32x4 *)&s.k[t0 + 1u][c];
                __attribute__((address_space(3))) u32 * kt = (__attribute__((address_space(3))) u32 *)&s.u2.KT[c][t0];
                #pragma unroll
                for (u32 hh = 0u; hh < 4u; ++hh) {
                    union { u32 u; f16 h[2]; } ua, ub;
                    ua.u = a[hh]; ub.u = b[hh];
                    kt[(2u * hh) * 36u]      = gdn_w_f2h2_((float)ua.h[0] * f0, (float)ub.h[0] * f1);
                    kt[(2u * hh + 1u) * 36u] = gdn_w_f2h2_((float)ua.h[1] * f0, (float)ub.h[1] * f1);
                }
            }
        }
        GDN_W_BARRIER_(); // (3)

        // 7. O += sA @ V' ; coalesced FP32 store via v_permlanex16_b32 (whole wave active!)
        {
            const __attribute__((address_space(3))) u16 * pA  = &s.u1.aw.A[mt * 16u + lo][0];
            const __attribute__((address_space(3))) u16 * pdn = &s.D[ntb * 16u + lo][0];
            #pragma unroll
            for (u32 sk = 0u; sk < 4u; ++sk) {
                if (sk <= mt) {
                    const u32 ko = sk * 16u;
                    const f16x16 b = gdn_w_frag_lds_(pA + ko);
                    O[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(pdn +  0u * 72u + ko), b, O[0]);
                    O[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(pdn + 16u * 72u + ko), b, O[1]);
                }
            }
            const u32 tok = mt * 16u + lo;
            const u32 gtok = c0 + tok;
            const u32 rv = fm_flags & 0xfu;
            const u32 vv_lim = (fm_flags >> 8) & 0xffu;
            const bool tok_live = (tok < nval);
            const bool q_live_o = (!rv) || ((gtok % rv) == (rv - 1u));
            __attribute__((address_space(1))) float * o_base_tok = (__attribute__((address_space(1))) float *)lds_meta[12] + (u64)gtok * H * 128u;
            #pragma unroll
            for (u32 i = 0u; i < 2u; ++i) {
                float ov[8];
                #pragma unroll
                for (u32 e = 0u; e < 4u; ++e) {
                    const float mine = hi ? O[i][e + 4u] : O[i][e];
                    const float send = hi ? O[i][e] : O[i][e + 4u];
                    const float got  = gdn_w_xor16_f32_(send);
                    ov[2u * e + 0u] = hi ? got : mine;
                    ov[2u * e + 1u] = hi ? mine : got;
                }
                const u32 v_col = (ntb + i) * 16u + 8u * hi;
                if (tok_live && (v0 + v_col) < vv_lim) {
                    __attribute__((address_space(1))) f32x4 * op4 =
                        (__attribute__((address_space(1))) f32x4 *)(o_base_tok + v_col);
                    if (q_live_o) {
                        op4[0] = (f32x4){ov[0], ov[1], ov[2], ov[3]};
                        op4[1] = (f32x4){ov[4], ov[5], ov[6], ov[7]};
                    } else if ((fm_flags & 32u) == 0u) {
                        const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
                        op4[0] = z4; op4[1] = z4;
                    }
                } else if (tok_live && ((fm_flags & 16u) == 0u)) {
                    __attribute__((address_space(1))) f32x4 * op4 =
                        (__attribute__((address_space(1))) f32x4 *)(o_base_tok + v_col);
                    const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
                    op4[0] = z4; op4[1] = z4;
                }
            }
        }

        // 8. State update: St = exp(gl) * St + V'^T @ (gs * K)
        {
            const float ec = fast_expf_(s.gg[lim]);
            St[0] *= ec; St[1] *= ec; St[2] *= ec; St[3] *= ec;
            const __attribute__((address_space(3))) u16 * pvn = &s.D[vt0 * 16u + lo][0];
            const __attribute__((address_space(3))) u16 * pkt = &s.u2.KT[kt0 * 16u + lo][0];
            #pragma unroll
            for (u32 sk = 0u; sk < 4u; ++sk) {
                const u32 ko = sk * 16u;
                const f16x16 bv0 = gdn_w_frag_lds_(pvn +  0u * 72u + ko);
                const f16x16 bv1 = gdn_w_frag_lds_(pvn + 16u * 72u + ko);
                const f16x16 ak0 = gdn_w_frag_lds_(pkt +  0u * 72u + ko);
                const f16x16 ak1 = gdn_w_frag_lds_(pkt + 16u * 72u + ko);
                St[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak0, bv0, St[0]);
                St[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak0, bv1, St[1]);
                St[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak1, bv0, St[2]);
                St[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak1, bv1, St[3]);
            }
        }
        GDN_W_BARRIER_(); // (4)
    }

    // 9. Store final FP32 state St[4] -> s_out via LDS F[64][132] (coalesced f32x4)
    {
        __attribute__((address_space(3))) float * F = (__attribute__((address_space(3))) float *)&s;
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            const u32 v_r = (vt0 + (t & 1u)) * 16u + lo;
            const u32 k_c = (kt0 + (t >> 1)) * 16u + hi;
            #pragma unroll
            for (u32 e = 0u; e < 8u; ++e) F[v_r * 132u + k_c + 2u * e] = St[t][e];
        }
        GDN_W_BARRIER_();
        __attribute__((address_space(1))) float * p = (__attribute__((address_space(1))) float *)lds_meta[14] + (u64)v0 * 128u;
        #pragma unroll
        for (u32 u = 0u; u < 8u; ++u) {
            *(__attribute__((address_space(1))) f32x4 *)(p + (u64)(w + 8u * u) * 128u + lane * 4u) =
                *(const __attribute__((address_space(3))) f32x4 *)(F + (w + 8u * u) * 132u + lane * 4u);
        }
    }
"""

    bt16_body = r"""
    const u32 tid  = LID_X();
    const u32 w    = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 h    = uni_u32_(WG_Y());
    const u32 seq  = uni_u32_(WG_Z());
    if (seq >= ns || h >= H) return;
    const u32 lo   = lane & 15u;
    const u32 hi   = lane >> 4;
    const u64 attn_elems = (u64)128u * H * nt * ns;
    float * out_p = (float *)dst;
    float * s_out = state_dst ? (state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
                              : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    const float * s_in_f = state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 iq3 = seq / rq3;
    const u32 ik3 = seq / rk3;
    const bool has_q_l2 = (q_sc != 0.0f);
    const bool has_k_l2 = (k_sc != 0.0f);
    const float scale = 0.08838834764831845f;

    __attribute__((address_space(3), aligned(16))) static gdn_b16p_lds_t s;
    __attribute__((address_space(3), aligned(16))) gdn_b16p_lds_t * const b16 = &s;
    const u32 dv0 = w * 16u;
    f32x8 S[8];
    #pragma unroll
    for (u32 t = 0u; t < 8u; ++t) {
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            S[t][r] = s_in_f[(u64)(dv0 + lo) * 128u + (16u * t + 2u * r + hi)];
        }
    }
    const u8 * const q_base = (const u8 *)(q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1) + lane * 16u;
    const u8 * const k_base = (const u8 *)(k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1) + lane * 16u;
    const u8 * const v_base0 = (const u8 *)(v + (u64)seq * v_nb3 + (u64)h * v_nb1);
    const u8 * const v_base = v_base0 + lane * 16u;
    const u8 * const g_base = (const u8 *)(g + (u64)seq * g_nb3 + (u64)h * g_nb1);
    const u8 * const b_base = (const u8 *)(beta + (u64)seq * b_nb3 + (u64)h * b_nb1);
    float * const out_seq = out_p + ((u64)seq * nt * H + h) * 128u;
    const u64 out_t_stride = (u64)H * 128u;
    const bool use_nt_vo = ((u64)nt * out_t_stride >= 6291456ull);

    #define GDN_B16P_ISSUE_QKV_(C0_, NVAL_, QV_, KV_, VV_) do { \
        _Pragma("unroll") \
        for (u32 u = 0u; u < 2u; ++u) { \
            const u32 r = w + u * 8u; \
            if (r < (NVAL_)) { \
                const u32 t = (C0_) + r; \
                (QV_)[u] = *(const f32x4 *)(q_base + (u64)t * q_nb2); \
                (KV_)[u] = *(const f32x4 *)(k_base + (u64)t * k_nb2); \
                if (use_nt_vo) { \
                    __amdgpu_buffer_rsrc_t rv_r = __builtin_amdgcn_make_buffer_rsrc( \
                        (__attribute__((address_space(1))) void *)(u64)(v_base0 + (u64)t * v_nb2), \
                        (short)0, 512, 0x31004000u); \
                    typedef int gdn_i32x4 __attribute__((ext_vector_type(4))); \
                    union { gdn_i32x4 iv; f32x4 fv; } vu; \
                    vu.iv = __builtin_amdgcn_raw_buffer_load_b128(rv_r, (int)(lane * 16u), 0, 4); \
                    (VV_)[u] = vu.fv; \
                } else { \
                    (VV_)[u] = *(const f32x4 *)(v_base + (u64)t * v_nb2); \
                } \
            } else { \
                (QV_)[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}; \
                (KV_)[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}; \
                (VV_)[u] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}; \
            } \
        } \
    } while (0)
    #define GDN_B16P_SCAN_GB_(C0_, NVAL_, BUF_) do { \
        if (w == 0u && lane < 16u) { \
            float G = (lane < (NVAL_)) ? *(const float *)(g_base + (u64)((C0_) + lane) * g_nb2) : 0.0f; \
            const float bv = (lane < (NVAL_)) ? *(const float *)(b_base + (u64)((C0_) + lane) * b_nb2) : 0.0f; \
            _Pragma("unroll") \
            for (u32 o = 1u; o < 16u; o <<= 1) { \
                union { float f; u32 u; } gu, pu; gu.f = G; \
                const u32 src_l = (lane >= o) ? (lane - o) : lane; \
                pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u); \
                if (lane >= o) G += pu.f; \
            } \
            b16->g_s[(BUF_)][lane]  = G; \
            b16->bt_s[(BUF_)][lane] = bv; \
        } \
    } while (0)

    f32x4 qv[2], kv[2], vv[2];
    float gn_r = 0.0f, bn_r = 0.0f;
    u32 buf = 0u;
    {
        const u32 nval0 = (nt >= 16u) ? 16u : nt;
        GDN_B16P_ISSUE_QKV_(0u, nval0, qv, kv, vv);
        GDN_B16P_SCAN_GB_(0u, nval0, 0u);
    }
    GDN_W_BARRIER_();

    #pragma clang loop unroll(disable)
    for (u32 c0 = 0u; c0 < nt; c0 += 16u) {
        const u32 nval = (c0 + 16u <= nt) ? 16u : (nt - c0);
        const u32 c_nxt = c0 + 16u;
        const bool has_nxt = (c_nxt < nt);
        const u32 nval_n = has_nxt ? ((c_nxt + 16u <= nt) ? 16u : (nt - c_nxt)) : 0u;
        const u32 nb = buf ^ 1u;

        // 1. L2-norm + stage k_s, q_s, kb_s, kdT, vb_s from prefetched raw qv/kv/vv + g_s[buf]/bt_s[buf]
        {
            const float g_last = b16->g_s[buf][15];
            #pragma unroll
            for (u32 u = 0u; u < 2u; ++u) {
                const u32 r = w + u * 8u;
                f32x4 ql = qv[u], kl = kv[u];
                if (r < nval) {
                    if (has_q_l2) {
                        const float qsq = ql[0]*ql[0] + ql[1]*ql[1] + ql[2]*ql[2] + ql[3]*ql[3];
                        ql *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc * scale, q_eps));
                    } else {
                        ql *= scale;
                    }
                    if (has_k_l2) {
                        const float ksq = kl[0]*kl[0] + kl[1]*kl[1] + kl[2]*kl[2] + kl[3]*kl[3];
                        kl *= ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                    }
                }
                const float bv = b16->bt_s[buf][r];
                const float gr = b16->g_s[buf][r];
                const float eg = fast_expf_(gr);
                const float ed = (r < nval) ? fast_expf_(g_last - gr) : 0.0f;
                const float be = bv * eg;
                *(__attribute__((address_space(3))) u32x2 *)(&b16->k_s[r][lane * 4u]) =
                    (u32x2){gdn_w_f2h2_(kl[0], kl[1]), gdn_w_f2h2_(kl[2], kl[3])};
                *(__attribute__((address_space(3))) u32x2 *)(&b16->q_s[r][lane * 4u]) =
                    (u32x2){gdn_w_f2h2_(ql[0], ql[1]), gdn_w_f2h2_(ql[2], ql[3])};
                *(__attribute__((address_space(3))) u32x2 *)(&b16->kb_s[r][lane * 4u]) =
                    (u32x2){gdn_w_f2h2_(kl[0] * be, kl[1] * be), gdn_w_f2h2_(kl[2] * be, kl[3] * be)};
                *(__attribute__((address_space(3))) f32x4 *)(&b16->vb_s[r][lane * 4u]) = vv[u] * bv;
                #pragma unroll
                for (u32 e = 0u; e < 4u; ++e) {
                    b16->kdT[lane * 4u + e][r] = gdn_w_f2h_(kl[e] * ed);
                }
            }
        }
        GDN_W_BARRIER_(); // (1)

        // 2. Pure global async loads for next chunk (overlaps WMMAs + T invert + O/S update!)
        if (has_nxt) {
            if (w == 0u && lane < 16u) {
                gn_r = (lane < nval_n) ? *(const float *)(g_base + (u64)(c_nxt + lane) * g_nb2) : 0.0f;
                bn_r = (lane < nval_n) ? *(const float *)(b_base + (u64)(c_nxt + lane) * b_nb2) : 0.0f;
            }
            GDN_B16P_ISSUE_QKV_(c_nxt, nval_n, qv, kv, vv);
        }

        // 3. Wave 0: T = (I - L)^-1 in F32; Wave 1: P = tril(Q K^T e^{G_i - G_j})
        if (w == 0u) {
            f32x8 c = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (u32 sk = 0u; sk < 8u; ++sk) {
                const f16x16 kf = gdn_w_frag_lds_(&b16->k_s[lo][16u * sk]);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, kf, c);
            }
            float Lr[8];
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                const u32 i = 2u * r + hi;
                Lr[r] = (lo < i) ? (-b16->bt_s[buf][i] * c[r] * fast_expf_(b16->g_s[buf][i] - b16->g_s[buf][lo])) : 0.0f;
            }
            float Tc[16];
            #pragma unroll
            for (u32 i = 0u; i < 16u; ++i) {
                float acc = (i == lo) ? 1.0f : 0.0f;
                #pragma unroll
                for (u32 m = 0u; m < i; ++m) {
                    acc = __builtin_fmaf(gdn_w_lane_(Lr[i >> 1], m + 16u * (i & 1u)), Tc[m], acc);
                }
                Tc[i] = acc;
                b16->t_s[i][lo] = gdn_w_f2h_(i < 15u ? gdn_w_opaque_(acc) : acc);
            }
        } else if (w == 1u) {
            f32x8 c = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (u32 sk = 0u; sk < 8u; ++sk) {
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    gdn_w_frag_lds_(&b16->q_s[lo][16u * sk]),
                    gdn_w_frag_lds_(&b16->k_s[lo][16u * sk]), c);
            }
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                const u32 i = 2u * r + hi;
                b16->p_s[i][lo] = gdn_w_f2h_((lo <= i) ? (c[r] * fast_expf_(b16->g_s[buf][i] - b16->g_s[buf][lo])) : 0.0f);
            }
        }
        // 4. All 8 waves: Ks = kb_s @ S, Oi = q_s @ S
        f32x8 Ks = {0,0,0,0,0,0,0,0}, Oi = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            const f16x16 sb = gdn_w_c_to_b_(S[t], hi);
            Ks = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(&b16->kb_s[lo][16u * t]), sb, Ks);
            Oi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(gdn_w_frag_lds_(&b16->q_s[lo][16u * t]),  sb, Oi);
        }
        f32x8 Dm;
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            Dm[r] = b16->vb_s[2u * r + hi][dv0 + lo] - Ks[r];
        }
        GDN_W_BARRIER_(); // (2)
        // 5. Vn = T @ Dm; O = P @ Vn + exp(G) * Oi; S = exp(G[15]) * S + kdT @ Vn
        f32x8 Vn = {0,0,0,0,0,0,0,0};
        Vn = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn_w_frag_lds_(&b16->t_s[lo][0]), gdn_w_c_to_b_(Dm, hi), Vn);
        const f16x16 vb = gdn_w_c_to_b_(Vn, hi);
        f32x8 O = {0,0,0,0,0,0,0,0};
        O = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn_w_frag_lds_(&b16->p_s[lo][0]), vb, O);
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            const u32 i = 2u * r + hi;
            if (i < nval) {
                const float oval = O[r] + fast_expf_(b16->g_s[buf][i]) * Oi[r];
                __attribute__((address_space(1))) float * op =
                    (__attribute__((address_space(1))) float *)(out_seq + (u64)(c0 + i) * out_t_stride + dv0 + lo);
                *op = oval;
            }
        }
        const float eGL = fast_expf_(b16->g_s[buf][15]);
        #pragma unroll
        for (u32 t = 0u; t < 8u; ++t) {
            S[t] *= eGL;
            S[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                gdn_w_frag_lds_(&b16->kdT[16u * t + lo][0]), vb, S[t]);
        }
        if (has_nxt) {
            if (w == 0u && lane < 16u) {
                float G = gn_r;
                #pragma unroll
                for (u32 o = 1u; o < 16u; o <<= 1) {
                    union { float f; u32 u; } gu, pu; gu.f = G;
                    const u32 src_l = (lane >= o) ? (lane - o) : lane;
                    pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
                    if (lane >= o) G += pu.f;
                }
                b16->g_s[nb][lane]  = G;
                b16->bt_s[nb][lane] = bn_r;
            }
            buf = nb;
            GDN_W_BARRIER_(); // (3)
        }
    }
    #undef GDN_B16P_ISSUE_QKV_
    #undef GDN_B16P_SCAN_GB_
    #pragma unroll
    for (u32 t = 0u; t < 8u; ++t) {
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            s_out[(u64)(dv0 + lo) * 128u + (16u * t + 2u * r + hi)] = S[t][r];
        }
    }
"""

    return [
        helpers,
        emit_kernel("k_gdn_kkt_solve_c64", kkt_params, kkt_body, attrs="amdgpu_flat_work_group_size(128, 128)"),
        emit_kernel("k_gdn_chunk_scan_c64", cs_params, cs_body, attrs="amdgpu_flat_work_group_size(256, 256)"),
        emit_kernel("k_gdn_bt16_s128", cs_params, bt16_body, attrs="amdgpu_flat_work_group_size(256, 256)"),
    ]

def _gdn_fast_s128_branch():
    return """
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = uni_u32_(tid >> 5);
        const u32 wg = WG_X();
        const u32 wgs_per_head = 8u;
        const u32 h = (wg / wgs_per_head) % H;
        const u32 seq = wg / (wgs_per_head * H);
        if (seq >= ns) return;
        const u32 rb = (wg % wgs_per_head) * 4u + wid;
        const u32 jbase = rb * 4u;
        const u32 iq1 = h % neq1;
        const u32 ik1 = h % nek1;
        const u32 iq3 = seq / rq3;
        const u32 ik3 = seq / rk3;
        const u64 attn_elems = (u64) 128u * H * nt * ns;
        float * out_p = (float *) dst;
        float * s_out = state_dst ? (state_dst + (u64) seq * state_seq_stride + (u64) h * 16384u) : (out_p + attn_elems + ((u64) seq * H + h) * 16384u);
        const float * s_in_f = (const float *) state_in + (u64) seq * state_seq_stride + (u64) h * 16384u;
        const u8 * q_seq = q + (u64) iq3 * q_nb3 + (u64) iq1 * q_nb1;
        const u8 * k_seq = k + (u64) ik3 * k_nb3 + (u64) ik1 * k_nb1;
        const u8 * v_seq = v + (u64) seq * v_nb3 + (u64) h * v_nb1;
        const u8 * g_seq = g + (u64) seq * g_nb3 + (u64) h * g_nb1;
        const u8 * b_seq = beta + (u64) seq * b_nb3 + (u64) h * b_nb1;
        const float scale = 0.08838834764831845f;
        const u32 c4 = lane * 4u;
        const bool has_q_l2 = (q_sc != 0.0f);
        const bool has_k_l2 = (k_sc != 0.0f);
        // Generic packed fast_mode flags (when (fast_mode & 3u) == 0u, zero ABI change):
        //   bits  8..15: v_valid (0 => 128; else unpadded V dim, e.g. 64 => skip jbase >= v_valid)
        //   bits 16..19: q_pad_r (0/1 => normal; r >= 2 => Q left-padded by r-1 zeros per token)
        //   bit  20:     out_v_only (skip dst zero-writes for jbase >= v_valid)
        //   bit  21:     out_q_only (skip dst zero-writes on zero-Q steps (t % r) != r - 1)
        //   bit  22:     k_strided_4d (r >= 2 && ns == 1: K offset = (t/r)*k_nb3 + (t%r)*k_nb2)
        //   bit  23:     v_strided_4d (r >= 2 && ns == 1: V offset = (t/r)*v_nb3 + (t%r)*v_nb2)
        const u32 v_valid_raw = (fast_mode >> 8) & 0xffu;
        const u32 v_valid = (v_valid_raw && ((v_valid_raw & 15u) == 0u)) ? v_valid_raw : 128u;
        if ((wg % wgs_per_head) * 16u >= v_valid) {
            const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            if ((((fast_mode >> 20) & 1u) == 0u) && lane == 0u) {
                for (u32 t = 0u; t < nt; ++t) {
                    float * y_t = out_p + (((u64) seq * nt + t) * H + h) * 128u + jbase;
                    *(f32x4 *) y_t = z4;
                }
            }
            if (kfd_slc) {
                float * s_out_wg = s_out + (u64)((wg & 7u) * 16u) * 128u;
                __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc(
                    (__attribute__((address_space(1))) void *)(u64)s_out_wg, (short)0, 8192, 0x31004000u);
                const u32 vbase = wid * 2048u + c4 * 4u;
                ssm_gdn_st_dlc_f32x4_(rs_o, vbase +    0u, z4);
                ssm_gdn_st_dlc_f32x4_(rs_o, vbase +  512u, z4);
                ssm_gdn_st_dlc_f32x4_(rs_o, vbase + 1024u, z4);
                ssm_gdn_st_dlc_f32x4_(rs_o, vbase + 1536u, z4);
            } else {
                *(f32x4 *)(s_out + (u64)(jbase + 0u) * 128u + c4) = z4;
                *(f32x4 *)(s_out + (u64)(jbase + 1u) * 128u + c4) = z4;
                *(f32x4 *)(s_out + (u64)(jbase + 2u) * 128u + c4) = z4;
                *(f32x4 *)(s_out + (u64)(jbase + 3u) * 128u + c4) = z4;
            }
            return;
        }
        // Pack all loop-live Wave 6 flags into 1 SGPR (fm_flags) and stash k_nb3/v_nb3/s_out in LDS
        // so SGPR count stays well below 106 (0 SGPR spills):
        //   bits 0..3: r_eff (0 => normal, else r in 2..15)
        //   bit  4:    out_q_only
        //   bit  5:    k_strided_4d
        //   bit  6:    v_strided_4d
        const u32 r_eff = (((fast_mode >> 16) & 0xfu) >= 2u) ? ((fast_mode >> 16) & 0xfu) : 0u;
        const u32 fm_flags = r_eff
            | (((fast_mode >> 21) & 1u) << 4)
            | ((r_eff && (ns == 1u) && ((fast_mode >> 22) & 1u)) ? 32u : 0u)
            | ((r_eff && (ns == 1u) && ((fast_mode >> 23) & 1u)) ? 64u : 0u);
        __attribute__((address_space(3), aligned(16))) static f32x4 lds_q[4 * 32];
        __attribute__((address_space(3), aligned(16))) static f32x4 lds_k[4 * 32];
        __attribute__((address_space(3), aligned(16))) static float lds_g[4];
        __attribute__((address_space(3), aligned(16))) static float lds_b[4];
        __attribute__((address_space(3), aligned(16))) static u32   lds_qlive[4];
        __attribute__((address_space(3), aligned(8)))  static u64   lds_meta[14];
        if (tid == 0u) {
            lds_meta[0]  = (u64) q_seq;
            lds_meta[1]  = q_nb2;
            lds_meta[2]  = (u64) k_seq;
            lds_meta[3]  = k_nb2;
            lds_meta[4]  = k_nb3;
            lds_meta[5]  = (u64) v_seq;
            lds_meta[6]  = v_nb2;
            lds_meta[7]  = v_nb3;
            lds_meta[8]  = (u64) g_seq;
            lds_meta[9]  = g_nb2;
            lds_meta[10] = (u64) b_seq;
            lds_meta[11] = b_nb2;
            lds_meta[12] = (u64) (out_p + ((u64) seq * nt * H + h) * 128u);
            lds_meta[13] = (u64) s_out;
        }
        f32x4 s0, s1, s2, s3;
        if (kfd_slc) {
            const float * s_in_wg = s_in_f + (u64)((wg & 7u) * 16u) * 128u;
            __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
                (__attribute__((address_space(1))) void *)(u64)s_in_wg, (short)0, 8192, 0x31004000u);
            const u32 vbase = wid * 2048u + c4 * 4u;
            s0 = ssm_gdn_ld_dlc_f32x4_(rs, vbase +    0u);
            s1 = ssm_gdn_ld_dlc_f32x4_(rs, vbase +  512u);
            s2 = ssm_gdn_ld_dlc_f32x4_(rs, vbase + 1024u);
            s3 = ssm_gdn_ld_dlc_f32x4_(rs, vbase + 1536u);
        } else {
            s0 = *(const f32x4 *)(s_in_f + (u64)(jbase + 0u) * 128u + c4);
            s1 = *(const f32x4 *)(s_in_f + (u64)(jbase + 1u) * 128u + c4);
            s2 = *(const f32x4 *)(s_in_f + (u64)(jbase + 2u) * 128u + c4);
            s3 = *(const f32x4 *)(s_in_f + (u64)(jbase + 3u) * 128u + c4);
        }
        #define GDN_BARRIER_() do { __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); } while (0)
        GDN_BARRIER_();
        u32 t_start = 0u;
        u32 qt_qr = 0u; // packed (qt_cur << 4) | qr_cur in 1 SGPR
        if (nt >= 4u) {
            for (; t_start + 4u <= nt; t_start += 4u) {
                const u32 tw = t_start + wid;
                const u32 r_val = fm_flags & 0xfu;
                const u8 * v_base = (const u8 *) lds_meta[5] + jbase * 4u;
                const u64 v_s2 = lds_meta[6];
                const u64 v_s3 = (fm_flags & 64u) ? lds_meta[7] : 0u;
                u32 qt = qt_qr >> 4, qr = qt_qr & 0xfu;
                const f32x4 vv0 = *(const f32x4 *)((fm_flags & 64u) ? (v_base + (u64) qt * v_s3 + (u64) qr * v_s2) : (v_base + (u64)(t_start + 0u) * v_s2));
                u32 qt_w = qt, qr_w = qr;
                if (r_val) { if (++qr == r_val) { qr = 0u; ++qt; } }
                const f32x4 vv1 = *(const f32x4 *)((fm_flags & 64u) ? (v_base + (u64) qt * v_s3 + (u64) qr * v_s2) : (v_base + (u64)(t_start + 1u) * v_s2));
                if (wid == 1u) { qt_w = qt; qr_w = qr; }
                if (r_val) { if (++qr == r_val) { qr = 0u; ++qt; } }
                const f32x4 vv2 = *(const f32x4 *)((fm_flags & 64u) ? (v_base + (u64) qt * v_s3 + (u64) qr * v_s2) : (v_base + (u64)(t_start + 2u) * v_s2));
                if (wid == 2u) { qt_w = qt; qr_w = qr; }
                if (r_val) { if (++qr == r_val) { qr = 0u; ++qt; } }
                const f32x4 vv3 = *(const f32x4 *)((fm_flags & 64u) ? (v_base + (u64) qt * v_s3 + (u64) qr * v_s2) : (v_base + (u64)(t_start + 3u) * v_s2));
                if (wid == 3u) { qt_w = qt; qr_w = qr; }
                if (r_val) { if (++qr == r_val) { qr = 0u; ++qt; } }
                qt_qr = (qt << 4) | qr;
                const bool q_live_w = (!r_val) || (qr_w == (r_val - 1u));
                f32x4 q_ld = {0.0f, 0.0f, 0.0f, 0.0f};
                if (q_live_w) {
                    const u32 q_idx_w = r_val ? qt_w : tw;
                    q_ld = *(const f32x4 *)((const u8 *) lds_meta[0] + (u64) q_idx_w * lds_meta[1] + c4 * 4u);
                }
                const u8 * k_base = (const u8 *) lds_meta[2] + c4 * 4u;
                const u8 * k_ptr_w = (fm_flags & 32u)
                    ? (k_base + (u64) qt_w * lds_meta[4] + (u64) qr_w * lds_meta[3])
                    : (k_base + (u64) tw * lds_meta[3]);
                f32x4 k_ld = *(const f32x4 *) k_ptr_w;
                const float gv_ld = *(const float *)((const u8 *) lds_meta[8] + (u64) tw * lds_meta[9]);
                const float bv_ld = ssm_uni_f32_(*(const float *)((const u8 *) lds_meta[10] + (u64) tw * lds_meta[11]));
                const float gsc_ld = ssm_uni_f32_(fast_expf_(gv_ld));
                if (has_q_l2 && q_live_w) {
                    float qsq = q_ld[0]*q_ld[0] + q_ld[1]*q_ld[1] + q_ld[2]*q_ld[2] + q_ld[3]*q_ld[3];
                    const float qm = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc, q_eps));
                    q_ld *= qm;
                }
                if (has_k_l2) {
                    float ksq = k_ld[0]*k_ld[0] + k_ld[1]*k_ld[1] + k_ld[2]*k_ld[2] + k_ld[3]*k_ld[3];
                    const float km = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                    k_ld *= km;
                }
                if (q_live_w) lds_q[wid * 32u + lane] = q_ld;
                lds_k[wid * 32u + lane] = k_ld;
                if (lane == 0u) { lds_g[wid] = gsc_ld; lds_b[wid] = bv_ld; lds_qlive[wid] = q_live_w ? 1u : 0u; }
                GDN_BARRIER_();
                #define GDN_STEP_LDS_(D_, VV_) do { \
                    const f32x4 kv = lds_k[(D_) * 32u + lane]; \
                    const float gsc = ssm_uni_f32_(lds_g[(D_)]); \
                    const float bv  = ssm_uni_f32_(lds_b[(D_)]); \
                    s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc; \
                    float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3]; \
                    float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3]; \
                    float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3]; \
                    float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3]; \
                    float sk0, sk1, sk2, sk3; \
                    ssm_warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3); \
                    const float d0 = ssm_uni_f32_(((VV_)[0] - sk0) * bv); \
                    const float d1 = ssm_uni_f32_(((VV_)[1] - sk1) * bv); \
                    const float d2 = ssm_uni_f32_(((VV_)[2] - sk2) * bv); \
                    const float d3 = ssm_uni_f32_(((VV_)[3] - sk3) * bv); \
                    s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3; \
                    if (lds_qlive[(D_)]) { \
                        const f32x4 qv = lds_q[(D_) * 32u + lane]; \
                        float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3]; \
                        float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3]; \
                        float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3]; \
                        float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3]; \
                        float sq0, sq1, sq2, sq3; \
                        ssm_warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3); \
                        if (lane == 0u) { \
                            float * y_t = (float *) lds_meta[12] + (u64)(t_start + (D_)) * H * 128u + jbase; \
                            *(f32x4 *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale}; \
                        } \
                    } else if (((fm_flags & 16u) == 0u) && lane == 0u) { \
                        float * y_t = (float *) lds_meta[12] + (u64)(t_start + (D_)) * H * 128u + jbase; \
                        *(f32x4 *) y_t = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}; \
                    } \
                } while (0)
                GDN_STEP_LDS_(0u, vv0);
                GDN_STEP_LDS_(1u, vv1);
                GDN_STEP_LDS_(2u, vv2);
                GDN_STEP_LDS_(3u, vv3);
                #undef GDN_STEP_LDS_
                GDN_BARRIER_();
            }
        }
        #undef GDN_BARRIER_
        for (u32 t = t_start; t < nt; ++t) {
            const u32 r_val = fm_flags & 0xfu;
            u32 qt = qt_qr >> 4, qr = qt_qr & 0xfu;
            const bool q_live_t = (!r_val) || (qr == (r_val - 1u));
            f32x4 qv = {0.0f, 0.0f, 0.0f, 0.0f};
            if (q_live_t) {
                const u32 q_idx = r_val ? qt : t;
                qv = *(const f32x4 *)((const u8 *) lds_meta[0] + (u64) q_idx * lds_meta[1] + c4 * 4u);
            }
            const u8 * k_base_t = (const u8 *) lds_meta[2] + c4 * 4u;
            const u8 * k_ptr_t = (fm_flags & 32u)
                ? (k_base_t + (u64) qt * lds_meta[4] + (u64) qr * lds_meta[3])
                : (k_base_t + (u64) t * lds_meta[3]);
            const u8 * v_base_t = (const u8 *) lds_meta[5] + jbase * 4u;
            const u8 * v_ptr_t = (fm_flags & 64u)
                ? (v_base_t + (u64) qt * lds_meta[7] + (u64) qr * lds_meta[6])
                : (v_base_t + (u64) t * lds_meta[6]);
            f32x4 kv = *(const f32x4 *) k_ptr_t;
            const f32x4 vv = *(const f32x4 *) v_ptr_t;
            const float gv = *(const float *)((const u8 *) lds_meta[8] + (u64) t * lds_meta[9]);
            const float bv = ssm_uni_f32_(*(const float *)((const u8 *) lds_meta[10] + (u64) t * lds_meta[11]));
            const float gsc = ssm_uni_f32_(fast_expf_(gv));
            if (has_q_l2 && q_live_t) {
                float qsq = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
                const float qm = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(qsq), q_sc, q_eps));
                qv *= qm;
            }
            if (has_k_l2) {
                float ksq = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
                const float km = ssm_uni_f32_(ssm_norm_scale_(ssm_warp_sum_dpp_(ksq), k_sc, k_eps));
                kv *= km;
            }
            s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
            float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
            float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
            float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
            float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
            float sk0, sk1, sk2, sk3;
            ssm_warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
            const float d0 = ssm_uni_f32_((vv[0] - sk0) * bv);
            const float d1 = ssm_uni_f32_((vv[1] - sk1) * bv);
            const float d2 = ssm_uni_f32_((vv[2] - sk2) * bv);
            const float d3 = ssm_uni_f32_((vv[3] - sk3) * bv);
            s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
            if (q_live_t) {
                float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
                float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
                float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
                float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
                float sq0, sq1, sq2, sq3;
                ssm_warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
                if (lane == 0u) {
                    float * y_t = (float *) lds_meta[12] + (u64) t * H * 128u + jbase;
                    *(f32x4 *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};
                }
            } else if (((fm_flags & 16u) == 0u) && lane == 0u) {
                float * y_t = (float *) lds_meta[12] + (u64) t * H * 128u + jbase;
                *(f32x4 *) y_t = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
            }
            if (r_val) { if (++qr == r_val) { qr = 0u; ++qt; } qt_qr = (qt << 4) | qr; }
        }
        float * s_out_p = (float *) lds_meta[13];
        if (kfd_slc) {
            float * s_out_wg = s_out_p + (u64)((wg & 7u) * 16u) * 128u;
            __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc(
                (__attribute__((address_space(1))) void *)(u64)s_out_wg, (short)0, 8192, 0x31004000u);
            const u32 vbase = wid * 2048u + c4 * 4u;
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase +    0u, s0);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase +  512u, s1);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase + 1024u, s2);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase + 1536u, s3);
        } else {
            *(f32x4 *)(s_out_p + (u64)(jbase + 0u) * 128u + c4) = s0;
            *(f32x4 *)(s_out_p + (u64)(jbase + 1u) * 128u + c4) = s1;
            *(f32x4 *)(s_out_p + (u64)(jbase + 2u) * 128u + c4) = s2;
            *(f32x4 *)(s_out_p + (u64)(jbase + 3u) * 128u + c4) = s3;
        }
        return;
"""

def _gdn_fast_branch(S_val, kda_val):
    C = S_val // 32
    R = 4
    wgs_per_head = S_val // (4 * R)
    lines = [f"""
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 wg = WG_X();
        const u32 wgs_per_head = {wgs_per_head}u;
        const u32 h = (wg / wgs_per_head) % H;
        const u32 seq = wg / (wgs_per_head * H);
        if (seq >= ns) return;
        const u32 rb = (wg % wgs_per_head) * 4u + wid;
        const u32 jbase = rb * 4u;
        const u32 iq1 = h % neq1;
        const u32 ik1 = h % nek1;
        const u32 iq3 = seq / rq3;
        const u32 ik3 = seq / rk3;
        const u64 attn_elems = (u64) {S_val}u * H * nt * ns;
        float * out_p = (float *) dst;
        float * s_out = state_dst ? (state_dst + (u64) seq * state_seq_stride + (u64) h * {S_val * S_val}u) : (out_p + attn_elems + ((u64) seq * H + h) * {S_val * S_val}u);
        const float * s_in_f = (const float *) state_in + (u64) seq * state_seq_stride + (u64) h * {S_val * S_val}u;
        const u8 * q_seq = q + (u64) iq3 * q_nb3 + (u64) iq1 * q_nb1;
        const u8 * k_seq = k + (u64) ik3 * k_nb3 + (u64) ik1 * k_nb1;
        const u8 * v_seq = v + (u64) seq * v_nb3 + (u64) h * v_nb1;
        const u8 * g_seq = g + (u64) seq * g_nb3 + (u64) h * g_nb1;
        const u8 * b_seq = beta + (u64) seq * b_nb3 + (u64) h * b_nb1;
        const float scale = {"0.08838834764831845f" if S_val == 128 else "0.125f"};
"""]
    for r in range(R):
        lines.append(f"        const float * srow{r} = s_in_f + (u64) (jbase + {r}u) * {S_val}u;")
    for r in range(R):
        for c in range(C):
            lines.append(f"        float s{r}{c} = srow{r}[lane + {32*c}u];")
    lines.append("""        for (u32 t = 0; t < nt; ++t) {
            const float * q_t = (const float *) (q_seq + (u64) t * q_nb2);
            const float * k_t = (const float *) (k_seq + (u64) t * k_nb2);
            const float * v_t = (const float *) (v_seq + (u64) t * v_nb2);
            const float * g_t = (const float *) (g_seq + (u64) t * g_nb2);
            const float * b_t = (const float *) (b_seq + (u64) t * b_nb2);
            const float bv = b_t[0];""")
    for c in range(C):
        lines.append(f"            const float q{c} = q_t[lane + {32*c}u];")
        lines.append(f"            const float k{c} = k_t[lane + {32*c}u];")
    if kda_val == 0:
        lines.append("            const float gsc = fast_expf_(g_t[0]);")
        for r in range(R):
            for c in range(C):
                lines.append(f"            s{r}{c} *= gsc;")
    else:
        for c in range(C):
            lines.append(f"            const float g{c} = fast_expf_(g_t[lane + {32*c}u]);")
        for r in range(R):
            for c in range(C):
                lines.append(f"            s{r}{c} *= g{c};")
    for r in range(R):
        terms = " + ".join(f"s{r}{c} * k{c}" for c in range(C))
        lines.append(f"            float pk{r} = {terms};")
    lines.append("            float sk0, sk1, sk2, sk3;")
    lines.append("            ssm_warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);")
    lines.append("            const f32x4 vv = *(const ssm_gdn_f32x4_u *) (v_t + jbase);")
    for r in range(R):
        lines.append(f"            const float d{r} = (vv[{r}] - sk{r}) * bv;")
    for r in range(R):
        for c in range(C):
            lines.append(f"            s{r}{c} += k{c} * d{r};")
    for r in range(R):
        terms = " + ".join(f"s{r}{c} * q{c}" for c in range(C))
        lines.append(f"            float pq{r} = {terms};")
    lines.append("            float sq0, sq1, sq2, sq3;")
    lines.append("            ssm_warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);")
    lines.append("            if (lane == 0u) {")
    lines.append(f"                float * y_t = out_p + (((u64) seq * nt + t) * H + h) * {S_val}u + jbase;")
    lines.append("                *(ssm_gdn_f32x4_u *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};")
    lines.append("            }")
    lines.append("        }")
    for r in range(R):
        lines.append(f"        float * drow{r} = s_out + (u64) (jbase + {r}u) * {S_val}u;")
    for r in range(R):
        for c in range(C):
            lines.append(f"        drow{r}[lane + {32*c}u] = s{r}{c};")
    lines.append("        return;")
    return "\n".join(lines)

def emit_gdn_kernel():
    out = []
    out.append(emit_kernel("k_gated_delta_net",
        ["const u8 * q", "const u8 * k", "const u8 * v",
         "const u8 * g", "const u8 * beta", "const u8 * state_in",
         "const u8 * pk", "const u8 * pv", "const u8 * pgb", "const u8 * n_rep",
         "u8 * dst", "float * state_dst",
         "u32 qkv_type", "u32 S", "u32 H", "u32 nt", "u32 ns",
         "u32 K", "u32 kda", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
         "i32 n_pend", "u32 keep", "u32 has_replay",
         "u64 state_seq_stride",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 pk_nb1", "u64 pk_nb2", "u64 pk_nb3",
         "u64 pv_nb1", "u64 pv_nb2", "u64 pv_nb3",
         "u64 pgb_nb1", "u64 pgb_nb2", "u64 pgb_nb3"], """
    const u32 fast_s128 = (S == 128u && kda == 0u && qkv_type == 0u) ? 1u : 0u;
    const u32 tid = LID_X();
    const u32 wg = WG_X();
    const u32 hg = fast_s128 ? (wg >> 3) : wg;
    const u32 h = hg % H;
    const u32 seq = hg / H;
    if (seq >= ns) return;

    __attribute__((address_space(3), aligned(8))) static u64 lds_meta[20];
    if (tid == 0u) {
        const u32 iq1 = h % neq1;
        const u32 ik1 = h % nek1;
        const u32 iq3 = seq / rq3;
        const u32 ik3 = seq / rk3;
        const u64 attn_elems = (u64) S * H * nt * ns;
        float * out_p = (float *) dst;
        lds_meta[0]  = (u64) (q + (u64) iq3 * q_nb3 + (u64) iq1 * q_nb1);
        lds_meta[1]  = q_nb2;
        lds_meta[2]  = (u64) (k + (u64) ik3 * k_nb3 + (u64) ik1 * k_nb1);
        lds_meta[3]  = k_nb2;
        lds_meta[4]  = (u64) (v + (u64) seq * v_nb3 + (u64) h * v_nb1);
        lds_meta[5]  = v_nb2;
        lds_meta[6]  = (u64) (g + (u64) seq * g_nb3 + (u64) h * g_nb1);
        lds_meta[7]  = g_nb2;
        lds_meta[8]  = (u64) (beta + (u64) seq * b_nb3 + (u64) h * b_nb1);
        lds_meta[9]  = b_nb2;
        lds_meta[10] = (u64) (out_p + ((u64) seq * nt * H + h) * S);
        lds_meta[11] = (u64) (out_p + attn_elems + ((u64) seq * H + h) * S * S);
        lds_meta[12] = (u64) S * S * H * ns * 4u;
        lds_meta[13] = (u64) (pk + (u64) seq * pk_nb3 + (u64) ik1 * pk_nb1);
        lds_meta[14] = pk_nb2;
        lds_meta[15] = (u64) (pv + (u64) seq * pv_nb3 + (u64) h * pv_nb1);
        lds_meta[16] = pv_nb2;
        lds_meta[17] = (u64) (pgb + (u64) seq * pgb_nb3 + (u64) h * pgb_nb1);
        lds_meta[18] = pgb_nb2;
        lds_meta[19] = (u64) H * S * 4u;
    }
    BARRIER();

    const float * s_in = (const float *) state_in + (u64) seq * state_seq_stride + (u64) h * S * S;
    const i32 n_r = has_replay ? ((const i32 *) n_rep)[seq] : 0;

    if (fast_s128) {
        // Fast 8-WG/head (bx=128, 16 state rows/WG in VGPRs) path for speculative/MTP
        // replay (has_replay, keep) and multi-snapshot (K > 1) GDN S=128 F32.
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 jbase = ((wg & 7u) * 4u + wid) * 4u;
        const u32 c4 = lane * 4u;

        f32x4 s0 = *(const ssm_gdn_f32x4_u *) (s_in + (u64) (jbase + 0u) * 128u + c4);
        f32x4 s1 = *(const ssm_gdn_f32x4_u *) (s_in + (u64) (jbase + 1u) * 128u + c4);
        f32x4 s2 = *(const ssm_gdn_f32x4_u *) (s_in + (u64) (jbase + 2u) * 128u + c4);
        f32x4 s3 = *(const ssm_gdn_f32x4_u *) (s_in + (u64) (jbase + 3u) * 128u + c4);

        const u32 keep_replay = (has_replay != 0u && keep != 0u) ? 1u : 0u;
        if (has_replay != 0u) {
            for (i32 t = 0; t < n_r; ++t) {
                const f32x4 kv = *(const ssm_gdn_f32x4_u *) ((const u8 *) lds_meta[13] + (u64) t * lds_meta[14] + c4 * 4u);
                const f32x4 vv = *(const ssm_gdn_f32x4_u *) ((const u8 *) lds_meta[15] + (u64) t * lds_meta[16] + jbase * 4u);
                const float gv = *(const float *) ((const u8 *) lds_meta[17] + (u64) t * lds_meta[18]);
                const float bv = ssm_uni_f32_(*(const float *) ((const u8 *) lds_meta[17] + (u64) (n_pend + t) * lds_meta[18]));
                const float gsc = ssm_uni_f32_(fast_expf_(gv));
                s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
                float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
                float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
                float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
                float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
                float sk0, sk1, sk2, sk3;
                ssm_warp_sum4_t_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
                const float d0 = ssm_uni_f32_((vv[0] - sk0) * bv);
                const float d1 = ssm_uni_f32_((vv[1] - sk1) * bv);
                const float d2 = ssm_uni_f32_((vv[2] - sk2) * bv);
                const float d3 = ssm_uni_f32_((vv[3] - sk3) * bv);
                s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
            }
            if (keep_replay != 0u) {
                float * s_out_p = (float *) lds_meta[11];
                *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 0u) * 128u + c4) = s0;
                *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 1u) * 128u + c4) = s1;
                *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 2u) * 128u + c4) = s2;
                *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 3u) * 128u + c4) = s3;
            }
        }

        const float scale = 0.08838834764831845f;
        for (u32 t = 0; t < nt; ++t) {
            const f32x4 qv = *(const ssm_gdn_f32x4_u *) ((const u8 *) lds_meta[0] + (u64) t * lds_meta[1] + c4 * 4u);
            const f32x4 kv = *(const ssm_gdn_f32x4_u *) ((const u8 *) lds_meta[2] + (u64) t * lds_meta[3] + c4 * 4u);
            const f32x4 vv = *(const ssm_gdn_f32x4_u *) ((const u8 *) lds_meta[4] + (u64) t * lds_meta[5] + jbase * 4u);
            const float gv = *(const float *) ((const u8 *) lds_meta[6] + (u64) t * lds_meta[7]);
            const float bv = ssm_uni_f32_(*(const float *) ((const u8 *) lds_meta[8] + (u64) t * lds_meta[9]));
            const float gsc = ssm_uni_f32_(fast_expf_(gv));
            s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
            float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
            float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
            float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
            float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
            float sk0, sk1, sk2, sk3;
            ssm_warp_sum4_t_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
            const float d0 = ssm_uni_f32_((vv[0] - sk0) * bv);
            const float d1 = ssm_uni_f32_((vv[1] - sk1) * bv);
            const float d2 = ssm_uni_f32_((vv[2] - sk2) * bv);
            const float d3 = ssm_uni_f32_((vv[3] - sk3) * bv);
            s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
            float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
            float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
            float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
            float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
            float sq0, sq1, sq2, sq3;
            ssm_warp_sum4_t_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
            if (lane == 0u) {
                float * y_t = (float *) ((u8 *) lds_meta[10] + (u64) t * lds_meta[19]) + jbase;
                *(ssm_gdn_f32x4_u *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};
            }
            if (K > 1u) {
                const u32 slot = nt - 1u - t;
                if (slot < K && (keep_replay == 0u || slot != 0u)) {
                    float * snap = (float *) ((u8 *) lds_meta[11] + (u64) slot * lds_meta[12]);
                    *(ssm_gdn_f32x4_u *) (snap + (u64) (jbase + 0u) * 128u + c4) = s0;
                    *(ssm_gdn_f32x4_u *) (snap + (u64) (jbase + 1u) * 128u + c4) = s1;
                    *(ssm_gdn_f32x4_u *) (snap + (u64) (jbase + 2u) * 128u + c4) = s2;
                    *(ssm_gdn_f32x4_u *) (snap + (u64) (jbase + 3u) * 128u + c4) = s3;
                }
            }
        }
        if (keep_replay == 0u && (K <= 1u || nt == 0u)) {
            float * s_out_p = (float *) lds_meta[11];
            *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 0u) * 128u + c4) = s0;
            *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 1u) * 128u + c4) = s1;
            *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 2u) * 128u + c4) = s2;
            *(ssm_gdn_f32x4_u *) (s_out_p + (u64) (jbase + 3u) * 128u + c4) = s3;
        }
        return;
    }

    const u32 lane = tid;
    float * s_out = (float *) lds_meta[11];
    const u32 esz = (qkv_type == 0u) ? 4u : 2u;
    float scale = 1.0f / sqrtf((float) S);

    // initial state into slot 0 (used as in-place working buffer)
    for (u32 j = lane; j < S; j += 32u) {
        for (u32 i = 0; i < S; ++i) s_out[(u64) j * S + i] = s_in[(u64) j * S + i];
    }

    // replay pending tokens
    if (has_replay) {
        for (i32 t = 0; t < n_r; ++t) {
            const float * kd = (const float *) ((const u8 *) lds_meta[13] + (u64) t * lds_meta[14]);
            const float * vd = (const float *) ((const u8 *) lds_meta[15] + (u64) t * lds_meta[16]);
            const float * gd = (const float *) ((const u8 *) lds_meta[17] + (u64) t * lds_meta[18]);
            float beta_val = *(const float *) ((const u8 *) lds_meta[17] + (u64) (n_pend + t) * lds_meta[18]);
            for (u32 j = lane; j < S; j += 32u) {
                float * row = s_out + (u64) j * S;
                if (kda) {
                    for (u32 i = 0; i < S; ++i) row[i] *= expf(gd[i]);
                } else {
                    float sc = expf(gd[0]);
                    for (u32 i = 0; i < S; ++i) row[i] *= sc;
                }
                float sum = 0.0f;
                for (u32 i = 0; i < S; ++i) sum += row[i] * kd[i];
                float delta = (vd[j] - sum) * beta_val;
                for (u32 i = 0; i < S; ++i) row[i] += kd[i] * delta;
            }
        }
    }

    for (u32 t = 0; t < nt; ++t) {
        const u8 * q_t = (const u8 *) lds_meta[0] + (u64) t * lds_meta[1];
        const u8 * k_t = (const u8 *) lds_meta[2] + (u64) t * lds_meta[3];
        const u8 * v_t = (const u8 *) lds_meta[4] + (u64) t * lds_meta[5];
        const u8 * g_t = (const u8 *) lds_meta[6] + (u64) t * lds_meta[7];
        float beta_val = *(const float *) ((const u8 *) lds_meta[8] + (u64) t * lds_meta[9]);
        float * y_t = (float *) ((u8 *) lds_meta[10] + (u64) t * lds_meta[19]);
        for (u32 j = lane; j < S; j += 32u) {
            float * row = s_out + (u64) j * S;
            if (kda) {
                for (u32 i = 0; i < S; ++i) row[i] *= expf(*(const float *) (g_t + (u64) i * 4u));
            } else {
                float sc = expf(*(const float *) g_t);
                for (u32 i = 0; i < S; ++i) row[i] *= sc;
            }
            float sum = 0.0f;
            for (u32 i = 0; i < S; ++i) {
                float ki = load_float_type(k_t, (u64) i * esz, qkv_type);
                sum += row[i] * ki;
            }
            float vj = load_float_type(v_t, (u64) j * esz, qkv_type);
            float delta = (vj - sum) * beta_val;
            for (u32 i = 0; i < S; ++i) {
                float ki = load_float_type(k_t, (u64) i * esz, qkv_type);
                row[i] += ki * delta;
            }
            float qsum = 0.0f;
            for (u32 i = 0; i < S; ++i) {
                float qi = load_float_type(q_t, (u64) i * esz, qkv_type);
                qsum += row[i] * qi;
            }
            y_t[j] = qsum * scale;
            if (K > 1u) {
                u32 slot = nt - 1u - t;
                if (slot < K) {
                    float * snap = (float *) ((u8 *) lds_meta[11] + (u64) slot * lds_meta[12]) + (u64) j * S;
                    for (u32 i = 0; i < S; ++i) snap[i] = row[i];
                }
            }
        }
    }
    if (has_replay && keep != 0u) {
        for (u32 j = lane; j < S; j += 32u) {
            for (u32 i = 0; i < S; ++i) s_out[(u64) j * S + i] = s_in[(u64) j * S + i];
        }
        for (i32 t = 0; t < n_r; ++t) {
            const float * kd = (const float *) ((const u8 *) lds_meta[13] + (u64) t * lds_meta[14]);
            const float * vd = (const float *) ((const u8 *) lds_meta[15] + (u64) t * lds_meta[16]);
            const float * gd = (const float *) ((const u8 *) lds_meta[17] + (u64) t * lds_meta[18]);
            float beta_val = *(const float *) ((const u8 *) lds_meta[17] + (u64) (n_pend + t) * lds_meta[18]);
            for (u32 j = lane; j < S; j += 32u) {
                float * row = s_out + (u64) j * S;
                if (kda) {
                    for (u32 i = 0; i < S; ++i) row[i] *= expf(gd[i]);
                } else {
                    float sc = expf(gd[0]);
                    for (u32 i = 0; i < S; ++i) row[i] *= sc;
                }
                float sum = 0.0f;
                for (u32 i = 0; i < S; ++i) sum += row[i] * kd[i];
                float delta = (vd[j] - sum) * beta_val;
                for (u32 i = 0; i < S; ++i) row[i] += kd[i] * delta;
            }
        }
    }
"""))
    return out

def emit_wave6_mega_gdn_kernels():
    """Wave-6A Intra-WG Zero-Barrier Mega-GDN (4 WGs/head, bx=256):
    Fuses CONV_STATE_SSM_SILU + L2_NORM(Q,K) + GDN_S128 + STATE_CPY [+ RMS_NORM_MUL_GATE]
    inside a single launch with ZERO cross-CU global barriers and ZERO buffer_gl0/gl1_inv.
    """
    out = []
    out.append(r"""
typedef int ssm_gdn_i32x4 __attribute__((ext_vector_type(4)));
static inline f32x4 ssm_gdn_ld_dlc_f32x4_(__amdgpu_buffer_rsrc_t rs, u32 voff) {
    union { ssm_gdn_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(rs, (int)voff, 0, 4);
    return u.fv;
}
static inline void ssm_gdn_st_dlc_f32x4_(__amdgpu_buffer_rsrc_t rs, u32 voff, f32x4 val) {
    union { ssm_gdn_i32x4 iv; f32x4 fv; } u;
    u.fv = val;
    __builtin_amdgcn_raw_buffer_store_b128(u.iv, rs, (int)voff, 0, 4);
}
typedef int ssm_gdn_i32x2 __attribute__((ext_vector_type(2)));
typedef float ssm_gdn_f32x2 __attribute__((ext_vector_type(2)));
static inline void ssm_gdn_st_dlc_f32x2_(__amdgpu_buffer_rsrc_t rs, u32 voff, ssm_gdn_f32x2 val) {
    union { ssm_gdn_i32x2 iv; ssm_gdn_f32x2 fv; } u;
    u.fv = val;
    __builtin_amdgcn_raw_buffer_store_b64(u.iv, rs, (int)voff, 0, 4);
}
static inline __attribute__((always_inline)) float ssm_uni_f32_(float x) {
    union { float f; u32 u; } a;
    a.f = x;
    a.u = (u32)__builtin_amdgcn_readfirstlane((int)a.u);
    return a.f;
}
typedef float ssm_gdn_f32x4_u __attribute__((ext_vector_type(4), aligned(4)));
static inline __attribute__((always_inline)) float ssm_norm_scale_(float sum_sq, float sc, float eps) {
    /* eps >= 0: RMS_NORM (sc / sqrt(sum_sq/128 + eps)).
       eps <  0: L2_NORM  (eps = -raw_eps; sc / fmax(sqrt(sum_sq/128), raw_eps/sqrt(128))). */
    const float ms = sum_sq * (1.0f / 128.0f);
    if (__builtin_expect(eps < 0.0f, 0)) {
        const float da = sqrtf(ms);
        const float db = (-eps) * 0.08838834764831845f;
        const float d = (da > db) ? da : db;
        return (d > 0.0f) ? (sc / d) : 0.0f;
    }
    return sc * fast_rsqrtf_(ms + eps);
}
static inline __attribute__((always_inline)) float ssm_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) void ssm_warp_sum4_dpp_(
    float * o0, float * o1, float * o2, float * o3,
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
static inline __attribute__((always_inline)) void ssm_warp_sum4_t_dpp_(
    float * o0, float * o1, float * o2, float * o3,
    float v0, float v1, float v2, float v3) {
    const u32 lane = LID_X() & 31u;
    union { float f; int i; } u0, u1, u2, u3, p0, p1, r0, r1, q0, q1, sw, res, f0, f1, f2, f3;
    u0.f = v0; u1.f = v1; u2.f = v2; u3.f = v3;
    const int a0 = (lane < 16u) ? u0.i : u2.i;
    const int b0 = (lane < 16u) ? u2.i : u0.i;
    const int a1 = (lane < 16u) ? u1.i : u3.i;
    const int b1 = (lane < 16u) ? u3.i : u1.i;
    p0.i = __builtin_amdgcn_permlanex16(b0, b0, 0x76543210u, 0xfedcba98u, 0, 0);
    p1.i = __builtin_amdgcn_permlanex16(b1, b1, 0x76543210u, 0xfedcba98u, 0, 0);
    r0.i = a0; r1.i = a1;
    const float s0 = r0.f + p0.f;
    const float s1 = r1.f + p1.f;
    const bool lo8 = (lane & 8u) == 0u;
    q0.f = lo8 ? s0 : s1;
    q1.f = lo8 ? s1 : s0;
    sw.i = __builtin_amdgcn_ds_swizzle(q1.i, 0x201fu);
    float v = q0.f + sw.f;
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    res.f = t;
    f0.i = __builtin_amdgcn_readlane(res.i, 0);
    f1.i = __builtin_amdgcn_readlane(res.i, 8);
    f2.i = __builtin_amdgcn_readlane(res.i, 16);
    f3.i = __builtin_amdgcn_readlane(res.i, 24);
    *o0 = f0.f; *o1 = f1.f; *o2 = f2.f; *o3 = f3.f;
}
static inline f32x4 ld_glc_g_f32x4_(const __attribute__((address_space(1))) f32x4 * p) {
    f32x4 r;
    __asm__ volatile(
        "global_load_b128 %0, %1, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(r) : "v"(p) : "memory"
    );
    return r;
}
static inline float ssm_gdn_fast_silu_(float x) {
    return x * fast_rcpf_(1.0f + fast_expf_(-x));
}
static inline void wait_vscnt0_(void) {
    __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
}
""")

    gdn_params_base = [
        "const __attribute__((address_space(1))) u8 * conv_si",
        "const __attribute__((address_space(1))) u8 * qkv_in",
        "const __attribute__((address_space(1))) u8 * conv_coef",
        "__attribute__((address_space(1))) u8 * conv_sd",
        "const __attribute__((address_space(1))) u8 * g",
        "const __attribute__((address_space(1))) u8 * beta",
        "const __attribute__((address_space(1))) float * state_in",
        "__attribute__((address_space(1))) float * out_p",
        "__attribute__((address_space(1))) float * state_dst",
        "__attribute__((address_space(1))) u32 * sync_buf",
        "u32 H", "u32 neq1", "u32 nek1",
        "u32 q_ch_base", "u32 k_ch_base", "u32 v_ch_base",
        "u64 si_nb0", "u64 si_nb1", "u64 qkv_nb1", "u64 coef_nb1",
        "u64 g_nb1", "u64 b_nb1",
        "float q_eps", "float q_sc", "float k_eps", "float k_sc",
    ]
    gdn_params_ng = [
        "const __attribute__((address_space(1))) u8 * norm_w",
        "const __attribute__((address_space(1))) u8 * gate_z",
        "__attribute__((address_space(1))) u8 * norm_dst",
        "u64 w_nb1", "u64 z_nb1", "u64 d_nb1",
        "float norm_eps", "u32 umode",
    ]

    ng_epilogue = r"""
    if (norm_dst) {
        wait_vscnt0_();
        BARRIER();
        u32 prev_h = 0u;
        if (LID_X() == 0u) {
            prev_h = __atomic_fetch_add(sync_buf + 128u + h, 1u, __ATOMIC_ACQ_REL);
        }
        if (wid == 0u) {
            prev_h = shfl_u32_(prev_h, 0u);
            if (prev_h == 3u) {
                if (lane == 0u) __atomic_store_n(sync_buf + 128u + h, 0u, __ATOMIC_RELAXED);
                f32x4 ov = ld_glc_g_f32x4_((const __attribute__((address_space(1))) f32x4 *)(out_p + (u64)h * 128u + c4));
                f32x4 wv = *(const __attribute__((address_space(1))) f32x4 *)(norm_w + (u64)h * w_nb1 + c4 * 4u);
                f32x4 zv = *(const __attribute__((address_space(1))) f32x4 *)(gate_z + (u64)h * z_nb1 + c4 * 4u);
                float nsum = ov[0]*ov[0] + ov[1]*ov[1] + ov[2]*ov[2] + ov[3]*ov[3];
                float ntot = ssm_warp_sum_dpp_(nsum);
                float nsc = fast_rsqrtf_(ntot * (1.0f / 128.0f) + norm_eps);
                f32x4 gv_f = ((umode & 1u) == 0u)
                    ? (f32x4){fast_rcpf_(1.0f + fast_expf_(-zv[0])), fast_rcpf_(1.0f + fast_expf_(-zv[1])),
                              fast_rcpf_(1.0f + fast_expf_(-zv[2])), fast_rcpf_(1.0f + fast_expf_(-zv[3]))}
                    : (f32x4){ssm_gdn_fast_silu_(zv[0]), ssm_gdn_fast_silu_(zv[1]),
                              ssm_gdn_fast_silu_(zv[2]), ssm_gdn_fast_silu_(zv[3])};
                *(__attribute__((address_space(1))) f32x4 *)(norm_dst + (u64)h * d_nb1 + c4 * 4u) = (f32x4){
                    ov[0]*nsc*wv[0]*gv_f[0], ov[1]*nsc*wv[1]*gv_f[1],
                    ov[2]*nsc*wv[2]*gv_f[2], ov[3]*nsc*wv[3]*gv_f[3]
                };
            }
        }
    }
"""

    # 1. MALL-resident variant (non-NT, cached S): k_mega_gdn_s128_w4 (norm_dst==nullptr -> conv only)
    for _once in (0,):
        kname = "k_mega_gdn_s128_w4"
        params = gdn_params_base + gdn_params_ng
        ep = ng_epilogue
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f32x4 lds_q[32];
    __attribute__((address_space(3), aligned(16))) static f32x4 lds_k[32];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 h = wg >> 2;
    if (h >= H) return;
    const u32 wg_local = wg & 3u;
    const u32 jbase = (wg_local * 8u + wid) * 4u;
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 c4 = lane * 4u;

    // 1. V conv + silu + immediate exclusive conv_state update (ZERO race)
    float v_lane = 0.0f;
    if (lane < 4u) {{
        u32 ch = v_ch_base + h * 128u + jbase + lane;
        const __attribute__((address_space(1))) u8 * sip = conv_si + (u64)ch * si_nb1;
        float cs0 = *(const __attribute__((address_space(1))) float *)(sip + 0u * si_nb0);
        float cs1 = *(const __attribute__((address_space(1))) float *)(sip + 1u * si_nb0);
        float cs2 = *(const __attribute__((address_space(1))) float *)(sip + 2u * si_nb0);
        float cs3 = *(const __attribute__((address_space(1))) float *)(qkv_in + (u64)ch * qkv_nb1);
        __attribute__((address_space(1))) u8 * sdp = conv_sd + (u64)ch * 12u;
        *(__attribute__((address_space(1))) float *)(sdp + 0u) = cs1;
        *(__attribute__((address_space(1))) float *)(sdp + 4u) = cs2;
        *(__attribute__((address_space(1))) float *)(sdp + 8u) = cs3;
        const __attribute__((address_space(1))) float * cp = (const __attribute__((address_space(1))) float *)(conv_coef + (u64)ch * coef_nb1);
        v_lane = silu_f32_(cs0 * cp[0] + cs1 * cp[1] + cs2 * cp[2] + cs3 * cp[3]);
    }}
    union {{ float f; u32 u; }} vu_;
    vu_.f = v_lane;
    f32x4 vv = (f32x4){{
        u32_as_f32_(shfl_u32_(vu_.u, 0u)),
        u32_as_f32_(shfl_u32_(vu_.u, 1u)),
        u32_as_f32_(shfl_u32_(vu_.u, 2u)),
        u32_as_f32_(shfl_u32_(vu_.u, 3u))
    }};

    // 2. Warp 0 computes Q conv + L2_NORM; Warp 1 computes K conv + L2_NORM; last reader writes back conv_state
    if (wid == 0u || wid == 1u) {{
        const u32 is_k = wid;
        const u32 head_idx = is_k ? ik1 : iq1;
        const u32 ch0 = (is_k ? k_ch_base : q_ch_base) + head_idx * 128u + c4;
        float r1_0, r2_0, r3_0, out0;
        float r1_1, r2_1, r3_1, out1;
        float r1_2, r2_2, r3_2, out2;
        float r1_3, r2_3, r3_3, out3;
        #define MEGA_CONV_CH_(M_, R1_, R2_, R3_, OUT_) do {{ \
            u32 ch_ = ch0 + (M_); \
            const __attribute__((address_space(1))) u8 * sip_ = conv_si + (u64)ch_ * si_nb1; \
            float c0_ = *(const __attribute__((address_space(1))) float *)(sip_ + 0u * si_nb0); \
            R1_ = *(const __attribute__((address_space(1))) float *)(sip_ + 1u * si_nb0); \
            R2_ = *(const __attribute__((address_space(1))) float *)(sip_ + 2u * si_nb0); \
            R3_ = *(const __attribute__((address_space(1))) float *)(qkv_in + (u64)ch_ * qkv_nb1); \
            const __attribute__((address_space(1))) float * cp_ = (const __attribute__((address_space(1))) float *)(conv_coef + (u64)ch_ * coef_nb1); \
            OUT_ = silu_f32_(c0_*cp_[0] + R1_*cp_[1] + R2_*cp_[2] + R3_*cp_[3]); \
        }} while (0)
        MEGA_CONV_CH_(0u, r1_0, r2_0, r3_0, out0);
        MEGA_CONV_CH_(1u, r1_1, r2_1, r3_1, out1);
        MEGA_CONV_CH_(2u, r1_2, r2_2, r3_2, out2);
        MEGA_CONV_CH_(3u, r1_3, r2_3, r3_3, out3);
        #undef MEGA_CONV_CH_
        f32x4 vec = (f32x4){{out0, out1, out2, out3}};
        float sc_ = is_k ? k_sc : q_sc;
        float ep_ = is_k ? k_eps : q_eps;
        if (sc_ != 0.0f) {{
            float sq_ = vec[0]*vec[0] + vec[1]*vec[1] + vec[2]*vec[2] + vec[3]*vec[3];
            vec *= ssm_norm_scale_(ssm_warp_sum_dpp_(sq_), sc_, ep_);
        }}
        if (is_k) lds_k[lane] = vec;
        else      lds_q[lane] = vec;
        const u32 w_tot = 4u * (H / (is_k ? nek1 : neq1));
        __attribute__((address_space(1))) u32 * ctr = sync_buf + (is_k ? 64u : 0u) + head_idx;
        u32 prev = 0u;
        __asm__ volatile("s_waitcnt vmcnt(0)\\n\\ts_waitcnt_vscnt null, 0" ::: "memory");
        if (lane == 0u) prev = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        prev = shfl_u32_(prev, 0u);
        if (prev == w_tot - 1u) {{
            __asm__ volatile("buffer_gl1_inv\\n\\tbuffer_gl0_inv" ::: "memory");
            #define MEGA_WB_CH_(M_, R1_, R2_, R3_) do {{ \
                __attribute__((address_space(1))) u8 * sdp_ = conv_sd + (u64)(ch0 + (M_)) * 12u; \
                *(__attribute__((address_space(1))) float *)(sdp_ + 0u) = R1_; \
                *(__attribute__((address_space(1))) float *)(sdp_ + 4u) = R2_; \
                *(__attribute__((address_space(1))) float *)(sdp_ + 8u) = R3_; \
            }} while (0)
            MEGA_WB_CH_(0u, r1_0, r2_0, r3_0);
            MEGA_WB_CH_(1u, r1_1, r2_1, r3_1);
            MEGA_WB_CH_(2u, r1_2, r2_2, r3_2);
            MEGA_WB_CH_(3u, r1_3, r2_3, r3_3);
            #undef MEGA_WB_CH_
            __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            if (lane == 0u) __atomic_store_n(ctr, 0u, __ATOMIC_RELEASE);
        }}
    }}
    BARRIER();

    // 3. GDN S128 state update + output
    const __attribute__((address_space(1))) float * s_in = state_in + (u64)h * 16384u;
    __attribute__((address_space(1))) float * s_out = state_dst + (u64)h * 16384u;
    f32x4 s0 = *(const __attribute__((address_space(1))) f32x4 *)(s_in + (u64)(jbase + 0u) * 128u + c4);
    f32x4 s1 = *(const __attribute__((address_space(1))) f32x4 *)(s_in + (u64)(jbase + 1u) * 128u + c4);
    f32x4 s2 = *(const __attribute__((address_space(1))) f32x4 *)(s_in + (u64)(jbase + 2u) * 128u + c4);
    f32x4 s3 = *(const __attribute__((address_space(1))) f32x4 *)(s_in + (u64)(jbase + 3u) * 128u + c4);
    const float gv_s = *(const __attribute__((address_space(1))) float *)(g + (u64)h * g_nb1);
    float bv_s = *(const __attribute__((address_space(1))) float *)(beta + (u64)h * b_nb1);
    if ((umode & 2u) != 0u) bv_s = fast_rcpf_(1.0f + fast_expf_(-bv_s));
    const f32x4 qv = lds_q[lane];
    const f32x4 kv = lds_k[lane];
    const float gsc = fast_expf_(gv_s);
    const float scale = 0.08838834764831845f;
    s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
    float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
    float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
    float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
    float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
    float sk0, sk1, sk2, sk3;
    ssm_warp_sum4_t_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
    const float d0 = ssm_uni_f32_((vv[0] - sk0) * bv_s);
    const float d1 = ssm_uni_f32_((vv[1] - sk1) * bv_s);
    const float d2 = ssm_uni_f32_((vv[2] - sk2) * bv_s);
    const float d3 = ssm_uni_f32_((vv[3] - sk3) * bv_s);
    s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
    float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
    float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
    float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
    float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
    float sq0, sq1, sq2, sq3;
    ssm_warp_sum4_t_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
    if (lane == 0u) {{
        *(__attribute__((address_space(1))) f32x4 *)(out_p + (u64)h * 128u + jbase) = (f32x4){{
            sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale
        }};
    }}
{ep}
    *(__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(jbase + 0u) * 128u + c4) = s0;
    *(__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(jbase + 1u) * 128u + c4) = s1;
    *(__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(jbase + 2u) * 128u + c4) = s2;
    *(__attribute__((address_space(1))) f32x4 *)(s_out + (u64)(jbase + 3u) * 128u + c4) = s3;
"""
        out.append(emit_kernel(kname, params, body, "amdgpu_flat_work_group_size(256, 256)"))

    # 2. DRAM-streaming overlapped variant (NT S loads at line 1 + non-unrolled conv -> 40 VGPRs!): k_mega_gdn_s128_w4_ovl_nt
    for _once in (0,):
        kname = "k_mega_gdn_s128_w4_ovl_nt"
        params = gdn_params_base + gdn_params_ng
        ep = ng_epilogue
        body = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_qk[256];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 h = wg >> 2;
    if (h >= H) return;
    const u32 wg_local = wg & 3u;
    const u32 jbase = (wg_local * 8u + wid) * 4u;
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 c4 = lane * 4u;

    // Issue S DLC (aux=4: GL1-cached + MALL no-allocate) loads at line 1 so LPDDR5X latency overlaps 100% with Q/K/V conv
    const __attribute__((address_space(1))) float * s_in = state_in + (u64)h * 16384u;
    const __attribute__((address_space(1))) float * s_in_wg = s_in + (u64)(wg_local * 32u) * 128u;
    __attribute__((address_space(1))) float * s_out = state_dst + (u64)h * 16384u;
    __amdgpu_buffer_rsrc_t rs_s = __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)s_in_wg, (short)0, 16384, 0x31004000u);
    const u32 s_vbase = wid * 2048u + c4 * 4u;
    f32x4 s0 = ssm_gdn_ld_dlc_f32x4_(rs_s, s_vbase +    0u);
    f32x4 s1 = ssm_gdn_ld_dlc_f32x4_(rs_s, s_vbase +  512u);
    f32x4 s2 = ssm_gdn_ld_dlc_f32x4_(rs_s, s_vbase + 1024u);
    f32x4 s3 = ssm_gdn_ld_dlc_f32x4_(rs_s, s_vbase + 1536u);
    const float gv_s = *(const __attribute__((address_space(1))) float *)(g + (u64)h * g_nb1);
    float bv_s = *(const __attribute__((address_space(1))) float *)(beta + (u64)h * b_nb1);
    if ((umode & 2u) != 0u) bv_s = fast_rcpf_(1.0f + fast_expf_(-bv_s));

    // 1. V conv + fast silu + immediate exclusive conv_state update
    float v_lane = 0.0f;
    if (lane < 4u) {{
        u32 ch = v_ch_base + h * 128u + jbase + lane;
        const __attribute__((address_space(1))) u8 * sip = conv_si + (u64)ch * si_nb1;
        float cs0 = *(const __attribute__((address_space(1))) float *)(sip + 0u * si_nb0);
        float cs1 = *(const __attribute__((address_space(1))) float *)(sip + 1u * si_nb0);
        float cs2 = *(const __attribute__((address_space(1))) float *)(sip + 2u * si_nb0);
        float cs3 = *(const __attribute__((address_space(1))) float *)(qkv_in + (u64)ch * qkv_nb1);
        __attribute__((address_space(1))) u8 * sdp = conv_sd + (u64)ch * 12u;
        *(__attribute__((address_space(1))) float *)(sdp + 0u) = cs1;
        *(__attribute__((address_space(1))) float *)(sdp + 4u) = cs2;
        *(__attribute__((address_space(1))) float *)(sdp + 8u) = cs3;
        const __attribute__((address_space(1))) float * cp = (const __attribute__((address_space(1))) float *)(conv_coef + (u64)ch * coef_nb1);
        v_lane = ssm_gdn_fast_silu_(cs0 * cp[0] + cs1 * cp[1] + cs2 * cp[2] + cs3 * cp[3]);
    }}
    union {{ float f; u32 u; }} vu_;
    vu_.f = v_lane;
    f32x4 vv = (f32x4){{
        u32_as_f32_(shfl_u32_(vu_.u, 0u)),
        u32_as_f32_(shfl_u32_(vu_.u, 1u)),
        u32_as_f32_(shfl_u32_(vu_.u, 2u)),
        u32_as_f32_(shfl_u32_(vu_.u, 3u))
    }};

    // 2. Non-unrolled Q/K conv writing straight to LDS (keeps VGPR=40 while S is in flight, fuses scale into q_sc)
    if (wid == 0u || wid == 1u) {{
        const u32 is_k = wid;
        const u32 head_idx = is_k ? ik1 : iq1;
        const u32 ch0 = (is_k ? k_ch_base : q_ch_base) + head_idx * 128u + c4;
        const u32 lbase = is_k ? 128u : 0u;
        float sq_ = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 m = 0u; m < 4u; ++m) {{
            u32 ch_ = ch0 + m;
            const __attribute__((address_space(1))) u8 * sip_ = conv_si + (u64)ch_ * si_nb1;
            float c0_ = *(const __attribute__((address_space(1))) float *)(sip_ + 0u * si_nb0);
            float c1_ = *(const __attribute__((address_space(1))) float *)(sip_ + 1u * si_nb0);
            float c2_ = *(const __attribute__((address_space(1))) float *)(sip_ + 2u * si_nb0);
            float c3_ = *(const __attribute__((address_space(1))) float *)(qkv_in + (u64)ch_ * qkv_nb1);
            const __attribute__((address_space(1))) float * cp_ = (const __attribute__((address_space(1))) float *)(conv_coef + (u64)ch_ * coef_nb1);
            float o_ = ssm_gdn_fast_silu_(c0_*cp_[0] + c1_*cp_[1] + c2_*cp_[2] + c3_*cp_[3]);
            lds_qk[lbase + c4 + m] = o_;
            sq_ += o_ * o_;
        }}
        float sc_ = is_k ? k_sc : q_sc;
        float ep_ = is_k ? k_eps : q_eps;
        const float q_mul = is_k ? 1.0f : 0.08838834764831845f;
        if (sc_ != 0.0f) {{
            float mult = ssm_norm_scale_(ssm_warp_sum_dpp_(sq_), sc_ * q_mul, ep_);
            __attribute__((address_space(3))) f32x4 * lp = (__attribute__((address_space(3))) f32x4 *)(lds_qk + lbase + c4);
            *lp = (*lp) * mult;
        }} else if (!is_k) {{
            __attribute__((address_space(3))) f32x4 * lp = (__attribute__((address_space(3))) f32x4 *)(lds_qk + c4);
            *lp = (*lp) * q_mul;
        }}
        const u32 w_tot = 4u * (H / (is_k ? nek1 : neq1));
        __attribute__((address_space(1))) u32 * ctr = sync_buf + (is_k ? 64u : 0u) + head_idx;
        u32 prev = 0u;
        __asm__ volatile("s_waitcnt vmcnt(0)\\n\\ts_waitcnt_vscnt null, 0" ::: "memory");
        if (lane == 0u) prev = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        prev = shfl_u32_(prev, 0u);
        if (prev == w_tot - 1u) {{
            __asm__ volatile("buffer_gl1_inv\\n\\tbuffer_gl0_inv" ::: "memory");
            #pragma clang loop unroll(disable)
            for (u32 m = 0u; m < 4u; ++m) {{
                u32 ch_ = ch0 + m;
                const __attribute__((address_space(1))) u8 * sip_ = conv_si + (u64)ch_ * si_nb1;
                float c1_ = *(const __attribute__((address_space(1))) float *)(sip_ + 1u * si_nb0);
                float c2_ = *(const __attribute__((address_space(1))) float *)(sip_ + 2u * si_nb0);
                float c3_ = *(const __attribute__((address_space(1))) float *)(qkv_in + (u64)ch_ * qkv_nb1);
                __attribute__((address_space(1))) u8 * sdp_ = conv_sd + (u64)ch_ * 12u;
                *(__attribute__((address_space(1))) float *)(sdp_ + 0u) = c1_;
                *(__attribute__((address_space(1))) float *)(sdp_ + 4u) = c2_;
                *(__attribute__((address_space(1))) float *)(sdp_ + 8u) = c3_;
            }}
            __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            if (lane == 0u) __atomic_store_n(ctr, 0u, __ATOMIC_RELEASE);
        }}
    }}
    BARRIER();

    const f32x4 qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_qk + c4);
    const f32x4 kv = *(const __attribute__((address_space(3))) f32x4 *)(lds_qk + 128u + c4);
    const float gsc = ssm_uni_f32_(fast_expf_(gv_s));
    const float bv_u = ssm_uni_f32_(bv_s);
    s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
    float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
    float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
    float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
    float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
    float sk0, sk1, sk2, sk3;
    ssm_warp_sum4_t_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
    const float d0 = ssm_uni_f32_((vv[0] - sk0) * bv_u);
    const float d1 = ssm_uni_f32_((vv[1] - sk1) * bv_u);
    const float d2 = ssm_uni_f32_((vv[2] - sk2) * bv_u);
    const float d3 = ssm_uni_f32_((vv[3] - sk3) * bv_u);
    s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
    float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
    float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
    float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
    float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
    float sq0, sq1, sq2, sq3;
    ssm_warp_sum4_t_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
    if (lane == 0u) {{
        *(__attribute__((address_space(1))) f32x4 *)(out_p + (u64)h * 128u + jbase) = (f32x4){{
            sq0, sq1, sq2, sq3
        }};
    }}
{ep}
    __attribute__((address_space(1))) float * s_out_wg = s_out + (u64)(wg_local * 32u) * 128u;
    __amdgpu_buffer_rsrc_t rs_so = __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)s_out_wg, (short)0, 16384, 0x31004000u);
    ssm_gdn_st_dlc_f32x4_(rs_so, s_vbase +    0u, s0);
    ssm_gdn_st_dlc_f32x4_(rs_so, s_vbase +  512u, s1);
    ssm_gdn_st_dlc_f32x4_(rs_so, s_vbase + 1024u, s2);
    ssm_gdn_st_dlc_f32x4_(rs_so, s_vbase + 1536u, s3);
"""
        out.append(emit_kernel(kname, params, body, "amdgpu_flat_work_group_size(256, 256)"))

    return out

# === WAVE-13E: UNIVERSAL Q8_0 MV1 / M=2..8 / LARGE-N LM_HEAD KERNELS END ===


# === WAVE-14B: UNIVERSAL HIGH-d_state (nc <= 256+ / ARBITRARY nc) SSM_SCAN KERNELS START ===
def emit_w14b_ssm_kernels():
    out = []

    out.append(r"""
#pragma clang fp contract(fast)
#pragma clang fp reciprocal(on)
typedef const __attribute__((address_space(1))) u8 * __restrict__ w14b_rcptr_t;
typedef __attribute__((address_space(1))) u8 * __restrict__ w14b_rptr_t;
typedef const __attribute__((address_space(1))) float * __restrict__ w14b_rf32_cptr_t;
typedef __attribute__((address_space(1))) float * __restrict__ w14b_rf32_ptr_t;
typedef const __attribute__((address_space(1))) f16 * __restrict__ w14b_rf16_cptr_t;
typedef __attribute__((address_space(1))) f16 * __restrict__ w14b_rf16_ptr_t;
typedef const __attribute__((address_space(1))) i32 * __restrict__ w14b_ri32_cptr_t;
static inline float w14b_log2f_hw_(float x) {
    float r;
    __asm__("v_log_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
static inline float w14b_softplusf_(float x) {
    if (x > 20.0f) return x;
    float e = fast_expf_(x);
    if (e < 0.0625f) {
        return e * (1.0f - e * (0.5f - e * (0.33333334f - e * (0.25f - e * 0.2f))));
    }
    return w14b_log2f_hw_(1.0f + e) * 0.6931471805599453f;
}
""")

    # -------------------------------------------------------------------------
    # 1. Universal Decode & Small-Batch SSM_SCAN F32 (1 <= nc <= 256, K == 1)
    #    - 4 warps/WG (128 thr), 1 warp per head_dim row, 0 LDS, 0 barriers!
    #    - Vectorized 128-bit coalesced paths for nc == 256 and nc == 128!
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_ssm_scan_dec_f32",
        ["w14b_rcptr_t s_in", "w14b_rcptr_t x", "w14b_rcptr_t dt", "w14b_rcptr_t A",
         "w14b_rcptr_t B", "w14b_rcptr_t C", "w14b_ri32_cptr_t ids", "w14b_rptr_t dst", "w14b_rptr_t state_dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns", "u32 a_ne0",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3", "u32 kfd_slc"], r"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 i1   = WG_X() * 4u + wid;
    if (i1 >= nr) return;
    const u32 h   = WG_Y();
    const u32 seq = WG_Z();
    if (h >= nh || seq >= ns) return;

    const i32 slot_in = ids[seq];
    const bool has_in = (slot_in >= 0);
    const u64 row_off = (u64)i1 * nc * 4u;
    const __attribute__((address_space(1))) u8 * sp_in_b  = has_in ? (s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + row_off) : s_in;
    __attribute__((address_space(1))) u8       * st_base  = state_dst ? state_dst : (dst + s_off);
    __attribute__((address_space(1))) u8       * sp_out_b = st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + row_off;
    const u32 g  = h / (nh / ng);
    const u32 ii = i1 + h * nr;
    const __attribute__((address_space(1))) float * Ap = (const __attribute__((address_space(1))) float *)A;

    if (nc == 256u && a_ne0 == 1u &&
        ((((u64)sp_in_b | (u64)sp_out_b | (u64)B | (u64)C | b_nb2 | b_nb3 | c_nb2 | c_nb3) & 15u) == 0u)) {
        const u32 c4 = lane * 4u;
        f32x4 st0 = {0.0f, 0.0f, 0.0f, 0.0f}, st1 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (has_in) {
            if (kfd_slc) {
                const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
                const __attribute__((address_space(1))) u8 * sp_wg = s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 1024u;
                const u32 vbase = uni_u32_(wid) * 1024u + c4 * 4u;
                __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_wg, (short)0, (int)(wg_rows * 1024u), 0x31004000u);
                union { w13e_i32x4 iv; f32x4 fv; } u0, u1;
                u0.iv = __builtin_amdgcn_raw_buffer_load_b128(rs, (int)vbase, 0, 4);
                u1.iv = __builtin_amdgcn_raw_buffer_load_b128(rs, (int)(vbase + 512u), 0, 4);
                st0 = u0.fv; st1 = u1.fv;
            } else {
                st0 = *(const __attribute__((address_space(1))) f32x4 *)(sp_in_b + (u64)c4 * 4u);
                st1 = *(const __attribute__((address_space(1))) f32x4 *)(sp_in_b + (u64)(c4 + 128u) * 4u);
            }
        }
        const float ah_l2 = Ap[h] * 1.4426950408889634f;
        const u64 b_g = (u64)g * 256u * 4u;
        const __attribute__((address_space(1))) u8 * x_row = x  + (u64)seq * x_nb3 + (u64)ii * 4u;
        const __attribute__((address_space(1))) u8 * dt_h  = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
        const __attribute__((address_space(1))) u8 * b_g0  = B  + (u64)seq * b_nb3 + b_g;
        const __attribute__((address_space(1))) u8 * c_g0  = C  + (u64)seq * c_nb3 + b_g;
        for (u32 i2 = 0u; i2 < nt; ++i2) {
            const float xv    = *(const __attribute__((address_space(1))) float *)(x_row + (u64)i2 * x_nb2);
            const float dt_sp = w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_h + (u64)i2 * dt_nb1));
            const float x_dt  = xv * dt_sp;
            const float dA    = exp2f_hw_(dt_sp * ah_l2);
            const __attribute__((address_space(1))) u8 * bp = b_g0 + (u64)i2 * b_nb2;
            const __attribute__((address_space(1))) u8 * cp = c_g0 + (u64)i2 * c_nb2;
            const f32x4 bv0 = *(const __attribute__((address_space(1))) f32x4 *)(bp + (u64)c4 * 4u);
            const f32x4 bv1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + (u64)(c4 + 128u) * 4u);
            const f32x4 cv0 = *(const __attribute__((address_space(1))) f32x4 *)(cp + (u64)c4 * 4u);
            const f32x4 cv1 = *(const __attribute__((address_space(1))) f32x4 *)(cp + (u64)(c4 + 128u) * 4u);
            st0 = st0 * dA + bv0 * x_dt;
            st1 = st1 * dA + bv1 * x_dt;
            const float psum = st0[0]*cv0[0] + st0[1]*cv0[1] + st0[2]*cv0[2] + st0[3]*cv0[3]
                             + st1[0]*cv1[0] + st1[1]*cv1[1] + st1[2]*cv1[2] + st1[3]*cv1[3];
            const float yv = ssm_warp_sum_dpp_(psum);
            if (lane == 0u) {
                const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                *(__attribute__((address_space(1))) float *)(dst + yoff) = yv;
            }
        }
        if (kfd_slc) {
            const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
            __attribute__((address_space(1))) u8 * sp_owg = st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 1024u;
            const u32 vbase = uni_u32_(wid) * 1024u + c4 * 4u;
            __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_owg, (short)0, (int)(wg_rows * 1024u), 0x31004000u);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase, st0);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase + 512u, st1);
        } else {
            *(__attribute__((address_space(1))) f32x4 *)(sp_out_b + (u64)c4 * 4u) = st0;
            *(__attribute__((address_space(1))) f32x4 *)(sp_out_b + (u64)(c4 + 128u) * 4u) = st1;
        }
        return;
    }

    if (nc == 128u && a_ne0 == 1u &&
        ((((u64)sp_in_b | (u64)sp_out_b | (u64)B | (u64)C | b_nb2 | b_nb3 | c_nb2 | c_nb3) & 15u) == 0u)) {
        const u32 c4 = lane * 4u;
        f32x4 st = {0.0f, 0.0f, 0.0f, 0.0f};
        if (has_in) {
            if (kfd_slc) {
                const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
                const __attribute__((address_space(1))) u8 * sp_wg = s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 512u;
                const u32 vbase = uni_u32_(wid) * 512u + c4 * 4u;
                __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_wg, (short)0, (int)(wg_rows * 512u), 0x31004000u);
                union { w13e_i32x4 iv; f32x4 fv; } u0;
                u0.iv = __builtin_amdgcn_raw_buffer_load_b128(rs, (int)vbase, 0, 4);
                st = u0.fv;
            } else {
                st = *(const __attribute__((address_space(1))) f32x4 *)(sp_in_b + (u64)c4 * 4u);
            }
        }
        const float ah_l2 = Ap[h] * 1.4426950408889634f;
        const u64 b_g = (u64)g * 128u * 4u;
        const __attribute__((address_space(1))) u8 * x_row = x  + (u64)seq * x_nb3 + (u64)ii * 4u;
        const __attribute__((address_space(1))) u8 * dt_h  = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
        const __attribute__((address_space(1))) u8 * b_g0  = B  + (u64)seq * b_nb3 + b_g;
        const __attribute__((address_space(1))) u8 * c_g0  = C  + (u64)seq * c_nb3 + b_g;
        for (u32 i2 = 0u; i2 < nt; ++i2) {
            const float xv    = *(const __attribute__((address_space(1))) float *)(x_row + (u64)i2 * x_nb2);
            const float dt_sp = w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_h + (u64)i2 * dt_nb1));
            const float x_dt  = xv * dt_sp;
            const float dA    = exp2f_hw_(dt_sp * ah_l2);
            const f32x4 bv = *(const __attribute__((address_space(1))) f32x4 *)(b_g0 + (u64)i2 * b_nb2 + (u64)c4 * 4u);
            const f32x4 cv = *(const __attribute__((address_space(1))) f32x4 *)(c_g0 + (u64)i2 * c_nb2 + (u64)c4 * 4u);
            st = st * dA + bv * x_dt;
            const float psum = st[0]*cv[0] + st[1]*cv[1] + st[2]*cv[2] + st[3]*cv[3];
            const float yv = ssm_warp_sum_dpp_(psum);
            if (lane == 0u) {
                const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                *(__attribute__((address_space(1))) float *)(dst + yoff) = yv;
            }
        }
        if (kfd_slc) {
            const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
            __attribute__((address_space(1))) u8 * sp_owg = st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 512u;
            const u32 vbase = uni_u32_(wid) * 512u + c4 * 4u;
            __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_owg, (short)0, (int)(wg_rows * 512u), 0x31004000u);
            ssm_gdn_st_dlc_f32x4_(rs_o, vbase, st);
        } else {
            *(__attribute__((address_space(1))) f32x4 *)(sp_out_b + (u64)c4 * 4u) = st;
        }
        return;
    }

    if (nc == 64u && a_ne0 == 1u &&
        ((((u64)sp_in_b | (u64)sp_out_b | (u64)B | (u64)C | b_nb2 | b_nb3 | c_nb2 | c_nb3) & 7u) == 0u)) {
        const u32 c2 = lane * 2u;
        f32x2 st = {0.0f, 0.0f};
        if (has_in) {
            if (kfd_slc) {
                const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
                const __attribute__((address_space(1))) u8 * sp_wg = s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 256u;
                const u32 vbase = uni_u32_(wid) * 256u + c2 * 4u;
                __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_wg, (short)0, (int)(wg_rows * 256u), 0x31004000u);
                typedef int w14b_i32x2_t __attribute__((ext_vector_type(2)));
                union { w14b_i32x2_t iv; f32x2 fv; } u0;
                u0.iv = __builtin_amdgcn_raw_buffer_load_b64(rs, (int)vbase, 0, 4);
                st = u0.fv;
            } else {
                st = *(const __attribute__((address_space(1))) f32x2 *)(sp_in_b + (u64)c2 * 4u);
            }
        }
        const float ah_l2 = Ap[h] * 1.4426950408889634f;
        const u64 b_g = (u64)g * 64u * 4u;
        const __attribute__((address_space(1))) u8 * x_row = x  + (u64)seq * x_nb3 + (u64)ii * 4u;
        const __attribute__((address_space(1))) u8 * dt_h  = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
        const __attribute__((address_space(1))) u8 * b_g0  = B  + (u64)seq * b_nb3 + b_g;
        const __attribute__((address_space(1))) u8 * c_g0  = C  + (u64)seq * c_nb3 + b_g;
        for (u32 i2 = 0u; i2 < nt; ++i2) {
            const float xv    = *(const __attribute__((address_space(1))) float *)(x_row + (u64)i2 * x_nb2);
            const float dt_sp = w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_h + (u64)i2 * dt_nb1));
            const float x_dt  = xv * dt_sp;
            const float dA    = exp2f_hw_(dt_sp * ah_l2);
            const f32x2 bv = *(const __attribute__((address_space(1))) f32x2 *)(b_g0 + (u64)i2 * b_nb2 + (u64)c2 * 4u);
            const f32x2 cv = *(const __attribute__((address_space(1))) f32x2 *)(c_g0 + (u64)i2 * c_nb2 + (u64)c2 * 4u);
            st = st * dA + bv * x_dt;
            const float psum = st[0]*cv[0] + st[1]*cv[1];
            const float yv = ssm_warp_sum_dpp_(psum);
            if (lane == 0u) {
                const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                *(__attribute__((address_space(1))) float *)(dst + yoff) = yv;
            }
        }
        if (kfd_slc) {
            const u32 wg_rows = (nr - WG_X() * 4u < 4u) ? (nr - WG_X() * 4u) : 4u;
            __attribute__((address_space(1))) u8 * sp_owg = st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + (u64)(WG_X() * 4u) * 256u;
            const u32 vbase = uni_u32_(wid) * 256u + c2 * 4u;
            __amdgpu_buffer_rsrc_t rs_o = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp_owg, (short)0, (int)(wg_rows * 256u), 0x31004000u);
            ssm_gdn_st_dlc_f32x2_(rs_o, vbase, st);
        } else {
            *(__attribute__((address_space(1))) f32x2 *)(sp_out_b + (u64)c2 * 4u) = st;
        }
        return;
    }

    const __attribute__((address_space(1))) float * sp_in  = (const __attribute__((address_space(1))) float *)sp_in_b;
    __attribute__((address_space(1))) float       * sp_out = (__attribute__((address_space(1))) float *)sp_out_b;
    float st0 = (has_in && lane +   0u < nc) ? sp_in[lane +   0u] : 0.0f;
    float st1 = (has_in && lane +  32u < nc) ? sp_in[lane +  32u] : 0.0f;
    float st2 = (has_in && lane +  64u < nc) ? sp_in[lane +  64u] : 0.0f;
    float st3 = (has_in && lane +  96u < nc) ? sp_in[lane +  96u] : 0.0f;
    float st4 = (has_in && lane + 128u < nc) ? sp_in[lane + 128u] : 0.0f;
    float st5 = (has_in && lane + 160u < nc) ? sp_in[lane + 160u] : 0.0f;
    float st6 = (has_in && lane + 192u < nc) ? sp_in[lane + 192u] : 0.0f;
    float st7 = (has_in && lane + 224u < nc) ? sp_in[lane + 224u] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (a_ne0 == 1u) {
        a0 = Ap[h];
    } else {
        const __attribute__((address_space(1))) float * ahp = Ap + (u64)h * nc;
        if (lane +   0u < nc) a0 = ahp[lane +   0u];
        if (lane +  32u < nc) a1 = ahp[lane +  32u];
        if (lane +  64u < nc) a2 = ahp[lane +  64u];
        if (lane +  96u < nc) a3 = ahp[lane +  96u];
        if (lane + 128u < nc) a4 = ahp[lane + 128u];
        if (lane + 160u < nc) a5 = ahp[lane + 160u];
        if (lane + 192u < nc) a6 = ahp[lane + 192u];
        if (lane + 224u < nc) a7 = ahp[lane + 224u];
    }
    for (u32 i2 = 0u; i2 < nt; ++i2) {
        const float xv    = *(const __attribute__((address_space(1))) float *)(x + (u64)i2 * x_nb2 + (u64)seq * x_nb3 + (u64)ii * 4u);
        const float dt_sp = w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt + (u64)i2 * dt_nb1 + (u64)seq * dt_nb2 + (u64)h * 4u));
        const float x_dt  = xv * dt_sp;
        const __attribute__((address_space(1))) float * Bp = (const __attribute__((address_space(1))) float *)(B + (u64)i2 * b_nb2 + (u64)seq * b_nb3) + (u64)g * nc;
        const __attribute__((address_space(1))) float * Cp = (const __attribute__((address_space(1))) float *)(C + (u64)i2 * c_nb2 + (u64)seq * c_nb3) + (u64)g * nc;
        float psum = 0.0f;
        if (a_ne0 == 1u) {
            const float dA = fast_expf_(dt_sp * a0);
            if (lane +   0u < nc) { st0 = st0 * dA + Bp[lane +   0u] * x_dt; psum += st0 * Cp[lane +   0u]; }
            if (lane +  32u < nc) { st1 = st1 * dA + Bp[lane +  32u] * x_dt; psum += st1 * Cp[lane +  32u]; }
            if (lane +  64u < nc) { st2 = st2 * dA + Bp[lane +  64u] * x_dt; psum += st2 * Cp[lane +  64u]; }
            if (lane +  96u < nc) { st3 = st3 * dA + Bp[lane +  96u] * x_dt; psum += st3 * Cp[lane +  96u]; }
            if (lane + 128u < nc) { st4 = st4 * dA + Bp[lane + 128u] * x_dt; psum += st4 * Cp[lane + 128u]; }
            if (lane + 160u < nc) { st5 = st5 * dA + Bp[lane + 160u] * x_dt; psum += st5 * Cp[lane + 160u]; }
            if (lane + 192u < nc) { st6 = st6 * dA + Bp[lane + 192u] * x_dt; psum += st6 * Cp[lane + 192u]; }
            if (lane + 224u < nc) { st7 = st7 * dA + Bp[lane + 224u] * x_dt; psum += st7 * Cp[lane + 224u]; }
        } else {
            if (lane +   0u < nc) { st0 = st0 * fast_expf_(dt_sp * a0) + Bp[lane +   0u] * x_dt; psum += st0 * Cp[lane +   0u]; }
            if (lane +  32u < nc) { st1 = st1 * fast_expf_(dt_sp * a1) + Bp[lane +  32u] * x_dt; psum += st1 * Cp[lane +  32u]; }
            if (lane +  64u < nc) { st2 = st2 * fast_expf_(dt_sp * a2) + Bp[lane +  64u] * x_dt; psum += st2 * Cp[lane +  64u]; }
            if (lane +  96u < nc) { st3 = st3 * fast_expf_(dt_sp * a3) + Bp[lane +  96u] * x_dt; psum += st3 * Cp[lane +  96u]; }
            if (lane + 128u < nc) { st4 = st4 * fast_expf_(dt_sp * a4) + Bp[lane + 128u] * x_dt; psum += st4 * Cp[lane + 128u]; }
            if (lane + 160u < nc) { st5 = st5 * fast_expf_(dt_sp * a5) + Bp[lane + 160u] * x_dt; psum += st5 * Cp[lane + 160u]; }
            if (lane + 192u < nc) { st6 = st6 * fast_expf_(dt_sp * a6) + Bp[lane + 192u] * x_dt; psum += st6 * Cp[lane + 192u]; }
            if (lane + 224u < nc) { st7 = st7 * fast_expf_(dt_sp * a7) + Bp[lane + 224u] * x_dt; psum += st7 * Cp[lane + 224u]; }
        }
        const float yv = ssm_warp_sum_dpp_(psum);
        if (lane == 0u) {
            const u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
            *(__attribute__((address_space(1))) float *)(dst + yoff) = yv;
        }
    }
    if (lane +   0u < nc) sp_out[lane +   0u] = st0;
    if (lane +  32u < nc) sp_out[lane +  32u] = st1;
    if (lane +  64u < nc) sp_out[lane +  64u] = st2;
    if (lane +  96u < nc) sp_out[lane +  96u] = st3;
    if (lane + 128u < nc) sp_out[lane + 128u] = st4;
    if (lane + 160u < nc) sp_out[lane + 160u] = st5;
    if (lane + 192u < nc) sp_out[lane + 192u] = st6;
    if (lane + 224u < nc) sp_out[lane + 224u] = st7;
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # k_ssm_scan_dec_wide_f32 folded into k_ssm_scan_f32 (is_dec_wide=1)

    # -------------------------------------------------------------------------
    # 3. Merged Stage 0+1: k_ssm_chunk_prep_f32 (mode=0: CB_T, mode=1: State H32)
    #    - 128 threads, 17 KiB shared LDS (mode=0 overlays lds_X/lds_B with 0 extra LDS)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_ssm_chunk_prep_f32",
        ["w14b_rcptr_t x", "w14b_rcptr_t dt", "w14b_rcptr_t A", "w14b_rcptr_t B", "w14b_rcptr_t C",
         "w14b_rf32_ptr_t scratch_a", "w14b_rf32_ptr_t scratch_b",
         "u32 nc", "u32 nc_pad", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns",
         "u32 M_seg", "u32 seg_t0", "u32 r_blks",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3",
         "u32 mode"], r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_X[64 * 64];   // 8,192 B (mode=0: lds_B_cb, mode=1: lds_X)
    __attribute__((address_space(3), aligned(16))) static f16   lds_B[128 * 32];  // 8,192 B (mode=0: lds_C_cb, mode=1: lds_B)
    __attribute__((address_space(3), aligned(16))) static float lds_dt[64];       //   256 B
    __attribute__((address_space(3), aligned(16))) static float lds_eg[64];       //   256 B
    __attribute__((address_space(3), aligned(16))) static float lds_red[8];       //    32 B

    if (mode == 0u) {
    __attribute__((address_space(3))) f16 * lds_B_cb = lds_X;
    __attribute__((address_space(3))) f16 * lds_C_cb = lds_B;
    w14b_rf32_ptr_t scratch_CB = scratch_a;

    const u32 blk_id = WG_X();
    const u32 gs     = WG_Y();
    const u32 c      = WG_Z();
    const u32 t0     = seg_t0 + c * 64u;
    const u32 g      = gs % ng;
    const u32 seq    = gs / ng;
    if (blk_id >= 10u || t0 >= nt || seq >= ns) return;

    const u32 br = (blk_id == 0u) ? 0u : ((blk_id <= 2u) ? 1u : ((blk_id <= 5u) ? 2u : 3u));
    const u32 bm = blk_id - ((br * (br + 1u)) >> 1);

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 clen = (t0 + 64u <= nt) ? 64u : (nt - t0);

    const __attribute__((address_space(1))) u8 * b_seq = B + (u64)seq * b_nb3 + (u64)g * nc * 4u;
    const __attribute__((address_space(1))) u8 * c_seq = C + (u64)seq * c_nb3 + (u64)g * nc * 4u;
    const bool fast_b = ((nc & 7u) == 0u) && ((((u64)b_seq | b_nb2) & 15u) == 0u);
    const bool fast_c = ((nc & 7u) == 0u) && ((((u64)c_seq | c_nb2) & 15u) == 0u);

    const u32 r0    = tid >> 4;
    const u32 c8    = tid & 15u;
    const u32 sub_w = c8 >> 2;
    const u32 lc4   = c8 & 3u;

    f32x8 acc = {0,0,0,0,0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 k0 = 0u; k0 < nc; k0 += 128u) {
        const u32 col = k0 + c8 * 8u;
        #pragma unroll
        for (u32 p = 0u; p < 2u; ++p) {
            const u32 rl = r0 + p * 8u;
            const u32 mb = bm * 16u + rl;
            const u32 rc = br * 16u + rl;
            u32x4 vb = {0,0,0,0}, vc = {0,0,0,0};
            if (col < nc) {
                if (mb < clen) {
                    const __attribute__((address_space(1))) float * bp = (const __attribute__((address_space(1))) float *)(b_seq + (u64)(t0 + mb) * b_nb2);
                    if (fast_b) {
                        const f32x4 b0 = *(const __attribute__((address_space(1))) f32x4 *)(bp + col);
                        const f32x4 b1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + col + 4u);
                        vb = (u32x4){pack_f16x2_(b0[0],b0[1]), pack_f16x2_(b0[2],b0[3]), pack_f16x2_(b1[0],b1[1]), pack_f16x2_(b1[2],b1[3])};
                    } else {
                        const f32x4 b0 = {col+0u<nc?bp[col+0u]:0.0f, col+1u<nc?bp[col+1u]:0.0f, col+2u<nc?bp[col+2u]:0.0f, col+3u<nc?bp[col+3u]:0.0f};
                        const f32x4 b1 = {col+4u<nc?bp[col+4u]:0.0f, col+5u<nc?bp[col+5u]:0.0f, col+6u<nc?bp[col+6u]:0.0f, col+7u<nc?bp[col+7u]:0.0f};
                        vb = (u32x4){pack_f16x2_(b0[0],b0[1]), pack_f16x2_(b0[2],b0[3]), pack_f16x2_(b1[0],b1[1]), pack_f16x2_(b1[2],b1[3])};
                    }
                }
                if (rc < clen) {
                    const __attribute__((address_space(1))) float * cp = (const __attribute__((address_space(1))) float *)(c_seq + (u64)(t0 + rc) * c_nb2);
                    if (fast_c) {
                        const f32x4 c0 = *(const __attribute__((address_space(1))) f32x4 *)(cp + col);
                        const f32x4 c1 = *(const __attribute__((address_space(1))) f32x4 *)(cp + col + 4u);
                        vc = (u32x4){pack_f16x2_(c0[0],c0[1]), pack_f16x2_(c0[2],c0[3]), pack_f16x2_(c1[0],c1[1]), pack_f16x2_(c1[2],c1[3])};
                    } else {
                        const f32x4 c0 = {col+0u<nc?cp[col+0u]:0.0f, col+1u<nc?cp[col+1u]:0.0f, col+2u<nc?cp[col+2u]:0.0f, col+3u<nc?cp[col+3u]:0.0f};
                        const f32x4 c1 = {col+4u<nc?cp[col+4u]:0.0f, col+5u<nc?cp[col+5u]:0.0f, col+6u<nc?cp[col+6u]:0.0f, col+7u<nc?cp[col+7u]:0.0f};
                        vc = (u32x4){pack_f16x2_(c0[0],c0[1]), pack_f16x2_(c0[2],c0[3]), pack_f16x2_(c1[0],c1[1]), pack_f16x2_(c1[2],c1[3])};
                    }
                }
            }
            const u32 sw = (rl >> 1) & 3u;
            const u32 lds_off = sub_w * 512u + rl * 32u + (lc4 ^ sw) * 8u;
            *(__attribute__((address_space(3))) u32x4 *)(lds_B_cb + lds_off) = vb;
            *(__attribute__((address_space(3))) u32x4 *)(lds_C_cb + lds_off) = vc;
        }
        BARRIER();

        if (k0 + wid * 32u < nc) {
            __builtin_amdgcn_s_setprio(1);
            const f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_B_cb + wid * 512u, lrc, 0u);
            const f16x16 fc0 = lds_load_f16x16_bk32_s_(lds_C_cb + wid * 512u, lrc, 0u);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fc0, acc);
            if (k0 + wid * 32u + 16u < nc) {
                const f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_B_cb + wid * 512u, lrc, 16u);
                const f16x16 fc1 = lds_load_f16x16_bk32_s_(lds_C_cb + wid * 512u, lrc, 16u);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fc1, acc);
            }
            __builtin_amdgcn_s_setprio(0);
        }
        BARRIER();
    }

    __attribute__((address_space(3))) float * lds_red_cb = (__attribute__((address_space(3))) float *)lds_B_cb;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        lds_red_cb[wid * 256u + (lh + ii * 2u) * 16u + lrc] = acc[ii];
    }
    BARRIER();

    if (wid == 0u) {
        const u64 cg_base = ((u64)gs * M_seg + c) * 4096u;
        const u32 r = br * 16u + lrc;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 m_loc = lh + ii * 2u;
            const u32 idx   = m_loc * 16u + lrc;
            const float val = lds_red_cb[idx] + lds_red_cb[256u + idx] + lds_red_cb[512u + idx] + lds_red_cb[768u + idx];
            const u32 m     = bm * 16u + m_loc;
            scratch_CB[cg_base + (u64)m * 64u + r] = val;
        }
    }
    return;
    }

    // mode == 1: State H32
    w14b_rf32_ptr_t scratch_H32 = scratch_a;
    w14b_rf32_ptr_t scratch_G   = scratch_b;

    const u32 wg_x   = WG_X();
    const u32 r_blk  = (r_blks == 1u) ? 0u : (wg_x % r_blks);
    const u32 c_tile = (r_blks == 1u) ? wg_x : (wg_x / r_blks);
    const u32 rbase  = r_blk * 64u;
    const u32 c_base = c_tile * 128u;
    const u32 hs     = WG_Y();
    const u32 c      = WG_Z();
    const u32 t0     = seg_t0 + c * 64u;
    const u32 h      = hs % nh;
    const u32 seq    = hs / nh;
    if (rbase >= nr || c_base >= nc_pad || t0 >= nt || seq >= ns) return;

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 clen = (t0 + 64u <= nt) ? 64u : (nt - t0);
    const u32 g    = h / (nh / ng);
    const float ah = ((const __attribute__((address_space(1))) float *)A)[h];

    const __attribute__((address_space(1))) u8 * x_seq  = x  + (u64)seq * x_nb3  + (u64)h * nr * 4u;
    const __attribute__((address_space(1))) u8 * dt_seq = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
    const __attribute__((address_space(1))) u8 * b_seq  = B  + (u64)seq * b_nb3  + (u64)g * nc * 4u;
    const bool fast_b = (c_base + 128u <= nc) && ((((u64)(b_seq + (u64)c_base * 4u) | b_nb2) & 15u) == 0u);
    const bool fast_x = (rbase + 64u <= nr) && ((((u64)(x_seq + (u64)rbase * 4u) | x_nb2) & 7u) == 0u);

    if (wid == 0u) {
        const u32 i0 = lane * 2u, i1 = i0 + 1u;
        const float dt0 = (i0 < clen) ? w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_seq + (u64)(t0 + i0) * dt_nb1)) : 0.0f;
        const float dt1 = (i1 < clen) ? w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_seq + (u64)(t0 + i1) * dt_nb1)) : 0.0f;
        lds_dt[i0] = dt0;
        lds_dt[i1] = dt1;
        const float g0 = dt0 * ah * 1.4426950408889634f;
        const float g1 = dt1 * ah * 1.4426950408889634f;
        float psum = g0 + g1;
        #pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1) {
            union { float f; u32 u; } gu, pu;
            gu.f = psum;
            const u32 src_l = (lane >= off) ? (lane - off) : lane;
            pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
            if (lane >= off) psum += pu.f;
        }
        union { float f; u32 u; } pru;
        pru.f = psum;
        pru.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane > 0u ? (lane - 1u) : 0u) * 4u), (int)pru.u);
        const float prev = (lane > 0u) ? pru.f : 0.0f;
        const float gam0 = prev + g0;
        const float gam1 = gam0 + g1;
        union { float f; u32 u; } ge;
        ge.f = gam1;
        ge.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)ge.u);
        const float gend = ge.f;
        const float gmin = -warp_max_dpp_(-fminf_(gam0, gam1));
        const float gdshift = fmaxf_(0.0f, gend - gmin);
        lds_eg[i0] = (i0 < clen) ? exp2f_hw_(gend - gam0 - gdshift) : 0.0f;
        lds_eg[i1] = (i1 < clen) ? exp2f_hw_(gend - gam1 - gdshift) : 0.0f;
        if (lane == 0u) {
            lds_red[4] = gend;
            lds_red[5] = gdshift;
            if (wg_x == 0u) scratch_G[(u64)hs * M_seg + c] = gend * 0.6931471805599453f;
        }
    }

    const u32 ch0 = rbase + lane * 2u;
    const u32 ch1 = ch0 + 1u;
    #define W14B_LDX2_(DST_, RTOK_) do { \
        const u32 rt_ = (RTOK_); \
        if (rt_ < clen) { \
            const __attribute__((address_space(1))) float * xp_ = (const __attribute__((address_space(1))) float *)(x_seq + (u64)(t0 + rt_) * x_nb2); \
            if (fast_x) { (DST_) = *(const __attribute__((address_space(1))) f32x2 *)(xp_ + ch0); } \
            else { (DST_) = (f32x2){(ch0 < nr) ? xp_[ch0] : 0.0f, (ch1 < nr) ? xp_[ch1] : 0.0f}; } \
        } else { (DST_) = (f32x2){0.0f, 0.0f}; } \
    } while (0)
    f32x2 x00, x01, x02, x03, x04, x05, x06, x07;
    f32x2 x10, x11, x12, x13, x14, x15, x16, x17;
    const u32 r_tk0 = wid * 8u;
    const u32 r_tk1 = 32u + wid * 8u;
    W14B_LDX2_(x00, r_tk0 + 0u); W14B_LDX2_(x01, r_tk0 + 1u); W14B_LDX2_(x02, r_tk0 + 2u); W14B_LDX2_(x03, r_tk0 + 3u);
    W14B_LDX2_(x04, r_tk0 + 4u); W14B_LDX2_(x05, r_tk0 + 5u); W14B_LDX2_(x06, r_tk0 + 6u); W14B_LDX2_(x07, r_tk0 + 7u);
    W14B_LDX2_(x10, r_tk1 + 0u); W14B_LDX2_(x11, r_tk1 + 1u); W14B_LDX2_(x12, r_tk1 + 2u); W14B_LDX2_(x13, r_tk1 + 3u);
    W14B_LDX2_(x14, r_tk1 + 4u); W14B_LDX2_(x15, r_tk1 + 5u); W14B_LDX2_(x16, r_tk1 + 6u); W14B_LDX2_(x17, r_tk1 + 7u);
    #undef W14B_LDX2_
    BARRIER();

    x00 *= lds_dt[r_tk0 + 0u]; x01 *= lds_dt[r_tk0 + 1u]; x02 *= lds_dt[r_tk0 + 2u]; x03 *= lds_dt[r_tk0 + 3u];
    x04 *= lds_dt[r_tk0 + 4u]; x05 *= lds_dt[r_tk0 + 5u]; x06 *= lds_dt[r_tk0 + 6u]; x07 *= lds_dt[r_tk0 + 7u];
    x10 *= lds_dt[r_tk1 + 0u]; x11 *= lds_dt[r_tk1 + 1u]; x12 *= lds_dt[r_tk1 + 2u]; x13 *= lds_dt[r_tk1 + 3u];
    x14 *= lds_dt[r_tk1 + 4u]; x15 *= lds_dt[r_tk1 + 5u]; x16 *= lds_dt[r_tk1 + 6u]; x17 *= lds_dt[r_tk1 + 7u];
    float xm = 0.0f;
    #define W14B_XM2_(V_) do { xm = fmaxf_(xm, fmaxf_(fabsf((V_)[0]), fabsf((V_)[1]))); } while (0)
    W14B_XM2_(x00); W14B_XM2_(x01); W14B_XM2_(x02); W14B_XM2_(x03);
    W14B_XM2_(x04); W14B_XM2_(x05); W14B_XM2_(x06); W14B_XM2_(x07);
    W14B_XM2_(x10); W14B_XM2_(x11); W14B_XM2_(x12); W14B_XM2_(x13);
    W14B_XM2_(x14); W14B_XM2_(x15); W14B_XM2_(x16); W14B_XM2_(x17);
    #undef W14B_XM2_
    xm = warp_max_dpp_(xm);
    if (lane == 0u) lds_red[wid] = xm;
    BARRIER();

    const float xmax = fmaxf_(fmaxf_(lds_red[0], lds_red[1]), fmaxf_(lds_red[2], lds_red[3]));
    const float x_scale = (xmax > 256.0f) ? (xmax * 0.00390625f)
                        : ((xmax > 1e-25f && xmax < 1e-2f) ? (xmax * 16.0f) : 1.0f);
    const float x_inv = __builtin_amdgcn_rcpf(x_scale);

    // Store ALL 64 tokens of X into lds_X (64x64 bk64_s) immediately -> frees 8 VGPRs!
    {
        const u32x4 xa0 = {
            pack_f16x2_(x00[0]*x_inv, x01[0]*x_inv), pack_f16x2_(x02[0]*x_inv, x03[0]*x_inv),
            pack_f16x2_(x04[0]*x_inv, x05[0]*x_inv), pack_f16x2_(x06[0]*x_inv, x07[0]*x_inv)};
        const u32x4 xb0 = {
            pack_f16x2_(x00[1]*x_inv, x01[1]*x_inv), pack_f16x2_(x02[1]*x_inv, x03[1]*x_inv),
            pack_f16x2_(x04[1]*x_inv, x05[1]*x_inv), pack_f16x2_(x06[1]*x_inv, x07[1]*x_inv)};
        const u32x4 xa1 = {
            pack_f16x2_(x10[0]*x_inv, x11[0]*x_inv), pack_f16x2_(x12[0]*x_inv, x13[0]*x_inv),
            pack_f16x2_(x14[0]*x_inv, x15[0]*x_inv), pack_f16x2_(x16[0]*x_inv, x17[0]*x_inv)};
        const u32x4 xb1 = {
            pack_f16x2_(x10[1]*x_inv, x11[1]*x_inv), pack_f16x2_(x12[1]*x_inv, x13[1]*x_inv),
            pack_f16x2_(x14[1]*x_inv, x15[1]*x_inv), pack_f16x2_(x16[1]*x_inv, x17[1]*x_inv)};
        const u32 s0 = (lane >> 2) & 1u;
        const u32 s1 = s0 ^ 1u;
        const u32 r0 = lane * 2u + s0;
        const u32 r1 = lane * 2u + s1;
        *(__attribute__((address_space(3))) u32x4 *)(lds_X + r0 * 64u + (wid ^ (r0 & 7u)) * 8u) = (s0 == 0u) ? xa0 : xb0;
        *(__attribute__((address_space(3))) u32x4 *)(lds_X + r1 * 64u + (wid ^ (r1 & 7u)) * 8u) = (s1 == 0u) ? xa0 : xb0;
        *(__attribute__((address_space(3))) u32x4 *)(lds_X + r0 * 64u + ((4u + wid) ^ (r0 & 7u)) * 8u) = (s0 == 0u) ? xa1 : xb1;
        *(__attribute__((address_space(3))) u32x4 *)(lds_X + r1 * 64u + ((4u + wid) ^ (r1 & 7u)) * 8u) = (s1 == 0u) ? xa1 : xb1;
    }

    const u32 d_loc = lane * 4u;
    const u32 d0    = c_base + d_loc;
    #define W14B_LDB1_(OUT_, RK_) do { \
        const u32 rk_ = (RK_); \
        if (rk_ < clen) { \
            const __attribute__((address_space(1))) float * bp_ = (const __attribute__((address_space(1))) float *)(b_seq + (u64)(t0 + rk_) * b_nb2); \
            const float eg_ = lds_eg[rk_]; \
            (OUT_) = (f32x4){ \
                (d0+0u < nc) ? bp_[d0+0u]*eg_ : 0.0f, (d0+1u < nc) ? bp_[d0+1u]*eg_ : 0.0f, \
                (d0+2u < nc) ? bp_[d0+2u]*eg_ : 0.0f, (d0+3u < nc) ? bp_[d0+3u]*eg_ : 0.0f}; \
        } else { (OUT_) = (f32x4){0,0,0,0}; } \
    } while (0)

    #define W14B_LDB2_PAIR_(RT_, W_, B0_, B1_, B2_, B3_) do { \
        f32x4 ta_, tb_; \
        if (fast_b) { \
            ta_ = ((RT_)+0u < clen) ? (*(const __attribute__((address_space(1))) f32x4 *)(b_seq + (u64)(t0+(RT_)+0u)*b_nb2 + (u64)d0*4u) * lds_eg[(RT_)+0u]) : (f32x4){0,0,0,0}; \
            tb_ = ((RT_)+1u < clen) ? (*(const __attribute__((address_space(1))) f32x4 *)(b_seq + (u64)(t0+(RT_)+1u)*b_nb2 + (u64)d0*4u) * lds_eg[(RT_)+1u]) : (f32x4){0,0,0,0}; \
        } else { \
            W14B_LDB1_(ta_, (RT_)+0u); \
            W14B_LDB1_(tb_, (RT_)+1u); \
        } \
        (B0_)[(W_)] = pack_f16x2_(ta_[0], tb_[0]); \
        (B1_)[(W_)] = pack_f16x2_(ta_[1], tb_[1]); \
        (B2_)[(W_)] = pack_f16x2_(ta_[2], tb_[2]); \
        (B3_)[(W_)] = pack_f16x2_(ta_[3], tb_[3]); \
    } while (0)

    #define W14B_LDB8_PACK_(RTB_, B0_, B1_, B2_, B3_) do { \
        W14B_LDB2_PAIR_((RTB_)+0u, 0, B0_, B1_, B2_, B3_); \
        W14B_LDB2_PAIR_((RTB_)+2u, 1, B0_, B1_, B2_, B3_); \
        W14B_LDB2_PAIR_((RTB_)+4u, 2, B0_, B1_, B2_, B3_); \
        W14B_LDB2_PAIR_((RTB_)+6u, 3, B0_, B1_, B2_, B3_); \
    } while (0)

    #define W14B_STB1_(P_, B0_, B1_, B2_, B3_) do { \
        const u32 s_  = (P_) ^ bperm_; \
        const u32 rb_ = d_loc + s_; \
        const u32 sw_ = (rb_ >> 1) & 3u; \
        const u32x4 vb_ = (s_ == 0u) ? (B0_) : ((s_ == 1u) ? (B1_) : ((s_ == 2u) ? (B2_) : (B3_))); \
        *(__attribute__((address_space(3))) u32x4 *)(lds_B + rb_ * 32u + (wid ^ sw_) * 8u) = vb_; \
    } while (0)

    #define W14B_STB_BK32S_(B0_, B1_, B2_, B3_) do { \
        const u32 bperm_ = (lane & 3u) ^ ((lane >> 2) & 1u); \
        W14B_STB1_(0u, B0_, B1_, B2_, B3_); \
        W14B_STB1_(1u, B0_, B1_, B2_, B3_); \
        W14B_STB1_(2u, B0_, B1_, B2_, B3_); \
        W14B_STB1_(3u, B0_, B1_, B2_, B3_); \
    } while (0)

    {
        u32x4 b0, b1, b2, b3;
        W14B_LDB8_PACK_(r_tk0, b0, b1, b2, b3);
        W14B_STB_BK32S_(b0, b1, b2, b3);
    }
    BARRIER();

    const u32 wm   = wid & 1u;
    const u32 wn   = wid >> 1;
    const u32 w_d0 = wn * 64u;
    f32x8 a00 = {0,0,0,0,0,0,0,0}, a01 = {0,0,0,0,0,0,0,0}, a02 = {0,0,0,0,0,0,0,0}, a03 = {0,0,0,0,0,0,0,0};
    f32x8 a10 = {0,0,0,0,0,0,0,0}, a11 = {0,0,0,0,0,0,0,0}, a12 = {0,0,0,0,0,0,0,0}, a13 = {0,0,0,0,0,0,0,0};

    #define W14B_STATE_WMMA_KS_(KS_X_, KS_B_) do { \
        const f16x16 fx0_ = lds_load_f16x16_bk64_s_(lds_X, wm * 32u +  0u + lrc, (KS_X_)); \
        const f16x16 fx1_ = lds_load_f16x16_bk64_s_(lds_X, wm * 32u + 16u + lrc, (KS_X_)); \
        { const f16x16 fb_ = lds_load_f16x16_bk32_s_(lds_B, w_d0 +  0u + lrc, (KS_B_)); \
          a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx0_, fb_, a00); \
          a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx1_, fb_, a10); } \
        if (c_base + w_d0 + 16u < nc_pad) { const f16x16 fb_ = lds_load_f16x16_bk32_s_(lds_B, w_d0 + 16u + lrc, (KS_B_)); \
          a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx0_, fb_, a01); \
          a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx1_, fb_, a11); } \
        if (c_base + w_d0 + 32u < nc_pad) { const f16x16 fb_ = lds_load_f16x16_bk32_s_(lds_B, w_d0 + 32u + lrc, (KS_B_)); \
          a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx0_, fb_, a02); \
          a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx1_, fb_, a12); } \
        if (c_base + w_d0 + 48u < nc_pad) { const f16x16 fb_ = lds_load_f16x16_bk32_s_(lds_B, w_d0 + 48u + lrc, (KS_B_)); \
          a03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx0_, fb_, a03); \
          a13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fx1_, fb_, a13); } \
    } while (0)

    if (c_base + w_d0 < nc_pad) {
        __builtin_amdgcn_s_setprio(1);
        W14B_STATE_WMMA_KS_(0u, 0u);
        W14B_STATE_WMMA_KS_(16u, 16u);
        __builtin_amdgcn_s_setprio(0);
    }

    if (clen > 32u) {
        u32x4 b0, b1, b2, b3;
        W14B_LDB8_PACK_(r_tk1, b0, b1, b2, b3);
        BARRIER();
        W14B_STB_BK32S_(b0, b1, b2, b3);
        BARRIER();
        if (c_base + w_d0 < nc_pad) {
            __builtin_amdgcn_s_setprio(1);
            W14B_STATE_WMMA_KS_(32u, 0u);
            W14B_STATE_WMMA_KS_(48u, 16u);
            __builtin_amdgcn_s_setprio(0);
        }
    }
    #undef W14B_LDB1_
    #undef W14B_LDB2_PAIR_
    #undef W14B_LDB8_PACK_
    #undef W14B_STB1_
    #undef W14B_STB_BK32S_
    #undef W14B_STATE_WMMA_KS_

    // 4. Exact FP32 store H_c -> scratch_H32 (bit-accurate inter-chunk state -> final state!)
    if (c_base + w_d0 < nc_pad) {
        const float sc = x_scale * exp2f_hw_(lds_red[5]);
        const u64 h_row0 = ((u64)hs * M_seg + c) * (u64)nr;
        const u32 c0 = c_base + w_d0 +  0u + lrc;
        const u32 c1 = c_base + w_d0 + 16u + lrc;
        const u32 c2 = c_base + w_d0 + 32u + lrc;
        const u32 c3 = c_base + w_d0 + 48u + lrc;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 ra = rbase + wm * 32u +  0u + lh + ii * 2u;
            const u32 rb = rbase + wm * 32u + 16u + lh + ii * 2u;
            if (ra < nr) {
                const u64 off = (h_row0 + ra) * nc_pad;
                if (c0 < nc_pad) scratch_H32[off + c0] = a00[ii] * sc;
                if (c1 < nc_pad) scratch_H32[off + c1] = a01[ii] * sc;
                if (c2 < nc_pad) scratch_H32[off + c2] = a02[ii] * sc;
                if (c3 < nc_pad) scratch_H32[off + c3] = a03[ii] * sc;
            }
            if (rb < nr) {
                const u64 off = (h_row0 + rb) * nc_pad;
                if (c0 < nc_pad) scratch_H32[off + c0] = a10[ii] * sc;
                if (c1 < nc_pad) scratch_H32[off + c1] = a11[ii] * sc;
                if (c2 < nc_pad) scratch_H32[off + c2] = a12[ii] * sc;
                if (c3 < nc_pad) scratch_H32[off + c3] = a13[ii] * sc;
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # -------------------------------------------------------------------------
    # 4. Merged Stage 2+3: k_ssm_chunk_post_f32 (mode=0: scan @ b=256, mode=1: out @ b=128)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_ssm_chunk_post_f32",
        ["w14b_rcptr_t p0", "w14b_rcptr_t p1", "w14b_rcptr_t A", "w14b_rcptr_t C",
         "w14b_rf32_cptr_t scratch_H32", "w14b_rf16_ptr_t scratch_H16",
         "w14b_rf32_cptr_t scratch_g_cb", "w14b_rf32_ptr_t scratch_sc",
         "w14b_rptr_t dst", "w14b_rptr_t state_dst",
         "u32 nc", "u32 nc_pad", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns",
         "u32 M_seg", "u32 seg_t0", "u32 r_tiles", "u32 c_tiles", "u32 use_ids",
         "u64 nb0", "u64 nb1", "u64 nb2", "u64 nb3", "u64 nb4", "u64 nb5",
         "u32 mode"], r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_buf[2 * 2 * 64 * 32]; // 16,384 B (mode=1)
    __attribute__((address_space(3), aligned(16))) static float lds_dt[64];               //    256 B (mode=1)
    __attribute__((address_space(3), aligned(16))) static float lds_gam[64];              //    256 B (mode=1)
    __attribute__((address_space(3), aligned(16))) static float lds_red[8];               //     32 B (mode=0 & 1)

    if (mode == 0u) {
    w14b_rcptr_t s_in = p0;
    w14b_ri32_cptr_t ids = (w14b_ri32_cptr_t)p1;
    w14b_rf32_cptr_t scratch_G = scratch_g_cb;
    const u64 s_off = nb0, s_nb2 = nb1, s_nb3 = nb2;

    const u32 r_tile = WG_X();
    const u32 c_tile = WG_Y();
    const u32 hs     = WG_Z();
    const u32 h      = hs % nh;
    const u32 seq    = hs / nh;
    const u32 c_base = c_tile * 128u;
    if (r_tile * 16u >= nr || c_base >= nc_pad || seq >= ns) return;

    const u32 tid    = LID_X();
    const u32 lane   = tid & 31u;
    const u32 wid    = tid >> 5;
    const u32 r0     = r_tile * 16u + wid;
    const u32 r1     = r0 + 8u;
    const u32 c4     = c_base + lane * 4u;
    const bool ok0   = (r0 < nr) && (c4 < nc_pad);
    const bool ok1   = (r1 < nr) && (c4 < nc_pad);

    __attribute__((address_space(1))) u8 * st_base = state_dst ? state_dst : (dst + s_off);
    const i32 slot_in = (use_ids != 0u) ? ids[seq] : 0;
    const bool has_in = (use_ids == 0u) || (slot_in >= 0);
    const __attribute__((address_space(1))) u8 * s_in_h =
        (use_ids != 0u) ? (has_in ? (const __attribute__((address_space(1))) u8 *)(s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2) : s_in)
                        : (const __attribute__((address_space(1))) u8 *)(st_base + (u64)seq * s_nb3  + (u64)h * s_nb2);
    __attribute__((address_space(1))) u8 * s_out_h =
        st_base + (u64)seq * s_nb3 + (u64)h * s_nb2;
    const bool fast_s = ((nc & 3u) == 0u) && ((((u64)s_in_h | (u64)s_out_h) & 15u) == 0u);

    f32x4 s0 = {0,0,0,0}, s1 = {0,0,0,0};
    if (has_in) {
        if (fast_s) {
            if (r0 < nr && c4 < nc) s0 = *(const __attribute__((address_space(1))) f32x4 *)(s_in_h + ((u64)r0 * nc + c4) * 4u);
            if (r1 < nr && c4 < nc) s1 = *(const __attribute__((address_space(1))) f32x4 *)(s_in_h + ((u64)r1 * nc + c4) * 4u);
        } else {
            if (r0 < nr) {
                const __attribute__((address_space(1))) float * sp = (const __attribute__((address_space(1))) float *)(s_in_h + (u64)r0 * nc * 4u);
                s0 = (f32x4){(c4+0u<nc)?sp[c4+0u]:0.0f, (c4+1u<nc)?sp[c4+1u]:0.0f, (c4+2u<nc)?sp[c4+2u]:0.0f, (c4+3u<nc)?sp[c4+3u]:0.0f};
            }
            if (r1 < nr) {
                const __attribute__((address_space(1))) float * sp = (const __attribute__((address_space(1))) float *)(s_in_h + (u64)r1 * nc * 4u);
                s1 = (f32x4){(c4+0u<nc)?sp[c4+0u]:0.0f, (c4+1u<nc)?sp[c4+1u]:0.0f, (c4+2u<nc)?sp[c4+2u]:0.0f, (c4+3u<nc)?sp[c4+3u]:0.0f};
            }
        }
    }

    const u64 chunk_stride = (u64)nr * nc_pad;
    const u64 hs_base      = (u64)hs * M_seg * chunk_stride;

    #pragma clang loop unroll(disable)
    for (u32 c = 0u; c < M_seg; ++c) {
        const u64 c_off = hs_base + (u64)c * chunk_stride;
        f32x4 h0 = {0,0,0,0}, h1 = {0,0,0,0};
        if (ok0) h0 = *(const __attribute__((address_space(1))) f32x4 *)(scratch_H32 + c_off + (u64)r0 * nc_pad + c4);
        if (ok1) h1 = *(const __attribute__((address_space(1))) f32x4 *)(scratch_H32 + c_off + (u64)r1 * nc_pad + c4);
        const float dec = fast_expf_(scratch_G[(u64)hs * M_seg + c]);

        float sm = 0.0f;
        if (ok0) sm = fmaxf_(sm, fmaxf_(fmaxf_(fabsf(s0[0]), fabsf(s0[1])), fmaxf_(fabsf(s0[2]), fabsf(s0[3]))));
        if (ok1) sm = fmaxf_(sm, fmaxf_(fmaxf_(fabsf(s1[0]), fabsf(s1[1])), fmaxf_(fabsf(s1[2]), fabsf(s1[3]))));
        sm = warp_max_dpp_(sm);
        if (lane == 0u) lds_red[wid] = sm;
        BARRIER();

        const float m0 = fmaxf_(fmaxf_(lds_red[0], lds_red[1]), fmaxf_(lds_red[2], lds_red[3]));
        const float m1 = fmaxf_(fmaxf_(lds_red[4], lds_red[5]), fmaxf_(lds_red[6], lds_red[7]));
        const float smax = fmaxf_(m0, m1);
        const float sc = (smax > 256.0f) ? (smax * 0.00390625f)
                       : ((smax > 1e-11f && smax < 1e-2f) ? fmaxf_(smax * 16.0f, 1e-6f) : 1.0f);
        const float s_inv = __builtin_amdgcn_rcpf(sc);
        if (tid == 0u) {
            scratch_sc[(((u64)hs * M_seg + c) * c_tiles + c_tile) * r_tiles + r_tile] = sc;
        }

        if (ok0) {
            const f32x4 q0 = s0 * s_inv;
            const u32x2 p0_v = {pack_f16x2_(q0[0], q0[1]), pack_f16x2_(q0[2], q0[3])};
            *(__attribute__((address_space(1))) u32x2 *)(scratch_H16 + c_off + (u64)r0 * nc_pad + c4) = p0_v;
        }
        if (ok1) {
            const f32x4 q1 = s1 * s_inv;
            const u32x2 p1_v = {pack_f16x2_(q1[0], q1[1]), pack_f16x2_(q1[2], q1[3])};
            *(__attribute__((address_space(1))) u32x2 *)(scratch_H16 + c_off + (u64)r1 * nc_pad + c4) = p1_v;
        }

        s0 = s0 * dec + h0;
        s1 = s1 * dec + h1;
        if (c + 1u < M_seg) BARRIER();
    }

    if (fast_s) {
        if (r0 < nr && c4 < nc) *(__attribute__((address_space(1))) f32x4 *)(s_out_h + ((u64)r0 * nc + c4) * 4u) = s0;
        if (r1 < nr && c4 < nc) *(__attribute__((address_space(1))) f32x4 *)(s_out_h + ((u64)r1 * nc + c4) * 4u) = s1;
    } else {
        if (r0 < nr) {
            __attribute__((address_space(1))) float * sp = (__attribute__((address_space(1))) float *)(s_out_h + (u64)r0 * nc * 4u);
            if (c4+0u<nc) sp[c4+0u] = s0[0]; if (c4+1u<nc) sp[c4+1u] = s0[1];
            if (c4+2u<nc) sp[c4+2u] = s0[2]; if (c4+3u<nc) sp[c4+3u] = s0[3];
        }
        if (r1 < nr) {
            __attribute__((address_space(1))) float * sp = (__attribute__((address_space(1))) float *)(s_out_h + (u64)r1 * nc * 4u);
            if (c4+0u<nc) sp[c4+0u] = s1[0]; if (c4+1u<nc) sp[c4+1u] = s1[1];
            if (c4+2u<nc) sp[c4+2u] = s1[2]; if (c4+3u<nc) sp[c4+3u] = s1[3];
        }
    }
    return;
    }

    // mode == 1: Output Y (b=128)
    w14b_rcptr_t x = p0;
    w14b_rcptr_t dt = p1;
    w14b_rf32_cptr_t scratch_CB = scratch_g_cb;
    const u64 x_nb2 = nb0, x_nb3 = nb1, dt_nb1 = nb2, dt_nb2 = nb3, c_nb2 = nb4, c_nb3 = nb5;

    const u32 rbase = WG_X() * 64u;
    const u32 hs    = WG_Y();
    const u32 c     = WG_Z();
    const u32 t0    = seg_t0 + c * 64u;
    const u32 h     = hs % nh;
    const u32 seq   = hs / nh;
    if (rbase >= nr || t0 >= nt || seq >= ns) return;

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 clen = (t0 + 64u <= nt) ? 64u : (nt - t0);
    const u32 g    = h / (nh / ng);
    const float ah = ((const __attribute__((address_space(1))) float *)A)[h];

    const __attribute__((address_space(1))) u8 * x_seq  = x  + (u64)seq * x_nb3  + (u64)h * nr * 4u;
    const __attribute__((address_space(1))) u8 * dt_seq = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
    const __attribute__((address_space(1))) u8 * c_seq  = C  + (u64)seq * c_nb3  + (u64)g * nc * 4u;
    const __attribute__((address_space(1))) f16 * s16_chunk =
        scratch_H16 + ((u64)hs * M_seg + c) * (u64)nr * nc_pad;
    const bool fast_c = ((nc & 7u) == 0u) && ((((u64)c_seq | c_nb2) & 15u) == 0u);
    const bool fast_x = (rbase + 64u <= nr) && ((((u64)(x_seq + (u64)rbase * 4u) | x_nb2) & 7u) == 0u);

    const u32 rt_base = WG_X() * 4u;
    const u64 sc_cbase = ((u64)hs * M_seg + c) * (u64)c_tiles * r_tiles;
    float sc_cur0 = (rt_base + 0u < r_tiles) ? scratch_sc[sc_cbase + rt_base + 0u] : 1.0f;
    float sc_cur1 = (rt_base + 1u < r_tiles) ? scratch_sc[sc_cbase + rt_base + 1u] : 1.0f;
    float sc_cur2 = (rt_base + 2u < r_tiles) ? scratch_sc[sc_cbase + rt_base + 2u] : 1.0f;
    float sc_cur3 = (rt_base + 3u < r_tiles) ? scratch_sc[sc_cbase + rt_base + 3u] : 1.0f;

    if (wid == 0u) {
        const u32 i0 = lane * 2u, i1 = i0 + 1u;
        const float dt0 = (i0 < clen) ? w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_seq + (u64)(t0 + i0) * dt_nb1)) : 0.0f;
        const float dt1 = (i1 < clen) ? w14b_softplusf_(*(const __attribute__((address_space(1))) float *)(dt_seq + (u64)(t0 + i1) * dt_nb1)) : 0.0f;
        lds_dt[i0] = dt0;
        lds_dt[i1] = dt1;
        const float g0 = dt0 * ah * 1.4426950408889634f;
        const float g1 = dt1 * ah * 1.4426950408889634f;
        float psum = g0 + g1;
        #pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1) {
            union { float f; u32 u; } gu, pu;
            gu.f = psum;
            const u32 src_l = (lane >= off) ? (lane - off) : lane;
            pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
            if (lane >= off) psum += pu.f;
        }
        union { float f; u32 u; } pru;
        pru.f = psum;
        pru.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane > 0u ? (lane - 1u) : 0u) * 4u), (int)pru.u);
        const float prev = (lane > 0u) ? pru.f : 0.0f;
        lds_gam[i0] = prev + g0;
        lds_gam[i1] = prev + g0 + g1;
    }

    const u32 lr0  = tid >> 2;
    const u32 lr1  = lr0 + 32u;
    const u32 lc4  = tid & 3u;
    const u32 sw0  = (lr0 >> 1) & 3u;
    const u32 c_sw = (lc4 ^ sw0) * 8u;

    #define W14B_LOAD_C_SLOW_(R_, COL_, VCO_) do { \
        const __attribute__((address_space(1))) float * cp_ = (const __attribute__((address_space(1))) float *)(c_seq + (u64)(t0 + (R_)) * c_nb2); \
        const f32x4 c0_ = {(COL_)+0u<nc?cp_[(COL_)+0u]:0.0f, (COL_)+1u<nc?cp_[(COL_)+1u]:0.0f, (COL_)+2u<nc?cp_[(COL_)+2u]:0.0f, (COL_)+3u<nc?cp_[(COL_)+3u]:0.0f}; \
        const f32x4 c1_ = {(COL_)+4u<nc?cp_[(COL_)+4u]:0.0f, (COL_)+5u<nc?cp_[(COL_)+5u]:0.0f, (COL_)+6u<nc?cp_[(COL_)+6u]:0.0f, (COL_)+7u<nc?cp_[(COL_)+7u]:0.0f}; \
        (VCO_) = (u32x4){pack_f16x2_(c0_[0],c0_[1]), pack_f16x2_(c0_[2],c0_[3]), pack_f16x2_(c1_[0],c1_[1]), pack_f16x2_(c1_[2],c1_[3])}; \
    } while (0)

    #define W14B_LOAD_CS_TILE_(K0_, VC0_, VC1_, VS0_, VS1_) do { \
        const u32 col_ = (K0_) + lc4 * 8u; \
        (VC0_) = (u32x4){0,0,0,0}; (VC1_) = (u32x4){0,0,0,0}; \
        (VS0_) = (u32x4){0,0,0,0}; (VS1_) = (u32x4){0,0,0,0}; \
        if (col_ < nc) { \
            if (fast_c) { \
                if (lr0 < clen) { \
                    const __attribute__((address_space(1))) float * cp_ = (const __attribute__((address_space(1))) float *)(c_seq + (u64)(t0 + lr0) * c_nb2) + col_; \
                    const f32x4 c0_ = *(const __attribute__((address_space(1))) f32x4 *)(cp_), c1_ = *(const __attribute__((address_space(1))) f32x4 *)(cp_ + 4u); \
                    (VC0_) = (u32x4){pack_f16x2_(c0_[0],c0_[1]), pack_f16x2_(c0_[2],c0_[3]), pack_f16x2_(c1_[0],c1_[1]), pack_f16x2_(c1_[2],c1_[3])}; \
                } \
                if (lr1 < clen) { \
                    const __attribute__((address_space(1))) float * cp_ = (const __attribute__((address_space(1))) float *)(c_seq + (u64)(t0 + lr1) * c_nb2) + col_; \
                    const f32x4 c0_ = *(const __attribute__((address_space(1))) f32x4 *)(cp_), c1_ = *(const __attribute__((address_space(1))) f32x4 *)(cp_ + 4u); \
                    (VC1_) = (u32x4){pack_f16x2_(c0_[0],c0_[1]), pack_f16x2_(c0_[2],c0_[3]), pack_f16x2_(c1_[0],c1_[1]), pack_f16x2_(c1_[2],c1_[3])}; \
                } \
            } else { \
                if (lr0 < clen) { W14B_LOAD_C_SLOW_(lr0, col_, VC0_); } \
                if (lr1 < clen) { W14B_LOAD_C_SLOW_(lr1, col_, VC1_); } \
            } \
        } \
        if (col_ < nc_pad) { \
            if (rbase + lr0 < nr) { \
                (VS0_) = *(const __attribute__((address_space(1))) u32x4 *)(s16_chunk + (u64)(rbase + lr0) * nc_pad + col_); \
            } \
            if (rbase + lr1 < nr) { \
                (VS1_) = *(const __attribute__((address_space(1))) u32x4 *)(s16_chunk + (u64)(rbase + lr1) * nc_pad + col_); \
            } \
        } \
    } while (0)

    #define W14B_STORE_CS_LDS_(BUF_, VC0_, VC1_, VS0_, VS1_) do { \
        __attribute__((address_space(3))) f16 * lc_ = lds_buf + (BUF_) * 4096u; \
        __attribute__((address_space(3))) f16 * ls_ = lc_ + 2048u; \
        *(__attribute__((address_space(3))) u32x4 *)(lc_ + lr0 * 32u + c_sw) = (VC0_); \
        *(__attribute__((address_space(3))) u32x4 *)(lc_ + lr1 * 32u + c_sw) = (VC1_); \
        *(__attribute__((address_space(3))) u32x4 *)(ls_ + lr0 * 32u + c_sw) = (VS0_); \
        *(__attribute__((address_space(3))) u32x4 *)(ls_ + lr1 * 32u + c_sw) = (VS1_); \
    } while (0)

    // Preload k0 = 0 into ping-pong buffer 0
    {
        u32x4 vc0, vc1, vs0, vs1;
        W14B_LOAD_CS_TILE_(0u, vc0, vc1, vs0, vs1);
        W14B_STORE_CS_LDS_(0u, vc0, vc1, vs0, vs1);
    }
    BARRIER();

    // 2. Phase 1: Ping-pong Y_state = C @ S^T (ONLY 1 barrier per K=32 step!)
    f32x8 ys0 = {0,0,0,0,0,0,0,0}, ys1 = {0,0,0,0,0,0,0,0};
    f32x8 ys2 = {0,0,0,0,0,0,0,0}, ys3 = {0,0,0,0,0,0,0,0};
    u32 cur_buf = 0u;

    #pragma clang loop unroll(disable)
    for (u32 k0 = 0u; k0 < nc_pad; k0 += 32u) {
        if (k0 > 0u && (k0 & 127u) == 0u) {
            const u32 ct_now = k0 >> 7;
            const u64 sc_off_t = sc_cbase + (u64)ct_now * r_tiles;
            const float sn0 = (rt_base + 0u < r_tiles) ? scratch_sc[sc_off_t + rt_base + 0u] : 1.0f;
            const float sn1 = (rt_base + 1u < r_tiles) ? scratch_sc[sc_off_t + rt_base + 1u] : 1.0f;
            const float sn2 = (rt_base + 2u < r_tiles) ? scratch_sc[sc_off_t + rt_base + 2u] : 1.0f;
            const float sn3 = (rt_base + 3u < r_tiles) ? scratch_sc[sc_off_t + rt_base + 3u] : 1.0f;
            if (sn0 != sc_cur0) { ys0 *= (sc_cur0 * __builtin_amdgcn_rcpf(sn0)); sc_cur0 = sn0; }
            if (sn1 != sc_cur1) { ys1 *= (sc_cur1 * __builtin_amdgcn_rcpf(sn1)); sc_cur1 = sn1; }
            if (sn2 != sc_cur2) { ys2 *= (sc_cur2 * __builtin_amdgcn_rcpf(sn2)); sc_cur2 = sn2; }
            if (sn3 != sc_cur3) { ys3 *= (sc_cur3 * __builtin_amdgcn_rcpf(sn3)); sc_cur3 = sn3; }
        }
        u32x4 nc0, nc1, ns0, ns1;
        const bool has_next = (k0 + 32u < nc_pad);
        if (has_next) {
            W14B_LOAD_CS_TILE_(k0 + 32u, nc0, nc1, ns0, ns1);
        }
        const __attribute__((address_space(3))) f16 * lds_C = lds_buf + cur_buf * 4096u;
        const __attribute__((address_space(3))) f16 * lds_S = lds_C + 2048u;
        __builtin_amdgcn_s_setprio(1);
        #pragma unroll
        for (u32 ks = 0u; ks < 32u; ks += 16u) {
            if (k0 + ks < nc_pad) {
                const f16x16 fc = lds_load_f16x16_bk32_s_(lds_C, wid * 16u + lrc, ks);
                ys0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fc, lds_load_f16x16_bk32_s_(lds_S,  0u + lrc, ks), ys0);
                ys1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fc, lds_load_f16x16_bk32_s_(lds_S, 16u + lrc, ks), ys1);
                __builtin_amdgcn_sched_barrier(0);
                ys2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fc, lds_load_f16x16_bk32_s_(lds_S, 32u + lrc, ks), ys2);
                ys3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fc, lds_load_f16x16_bk32_s_(lds_S, 48u + lrc, ks), ys3);
            }
        }
        __builtin_amdgcn_s_setprio(0);
        if (has_next) {
            const u32 nxt_buf = cur_buf ^ 1u;
            W14B_STORE_CS_LDS_(nxt_buf, nc0, nc1, ns0, ns1);
            BARRIER();
            cur_buf = nxt_buf;
        }
    }
    #undef W14B_LOAD_C_SLOW_
    #undef W14B_LOAD_CS_TILE_
    #undef W14B_STORE_CS_LDS_

    // Fold final s_scale into ys0..ys3 now -> frees sc_cur0..3 (4 regs) before Phase 2/3!
    ys0 *= sc_cur0;
    ys1 *= sc_cur1;
    ys2 *= sc_cur2;
    ys3 *= sc_cur3;

    // 3. Phase 2: Load X[64x64]*dt -> lds_X_T (reusing lds_buf[0..4095], bk64_s = 8,192 B)
    const u32 ch0 = rbase + lane * 2u;
    const u32 ch1 = ch0 + 1u;
    #define W14B_LDX2_(DST_, RTOK_) do { \
        const u32 rt_ = (RTOK_); \
        if (rt_ < clen) { \
            const __attribute__((address_space(1))) float * xp_ = (const __attribute__((address_space(1))) float *)(x_seq + (u64)(t0 + rt_) * x_nb2); \
            const float dtv_ = lds_dt[rt_]; \
            if (fast_x) { (DST_) = *(const __attribute__((address_space(1))) f32x2 *)(xp_ + ch0) * dtv_; } \
            else { (DST_) = (f32x2){(ch0 < nr) ? xp_[ch0]*dtv_ : 0.0f, (ch1 < nr) ? xp_[ch1]*dtv_ : 0.0f}; } \
        } else { (DST_) = (f32x2){0.0f, 0.0f}; } \
    } while (0)
    f32x2 x00, x01, x02, x03, x04, x05, x06, x07;
    f32x2 x10, x11, x12, x13, x14, x15, x16, x17;
    const u32 r_tk0 = wid * 8u;
    const u32 r_tk1 = 32u + wid * 8u;
    W14B_LDX2_(x00, r_tk0 + 0u); W14B_LDX2_(x01, r_tk0 + 1u); W14B_LDX2_(x02, r_tk0 + 2u); W14B_LDX2_(x03, r_tk0 + 3u);
    W14B_LDX2_(x04, r_tk0 + 4u); W14B_LDX2_(x05, r_tk0 + 5u); W14B_LDX2_(x06, r_tk0 + 6u); W14B_LDX2_(x07, r_tk0 + 7u);
    W14B_LDX2_(x10, r_tk1 + 0u); W14B_LDX2_(x11, r_tk1 + 1u); W14B_LDX2_(x12, r_tk1 + 2u); W14B_LDX2_(x13, r_tk1 + 3u);
    W14B_LDX2_(x14, r_tk1 + 4u); W14B_LDX2_(x15, r_tk1 + 5u); W14B_LDX2_(x16, r_tk1 + 6u); W14B_LDX2_(x17, r_tk1 + 7u);
    #undef W14B_LDX2_

    float xm = 0.0f;
    #define W14B_XM2_(V_) do { xm = fmaxf_(xm, fmaxf_(fabsf((V_)[0]), fabsf((V_)[1]))); } while (0)
    W14B_XM2_(x00); W14B_XM2_(x01); W14B_XM2_(x02); W14B_XM2_(x03);
    W14B_XM2_(x04); W14B_XM2_(x05); W14B_XM2_(x06); W14B_XM2_(x07);
    W14B_XM2_(x10); W14B_XM2_(x11); W14B_XM2_(x12); W14B_XM2_(x13);
    W14B_XM2_(x14); W14B_XM2_(x15); W14B_XM2_(x16); W14B_XM2_(x17);
    #undef W14B_XM2_
    xm = warp_max_dpp_(xm);
    if (lane == 0u) lds_red[wid] = xm;
    BARRIER();

    const float xmax = fmaxf_(fmaxf_(lds_red[0], lds_red[1]), fmaxf_(lds_red[2], lds_red[3]));
    const float x_scale = (xmax > 256.0f) ? (xmax * 0.00390625f)
                        : ((xmax > 1e-25f && xmax < 1e-2f) ? (xmax * 16.0f) : 1.0f);
    const float x_inv = __builtin_amdgcn_rcpf(x_scale);

    __attribute__((address_space(3))) f16 * lds_X_T = lds_buf;
    {
        const u32 s0 = (lane >> 2) & 1u;
        const u32 s1 = s0 ^ 1u;
        const u32 r0 = lane * 2u + s0;
        const u32 r1 = lane * 2u + s1;
        {
            const u32x4 xa0 = {
                pack_f16x2_(x00[0]*x_inv, x01[0]*x_inv), pack_f16x2_(x02[0]*x_inv, x03[0]*x_inv),
                pack_f16x2_(x04[0]*x_inv, x05[0]*x_inv), pack_f16x2_(x06[0]*x_inv, x07[0]*x_inv)};
            const u32x4 xb0 = {
                pack_f16x2_(x00[1]*x_inv, x01[1]*x_inv), pack_f16x2_(x02[1]*x_inv, x03[1]*x_inv),
                pack_f16x2_(x04[1]*x_inv, x05[1]*x_inv), pack_f16x2_(x06[1]*x_inv, x07[1]*x_inv)};
            *(__attribute__((address_space(3))) u32x4 *)(lds_X_T + r0 * 64u + (wid ^ (r0 & 7u)) * 8u) = (s0 == 0u) ? xa0 : xb0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_X_T + r1 * 64u + (wid ^ (r1 & 7u)) * 8u) = (s1 == 0u) ? xa0 : xb0;
        }
        {
            const u32x4 xa1 = {
                pack_f16x2_(x10[0]*x_inv, x11[0]*x_inv), pack_f16x2_(x12[0]*x_inv, x13[0]*x_inv),
                pack_f16x2_(x14[0]*x_inv, x15[0]*x_inv), pack_f16x2_(x16[0]*x_inv, x17[0]*x_inv)};
            const u32x4 xb1 = {
                pack_f16x2_(x10[1]*x_inv, x11[1]*x_inv), pack_f16x2_(x12[1]*x_inv, x13[1]*x_inv),
                pack_f16x2_(x14[1]*x_inv, x15[1]*x_inv), pack_f16x2_(x16[1]*x_inv, x17[1]*x_inv)};
            *(__attribute__((address_space(3))) u32x4 *)(lds_X_T + r0 * 64u + ((4u + wid) ^ (r0 & 7u)) * 8u) = (s0 == 0u) ? xa1 : xb1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_X_T + r1 * 64u + ((4u + wid) ^ (r1 & 7u)) * 8u) = (s1 == 0u) ? xa1 : xb1;
        }
    }
    BARRIER();

    // 4. Phase 3: Balanced 4-warp streaming CB_T -> Y_intra = L_c @ X_tilde (EXACT 10 WMMAs / warp, ZERO idle warps!)
    // Fold exp(gam_r) into ys0..ys3 upfront so ys0..ys3 directly hold Y_state[r, :]
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        const u32 r = wid * 16u + lh + ii * 2u;
        const float eg = (r < clen) ? exp2f_hw_(lds_gam[r]) : 0.0f;
        ys0[ii] *= eg; ys1[ii] *= eg; ys2[ii] *= eg; ys3[ii] *= eg;
    }

    const u32 gs = seq * ng + g;
    const __attribute__((address_space(1))) float * cb_base = scratch_CB + ((u64)gs * M_seg + c) * 4096u;
    f32x8 yi0 = {0,0,0,0,0,0,0,0}, yi1 = {0,0,0,0,0,0,0,0};
    f32x8 yi2 = {0,0,0,0,0,0,0,0}, yi3 = {0,0,0,0,0,0,0,0};
    float l_sc_cur = 1.0f;
    bool has_yi = false;

    // Schedule (3 steps x 4 warps = 10 WMMAs/warp, 100% balanced):
    //   wid=0: (r=0,b=0,all) -> fold&reset -> (r=3,b=0,all) -> (r=3,b=1,hi) -> lds_tmp3
    //   wid=1: (r=1,b=0,all) -> (r=1,b=1,all) -> fold&reset -> (r=2,b=0,hi) -> lds_tmp2
    //   wid=2: (r=2,b=1,all) -> (r=2,b=2,all) -> (r=2,b=0,lo) -> fold
    //   wid=3: (r=3,b=2,all) -> (r=3,b=3,all) -> (r=3,b=1,lo) -> fold
    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < 3u; ++step) {
        const u32 r_blk = (step == 0u) ? wid
                        : ((step == 1u) ? ((wid == 0u) ? 3u : wid)
                                        : ((wid == 0u) ? 3u : ((wid == 1u) ? 2u : wid)));
        const u32 b     = (step == 0u) ? ((wid < 2u) ? 0u : (wid - 1u))
                        : ((step == 1u) ? ((wid == 0u) ? 0u : wid)
                                        : ((wid == 0u || wid == 3u) ? 1u : 0u));
        const bool do_lo = (step < 2u) || (wid >= 2u);
        const bool do_hi = (step < 2u) || (wid < 2u);
        const u32 my_r_tok = r_blk * 16u + lrc;
        const float gam_r  = lds_gam[my_r_tok];

        f32x8 cb;
        float lm = 0.0f;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 m = b * 16u + lh + ii * 2u;
            float v = 0.0f;
            if (my_r_tok >= m && my_r_tok < clen) {
                v = cb_base[(u64)m * 64u + my_r_tok] * exp2f_hw_(gam_r - lds_gam[m]);
            }
            cb[ii] = v;
            lm = fmaxf_(lm, fabsf(v));
        }
        lm = warp_max_dpp_(lm);
        if (lm > 0.0f) {
            float l_sc = (lm > 256.0f) ? (lm * 0.00390625f)
                       : ((lm > 1e-12f && lm < 1e-2f) ? (lm * 16.0f) : 1.0f);
            if (!has_yi) {
                l_sc_cur = l_sc;
                has_yi = true;
            } else {
                l_sc = fmaxf_(l_sc, l_sc_cur * 1e-6f);
                if (l_sc != l_sc_cur) {
                    const float rat = l_sc_cur * __builtin_amdgcn_rcpf(l_sc);
                    yi0 *= rat; yi1 *= rat; yi2 *= rat; yi3 *= rat;
                    l_sc_cur = l_sc;
                }
            }
            const float l_inv = __builtin_amdgcn_rcpf(l_sc_cur);
            const f16x16 fl = wmma_acc_to_f16x16_(cb * l_inv, lane);
            const u32 kb = b * 16u;
            __builtin_amdgcn_s_setprio(1);
            if (do_lo) {
                yi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fl, lds_load_f16x16_bk64_s_(lds_X_T,  0u + lrc, kb), yi0);
                yi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fl, lds_load_f16x16_bk64_s_(lds_X_T, 16u + lrc, kb), yi1);
            }
            if (do_lo && do_hi) __builtin_amdgcn_sched_barrier(0);
            if (do_hi) {
                yi2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fl, lds_load_f16x16_bk64_s_(lds_X_T, 32u + lrc, kb), yi2);
                yi3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fl, lds_load_f16x16_bk64_s_(lds_X_T, 48u + lrc, kb), yi3);
            }
            __builtin_amdgcn_s_setprio(0);
        }
        if (step == wid) {
            const float lx_sc = l_sc_cur * x_scale;
            ys0 += yi0 * lx_sc;
            ys1 += yi1 * lx_sc;
            ys2 += yi2 * lx_sc;
            ys3 += yi3 * lx_sc;
            yi0 = (f32x8){0,0,0,0,0,0,0,0};
            yi1 = (f32x8){0,0,0,0,0,0,0,0};
            yi2 = (f32x8){0,0,0,0,0,0,0,0};
            yi3 = (f32x8){0,0,0,0,0,0,0,0};
            l_sc_cur = 1.0f;
            has_yi = false;
        }
    }

    // Exchange stolen partial results via free upper half of lds_buf (2048..2559 for W2, 3072..4095 for W3)
    {
        const float lx_sc = l_sc_cur * x_scale;
        if (wid == 0u) {
            __attribute__((address_space(3))) float * lds_tmp3 = (__attribute__((address_space(3))) float *)lds_buf + 3072u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                lds_tmp3[( 0u + ii) * 32u + lane] = yi0[ii] * lx_sc;
                lds_tmp3[( 8u + ii) * 32u + lane] = yi1[ii] * lx_sc;
                lds_tmp3[(16u + ii) * 32u + lane] = yi2[ii] * lx_sc;
                lds_tmp3[(24u + ii) * 32u + lane] = yi3[ii] * lx_sc;
            }
        } else if (wid == 1u) {
            __attribute__((address_space(3))) float * lds_tmp2 = (__attribute__((address_space(3))) float *)lds_buf + 2048u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                lds_tmp2[(0u + ii) * 32u + lane] = yi2[ii] * lx_sc;
                lds_tmp2[(8u + ii) * 32u + lane] = yi3[ii] * lx_sc;
            }
        } else if (wid == 3u) {
            ys0 += yi0 * lx_sc;
            ys1 += yi1 * lx_sc;
            ys2 += yi2 * lx_sc;
            ys3 += yi3 * lx_sc;
        }
    }
    BARRIER();
    if (wid == 2u) {
        const __attribute__((address_space(3))) float * lds_tmp2 = (__attribute__((address_space(3))) float *)lds_buf + 2048u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            ys2[ii] += lds_tmp2[(0u + ii) * 32u + lane];
            ys3[ii] += lds_tmp2[(8u + ii) * 32u + lane];
        }
        WAVE_LDS_SYNC();
    } else if (wid == 3u) {
        const __attribute__((address_space(3))) float * lds_tmp3 = (__attribute__((address_space(3))) float *)lds_buf + 3072u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            ys0[ii] += lds_tmp3[( 0u + ii) * 32u + lane];
            ys1[ii] += lds_tmp3[( 8u + ii) * 32u + lane];
            ys2[ii] += lds_tmp3[(16u + ii) * 32u + lane];
            ys3[ii] += lds_tmp3[(24u + ii) * 32u + lane];
        }
        WAVE_LDS_SYNC();
    }

    // 5. Coalesced 128-bit f32x4 output store through lds_Y (256B contiguous per token!)
    const u64 y_stride = (u64)nh * nr;
    const bool fast_y = (rbase + 64u <= nr) && (((((u64)dst + ((u64)h * nr + rbase) * 4u) | (y_stride * 4u)) & 15u) == 0u);
    if (fast_y) {
        __attribute__((address_space(3))) float * lds_Y = (__attribute__((address_space(3))) float *)lds_buf;
        const u32 g4_0 = ( 0u + lrc) >> 2, sub_0 = lrc & 3u;
        const u32 g4_1 = (16u + lrc) >> 2;
        const u32 g4_2 = (32u + lrc) >> 2;
        const u32 g4_3 = (48u + lrc) >> 2;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r = wid * 16u + lh + ii * 2u;
            if (r < clen) {
                const u32 rs = r & 15u;
                lds_Y[r * 64u + ((g4_0 ^ rs) << 2) + sub_0] = ys0[ii];
                lds_Y[r * 64u + ((g4_1 ^ rs) << 2) + sub_0] = ys1[ii];
                lds_Y[r * 64u + ((g4_2 ^ rs) << 2) + sub_0] = ys2[ii];
                lds_Y[r * 64u + ((g4_3 ^ rs) << 2) + sub_0] = ys3[ii];
            }
        }
        BARRIER();
        const u32 t_loc = tid >> 4;          // 0..7
        const u32 g4    = tid & 15u;         // 0..15 (4 floats each = 64)
        const u32 c_out = rbase + g4 * 4u;
        const u64 h_off = (u64)h * nr + c_out;
        #pragma unroll
        for (u32 p = 0u; p < 8u; ++p) {
            const u32 r = t_loc + p * 8u;
            if (r < clen) {
                const f32x4 yv = *(const __attribute__((address_space(3))) f32x4 *)(lds_Y + r * 64u + ((g4 ^ (r & 15u)) << 2));
                const u64 row_off = ((u64)seq * nt + t0 + r) * y_stride + h_off;
                *(__attribute__((address_space(1))) f32x4 *)(dst + row_off * 4u) = yv;
            }
        }
    } else {
        const u32 i0 = rbase +  0u + lrc;
        const u32 i1 = rbase + 16u + lrc;
        const u32 i2 = rbase + 32u + lrc;
        const u32 i3 = rbase + 48u + lrc;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 r = wid * 16u + lh + ii * 2u;
            if (r < clen) {
                const u64 row_off = ((u64)seq * nt + t0 + r) * y_stride + (u64)h * nr;
                if (i0 < nr) *(__attribute__((address_space(1))) float *)(dst + (row_off + i0) * 4u) = ys0[ii];
                if (i1 < nr) *(__attribute__((address_space(1))) float *)(dst + (row_off + i1) * 4u) = ys1[ii];
                if (i2 < nr) *(__attribute__((address_space(1))) float *)(dst + (row_off + i2) * 4u) = ys2[ii];
                if (i3 < nr) *(__attribute__((address_space(1))) float *)(dst + (row_off + i3) * 4u) = ys3[ii];
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(128, 256)"))

    out.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    return out
