"""gfx1151 KFD kernel family module: conv (consolidated 40 -> 6 kernels)."""

from __future__ import annotations

from .common import *  # noqa: F401,F403


def emit_conv_pool_kernels():
    out = []

    # Shared helpers for conv family (emitted first so both monolithic and sharded builds see them)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8 * w12_conv_cptr_t;
typedef __attribute__((address_space(1))) u8 * w12_conv_ptr_t;
typedef u32x2 conv_u32x2_u __attribute__((aligned(1)));

static inline float w12_conv_shfl_f32_(float v, u32 src_lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_lane * 4u), (int)a.u);
    return b.f;
}

static inline float conv_ld_ker_(const u8 * p, u32 ktype) {
    if (ktype == 0u) return *(const float *)p;
    u16 h = *(const u16 *)p;
    return (ktype == 1u) ? fp16_to_f32(h) : bf16_to_f32(h);
}

static inline f32x4 conv_ld_f32x4_u_(const u8 * p) {
    return *(const f32x4_u *)p;
}

static inline void conv_st_f32x4_u_(u8 * p, f32x4 v) {
    *(f32x4_u *)p = v;
}

static inline f32x4 conv_ld_ker4_contig_(const u8 * p, u32 ktype) {
    if (ktype == 0u) return conv_ld_f32x4_u_(p);
    u32x2 v = *(const conv_u32x2_u *)p;
    if (ktype == 1u) {
        return (f32x4){
            fp16_to_f32((u16)(v[0] & 0xffffu)), fp16_to_f32((u16)(v[0] >> 16)),
            fp16_to_f32((u16)(v[1] & 0xffffu)), fp16_to_f32((u16)(v[1] >> 16))
        };
    }
    return (f32x4){
        bf16_to_f32((u16)(v[0] & 0xffffu)), bf16_to_f32((u16)(v[0] >> 16)),
        bf16_to_f32((u16)(v[1] & 0xffffu)), bf16_to_f32((u16)(v[1] >> 16))
    };
}

static inline u32 conv_k3_slot_off_(u32 cb, u32 rm, u32 s0, u32 s1, u32 s2) {
    const u32 sb = (rm >= 6u) ? s2 : ((rm >= 3u) ? s1 : s0);
    const u32 kx = (rm >= 6u) ? (rm - 6u) : ((rm >= 3u) ? (rm - 3u) : rm);
    return sb + cb + kx;
}

static inline f32x4 conv_im2col_ld_v4_(
    const u8 * src_b, i32 ih, u32 IH, u32 IW, u32 IC,
    u32 ic, i32 iw_base, u32 sx_a_eff, u32 v4_idx, bool fast_ld,
    u64 s_nb1, u64 s_nb2)
{
    f32x4 z = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ih < 0 || ih >= (i32)IH || ic >= IC) return z;
    const u8 * rp = src_b + (u64)ic * s_nb2 + (u64)(u32)ih * s_nb1;
    if (fast_ld) {
        const u32 iw0 = (u32)(iw_base + (i32)(sx_a_eff + v4_idx * 4u));
        return *(const f32x4 *)(rp + (u64)iw0 * 4u);
    }
    f32x4 v = z;
    const i32 iw_start = iw_base + (i32)(sx_a_eff + v4_idx * 4u);
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        const i32 iw = iw_start + (i32)q;
        if (iw >= 0 && iw < (i32)IW)
            v[q] = *(const float *)(rp + (u64)(u32)iw * 4u);
    }
    return v;
}
""")

    # -------------------------------------------------------------------------
    # 1. k_conv_transpose_op (consolidates 13 kernels -> 1)
    #    mode 0:  conv_transpose_1d          (generic 1D, bx=256)
    #    mode 1:  conv_transpose_1d_tiled    (LDS 32x32 tiled 1D, bx=256)
    #    mode 2:  conv_transpose_2d          (generic 2D, bx=256)
    #    mode 3:  col2im_1d                  (bx=256)
    #    mode 4:  ct2d_direct_pack_a_f16     (bx=256)
    #    mode 5:  ct2d_direct_pack_b_f16     (bx=256)
    #    mode 6:  ct2d_direct_scatter_f32    (bx=256)
    #    mode 7:  ct2d_pack_a_f16            (bx=256)
    #    mode 8:  ct2d_im2col_f16_pad        (32x32 LDS tiled, bx=256)
    #    mode 9:  ct2d_pack_w_f16            (bx=32)
    #    mode 10: ct2d_in_pack_a_f16         (bx=256)
    #    mode 11: ct2d_in_pack_b_f16         (32-X x 64-C LDS transpose, bx=256)
    #    mode 12: ct2d_in_gather_f32         (bx=256)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_conv_transpose_op",
        ["const u8 * p0_ptr", "const u8 * p1_ptr", "u8 * dst",
         "u32 mode", "u32 ktype",
         "u32 d0", "u32 d1", "u32 d2", "u32 d3",
         "u32 d4", "u32 d5", "u32 d6", "u32 d7",
         "u32 d8", "u32 d9", "i32 s0", "i32 pad0",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    // Shared LDS pool (9,216 B >= max(2*32*33*4=8448, 32*72*2=4608, 32*33*2=2112))
    __attribute__((address_space(3), aligned(16))) static float lds_ct[2 * 32 * 33];

    if (mode == 0u) {
        // conv_transpose_1d: p0=kernel, p1=src, d0=L, d1=K, d2=cin, d3=cout, d4=lout, s0=s0
        const u32 L = d0, K = d1, cin = d2, cout = d3, lout = d4;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) lout * cout;
        if (idx >= total) return;
        u32 o = (u32) (idx % lout);
        u32 oc = (u32) (idx / lout);
        i64 thi = (i64) o / (i64) s0;
        i64 tlo = 0;
        if ((i64) o >= (i64) K - 1) {
            tlo = ((i64) o - ((i64) K - 1) + (i64) s0 - 1) / (i64) s0;
        }
        if (tlo < 0) tlo = 0;
        if (thi > (i64) L - 1) thi = (i64) L - 1;
        float acc = 0.0f;
        for (i64 t = tlo; t <= thi; ++t) {
            i64 k = (i64) o - t * (i64) s0;
            if (k < 0 || k >= (i64) K) continue;
            for (u32 ic = 0; ic < cin; ++ic) {
                float kv = load_float_type(p0_ptr, (u64) k * a_nb0 + (u64) oc * a_nb1 + (u64) ic * a_nb2, ktype);
                float sv = *(const float *) (p1_ptr + (u64) (u32) t * b_nb0 + (u64) ic * b_nb1);
                acc += kv * sv;
            }
        }
        *(float *) (dst + (u64) o * 4u + (u64) oc * d_nb1) = acc;
        return;
    }

    if (mode == 1u) {
        // conv_transpose_1d_tiled: p0=kernel, p1=src, d0=L, d1=K, d2=cin, d3=cout, d4=lout, s0=s0
        __attribute__((address_space(3))) float * lds_x = lds_ct;
        __attribute__((address_space(3))) float * lds_k = lds_ct + 32 * 33;
        const u32 L = d0, K = d1, cin = d2, cout = d3, lout = d4;
        const u32 stride = (u32) s0;
        const u32 tid = LID_X();
        const u32 tx = tid & 15u;
        const u32 ty = tid >> 4;
        const u32 oc_base = WG_Y() * 32u;
        const u32 r_phase = WG_Z();
        const u32 t_base = WG_X() * 32u;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        const u32 p_max = (K > r_phase) ? ((K - 1u - r_phase) / stride + 1u) : 0u;
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        for (u32 p = 0u; p < p_max; ++p) {
            const u32 kp = p * stride + r_phase;
            for (u32 ic0 = 0u; ic0 < cin; ic0 += 32u) {
                #pragma unroll
                for (u32 st = 0u; st < 32u; st += 8u) {
                    u32 il = ly + st;
                    u32 ic = ic0 + il;
                    i32 ts = (i32)(t_base + lx) - (i32)p;
                    float xv = 0.0f;
                    if (ic < cin && ts >= 0 && ts < (i32) L) {
                        xv = *(const float *)(p1_ptr + (u64)(u32)ts * b_nb0 + (u64)ic * b_nb1);
                    }
                    lds_x[il * 33u + lx] = xv;
                }
                #pragma unroll
                for (u32 st = 0u; st < 32u; st += 8u) {
                    u32 il = ly + st;
                    u32 ic = ic0 + il;
                    u32 oc = oc_base + lx;
                    float kv = 0.0f;
                    if (ic < cin && oc < cout) {
                        const u8 * ptr = p0_ptr + (u64)kp * a_nb0 + (u64)oc * a_nb1 + (u64)ic * a_nb2;
                        kv = (ktype == 0u) ? *(const float *)ptr : fp16_to_f32(*(const u16 *)ptr);
                    }
                    lds_k[il * 33u + lx] = kv;
                }
                BARRIER();
                #pragma unroll
                for (u32 kk = 0u; kk < 32u; ++kk) {
                    float x0 = lds_x[kk * 33u + tx];
                    float x1 = lds_x[kk * 33u + tx + 16u];
                    float k0 = lds_k[kk * 33u + ty];
                    float k1 = lds_k[kk * 33u + ty + 16u];
                    a00 += k0 * x0; a01 += k0 * x1;
                    a10 += k1 * x0; a11 += k1 * x1;
                }
                BARRIER();
            }
        }
        const u32 o0 = (t_base + tx) * stride + r_phase;
        const u32 o1 = (t_base + tx + 16u) * stride + r_phase;
        const u32 oc0 = oc_base + ty;
        const u32 oc1 = oc_base + ty + 16u;
        if (oc0 < cout) {
            if (o0 < lout) *(float *)(dst + (u64)o0 * 4u + (u64)oc0 * d_nb1) = a00;
            if (o1 < lout) *(float *)(dst + (u64)o1 * 4u + (u64)oc0 * d_nb1) = a01;
        }
        if (oc1 < cout) {
            if (o0 < lout) *(float *)(dst + (u64)o0 * 4u + (u64)oc1 * d_nb1) = a10;
            if (o1 < lout) *(float *)(dst + (u64)o1 * 4u + (u64)oc1 * d_nb1) = a11;
        }
        return;
    }

    if (mode == 2u) {
        // conv_transpose_2d: p0=kernel, p1=src, d0=ow, d1=oh, d2=cout, d3=nbatch, d4=sw, d5=sh, d6=cin, d7=kw, d8=kh, s0=stride
        const u32 ow = d0, oh = d1, cout = d2, nbatch = d3;
        const u32 sw = d4, sh = d5, cin = d6, kw = d7, kh = d8;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ow * oh * cout * nbatch;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32) (t % ow); t /= ow;
        u32 i1 = (u32) (t % oh); t /= oh;
        u32 i2 = (u32) (t % cout); t /= cout;
        u32 i3 = (u32) t;
        float acc = 0.0f;
        for (u32 ky = 0; ky < kh; ++ky) {
            i64 num = (i64) i1 - (i64) ky;
            if (num < 0 || (num % s0) != 0) continue;
            i64 iy = num / s0;
            if (iy < 0 || iy >= (i64) sh) continue;
            for (u32 kx = 0; kx < kw; ++kx) {
                i64 numx = (i64) i0 - (i64) kx;
                if (numx < 0 || (numx % s0) != 0) continue;
                i64 ix = numx / s0;
                if (ix < 0 || ix >= (i64) sw) continue;
                for (u32 ic = 0; ic < cin; ++ic) {
                    float kv = load_float_type(p0_ptr, (u64) kx * a_nb0 + (u64) ky * a_nb1 + (u64) i2 * a_nb2 + (u64) ic * a_nb3, ktype);
                    float sv = *(const float *) (p1_ptr + (u64) (u32) ix * b_nb0 + (u64) (u32) iy * b_nb1 + (u64) ic * b_nb2 + (u64) i3 * b_nb3);
                    acc += kv * sv;
                }
            }
        }
        u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
        *(float *) (dst + doff) = acc;
        return;
    }

    if (mode == 3u) {
        // col2im_1d: p0=src, ktype=type, d0=k_oc, d1=tin, d2=tout, d3=oc, d4=K, s0=s0, pad0=p0, a_nb0..1=s_nb0..1
        const u32 tin = d1, tout = d2, oc = d3, K = d4;
        (void) d0;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) tout * oc;
        if (idx >= total) return;
        u32 t_out = (u32) (idx % tout);
        u32 o = (u32) (idx / tout);
        i64 t_abs = (i64) t_out + (i64) pad0;
        i64 tmin = (t_abs - (i64) K + 1 + (i64) s0 - 1) / (i64) s0;
        if (tmin < 0) tmin = 0;
        i64 tmax = t_abs / (i64) s0;
        if (tmax >= (i64) tin) tmax = (i64) tin - 1;
        float sum = 0.0f;
        for (i64 ti = tmin; ti <= tmax; ++ti) {
            i64 kk = t_abs - ti * (i64) s0;
            if (kk < 0 || kk >= (i64) K) continue;
            u64 col = (u64) o * K + (u64) kk;
            float v = load_float_type(p0_ptr, (u64) col * a_nb0 + (u64) (u32) ti * a_nb1, ktype);
            sum += v;
        }
        u64 esz = (ktype == 0u) ? 4u : ((ktype == 4u) ? 1u : 2u);
        store_float_type(dst, ((u64) t_out + (u64) o * (u64) tout) * esz, ktype, sum);
        return;
    }

    if (mode == 4u) {
        // ct2d_direct_pack_a_f16: p0=w, ktype=w_is_f16, d0=s, d1=cout, d2=cin, d3=k_stride, a_nb0..3=w_nb0..3
        const u32 s = d0, cout = d1, cin = d2, k_stride = d3;
        const u32 ci = WG_X() * 256u + LID_X();
        const u32 row = WG_Y();
        if (ci >= k_stride || row >= cout * s * s) return;
        const u32 co = row / (s * s);
        const u32 ph = row % (s * s);
        const u32 py = ph / s;
        const u32 px = ph % s;
        f16 val = (f16)0.0f;
        if (ci < cin) {
            const u8 * wp = p0_ptr + (u64)px * a_nb0 + (u64)py * a_nb1 + (u64)co * a_nb2 + (u64)ci * a_nb3;
            val = ktype ? *(const f16 *)wp : (f16)(*(const float *)wp);
        }
        ((f16 *)dst)[(u64)row * k_stride + ci] = val;
        return;
    }

    if (mode == 5u) {
        // ct2d_direct_pack_b_f16: p0=x, d0=sw, d1=sh, d2=cin, d3=k_stride, d4=nb, a_nb0..3=x_nb0..3
        const u32 sw = d0, sh = d1, cin = d2, k_stride = d3, nb = d4;
        const u32 m = sw * sh;
        const u64 gid = (u64)WG_X() * 256u + LID_X();
        const u64 total = (u64)m * k_stride;
        if (gid >= total) return;
        const u32 ci = (u32)(gid % k_stride);
        const u32 pos = (u32)(gid / k_stride);
        f16 val = (f16)0.0f;
        if (ci < cin) {
            const u32 sy = pos / sw;
            const u32 sx = pos % sw;
            val = (f16)(*(const float *)(p0_ptr + (u64)sx * a_nb0 + (u64)sy * a_nb1 + (u64)ci * a_nb2 + (u64)nb * a_nb3));
        }
        ((f16 *)dst)[(u64)pos * k_stride + ci] = val;
        return;
    }

    if (mode == 6u) {
        // ct2d_direct_scatter_f32: p0=tmp, dst=dst, d0=sw, d1=sh, d2=s, d3=cout
        const u32 sw = d0, sh = d1, s = d2, cout = d3;
        const float * tmp = (const float *)p0_ptr;
        float * outf = (float *)dst;
        const u32 ow = sw * s, oh = sh * s;
        const u64 total = (u64)ow * oh * cout;
        const u64 gid = (u64)WG_X() * 256u + LID_X();
        if (gid >= total) return;
        const u32 ox = (u32)(gid % ow);
        u64 t = gid / ow;
        const u32 oy = (u32)(t % oh);
        const u32 co = (u32)(t / oh);
        const u32 sx = ox / s, px = ox % s;
        const u32 sy = oy / s, py = oy % s;
        const u32 row = (co * s + py) * s + px;
        const u32 pos = sy * sw + sx;
        outf[gid] = tmp[(u64)pos * (cout * s * s) + row];
        return;
    }

    if (mode == 7u) {
        // ct2d_pack_a_f16: p0=ker, ktype=ktype, d0=kw, d1=kh, d2=cout, d3=cin, d4=k_stride, a_nb0..3=k_nb0..3
        const u32 kw = d0, kh = d1, cout = d2, cin = d3, k_stride = d4;
        const u32 col = WG_X() * 256u + LID_X();
        const u32 oc  = WG_Y();
        const u32 K_g = cin * kh * kw;
        if (oc >= cout || col >= k_stride) return;
        f16 v = (f16) 0.0f;
        if (col < K_g) {
            u32 k_hw = kh * kw;
            u32 ic = col / k_hw;
            u32 rem = col - ic * k_hw;
            u32 ky = rem / kw;
            u32 kx = rem - ky * kw;
            const u8 * ptr = p0_ptr + (u64)kx * a_nb0 + (u64)ky * a_nb1 + (u64)oc * a_nb2 + (u64)ic * a_nb3;
            float fv = (ktype == 0u) ? *(const float *)ptr : fp16_to_f32(*(const u16 *)ptr);
            v = (f16) fv;
        }
        ((f16 *)(dst + (u64)oc * k_stride * 2u))[col] = v;
        return;
    }

    if (mode == 8u) {
        // ct2d_im2col_f16_pad: p0=src, d0=sw, d1=sh, d2=cin, d3=kw, d4=kh, s0=stride,
        //                      d5=ow, d6=oh, d7=k_pad, d8=m0, d9=mc, pad0=nb, a_nb0..3=s_nb0..3, d_nb1=d_nb1
        __attribute__((address_space(3))) f16 * lds_t = (__attribute__((address_space(3))) f16 *)lds_ct;
        const u32 sw = d0, sh = d1, cin = d2, kw = d3, kh = d4;
        const u32 stride = (u32)s0, ow = d5, oh = d6, k_pad = d7, m0 = d8, mc = d9, nb = (u32)pad0;
        (void) oh;
        const u32 tid = LID_X();
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        const u32 k_base = WG_X() * 32u;
        const u32 ml_base = WG_Y() * 32u;
        const u32 k_hw = kh * kw;
        const u32 K_g = cin * k_hw;
        const u32 ml_r = ml_base + lx;
        const bool m_ok = ml_r < mc;
        u32 ox = 0u, oy = 0u;
        if (m_ok) {
            u32 mg = m0 + ml_r;
            oy = mg / ow;
            ox = mg - oy * ow;
        }
        #pragma unroll
        for (u32 step = 0u; step < 32u; step += 8u) {
            u32 kr = ly + step;
            u32 col = k_base + kr;
            f16 val = (f16) 0.0f;
            if (m_ok && col < K_g) {
                u32 ic = col / k_hw;
                u32 rem = col - ic * k_hw;
                u32 ky = rem / kw;
                u32 kx = rem - ky * kw;
                if (oy >= ky && ox >= kx) {
                    u32 dy = oy - ky, dx = ox - kx;
                    if (stride == 1u) {
                        if (dy < sh && dx < sw) {
                            val = (f16)(*(const float *)(p0_ptr + (u64)dx * a_nb0 + (u64)dy * a_nb1 + (u64)ic * a_nb2 + (u64)nb * a_nb3));
                        }
                    } else if ((dy % stride) == 0u && (dx % stride) == 0u) {
                        u32 iy = dy / stride, ix = dx / stride;
                        if (iy < sh && ix < sw) {
                            val = (f16)(*(const float *)(p0_ptr + (u64)ix * a_nb0 + (u64)iy * a_nb1 + (u64)ic * a_nb2 + (u64)nb * a_nb3));
                        }
                    }
                }
            }
            lds_t[kr * 33u + lx] = val;
        }
        BARRIER();
        const u32 kw_out = k_base + lx;
        if (kw_out < k_pad) {
            #pragma unroll
            for (u32 step = 0u; step < 32u; step += 8u) {
                u32 ml_w = ml_base + ly + step;
                if (ml_w < mc) {
                    ((f16 *)(dst + (u64)ml_w * d_nb1))[kw_out] = lds_t[lx * 33u + (ly + step)];
                }
            }
        }
        return;
    }

    if (mode == 9u) {
        // ct2d_pack_w_f16: p0=ker, dst=w_pk, ktype=ktype, d0=KW, d1=KH, d2=COUT, d3=CIN, d4=ic_pad, a_nb0..3=k_nb0..3 (bx=32)
        const u32 KW = d0, COUT = d2, CIN = d3, ic_pad = d4;
        (void) d1;
        const u32 ic = WG_X() * 32u + LID_X();
        const u32 co = WG_Y();
        const u32 kidx = WG_Z();
        if (ic >= ic_pad || co >= COUT) return;
        f16 val = (f16)0.0f;
        if (ic < CIN) {
            u32 ky = kidx / KW;
            u32 kx = kidx - ky * KW;
            const u8 * p = p0_ptr + (u64)kx * a_nb0 + (u64)ky * a_nb1 + (u64)co * a_nb2 + (u64)ic * a_nb3;
            val = (ktype == 1u) ? *(const f16 *)p : (f16)(*(const float *)p);
        }
        ((f16 *)dst)[((u64)kidx * COUT + co) * ic_pad + ic] = val;
        return;
    }

    if (mode == 10u) {
        // ct2d_in_pack_a_f16: p0=ker, dst=a_f16, ktype=ktype, d0=kw, d1=kh, d2=cout, d3=cin, d4=k_stride, a_nb0..3=k_nb0..3
        const u32 kw = d0, kh = d1, cin = d3, k_stride = d4;
        (void) d2;
        const u32 row = WG_Y();
        const u32 ci = WG_X() * 256u + LID_X();
        if (ci >= k_stride) return;
        f16 val = (f16) 0.0f;
        if (ci < cin) {
            u32 kx = row % kw;
            u32 t = row / kw;
            u32 ky = t % kh;
            u32 co = t / kh;
            const u8 * p = p0_ptr + (u64)kx * a_nb0 + (u64)ky * a_nb1 + (u64)co * a_nb2 + (u64)ci * a_nb3;
            val = (ktype == 1u) ? *(const f16 *)p : (f16)(*(const float *)p);
        }
        ((f16 *)(dst + (u64)row * (u64)k_stride * 2u))[ci] = val;
        return;
    }

    if (mode == 11u) {
        // ct2d_in_pack_b_f16: p0=src, dst=b_f16, d0=sw, d1=sh, d2=cin, d3=k_stride, d4=iy0, d5=iy_cnt, d6=nb, a_nb0..3=s_nb0..3
        __attribute__((address_space(3))) f16 * lds_t = (__attribute__((address_space(3))) f16 *)lds_ct;
        const u32 sw = d0, sh = d1, cin = d2, k_stride = d3, iy0 = d4, iy_cnt = d5, nb = d6;
        const u32 tid = LID_X();
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        const u32 c_base = WG_X() * 64u;
        const u32 ix_base = WG_Y() * 32u;
        const u32 iy_loc = WG_Z();
        if (iy_loc >= iy_cnt) return;
        const u32 iy = iy0 + iy_loc;
        const u32 ix_r = ix_base + lx;
        const bool x_ok = (ix_r < sw && iy < sh);
        const u8 * sb = p0_ptr + (u64)nb * a_nb3 + (u64)iy * a_nb1;
        #pragma unroll
        for (u32 step = 0u; step < 64u; step += 8u) {
            u32 cr = ly + step;
            u32 ci = c_base + cr;
            f16 val = (f16) 0.0f;
            if (x_ok && ci < cin) {
                val = (f16)(*(const float *)(sb + (u64)ix_r * a_nb0 + (u64)ci * a_nb2));
            }
            lds_t[lx * 72u + cr] = val;
        }
        BARRIER();
        if (__builtin_expect((k_stride & 7u) == 0u && (((u64)dst) & 15u) == 0u, 1)) {
            const u32 ix_l = tid >> 3;
            const u32 lane8 = tid & 7u;
            const u32 c_off8 = c_base + lane8 * 8u;
            const u32 ix_w = ix_base + ix_l;
            if (c_off8 < k_stride && ix_w < sw) {
                const u64 m_idx = (u64)iy_loc * sw + ix_w;
                const __attribute__((address_space(3))) u32x4 * lp = (const __attribute__((address_space(3))) u32x4 *)(lds_t + ix_l * 72u + lane8 * 8u);
                *(u32x4 *)(dst + m_idx * (u64)k_stride * 2u + (u64)c_off8 * 2u) = *lp;
            }
        } else {
            const u32 grp = tid >> 4;
            const u32 lane16 = tid & 15u;
            const u32 c_off = c_base + lane16 * 4u;
            if (c_off < k_stride) {
                #pragma unroll
                for (u32 r = 0u; r < 2u; ++r) {
                    u32 ix_l = grp + r * 16u;
                    u32 ix_w = ix_base + ix_l;
                    if (ix_w < sw) {
                        const u64 m_idx = (u64)iy_loc * sw + ix_w;
                        const __attribute__((address_space(3))) u64 * lp = (const __attribute__((address_space(3))) u64 *)(lds_t + ix_l * 72u + lane16 * 4u);
                        *(u64 *)(dst + m_idx * (u64)k_stride * 2u + (u64)c_off * 2u) = *lp;
                    }
                }
            }
        }
        return;
    }

    if (mode == 12u) {
        // ct2d_in_gather_f32: p0=tmp_c, dst=dst, d0=sw, d1=sh, d2=ow, d3=oh, d4=kw, d5=kh, d6=cout,
        //                     s0=stride, d7=oy0, d8=oy_cnt, d9=iy0, pad0=iy_cnt
        const float * tmp_c = (const float *)p0_ptr;
        float * outf = (float *)dst;
        const u32 sw = d0, sh = d1, ow = d2, oh = d3, kw = d4, kh = d5, cout = d6;
        const u32 stride = (u32)s0, oy0 = d7, oy_cnt = d8, iy0 = d9, iy_cnt = (u32)pad0;
        const u32 ox = WG_X() * 256u + LID_X();
        if (ox >= ow) return;
        const u32 oy_loc = WG_Y();
        if (oy_loc >= oy_cnt) return;
        const u32 oy = oy0 + oy_loc;
        const u32 co = WG_Z();
        if (co >= cout) return;
        const u64 m_dir = (u64)iy_cnt * sw;
        float acc = 0.0f;
        for (u32 ky = 0u; ky < kh; ++ky) {
            if (oy < ky) continue;
            u32 dy = oy - ky;
            if (stride > 1u && (dy % stride) != 0u) continue;
            u32 iy = (stride == 1u) ? dy : (dy / stride);
            if (iy < iy0 || iy >= iy0 + iy_cnt || iy >= sh) continue;
            u64 row_off = (u64)(iy - iy0) * sw;
            u32 base_n = (co * kh + ky) * kw;
            for (u32 kx = 0u; kx < kw; ++kx) {
                if (ox < kx) continue;
                u32 dx = ox - kx;
                if (stride > 1u && (dx % stride) != 0u) continue;
                u32 ix = (stride == 1u) ? dx : (dx / stride);
                if (ix >= sw) continue;
                acc += tmp_c[(u64)(base_n + kx) * m_dir + row_off + ix];
            }
        }
        outf[((u64)co * oh + oy) * ow + ox] = acc;
        return;
    }
""", attrs="amdgpu_flat_work_group_size(32, 256)"))

    # -------------------------------------------------------------------------
    # 2. k_conv_nd_op (consolidates 6 kernels -> 1)
    #    mode 0: conv_2d_generic      (bx=256)
    #    mode 1: conv_3d_generic      (bx=256)
    #    mode 2: conv_2d_dw_generic   (bx=256)
    #    mode 3: conv_2d_dw_whcn_v4   (bx=64)
    #    mode 4: conv_2d_dw_cwhn_v4   (bx=64)
    #    mode 5: conv_2d_dw_ch_par    (bx=256)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_conv_nd_op",
        ["const u8 * kernel", "const u8 * src", "u8 * dst",
         "u32 mode", "u32 ktype",
         "u32 kw", "u32 kh", "u32 kd", "u32 cin", "u32 cout",
         "u32 iw", "u32 ih", "u32 id",
         "i32 s0", "i32 s1", "i32 s2",
         "i32 p0", "i32 p1", "i32 p2",
         "i32 d0", "i32 d1", "i32 d2",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    if (mode == 0u) {
        // conv_2d_generic
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ne0 * ne1 * ne2 * ne3;
        if (idx >= total) return;
        u64 t = idx;
        u32 ow = (u32) (t % ne0); t /= ne0;
        u32 oh = (u32) (t % ne1); t /= ne1;
        u32 oc = (u32) (t % ne2); t /= ne2;
        u32 nb = (u32) t;
        float acc = 0.0f;
        for (u32 ic = 0; ic < cin; ++ic) {
            for (u32 ky = 0; ky < kh; ++ky) {
                i64 sy = (i64) oh * s1 + (i64) ky * d1 - p1;
                if (sy < 0 || sy >= (i64) ih) continue;
                for (u32 kx = 0; kx < kw; ++kx) {
                    i64 sx = (i64) ow * s0 + (i64) kx * d0 - p0;
                    if (sx < 0 || sx >= (i64) iw) continue;
                    float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) ic * k_nb2 + (u64) oc * k_nb3, ktype);
                    float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) ic * s_nb2 + (u64) nb * s_nb3);
                    acc += kv * sv;
                }
            }
        }
        u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) oc * d_nb2 + (u64) nb * d_nb3;
        *(float *) (dst + doff) = acc;
        return;
    }

    if (mode == 1u) {
        // conv_3d_generic
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ne0 * ne1 * ne2 * ne3;
        if (idx >= total) return;
        u64 t = idx;
        u32 ow = (u32) (t % ne0); t /= ne0;
        u32 oh = (u32) (t % ne1); t /= ne1;
        u32 od = (u32) (t % ne2); t /= ne2;
        u32 ocn = (u32) t;
        u32 nb = ocn / cout;
        u32 oc = ocn % cout;
        float acc = 0.0f;
        for (u32 ic = 0; ic < cin; ++ic) {
            for (u32 kz = 0; kz < kd; ++kz) {
                i64 sz = (i64) od * s2 + (i64) kz * d2 - p2;
                if (sz < 0 || sz >= (i64) id) continue;
                for (u32 ky = 0; ky < kh; ++ky) {
                    i64 sy = (i64) oh * s1 + (i64) ky * d1 - p1;
                    if (sy < 0 || sy >= (i64) ih) continue;
                    for (u32 kx = 0; kx < kw; ++kx) {
                        i64 sx = (i64) ow * s0 + (i64) kx * d0 - p0;
                        if (sx < 0 || sx >= (i64) iw) continue;
                        float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) kz * k_nb2 + (u64) (ic + cin * oc) * k_nb3, ktype);
                        float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) sz * s_nb2 + (u64) (ic + cin * nb) * s_nb3);
                        acc += kv * sv;
                    }
                }
            }
        }
        u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) od * d_nb2 + (u64) ocn * d_nb3;
        *(float *) (dst + doff) = acc;
        return;
    }

    if (mode == 2u) {
        // conv_2d_dw_generic
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ne0 * ne1 * ne2 * ne3;
        if (idx >= total) return;
        u64 t = idx;
        u32 ow = (u32) (t % ne0); t /= ne0;
        u32 oh = (u32) (t % ne1); t /= ne1;
        u32 ch = (u32) (t % ne2); t /= ne2;
        u32 nb = (u32) t;
        float acc = 0.0f;
        for (u32 ky = 0; ky < kh; ++ky) {
            i64 sy = (i64) oh * s1 + (i64) ky * d1 - p1;
            if (sy < 0 || sy >= (i64) ih) continue;
            for (u32 kx = 0; kx < kw; ++kx) {
                i64 sx = (i64) ow * s0 + (i64) kx * d0 - p0;
                if (sx < 0 || sx >= (i64) iw) continue;
                float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) ch * k_nb3, ktype);
                float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) ch * s_nb2 + (u64) nb * s_nb3);
                acc += kv * sv;
            }
        }
        u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) ch * d_nb2 + (u64) nb * d_nb3;
        *(float *) (dst + doff) = acc;
        return;
    }

    if (mode == 3u) {
        // conv_2d_dw_whcn_v4 (bx=64): ne0=OW, ne1=OH, ne2=C, ne3=N
        const u32 ow0 = (WG_X() * 64u + LID_X()) * 4u;
        const u32 row = WG_Y();
        if (ow0 >= ne0) return;
        const u32 oh = row % ne1;
        const u32 rt = row / ne1;
        const u32 ch = rt % ne2;
        const u32 nb = rt / ne2;
        if (nb >= ne3) return;
        const u8 * sb = src + (u64)ch * s_nb2 + (u64)nb * s_nb3;
        const u8 * kb = kernel + (u64)ch * k_nb3;
        u8 * db = dst + (u64)oh * d_nb1 + (u64)ch * d_nb2 + (u64)nb * d_nb3;
        f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool full4 = (ow0 + 4u <= ne0);
        const bool unit_stride_x = (s_nb0 == 4ull && s0 == 1);
        const i64 sx0 = (i64)ow0 - (i64)p0;
        if (unit_stride_x && d0 == 1 && full4 && kw >= 1u && kw <= 4u && sx0 >= 0 &&
            ((kw == 1u && sx0 + 4 <= (i64)iw) ||
             (kw == 2u && sx0 + 5 <= (i64)iw) ||
             (kw == 3u && sx0 + 6 <= (i64)iw) ||
             (kw == 4u && sx0 + 8 <= (i64)iw))) {
            const u64 xoff = (u64)sx0 * 4ull;
            for (u32 ky = 0u; ky < kh; ++ky) {
                i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
                if (sy < 0 || sy >= (i64)ih) continue;
                const u8 * sr = sb + (u64)sy * s_nb1 + xoff;
                const u8 * kr = kb + (u64)ky * k_nb1;
                f32x4 v0 = conv_ld_f32x4_u_(sr);
                float k0 = conv_ld_ker_(kr, ktype);
                acc += k0 * v0;
                if (kw == 2u) {
                    float k1 = conv_ld_ker_(kr + k_nb0, ktype);
                    float s4 = *(const float *)(sr + 16u);
                    acc += k1 * (f32x4){v0[1], v0[2], v0[3], s4};
                } else if (kw == 3u) {
                    float k1 = conv_ld_ker_(kr + k_nb0, ktype);
                    float k2 = conv_ld_ker_(kr + 2u * k_nb0, ktype);
                    float s4 = *(const float *)(sr + 16u);
                    float s5 = *(const float *)(sr + 20u);
                    acc += k1 * (f32x4){v0[1], v0[2], v0[3], s4};
                    acc += k2 * (f32x4){v0[2], v0[3], s4, s5};
                } else if (kw == 4u) {
                    float k1 = conv_ld_ker_(kr + k_nb0, ktype);
                    float k2 = conv_ld_ker_(kr + 2u * k_nb0, ktype);
                    float k3 = conv_ld_ker_(kr + 3u * k_nb0, ktype);
                    f32x4 v1 = conv_ld_f32x4_u_(sr + 16u);
                    acc += k1 * (f32x4){v0[1], v0[2], v0[3], v1[0]};
                    acc += k2 * (f32x4){v0[2], v0[3], v1[0], v1[1]};
                    acc += k3 * (f32x4){v0[3], v1[0], v1[1], v1[2]};
                }
            }
            conv_st_f32x4_u_(db + (u64)ow0 * 4u, acc);
            return;
        }
        if (unit_stride_x && full4) {
            for (u32 ky = 0u; ky < kh; ++ky) {
                i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
                if (sy < 0 || sy >= (i64)ih) continue;
                const u8 * sr = sb + (u64)sy * s_nb1;
                const u8 * kr = kb + (u64)ky * k_nb1;
                for (u32 kx = 0u; kx < kw; ++kx) {
                    float kv = conv_ld_ker_(kr + (u64)kx * k_nb0, ktype);
                    i64 sxb = sx0 + (i64)kx * d0;
                    if (sxb >= 0 && sxb + 4 <= (i64)iw) {
                        acc += kv * conv_ld_f32x4_u_(sr + (u64)sxb * 4ull);
                    } else {
                        #pragma unroll
                        for (u32 j = 0u; j < 4u; ++j) {
                            i64 sx = sxb + (i64)j;
                            if (sx >= 0 && sx < (i64)iw) {
                                acc[j] += kv * (*(const float *)(sr + (u64)sx * 4ull));
                            }
                        }
                    }
                }
            }
            conv_st_f32x4_u_(db + (u64)ow0 * 4u, acc);
            return;
        }
        const u32 rem = full4 ? 4u : (ne0 - ow0);
        for (u32 ky = 0u; ky < kh; ++ky) {
            i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
            if (sy < 0 || sy >= (i64)ih) continue;
            const u8 * sr = sb + (u64)sy * s_nb1;
            const u8 * kr = kb + (u64)ky * k_nb1;
            for (u32 kx = 0u; kx < kw; ++kx) {
                float kv = conv_ld_ker_(kr + (u64)kx * k_nb0, ktype);
                i64 sxb = (i64)ow0 * s0 + (i64)kx * d0 - p0;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    if (j < rem) {
                        i64 sx = sxb + (i64)j * s0;
                        if (sx >= 0 && sx < (i64)iw) {
                            acc[j] += kv * (*(const float *)(sr + (u64)sx * s_nb0));
                        }
                    }
                }
            }
        }
        if (full4) {
            conv_st_f32x4_u_(db + (u64)ow0 * 4u, acc);
        } else {
            for (u32 j = 0u; j < rem; ++j) {
                *(float *)(db + (u64)(ow0 + j) * 4u) = acc[j];
            }
        }
        return;
    }

    if (mode == 4u) {
        // conv_2d_dw_cwhn_v4 (bx=64): ne0=OW, ne1=OH, ne2=C, ne3=N
        const u32 ch0 = (WG_X() * 64u + LID_X()) * 4u;
        const u32 row = WG_Y();
        if (ch0 >= ne2) return;
        const u32 ow = row % ne0;
        const u32 rt = row / ne0;
        const u32 oh = rt % ne1;
        const u32 nb = rt / ne1;
        if (nb >= ne3) return;
        const bool full4 = (ch0 + 4u <= ne2);
        const u64 k_esz = (ktype == 0u) ? 4ull : 2ull;
        const bool k_c_contig = (k_nb3 == k_esz);
        const u8 * sb = src + (u64)nb * s_nb3;
        u8 * db = dst + (u64)ow * d_nb0 + (u64)oh * d_nb1 + (u64)nb * d_nb3;
        if (full4) {
            const u8 * sb_c = sb + (u64)ch0 * 4u;
            const u8 * kb_c = kernel + (u64)ch0 * k_nb3;
            f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 ky = 0u; ky < kh; ++ky) {
                i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
                if (sy < 0 || sy >= (i64)ih) continue;
                const u8 * sr = sb_c + (u64)sy * s_nb1;
                const u8 * kr = kb_c + (u64)ky * k_nb1;
                for (u32 kx = 0u; kx < kw; ++kx) {
                    i64 sx = (i64)ow * s0 + (i64)kx * d0 - p0;
                    if (sx < 0 || sx >= (i64)iw) continue;
                    f32x4 sv = conv_ld_f32x4_u_(sr + (u64)sx * s_nb0);
                    const u8 * kp = kr + (u64)kx * k_nb0;
                    f32x4 kv;
                    if (k_c_contig) {
                        kv = conv_ld_ker4_contig_(kp, ktype);
                    } else {
                        kv = (f32x4){
                            conv_ld_ker_(kp + 0u * k_nb3, ktype),
                            conv_ld_ker_(kp + 1u * k_nb3, ktype),
                            conv_ld_ker_(kp + 2u * k_nb3, ktype),
                            conv_ld_ker_(kp + 3u * k_nb3, ktype)
                        };
                    }
                    acc += kv * sv;
                }
            }
            conv_st_f32x4_u_(db + (u64)ch0 * 4u, acc);
        } else {
            const u32 rem = ne2 - ch0;
            for (u32 j = 0u; j < rem; ++j) {
                u32 ch = ch0 + j;
                const u8 * sc = sb + (u64)ch * 4u;
                const u8 * kc = kernel + (u64)ch * k_nb3;
                float acc = 0.0f;
                for (u32 ky = 0u; ky < kh; ++ky) {
                    i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
                    if (sy < 0 || sy >= (i64)ih) continue;
                    const u8 * sr = sc + (u64)sy * s_nb1;
                    const u8 * kr = kc + (u64)ky * k_nb1;
                    for (u32 kx = 0u; kx < kw; ++kx) {
                        i64 sx = (i64)ow * s0 + (i64)kx * d0 - p0;
                        if (sx < 0 || sx >= (i64)iw) continue;
                        acc += conv_ld_ker_(kr + (u64)kx * k_nb0, ktype)
                             * (*(const float *)(sr + (u64)sx * s_nb0));
                    }
                }
                *(float *)(db + (u64)ch * 4u) = acc;
            }
        }
        return;
    }

    if (mode == 5u) {
        // conv_2d_dw_ch_par (bx=256): ne0=OW, ne1=OH, ne2=C, ne3=N
        const u32 ch = WG_X() * 256u + LID_X();
        const u32 row = WG_Y();
        if (ch >= ne2) return;
        const u32 ow = row % ne0;
        const u32 rt = row / ne0;
        const u32 oh = rt % ne1;
        const u32 nb = rt / ne1;
        if (nb >= ne3) return;
        const u8 * sb = src + (u64)ch * s_nb2 + (u64)nb * s_nb3;
        const u8 * kb = kernel + (u64)ch * k_nb3;
        float acc = 0.0f;
        for (u32 ky = 0u; ky < kh; ++ky) {
            i64 sy = (i64)oh * s1 + (i64)ky * d1 - p1;
            if (sy < 0 || sy >= (i64)ih) continue;
            const u8 * sr = sb + (u64)sy * s_nb1;
            const u8 * kr = kb + (u64)ky * k_nb1;
            for (u32 kx = 0u; kx < kw; ++kx) {
                i64 sx = (i64)ow * s0 + (i64)kx * d0 - p0;
                if (sx < 0 || sx >= (i64)iw) continue;
                acc += conv_ld_ker_(kr + (u64)kx * k_nb0, ktype)
                     * (*(const float *)(sr + (u64)sx * s_nb0));
            }
        }
        *(float *)(dst + (u64)ow * d_nb0 + (u64)oh * d_nb1 + (u64)ch * d_nb2 + (u64)nb * d_nb3) = acc;
        return;
    }
""", attrs="amdgpu_flat_work_group_size(64, 256)"))

    # -------------------------------------------------------------------------
    # 3. k_pool_op (consolidates 6 kernels -> 1)
    #    mode 0: pool1d                    (bx=256)
    #    mode 1: pool2d                    (bx=256)
    #    mode 2: pool2d_warp_f32           (bx=128)
    #    mode 3: pool2d_back_avg_fast      (bx=256)
    #    mode 4: pool2d_back_max_disjoint  (bx=256)
    #    mode 5: pool2d_back               (bx=32)
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_pool_op",
        ["const u8 * src", "const u8 * fwd", "u8 * dst",
         "u32 mode", "u32 stype", "u32 pool_op",
         "u32 IW", "u32 IH", "u32 OW", "u32 OH",
         "u32 n2", "u32 n3", "u32 rows",
         "i32 k0", "i32 k1", "i32 s0", "i32 s1", "i32 p0", "i32 p1",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    if (mode == 0u) {
        // pool1d: n2=sne1, n3=sne2, rows=rows
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) rows * OW;
        if (idx >= total) return;
        u32 ow = (u32) (idx % OW);
        u32 row = (u32) (idx / OW);
        u32 i1 = row % n2;
        u32 t = row / n2;
        u32 i2 = t % n3;
        u32 i3 = t / n3;
        const u8 * sp = src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        float res = (pool_op == 0u) ? neg_inf_f() : 0.0f;
        int count = 0;
        int base = (int) ow * s0 - p0;
        for (int ki = 0; ki < k0; ++ki) {
            int j = base + ki;
            if (j < 0 || j >= (int) IW) continue;
            float v = load_float_type(sp, (u64) j * s_nb0, stype);
            if (pool_op == 0u) { if (v > res) res = v; }
            else res += v;
            ++count;
        }
        if (pool_op == 1u) res = (count > 0) ? (res / (float) count) : 0.0f;
        u64 doff = (u64) ow * 4u + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
        *(float *) (dst + doff) = res;
        return;
    }

    if (mode == 1u) {
        // pool2d: n2=sne2, n3=sne3
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 plane = (u64) OW * OH;
        u64 total = plane * n2 * n3;
        if (idx >= total) return;
        u32 ox = (u32) (idx % OW);
        u64 t = idx / OW;
        u32 oy = (u32) (t % OH);
        t /= OH;
        u32 i2 = (u32) (t % n2);
        u32 i3 = (u32) (t / n2);
        const u8 * base_ptr = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        float res = (pool_op == 0u) ? neg_inf_f() : 0.0f;
        int ix0 = -p0 + (int) ox * s0;
        int iy0 = -p1 + (int) oy * s1;
        for (int ky = 0; ky < k1; ++ky) {
            int iy = iy0 + ky;
            if (iy < 0 || iy >= (int) IH) continue;
            const u8 * rowp = base_ptr + (u64) iy * s_nb1;
            for (int kx = 0; kx < k0; ++kx) {
                int ix = ix0 + kx;
                if (ix < 0 || ix >= (int) IW) continue;
                float v = load_float_type(rowp, (u64) ix * s_nb0, stype);
                if (pool_op == 0u) { if (v > res) res = v; }
                else res += v;
            }
        }
        if (pool_op == 1u) res /= (float) (k0 * k1);
        *(float *) (dst + idx * 4u) = res;
        return;
    }

    if (mode == 2u) {
        // pool2d_warp_f32 (bx=128): n2=sne2, n3=sne3
        const u32 lane = LID_X() & 31u;
        const u32 wid = LID_X() >> 5;
        const u64 idx = (u64) WG_X() * 4u + wid;
        const u64 total = (u64) OW * OH * n2 * n3;
        if (idx >= total) return;
        u32 ox, oy, i2, i3;
        if (total <= 0xffffffffull) {
            u32 t = (u32) idx;
            ox = t % OW; t /= OW;
            oy = t % OH; t /= OH;
            i2 = t % n2; i3 = t / n2;
        } else {
            u64 t = idx;
            ox = (u32)(t % OW); t /= OW;
            oy = (u32)(t % OH); t /= OH;
            i2 = (u32)(t % n2); i3 = (u32)(t / n2);
        }
        const u8 * base_ptr = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        float res = (pool_op == 0u) ? neg_inf_f() : 0.0f;
        const i32 ix0 = -p0 + (i32) ox * s0;
        const i32 iy0 = -p1 + (i32) oy * s1;
        for (i32 ky = 0; ky < k1; ++ky) {
            i32 iy = iy0 + ky;
            if (iy < 0 || iy >= (i32) IH) continue;
            const float * rowp = (const float *)(base_ptr + (u64) iy * s_nb1);
            for (i32 kx = (i32) lane; kx < k0; kx += 32) {
                i32 ix = ix0 + kx;
                if (ix < 0 || ix >= (i32) IW) continue;
                float v = rowp[ix];
                if (pool_op == 0u) { if (v > res) res = v; }
                else res += v;
            }
        }
        float outv = (pool_op == 0u) ? warp_max_dpp_(res) : (warp_sum_dpp_(res) / (float)(k0 * k1));
        if (lane == 0u) ((float *) dst)[idx] = outv;
        return;
    }

    if (mode == 3u) {
        // pool2d_back_avg_fast: src=grad, dst=dst, IW=iw, IH=ih, OW=px, OH=py, rows=planes
        const float * grad = (const float *)src;
        float * outf = (float *)dst;
        const u64 idx = (u64) WG_X() * 256u + LID_X();
        const u64 plane_sz = (u64) IW * IH;
        const u64 total = plane_sz * rows;
        if (idx >= total) return;
        const u32 p = (u32)(idx / plane_sz);
        const u32 rem = (u32)(idx - (u64)p * plane_sz);
        const i32 iy = (i32)(rem / IW);
        const i32 ix = (i32)(rem - (u32)iy * IW);
        const float * splane = grad + (u64) p * OW * OH;
        i32 ox_hi = (ix + p0) / s0;
        i32 ox_lo = (ix + p0 - k0 + 1);
        ox_lo = (ox_lo > 0) ? ((ox_lo + s0 - 1) / s0) : 0;
        if (ox_hi >= (i32) OW) ox_hi = (i32) OW - 1;
        i32 oy_hi = (iy + p1) / s1;
        i32 oy_lo = (iy + p1 - k1 + 1);
        oy_lo = (oy_lo > 0) ? ((oy_lo + s1 - 1) / s1) : 0;
        if (oy_hi >= (i32) OH) oy_hi = (i32) OH - 1;
        float sum = 0.0f;
        for (i32 oy = oy_lo; oy <= oy_hi; ++oy) {
            if (-p1 + oy * s1 > iy || -p1 + oy * s1 + k1 <= iy) continue;
            for (i32 ox = ox_lo; ox <= ox_hi; ++ox) {
                if (-p0 + ox * s0 > ix || -p0 + ox * s0 + k0 <= ix) continue;
                sum += splane[(u64)oy * OW + (u32)ox];
            }
        }
        outf[idx] = sum / (float)(k0 * k1);
        return;
    }

    if (mode == 4u) {
        // pool2d_back_max_disjoint: src=grad, fwd=fwd, dst=dst, stype=ftype, IW=iw, IH=ih, OW=px, OH=py, rows=planes
        const float * grad = (const float *)src;
        float * outf = (float *)dst;
        const u64 idx = (u64) WG_X() * 256u + LID_X();
        const u64 pxy = (u64) OW * OH;
        const u64 total = pxy * rows;
        if (idx >= total) return;
        const u32 p = (u32)(idx / pxy);
        const u32 rem = (u32)(idx - (u64)p * pxy);
        const u32 oy = rem / OW;
        const u32 ox = rem - oy * OW;
        const float grad0 = grad[idx];
        const u32 fsz = (stype == 0u) ? 4u : 2u;
        const u8 * fplane = fwd + (u64) p * IW * IH * fsz;
        float * outp = outf + (u64) p * IW * IH;
        const i32 ix = -p0 + (i32) ox * s0;
        const i32 iy = -p1 + (i32) oy * s1;
        float maxval = neg_inf_f();
        i32 kxmax = -1, kymax = -1;
        for (i32 ky = 0; ky < k1; ++ky) {
            i32 yy = iy + ky;
            if (yy < 0 || yy >= (i32) IH) continue;
            for (i32 kx = 0; kx < k0; ++kx) {
                i32 xx = ix + kx;
                if (xx < 0 || xx >= (i32) IW) continue;
                float v = (stype == 0u) ? ((const float *)fplane)[(u64)yy * IW + (u32)xx]
                                        : fp16_to_f32(((const u16 *)fplane)[(u64)yy * IW + (u32)xx]);
                if (v <= maxval) continue;
                maxval = v; kxmax = kx; kymax = ky;
            }
        }
        if (kxmax >= 0 && kymax >= 0) {
            outp[(u64)(iy + kymax) * IW + (u32)(ix + kxmax)] = grad0;
        }
        return;
    }

    if (mode == 5u) {
        // pool2d_back (bx=32): src=grad, fwd=fwd, dst=dst, stype=ftype, pool_op, IW=iw, IH=ih, OW=px, OH=py, rows=planes
        if (LID_X() != 0u) return;
        u32 p = WG_X();
        if (p >= rows) return;
        const float * grad = (const float *)src;
        float * outp = (float *)dst + (u64) p * IW * IH;
        for (u64 i = 0; i < (u64) IW * IH; ++i) outp[i] = 0.0f;
        const float * splane = grad + (u64) p * OW * OH;
        const u8 * fplane = fwd + (u64) p * IW * IH * ((stype == 0u) ? 4u : 2u);
        int ka = k0 * k1;
        for (u32 oy = 0; oy < OH; ++oy) {
            for (u32 ox = 0; ox < OW; ++ox) {
                float grad0 = splane[(u64) oy * OW + ox];
                int ix = -p0 + (int) ox * s0;
                int iy = -p1 + (int) oy * s1;
                if (pool_op == 0u) {
                    float maxval = neg_inf_f();
                    int kxmax = -1, kymax = -1;
                    for (int ky = 0; ky < k1; ++ky) {
                        int yy = iy + ky;
                        if (yy < 0 || yy >= (int) IH) continue;
                        for (int kx = 0; kx < k0; ++kx) {
                            int xx = ix + kx;
                            if (xx < 0 || xx >= (int) IW) continue;
                            float v = load_float_type(fplane, ((u64) yy * IW + (u32) xx) * ((stype == 0u) ? 4u : 2u), stype);
                            if (v <= maxval) continue;
                            maxval = v; kxmax = kx; kymax = ky;
                        }
                    }
                    if (kxmax >= 0 && kymax >= 0) {
                        outp[(u64) (iy + kymax) * IW + (u32) (ix + kxmax)] += grad0;
                    }
                } else {
                    float g = grad0 / (float) ka;
                    for (int ky = 0; ky < k1; ++ky) {
                        int yy = iy + ky;
                        if (yy < 0 || yy >= (int) IH) continue;
                        for (int kx = 0; kx < k0; ++kx) {
                            int xx = ix + kx;
                            if (xx < 0 || xx >= (int) IW) continue;
                            outp[(u64) yy * IW + (u32) xx] += g;
                        }
                    }
                }
            }
        }
        return;
    }
""", attrs="amdgpu_flat_work_group_size(32, 256)"))

    return out


def emit_im2col_back_kernel():
    # Consolidated into k_im2col_op (mode 8) in emit_w12_conv_im2col_kernels()
    return []


def emit_w12_conv_im2col_kernels():
    out = []

    def _emit_c128_k3_branch(is_f16: bool) -> str:
        lds_ty = "u16" if is_f16 else "float"
        lds_st = 34 if is_f16 else 35
        slot_elems = 128 * lds_st
        esz = 2 if is_f16 else 4

        def emit_row_store_lds(slot_expr, indent="            "):
            lines = []
            for p_s in range(4):
                if is_f16:
                    lines.append(
                        f"{indent}{{\n"
                        f"{indent}    const u32 lo_ = pack_f16x2_(pf{p_s}[0], pf{p_s}[1]);\n"
                        f"{indent}    const u32 hi_ = pack_f16x2_(pf{p_s}[2], pf{p_s}[3]);\n"
                        f"{indent}    const u32 b_  = ({slot_expr}) * {slot_elems}u + ({p_s * 32}u + ch_in) * {lds_st}u + sx_vec_off;\n"
                        f"{indent}    if ((sx_vec_off & 1u) == 0u) {{\n"
                        f"{indent}        *(__attribute__((address_space(3))) u32 *)(lds_in + b_ + 0u) = lo_;\n"
                        f"{indent}        *(__attribute__((address_space(3))) u32 *)(lds_in + b_ + 2u) = hi_;\n"
                        f"{indent}    }} else {{\n"
                        f"{indent}        lds_in[b_ + 0u] = (u16)(lo_ & 0xffffu); lds_in[b_ + 1u] = (u16)(lo_ >> 16);\n"
                        f"{indent}        lds_in[b_ + 2u] = (u16)(hi_ & 0xffffu); lds_in[b_ + 3u] = (u16)(hi_ >> 16);\n"
                        f"{indent}    }}\n"
                        f"{indent}}}"
                    )
                else:
                    lines.append(
                        f"{indent}{{\n"
                        f"{indent}    const u32 b_ = ({slot_expr}) * {slot_elems}u + ({p_s * 32}u + ch_in) * {lds_st}u + sx_vec_off;\n"
                        f"{indent}    lds_in[b_ + 0u] = pf{p_s}[0]; lds_in[b_ + 1u] = pf{p_s}[1];\n"
                        f"{indent}    lds_in[b_ + 2u] = pf{p_s}[2]; lds_in[b_ + 3u] = pf{p_s}[3];\n"
                        f"{indent}}}"
                    )
            if is_f16:
                lines.append(
                    f"{indent}{{\n"
                    f"{indent}    union {{ f16 f; u16 u; }} hu_; hu_.f = (f16)pf_h;\n"
                    f"{indent}    lds_in[({slot_expr}) * {slot_elems}u + hc * {lds_st}u + h_sx] = hu_.u;\n"
                    f"{indent}}}"
                )
            else:
                lines.append(
                    f"{indent}lds_in[({slot_expr}) * {slot_elems}u + hc * {lds_st}u + h_sx] = pf_h;"
                )
            return "\n".join(lines)

        def emit_row_load_regs(ih_expr, indent="            "):
            lines = [
                f"{indent}pf0 = conv_im2col_ld_v4_(src_b, {ih_expr}, IH, IW, IC, ic_base +   0u + ch_in, iw_base, sx_a_eff, v4_idx, fast_ld, s_nb1, s_nb2);",
                f"{indent}pf1 = conv_im2col_ld_v4_(src_b, {ih_expr}, IH, IW, IC, ic_base +  32u + ch_in, iw_base, sx_a_eff, v4_idx, fast_ld, s_nb1, s_nb2);",
                f"{indent}pf2 = conv_im2col_ld_v4_(src_b, {ih_expr}, IH, IW, IC, ic_base +  64u + ch_in, iw_base, sx_a_eff, v4_idx, fast_ld, s_nb1, s_nb2);",
                f"{indent}pf3 = conv_im2col_ld_v4_(src_b, {ih_expr}, IH, IW, IC, ic_base +  96u + ch_in, iw_base, sx_a_eff, v4_idx, fast_ld, s_nb1, s_nb2);",
                f"{indent}pf_h = (({ih_expr}) >= 0 && ({ih_expr}) < (i32)IH && h_ok) ? *(const float *)(src_b + (u64)(ic_base + hc) * s_nb2 + (u64)(u32)({ih_expr}) * s_nb1 + (u64)(u32)h_iw * 4u) : 0.0f;",
            ]
            return "\n".join(lines)

        if is_f16:
            fast_store_stmt = (
                "                                const u32 h0 = (u32)lds_in[o0 + ow_l] | ((u32)lds_in[o1 + ow_l] << 16);\n"
                "                                const u32 h1 = (u32)lds_in[o2 + ow_l] | ((u32)lds_in[o3 + ow_l] << 16);\n"
                "                                const u64 hv = (u64)h0 | ((u64)h1 << 32);\n"
                "                                __asm__ volatile(\"global_store_b64 %0, %1, off slc\" :: \"v\"((__attribute__((address_space(1))) u64 *)(dp + (u64)kl0 * 2u)), \"v\"(hv) : \"memory\");"
            )
            unaligned_store_stmt = (
                "                                const u32 h0 = (u32)lds_in[o0 + ow_l] | ((u32)lds_in[o1 + ow_l] << 16);\n"
                "                                const u32 h1 = (u32)lds_in[o2 + ow_l] | ((u32)lds_in[o3 + ow_l] << 16);\n"
                "                                *(u32_u *)(dp + (u64)kl0 * 2u) = h0;\n"
                "                                *(u32_u *)(dp + (u64)(kl0 + 2u) * 2u) = h1;"
            )
            tail_store_stmt = (
                "                            ((u16 *)dp)[kl] = lds_in[off + ow_l];"
            )
            align_mask = "7ull"
        else:
            fast_store_stmt = (
                "                                f32x4 v = {lds_in[o0 + ow_l], lds_in[o1 + ow_l], lds_in[o2 + ow_l], lds_in[o3 + ow_l]};\n"
                "                                __asm__ volatile(\"global_store_b128 %0, %1, off slc\" :: \"v\"((__attribute__((address_space(1))) f32x4 *)(dp + (u64)kl0 * 4u)), \"v\"(v) : \"memory\");"
            )
            unaligned_store_stmt = (
                "                                f32x4 v = {lds_in[o0 + ow_l], lds_in[o1 + ow_l], lds_in[o2 + ow_l], lds_in[o3 + ow_l]};\n"
                "                                *(f32x4_u *)(dp + (u64)kl0 * 4u) = v;"
            )
            tail_store_stmt = (
                "                            ((float *)dp)[kl] = lds_in[off + ow_l];"
            )
            align_mask = "15ull"

        return f"""
        __attribute__((address_space(3))) {lds_ty} * lds_in = (__attribute__((address_space(3))) {lds_ty} *)lds_im;
        const u32 oh_step = p_a;
        const u32 n_oh_t  = p_b;
        const u32 tid     = LID_X();
        const u32 lx      = tid & 31u;
        const u32 wid     = tid >> 5;
        const u32 ic_base = WG_X() * 128u;
        const u32 ow_base = WG_Y() * 32u;
        const u32 bz      = WG_Z();
        const u32 oh_tile = bz % n_oh_t;
        const u32 b       = bz / n_oh_t;
        const u32 oh_base = oh_tile * oh_step;
        if (oh_base >= OH) return;
        const u32 oh_rem  = OH - oh_base;
        const u32 oh_cnt  = (oh_rem < oh_step) ? oh_rem : oh_step;

        const u8 * src_b = src + (u64)b * s_nb3;
        u8 * dst_b = dst + (u64)b * d_nb3 + (u64)(ic_base * 9u) * {esz}u;

        const u32 c_rem   = (IC > ic_base) ? (IC - ic_base) : 0u;
        const u32 c_cnt   = (c_rem < 128u) ? c_rem : 128u;
        const u32 k_cnt   = c_cnt * 9u;
        const bool full_c = (c_cnt == 128u);
        const bool nt_ok  = full_c && ((((u64)dst_b | d_nb1 | d_nb2) & {align_mask}) == 0ull);

        const i32 iw_base   = (i32)ow_base - p0;
        const u32 sx_a      = (4u - ((u32)iw_base & 3u)) & 3u;
        const u32 sx_a_eff  = (sx_a <= 2u) ? sx_a : 0u;
        const i32 iw_al     = iw_base + (i32)sx_a_eff;
        const bool fast_ld  = (sx_a <= 2u) && (iw_al >= 0) && ((u32)iw_al + 32u <= IW) &&
                              ((((u64)src_b | s_nb1 | s_nb2) & 15ull) == 0ull);
        const u32 ch_in     = tid >> 3;
        const u32 v4_idx    = ((tid & 7u) + wid) & 7u;
        const u32 sx_vec_off = sx_a_eff + v4_idx * 4u;

        const u32 hc        = tid >> 1;
        const u32 hs        = tid & 1u;
        const u32 h_sx0     = (sx_a_eff > 0u) ? 0u : 32u;
        const u32 h_sx1     = (sx_a_eff == 2u) ? 1u : 33u;
        const u32 h_sx      = hs ? h_sx1 : h_sx0;
        const i32 h_iw      = iw_base + (i32)h_sx;
        const bool h_ok     = (ic_base + hc < IC) && (h_iw >= 0) && (h_iw < (i32)IW);

        {{
            const i32 ih0 = (i32)oh_base * s1 - p1;
            const i32 ih1 = ih0 + d1;
            const i32 ih2 = ih0 + 2 * d1;
            f32x4 pf0, pf1, pf2, pf3;
            float pf_h;
{emit_row_load_regs("ih0")}
{emit_row_store_lds("0u")}
{emit_row_load_regs("ih1")}
{emit_row_store_lds("1u")}
{emit_row_load_regs("ih2")}
{emit_row_store_lds("2u")}
        }}
        BARRIER();

        u32 sl0 = 0u, sl1 = {slot_elems}u, sl2 = {2 * slot_elems}u;
        u32 sl0_id = 0u, sl1_id = 1u, sl2_id = 2u;

        #pragma clang loop unroll(disable)
        for (u32 oh_r = 0u; oh_r < oh_cnt; ++oh_r) {{
            const u32 oh = oh_base + oh_r;
            const bool has_next = (oh_r + 1u < oh_cnt);

            f32x4 pf0, pf1, pf2, pf3;
            float pf_h = 0.0f;
            if (has_next) {{
                const i32 ih_n = (i32)oh + 3 - p1;
{emit_row_load_regs("ih_n", "                ")}
            }}

            u8 * dst_oh = dst_b + (u64)oh * d_nb2;

            if (nt_ok) {{
                #pragma clang loop unroll(disable)
                for (u32 r = 0u; r < 4u; ++r) {{
                    const u32 ow_l = wid * 4u + r;
                    const u32 ow_w = ow_base + ow_l;
                    if (ow_w < OW) {{
                        u8 * dp = dst_oh + (u64)ow_w * d_nb1;
                        #pragma clang loop unroll(disable)
                        for (u32 s = 0u; s < 9u; ++s) {{
                            const u32 kl0 = (s * 32u + lx) * 4u;
                            const u32 ci0 = (kl0 * 7282u) >> 16;
                            const u32 rm0 = kl0 - ci0 * 9u;
                            const u32 cb0 = ci0 * {lds_st}u;
                            const u32 cb1 = (rm0 == 8u) ? (cb0 + {lds_st}u) : cb0;
                            const u32 rm1 = (rm0 == 8u) ? 0u : (rm0 + 1u);
                            const u32 cb2 = (rm1 == 8u) ? (cb1 + {lds_st}u) : cb1;
                            const u32 rm2 = (rm1 == 8u) ? 0u : (rm1 + 1u);
                            const u32 cb3 = (rm2 == 8u) ? (cb2 + {lds_st}u) : cb2;
                            const u32 rm3 = (rm2 == 8u) ? 0u : (rm2 + 1u);
                            const u32 o0  = conv_k3_slot_off_(cb0, rm0, sl0, sl1, sl2);
                            const u32 o1  = conv_k3_slot_off_(cb1, rm1, sl0, sl1, sl2);
                            const u32 o2  = conv_k3_slot_off_(cb2, rm2, sl0, sl1, sl2);
                            const u32 o3  = conv_k3_slot_off_(cb3, rm3, sl0, sl1, sl2);
{fast_store_stmt}
                        }}
                    }}
                }}
            }} else if (full_c) {{
                #pragma clang loop unroll(disable)
                for (u32 r = 0u; r < 4u; ++r) {{
                    const u32 ow_l = wid * 4u + r;
                    const u32 ow_w = ow_base + ow_l;
                    if (ow_w < OW) {{
                        u8 * dp = dst_oh + (u64)ow_w * d_nb1;
                        #pragma clang loop unroll(disable)
                        for (u32 s = 0u; s < 9u; ++s) {{
                            const u32 kl0 = (s * 32u + lx) * 4u;
                            const u32 ci0 = (kl0 * 7282u) >> 16;
                            const u32 rm0 = kl0 - ci0 * 9u;
                            const u32 cb0 = ci0 * {lds_st}u;
                            const u32 cb1 = (rm0 == 8u) ? (cb0 + {lds_st}u) : cb0;
                            const u32 rm1 = (rm0 == 8u) ? 0u : (rm0 + 1u);
                            const u32 cb2 = (rm1 == 8u) ? (cb1 + {lds_st}u) : cb1;
                            const u32 rm2 = (rm1 == 8u) ? 0u : (rm1 + 1u);
                            const u32 cb3 = (rm2 == 8u) ? (cb2 + {lds_st}u) : cb2;
                            const u32 rm3 = (rm2 == 8u) ? 0u : (rm2 + 1u);
                            const u32 o0  = conv_k3_slot_off_(cb0, rm0, sl0, sl1, sl2);
                            const u32 o1  = conv_k3_slot_off_(cb1, rm1, sl0, sl1, sl2);
                            const u32 o2  = conv_k3_slot_off_(cb2, rm2, sl0, sl1, sl2);
                            const u32 o3  = conv_k3_slot_off_(cb3, rm3, sl0, sl1, sl2);
{unaligned_store_stmt}
                        }}
                    }}
                }}
            }} else {{
                #pragma clang loop unroll(disable)
                for (u32 r = 0u; r < 4u; ++r) {{
                    const u32 ow_l = wid * 4u + r;
                    const u32 ow_w = ow_base + ow_l;
                    if (ow_w < OW) {{
                        u8 * dp = dst_oh + (u64)ow_w * d_nb1;
                        for (u32 kl = lx; kl < k_cnt; kl += 32u) {{
                            const u32 ci  = (kl * 7282u) >> 16;
                            const u32 rm  = kl - ci * 9u;
                            const u32 off = conv_k3_slot_off_(ci * {lds_st}u, rm, sl0, sl1, sl2);
{tail_store_stmt}
                        }}
                    }}
                }}
            }}

            if (has_next) {{
                BARRIER();
{emit_row_store_lds("sl0_id", "                ")}
                BARRIER();
                const u32 t_off = sl0; sl0 = sl1; sl1 = sl2; sl2 = t_off;
                const u32 t_id  = sl0_id; sl0_id = sl1_id; sl1_id = sl2_id; sl2_id = t_id;
            }}
        }}
        return;"""

    # -------------------------------------------------------------------------
    # 4. k_im2col_op (consolidates 9 kernels -> 1)
    #    mode 0: im2col_generic        (flags=is_2d, p_a..d=ne0..3)
    #    mode 1: im2col_3d_generic     (p_a=N)
    #    mode 2: im2col_2d_f32         (dtype=dst_f16, p_a=ne0, p_b=N)
    #    mode 3: im2col_2d_f16_pad     (flags=n_batch, p_a=K, p_b=k_pad, p_c=m0, p_d=mc)
    #    mode 4: im2col_3d_f16_pad     (flags=n_batch, p_a=K, p_b=k_pad, p_c=m0, p_d=mc)
    #    mode 5: im2col_3d_c8_k3_f32   (dtype=0:F32/1:F16)
    #    mode 6: im2col_2d_c128_k3_f32 (p_a=oh_step, p_b=n_oh_t)
    #    mode 7: im2col_2d_c128_k3_f16 (p_a=oh_step, p_b=n_oh_t)
    #    mode 8: im2col_back_f32       (src=grad, flags=is_2d, p_a..d=ne0..3)
    # -------------------------------------------------------------------------
    im2col_op_body = f"""
    // Shared LDS pool (53,760 B = 3*128*35*4)
    __attribute__((address_space(3), aligned(16))) static u32 lds_im[3 * 128 * 35];

    if (mode == 0u) {{
        // im2col_generic: flags=is_2d, p_a..d=ne0..3
        const u32 is_2d = flags;
        const u32 ne0 = p_a, ne1 = p_b, ne2 = p_c, ne3 = p_d;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ne0 * ne1 * ne2 * ne3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32) (t % ne0); t /= ne0;
        u32 i1 = (u32) (t % ne1); t /= ne1;
        u32 i2 = (u32) (t % ne2); t /= ne2;
        u32 i3 = (u32) t;
        u32 kw_i = i0 % KW;
        u32 rem = i0 / KW;
        u32 kh_i = 0;
        u32 ic_i = rem;
        if (is_2d) {{ kh_i = rem % KH; ic_i = rem / KH; }}
        u32 in_b = is_2d ? i3 : i2;
        i64 iiw = (i64) i1 * (i64) s0 + (i64) kw_i * (i64) d0 - (i64) p0;
        i64 iih = 0;
        if (is_2d) iih = (i64) i2 * (i64) s1 + (i64) kh_i * (i64) d1 - (i64) p1;
        bool valid = (iiw >= 0 && iiw < (i64) IW) && (!is_2d || (iih >= 0 && iih < (i64) IH));
        float v = 0.0f;
        if (valid) {{
            u64 soff;
            if (is_2d) {{
                soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) ic_i * s_nb2 + (u64) in_b * s_nb3;
            }} else {{
                soff = (u64) iiw * s_nb0 + (u64) ic_i * s_nb1 + (u64) in_b * s_nb2;
            }}
            v = load_float_type(src, soff, stype);
        }}
        u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
        store_float_type(dst, doff, dtype, v);
        return;
    }}

    if (mode == 1u) {{
        // im2col_3d_generic: p_a=N
        const u32 N = p_a;
        u64 idx = (u64) WG_X() * 256u + LID_X();
        u64 ne0 = (u64) KW * KH * KD * IC;
        u64 total = ne0 * OW * OH * OD * N;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32) (t % ne0); t /= ne0;
        u32 ow_i = (u32) (t % OW); t /= OW;
        u32 oh_i = (u32) (t % OH); t /= OH;
        u32 od_i = (u32) (t % OD); t /= OD;
        u32 in_b = (u32) t;
        u32 kw_i = i0 % KW;
        u32 rem = i0 / KW;
        u32 kh_i = rem % KH;
        rem /= KH;
        u32 kd_i = rem % KD;
        u32 ic_i = rem / KD;
        i64 iiw = (i64) ow_i * (i64) s0 + (i64) kw_i * (i64) d0 - (i64) p0;
        i64 iih = (i64) oh_i * (i64) s1 + (i64) kh_i * (i64) d1 - (i64) p1;
        i64 iid = (i64) od_i * (i64) s2 + (i64) kd_i * (i64) d2 - (i64) p2;
        bool valid = iiw >= 0 && iiw < (i64) IW && iih >= 0 && iih < (i64) IH && iid >= 0 && iid < (i64) ID;
        float v = 0.0f;
        if (valid) {{
            u64 soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) iid * s_nb2
                     + (u64) (in_b * IC + ic_i) * s_nb3;
            v = load_float_type(src, soff, stype);
        }}
        u32 i3 = in_b * OD + od_i;
        u64 doff = (u64) i0 * d_nb0 + (u64) ow_i * d_nb1 + (u64) oh_i * d_nb2 + (u64) i3 * d_nb3;
        store_float_type(dst, doff, dtype, v);
        return;
    }}

    if (mode == 2u) {{
        // im2col_2d_f32: dtype=dst_f16, p_a=ne0, p_b=N
        const u32 ne0 = p_a, N = p_b;
        const u32 i0 = WG_X() * 256u + LID_X();
        const u32 row = WG_Y();
        if (i0 >= ne0) return;
        const u32 ow = row % OW;
        const u32 rt = row / OW;
        const u32 oh = rt % OH;
        const u32 nb = rt / OH;
        if (nb >= N) return;
        const u32 kw_i = i0 % KW;
        const u32 rem = i0 / KW;
        const u32 kh_i = rem % KH;
        const u32 ic_i = rem / KH;
        const i32 iiw = (i32) ow * s0 + (i32) kw_i * d0 - p0;
        const i32 iih = (i32) oh * s1 + (i32) kh_i * d1 - p1;
        float v = 0.0f;
        if (iiw >= 0 && iiw < (i32) IW && iih >= 0 && iih < (i32) IH) {{
            u64 soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) ic_i * s_nb2 + (u64) nb * s_nb3;
            v = *(const float *) (src + soff);
        }}
        u8 * drow = dst + (u64) ow * d_nb1 + (u64) oh * d_nb2 + (u64) nb * d_nb3;
        if (dtype) ((u16 *) drow)[i0] = f32_to_fp16(v);
        else ((float *) drow)[i0] = v;
        return;
    }}

    if (mode == 3u || mode == 4u) {{
        // mode 3: im2col_2d_f16_pad, mode 4: im2col_3d_f16_pad
        // flags=n_batch, p_a=K, p_b=k_pad, p_c=m0, p_d=mc
        __attribute__((address_space(3))) f16 * lds_t = (__attribute__((address_space(3))) f16 *)lds_im;
        const bool is_3d = (mode == 4u);
        const u32 K = p_a, k_pad = p_b, m0 = p_c, mc = p_d, n_batch = flags;
        const u32 tid = LID_X();
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        const u32 k_base = WG_X() * 64u;
        const u32 ml_base = WG_Y() * 32u;
        const u32 k_hw = KH * KW;
        const u32 k_dhw = is_3d ? (KD * k_hw) : k_hw;
        const u32 ow_oh = OW * OH;
        const u32 ml_r = ml_base + lx;
        const bool m_ok = ml_r < mc;
        u32 ow_r = 0u, oh_r = 0u, od_r = 0u;
        if (m_ok) {{
            u32 mg = m0 + ml_r;
            if (is_3d) {{
                od_r = mg / ow_oh;
                u32 rem = mg - od_r * ow_oh;
                oh_r = rem / OW;
                ow_r = rem - oh_r * OW;
            }} else {{
                oh_r = mg / OW;
                ow_r = mg - oh_r * OW;
            }}
        }}
        const u8 * src_b = is_3d ? src : (src + (u64) n_batch * s_nb3);
        #pragma unroll
        for (u32 step = 0u; step < 64u; step += 8u) {{
            u32 kr = ly + step;
            u32 k = k_base + kr;
            f16 val = (f16) 0.0f;
            if (m_ok && k < K) {{
                u32 ic = k / k_dhw;
                u32 rem = k - ic * k_dhw;
                u32 kd = 0u;
                if (is_3d) {{
                    kd = rem / k_hw;
                    rem = rem - kd * k_hw;
                }}
                u32 ky = rem / KW;
                u32 kx = rem - ky * KW;
                i32 ih = (i32) oh_r * s1 + (i32) ky * d1 - p1;
                i32 iw = (i32) ow_r * s0 + (i32) kx * d0 - p0;
                if (is_3d) {{
                    i32 id = (i32) od_r * s2 + (i32) kd * d2 - p2;
                    if (id >= 0 && id < (i32) ID && ih >= 0 && ih < (i32) IH && iw >= 0 && iw < (i32) IW) {{
                        u32 c3 = n_batch * IC + ic;
                        val = (f16)(*(const float *)(src_b + (u64)(u32)iw * s_nb0 + (u64)(u32)ih * s_nb1 + (u64)(u32)id * s_nb2 + (u64)c3 * s_nb3));
                    }}
                }} else {{
                    if (ih >= 0 && ih < (i32) IH && iw >= 0 && iw < (i32) IW) {{
                        val = (f16)(*(const float *)(src_b + (u64)(u32)iw * s_nb0 + (u64)(u32)ih * s_nb1 + (u64)ic * s_nb2));
                    }}
                }}
            }}
            lds_t[lx * 72u + kr] = val;
        }}
        BARRIER();
        if (__builtin_expect((k_pad & 7u) == 0u && ((((u64)dst) | d_nb1) & 15u) == 0u, 1)) {{
            const u32 ml_l = tid >> 3;
            const u32 lane8 = tid & 7u;
            const u32 k_off8 = k_base + lane8 * 8u;
            const u32 ml_w = ml_base + ml_l;
            if (k_off8 < k_pad && ml_w < mc) {{
                const __attribute__((address_space(3))) u32x4 * lp = (const __attribute__((address_space(3))) u32x4 *)(lds_t + ml_l * 72u + lane8 * 8u);
                *(u32x4 *)(dst + (u64)ml_w * d_nb1 + (u64)k_off8 * 2u) = *lp;
            }}
        }} else {{
            const u32 grp = tid >> 4;
            const u32 lane16 = tid & 15u;
            const u32 k_off = k_base + lane16 * 4u;
            if (k_off < k_pad) {{
                #pragma unroll
                for (u32 r = 0u; r < 2u; ++r) {{
                    u32 ml_l = grp + r * 16u;
                    u32 ml_w = ml_base + ml_l;
                    if (ml_w < mc) {{
                        const __attribute__((address_space(3))) u64 * lp = (const __attribute__((address_space(3))) u64 *)(lds_t + ml_l * 72u + lane16 * 4u);
                        *(u64 *)(dst + (u64)ml_w * d_nb1 + (u64)k_off * 2u) = *lp;
                    }}
                }}
            }}
        }}
        return;
    }}

    if (mode == 5u) {{
        // im2col_3d_c8_k3_f32
        __attribute__((address_space(3))) float * lds_in = (__attribute__((address_space(3))) float *)lds_im;
        const u32 tid = LID_X();
        const u32 lx = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 ic_base = WG_X() * 8u;
        const u32 ow_base = WG_Y() * 32u;
        const u32 bz = WG_Z();
        const u32 oh = bz % OH;
        const u32 bz1 = bz / OH;
        const u32 od = bz1 % OD;
        const u32 b = bz1 / OD;
        const i32 iw0 = (i32)ow_base - p0 + (i32)lx;
        const i32 iw_hi = (i32)ow_base - p0 + 32 + (i32)lx;
        const bool iw0_ok = (iw0 >= 0 && iw0 < (i32)IW);
        const bool iw_hi_ok = (lx < 2u && iw_hi >= 0 && iw_hi < (i32)IW);
        const u32 ic = ic_base + wid;
        const u8 * sc = (ic < IC) ? (src + (u64)(b * IC + ic) * s_nb3) : (const u8 *)0;
        float rv[9];
        #pragma unroll
        for (u32 kz = 0u; kz < 3u; ++kz) {{
            i32 id = (i32)od * s2 + (i32)kz * d2 - p2;
            bool d_ok = (id >= 0 && id < (i32)ID);
            u64 doff = d_ok ? (u64)(u32)id * s_nb2 : 0ull;
            #pragma unroll
            for (u32 ky = 0u; ky < 3u; ++ky) {{
                i32 ih = (i32)oh * s1 + (i32)ky * d1 - p1;
                bool ok = (ic < IC && iw0_ok && d_ok && ih >= 0 && ih < (i32)IH);
                rv[kz * 3u + ky] = ok ? *(const float *)(sc + (u64)(u32)iw0 * 4u + (u64)(u32)ih * s_nb1 + doff) : 0.0f;
            }}
        }}
        #pragma unroll
        for (u32 zy = 0u; zy < 9u; ++zy) lds_in[(wid * 9u + zy) * 36u + lx] = rv[zy];
        if (lx < 2u) {{
            #pragma unroll
            for (u32 kz = 0u; kz < 3u; ++kz) {{
                i32 id = (i32)od * s2 + (i32)kz * d2 - p2;
                bool d_ok = (id >= 0 && id < (i32)ID);
                u64 doff = d_ok ? (u64)(u32)id * s_nb2 : 0ull;
                #pragma unroll
                for (u32 ky = 0u; ky < 3u; ++ky) {{
                    i32 ih = (i32)oh * s1 + (i32)ky * d1 - p1;
                    bool ok = (ic < IC && iw_hi_ok && d_ok && ih >= 0 && ih < (i32)IH);
                    lds_in[(wid * 9u + kz * 3u + ky) * 36u + 32u + lx] = ok ? *(const float *)(sc + (u64)(u32)iw_hi * 4u + (u64)(u32)ih * s_nb1 + doff) : 0.0f;
                }}
            }}
        }}
        BARRIER();
        const u32 c_rem = IC - ic_base;
        const u32 c_cnt = c_rem < 8u ? c_rem : 8u;
        const u32 k_cnt = c_cnt * 27u;
        const u32 k_g0 = ic_base * 27u;
        const u32 i3 = b * OD + od;
        #define K3D_OFF_(KL, OVAR) do {{ \\
            u32 ci_ = ((KL) * 2428u) >> 16; \\
            u32 rm_ = (KL) - ci_ * 27u; \\
            u32 zy_ = (rm_ * 21846u) >> 16; \\
            u32 kx_ = rm_ - zy_ * 3u; \\
            (OVAR) = (ci_ * 9u + zy_) * 36u + kx_; \\
        }} while (0)
        if (c_cnt == 8u) {{
            u32 o00, o01, o02, o03, o10 = 0u, o11 = 0u, o12 = 0u, o13 = 0u;
            K3D_OFF_(lx * 4u + 0u, o00); K3D_OFF_(lx * 4u + 1u, o01);
            K3D_OFF_(lx * 4u + 2u, o02); K3D_OFF_(lx * 4u + 3u, o03);
            if (lx < 22u) {{
                K3D_OFF_(128u + lx * 4u + 0u, o10); K3D_OFF_(128u + lx * 4u + 1u, o11);
                K3D_OFF_(128u + lx * 4u + 2u, o12); K3D_OFF_(128u + lx * 4u + 3u, o13);
            }}
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {{
                u32 ow_l = wid * 4u + r;
                u32 ow_w = ow_base + ow_l;
                if (ow_w < OW) {{
                    u8 * dp = dst + (u64)ow_w * d_nb1 + (u64)oh * d_nb2 + (u64)i3 * d_nb3;
                    if (dtype == 0u) {{
                        f32x4 v0 = {{lds_in[o00 + ow_l], lds_in[o01 + ow_l], lds_in[o02 + ow_l], lds_in[o03 + ow_l]}};
                        *(f32x4_u *)(dp + (u64)(k_g0 + lx * 4u) * 4u) = v0;
                        if (lx < 22u) {{
                            f32x4 v1 = {{lds_in[o10 + ow_l], lds_in[o11 + ow_l], lds_in[o12 + ow_l], lds_in[o13 + ow_l]}};
                            *(f32x4_u *)(dp + (u64)(k_g0 + 128u + lx * 4u) * 4u) = v1;
                        }}
                    }} else {{
                        u64 h0 = (u64)pack_f16x2_(lds_in[o00 + ow_l], lds_in[o01 + ow_l]) | ((u64)pack_f16x2_(lds_in[o02 + ow_l], lds_in[o03 + ow_l]) << 32);
                        *(u64_u *)(dp + (u64)(k_g0 + lx * 4u) * 2u) = h0;
                        if (lx < 22u) {{
                            u64 h1 = (u64)pack_f16x2_(lds_in[o10 + ow_l], lds_in[o11 + ow_l]) | ((u64)pack_f16x2_(lds_in[o12 + ow_l], lds_in[o13 + ow_l]) << 32);
                            *(u64_u *)(dp + (u64)(k_g0 + 128u + lx * 4u) * 2u) = h1;
                        }}
                    }}
                }}
            }}
        }} else {{
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {{
                u32 ow_l = wid * 4u + r;
                u32 ow_w = ow_base + ow_l;
                if (ow_w < OW) {{
                    u8 * dp = dst + (u64)ow_w * d_nb1 + (u64)oh * d_nb2 + (u64)i3 * d_nb3;
                    for (u32 kl = lx; kl < k_cnt; kl += 32u) {{
                        u32 off; K3D_OFF_(kl, off);
                        float fv = lds_in[off + ow_l];
                        if (dtype == 0u) ((float *)dp)[k_g0 + kl] = fv;
                        else ((u16 *)dp)[k_g0 + kl] = f32_to_fp16(fv);
                    }}
                }}
            }}
        }}
        #undef K3D_OFF_
        return;
    }}

    if (mode == 6u) {{
        // im2col_2d_c128_k3_f32
{_emit_c128_k3_branch(is_f16=False)}
    }}

    if (mode == 7u) {{
        // im2col_2d_c128_k3_f16
{_emit_c128_k3_branch(is_f16=True)}
    }}

    if (mode == 8u) {{
        // im2col_back_f32: src=grad, flags=is_2d, p_a..d=ne0..3
        const u32 is_2d = flags;
        const u32 ne0 = p_a, ne1 = p_b, ne2 = p_c, ne3 = p_d;
        u64 i = (u64) WG_X() * 256u + LID_X();
        u64 total = (u64) ne0 * ne1 * ne2 * ne3;
        if (i >= total) return;
        u64 t = i;
        u32 iiw = (u32) (t % ne0); t /= ne0;
        u32 iih = 0u, iic = 0u, in = 0u;
        if (is_2d != 0u) {{
            iih = (u32) (t % ne1); t /= ne1;
            iic = (u32) (t % ne2); t /= ne2;
            in = (u32) t;
        }} else {{
            iic = (u32) (t % ne1); t /= ne1;
            in = (u32) t;
        }}
        float acc = 0.0f;
        for (u32 ikh = 0; ikh < KH; ++ikh) {{
            for (u32 ikw = 0; ikw < KW; ++ikw) {{
                i64 tmpw = (i64) iiw + (i64) p0 - (i64) ikw * (i64) d0;
                if (s0 != 0 && tmpw % (i64) s0 != 0) continue;
                i64 iow = s0 != 0 ? tmpw / (i64) s0 : tmpw;
                i64 ioh = 0;
                if (is_2d != 0u) {{
                    i64 tmph = (i64) iih + (i64) p1 - (i64) ikh * (i64) d1;
                    if (s1 != 0 && tmph % (i64) s1 != 0) continue;
                    ioh = s1 != 0 ? tmph / (i64) s1 : tmph;
                }}
                if (iow < 0 || iow >= (i64) OW || ioh < 0 || ioh >= (i64) OH) continue;
                u64 kk = (u64) IC * KH * KW;
                u64 idx = ((u64) in * OH * OW + (u64) ioh * OW + (u64) iow) * kk
                        + (u64) iic * KH * KW + (u64) ikh * KW + ikw;
                acc += ((const float *) src)[idx];
            }}
        }}
        u64 off;
        if (is_2d != 0u) {{
            off = (u64) in * d_nb3 + (u64) iic * d_nb2 + (u64) iih * d_nb1 + (u64) iiw * 4u;
        }} else {{
            off = (u64) in * d_nb2 + (u64) iic * d_nb1 + (u64) iiw * 4u;
        }}
        *(float *) (dst + off) = acc;
        return;
    }}
"""

    out.append(emit_kernel("k_im2col_op",
        ["const u8 * src", "u8 * dst",
         "u32 mode", "u32 stype", "u32 dtype", "u32 flags",
         "u32 KW", "u32 KH", "u32 KD", "u32 IC",
         "u32 IW", "u32 IH", "u32 ID",
         "u32 OW", "u32 OH", "u32 OD",
         "i32 s0", "i32 s1", "i32 s2",
         "i32 p0", "i32 p1", "i32 p2",
         "i32 d0", "i32 d1", "i32 d2",
         "u32 p_a", "u32 p_b", "u32 p_c", "u32 p_d",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"],
        im2col_op_body,
        attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(1, 8)"))

    return out


def emit_w12_conv_2d_3d_wmma_kernels():
    out = []

    # -------------------------------------------------------------------------
    # 5. k_conv_pack_w_vec_f16 (consolidates 2 kernels -> 1)
    #    is_3d == 0: conv2d_pack_w_vec_f16 (bx=256, grid=(n_ic_blk, grid_for(oc_pad, 8), 1))
    #    is_3d == 1: conv3d_pack_w_vec_f16 (bx=128, grid=(n_ic_blk, grid_for(oc_pad, 4), 1))
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_conv_pack_w_vec_f16",
        ["w12_conv_cptr_t ker", "w12_conv_ptr_t w_pk",
         "u32 is_3d", "u32 ktype",
         "u32 KW", "u32 KH", "u32 KD", "u32 IC", "u32 OC", "u32 oc_pad", "u32 n_ic_blk",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_p[4 * 864];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 ic_blk = WG_X();
    const u32 ic_base = ic_blk * 32u;
    const u64 esz = (ktype == 1u) ? 2ull : 4ull;
    __attribute__((address_space(1))) f16 * wp = (__attribute__((address_space(1))) f16 *)w_pk;
    const u64 tap_stride = (u64)oc_pad * 32u;

    if (is_3d == 0u) {
        const u32 oc = WG_Y() * 8u + wid;
        if (oc >= oc_pad) return;
        const u32 k_tot = KH * KW;
        const bool is_contig = (k_nb0 == esz) && (k_nb1 == (u64)KW * esz) && (k_nb2 == (u64)k_tot * esz);
        const u64 base_out = ((u64)(ic_blk * k_tot) * oc_pad + oc) * 32u + lane;
        __attribute__((address_space(3))) f16 * lds_w = lds_p + wid * 288u;
        if (is_contig && k_tot <= 9u && oc < OC && ic_base + 32u <= IC) {
            w12_conv_cptr_t sp = ker + (u64)oc * k_nb3 + (u64)ic_base * k_nb2;
            if (ktype == 1u) {
                const __attribute__((address_space(1))) f16 * fp = (const __attribute__((address_space(1))) f16 *)sp;
                for (u32 s = 0u; s < k_tot; ++s) {
                    lds_w[s * 32u + lane] = fp[s * 32u + lane];
                }
            } else {
                const __attribute__((address_space(1))) float * fp = (const __attribute__((address_space(1))) float *)sp;
                for (u32 s = 0u; s < k_tot; ++s) {
                    lds_w[s * 32u + lane] = (f16)fp[s * 32u + lane];
                }
            }
            WAVE_LDS_SYNC();
            const u32 l_off = lane * k_tot;
            for (u32 kidx = 0u; kidx < k_tot; ++kidx) {
                wp[base_out + (u64)kidx * tap_stride] = lds_w[l_off + kidx];
            }
        } else {
            const u32 ic = ic_base + lane;
            const bool valid = (oc < OC && ic < IC);
            w12_conv_cptr_t kp_base = valid ? (ker + (u64)ic * k_nb2 + (u64)oc * k_nb3) : ker;
            u32 kidx = 0u;
            for (u32 ky = 0u; ky < KH; ++ky) {
                w12_conv_cptr_t kp_y = kp_base + (u64)ky * k_nb1;
                for (u32 kx = 0u; kx < KW; ++kx) {
                    f16 val = (f16)0.0f;
                    if (valid) {
                        w12_conv_cptr_t p = kp_y + (u64)kx * k_nb0;
                        val = (ktype == 1u) ? *(const __attribute__((address_space(1))) f16 *)p
                                            : (f16)(*(const __attribute__((address_space(1))) float *)p);
                    }
                    wp[base_out + (u64)kidx * tap_stride] = val;
                    ++kidx;
                }
            }
        }
    } else {
        const u32 oc = WG_Y() * 4u + wid;
        if (oc >= oc_pad) return;
        const u32 k_xy_tot = KH * KW;
        const u32 k_tot = KD * k_xy_tot;
        const bool is_contig = (k_nb0 == esz) && (k_nb1 == (u64)KW * esz)
                            && (k_nb2 == (u64)k_xy_tot * esz) && (k_nb3 == (u64)k_tot * esz);
        __attribute__((address_space(3))) f16 * lds_w = lds_p + wid * 864u;
        if (is_contig && k_tot <= 27u && oc < OC && ic_base + 32u <= IC) {
            w12_conv_cptr_t sp = ker + (u64)(ic_base + IC * oc) * k_nb3;
            if (ktype == 1u) {
                const __attribute__((address_space(1))) f16 * fp = (const __attribute__((address_space(1))) f16 *)sp;
                for (u32 s = 0u; s < k_tot; ++s) {
                    lds_w[s * 32u + lane] = fp[s * 32u + lane];
                }
            } else {
                const __attribute__((address_space(1))) float * fp = (const __attribute__((address_space(1))) float *)sp;
                for (u32 s = 0u; s < k_tot; ++s) {
                    lds_w[s * 32u + lane] = (f16)fp[s * 32u + lane];
                }
            }
            WAVE_LDS_SYNC();
            const u32 l_off = lane * k_tot;
            for (u32 kz = 0u; kz < KD; ++kz) {
                const u64 z_out = ((u64)((kz * n_ic_blk + ic_blk) * k_xy_tot) * oc_pad + oc) * 32u + lane;
                const u32 z_in = l_off + kz * k_xy_tot;
                for (u32 k_xy = 0u; k_xy < k_xy_tot; ++k_xy) {
                    wp[z_out + (u64)k_xy * tap_stride] = lds_w[z_in + k_xy];
                }
            }
        } else {
            const u32 ic = ic_base + lane;
            const bool valid = (oc < OC && ic < IC);
            w12_conv_cptr_t kp_base = valid ? (ker + (u64)(ic + IC * oc) * k_nb3) : ker;
            for (u32 kz = 0u; kz < KD; ++kz) {
                w12_conv_cptr_t kp_z = kp_base + (u64)kz * k_nb2;
                const u64 z_out = ((u64)((kz * n_ic_blk + ic_blk) * k_xy_tot) * oc_pad + oc) * 32u + lane;
                u32 k_xy = 0u;
                for (u32 ky = 0u; ky < KH; ++ky) {
                    w12_conv_cptr_t kp_y = kp_z + (u64)ky * k_nb1;
                    for (u32 kx = 0u; kx < KW; ++kx) {
                        f16 val = (f16)0.0f;
                        if (valid) {
                            w12_conv_cptr_t p = kp_y + (u64)kx * k_nb0;
                            val = (ktype == 1u) ? *(const __attribute__((address_space(1))) f16 *)p
                                                : (f16)(*(const __attribute__((address_space(1))) float *)p);
                        }
                        wp[z_out + (u64)k_xy * tap_stride] = val;
                        ++k_xy;
                    }
                }
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(128, 256)"))

    # -------------------------------------------------------------------------
    # 6. k_conv_wmma_bk32_f16 (consolidates 4 kernels -> 1)
    #    is_3d: 0=CONV_2D, 1=CONV_3D
    #    is_64: 0=128x128 OC tile (4x4 WMMA/wave), 1=64x128 OC tile (2x4 WMMA/wave)
    #    bx=128 (4 waves/WG), 2 WGs/CU in 64 KiB LDS (29,440 B)
    # -------------------------------------------------------------------------
    def _emit_wmma_variant(oc_tile_sz: int) -> str:
        nm_oc = oc_tile_sz // 32
        w_passes = oc_tile_sz // 32
        half_oc = oc_tile_sz // 2

        acc_decl = "\n".join(
            f"        f32x8 acc_{m}_{n} = {{0,0,0,0,0,0,0,0}};"
            for m in range(nm_oc) for n in range(4)
        )

        def w_load_block(ptr_expr, var_pfx, indent="                    "):
            return "\n".join(
                f"{indent}u32x4 {var_pfx}{p} = *(const __attribute__((address_space(1))) u32x4 *)(({ptr_expr}) + w_voff + {p * 32}u * 64u);"
                for p in range(w_passes)
            )

        def w_store_block(lw_expr, var_pfx, indent="                        "):
            return "\n".join(
                f"{indent}*(__attribute__((address_space(3))) u32x4 *)(({lw_expr}) + s_off_w + {p * 32}u * 32u) = {var_pfx}{p};"
                for p in range(w_passes)
            )

        def wmma_2slices_loop(lw_expr, ky_expr, kx_expr, indent="                    "):
            lines = [
                f"{indent}{{",
                f"{indent}    const u32 lrc_ = LID_X() & 15u;",
                f"{indent}    const u32 sw_a_ = (lrc_ >> 1) & 3u;",
                f"{indent}    const u32 a_r_b_ = (w_oc * {half_oc}u + lrc_) * 32u;",
                f"{indent}    const u32 r0_ = (w_sp * 2u + ({ky_expr})) * 34u + ({kx_expr}) + lrc_;",
                f"{indent}    const u32 r2_ = r0_ + 34u;",
                f"{indent}    const u32 sw_b0_ = (r0_ >> 1) & 3u;",
                f"{indent}    const u32 sw_b2_ = (r2_ >> 1) & 3u;",
                f"{indent}    #pragma clang loop unroll(disable)",
                f"{indent}    for (u32 ks_idx = 0u; ks_idx < 4u; ks_idx += 2u) {{",
                f"{indent}        const __attribute__((address_space(3))) f16 * ap0 = ({lw_expr}) + a_r_b_ + ((ks_idx ^ sw_a_) * 8u);",
                f"{indent}        const __attribute__((address_space(3))) f16 * ap1 = ({lw_expr}) + a_r_b_ + (((ks_idx + 1u) ^ sw_a_) * 8u);",
                f"{indent}        const __attribute__((address_space(3))) f16 * bp0_0 = lds_x + r0_ * 32u + ((ks_idx ^ sw_b0_) * 8u);",
                f"{indent}        const __attribute__((address_space(3))) f16 * bp0_1 = lds_x + r0_ * 32u + (((ks_idx + 1u) ^ sw_b0_) * 8u);",
                f"{indent}        const __attribute__((address_space(3))) f16 * bp2_0 = lds_x + r2_ * 32u + ((ks_idx ^ sw_b2_) * 8u);",
                f"{indent}        const __attribute__((address_space(3))) f16 * bp2_1 = lds_x + r2_ * 32u + (((ks_idx + 1u) ^ sw_b2_) * 8u);",
            ]
            for m in range(nm_oc):
                lines.append(f"{indent}        f16x16 fa{m} = lds_ld2_f16_(ap0 + {m * 16}u * 32u, ap1 + {m * 16}u * 32u);")
            lines.append(f"{indent}        f16x16 fb_c = lds_ld2_f16_(bp0_0, bp0_1);")
            lines.append(f"{indent}        f16x16 fb_n = lds_ld2_f16_(bp0_0 + 16u * 32u, bp0_1 + 16u * 32u);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(1);")
            for m in range(nm_oc):
                lines.append(f"{indent}        acc_{m}_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa{m}, fb_c, acc_{m}_0);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(0);")
            lines.append(f"{indent}        fb_c = lds_ld2_f16_(bp2_0, bp2_1);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(1);")
            for m in range(nm_oc):
                lines.append(f"{indent}        acc_{m}_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa{m}, fb_n, acc_{m}_1);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(0);")
            lines.append(f"{indent}        fb_n = lds_ld2_f16_(bp2_0 + 16u * 32u, bp2_1 + 16u * 32u);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(1);")
            for m in range(nm_oc):
                lines.append(f"{indent}        acc_{m}_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa{m}, fb_c, acc_{m}_2);")
            for m in range(nm_oc):
                lines.append(f"{indent}        acc_{m}_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa{m}, fb_n, acc_{m}_3);")
            lines.append(f"{indent}        __builtin_amdgcn_s_setprio(0);")
            lines.append(f"{indent}    }}")
            lines.append(f"{indent}}}")
            return "\n".join(lines)

        tap_loop = f"""                u32 ky = 0u, kx = 0u;
                #pragma clang loop unroll(disable)
                for (u32 kidx = 0u; kidx + 1u < k_xy_tot; ++kidx) {{
                    const u32 buf = kidx & 1u;
                    w12_conv_cptr_t wpn = wp_ic + (u64)(kidx + 1u) * w_tap_bytes;
{w_load_block("wpn", "wn", "                    ")}
                    __builtin_amdgcn_sched_barrier(0);
{wmma_2slices_loop("lds_w[buf]", "ky", "kx", "                    ")}
                    __builtin_amdgcn_sched_barrier(0);
                    {{
                        const u32 t_ = LID_X();
                        const u32 sr_ = t_ >> 2;
                        const u32 s_off_w = sr_ * 32u + ((t_ & 3u) ^ ((sr_ >> 1) & 3u)) * 8u;
                        __attribute__((address_space(3))) f16 * lw_n = lds_w[buf ^ 1u];
{w_store_block("lw_n", "wn", "                        ")}
                    }}
                    BARRIER();
                    ++kx;
                    if (kx == KW) {{ kx = 0u; ++ky; }}
                }}
                {{
                    const u32 last_buf = (k_xy_tot - 1u) & 1u;
{wmma_2slices_loop("lds_w[last_buf]", "KH - 1u", "KW - 1u", "                    ")}
                }}"""

        load_x_body = f"""                const u32 ic0 = ic_blk * 32u;
                const u32 ic_w = ic0 + wid * 8u;
                const bool ic_full = (ic_w + 8u <= IC);
                const bool ic_any  = (ic_w < IC);
                const u32 ic_rem   = ic_any ? (IC - ic_w) : 0u;
                w12_conv_cptr_t sc_w = src_plane + (u64)ic_w * s_ch_stride;
{w_load_block("wp_ic", "w0_", "                ")}
                __builtin_amdgcn_sched_barrier(0);
                {{
                    u32 lane_l = LID_X() & 31u;
                    __asm__ volatile("" : "+v"(lane_l));
                    const i32 iw_l = (i32)ow_base - p0 + (i32)lane_l;
                    const bool iw_ok = (iw_l >= 0 && iw_l < (i32)IW);
                    const u32 x_off32 = iw_ok ? ((u32)iw_l * 4u) : 0u;
                    #pragma clang loop unroll(disable)
                    for (u32 sy = 0u; sy < in_h; ++sy) {{
                        i32 ih = (i32)oh_base - p1 + (i32)sy;
                        u32x4 px = {{0, 0, 0, 0}};
                        if (ih >= 0 && ih < (i32)IH && ic_any) {{
                            w12_conv_cptr_t sr_base = sc_w + (u64)(u32)ih * s_nb1;
                            if (iw_ok) {{
                                if (ic_full) {{
                                    float r0 = *(const __attribute__((address_space(1))) float *)(sr_base + 0u * s_ch_stride + x_off32);
                                    float r1 = *(const __attribute__((address_space(1))) float *)(sr_base + 1u * s_ch_stride + x_off32);
                                    float r2 = *(const __attribute__((address_space(1))) float *)(sr_base + 2u * s_ch_stride + x_off32);
                                    float r3 = *(const __attribute__((address_space(1))) float *)(sr_base + 3u * s_ch_stride + x_off32);
                                    float r4 = *(const __attribute__((address_space(1))) float *)(sr_base + 4u * s_ch_stride + x_off32);
                                    float r5 = *(const __attribute__((address_space(1))) float *)(sr_base + 5u * s_ch_stride + x_off32);
                                    float r6 = *(const __attribute__((address_space(1))) float *)(sr_base + 6u * s_ch_stride + x_off32);
                                    float r7 = *(const __attribute__((address_space(1))) float *)(sr_base + 7u * s_ch_stride + x_off32);
                                    px = (u32x4){{pack_f16x2_(r0, r1), pack_f16x2_(r2, r3), pack_f16x2_(r4, r5), pack_f16x2_(r6, r7)}};
                                }} else {{
                                    float r0 =                 *(const __attribute__((address_space(1))) float *)(sr_base + 0u * s_ch_stride + x_off32);
                                    float r1 = (ic_rem > 1u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 1u * s_ch_stride + x_off32) : 0.0f;
                                    float r2 = (ic_rem > 2u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 2u * s_ch_stride + x_off32) : 0.0f;
                                    float r3 = (ic_rem > 3u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 3u * s_ch_stride + x_off32) : 0.0f;
                                    float r4 = (ic_rem > 4u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 4u * s_ch_stride + x_off32) : 0.0f;
                                    float r5 = (ic_rem > 5u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 5u * s_ch_stride + x_off32) : 0.0f;
                                    float r6 = (ic_rem > 6u) ? *(const __attribute__((address_space(1))) float *)(sr_base + 6u * s_ch_stride + x_off32) : 0.0f;
                                    px = (u32x4){{pack_f16x2_(r0, r1), pack_f16x2_(r2, r3), pack_f16x2_(r4, r5), pack_f16x2_(r6, 0.0f)}};
                                }}
                            }}
                        }}
                        u32 r = sy * 34u + lane_l;
                        *(__attribute__((address_space(3))) u32x4 *)(lds_x + r * 32u + ((wid ^ ((r >> 1) & 3u)) * 8u)) = px;
                    }}
                    if (lane_l < 12u) {{
                        const u32 h_sy = lane_l >> 1;
                        const u32 h_dx = lane_l & 1u;
                        if (h_sy < in_h && (32u + h_dx) < in_w) {{
                            i32 h_ih = (i32)oh_base - p1 + (i32)h_sy;
                            i32 h_iw = (i32)ow_base - p0 + 32 + (i32)h_dx;
                            u32x4 px = {{0, 0, 0, 0}};
                            if (h_ih >= 0 && h_ih < (i32)IH && h_iw >= 0 && h_iw < (i32)IW && ic_any) {{
                                w12_conv_cptr_t hp = sc_w + (u64)(u32)h_ih * s_nb1 + (u64)(u32)h_iw * 4u;
                                if (ic_full) {{
                                    float r0 = *(const __attribute__((address_space(1))) float *)(hp + 0u * s_ch_stride);
                                    float r1 = *(const __attribute__((address_space(1))) float *)(hp + 1u * s_ch_stride);
                                    float r2 = *(const __attribute__((address_space(1))) float *)(hp + 2u * s_ch_stride);
                                    float r3 = *(const __attribute__((address_space(1))) float *)(hp + 3u * s_ch_stride);
                                    float r4 = *(const __attribute__((address_space(1))) float *)(hp + 4u * s_ch_stride);
                                    float r5 = *(const __attribute__((address_space(1))) float *)(hp + 5u * s_ch_stride);
                                    float r6 = *(const __attribute__((address_space(1))) float *)(hp + 6u * s_ch_stride);
                                    float r7 = *(const __attribute__((address_space(1))) float *)(hp + 7u * s_ch_stride);
                                    px = (u32x4){{pack_f16x2_(r0, r1), pack_f16x2_(r2, r3), pack_f16x2_(r4, r5), pack_f16x2_(r6, r7)}};
                                }} else {{
                                    float r0 =                 *(const __attribute__((address_space(1))) float *)(hp + 0u * s_ch_stride);
                                    float r1 = (ic_rem > 1u) ? *(const __attribute__((address_space(1))) float *)(hp + 1u * s_ch_stride) : 0.0f;
                                    float r2 = (ic_rem > 2u) ? *(const __attribute__((address_space(1))) float *)(hp + 2u * s_ch_stride) : 0.0f;
                                    float r3 = (ic_rem > 3u) ? *(const __attribute__((address_space(1))) float *)(hp + 3u * s_ch_stride) : 0.0f;
                                    float r4 = (ic_rem > 4u) ? *(const __attribute__((address_space(1))) float *)(hp + 4u * s_ch_stride) : 0.0f;
                                    float r5 = (ic_rem > 5u) ? *(const __attribute__((address_space(1))) float *)(hp + 5u * s_ch_stride) : 0.0f;
                                    float r6 = (ic_rem > 6u) ? *(const __attribute__((address_space(1))) float *)(hp + 6u * s_ch_stride) : 0.0f;
                                    px = (u32x4){{pack_f16x2_(r0, r1), pack_f16x2_(r2, r3), pack_f16x2_(r4, r5), pack_f16x2_(r6, 0.0f)}};
                                }}
                            }}
                            u32 rh = h_sy * 34u + 32u + h_dx;
                            *(__attribute__((address_space(3))) u32x4 *)(lds_x + rh * 32u + ((wid ^ ((rh >> 1) & 3u)) * 8u)) = px;
                        }}
                    }}
                }}
                {{
                    const u32 t_ = LID_X();
                    const u32 sr_ = t_ >> 2;
                    const u32 s_off_w = sr_ * 32u + ((t_ & 3u) ^ ((sr_ >> 1) & 3u)) * 8u;
{w_store_block("lds_w[0]", "w0_", "                    ")}
                }}
                BARRIER();"""

        epi_lines = []
        for ry, (nL, nR) in ((0, (0, 1)), (1, (2, 3))):
            epi_lines.append(f"        {{ const u32 oh_w = oh_base + w_sp * 2u + {ry}u;")
            epi_lines.append("          if (oh_w < OH) {")
            epi_lines.append("              w12_conv_ptr_t dp_row = dst_plane + (u64)oh_w * d_nb1;")
            for m in range(nm_oc):
                epi_lines.append(f"              {{ const u32 oc_m = oc_base + w_oc * {half_oc}u + {m * 16}u;")
                epi_lines.append("                #pragma unroll")
                epi_lines.append("                for (u32 ii = 0u; ii < 8u; ++ii) {")
                epi_lines.append(f"                    float vL = acc_{m}_{nL}[ii], vR = acc_{m}_{nR}[ii];")
                epi_lines.append("                    float xchg = lo_half ? vR : vL;")
                epi_lines.append("                    float from_p = w12_conv_shfl_f32_(xchg, peer_lane);")
                epi_lines.append("                    float v_even = lo_half ? vL : from_p;")
                epi_lines.append("                    float v_odd  = lo_half ? from_p : vR;")
                epi_lines.append("                    if (ow_w < OW) {")
                epi_lines.append("                        u32 oc_e = oc_m + ii * 2u;")
                epi_lines.append("                        if (oc_e < OC) *(__attribute__((address_space(1))) float *)(dp_row + (u64)oc_e * d_ch_stride + ow_off32) = v_even;")
                epi_lines.append("                        if (oc_e + 1u < OC) *(__attribute__((address_space(1))) float *)(dp_row + (u64)(oc_e + 1u) * d_ch_stride + ow_off32) = v_odd;")
                epi_lines.append("                    }")
                epi_lines.append("                }")
                epi_lines.append("              }")
            epi_lines.append("          }")
            epi_lines.append("        }")
        epi_str = "\n".join(epi_lines)

        return f"""
        const u32 oc_base = oc_tile * {oc_tile_sz}u;
        w12_conv_cptr_t wp_base_s = w_pk + (u64)oc_base * 64u;
{acc_decl}
        bool did_any = false;
        #pragma clang loop unroll(disable)
        for (u32 kz = 0u; kz < kd_eff; ++kz) {{
            w12_conv_cptr_t src_plane = src_b;
            if (is_3d) {{
                i32 id = (i32)od - p2 + (i32)kz;
                if (id < 0 || id >= (i32)ID) continue;
                src_plane = src_b + (u64)(u32)id * s_nb2;
            }}
            #pragma clang loop unroll(disable)
            for (u32 ic_blk = 0u; ic_blk < n_ic_blk; ++ic_blk) {{
                if (did_any) BARRIER();
                did_any = true;
                w12_conv_cptr_t wp_ic = wp_base_s + (u64)((kz * n_ic_blk + ic_blk) * k_xy_tot) * w_tap_bytes;
{load_x_body}
{tap_loop}
            }}
        }}
        const u32 lane_e = LID_X() & 31u;
        const u32 ow_w = ow_base + lane_e;
        const u32 ow_off32 = ow_w * 4u;
        const u32 peer_lane = lane_e ^ 16u;
        const bool lo_half = (lane_e < 16u);
{epi_str}
        return;"""

    wmma_body = f"""
    if (KH > 3u || KW > 3u) return;
    __attribute__((address_space(3), aligned(16))) static f16 lds_x[6 * 34 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_w[2][128 * 32];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 w_oc = wid & 1u;
    const u32 w_sp = wid >> 1;
    const u32 w_voff = (tid >> 2) * 64u + (tid & 3u) * 16u;
    const u32 wg = WG_X();
    const u32 oc_tile = wg % n_oc_t;
    const u32 sp_tile = wg / n_oc_t;
    u32 od = 0u, oh_tile = 0u, ow_raw = 0u;
    if (is_3d) {{
        const u32 sp_oh_ow = n_ow_t * n_oh_t;
        od = sp_tile / sp_oh_ow;
        const u32 sp_rem = sp_tile - od * sp_oh_ow;
        oh_tile = sp_rem / n_ow_t;
        ow_raw = sp_rem - oh_tile * n_ow_t;
    }} else {{
        oh_tile = sp_tile / n_ow_t;
        ow_raw = sp_tile - oh_tile * n_ow_t;
    }}
    const u32 ow_tile = (oh_tile & 1u) ? (n_ow_t - 1u - ow_raw) : ow_raw;
    const u32 ow_base = ow_tile * 32u;
    const u32 oh_base = oh_tile * 4u;
    const u32 b = WG_Z();
    w12_conv_cptr_t src_b = is_3d ? (src + (u64)(b * IC) * s_nb3) : (src + (u64)b * s_nb3);
    w12_conv_ptr_t dst_plane = is_3d ? (dst + (u64)od * d_nb2 + (u64)(b * OC) * d_nb3) : (dst + (u64)b * d_nb3);
    const u64 s_ch_stride = is_3d ? s_nb3 : s_nb2;
    const u64 d_ch_stride = is_3d ? d_nb3 : d_nb2;
    const u32 k_xy_tot = KH * KW;
    const u32 in_h = 4u + KH - 1u;
    const u32 in_w = 32u + KW - 1u;
    const u64 w_tap_bytes = (u64)oc_pad * 64u;
    const u32 kd_eff = is_3d ? KD : 1u;

    if (is_64) {{{_emit_wmma_variant(64)}
    }} else {{{_emit_wmma_variant(128)}
    }}
"""

    out.append(emit_kernel("k_conv_wmma_bk32_f16",
        ["w12_conv_cptr_t w_pk", "w12_conv_cptr_t src", "w12_conv_ptr_t dst",
         "u32 is_3d", "u32 is_64",
         "u32 KW", "u32 KH", "u32 KD", "u32 IC", "u32 OC", "u32 oc_pad", "u32 n_ic_blk",
         "u32 IW", "u32 IH", "u32 ID", "u32 OW", "u32 OH", "u32 OD",
         "i32 p0", "i32 p1", "i32 p2",
         "u32 n_oc_t", "u32 n_ow_t", "u32 n_oh_t",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"],
        wmma_body,
        attrs="amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 6)"))

    return out
