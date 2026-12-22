/* Quantization helpers matching the ggml CPU reference kernels. */
#pragma clang fp contract(off)
#pragma clang fp reciprocal(off)

#define QEPS 1e-15f
#define QFLT_MAX 3.402823466e+38f

static inline int q_min_i_(int a, int b) { return a < b ? a : b; }
static inline int q_max_i_(int a, int b) { return a > b ? a : b; }

static inline int q_nearest_(float fval) {
    union { float f; u32 u; } v;
    v.f = fval + 12582912.0f;
    return (int) ((v.u & 0x007fffffu) - 0x00400000u);
}

static inline int q_round_even_(float x) {
    int i = (int) x;
    float f = x - (float) i;
    if (f > 0.5f) return i + 1;
    if (f < -0.5f) return i - 1;
    if (f == 0.5f) return (i & 1) ? i + 1 : i;
    if (f == -0.5f) return (i & 1) ? i - 1 : i;
    return i;
}

static inline void q_st16_(u8 * p, float v) {
    u16 h = f32_to_fp16(v);
    p[0] = (u8) h;
    p[1] = (u8) (h >> 8);
}
static inline void q_st16_g_(__attribute__((address_space(1))) u8 * p, float v) {
    u16 h = f32_to_fp16(v);
    p[0] = (u8) h;
    p[1] = (u8) (h >> 8);
}

static inline int q_best_fp4_(float x, float e) {
    int bi = 0;
    float be = fabsf((float) fp4_val(0u) * e - x);
    for (int i = 1; i < 16; ++i) {
        float er = fabsf((float) fp4_val((u32) i) * e - x);
        if (er < be) { bi = i; be = er; }
    }
    return bi;
}

static inline int q_best_iq4_(float x) {
    int l = 15;
    for (int k = 0; k < 15; ++k) {
        float mid = 0.5f * ((float) iq4nl_val((u32) k) + (float) iq4nl_val((u32) (k + 1)));
        l -= (x < mid);
    }
    return l;
}

static float q_make_qx_quants_(int n, int nmax, const float * x, i8 * L, int rmse_type) {
    float maxv = 0.0f, amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax < QEPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = -(float) nmax / maxv;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = q_nearest_(iscale * x[i]);
        l = q_max_i_(-nmax, q_min_i_(nmax - 1, l));
        L[i] = (i8) (l + nmax);
        float w = (rmse_type == 1) ? x[i] * x[i] :
                  (rmse_type == 2) ? 1.0f :
                  (rmse_type == 3) ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -((float) nmax + 0.1f * (float) is) / maxv;
        sumlx = 0.0f; suml2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = q_nearest_(iscale * x[i]);
            l = q_max_i_(-nmax, q_min_i_(nmax - 1, l));
            float w = (rmse_type == 1) ? x[i] * x[i] :
                      (rmse_type == 2) ? 1.0f :
                      (rmse_type == 3) ? fabsf(x[i]) : sqrtf(fabsf(x[i]));
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = q_nearest_(iscale * x[i]);
                L[i] = (i8) (nmax + q_max_i_(-nmax, q_min_i_(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

static float q_make_q3_quants_(int n, int nmax, const float * x, i8 * L) {
    float maxv = 0.0f, amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax < QEPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = -(float) nmax / maxv;
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = q_nearest_(iscale * x[i]);
        l = q_max_i_(-nmax, q_min_i_(nmax - 1, l));
        L[i] = (i8) l;
        float w = x[i] * x[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = x[i] * x[i];
            float slx = sumlx - w * x[i] * (float) L[i];
            if (slx > 0.0f) {
                float sl2 = suml2 - w * (float) L[i] * (float) L[i];
                int new_l = q_nearest_(x[i] * sl2 / slx);
                new_l = q_max_i_(-nmax, q_min_i_(nmax - 1, new_l));
                if (new_l != (int) L[i]) {
                    slx += w * x[i] * (float) new_l;
                    sl2 += w * (float) new_l * (float) new_l;
                    if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = (i8) new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    for (int i = 0; i < n; ++i) L[i] = (i8) (L[i] + nmax);
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

static float q_make_qkx2_(int n, int nmax, const float * x, const float * weights,
                          u8 * L, float * the_min, u8 * Laux,
                          float rmin, float rdelta, int nstep, int use_mad) {
    float mn = x[0], mx = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (mn > 0.0f) mn = 0.0f;
    if (mx == mn) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -mn;
        return 0.0f;
    }
    float iscale = (float) nmax / (mx - mn);
    float scale = 1.0f / iscale;
    float best_error = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = q_nearest_(iscale * (x[i] - mn));
        l = q_max_i_(0, q_min_i_(nmax, l));
        L[i] = (u8) l;
        float diff = scale * (float) l + mn - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -mn;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * (float) is + (float) nmax) / (mx - mn);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = q_nearest_(iscale * (x[i] - mn));
            l = q_max_i_(0, q_min_i_(nmax, l));
            Laux[i] = (u8) l;
            float w = weights[i];
            sum_l += w * (float) l;
            sum_l2 += w * (float) l * (float) l;
            sum_xl += w * (float) l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0.0f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * (float) Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                mn = this_min;
            }
        }
    }
    *the_min = -mn;
    return scale;
}

static inline void q_q1_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float sum_abs = 0.0f;
    for (int j = 0; j < 128; ++j) sum_abs += fabsf(x[j]);
    q_st16_g_(out, sum_abs / 128.0f);
    for (int j = 0; j < 16; ++j) out[2 + j] = 0;
    for (int j = 0; j < 128; ++j) {
        if (x[j] >= 0.0f) out[2 + (j >> 3)] |= (u8) (1u << (j & 7));
    }
}

static inline void q_q2_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    q_st16_g_(out, d);
    for (int j = 0; j < 16; ++j) out[2 + j] = 0;
    for (int j = 0; j < 64; ++j) {
        int q = (int) roundf(x[j] * id) + 1;
        if (q < 0) q = 0;
        if (q > 3) q = 3;
        out[2 + (j >> 2)] |= (u8) (((u32) q) << ((j & 3) * 2));
    }
}

static inline void q_q4_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f, maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = x[j];
        float av = fabsf(v);
        if (av > amax) { amax = av; maxv = v; }
    }
    float d = maxv / -8.0f;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out, d);
    for (int j = 0; j < 16; ++j) {
        float x0 = x[j] * id;
        float x1 = x[j + 16] * id;
        int v0 = (int) floorf(x0 + 8.5f);
        int v1 = (int) floorf(x1 + 8.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
        if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
        out[2 + j] = (u8) ((v0 & 15) | ((v1 & 15) << 4));
    }
}

static inline void q_q4_1_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float mn = QFLT_MAX, mx = -QFLT_MAX;
    for (int j = 0; j < 32; ++j) {
        float v = x[j];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    float d = (mx - mn) / 15.0f;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out, d);
    q_st16_g_(out + 2, mn);
    for (int j = 0; j < 16; ++j) {
        float x0 = (x[j] - mn) * id;
        float x1 = (x[j + 16] - mn) * id;
        int v0 = (int) floorf(x0 + 0.5f);
        int v1 = (int) floorf(x1 + 0.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
        if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
        out[4 + j] = (u8) ((v0 & 15) | ((v1 & 15) << 4));
    }
}

static inline void q_q5_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f, maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = x[j];
        float av = fabsf(v);
        if (av > amax) { amax = av; maxv = v; }
    }
    float d = maxv / -16.0f;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out, d);
    u32 qh = 0;
    for (int j = 0; j < 16; ++j) {
        float x0 = x[j] * id;
        float x1 = x[j + 16] * id;
        int v0 = (int) floorf(x0 + 16.5f);
        int v1 = (int) floorf(x1 + 16.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 31) v0 = 31;
        if (v1 < 0) v1 = 0; else if (v1 > 31) v1 = 31;
        out[6 + j] = (u8) ((v0 & 15) | ((v1 & 15) << 4));
        qh |= (u32) ((v0 & 16) >> 4) << j;
        qh |= (u32) ((v1 & 16) >> 4) << (j + 16);
    }
    out[2] = (u8) qh; out[3] = (u8) (qh >> 8); out[4] = (u8) (qh >> 16); out[5] = (u8) (qh >> 24);
}

static inline void q_q5_1_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float mn = QFLT_MAX, mx = -QFLT_MAX;
    for (int j = 0; j < 32; ++j) {
        float v = x[j];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    float d = (mx - mn) / 31.0f;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out, d);
    q_st16_g_(out + 2, mn);
    u32 qh = 0;
    for (int j = 0; j < 16; ++j) {
        float x0 = (x[j] - mn) * id;
        float x1 = (x[j + 16] - mn) * id;
        int v0 = (int) floorf(x0 + 0.5f);
        int v1 = (int) floorf(x1 + 0.5f);
        if (v0 < 0) v0 = 0; else if (v0 > 31) v0 = 31;
        if (v1 < 0) v1 = 0; else if (v1 > 31) v1 = 31;
        out[8 + j] = (u8) ((v0 & 15) | ((v1 & 15) << 4));
        qh |= (u32) ((v0 & 16) >> 4) << j;
        qh |= (u32) ((v1 & 16) >> 4) << (j + 16);
    }
    out[4] = (u8) qh; out[5] = (u8) (qh >> 8); out[6] = (u8) (qh >> 16); out[7] = (u8) (qh >> 24);
}

static inline void q_q8_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax / 127.0f;
    float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    q_st16_g_(out, d);
    for (int j = 0; j < 32; ++j) {
        int q = q_round_even_(x[j] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out[2 + j] = (u8) (i8) q;
    }
}

static inline void q_mxfp4_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    u8 e = 0u;
    if (amax > 0.0f) {
        int ie = (int) floorf(log2f(amax)) - 2 + 127;
        if (ie < 0) ie = 0; else if (ie > 254) ie = 254;
        e = (u8) ie;
    }
    float d = e8m0_half(e);
    out[0] = e;
    for (int j = 0; j < 16; ++j) {
        int x0 = q_best_fp4_(x[j], d);
        int x1 = q_best_fp4_(x[j + 16], d);
        out[1 + j] = (u8) (x0 | (x1 << 4));
    }
}

static inline void q_nvfp4_(const float * x, __attribute__((address_space(1))) u8 * out) {
    for (int s = 0; s < 4; ++s) {
        const float * xb = x + s * 16;
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        u8 ue = f32_to_ue4m3(amax / 6.0f);
        out[s] = ue;
        float d = ue4m3_to_f32(ue);
        for (int j = 0; j < 8; ++j) {
            int x0 = q_best_fp4_(xb[j], d);
            int x1 = q_best_fp4_(xb[j + 8], d);
            out[4 + s * 8 + j] = (u8) (x0 | (x1 << 4));
        }
    }
}

static inline void q_q2_k_(const float * x, u8 * out) {
    float * W = lds_mm + 256;
    u8 * L = (u8 *) (lds_mm + 512);
    u8 * Laux = L + 256;
    float * SC = lds_mm + 1024;
    float * MN = lds_mm + 1280;
    float max_scale = 0.0f, max_min = 0.0f;
    for (int j = 0; j < 16; ++j) {
        for (int l = 0; l < 16; ++l) W[l] = fabsf(x[16 * j + l]);
        SC[j] = q_make_qkx2_(16, 3, x + 16 * j, W, L + 16 * j, &MN[j], Laux, -0.5f, 0.1f, 15, 1);
        if (SC[j] > max_scale) max_scale = SC[j];
        if (MN[j] > max_min) max_min = MN[j];
    }
    if (max_scale > 0.0f) {
        float iscale = 15.0f / max_scale;
        for (int j = 0; j < 16; ++j) {
            int l = q_max_i_(0, q_min_i_(15, q_nearest_(iscale * SC[j])));
            out[j] = (u8) l;
        }
        q_st16_(out + 80, max_scale / 15.0f);
    } else {
        for (int j = 0; j < 16; ++j) out[j] = 0;
        q_st16_(out + 80, 0.0f);
    }
    if (max_min > 0.0f) {
        float iscale = 15.0f / max_min;
        for (int j = 0; j < 16; ++j) {
            int l = q_max_i_(0, q_min_i_(15, q_nearest_(iscale * MN[j])));
            out[j] |= (u8) ((l & 15) << 4);
        }
        q_st16_(out + 82, max_min / 15.0f);
    } else {
        q_st16_(out + 82, 0.0f);
    }
    float dv = fp16_to_f32((u16) out[80] | ((u16) out[81] << 8));
    float dmv = fp16_to_f32((u16) out[82] | ((u16) out[83] << 8));
    for (int j = 0; j < 16; ++j) {
        float d = dv * (float) (out[j] & 15);
        if (d == 0.0f) {
            for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 0;
            continue;
        }
        float dm = dmv * (float) (out[j] >> 4);
        for (int ii = 0; ii < 16; ++ii) {
            int l = q_nearest_((x[16 * j + ii] + dm) / d);
            l = q_max_i_(0, q_min_i_(3, l));
            L[16 * j + ii] = (u8) l;
        }
    }
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            out[16 + j / 4 + l] = (u8) (L[j + l] | (L[j + l + 32] << 2) |
                                         (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

static inline void q_q3_k_(const float * x, u8 * out) {
    u8 * L = (u8 *) (lds_mm + 512);
    float * SC = lds_mm + 1024;
    float max_scale = 0.0f, amax = 0.0f;
    for (int j = 0; j < 16; ++j) {
        SC[j] = q_make_q3_quants_(16, 4, x + 16 * j, (i8 *) (L + 16 * j));
        float sc = fabsf(SC[j]);
        if (sc > amax) { amax = sc; max_scale = SC[j]; }
    }
    for (int j = 0; j < 12; ++j) out[96 + j] = 0;
    if (max_scale != 0.0f) {
        float iscale = -32.0f / max_scale;
        for (int j = 0; j < 16; ++j) {
            int l = q_nearest_(iscale * SC[j]);
            l = q_max_i_(-32, q_min_i_(31, l)) + 32;
            if (j < 8) {
                out[96 + j] = (u8) (l & 15);
            } else {
                out[96 + j - 8] |= (u8) ((l & 15) << 4);
            }
            l >>= 4;
            out[96 + (j % 4) + 8] |= (u8) (l << (2 * (j / 4)));
        }
        q_st16_(out + 108, 1.0f / iscale);
    } else {
        q_st16_(out + 108, 0.0f);
    }
    float dv = fp16_to_f32((u16) out[108] | ((u16) out[109] << 8));
    for (int j = 0; j < 16; ++j) {
        int sc;
        if (j < 8) sc = (int) (out[96 + j] & 15);
        else sc = (int) (out[96 + j - 8] >> 4);
        sc = (sc | (((int) (out[96 + 8 + (j % 4)] >> (2 * (j / 4))) & 3) << 4)) - 32;
        float d = dv * (float) sc;
        if (d == 0.0f) {
            for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 0;
            continue;
        }
        for (int ii = 0; ii < 16; ++ii) {
            int l = q_nearest_(x[16 * j + ii] / d);
            l = q_max_i_(-4, q_min_i_(3, l));
            L[16 * j + ii] = (u8) (l + 4);
        }
    }
    for (int j = 0; j < 32; ++j) out[j] = 0;
    int m = 0;
    u8 hm = 1;
    for (int j = 0; j < 256; ++j) {
        if (L[j] > 3) {
            out[m] |= hm;
            L[j] -= 4;
        }
        if (++m == 32) { m = 0; hm = (u8) (hm << 1); }
    }
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            out[32 + j / 4 + l] = (u8) (L[j + l] | (L[j + l + 32] << 2) |
                                         (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
}

static inline void q_q4_k_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float * W = lds_mm + 256;
    u8 * L = (u8 *) (lds_mm + 512);
    u8 * Laux = L + 256;
    float * SC = lds_mm + 1024;
    float * MN = lds_mm + 1280;
    float max_scale = 0.0f, max_min = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float sum_x2 = 0.0f;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32.0f);
        for (int l = 0; l < 32; ++l) W[l] = av_x + fabsf(x[32 * j + l]);
        SC[j] = q_make_qkx2_(32, 15, x + 32 * j, W, L + 32 * j, &MN[j], Laux, -1.0f, 0.1f, 20, 0);
        float sc = SC[j];
        if (sc > max_scale) max_scale = sc;
        float mn = MN[j];
        if (mn > max_min) max_min = mn;
    }
    float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
    float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
    for (int j = 0; j < 12; ++j) out[4 + j] = 0;
    for (int j = 0; j < 8; ++j) {
        int ls = q_max_i_(0, q_min_i_(63, q_nearest_(inv_scale * SC[j])));
        int lm = q_max_i_(0, q_min_i_(63, q_nearest_(inv_min * MN[j])));
        if (j < 4) {
            out[4 + j] = (u8) ls;
            out[4 + j + 4] = (u8) lm;
        } else {
            out[4 + j + 4] = (u8) ((ls & 15) | ((lm & 15) << 4));
            out[4 + j - 4] |= (u8) ((ls >> 4) << 6);
            out[4 + j] |= (u8) ((lm >> 4) << 6);
        }
    }
    q_st16_g_(out, max_scale / 63.0f);
    q_st16_g_(out + 2, max_min / 63.0f);
    float dv = fp16_to_f32((u16) out[0] | ((u16) out[1] << 8));
    float dmv = fp16_to_f32((u16) out[2] | ((u16) out[3] << 8));
    for (int j = 0; j < 8; ++j) {
        u32 sc, m;
        get_scale_min_k4(j, out + 4, &sc, &m);
        float d = dv * (float) sc;
        if (d == 0.0f) {
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = 0;
            continue;
        }
        float dm = dmv * (float) m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = q_nearest_((x[32 * j + ii] + dm) / d);
            l = q_max_i_(0, q_min_i_(15, l));
            L[32 * j + ii] = (u8) l;
        }
    }
    u8 * q = out + 16;
    for (int j = 0; j < 256; j += 64) {
        for (int l = 0; l < 32; ++l) q[l] = (u8) (L[j + l] | (L[j + l + 32] << 4));
        q += 32;
    }
}

static inline void q_q5_k_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float * W = lds_mm + 256;
    u8 * L = (u8 *) (lds_mm + 512);
    u8 * Laux = L + 256;
    float * SC = lds_mm + 1024;
    float * MN = lds_mm + 1280;
    float max_scale = 0.0f, max_min = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float sum_x2 = 0.0f;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32.0f);
        for (int l = 0; l < 32; ++l) W[l] = av_x + fabsf(x[32 * j + l]);
        SC[j] = q_make_qkx2_(32, 31, x + 32 * j, W, L + 32 * j, &MN[j], Laux, -0.5f, 0.1f, 15, 0);
        float sc = SC[j];
        if (sc > max_scale) max_scale = sc;
        float mn = MN[j];
        if (mn > max_min) max_min = mn;
    }
    float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
    float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
    for (int j = 0; j < 12; ++j) out[4 + j] = 0;
    for (int j = 0; j < 8; ++j) {
        int ls = q_max_i_(0, q_min_i_(63, q_nearest_(inv_scale * SC[j])));
        int lm = q_max_i_(0, q_min_i_(63, q_nearest_(inv_min * MN[j])));
        if (j < 4) {
            out[4 + j] = (u8) ls;
            out[4 + j + 4] = (u8) lm;
        } else {
            out[4 + j + 4] = (u8) ((ls & 15) | ((lm & 15) << 4));
            out[4 + j - 4] |= (u8) ((ls >> 4) << 6);
            out[4 + j] |= (u8) ((lm >> 4) << 6);
        }
    }
    q_st16_g_(out, max_scale / 63.0f);
    q_st16_g_(out + 2, max_min / 63.0f);
    float dv = fp16_to_f32((u16) out[0] | ((u16) out[1] << 8));
    float dmv = fp16_to_f32((u16) out[2] | ((u16) out[3] << 8));
    for (int j = 0; j < 8; ++j) {
        u32 sc, m;
        get_scale_min_k4(j, out + 4, &sc, &m);
        float d = dv * (float) sc;
        if (d == 0.0f) {
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = 0;
            continue;
        }
        float dm = dmv * (float) m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = q_nearest_((x[32 * j + ii] + dm) / d);
            l = q_max_i_(0, q_min_i_(31, l));
            L[32 * j + ii] = (u8) l;
        }
    }
    for (int j = 0; j < 32; ++j) out[16 + j] = 0;
    u8 * qh = out + 16;
    u8 * ql = out + 48;
    u8 m1 = 1, m2 = 2;
    for (int n = 0; n < 256; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = (u8) (l1 | (l2 << 4));
        }
        m1 = (u8) (m1 << 2);
        m2 = (u8) (m2 << 2);
        ql += 32;
    }
}

static inline void q_q6_k_(const float * x, __attribute__((address_space(1))) u8 * out) {
    u8 * L = (u8 *) (lds_mm + 512);
    float * SC = lds_mm + 1024;
    float max_scale = 0.0f, max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        float scale = q_make_qx_quants_(16, 32, x + 16 * ib, (i8 *) (L + 16 * ib), 1);
        SC[ib] = scale;
        float abs_scale = fabsf(scale);
        if (abs_scale > max_abs_scale) {
            max_abs_scale = abs_scale;
            max_scale = scale;
        }
    }
    if (max_abs_scale < QEPS) {
        for (int i = 0; i < 210; ++i) out[i] = 0;
        return;
    }
    float iscale = -128.0f / max_scale;
    q_st16_g_(out + 208, 1.0f / iscale);
    for (int ib = 0; ib < 16; ++ib) {
        int l = q_max_i_(-128, q_min_i_(127, q_nearest_(iscale * SC[ib])));
        out[192 + ib] = (u8) (i8) l;
    }
    float dv = fp16_to_f32((u16) out[208] | ((u16) out[209] << 8));
    for (int j = 0; j < 16; ++j) {
        float d = dv * (float) (i8) out[192 + j];
        if (d == 0.0f) {
            for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 32;
            continue;
        }
        for (int ii = 0; ii < 16; ++ii) {
            int l = q_nearest_(x[16 * j + ii] / d);
            l = q_max_i_(-32, q_min_i_(31, l));
            L[16 * j + ii] = (u8) (l + 32);
        }
    }
    u8 * ql = out;
    u8 * qh = out + 128;
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; ++l) {
            u8 q1 = (u8) (L[j + l] & 15);
            u8 q2 = (u8) (L[j + l + 32] & 15);
            u8 q3 = (u8) (L[j + l + 64] & 15);
            u8 q4 = (u8) (L[j + l + 96] & 15);
            ql[l] = (u8) (q1 | (q3 << 4));
            ql[l + 32] = (u8) (q2 | (q4 << 4));
            qh[l] = (u8) ((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) |
                          ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
}

static inline void q_tq1_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out + 52, d);
    for (int m = 0; m < 32; ++m) {
        u32 q = 0;
        for (int n = 0; n < 5; ++n) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[m + n * 32] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        out[m] = (u8) (((u32) q * 256u + 242u) / 243u);
    }
    for (int m = 0; m < 16; ++m) {
        u32 q = 0;
        for (int n = 0; n < 5; ++n) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[160 + m + n * 16] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        out[32 + m] = (u8) (((u32) q * 256u + 242u) / 243u);
    }
    for (int h = 0; h < 4; ++h) {
        u32 q = 0;
        for (int m = 0; m < 4; ++m) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[240 + h + m * 4] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        q *= 3u;
        out[48 + h] = (u8) ((q * 256u + 242u) / 243u);
    }
}

static inline void q_tq2_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out + 64, d);
    for (int ch = 0; ch < 2; ++ch) {
        for (int m = 0; m < 32; ++m) {
            u32 q = 0;
            for (int n = 0; n < 4; ++n) {
                int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[ch * 128 + m + n * 32] * id) + 1));
                q += (((u32) xi) & 3u) << (2 * n);
            }
            out[ch * 32 + m] = (u8) q;
        }
    }
}

static inline void q_ptq1_0_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float amax = 0.0f;
    for (int j = 0; j < 128; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax;
    float id = d ? 1.0f / d : 0.0f;
    q_st16_g_(out + 26, d);
    for (int m = 0; m < 16; ++m) {
        u32 q = 0;
        for (int n = 0; n < 5; ++n) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[m + n * 16] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        out[m] = (u8) (((u32) q * 256u + 242u) / 243u);
    }
    for (int m = 0; m < 8; ++m) {
        u32 q = 0;
        for (int n = 0; n < 5; ++n) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[80 + m + n * 8] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        out[16 + m] = (u8) (((u32) q * 256u + 242u) / 243u);
    }
    for (int h = 0; h < 2; ++h) {
        u32 q = 0;
        for (int m = 0; m < 4; ++m) {
            int xi = q_max_i_(0, q_min_i_(2, (int) roundf(x[120 + h + m * 2] * id) + 1));
            q = q * 3u + (u32) xi;
        }
        q *= 3u;
        out[24 + h] = (u8) ((q * 256u + 242u) / 243u);
    }
}

static inline void q_iq4_nl_(const float * x, __attribute__((address_space(1))) u8 * out) {
    u8 * L = (u8 *) (lds_mm + 512);
    float * W = lds_mm + 256;
    float amax = 0.0f, maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float a = fabsf(x[j]);
        if (a > amax) { amax = a; maxv = x[j]; }
        W[j] = x[j] * x[j];
    }
    if (amax < QEPS) {
        for (int j = 0; j < 18; ++j) out[j] = 0;
        return;
    }
    float d = maxv / (float) iq4nl_val(0u);
    float idt = 1.0f / d;
    for (int j = 0; j < 32; ++j) L[j] = (u8) q_best_iq4_(idt * x[j]);
    float sqx = 0.0f, sq2 = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float q = (float) iq4nl_val(L[j]);
        sqx += W[j] * q * x[j];
        sq2 += W[j] * q * q;
    }
    float sc = sq2 > 0.0f ? sqx / sq2 : 0.0f;
    q_st16_g_(out, sc);
    for (int j = 0; j < 16; ++j) out[2 + j] = (u8) (L[j] | (L[j + 16] << 4));
}

static inline void q_iq4_xs_(const float * x, __attribute__((address_space(1))) u8 * out) {
    float * W = lds_mm + 256;
    u8 * L = (u8 *) (lds_mm + 512);
    float * SC = lds_mm + 1024;
    float * FB = lds_mm + 1536;
    float * mid = FB;
    float * idt = FB + 32;
    float * sqx = FB + 48;
    float * sq2 = FB + 64;
    for (int k = 0; k < 15; ++k) {
        mid[k] = 0.5f * ((float) iq4nl_val((u32) k) + (float) iq4nl_val((u32) (k + 1)));
    }
    float max_scale = 0.0f, amax_scale = 0.0f;
    const float v0 = (float) iq4nl_val(0u);
    for (int ib = 0; ib < 8; ++ib) {
        const float * xb = x + 32 * ib;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) { amax = a; maxv = xb[j]; }
            W[j] = xb[j] * xb[j];
        }
        if (amax < QEPS) {
            SC[ib] = 0.0f;
            continue;
        }
        float d = -maxv / v0;
        idt[0] = 1.0f / d;
        for (int t = 1; t < 16; ++t) {
            idt[t] = ((float) t - 1.0f - 7.0f + v0) / maxv;
        }
        for (int t = 0; t < 16; ++t) { sqx[t] = 0.0f; sq2[t] = 0.0f; }
        for (int j = 0; j < 32; ++j) {
            float w = W[j];
            float v = xb[j];
            for (int t = 0; t < 16; ++t) {
                float q = (float) iq4nl_val((u32) q_best_iq4_(idt[t] * v));
                sqx[t] += w * q * v;
                sq2[t] += w * q * q;
            }
        }
        float dd = sq2[0] > 0.0f ? sqx[0] / sq2[0] : 0.0f;
        float best = dd * sqx[0];
        for (int t = 1; t < 16; ++t) {
            if (sq2[t] > 0.0f && sqx[t] * sqx[t] > best * sq2[t]) {
                dd = sqx[t] / sq2[t];
                best = dd * sqx[t];
            }
        }
        SC[ib] = dd;
        float abs_d = fabsf(dd);
        if (abs_d > amax_scale) {
            amax_scale = abs_d;
            max_scale = dd;
        }
    }
    float dscale = -max_scale / 32.0f;
    q_st16_g_(out, dscale);
    float id = dscale ? 1.0f / dscale : 0.0f;
    u32 sh = 0;
    for (int ib = 0; ib < 8; ++ib) {
        int l = q_nearest_(id * SC[ib]);
        l = q_max_i_(-32, q_min_i_(31, l));
        float dl = dscale * (float) l;
        float idl = dl ? 1.0f / dl : 0.0f;
        u8 * Lb = L + 32 * ib;
        for (int j = 0; j < 32; ++j) Lb[j] = (u8) q_best_iq4_(idl * x[32 * ib + j]);
        l += 32;
        u8 l_l = (u8) (l & 15);
        u8 l_h = (u8) (l >> 4);
        if ((ib & 1) == 0) out[4 + (ib >> 1)] = l_l;
        else out[4 + (ib >> 1)] |= (u8) (l_l << 4);
        sh |= ((u32) l_h) << (2 * (ib & 7));
    }
    out[2] = (u8) sh;
    out[3] = (u8) (sh >> 8);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 16; ++j) {
            out[8 + 16 * i + j] = (u8) (L[32 * i + j] | (L[32 * i + 16 + j] << 4));
        }
    }
}
