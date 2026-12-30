#include "kfd_internal.h"
#include "kfd_kernel_abi.h"
#include "kfd_v2_bridge.h"

namespace kfd_backend {

bool launch_unary_generic(KfdRuntime& runtime, const ggml_tensor* node,
                          uint32_t opcode, float p0, float p1, float p2, float p3) {
    const ggml_tensor* src0 = node->src[0];
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));
    if (total == 0) return true;
    const bool strided_v4 = (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
        src0->nb[0] == 4u && node->nb[0] == 4u && (node->ne[0] & 3) == 0 &&
        (opcode == 0u || opcode == 2u || opcode == 4u || opcode == 6u || opcode == 7u ||
         opcode == 10u || opcode == 13u || opcode == 15u || opcode == 29u) &&
        aligned16(src0->data) && aligned16(node->data) &&
        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0);
    ArgBuf args;
    args.ptr(src0->data); args.ptr(node->data);
    args.u32(static_cast<uint32_t>(type_code(src0->type)));
    args.u32(opcode);
    args.f32(p0); args.f32(p1); args.f32(p2); args.f32(p3);
    args.u32(static_cast<uint32_t>(node->ne[0]));
    args.u32(static_cast<uint32_t>(node->ne[1]));
    args.u32(static_cast<uint32_t>(node->ne[2]));
    args.u32(static_cast<uint32_t>(node->ne[3]));
    args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
    args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
    args.u32(strided_v4 ? 2u : 0u);
    return launch_args(runtime, "k_unary_generic", grid_for(strided_v4 ? (total >> 2) : total, 256), 1, 1, 256, 1, 1, args);
}

bool launch_unary_contig(KfdRuntime& runtime, const ggml_tensor* node,
                         uint32_t opcode, float p0, float p1, float p2, float p3) {
    const ggml_tensor* src0 = node->src[0];
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));
    if (total == 0) return true;
    if (total > 0xffffffffULL) return launch_unary_generic(runtime, node, opcode, p0, p1, p2, p3);
    const uint32_t n = static_cast<uint32_t>(total);
    if (src0->type == GGML_TYPE_F32 && (n & 3u) == 0u && aligned16(src0->data) && aligned16(node->data)) {
        ArgBuf args;
        args.ptr(src0->data); args.ptr(node->data);
        args.u32(opcode); args.f32(p0); args.f32(p1); args.f32(p2); args.f32(p3); args.u32(n);
        return launch_args(runtime, "k_unary_contig_f32_v4", grid_for(n >> 2, 256), 1, 1, 256, 1, 1, args);
    }
    ArgBuf args;
    args.ptr(src0->data); args.ptr(node->data);
    args.u32(static_cast<uint32_t>(type_code(src0->type)));
    args.u32(opcode);
    args.f32(p0); args.f32(p1); args.f32(p2); args.f32(p3);
    args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
    args.u64(0u); args.u64(0u); args.u64(0u); args.u64(0u);
    args.u64(0u); args.u64(0u); args.u64(0u); args.u64(0u);
    args.u32(1u);
    return launch_args(runtime, "k_unary_generic", grid_for(n, 256), 1, 1, 256, 1, 1, args);
}

bool dispatch_conv2d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry,
                                  const ggml_tensor* ker, const ggml_tensor* inp,
                                  const ggml_tensor* dst, int32_t p0, int32_t p1) {
    const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
    const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
    const uint32_t cin = static_cast<uint32_t>(ker->ne[2]);
    const uint32_t cout = static_cast<uint32_t>(ker->ne[3]);
    const uint32_t iw = static_cast<uint32_t>(inp->ne[0]);
    const uint32_t ih = static_cast<uint32_t>(inp->ne[1]);
    const uint32_t ow = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t oh = static_cast<uint32_t>(dst->ne[1]);
    const uint32_t nbatch = static_cast<uint32_t>(dst->ne[3]);
    if (kw == 0u || kh == 0u || ow == 0u || oh == 0u || cout == 0u || nbatch == 0u) return true;
    if (kw <= 3u && kh <= 3u && cin > 0u &&
        inp->nb[0] == 4u && dst->nb[0] == 4u &&
        (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32)) {
        const uint32_t n_ow_t = (ow + 31u) / 32u;
        const uint32_t n_oh_t = (oh + 3u) / 4u;
        const uint32_t n_oc_128 = (cout + 127u) / 128u;
        const uint64_t wgs_128 = static_cast<uint64_t>(n_oc_128) * n_ow_t * n_oh_t * nbatch;
        const bool use_128 = (cout >= 128u && wgs_128 >= 160u);
        const uint32_t oc_tile_sz = use_128 ? 128u : 64u;
        const uint32_t n_oc_t = (cout + oc_tile_sz - 1u) / oc_tile_sz;
        const uint32_t oc_pad = n_oc_t * oc_tile_sz;
        const uint32_t n_ic_blk = (cin + 31u) / 32u;
        const uint64_t w_bytes = static_cast<uint64_t>(n_ic_blk) * kh * kw * oc_pad * 64u;
        const uint64_t gx = static_cast<uint64_t>(n_oc_t) * n_ow_t * n_oh_t;
        if (w_bytes <= (64ULL << 20) && gx > 0u && gx <= 0xffffffffULL) {
            void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
            if (w_pk) {
                ArgBuf pa;
                pa.ptr(ker->data); pa.ptr(w_pk);
                pa.u32(0u);
                pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
                pa.u32(kw); pa.u32(kh); pa.u32(1u); pa.u32(cin); pa.u32(cout); pa.u32(oc_pad); pa.u32(n_ic_blk);
                pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
                if (!launch_args(runtime, "k_conv_pack_w_vec_f16",
                                 n_ic_blk, grid_for(oc_pad, 8), 1, 256, 1, 1, pa)) return false;
                if (!runtime.barrier()) return false;
                ArgBuf wa;
                wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
                wa.u32(0u); wa.u32(use_128 ? 0u : 1u);
                wa.u32(kw); wa.u32(kh); wa.u32(1u); wa.u32(cin); wa.u32(cout); wa.u32(oc_pad); wa.u32(n_ic_blk);
                wa.u32(iw); wa.u32(ih); wa.u32(1u); wa.u32(ow); wa.u32(oh); wa.u32(1u);
                wa.i32(p0); wa.i32(p1); wa.i32(0);
                wa.u32(n_oc_t); wa.u32(n_ow_t); wa.u32(n_oh_t);
                wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
                wa.u64(dst->nb[1]); wa.u64(dst->nb[2]); wa.u64(dst->nb[3]);
                return launch_args(runtime, "k_conv_wmma_bk32_f16",
                                   static_cast<uint32_t>(gx), 1, nbatch, 128, 1, 1, wa);
            }
        }
    }
    return false;
}

bool dispatch_conv3d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry,
                                  const ggml_tensor* ker, const ggml_tensor* inp,
                                  const ggml_tensor* dst, uint32_t IC, uint32_t OC,
                                  uint32_t ow, uint32_t oh, uint32_t od, uint32_t nbatch,
                                  int32_t p0, int32_t p1, int32_t p2) {
    const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
    const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
    const uint32_t kd = static_cast<uint32_t>(ker->ne[2]);
    const uint32_t iw = static_cast<uint32_t>(inp->ne[0]);
    const uint32_t ih = static_cast<uint32_t>(inp->ne[1]);
    const uint32_t id = static_cast<uint32_t>(inp->ne[2]);
    if (kw == 0u || kh == 0u || kd == 0u || ow == 0u || oh == 0u || od == 0u || OC == 0u || nbatch == 0u) return true;
    if (kw <= 3u && kh <= 3u && kd <= 3u && IC > 0u &&
        inp->nb[0] == 4u && (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32)) {
        const uint32_t n_ow_t = (ow + 31u) / 32u;
        const uint32_t n_oh_t = (oh + 3u) / 4u;
        const uint32_t n_oc_128 = (OC + 127u) / 128u;
        const uint64_t wgs_128 = static_cast<uint64_t>(n_oc_128) * n_ow_t * n_oh_t * od * nbatch;
        const bool use_128 = (OC >= 128u && wgs_128 >= 200u);
        const uint32_t oc_tile_sz = use_128 ? 128u : 64u;
        const uint32_t n_oc_t = (OC + oc_tile_sz - 1u) / oc_tile_sz;
        const uint32_t oc_pad = n_oc_t * oc_tile_sz;
        const uint32_t n_ic_blk = (IC + 31u) / 32u;
        const uint64_t w_bytes = static_cast<uint64_t>(kd) * n_ic_blk * kh * kw * oc_pad * 64u;
        const uint64_t gx = static_cast<uint64_t>(n_oc_t) * n_ow_t * n_oh_t * od;
        if (w_bytes <= (64ULL << 20) && gx > 0u && gx <= 0xffffffffULL) {
            void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
            if (w_pk) {
                ArgBuf pa;
                pa.ptr(ker->data); pa.ptr(w_pk);
                pa.u32(1u);
                pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
                pa.u32(kw); pa.u32(kh); pa.u32(kd); pa.u32(IC); pa.u32(OC); pa.u32(oc_pad); pa.u32(n_ic_blk);
                pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
                if (!launch_args(runtime, "k_conv_pack_w_vec_f16",
                                 n_ic_blk, grid_for(oc_pad, 4), 1, 128, 1, 1, pa)) return false;
                if (!runtime.barrier()) return false;
                const uint64_t d_nb1 = static_cast<uint64_t>(ow) * 4u;
                const uint64_t d_nb2 = d_nb1 * oh;
                const uint64_t d_nb3 = d_nb2 * od;
                ArgBuf wa;
                wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
                wa.u32(1u); wa.u32(use_128 ? 0u : 1u);
                wa.u32(kw); wa.u32(kh); wa.u32(kd); wa.u32(IC); wa.u32(OC); wa.u32(oc_pad); wa.u32(n_ic_blk);
                wa.u32(iw); wa.u32(ih); wa.u32(id); wa.u32(ow); wa.u32(oh); wa.u32(od);
                wa.i32(p0); wa.i32(p1); wa.i32(p2);
                wa.u32(n_oc_t); wa.u32(n_ow_t); wa.u32(n_oh_t);
                wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
                wa.u64(d_nb1); wa.u64(d_nb2); wa.u64(d_nb3);
                return launch_args(runtime, "k_conv_wmma_bk32_f16",
                                   static_cast<uint32_t>(gx), 1, nbatch, 128, 1, 1, wa);
            }
        }
    }
    return false;
}

bool launch_conv_transpose_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const ConvTransposeOpArgs& c) {
    ArgBuf a;
    a.ptr(c.p0); a.ptr(c.p1); a.ptr(c.dst);
    a.u32(c.mode); a.u32(c.ktype);
    for (int i = 0; i < 10; ++i) a.u32(c.d[i]);
    a.i32(c.s0); a.i32(c.pad0);
    for (int i = 0; i < 4; ++i) a.u64(c.a_nb[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.b_nb[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.d_nb[i]);
    return launch_args(rt, "k_conv_transpose_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_im2col_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const Im2colOpArgs& c) {
    ArgBuf a;
    a.ptr(c.src); a.ptr(c.dst);
    a.u32(c.mode); a.u32(c.stype); a.u32(c.dtype); a.u32(c.flags);
    a.u32(c.KW); a.u32(c.KH); a.u32(c.KD); a.u32(c.IC);
    a.u32(c.IW); a.u32(c.IH); a.u32(c.ID); a.u32(c.OW); a.u32(c.OH); a.u32(c.OD);
    a.i32(c.s0); a.i32(c.s1); a.i32(c.s2);
    a.i32(c.p0); a.i32(c.p1); a.i32(c.p2);
    a.i32(c.d0); a.i32(c.d1); a.i32(c.d2);
    a.u32(c.p_a); a.u32(c.p_b); a.u32(c.p_c); a.u32(c.p_d);
    for (int i = 0; i < 4; ++i) a.u64(c.s_nb[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.d_nb[i]);
    return launch_args(rt, "k_im2col_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_conv_nd_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const ConvNdOpArgs& c) {
    ArgBuf a;
    a.ptr(c.kernel); a.ptr(c.src); a.ptr(c.dst);
    a.u32(c.mode); a.u32(c.ktype);
    a.u32(c.kw); a.u32(c.kh); a.u32(c.kd); a.u32(c.cin); a.u32(c.cout);
    a.u32(c.iw); a.u32(c.ih); a.u32(c.id);
    a.i32(c.s0); a.i32(c.s1); a.i32(c.s2);
    a.i32(c.p0); a.i32(c.p1); a.i32(c.p2);
    a.i32(c.d0); a.i32(c.d1); a.i32(c.d2);
    for (int i = 0; i < 4; ++i) a.u32(c.ne[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.k_nb[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.s_nb[i]);
    for (int i = 0; i < 4; ++i) a.u64(c.d_nb[i]);
    return launch_args(rt, "k_conv_nd_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_pool_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const PoolOpArgs& c) {
    ArgBuf a;
    a.ptr(c.src); a.ptr(c.fwd); a.ptr(c.dst);
    a.u32(c.mode); a.u32(c.stype); a.u32(c.pool_op);
    a.u32(c.IW); a.u32(c.IH); a.u32(c.OW); a.u32(c.OH); a.u32(c.n2); a.u32(c.n3); a.u32(c.rows);
    a.i32(c.k0); a.i32(c.k1); a.i32(c.s0); a.i32(c.s1); a.i32(c.p0); a.i32(c.p1);
    for (int i = 0; i < 4; ++i) a.u64(c.s_nb[i]);
    for (int i = 0; i < 3; ++i) a.u64(c.d_nb[i]);
    return launch_args(rt, "k_pool_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_dsv4_hc_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const Dsv4HcOpArgs& c) {
    ArgBuf a;
    a.ptr(c.p0); a.ptr(c.p1); a.ptr(c.p2); a.ptr(c.p3); a.ptr(c.dst);
    a.u32(c.type); a.u32(c.n_embd); a.u32(c.hc); a.u32(c.n_tokens); a.u32(c.bx); a.u32(c.flag);
    a.f32(c.f0); a.f32(c.f1);
    for (int i = 0; i < 13; ++i) a.u64(c.nb[i]);
    a.u32(c.op);
    return launch_args(rt, "k_dsv4_hc_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_hc_post_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t bx,
                              const HcPostOpArgs& h, bool is_static, int kern_override, KfdAllocation* ts_alloc) {
    ArgBuf a;
    a.ptr(h.x); a.ptr(h.gx); a.ptr(h.shexp); a.ptr(h.moe);
    a.ptr(h.residual); a.ptr(h.post_in); a.ptr(h.rms_w); a.ptr(h.w_down);
    a.ptr(h.h_dst); a.ptr(h.norm_dst); a.ptr(h.aux_dst); a.ptr(h.silu_dst);
    a.u32(h.mode); a.u32(h.n_embd); a.u32(h.nt); a.u32(h.n_out); a.u32(h.silu_n); a.u32(h.kfd_slc);
    a.f32(h.p_sc); a.f32(h.p_bias); a.f32(h.eps); a.f32(h.d_sc); a.f32(h.d_bias);
    a.u64(h.x_nb1); a.u64(h.sh_nb1); a.u64(h.mo_nb1);
    a.u64(h.r_nb1); a.u64(h.r_nb2); a.u64(h.p_nb0); a.u64(h.p_nb1);
    a.u64(h.d_nb1); a.u64(h.d_nb2); a.u64(h.w_nb1); a.u64(h.n_nb1); a.u64(h.n_nb2);
    a.u64(h.wd_nb1); a.u64(h.aux_nb1); a.u64(h.silu_nb1);
    if ((h.mode == 3u || h.mode == 6u) && kern_override < 0 && gy == 1u && bx == 256u) {
        if (kfd_v2::bridge_try_dispatch_hc_post_pack(
                &rt, ts_alloc, a.data, a.size,
                h.mode, h.n_embd, h.nt, h.h_dst == h.residual)) {
            return true;
        }
    }
    const char* kn = (h.mode == 8u || h.mode == 9u) ? "k_hc_post_down_m1_q8_0" : "k_hc_post_op";
    uint32_t gx_eff = gx;
    if (h.mode == 3u || h.mode == 6u) {
        int sel = kern_override;
        if (sel < 0) {
            const KfdTuneKey kkey{TUNE_HC_POST_KERN, h.mode, h.nt, h.n_embd, 4u};
            sel = kfd_autotune_select(kkey, 0, 6);
        }
        if (sel == 1) {
            kn = "k_hc_post_sig_rms_pack";
        } else if (sel >= 2 && sel <= 5 && gy == 1u && bx == 256u) {
            static constexpr uint32_t kP1bGrids[4] = {10u, 20u, 40u, 80u};
            kn = "k_hc_post_p1bar";
            gx_eff = std::min(kP1bGrids[sel - 2], h.nt);
        }
    }
    if (is_static) return launch_args_static(rt, kn, gx_eff, gy, 1, bx, 1, 1, a);
    return launch_args(rt, kn, gx_eff, gy, 1, bx, 1, 1, a);
}

bool launch_decode_fused_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                                   const DecodeFusedOpArgs& o) {
    ArgBuf a;
    for (int i = 0; i < 8; ++i) a.ptr(o.p[i]);
    for (int i = 0; i < 3; ++i) a.ptr(o.d[i]);
    a.u32(o.op);
    for (int i = 0; i < 9; ++i) a.u32(o.u[i]);
    for (int i = 0; i < 3; ++i) a.f32(o.f[i]);
    for (int i = 0; i < 13; ++i) a.u64(o.s[i]);
    return launch_args(rt, "k_decode_fused_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_tbo_layout_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                                 const TboLayoutOpArgs& o, bool is_static) {
    ArgBuf a;
    a.ptr(o.p0); a.ptr(o.p1); a.ptr(o.p2); a.ptr(o.dst);
    for (int i = 0; i < 12; ++i) a.u32(o.a[i]);
    for (int i = 0; i < 12; ++i) a.u64(o.s[i]);
    a.f32(o.f0); a.f32(o.f1);
    a.u32(o.opcode);
    if (is_static) return launch_args_static(rt, "k_tbo_layout_op", gx, gy, gz, bx, 1, 1, a);
    return launch_args(rt, "k_tbo_layout_op", gx, gy, gz, bx, 1, 1, a);
}

bool launch_tbo_math_op(KfdRuntime& rt, uint32_t gx, uint32_t bx, const TboMathOpArgs& o) {
    ArgBuf a;
    a.ptr(o.p0); a.ptr(o.p1); a.ptr(o.p2); a.ptr(o.p3); a.ptr(o.p4);
    for (int i = 0; i < 8; ++i) a.u32(o.u[i]);
    for (int i = 0; i < 12; ++i) a.u64(o.s[i]);
    a.f32(o.f0);
    a.u32(o.opcode);
    return launch_args(rt, "k_tbo_math_op", gx, 1, 1, bx, 1, 1, a);
}

bool launch_rms_norm_mul_v4(KfdRuntime& rt, uint32_t gx, const RmsNormMulArgs& r, bool is_static) {
    if (r.mode == 0u && r.flags == 0u && !r.aux && !r.aux_dst && r.w &&
        r.ne2 == 1u && r.ne3 == 1u && r.w_nb1 == 0u &&
        r.scale_mult == 1.0f && r.bias == 0.0f &&
        ((reinterpret_cast<uintptr_t>(r.src) | reinterpret_cast<uintptr_t>(r.w) |
          reinterpret_cast<uintptr_t>(r.dst) | r.nb1 | r.d_nb1) & 15u) == 0u &&
        kfd_v2::bridge_try_dispatch_rms_norm(&rt, r.src, r.w, r.dst, r.ne0, r.ne1, r.eps, r.inv_ne0, r.nb1, r.d_nb1)) {
        return true;
    }
    static const bool no_rn_bx768 = (std::getenv("GGML_KFD_NO_RN_BX768") != nullptr);
    if (!no_rn_bx768 && (r.mode == 0u || r.mode == 2u || (r.mode == 4u && r.aux)) && (!r.aux || r.mode != 0u) && r.flags == 0u &&
        (!r.aux_dst || r.mode == 4u) && r.w &&
        r.ne1 == 1u && r.ne2 == 1u && r.ne3 == 1u && r.ne0 > 2048u && r.ne0 <= 3072u && (r.ne0 & 3u) == 0u &&
        r.bias == 0.0f && r.w_nb1 == 0u && r.kfd_slc == 0u &&
        ((reinterpret_cast<uintptr_t>(r.src) | reinterpret_cast<uintptr_t>(r.w) |
          reinterpret_cast<uintptr_t>(r.aux) | reinterpret_cast<uintptr_t>(r.aux_dst) |
          reinterpret_cast<uintptr_t>(r.dst)) & 15u) == 0u) {
        static_assert(kfd_abi::k_rms_norm_mul_f32_bx768_nargs == 10u);
        static_assert(kfd_abi::k_rms_norm_mul_f32_bx768_bytes == 60u);
        ArgBuf b7;
        b7.ptr(r.src); b7.ptr(r.w); b7.ptr(r.aux); b7.ptr(r.aux_dst); b7.ptr(r.dst);
        b7.u32(r.ne0); b7.f32(r.eps); b7.f32(r.inv_ne0);
        b7.f32((r.mode == 2u) ? r.scale_mult : 1.0f);
        b7.u32(r.mode);
        return launch_args_static(rt, "k_rms_norm_mul_f32_bx768", 1u, 1u, 1u, 768u, 1u, 1u, b7);
    }
    ArgBuf a;
    a.ptr(r.src); a.ptr(r.w); a.ptr(r.aux); a.ptr(r.aux_dst); a.ptr(r.dst);
    a.u32(r.ne0); a.u32(r.ne1); a.u32(r.ne2); a.u32(r.ne3);
    a.u64(r.nb1); a.u64(r.nb2); a.u64(r.nb3);
    a.u64(r.w_nb1); a.u64(r.w_nb2); a.u64(r.w_nb3);
    a.u64(r.a_nb1); a.u64(r.a_nb2); a.u64(r.a_nb3);
    a.u64(r.h_nb1); a.u64(r.h_nb2); a.u64(r.h_nb3);
    a.u64(r.d_nb1); a.u64(r.d_nb2); a.u64(r.d_nb3);
    a.f32(r.eps); a.f32(r.inv_ne0); a.f32(r.scale_mult); a.f32(r.bias);
    a.u32(r.m_ne1); a.u32(r.sh_ne1); a.u32(r.m_ne2); a.u32(r.sh_ne2);
    a.u32(r.flags); a.u32(r.mode); a.u32(r.kfd_slc);
    const bool elem_dbg = kfd_config().elem_dbg;
    if (__builtin_expect(elem_dbg, 0)) {
        static std::atomic<uint32_t> dbg_rn{0u};
        if (dbg_rn.fetch_add(1u, std::memory_order_relaxed) < 96u) {
            std::fprintf(stderr, "[elem-rn] mode=%u st=%d ne=(%u,%u,%u,%u) w_nb1=%llu aux=%d hdst=%d gx=%u\n",
                         r.mode, is_static ? 1 : 0, r.ne0, r.ne1, r.ne2, r.ne3,
                         (unsigned long long)r.w_nb1, r.aux ? 1 : 0, r.aux_dst ? 1 : 0, gx);
            std::fflush(stderr);
        }
    }
    if (is_static) return launch_args_static(rt, "k_rms_norm_mul_f32_v4", gx, 1, 1, 256u, 1, 1, a);
    return launch_args(rt, "k_rms_norm_mul_f32_v4", gx, 1, 1, 256u, 1, 1, a);
}

bool dispatch_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool src0_readonly, FaGateOpt* fa_gate, bool dual_pack_b, bool skip_moe_zero_neg, const FaSparseOpt* fa_sparse, const MmDstOpt* mm_dst) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const uint32_t ne0 = static_cast<uint32_t>(node->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(node->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(node->ne[2]);
    const uint32_t ne3 = static_cast<uint32_t>(node->ne[3]);
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));

    switch (node->op) {
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            if (node->op == GGML_OP_CPY && __builtin_expect(kfd_tree_state().active, 0) && registry &&
                kfd_tree_try_capture_gdn_cpy(registry, src0, node)) {
                return true;
            }
            if (src0->type == node->type && !ggml_is_quantized(src0->type) &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(node)) {
                const uint64_t nbytes = static_cast<uint64_t>(ggml_nbytes(node));
                if ((nbytes & 3u) == 0 && (nbytes >> 2) <= 0xffffffffULL &&
                    ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(node->data)) & 3u) == 0) {
                    const uint32_t n32 = static_cast<uint32_t>(nbytes >> 2);
                    return launch_copy(runtime, src0->data, node->data, n32);
                }
            }
            const bool src_q = ggml_is_quantized(src0->type);
            const bool dst_q = ggml_is_quantized(node->type);
            if (src_q && !dst_q) {
                const uint32_t blk = static_cast<uint32_t>(ggml_blck_size(src0->type));
                const uint64_t total_blocks_64 = static_cast<uint64_t>(ggml_nelements(src0) / blk);
                if (total_blocks_64 > 0xffffffffULL) return false;
                const uint32_t total_blocks = static_cast<uint32_t>(total_blocks_64);
                const bool d_contig = ggml_is_contiguous(node);
                const int stype = kv_type_id(src0->type);
                if (stype < 0) return false;
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(static_cast<uint32_t>(src0->ne[0] / blk));
                args.u32(static_cast<uint32_t>(src0->ne[1]));
                args.u32(static_cast<uint32_t>(src0->ne[2]));
                args.u32(static_cast<uint32_t>(src0->ne[3]));
                args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
                args.u32(total_blocks);
                args.u32(d_contig ? 1u : 0u);
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                args.u32(static_cast<uint32_t>(stype));
                const uint64_t work = d_contig ? static_cast<uint64_t>(total_blocks) * blk : total_blocks;
                return launch_args(runtime, "k_copy_dequant_generic", grid_for(work, 256), 1, 1, 256, 1, 1, args);
            }
            if (!src_q && dst_q) {
                const uint32_t blk = static_cast<uint32_t>(ggml_blck_size(node->type));
                const uint64_t total_blocks_64 = static_cast<uint64_t>(ggml_nelements(node) / blk);
                if (total_blocks_64 > 0xffffffffULL) return false;
                const uint32_t total_blocks = static_cast<uint32_t>(total_blocks_64);
                const bool has_warp_q = (src0->type == GGML_TYPE_F32 && src0->nb[0] == 4u &&
                                         (node->type == GGML_TYPE_Q8_0 || node->type == GGML_TYPE_Q4_0 ||
                                          node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K ||
                                          node->type == GGML_TYPE_Q6_K));
                if (has_warp_q) {
                    const uint32_t qmode =
                          node->type == GGML_TYPE_Q8_0 ? 0u
                        : node->type == GGML_TYPE_Q4_0 ? 1u
                        : node->type == GGML_TYPE_Q4_K ? 2u
                        : node->type == GGML_TYPE_Q5_K ? 3u
                        :                                4u;
                    ArgBuf wargs;
                    wargs.ptr(src0->data); wargs.ptr(node->data);
                    wargs.u32(static_cast<uint32_t>(node->ne[0] / blk));
                    wargs.u32(static_cast<uint32_t>(node->ne[1]));
                    wargs.u32(static_cast<uint32_t>(node->ne[2]));
                    wargs.u32(static_cast<uint32_t>(node->ne[3]));
                    wargs.u32(total_blocks);
                    wargs.u64(src0->nb[1]); wargs.u64(src0->nb[2]); wargs.u64(src0->nb[3]);
                    wargs.u64(node->nb[0]); wargs.u64(node->nb[1]); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                    wargs.u32(qmode);
                    const uint32_t sb_per_wg = (node->type == GGML_TYPE_Q8_0 || node->type == GGML_TYPE_Q4_0) ? 32u
                        : ((node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K) ? 16u : 8u);
                    return launch_args_static(runtime, "k_quant_warp", grid_for(total_blocks, sb_per_wg), 1, 1, 128, 1, 1, wargs);
                }
                const int qtype_id = kv_type_id(node->type);
                if (qtype_id < 0) return false;
                const bool q_k1 = (node->type == GGML_TYPE_Q2_K || node->type == GGML_TYPE_Q3_K ||
                                   node->type == GGML_TYPE_Q4_K);
                const bool q_k2 = (node->type == GGML_TYPE_Q5_K || node->type == GGML_TYPE_Q6_K ||
                                   node->type == GGML_TYPE_IQ4_NL || node->type == GGML_TYPE_IQ4_XS);
                const bool q_single = q_k1 || q_k2;
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(static_cast<uint32_t>(ggml_type_size(src0->type)));
                args.u32(static_cast<uint32_t>(type_code(src0->type)));
                args.u32(static_cast<uint32_t>(node->ne[0] / blk));
                args.u32(static_cast<uint32_t>(node->ne[1]));
                args.u32(static_cast<uint32_t>(node->ne[2]));
                args.u32(static_cast<uint32_t>(node->ne[3]));
                args.u32(total_blocks);
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                args.u32(static_cast<uint32_t>(qtype_id));
                const char* cq_kn = q_k1 ? "k_copy_quant_k1_generic"
                                         : (q_k2 ? "k_copy_quant_k2_generic" : "k_copy_quant_generic");
                return launch_args_static(runtime, cq_kn,
                                          q_single ? total_blocks : grid_for(total_blocks, 32), 1, 1, 32, 1, 1, args);
            }
            if (src0->type == node->type) {
                const bool quant = ggml_is_quantized(src0->type);
                const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
                if (!quant && (es == 4u || es == 2u) && ggml_are_same_shape(src0, node)) {
                    const uintptr_t sa = reinterpret_cast<uintptr_t>(src0->data);
                    const uintptr_t da = reinterpret_cast<uintptr_t>(node->data);
                    const bool ptr_al = ((sa | da) & (es - 1u)) == 0;
                    // Fast 64x64 diagonal-swizzled LDS tiled transpose
                    if (ptr_al && src0->nb[1] == es && node->nb[0] == es &&
                        src0->nb[0] > es && ne0 > 1u && ne1 > 1u &&
                        ((src0->nb[0] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0) {
                        const uint64_t gz = static_cast<uint64_t>(ne2) * ne3;
                        if (gz > 0 && gz <= 0xffffffffULL) {
                            const uint32_t tx_tiles = (ne0 + 63u) / 64u;
                            const uint32_t ty_tiles = (ne1 + 63u) / 64u;
                            const uint64_t tbytes = static_cast<uint64_t>(ne0) * ne1 * gz * es;
                            const bool use_nt = tbytes >= (24ULL << 20);
                            TboLayoutOpArgs o;
                            o.p0 = src0->data; o.dst = node->data;
                            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
                            o.a[4] = tx_tiles; o.a[5] = ty_tiles; o.a[6] = use_nt ? 1u : 0u;
                            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[2]; o.s[2] = src0->nb[3];
                            o.s[3] = node->nb[1]; o.s[4] = node->nb[2]; o.s[5] = node->nb[3];
                            o.opcode = (es == 4u) ? 19u : 20u;
                            return launch_tbo_layout_op(runtime, ty_tiles, tx_tiles, static_cast<uint32_t>(gz), 256, o);
                        }
                    }
                    // Fast coalesced dim0-contiguous copy (f32x4 vectorized when 16B aligned!)
                    if (ptr_al && src0->nb[0] == es && node->nb[0] == es &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0) {
                        const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                        if (rows > 0 && rows <= 0xffffffffULL) {
                            if (es == 4u && (ne0 & 3u) == 0 && aligned16(src0->data) && aligned16(node->data) &&
                                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                                ArgBuf cargs;
                                cargs.ptr(src0->data); cargs.ptr(node->data);
                                cargs.u32(ne0); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                                cargs.u64(src0->nb[1]); cargs.u64(src0->nb[2]); cargs.u64(src0->nb[3]);
                                cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                                return launch_args(runtime, "k_copy_contig0_u32_v4",
                                                   grid_for(ne0 >> 2, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, cargs);
                            }
                            ArgBuf cargs;
                            cargs.ptr(src0->data); cargs.ptr(node->data);
                            cargs.u32(es); cargs.u32(0u);
                            cargs.u32(ne0); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                            cargs.u32(ne0); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                            cargs.u64(src0->nb[0]); cargs.u64(src0->nb[1]); cargs.u64(src0->nb[2]); cargs.u64(src0->nb[3]);
                            cargs.u64(node->nb[0]); cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                            cargs.u32(es == 4u ? 2u : 3u);
                            return launch_args(runtime, "k_copy_generic",
                                               grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, cargs);
                        }
                    }
                }
                const uint32_t blk = quant ? static_cast<uint32_t>(ggml_blck_size(src0->type)) : 1u;
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(es); args.u32(0u);
                args.u32(static_cast<uint32_t>(src0->ne[0] / blk));
                args.u32(static_cast<uint32_t>(src0->ne[1]));
                args.u32(static_cast<uint32_t>(src0->ne[2]));
                args.u32(static_cast<uint32_t>(src0->ne[3]));
                args.u32(static_cast<uint32_t>(node->ne[0] / blk));
                args.u32(static_cast<uint32_t>(node->ne[1]));
                args.u32(static_cast<uint32_t>(node->ne[2]));
                args.u32(static_cast<uint32_t>(node->ne[3]));
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                args.u32(0u);
                const uint64_t units = static_cast<uint64_t>(ggml_nelements(src0)) / blk;
                return launch_args(runtime, "k_copy_generic", grid_for(units, 256), 1, 1, 256, 1, 1, args);
            }
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(node) && total <= 0xffffffffULL && (total & 3u) == 0) {
                const uintptr_t sa = reinterpret_cast<uintptr_t>(src0->data);
                const uintptr_t da = reinterpret_cast<uintptr_t>(node->data);
                int cvt_mode = -1;
                if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16 && (sa & 15u) == 0 && (da & 7u) == 0) cvt_mode = 0;
                else if (src0->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32 && (sa & 7u) == 0 && (da & 15u) == 0) cvt_mode = 1;
                else if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_BF16 && (sa & 15u) == 0 && (da & 7u) == 0) cvt_mode = 2;
                else if (src0->type == GGML_TYPE_BF16 && node->type == GGML_TYPE_F32 && (sa & 7u) == 0 && (da & 15u) == 0) cvt_mode = 3;
                if (cvt_mode >= 0) {
                    ArgBuf cargs;
                    cargs.ptr(src0->data); cargs.ptr(node->data);
                    cargs.u32(static_cast<uint32_t>(cvt_mode)); cargs.u32(0u);
                    cargs.u32(static_cast<uint32_t>(total)); cargs.u32(1u); cargs.u32(1u); cargs.u32(1u);
                    cargs.u32(static_cast<uint32_t>(total)); cargs.u32(1u); cargs.u32(1u); cargs.u32(1u);
                    cargs.u64(0u); cargs.u64(0u); cargs.u64(0u); cargs.u64(0u);
                    cargs.u64(0u); cargs.u64(0u); cargs.u64(0u); cargs.u64(0u);
                    cargs.u32(4u);
                    return launch_args(runtime, "k_copy_generic", grid_for(total / 4u, 256), 1, 1, 256, 1, 1, cargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(static_cast<uint32_t>(src0->ne[0]));
            args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(1u);
            return launch_args(runtime, "k_copy_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const uint32_t opcode = node->op == GGML_OP_ADD ? 0u : node->op == GGML_OP_SUB ? 1u :
                                    node->op == GGML_OP_MUL ? 2u : 3u;
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(src0, src1) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                ggml_is_contiguous(node) && node->op != GGML_OP_DIV) {
                if (total == 0) return true;
                if (total <= 0xffffffffULL && (total & 3u) == 0 &&
                    registry->tuning.elem_mode != KfdTuning::ElemMode::Scalar &&
                    aligned16(src0->data) && aligned16(src1->data) && aligned16(node->data)) {
                    const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                    const bool use_nt = (total * 4ULL) >= (24ULL << 20);
                    const bool elem_dbg = kfd_config().elem_dbg;
                    if (__builtin_expect(elem_dbg, 0)) {
                        static std::atomic<uint32_t> dbg_bn{0u};
                        if (dbg_bn.fetch_add(1u, std::memory_order_relaxed) < 32u) {
                            std::fprintf(stderr, "[elem-bin] op=%u n4=%u gx=%u nt=%u\n",
                                         opcode, n4, grid_for(n4, 1024u), use_nt ? 1u : 0u);
                            std::fflush(stderr);
                        }
                    }
                    ArgBuf eargs;
                    eargs.ptr(src0->data); eargs.ptr(src1->data); eargs.ptr(node->data);
                    eargs.u32(n4); eargs.u32(opcode); eargs.u32(use_nt ? 1u : 0u);
                    return launch_args_static(runtime, "k_bin_f32_v4x4", grid_for(n4, 1024u), 1, 1, 256, 1, 1, eargs);
                }
            }
            uint32_t bmode = 0u;
            uint32_t bgx = grid_for(total, 256);
            uint32_t bgy = 1u;
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && node->nb[0] == 4u) {
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (rows > 0 && rows <= 0xffffffffULL) {
                    const uint32_t bne0 = static_cast<uint32_t>(src1->ne[0]);
                    if (src1->ne[0] == node->ne[0] && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                        src1->nb[0] == 4u && (ne0 & 3u) == 0 &&
                        aligned16(src0->data) && aligned16(src1->data) && aligned16(node->data) &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                        bmode = 1u;
                        bgx = grid_for(static_cast<uint64_t>(ne0 >> 2) * rows, 256);
                    } else if ((ne0 & 3u) == 0 && (bne0 == 1u || ((bne0 & 3u) == 0 && src1->nb[0] == 4u)) &&
                        aligned16(src0->data) && aligned16(node->data) &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0 &&
                        (bne0 == 1u || (aligned16(src1->data) && ((src1->nb[1] | src1->nb[2] | src1->nb[3]) & 15u) == 0))) {
                        bmode = 3u;
                        bgx = grid_for(static_cast<uint64_t>(ne0 >> 2) * rows, 256);
                    } else {
                        bmode = 2u;
                        bgx = grid_for(ne0, 256);
                        bgy = static_cast<uint32_t>(rows);
                    }
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(type_code(src1->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(opcode);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.u32(static_cast<uint32_t>(src1->ne[2])); args.u32(static_cast<uint32_t>(src1->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.f32(0.0f); args.u32(bmode);
            return launch_args(runtime, "k_binary_generic", bgx, bgy, 1, 256, 1, 1, args);
        }
        case GGML_OP_SCALE: {
            const float s = op_f32(node, 0);
            const float b = op_f32(node, 1);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 29u, s, b, 0.0f, 0.0f);
            }
            return launch_unary_contig(runtime, node, 29u, s, b, 0.0f, 0.0f);
        }
        case GGML_OP_FILL: {
            if (total > 0xffffffffULL) return false;
            const float value = op_f32(node, 0);
            const uint32_t n = static_cast<uint32_t>(total);
            if (src0->type == GGML_TYPE_F32) return launch_fill_f32(runtime, node->data, value, n);
            ArgBuf args;
            args.ptr(node->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(30u); args.f32(value); args.f32(0.0f); args.f32(0.0f); args.f32(0.0f);
            args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
            args.u64(0u); args.u64(0u); args.u64(0u); args.u64(0u);
            args.u64(0u); args.u64(0u); args.u64(0u); args.u64(0u);
            args.u32(1u);
            return launch_args(runtime, "k_unary_generic", grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CLAMP: {
            const float minv = op_f32(node, 0);
            const float maxv = op_f32(node, 1);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 27u, minv, maxv, 0.0f, 0.0f);
            }
            return launch_unary_contig(runtime, node, 27u, minv, maxv, 0.0f, 0.0f);
        }
        case GGML_OP_LEAKY_RELU: {
            const float slope = op_f32(node, 0);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 28u, slope, 0.0f, 0.0f, 0.0f);
            }
            return launch_unary_contig(runtime, node, 28u, slope, 0.0f, 0.0f, 0.0f);
        }
        case GGML_OP_UNARY: {
            const int32_t uop = op_i32(node, 0);
            const uint32_t code = unary_generic_code(uop);
            if (code == 0xffffffffu) return false;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (uop == GGML_UNARY_OP_XIELU) {
                p0 = op_f32(node, 1); p1 = op_f32(node, 2);
                p2 = op_f32(node, 3); p3 = op_f32(node, 4);
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, code, p0, p1, p2, p3);
            }
            return launch_unary_contig(runtime, node, code, p0, p1, p2, p3);
        }
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS: {
            const uint32_t code = node->op == GGML_OP_SQR ? 22u : node->op == GGML_OP_SQRT ? 23u :
                                  node->op == GGML_OP_LOG ? 24u : node->op == GGML_OP_SIN ? 25u : 26u;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, code, 0.0f, 0.0f, 0.0f, 0.0f);
            }
            return launch_unary_contig(runtime, node, code, 0.0f, 0.0f, 0.0f, 0.0f);
        }
        case GGML_OP_GLU: {
            const int32_t gop = op_i32(node, 0);
            if (gop < 0 || gop >= GGML_GLU_OP_COUNT) return false;
            const uint32_t glu_op = static_cast<uint32_t>(gop);
            const uint32_t nc = static_cast<uint32_t>(node->ne[0]);
            const uint64_t rows64_glu = static_cast<uint64_t>(node->ne[1]) * static_cast<uint64_t>(node->ne[2]);
            if (rows64_glu > 0xffffffffULL || (rows64_glu * static_cast<uint64_t>(node->ne[3])) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(rows64_glu * static_cast<uint64_t>(node->ne[3]));
            const uint32_t swapped = static_cast<uint32_t>(op_i32(node, 1));
            const uint32_t split = src1 ? 1u : 0u;
            const float alpha = op_f32(node, 2);
            const float limit = op_f32(node, 3);
            if (nc == 0u || rows == 0u) return true;
            if (src0->type == GGML_TYPE_F32 && (nc & 3u) == 0 &&
                aligned16(src0->data) && aligned16(src1 ? src1->data : src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0 &&
                (!src1 || ((src1->nb[1] | src1->nb[2] | src1->nb[3]) & 15u) == 0)) {
                const uint32_t n4 = nc >> 2;
                const uint64_t row_bytes = static_cast<uint64_t>(nc) * 4u;
                const uint64_t total4 = static_cast<uint64_t>(n4) * rows;
                const bool use_nt = (total4 * 16ULL) >= (24ULL << 20);
                const bool is_flat = (split && src1 &&
                    ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(node) &&
                    src0->nb[1] == row_bytes && src1->nb[1] == row_bytes && node->nb[1] == row_bytes);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2);
                ArgBuf fa;
                fa.ptr(src0->data); fa.ptr(src1 ? src1->data : src0->data); fa.ptr(node->data);
                fa.u64(is_flat ? total4 : static_cast<uint64_t>(n4));
                fa.u32(glu_op); fa.u32(swapped); fa.u32(split);
                fa.f32(alpha); fa.f32(limit);
                fa.u32(ne1); fa.u32(ne2); fa.u32(ne3);
                fa.u32(fd_ne1.mul); fa.u32(fd_ne1.sh); fa.u32(fd_ne2.mul); fa.u32(fd_ne2.sh);
                fa.u64(src0->nb[1]); fa.u64(src0->nb[2]); fa.u64(src0->nb[3]);
                fa.u64(src1 ? src1->nb[1] : src0->nb[1]);
                fa.u64(src1 ? src1->nb[2] : src0->nb[2]);
                fa.u64(src1 ? src1->nb[3] : src0->nb[3]);
                fa.u64(node->nb[1]); fa.u64(node->nb[2]); fa.u64(node->nb[3]);
                fa.u32(is_flat ? 0u : 1u);
                fa.u32(use_nt ? 1u : 0u);
                return launch_args_static(runtime, "k_glu_f32_v4_flat",
                                          is_flat ? grid_for(total4, 512u) : grid_for(n4, 256u),
                                          is_flat ? 1u : rows, 1, 256, 1, 1, fa);
            }
            ArgBuf args;
            args.ptr(src0->data);
            args.ptr(src1 ? src1->data : src0->data);
            args.ptr(node->data);
            args.u32(glu_op); args.u32(nc); args.u32(swapped); args.u32(split);
            args.f32(alpha); args.f32(limit);
            args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1 ? src1->nb[1] : src0->nb[1]);
            args.u64(src1 ? src1->nb[2] : src0->nb[2]);
            args.u64(src1 ? src1->nb[3] : src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            return launch_args(runtime, "k_glu_any", grid_for(nc, 256), rows, 1, 256, 1, 1, args);
        }
        case GGML_OP_GET_ROWS: {
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t ne10 = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t ne11 = static_cast<uint32_t>(src1->ne[1]);
            const uint64_t nr64_gr = static_cast<uint64_t>(src1->ne[0]) * static_cast<uint64_t>(src1->ne[1]);
            if (nr64_gr > 0xffffffffULL || (nr64_gr * static_cast<uint64_t>(src1->ne[2])) > 0xffffffffULL) return false;
            const uint32_t nr_total = static_cast<uint32_t>(nr64_gr * static_cast<uint64_t>(src1->ne[2]));
            if (nc == 0 || nr_total == 0) return true;
            const bool f32_v4 = (src0->type == GGML_TYPE_F32 && (nc & 3u) == 0 &&
                                 aligned16(src0->data) && aligned16(node->data) &&
                                 ((src0->nb[1] | src0->nb[2] | src0->nb[3] |
                                   node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0);
            const bool f16_bf16_v8 = (!f32_v4 &&
                                      (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                                      node->type == GGML_TYPE_F32 &&
                                      src0->nb[0] == 2u && node->nb[0] == 4u &&
                                      (nc & 7u) == 0 &&
                                      aligned16(src0->data) && aligned16(node->data) &&
                                      ((src0->nb[1] | src0->nb[2] | src0->nb[3] |
                                        node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0);
            const bool is_i32 = (src0->type == GGML_TYPE_I32);
            const char* kname = f32_v4 ? "k_get_rows_f32_v4" : "k_get_rows_generic";
            const bool v8_w32 = f16_bf16_v8 && nc <= 256u;
            const uint32_t col_tiles = f32_v4 ? (((nc >> 2) + 255u) / 256u)
                                              : (v8_w32 ? 0u
                                                        : (f16_bf16_v8 ? (((nc >> 3) + 255u) / 256u)
                                                                       : ((nc + 255u) / 256u)));
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(nc); args.u32(nr_total); args.u32(ne10); args.u32(ne11); args.u32(col_tiles);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            if (!f32_v4) {
                uint32_t at_u = 0xffffffffu;
                if (!is_i32) {
                    const int at = kv_type_id(src0->type);
                    if (at < 0) return false;
                    at_u = static_cast<uint32_t>(at) | (f16_bf16_v8 ? 0x40000000u : 0u);
                }
                args.u32(at_u);
            }
            const uint64_t total_wgs = v8_w32 ? static_cast<uint64_t>(grid_for(nr_total, 8u))
                                              : (static_cast<uint64_t>(nr_total) * col_tiles);
            if (total_wgs > 0xffffffffULL) return false;
            return launch_args(runtime, kname, static_cast<uint32_t>(total_wgs), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SET_ROWS: {
            if (__builtin_expect(kfd_tree_state().active, 0) && registry) {
                if (!registry->record_tree_conv_slots(node, kfd_tree_state().B)) {
                    kfd_tree_record_kv(registry, node, kfd_tree_state().B);
                }
            }
            const ggml_tensor* c = src1;
            const ggml_tensor* a = node->src[2];
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint64_t nr64_sr = static_cast<uint64_t>(src0->ne[1]) * static_cast<uint64_t>(src0->ne[2]);
            if (nr64_sr > 0xffffffffULL || (nr64_sr * static_cast<uint64_t>(src0->ne[3])) > 0xffffffffULL) return false;
            const uint32_t nr_total = static_cast<uint32_t>(nr64_sr * static_cast<uint64_t>(src0->ne[3]));
            const bool aq = ggml_is_quantized(a->type);
            int tc = aq ? kv_type_id(a->type) : type_code(a->type);
            if (tc < 0) tc = 0;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(a->data); args.ptr(c->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(tc));
            args.u32(c->type == GGML_TYPE_I64 ? 1u : 0u);
            args.u32(nc); args.u32(nr_total);
            args.u32(static_cast<uint32_t>(src0->ne[1])); args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(c->ne[1])); args.u32(static_cast<uint32_t>(c->ne[2]));
            args.u64(c->nb[0]); args.u64(c->nb[1]); args.u64(c->nb[2]);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(a->nb[1]); args.u64(a->nb[2]); args.u64(a->nb[3]);
            if (!aq && src0->type == GGML_TYPE_F32) {
                if (a->type == GGML_TYPE_F16) {
                    args.u32(1u);
                    return launch_args_static(runtime, "k_set_rows_generic", nr_total, 1, 1, 128, 1, 1, args);
                }
                if (a->type == GGML_TYPE_F32) {
                    args.u32(2u);
                    return launch_args_static(runtime, "k_set_rows_generic", nr_total, 1, 1, 128, 1, 1, args);
                }
                if (a->type == GGML_TYPE_BF16) {
                    args.u32(3u);
                    return launch_args_static(runtime, "k_set_rows_generic", nr_total, 1, 1, 128, 1, 1, args);
                }
            }
            if (aq && src0->type == GGML_TYPE_F32 && (nc & 31u) == 0 &&
                (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q4_1 ||
                 a->type == GGML_TYPE_Q5_0 || a->type == GGML_TYPE_Q5_1 || a->type == GGML_TYPE_IQ4_NL)) {
                const uint64_t total_blocks = static_cast<uint64_t>(nr_total) * (nc >> 5);
                if (total_blocks > 0 && total_blocks <= 0xffffffffULL) {
                    const uint32_t wmode =
                          a->type == GGML_TYPE_Q8_0 ? 4u
                        : a->type == GGML_TYPE_Q4_0 ? 5u
                        : a->type == GGML_TYPE_Q4_1 ? 6u
                        : a->type == GGML_TYPE_Q5_0 ? 7u
                        : a->type == GGML_TYPE_Q5_1 ? 8u : 9u;
                    args.u32(wmode);
                    const uint32_t gx_sr = (nr_total <= 32u) ? grid_for(total_blocks, 4) : nr_total;
                    return launch_args_static(runtime, "k_set_rows_generic", gx_sr, 1, 1, 128, 1, 1, args);
                }
            }
            if (aq) {
                const bool q_k1 = (a->type == GGML_TYPE_Q2_K || a->type == GGML_TYPE_Q3_K ||
                                   a->type == GGML_TYPE_Q4_K);
                const bool q_k2 = (a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
                                   a->type == GGML_TYPE_IQ4_NL || a->type == GGML_TYPE_IQ4_XS);
                const char* sr_kn = q_k1 ? "k_set_rows_quant_k1_generic"
                                         : (q_k2 ? "k_set_rows_quant_k2_generic" : "k_set_rows_quant_generic");
                return launch_args_static(runtime, sr_kn, nr_total, 1, 1, 32, 1, 1, args);
            }
            args.u32(0u);
            return launch_args_static(runtime, "k_set_rows_generic", nr_total, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_MUL_MAT: return dispatch_mul_mat_op(runtime, registry, node, src0_readonly, dual_pack_b, mm_dst);
        case GGML_OP_MUL_MAT_ID: return dispatch_mul_mat_id_op(runtime, registry, node, skip_moe_zero_neg);
        case GGML_OP_SOFT_MAX: {
            const ggml_tensor* mask = src1;
            const ggml_tensor* sinks = node->src[2];
            const uint32_t mask_type = mask ? (mask->type == GGML_TYPE_F16 ? 1u : 2u) : 0u;
            const uint64_t nr64_sm = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (nr64_sm > 0xffffffffULL || (nr64_sm * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t n_rows = static_cast<uint32_t>(nr64_sm * static_cast<uint64_t>(ne3));
            ArgBuf args;
            args.ptr(src0->data); args.ptr(mask ? mask->data : nullptr);
            args.ptr(sinks ? sinks->data : nullptr); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(mask_type);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
            args.u32(n_head_log2_of(ne2));
            args.f32(op_f32(node, 0)); args.f32(op_f32(node, 1));
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(mask ? mask->nb[1] : 0u); args.u64(mask ? mask->nb[2] : 0u); args.u64(mask ? mask->nb[3] : 0u);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            if (ne0 >= 256u) {
                args.u32(1u);
                return launch_args(runtime, "k_softmax", n_rows, 1, 1, 256, 1, 1, args);
            }
            if (ne0 > 0u && ne0 <= 128u && n_rows > 0u &&
                src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && node->nb[0] == 4u &&
                (!sinks || sinks->nb[0] == 4u)) {
                const uint32_t mne2 = mask ? static_cast<uint32_t>(mask->ne[2]) : 1u;
                const uint32_t mne3 = mask ? static_cast<uint32_t>(mask->ne[3]) : 1u;
                const KfdFastDiv32 fd_ne1  = kfd_make_fast_div32(ne1);
                const KfdFastDiv32 fd_ne2  = kfd_make_fast_div32(ne2);
                const KfdFastDiv32 fd_mne2 = kfd_make_fast_div32(mne2);
                const KfdFastDiv32 fd_mne3 = kfd_make_fast_div32(mne3);
                args.u32(fd_ne1.mul);  args.u32(fd_ne1.sh);
                args.u32(fd_ne2.mul);  args.u32(fd_ne2.sh);
                args.u32(fd_mne2.mul); args.u32(fd_mne2.sh);
                args.u32(fd_mne3.mul); args.u32(fd_mne3.sh);
                if (ne0 <= 4u) {
                    args.u32(0u);
                    return launch_args(runtime, "k_softmax_small_f32", grid_for(n_rows, 8u), 1, 1, 32, 1, 1, args);
                }
                if (ne0 <= 8u) {
                    args.u32(1u);
                    return launch_args(runtime, "k_softmax_small_f32", grid_for(n_rows, 4u), 1, 1, 32, 1, 1, args);
                }
                if (n_rows >= 128u) {
                    args.u32(3u);
                    return launch_args(runtime, "k_softmax_small_f32", grid_for(n_rows, 4u), 1, 1, 128, 1, 1, args);
                }
                args.u32(2u);
                return launch_args(runtime, "k_softmax_small_f32", n_rows, 1, 1, 32, 1, 1, args);
            }
            args.u32(0u);
            return launch_args(runtime, "k_softmax", n_rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const ggml_tensor* pos = src1;
            const ggml_tensor* freq = node->src[2];
            const int n_dims = op_i32(node, 1);
            const int mode = op_i32(node, 2);
            const int n_ctx_orig = op_i32(node, 4);
            const bool truncate = op_i32(node, 3) == 0;
            const float freq_base = op_f32(node, 5);
            const float freq_scale = op_f32(node, 6);
            const float ext_factor = op_f32(node, 7);
            const float attn_factor = op_f32(node, 8);
            const float beta_fast = op_f32(node, 9);
            const float beta_slow = op_f32(node, 10);
            const int n_offs = op_i32(node, 15);
            const int32_t s0 = op_i32(node, 11), s1 = op_i32(node, 12);
            const int32_t s2 = op_i32(node, 13), s3 = op_i32(node, 14);
            if (n_dims == 0) {
                if (src0->data == node->data &&
                    src0->nb[0] == node->nb[0] && src0->nb[1] == node->nb[1] &&
                    src0->nb[2] == node->nb[2] && src0->nb[3] == node->nb[3]) {
                    return true;
                }
            }
            const float theta_scale = (n_dims > 0) ? std::pow(freq_base, -2.0f / static_cast<float>(n_dims)) : 1.0f;
            auto corr_dim = [&](float n_rot) -> float {
                return static_cast<float>(n_dims) *
                       std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * KFD_PI)) /
                       (2.0f * std::log(freq_base));
            };
            float corr0 = (n_dims > 0) ? corr_dim(beta_fast) : 0.0f;
            float corr1 = (n_dims > 0) ? corr_dim(beta_slow) : 0.0f;
            if (n_dims > 0) {
                if (truncate) {
                    corr0 = std::floor(corr0);
                    corr1 = std::ceil(corr1);
                }
                corr0 = std::max(0.0f, corr0);
                corr1 = std::min(static_cast<float>(n_dims - 1), corr1);
            }
            float mscale = attn_factor;
            if (ext_factor != 0.0f) {
                mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
            }
            const uint64_t r64_rp = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_rp > 0xffffffffULL || (r64_rp * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_rp * static_cast<uint64_t>(ne3));
            if (rows == 0) return true;
            const bool is_vision = (mode == 24);
            const float log2_ts = std::log2(theta_scale);
            const uint32_t wpw = is_vision ? 1u : ((rows <= 64u) ? 1u : 4u);
            uint32_t active_warps = rows;
            if (!is_vision && ne1 >= 2u && rows >= 320u) {
                uint32_t max_g = rows / 160u;
                if (max_g > ne1) max_g = ne1;
                uint32_t h_group = 1u;
                if (max_g >= 16u) h_group = 16u;
                else if (max_g >= 8u) h_group = 8u;
                else if (max_g >= 4u) h_group = 4u;
                else if (max_g >= 2u) h_group = 2u;
                if (h_group > 1u) {
                    const uint32_t h_chunks = (ne1 + h_group - 1u) / h_group;
                    active_warps = h_chunks * ne2 * ne3;
                }
            }
            const uint32_t rope_dtype = (src0->type == GGML_TYPE_F32) ? 0u
                                      : (src0->type == GGML_TYPE_F16 ? 1u : 2u);
            const void* pos_ptr = pos ? pos->data : nullptr;
            if (__builtin_expect(kfd_tree_state().active, 0) && registry &&
                node->op == GGML_OP_ROPE && pos && ne2 == kfd_tree_state().B && ne3 == 1u) {
                pos_ptr = kfd_tree_rope_pos_ptr(registry, pos, kfd_tree_state().B);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.ptr(pos_ptr);
            args.ptr(freq ? freq->data : nullptr);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(n_dims)); args.u32(static_cast<uint32_t>(mode));
            args.u32(static_cast<uint32_t>(n_offs));
            args.u32(static_cast<uint32_t>(s0)); args.u32(static_cast<uint32_t>(s1));
            args.u32(static_cast<uint32_t>(s2)); args.u32(static_cast<uint32_t>(s3));
            args.f32(log2_ts); args.f32(freq_scale); args.f32(ext_factor);
            args.f32(mscale); args.f32(corr0); args.f32(corr1);
            args.f32(node->op == GGML_OP_ROPE_BACK ? -1.0f : 1.0f);
            args.u32(wpw);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(rope_dtype);
            args.u32(is_vision ? 1u : 0u);
            return launch_args(runtime, "k_rope_generic", is_vision ? rows : grid_for(active_warps, wpw), 1, 1, wpw * 32u, 1, 1, args);
        }
        case GGML_OP_FLASH_ATTN_BACK: return dispatch_fa_back_op(runtime, registry, node);
        case GGML_OP_FLASH_ATTN_EXT: return dispatch_fa_ext_op(runtime, registry, node, fa_gate, fa_sparse);
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const uint64_t r64_nm = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_nm > 0xffffffffULL || (r64_nm * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_nm * static_cast<uint64_t>(ne3));
            uint32_t nmode = 0u;
            uint32_t ngx = rows;
            uint32_t nbx = 32u;
            if (node->op == GGML_OP_RMS_NORM && src0->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && node->nb[0] == 4u && (ne0 & 3u) == 0 &&
                aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                nbx = 256u;
                if (ne0 <= 1024u) {
                    nmode = 2u;
                    ngx = grid_for(rows, 8);
                } else {
                    nmode = 3u;
                }
            } else if (node->op == GGML_OP_RMS_NORM && src0->type == GGML_TYPE_BF16 &&
                       src0->nb[0] == 2u && node->nb[0] == 2u && ne0 >= 512u) {
                nmode = 4u; nbx = 256u;
            } else if (node->op == GGML_OP_NORM && src0->nb[0] == 4u && node->nb[0] == 4u && ne0 >= 512u) {
                nmode = 6u; nbx = 256u;
            } else if (node->op == GGML_OP_RMS_NORM) {
                nmode = (src0->type == GGML_TYPE_BF16) ? 1u : 0u;
            } else {
                nmode = 5u;
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.f32(op_f32(node, 0));
            args.u32(nmode);
            return launch_args(runtime, "k_norm_generic", ngx, 1, 1, nbx, 1, 1, args);
        }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            const uint64_t r64_mn = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_mn > 0xffffffffULL || (r64_mn * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_mn * static_cast<uint64_t>(ne3));
            const uint32_t s_ne0 = static_cast<uint32_t>(src0->ne[0]);
            const bool use256 = (s_ne0 >= 256u);
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = s_ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.u[4] = (node->op == GGML_OP_MEAN) ? 1u : 0u;
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = node->nb[1]; m.s[4] = node->nb[2]; m.s[5] = node->nb[3];
            m.opcode = use256 ? 1u : 0u;
            return launch_tbo_math_op(runtime, rows, use256 ? 256u : 32u, m);
        }
        case GGML_OP_ARGMAX: {
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = static_cast<uint32_t>(src0->ne[0]);
            m.u[1] = static_cast<uint32_t>(src0->ne[1]);
            m.s[0] = src0->nb[1]; m.s[1] = node->nb[0];
            m.opcode = 2u;
            return launch_tbo_math_op(runtime, static_cast<uint32_t>(src0->ne[1]), 256, m);
        }
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_SET:
        case GGML_OP_SUM:
        case GGML_OP_CUMSUM:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
            return dispatch_top_k_op(runtime, registry, node);
        case GGML_OP_RMS_NORM_BACK: {
            const uint64_t r64_rb = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_rb > 0xffffffffULL || (r64_rb * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_rb * static_cast<uint64_t>(ne3));
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = src1->nb[1]; m.s[4] = src1->nb[2]; m.s[5] = src1->nb[3];
            m.s[6] = node->nb[1]; m.s[7] = node->nb[2]; m.s[8] = node->nb[3];
            m.f0 = op_f32(node, 0);
            m.opcode = 8u;
            return launch_tbo_math_op(runtime, rows, 32, m);
        }
        case GGML_OP_GROUP_NORM: {
            const uint32_t n_groups = static_cast<uint32_t>(op_i32(node, 0));
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3; m.u[4] = n_groups;
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = node->nb[1]; m.s[4] = node->nb[2]; m.s[5] = node->nb[3];
            m.f0 = op_f32(node, 1);
            m.opcode = 9u;
            const uint64_t gn_gx = static_cast<uint64_t>(n_groups) * static_cast<uint64_t>(ne3);
            if (gn_gx > 0xffffffffULL) return false;
            return launch_tbo_math_op(runtime, static_cast<uint32_t>(gn_gx), 256, m);
        }
        case GGML_OP_L2_NORM: {
            const uint64_t r64_l2 = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_l2 > 0xffffffffULL || (r64_l2 * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_l2 * static_cast<uint64_t>(ne3));
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.f0 = op_f32(node, 0);
            if (src0->nb[0] == 4u && node->nb[0] == 4u && ne0 >= 256u && (ne0 & 3u) == 0 &&
                aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
                m.s[3] = node->nb[1]; m.s[4] = node->nb[2]; m.s[5] = node->nb[3];
                m.opcode = 10u;
                return launch_tbo_math_op(runtime, rows, 256, m);
            }
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.s[4] = node->nb[0]; m.s[5] = node->nb[1]; m.s[6] = node->nb[2]; m.s[7] = node->nb[3];
            m.opcode = 11u;
            return launch_tbo_math_op(runtime, rows, 32, m);
        }
        case GGML_OP_OUT_PROD: {
            const uint32_t m = static_cast<uint32_t>(ne0);
            const uint32_t n = static_cast<uint32_t>(node->ne[1]);
            const uint32_t k = static_cast<uint32_t>(src0->ne[1]);
            const uint64_t ototal = static_cast<uint64_t>(m) * n * ne2 * ne3;
            const int atype = kv_type_id(src0->type);
            if (atype < 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0) return false;
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.p1 = src1->data; o.dst = node->data;
            o.a[0] = m; o.a[1] = n; o.a[2] = k; o.a[3] = ne2; o.a[4] = ne3;
            o.a[5] = static_cast<uint32_t>(ne2 / src0->ne[2]);
            o.a[6] = static_cast<uint32_t>(ne3 / src0->ne[3]);
            o.a[7] = static_cast<uint32_t>(type_code(src1->type));
            o.a[8] = static_cast<uint32_t>(atype);
            o.s[0] = src0->nb[1]; o.s[1] = src0->nb[2]; o.s[2] = src0->nb[3];
            o.s[3] = src1->nb[0]; o.s[4] = src1->nb[1]; o.s[5] = src1->nb[2]; o.s[6] = src1->nb[3];
            o.s[7] = node->nb[0]; o.s[8] = node->nb[1]; o.s[9] = node->nb[2]; o.s[10] = node->nb[3];
            o.opcode = 3u;
            return launch_tbo_layout_op(runtime, grid_for(ototal, 256), 1, 1, 256, o);
        }
        case GGML_OP_GET_ROWS_BACK: {
            const uint64_t nr64_gb = static_cast<uint64_t>(src1->ne[0]) * static_cast<uint64_t>(src1->ne[1]);
            if (nr64_gb > 0xffffffffULL) return false;
            const uint32_t nr_total = static_cast<uint32_t>(nr64_gb);
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nm = static_cast<uint32_t>(node->ne[1]);
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = nc; m.u[1] = nm; m.u[2] = nr_total;
            m.u[3] = static_cast<uint32_t>(src1->ne[0]);
            m.u[4] = static_cast<uint32_t>(type_code(src0->type));
            m.s[0] = src0->nb[1]; m.s[1] = src1->nb[0]; m.s[2] = src1->nb[1];
            m.opcode = 13u;
            return launch_tbo_math_op(runtime, grid_for(static_cast<uint64_t>(nc) * nm, 256), 256, m);
        }
        case GGML_OP_DIAG: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(type_code(src0->type));
            o.s[0] = src0->nb[2]; o.s[1] = src0->nb[3];
            o.s[2] = node->nb[0]; o.s[3] = node->nb[1]; o.s[4] = node->nb[2]; o.s[5] = node->nb[3];
            o.opcode = 2u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_SOFT_MAX_BACK: {
            const uint64_t r64_sb = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_sb > 0xffffffffULL || (r64_sb * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_sb * static_cast<uint64_t>(ne3));
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = src1->nb[1]; m.s[4] = src1->nb[2]; m.s[5] = src1->nb[3];
            m.s[6] = node->nb[1]; m.s[7] = node->nb[2]; m.s[8] = node->nb[3];
            m.f0 = op_f32(node, 0);
            m.opcode = 12u;
            return launch_tbo_math_op(runtime, rows, 32, m);
        }
        case GGML_OP_PAD: {
            if (total == 0) return true;
            const int32_t lp0 = op_i32(node, 0), rp0 = op_i32(node, 1);
            const int32_t lp1 = op_i32(node, 2), rp1 = op_i32(node, 3);
            const int32_t lp2 = op_i32(node, 4), rp2 = op_i32(node, 5);
            const int32_t lp3 = op_i32(node, 6), rp3 = op_i32(node, 7);
            const uint32_t circular = static_cast<uint32_t>(op_i32(node, 8));
            (void) rp0; (void) rp1; (void) rp2; (void) rp3;
            const uint32_t s_ne0 = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t s_ne1 = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t s_ne2 = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t s_ne3 = static_cast<uint32_t>(src0->ne[3]);
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = s_ne0; o.a[5] = s_ne1; o.a[6] = s_ne2; o.a[7] = s_ne3;
            o.a[8] = static_cast<uint32_t>(lp0); o.a[9] = static_cast<uint32_t>(lp1);
            o.a[10] = static_cast<uint32_t>(lp2); o.a[11] = static_cast<uint32_t>(lp3);
            if (circular == 0u && src0->nb[0] == 4u && ggml_is_contiguous(node)) {
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const bool vec4_ok = (lp0 >= 0) && ((lp0 & 3) == 0) && ((s_ne0 & 3u) == 0u) && ((ne0 & 3u) == 0u) &&
                    aligned16(src0->data) && aligned16(node->data) &&
                    ((src0->nb[1] | src0->nb[2] | src0->nb[3]) & 15u) == 0u;
                const bool use_nt = (total * 4ULL) >= (24ULL << 20);
                o.s[0] = src0->nb[1]; o.s[1] = src0->nb[2]; o.s[2] = src0->nb[3];
                if (vec4_ok && (ne0 >> 2) >= 64u && rows <= 0xffffffffULL) {
                    o.s[3] = use_nt ? 1u : 0u;
                    o.opcode = 6u;
                    return launch_tbo_layout_op(runtime, grid_for(ne0 >> 2, 1024u), static_cast<uint32_t>(rows), 1, 256, o, true);
                }
                if (vec4_ok && (total >> 2) <= 0xffffffffULL) {
                    const uint32_t total4 = static_cast<uint32_t>(total >> 2);
                    o.s[3] = total4; o.s[4] = use_nt ? 1u : 0u;
                    o.opcode = 7u;
                    return launch_tbo_layout_op(runtime, grid_for(total4, 1024u), 1, 1, 256, o, true);
                }
                if (total <= 0xffffffffULL) {
                    o.s[3] = static_cast<uint32_t>(total); o.s[4] = 0u;
                    o.opcode = 8u;
                    return launch_tbo_layout_op(runtime, grid_for(total, 1024u), 1, 1, 256, o);
                }
            }
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.s[4] = circular;
            o.opcode = 4u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_PAD_REFLECT_1D: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(src0->ne[0]);
            o.a[5] = static_cast<uint32_t>(op_i32(node, 0));
            o.a[6] = static_cast<uint32_t>(op_i32(node, 1));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.opcode = 5u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_ROLL: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(op_i32(node, 0)); o.a[5] = static_cast<uint32_t>(op_i32(node, 1));
            o.a[6] = static_cast<uint32_t>(op_i32(node, 2)); o.a[7] = static_cast<uint32_t>(op_i32(node, 3));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.opcode = 9u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_ARANGE: {
            TboLayoutOpArgs o;
            o.dst = node->data; o.f0 = op_f32(node, 0); o.f1 = op_f32(node, 2);
            o.a[0] = static_cast<uint32_t>(total);
            o.opcode = 10u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_TIMESTEP_EMBEDDING: {
            const uint32_t dim = static_cast<uint32_t>(op_i32(node, 0));
            const uint32_t max_period = static_cast<uint32_t>(op_i32(node, 1));
            const uint64_t ts_total = static_cast<uint64_t>(src0->ne[0]) * dim;
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = static_cast<uint32_t>(src0->ne[0]); o.a[1] = dim; o.a[2] = max_period;
            o.opcode = 11u;
            return launch_tbo_layout_op(runtime, grid_for(ts_total, 256), 1, 1, 256, o);
        }
        case GGML_OP_TRI: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(type_code(src0->type));
            o.a[5] = static_cast<uint32_t>(op_i32(node, 0));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.s[4] = node->nb[0]; o.s[5] = node->nb[1]; o.s[6] = node->nb[2]; o.s[7] = node->nb[3];
            o.opcode = 12u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_SOLVE_TRI: {
            const uint32_t n = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t k = static_cast<uint32_t>(src1->ne[0]);
            const uint64_t stotal = static_cast<uint64_t>(k) * src0->ne[2] * src0->ne[3];
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.p1 = src1->data; o.dst = node->data;
            o.a[0] = n; o.a[1] = k;
            o.a[2] = static_cast<uint32_t>(src0->ne[2]); o.a[3] = static_cast<uint32_t>(src0->ne[3]);
            o.s[0] = src0->nb[2]; o.s[1] = src0->nb[3];
            o.s[2] = src1->nb[2]; o.s[3] = src1->nb[3];
            o.s[4] = node->nb[2]; o.s[5] = node->nb[3];
            o.opcode = 13u;
            return launch_tbo_layout_op(runtime, grid_for(stotal, 256), 1, 1, 256, o);
        }
        case GGML_OP_WIN_PART: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(src0->ne[1]); o.a[5] = static_cast<uint32_t>(src0->ne[2]);
            o.a[6] = static_cast<uint32_t>(op_i32(node, 0)); o.a[7] = static_cast<uint32_t>(op_i32(node, 1));
            o.a[8] = static_cast<uint32_t>(op_i32(node, 2));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.opcode = 14u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_WIN_UNPART: {
            const uint64_t utotal = static_cast<uint64_t>(ne0) * ne1 * ne2;
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2;
            o.a[3] = static_cast<uint32_t>(op_i32(node, 0));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.opcode = 15u;
            return launch_tbo_layout_op(runtime, grid_for(utotal, 256), 1, 1, 256, o);
        }
        case GGML_OP_GET_REL_POS: {
            const uint64_t rtotal = static_cast<uint64_t>(src0->ne[0]) * ne1 * ne2;
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = static_cast<uint32_t>(src0->ne[0]); o.a[1] = ne1; o.a[2] = ne2;
            o.opcode = 16u;
            return launch_tbo_layout_op(runtime, grid_for(rtotal, 256), 1, 1, 256, o);
        }
        case GGML_OP_ADD_REL_POS: {
            const ggml_tensor* pw = src1;
            const ggml_tensor* ph = node->src[2];
            const uint32_t ne10 = static_cast<uint32_t>(pw->ne[0]);
            const uint32_t nblocks = static_cast<uint32_t>(pw->ne[1] * pw->ne[2] * pw->ne[3]);
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.p1 = pw->data; o.p2 = ph->data; o.dst = node->data;
            o.a[0] = ne10; o.a[1] = nblocks;
            o.opcode = 17u;
            return launch_tbo_layout_op(runtime, grid_for(static_cast<uint64_t>(nblocks) * ne10 * ne10, 256), 1, 1, 256, o);
        }
        case GGML_OP_UPSCALE: {
            TboLayoutOpArgs o;
            o.p0 = src0->data; o.dst = node->data;
            o.a[0] = ne0; o.a[1] = ne1; o.a[2] = ne2; o.a[3] = ne3;
            o.a[4] = static_cast<uint32_t>(src0->ne[0]); o.a[5] = static_cast<uint32_t>(src0->ne[1]);
            o.a[6] = static_cast<uint32_t>(src0->ne[2]); o.a[7] = static_cast<uint32_t>(src0->ne[3]);
            o.a[8] = static_cast<uint32_t>(op_i32(node, 0));
            o.s[0] = src0->nb[0]; o.s[1] = src0->nb[1]; o.s[2] = src0->nb[2]; o.s[3] = src0->nb[3];
            o.opcode = 18u;
            return launch_tbo_layout_op(runtime, grid_for(total, 256), 1, 1, 256, o);
        }
        case GGML_OP_SLEEP: {
            return true;
        }
        case GGML_OP_CONV_TRANSPOSE_1D: {
            const uint32_t L = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t cout = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t lout = static_cast<uint32_t>(ne0);
            const int32_t s0 = op_i32(node, 0);
            if (s0 > 0 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                cin >= 16u && cout >= 16u && lout > 0u) {
                const uint32_t s0u = static_cast<uint32_t>(s0);
                const uint32_t t_max = (lout + s0u - 1u) / s0u;
                ConvTransposeOpArgs ct;
                ct.p0 = src0->data; ct.p1 = src1->data; ct.dst = node->data;
                ct.mode = 1u; ct.ktype = (src0->type == GGML_TYPE_F16 ? 1u : 0u);
                ct.d[0] = L; ct.d[1] = K; ct.d[2] = cin; ct.d[3] = cout; ct.d[4] = lout;
                ct.s0 = static_cast<int32_t>(s0u);
                ct.a_nb[0] = src0->nb[0]; ct.a_nb[1] = src0->nb[1]; ct.a_nb[2] = src0->nb[2];
                ct.b_nb[0] = src1->nb[0]; ct.b_nb[1] = src1->nb[1]; ct.d_nb[1] = node->nb[1];
                return launch_conv_transpose_op(runtime, grid_for(t_max, 32), grid_for(cout, 32), s0u, 256, ct);
            }
            ConvTransposeOpArgs ct;
            ct.p0 = src0->data; ct.p1 = src1->data; ct.dst = node->data;
            ct.mode = 0u; ct.ktype = static_cast<uint32_t>(type_code(src0->type));
            ct.d[0] = L; ct.d[1] = K; ct.d[2] = cin; ct.d[3] = cout; ct.d[4] = lout;
            ct.s0 = op_i32(node, 0);
            ct.a_nb[0] = src0->nb[0]; ct.a_nb[1] = src0->nb[1]; ct.a_nb[2] = src0->nb[2];
            ct.b_nb[0] = src1->nb[0]; ct.b_nb[1] = src1->nb[1]; ct.d_nb[1] = node->nb[1];
            return launch_conv_transpose_op(runtime, grid_for(static_cast<uint64_t>(lout) * cout, 256), 1, 1, 256, ct);
        }
        case GGML_OP_CONV_TRANSPOSE_2D: {
            const bool no_wmma_ct2 = kfd_config().no_wmma;
            const uint32_t ow = ne0, oh = ne1;
            const uint32_t cout = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t nbatch = ne3;
            const uint32_t sw = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t sh = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[3]);
            const uint32_t kw = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t kh = static_cast<uint32_t>(src0->ne[1]);
            const int32_t stride_i = op_i32(node, 0);
            const uint64_t m_ct64 = static_cast<uint64_t>(ow) * static_cast<uint64_t>(oh);
            const uint64_t k_ct64 = static_cast<uint64_t>(cin) * static_cast<uint64_t>(kh);
            if (m_ct64 > 0xffffffffULL || k_ct64 > 0xffffffffULL || (k_ct64 * static_cast<uint64_t>(kw)) > 0xffffffffULL) return false;
            const uint32_t M_ct = static_cast<uint32_t>(m_ct64);
            const uint32_t K_ct = static_cast<uint32_t>(k_ct64 * static_cast<uint64_t>(kw));
            if (!no_wmma_ct2 && stride_i > 1 && kw == static_cast<uint32_t>(stride_i) && kh == static_cast<uint32_t>(stride_i) &&
                ow == sw * kw && oh == sh * kh &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                const uint32_t s_u = kw;
                const uint64_t nd64 = static_cast<uint64_t>(cout) * static_cast<uint64_t>(s_u);
                if (nd64 > 0xffffffffULL || (nd64 * static_cast<uint64_t>(s_u)) > 0xffffffffULL) return false;
                const uint32_t n_dir = static_cast<uint32_t>(nd64 * static_cast<uint64_t>(s_u));
                const uint32_t m_dir = sw * sh;
                const uint32_t k_pad = (cin + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(n_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t b_bytes = (static_cast<uint64_t>(m_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t t_bytes = (static_cast<uint64_t>(m_dir) * n_dir * 4u + 255ULL) & ~255ULL;
                if (a_bytes + b_bytes + t_bytes <= (128ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes + t_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        uint8_t* tmp_c = b_f16 + b_bytes;
                        ConvTransposeOpArgs pa;
                        pa.p0 = src0->data; pa.dst = a_f16; pa.mode = 4u;
                        pa.ktype = (src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.d[0] = s_u; pa.d[1] = cout; pa.d[2] = cin; pa.d[3] = k_stride;
                        for (int ii = 0; ii < 4; ++ii) pa.a_nb[ii] = src0->nb[ii];
                        if (!launch_conv_transpose_op(runtime, grid_for(k_stride, 256), n_dir, 1, 256, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            if (nb > 0u && !runtime.barrier()) return false;
                            ConvTransposeOpArgs pb;
                            pb.p0 = src1->data; pb.dst = b_f16; pb.mode = 5u;
                            pb.d[0] = sw; pb.d[1] = sh; pb.d[2] = cin; pb.d[3] = k_stride; pb.d[4] = nb;
                            for (int ii = 0; ii < 4; ++ii) pb.a_nb[ii] = src1->nb[ii];
                            if (!launch_conv_transpose_op(runtime, grid_for(static_cast<uint64_t>(m_dir) * k_stride, 256), 1, 1, 256, pb)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (m_dir >= 256u && n_dir >= 128u && cin >= 128u);
                            const uint32_t bx = use256 ? 256u : 128u;
                            const uint32_t nt = use256 ? ((m_dir + 255u) / 256u) : ((m_dir + 63u) / 64u);
                            const uint32_t mt = use256 ? ((n_dir + 127u) / 128u) : ((n_dir + 63u) / 64u);
                            const char* wname = use256 ? "k_wmma_128x256_dbA64_fp16" : "k_wmma_64_fp16";
                            ArgBuf wa;
                            wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(tmp_c);
                            wa.u32(n_dir); wa.u32(m_dir); wa.u32(cin);
                            wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                            wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                            wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                            wa.u64(4u); wa.u64(static_cast<uint64_t>(n_dir) * 4u); wa.u64(0u); wa.u64(0u);
                            if (use256) wa.ptr(nullptr);
                            wa.u32(0u);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                            if (!runtime.barrier()) return false;
                            uint8_t* dst_nb = static_cast<uint8_t*>(node->data) + static_cast<uint64_t>(nb) * node->nb[3];
                            ConvTransposeOpArgs sa;
                            sa.p0 = tmp_c; sa.dst = dst_nb; sa.mode = 6u;
                            sa.d[0] = sw; sa.d[1] = sh; sa.d[2] = s_u; sa.d[3] = cout;
                            if (!launch_conv_transpose_op(runtime, grid_for(static_cast<uint64_t>(ow) * oh * cout, 256), 1, 1, 256, sa)) return false;
                        }
                        return true;
                    }
                }
            }
            if (!no_wmma_ct2 && stride_i >= 1 && cin >= 32u && sw * sh >= 64u && cout * kw * kh >= 32u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                const uint32_t s_u = static_cast<uint32_t>(stride_i);
                const uint64_t nd64_2 = static_cast<uint64_t>(cout) * static_cast<uint64_t>(kh);
                if (nd64_2 > 0xffffffffULL || (nd64_2 * static_cast<uint64_t>(kw)) > 0xffffffffULL) return false;
                const uint32_t n_dir = static_cast<uint32_t>(nd64_2 * static_cast<uint64_t>(kw));
                const uint32_t k_pad = (cin + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(n_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t bytes_per_iy = static_cast<uint64_t>(sw) * (d_nb1 + static_cast<uint64_t>(n_dir) * 4u);
                uint32_t iy_budget = bytes_per_iy > 0 ? static_cast<uint32_t>((14ULL << 20) / bytes_per_iy) : 1u;
                const uint32_t halo_iy = (kh + s_u - 1u) / s_u;
                const uint64_t oy_chunk64 = (static_cast<uint64_t>(iy_budget) > static_cast<uint64_t>(halo_iy) + 2ULL)
                    ? (static_cast<uint64_t>(iy_budget - halo_iy) * static_cast<uint64_t>(s_u))
                    : (static_cast<uint64_t>(s_u) * 4ULL);
                uint32_t oy_chunk = static_cast<uint32_t>(std::max<uint64_t>(1ULL, std::min<uint64_t>(oy_chunk64, static_cast<uint64_t>(oh))));
                const uint32_t max_iy_cnt = std::min(sh, (oy_chunk + kh + s_u - 1u) / s_u + 1u);
                const uint64_t b_bytes = (static_cast<uint64_t>(max_iy_cnt) * sw * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t t_bytes = (static_cast<uint64_t>(max_iy_cnt) * sw * n_dir * 4u + 255ULL) & ~255ULL;
                if (a_bytes + b_bytes + t_bytes <= (64ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes + t_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        uint8_t* tmp_c = b_f16 + b_bytes;
                        ConvTransposeOpArgs pa;
                        pa.p0 = src0->data; pa.dst = a_f16; pa.mode = 10u;
                        pa.ktype = (src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.d[0] = kw; pa.d[1] = kh; pa.d[2] = cout; pa.d[3] = cin; pa.d[4] = k_stride;
                        for (int ii = 0; ii < 4; ++ii) pa.a_nb[ii] = src0->nb[ii];
                        if (!launch_conv_transpose_op(runtime, grid_for(k_stride, 256), n_dir, 1, 256, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            uint8_t* dst_nb = static_cast<uint8_t*>(node->data) + static_cast<uint64_t>(nb) * node->nb[3];
                            for (uint32_t oy0 = 0u; oy0 < oh; oy0 += oy_chunk) {
                                const uint32_t oy_c = std::min(oy_chunk, oh - oy0);
                                const uint32_t oy_end = oy0 + oy_c - 1u;
                                const uint32_t iy_min = (oy0 >= kh - 1u) ? ((oy0 - (kh - 1u)) / s_u) : 0u;
                                const uint32_t iy_max = std::min(sh - 1u, oy_end / s_u);
                                if (iy_min > iy_max) continue;
                                const uint32_t iy_c = iy_max - iy_min + 1u;
                                const uint32_t m_dir = iy_c * sw;
                                if (!runtime.barrier()) return false;
                                ConvTransposeOpArgs pb;
                                pb.p0 = src1->data; pb.dst = b_f16; pb.mode = 11u;
                                pb.d[0] = sw; pb.d[1] = sh; pb.d[2] = cin; pb.d[3] = k_stride;
                                pb.d[4] = iy_min; pb.d[5] = iy_c; pb.d[6] = nb;
                                for (int ii = 0; ii < 4; ++ii) pb.a_nb[ii] = src1->nb[ii];
                                if (!launch_conv_transpose_op(runtime, grid_for(k_stride, 64), grid_for(sw, 32), iy_c, 256, pb)) return false;
                                if (!runtime.barrier()) return false;
                                const bool use256 = (m_dir >= 256u && n_dir >= 128u && cin >= 128u &&
                                                     static_cast<uint64_t>((m_dir + 255u) / 256u) * ((n_dir + 127u) / 128u) >= 16u);
                                const uint32_t bx = use256 ? 256u : 128u;
                                const uint32_t nt = use256 ? ((m_dir + 255u) / 256u) : ((m_dir + 63u) / 64u);
                                const uint32_t mt = use256 ? ((n_dir + 127u) / 128u) : ((n_dir + 63u) / 64u);
                                const char* wname = use256 ? "k_wmma_128x256_dbA64_fp16" : "k_wmma_64_fp16";
                                ArgBuf wa;
                                wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(tmp_c);
                                wa.u32(n_dir); wa.u32(m_dir); wa.u32(cin);
                                wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(static_cast<uint64_t>(m_dir) * 4u); wa.u64(4u); wa.u64(0u); wa.u64(0u);
                                if (use256) wa.ptr(nullptr);
                                wa.u32(0u);
                                if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                                if (!runtime.barrier()) return false;
                                ConvTransposeOpArgs ga;
                                ga.p0 = tmp_c; ga.dst = dst_nb; ga.mode = 12u;
                                ga.d[0] = sw; ga.d[1] = sh; ga.d[2] = ow; ga.d[3] = oh;
                                ga.d[4] = kw; ga.d[5] = kh; ga.d[6] = cout;
                                ga.d[7] = oy0; ga.d[8] = oy_c; ga.d[9] = iy_min;
                                ga.s0 = static_cast<int32_t>(s_u); ga.pad0 = static_cast<int32_t>(iy_c);
                                if (!launch_conv_transpose_op(runtime, grid_for(ow, 256), oy_c, cout, 256, ga)) return false;
                            }
                        }
                        return true;
                    }
                }
            }
            if (!no_wmma_ct2 && stride_i > 0 && M_ct >= 64u && cout >= 8u && K_ct >= 32u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node)) {
                const uint32_t k_pad = (K_ct + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(cout) * d_nb1 + 255ULL) & ~255ULL;
                uint32_t m_chunk = static_cast<uint32_t>((16ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 128u) * 128u;
                if (m_chunk < 128u) m_chunk = 128u;
                if (m_chunk > M_ct) m_chunk = M_ct;
                const uint64_t b_bytes = static_cast<uint64_t>(m_chunk) * d_nb1;
                if (a_bytes + b_bytes <= (128ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        ConvTransposeOpArgs pa;
                        pa.p0 = src0->data; pa.dst = a_f16; pa.mode = 7u;
                        pa.ktype = (src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.d[0] = kw; pa.d[1] = kh; pa.d[2] = cout; pa.d[3] = cin; pa.d[4] = k_stride;
                        for (int ii = 0; ii < 4; ++ii) pa.a_nb[ii] = src0->nb[ii];
                        if (!launch_conv_transpose_op(runtime, grid_for(k_stride, 256), cout, 1, 256, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            for (uint32_t m0 = 0u; m0 < M_ct; m0 += m_chunk) {
                                const uint32_t mc = std::min(m_chunk, M_ct - m0);
                                if (nb > 0u || m0 > 0u) { if (!runtime.barrier()) return false; }
                                ConvTransposeOpArgs pb;
                                pb.p0 = src1->data; pb.dst = b_f16; pb.mode = 8u;
                                pb.d[0] = sw; pb.d[1] = sh; pb.d[2] = cin; pb.d[3] = kw; pb.d[4] = kh;
                                pb.d[5] = ow; pb.d[6] = oh; pb.d[7] = k_pad; pb.d[8] = m0; pb.d[9] = mc;
                                pb.s0 = stride_i; pb.pad0 = static_cast<int32_t>(nb);
                                for (int ii = 0; ii < 4; ++ii) pb.a_nb[ii] = src1->nb[ii];
                                pb.d_nb[1] = d_nb1;
                                if (!launch_conv_transpose_op(runtime, grid_for(k_pad, 32), grid_for(mc, 32), 1, 256, pb)) return false;
                                if (!runtime.barrier()) return false;
                                const uint32_t bx = 128u;
                                const uint32_t nt = (mc + 63u) / 64u;
                                const uint32_t mt = (cout + 63u) / 64u;
                                const char* wname = "k_wmma_64_fp16";
                                uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                                   static_cast<uint64_t>(nb) * node->nb[3] +
                                                   static_cast<uint64_t>(m0) * 4u;
                                ArgBuf wa;
                                wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(dst_off);
                                wa.u32(cout); wa.u32(mc); wa.u32(K_ct);
                                wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(node->nb[2]); wa.u64(4u); wa.u64(0u); wa.u64(0u);
                                wa.u32(0u);
                                if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                            }
                        }
                        return true;
                    }
                }
            }
            ConvTransposeOpArgs ct;
            ct.p0 = src0->data; ct.p1 = src1->data; ct.dst = node->data;
            ct.mode = 2u; ct.ktype = static_cast<uint32_t>(type_code(src0->type));
            ct.d[0] = ow; ct.d[1] = oh; ct.d[2] = cout; ct.d[3] = nbatch;
            ct.d[4] = sw; ct.d[5] = sh; ct.d[6] = cin; ct.d[7] = kw; ct.d[8] = kh;
            ct.s0 = op_i32(node, 0);
            for (int ii = 0; ii < 4; ++ii) { ct.a_nb[ii] = src0->nb[ii]; ct.b_nb[ii] = src1->nb[ii]; ct.d_nb[ii] = node->nb[ii]; }
            const uint64_t n = static_cast<uint64_t>(ow) * oh * cout * nbatch;
            return launch_conv_transpose_op(runtime, grid_for(n, 256), 1, 1, 256, ct);
        }
        case GGML_OP_COL2IM_1D: {
            const uint32_t k_oc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t tin = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t tout = static_cast<uint32_t>(ne0);
            const int32_t oc_i = op_i32(node, 1);
            if (oc_i <= 0) return false;
            const uint32_t oc = static_cast<uint32_t>(oc_i);
            const uint32_t K = k_oc / oc;
            ConvTransposeOpArgs ct;
            ct.p0 = src0->data; ct.dst = node->data;
            ct.mode = 3u; ct.ktype = static_cast<uint32_t>(type_code(src0->type));
            ct.d[0] = k_oc; ct.d[1] = tin; ct.d[2] = tout; ct.d[3] = oc; ct.d[4] = K;
            ct.s0 = op_i32(node, 0); ct.pad0 = op_i32(node, 2);
            ct.a_nb[0] = src0->nb[0]; ct.a_nb[1] = src0->nb[1];
            return launch_conv_transpose_op(runtime, grid_for(static_cast<uint64_t>(tout) * oc, 256), 1, 1, 256, ct);
        }
        case GGML_OP_IM2COL: {
            const uint32_t is_2d = op_i32(node, 6) == 1 ? 1u : 0u;
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = is_2d ? static_cast<uint32_t>(src0->ne[1]) : 1u;
            const uint32_t IC = is_2d ? static_cast<uint32_t>(src1->ne[2]) : static_cast<uint32_t>(src1->ne[1]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = is_2d ? static_cast<uint32_t>(src1->ne[1]) : 1u;
            if (is_2d && src1->type == GGML_TYPE_F32 &&
                (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) &&
                node->nb[0] == ggml_type_size(node->type)) {
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (rows > 0 && rows <= 0xffffffffULL) {
                    if (KW == 3u && KH == 3u && op_i32(node, 0) == 1 && op_i32(node, 4) == 1 &&
                        src1->nb[0] == 4u && ne1 >= 8u && IC >= 4u &&
                        static_cast<uint64_t>(ne2) * ne3 <= 0xffffffffULL) {
                        if (IC >= 128u && ne2 >= 1u && ne3 >= 1u) {
                            const uint32_t n_ic = grid_for(IC, 128);
                            const uint32_t n_ow = grid_for(ne1, 32);
                            const bool can_slide = (op_i32(node, 1) == 1 && op_i32(node, 5) == 1);
                            const uint32_t target_wgs = (node->type == GGML_TYPE_F16) ? 160u : 80u;
                            uint32_t oh_step = 1u;
                            if (can_slide) {
                                if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 8) * ne3 >= target_wgs) oh_step = 8u;
                                else if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 4) * ne3 >= target_wgs) oh_step = 4u;
                                else if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 2) * ne3 >= target_wgs) oh_step = 2u;
                            }
                            const uint32_t n_oh_t = grid_for(ne2, oh_step);
                            Im2colOpArgs im;
                            im.src = src1->data; im.dst = node->data;
                            im.mode = (node->type == GGML_TYPE_F16) ? 7u : 6u;
                            im.IC = IC; im.IW = IW; im.IH = IH; im.OW = ne1; im.OH = ne2;
                            im.s1 = op_i32(node, 1); im.p0 = op_i32(node, 2); im.p1 = op_i32(node, 3); im.d1 = op_i32(node, 5);
                            im.p_a = oh_step; im.p_b = n_oh_t;
                            for (int ii = 1; ii < 4; ++ii) { im.s_nb[ii] = src1->nb[ii]; im.d_nb[ii] = node->nb[ii]; }
                            return launch_im2col_op(runtime, n_ic, n_ow, n_oh_t * ne3, 256, im);
                        }
                    }
                    Im2colOpArgs im;
                    im.src = src1->data; im.dst = node->data;
                    im.mode = 2u; im.dtype = (node->type == GGML_TYPE_F16 ? 1u : 0u);
                    im.KW = KW; im.KH = KH; im.IC = IC; im.IW = IW; im.IH = IH;
                    im.OW = ne1; im.OH = ne2; im.p_a = ne0; im.p_b = ne3;
                    im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1);
                    im.p0 = op_i32(node, 2); im.p1 = op_i32(node, 3);
                    im.d0 = op_i32(node, 4); im.d1 = op_i32(node, 5);
                    for (int ii = 0; ii < 4; ++ii) { im.s_nb[ii] = src1->nb[ii]; im.d_nb[ii] = node->nb[ii]; }
                    return launch_im2col_op(runtime, grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, im);
                }
            }
            Im2colOpArgs im;
            im.src = src1->data; im.dst = node->data;
            im.mode = 0u;
            im.stype = static_cast<uint32_t>(type_code(src1->type));
            im.dtype = static_cast<uint32_t>(type_code(node->type));
            im.flags = is_2d;
            im.KW = KW; im.KH = KH; im.IC = IC; im.IW = IW; im.IH = IH;
            im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1);
            im.p0 = op_i32(node, 2); im.p1 = op_i32(node, 3);
            im.d0 = op_i32(node, 4); im.d1 = op_i32(node, 5);
            im.p_a = ne0; im.p_b = ne1; im.p_c = ne2; im.p_d = ne3;
            for (int ii = 0; ii < 4; ++ii) { im.s_nb[ii] = src1->nb[ii]; im.d_nb[ii] = node->nb[ii]; }
            return launch_im2col_op(runtime, grid_for(total, 256), 1, 1, 256, im);
        }
        case GGML_OP_IM2COL_BACK: {
            const uint32_t is_2d = op_i32(node, 6) == 1 ? 1u : 0u;
            const uint32_t KW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t KH = is_2d ? static_cast<uint32_t>(src1->ne[1]) : 1u;
            const uint32_t IC = is_2d ? static_cast<uint32_t>(node->ne[2]) : static_cast<uint32_t>(node->ne[1]);
            const uint32_t OW = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t OH = is_2d ? static_cast<uint32_t>(src0->ne[2]) : 1u;
            Im2colOpArgs im;
            im.src = src0->data; im.dst = node->data;
            im.mode = 8u; im.flags = is_2d;
            im.KW = KW; im.KH = KH; im.IC = IC; im.OW = OW; im.OH = OH;
            im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1);
            im.p0 = op_i32(node, 2); im.p1 = op_i32(node, 3);
            im.d0 = op_i32(node, 4); im.d1 = op_i32(node, 5);
            im.p_a = ne0; im.p_b = ne1; im.p_c = ne2; im.p_d = ne3;
            for (int ii = 1; ii < 4; ++ii) im.d_nb[ii] = node->nb[ii];
            return launch_im2col_op(runtime, grid_for(total, 256), 1, 1, 256, im);
        }
        case GGML_OP_IM2COL_3D: {
            if (total == 0) return true;
            const int32_t ic_i = op_i32(node, 9);
            if (ic_i <= 0) return false;
            const uint32_t IC = static_cast<uint32_t>(ic_i);
            const uint32_t N = static_cast<uint32_t>(src1->ne[3] / IC);
            if (N == 0u) return false;
            const uint32_t OD = static_cast<uint32_t>(ne3 / N);
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t KD = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t ID = static_cast<uint32_t>(src1->ne[2]);
            const uint32_t OW = ne1, OH = ne2;
            if (KW == 3u && KH == 3u && KD == 3u && op_i32(node, 0) == 1 && op_i32(node, 6) == 1 &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) &&
                node->nb[0] == ggml_type_size(node->type) &&
                OW >= 8u && IC >= 2u && static_cast<uint64_t>(OH) * OD * N <= 0xffffffffULL) {
                Im2colOpArgs im;
                im.src = src1->data; im.dst = node->data;
                im.mode = 5u; im.dtype = (node->type == GGML_TYPE_F16 ? 1u : 0u);
                im.IC = IC; im.IW = IW; im.IH = IH; im.ID = ID; im.OW = OW; im.OH = OH; im.OD = OD;
                im.s1 = op_i32(node, 1); im.s2 = op_i32(node, 2);
                im.p0 = op_i32(node, 3); im.p1 = op_i32(node, 4); im.p2 = op_i32(node, 5);
                im.d1 = op_i32(node, 7); im.d2 = op_i32(node, 8);
                for (int ii = 1; ii < 4; ++ii) { im.s_nb[ii] = src1->nb[ii]; im.d_nb[ii] = node->nb[ii]; }
                return launch_im2col_op(runtime, grid_for(IC, 8), grid_for(OW, 32), OH * OD * N, 256, im);
            }
            Im2colOpArgs im;
            im.src = src1->data; im.dst = node->data;
            im.mode = 1u;
            im.stype = static_cast<uint32_t>(type_code(src1->type));
            im.dtype = static_cast<uint32_t>(type_code(node->type));
            im.KW = KW; im.KH = KH; im.KD = KD; im.IC = IC; im.p_a = N;
            im.IW = IW; im.IH = IH; im.ID = ID; im.OW = OW; im.OH = OH; im.OD = OD;
            im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1); im.s2 = op_i32(node, 2);
            im.p0 = op_i32(node, 3); im.p1 = op_i32(node, 4); im.p2 = op_i32(node, 5);
            im.d0 = op_i32(node, 6); im.d1 = op_i32(node, 7); im.d2 = op_i32(node, 8);
            for (int ii = 0; ii < 4; ++ii) { im.s_nb[ii] = src1->nb[ii]; im.d_nb[ii] = node->nb[ii]; }
            return launch_im2col_op(runtime, grid_for(total, 256), 1, 1, 256, im);
        }
        case GGML_OP_CONV_2D: {
            const bool no_wmma_conv = kfd_config().no_wmma;
            const uint32_t kw = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t kh = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t cout = static_cast<uint32_t>(src0->ne[3]);
            const uint64_t k64_c2 = static_cast<uint64_t>(kw) * static_cast<uint64_t>(kh);
            const uint64_t m64_c2 = static_cast<uint64_t>(ne0) * static_cast<uint64_t>(ne1);
            if (k64_c2 > 0xffffffffULL || (k64_c2 * static_cast<uint64_t>(cin)) > 0xffffffffULL || m64_c2 > 0xffffffffULL) return false;
            const uint32_t K = static_cast<uint32_t>(k64_c2 * static_cast<uint64_t>(cin));
            const uint32_t M = static_cast<uint32_t>(m64_c2); // OW * OH
            const uint32_t N = ne3;
            const bool k_contig = ggml_is_contiguous(src0);
            const bool d_contig = ggml_is_contiguous(node);
            if (!no_wmma_conv && kw <= 3u && kh <= 3u &&
                op_i32(node, 0) == 1 && op_i32(node, 1) == 1 &&
                op_i32(node, 4) == 1 && op_i32(node, 5) == 1 &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                node->type == GGML_TYPE_F32 && node->nb[0] == 4u &&
                cin >= 16u && cout >= 32u && M >= 64u) {
                if (dispatch_conv2d_wmma_direct(runtime, registry, src0, src1, node, op_i32(node, 2), op_i32(node, 3))) {
                    return true;
                }
            }
            if (!no_wmma_conv && k_contig && d_contig &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                K >= 16u && M * N >= 16u && cout >= 16u &&
                ((reinterpret_cast<uintptr_t>(src0->data) | src0->nb[3]) & 15u) == 0) {
                const uint32_t k_pad = (K + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                uint32_t m_chunk = static_cast<uint32_t>((16ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 256u) * 256u;
                if (m_chunk < 256u) m_chunk = 256u;
                if (m_chunk > M) m_chunk = M;
                void* col_buf = registry->ensure_scratch(static_cast<size_t>(static_cast<uint64_t>(m_chunk) * d_nb1));
                if (col_buf) {
                    for (uint32_t nb = 0u; nb < N; ++nb) {
                        for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                            const uint32_t mc = std::min(m_chunk, M - m0);
                            if (nb > 0u || m0 > 0u) {
                                if (!runtime.barrier()) return false;
                            }
                            Im2colOpArgs im;
                            im.src = src1->data; im.dst = col_buf;
                            im.mode = 3u; im.flags = nb;
                            im.IC = cin; im.KW = kw; im.KH = kh;
                            im.IW = static_cast<uint32_t>(src1->ne[0]); im.IH = static_cast<uint32_t>(src1->ne[1]);
                            im.OW = ne0; im.OH = ne1;
                            im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1);
                            im.p0 = op_i32(node, 2); im.p1 = op_i32(node, 3);
                            im.d0 = op_i32(node, 4); im.d1 = op_i32(node, 5);
                            im.p_a = K; im.p_b = k_pad; im.p_c = m0; im.p_d = mc;
                            for (int ii = 0; ii < 4; ++ii) im.s_nb[ii] = src1->nb[ii];
                            im.d_nb[1] = d_nb1;
                            if (!launch_im2col_op(runtime, grid_for(k_pad, 64), grid_for(mc, 32), 1, 256, im)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (src0->type == GGML_TYPE_F16 && mc >= 256u && cout >= 128u && K >= 128u &&
                                                 static_cast<uint64_t>((mc + 255u) / 256u) * ((cout + 127u) / 128u) >= 20u);
                            const uint32_t bx = use256 ? 256u : 128u;
                            const uint32_t nt = use256 ? ((mc + 255u) / 256u) : ((mc + 63u) / 64u);
                            const uint32_t mt = use256 ? ((cout + 127u) / 128u) : ((cout + 63u) / 64u);
                            const char* wname = (src0->type == GGML_TYPE_F16)
                                ? (use256 ? "k_wmma_128x256_dbA64_fp16" : "k_wmma_64_fp16")
                                : "k_wmma_64_f32";
                            uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                               static_cast<uint64_t>(nb) * node->nb[3] +
                                               static_cast<uint64_t>(m0) * node->nb[0];
                            ArgBuf wargs;
                            wargs.ptr(src0->data); wargs.ptr(col_buf); wargs.ptr(dst_off);
                            wargs.u32(cout); wargs.u32(mc); wargs.u32(K);
                            wargs.u32(1u); wargs.u32(1u); wargs.u32(1u); wargs.u32(nt);
                            wargs.u64(src0->nb[3]); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(d_nb1); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(node->nb[2]); wargs.u64(node->nb[0]); wargs.u64(0u); wargs.u64(0u);
                            if (use256) wargs.ptr(nullptr);
                            if (src0->type == GGML_TYPE_F16) wargs.u32(0u);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wargs)) return false;
                        }
                    }
                    return true;
                }
            }
            ConvNdOpArgs cn;
            cn.kernel = src0->data; cn.src = src1->data; cn.dst = node->data;
            cn.mode = 0u; cn.ktype = static_cast<uint32_t>(type_code(src0->type));
            cn.kw = kw; cn.kh = kh; cn.cin = cin; cn.cout = cout;
            cn.iw = static_cast<uint32_t>(src1->ne[0]); cn.ih = static_cast<uint32_t>(src1->ne[1]);
            cn.s0 = op_i32(node, 0); cn.s1 = op_i32(node, 1);
            cn.p0 = op_i32(node, 2); cn.p1 = op_i32(node, 3);
            cn.d0 = op_i32(node, 4); cn.d1 = op_i32(node, 5);
            cn.ne[0] = ne0; cn.ne[1] = ne1; cn.ne[2] = ne2; cn.ne[3] = ne3;
            for (int ii = 0; ii < 4; ++ii) { cn.k_nb[ii] = src0->nb[ii]; cn.s_nb[ii] = src1->nb[ii]; cn.d_nb[ii] = node->nb[ii]; }
            return launch_conv_nd_op(runtime, grid_for(total, 256), 1, 1, 256, cn);
        }
        case GGML_OP_CONV_2D_DW: {
            if (total == 0) return true;
            ConvNdOpArgs cn;
            cn.kernel = src0->data; cn.src = src1->data; cn.dst = node->data;
            cn.ktype = static_cast<uint32_t>(type_code(src0->type));
            cn.kw = static_cast<uint32_t>(src0->ne[0]); cn.kh = static_cast<uint32_t>(src0->ne[1]);
            cn.iw = static_cast<uint32_t>(src1->ne[0]); cn.ih = static_cast<uint32_t>(src1->ne[1]);
            cn.s0 = op_i32(node, 0); cn.s1 = op_i32(node, 1);
            cn.p0 = op_i32(node, 2); cn.p1 = op_i32(node, 3);
            cn.d0 = op_i32(node, 4); cn.d1 = op_i32(node, 5);
            cn.ne[0] = ne0; cn.ne[1] = ne1; cn.ne[2] = ne2; cn.ne[3] = ne3;
            for (int ii = 0; ii < 4; ++ii) { cn.k_nb[ii] = src0->nb[ii]; cn.s_nb[ii] = src1->nb[ii]; cn.d_nb[ii] = node->nb[ii]; }
            if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32) {
                if (src1->nb[2] == 4u && node->nb[2] == 4u) {
                    const uint64_t rows = static_cast<uint64_t>(ne0) * ne1 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        cn.mode = 4u;
                        return launch_conv_nd_op(runtime, grid_for(ne2, 256), static_cast<uint32_t>(rows), 1, 64, cn);
                    }
                } else if (node->nb[0] == 4u && ne0 >= 32u) {
                    const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        cn.mode = 3u;
                        return launch_conv_nd_op(runtime, grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 64, cn);
                    }
                } else {
                    const uint64_t rows = static_cast<uint64_t>(ne0) * ne1 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        cn.mode = 5u;
                        return launch_conv_nd_op(runtime, grid_for(ne2, 256), static_cast<uint32_t>(rows), 1, 256, cn);
                    }
                }
            }
            cn.mode = 2u;
            return launch_conv_nd_op(runtime, grid_for(total, 256), 1, 1, 256, cn);
        }
        case GGML_OP_CONV_3D: {
            const bool no_wmma_c3d = kfd_config().no_wmma;
            const int32_t ic_i = op_i32(node, 9);
            const int32_t oc_i = op_i32(node, 11);
            if (ic_i <= 0 || oc_i <= 0) return false;
            const uint32_t IC = static_cast<uint32_t>(ic_i);
            const uint32_t OC = static_cast<uint32_t>(oc_i);
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t KD = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t ID = static_cast<uint32_t>(src1->ne[2]);
            const __uint128_t k128_c3 = static_cast<__uint128_t>(KW) * KH * KD * IC;
            const __uint128_t m128_c3 = static_cast<__uint128_t>(ne0) * ne1 * ne2;
            if (k128_c3 > 0xffffffffULL || m128_c3 > 0xffffffffULL) return false;
            const uint32_t K = static_cast<uint32_t>(k128_c3);
            const uint32_t M = static_cast<uint32_t>(m128_c3);
            const uint32_t N = (OC > 0u) ? (ne3 / OC) : 0u;
            const uint64_t a_row_bytes = static_cast<uint64_t>(K) * ggml_type_size(src0->type);
            if (!no_wmma_c3d && N > 0u && KW <= 3u && KH <= 3u && KD <= 3u &&
                op_i32(node, 0) == 1 && op_i32(node, 1) == 1 && op_i32(node, 2) == 1 &&
                op_i32(node, 6) == 1 && op_i32(node, 7) == 1 && op_i32(node, 8) == 1 &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                IC >= 16u && OC >= 32u && M >= 64u) {
                if (dispatch_conv3d_wmma_direct(runtime, registry, src0, src1, node, IC, OC,
                                                ne0, ne1, ne2, N,
                                                op_i32(node, 3), op_i32(node, 4), op_i32(node, 5))) {
                    return true;
                }
            }
            if (!no_wmma_c3d && N > 0u && M >= 32u && OC >= 32u && K >= 16u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(node) &&
                ((reinterpret_cast<uintptr_t>(src0->data) | a_row_bytes) & 15u) == 0) {
                const uint32_t k_pad = (K + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                // Bound scratch to <= 16 MiB so B_f16_pad stays 100% hot inside Strix Halo's 32MB MALL!
                uint32_t m_chunk = static_cast<uint32_t>((16ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 256u) * 256u;
                if (m_chunk < 256u) m_chunk = 256u;
                if (m_chunk > M) m_chunk = M;
                void* col_buf = registry->ensure_scratch(static_cast<size_t>(static_cast<uint64_t>(m_chunk) * d_nb1));
                if (col_buf) {
                    for (uint32_t nb = 0u; nb < N; ++nb) {
                        for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                            const uint32_t mc = std::min(m_chunk, M - m0);
                            if (nb > 0u || m0 > 0u) {
                                if (!runtime.barrier()) return false;
                            }
                            Im2colOpArgs im;
                            im.src = src1->data; im.dst = col_buf;
                            im.mode = 4u; im.flags = nb;
                            im.IC = IC; im.KW = KW; im.KH = KH; im.KD = KD;
                            im.IW = IW; im.IH = IH; im.ID = ID;
                            im.OW = ne0; im.OH = ne1; im.OD = ne2;
                            im.s0 = op_i32(node, 0); im.s1 = op_i32(node, 1); im.s2 = op_i32(node, 2);
                            im.p0 = op_i32(node, 3); im.p1 = op_i32(node, 4); im.p2 = op_i32(node, 5);
                            im.d0 = op_i32(node, 6); im.d1 = op_i32(node, 7); im.d2 = op_i32(node, 8);
                            im.p_a = K; im.p_b = k_pad; im.p_c = m0; im.p_d = mc;
                            for (int ii = 0; ii < 4; ++ii) im.s_nb[ii] = src1->nb[ii];
                            im.d_nb[1] = d_nb1;
                            if (!launch_im2col_op(runtime, grid_for(k_pad, 64), grid_for(mc, 32), 1, 256, im)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (src0->type == GGML_TYPE_F16 && mc >= 256u && OC >= 128u && K >= 128u &&
                                                 static_cast<uint64_t>((mc + 255u) / 256u) * ((OC + 127u) / 128u) >= 20u);
                            const uint32_t bx = use256 ? 256u : 128u;
                            const uint32_t nt = use256 ? ((mc + 255u) / 256u) : ((mc + 63u) / 64u);
                            const uint32_t mt = use256 ? ((OC + 127u) / 128u) : ((OC + 63u) / 64u);
                            const char* wname = (src0->type == GGML_TYPE_F16)
                                ? (use256 ? "k_wmma_128x256_dbA64_fp16" : "k_wmma_64_fp16")
                                : "k_wmma_64_f32";
                            uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                               static_cast<uint64_t>(nb) * OC * node->nb[3] +
                                               static_cast<uint64_t>(m0) * 4u;
                            ArgBuf wargs;
                            wargs.ptr(src0->data); wargs.ptr(col_buf); wargs.ptr(dst_off);
                            wargs.u32(OC); wargs.u32(mc); wargs.u32(K);
                            wargs.u32(1u); wargs.u32(1u); wargs.u32(1u); wargs.u32(nt);
                            wargs.u64(a_row_bytes); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(d_nb1); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(node->nb[3]); wargs.u64(4u); wargs.u64(0u); wargs.u64(0u);
                            if (use256) wargs.ptr(nullptr);
                            if (src0->type == GGML_TYPE_F16) wargs.u32(0u);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wargs)) return false;
                        }
                    }
                    return true;
                }
            }
            ConvNdOpArgs cn;
            cn.kernel = src0->data; cn.src = src1->data; cn.dst = node->data;
            cn.mode = 1u; cn.ktype = static_cast<uint32_t>(type_code(src0->type));
            cn.cin = IC; cn.cout = OC; cn.kw = KW; cn.kh = KH; cn.kd = KD;
            cn.iw = IW; cn.ih = IH; cn.id = ID;
            cn.s0 = op_i32(node, 0); cn.s1 = op_i32(node, 1); cn.s2 = op_i32(node, 2);
            cn.p0 = op_i32(node, 3); cn.p1 = op_i32(node, 4); cn.p2 = op_i32(node, 5);
            cn.d0 = op_i32(node, 6); cn.d1 = op_i32(node, 7); cn.d2 = op_i32(node, 8);
            cn.ne[0] = ne0; cn.ne[1] = ne1; cn.ne[2] = ne2; cn.ne[3] = ne3;
            for (int ii = 0; ii < 4; ++ii) { cn.k_nb[ii] = src0->nb[ii]; cn.s_nb[ii] = src1->nb[ii]; cn.d_nb[ii] = node->nb[ii]; }
            return launch_conv_nd_op(runtime, grid_for(total, 256), 1, 1, 256, cn);
        }
        case GGML_OP_POOL_1D: {
            const uint32_t IW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t OW = ne0;
            const uint64_t r64_p1 = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_p1 > 0xffffffffULL || (r64_p1 * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_p1 * static_cast<uint64_t>(ne3));
            PoolOpArgs po;
            po.src = src0->data; po.dst = node->data;
            po.mode = 0u; po.stype = static_cast<uint32_t>(type_code(src0->type));
            po.pool_op = static_cast<uint32_t>(op_i32(node, 0));
            po.IW = IW; po.OW = OW; po.rows = rows;
            po.n2 = static_cast<uint32_t>(src0->ne[1]); po.n3 = static_cast<uint32_t>(src0->ne[2]);
            po.k0 = op_i32(node, 1); po.s0 = op_i32(node, 2); po.p0 = op_i32(node, 3);
            for (int ii = 0; ii < 4; ++ii) po.s_nb[ii] = src0->nb[ii];
            for (int ii = 0; ii < 3; ++ii) po.d_nb[ii] = node->nb[ii + 1];
            return launch_pool_op(runtime, grid_for(static_cast<uint64_t>(rows) * OW, 256), 1, 1, 256, po);
        }
        case GGML_OP_POOL_2D: {
            const uint32_t IW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t OW = ne0, OH = ne1;
            const uint32_t sne2 = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t sne3 = static_cast<uint32_t>(src0->ne[3]);
            PoolOpArgs po;
            po.src = src0->data; po.dst = node->data;
            po.stype = static_cast<uint32_t>(type_code(src0->type));
            po.pool_op = static_cast<uint32_t>(op_i32(node, 0));
            po.IW = IW; po.IH = IH; po.OW = OW; po.OH = OH; po.n2 = sne2; po.n3 = sne3;
            po.k0 = op_i32(node, 1); po.k1 = op_i32(node, 2);
            po.s0 = op_i32(node, 3); po.s1 = op_i32(node, 4);
            po.p0 = op_i32(node, 5); po.p1 = op_i32(node, 6);
            for (int ii = 0; ii < 4; ++ii) po.s_nb[ii] = src0->nb[ii];
            if (src0->type == GGML_TYPE_F32 && src0->nb[0] == 4u && op_i32(node, 1) >= 16) {
                po.mode = 2u;
                return launch_pool_op(runtime, grid_for(total, 4), 1, 1, 128, po);
            }
            po.mode = 1u;
            return launch_pool_op(runtime, grid_for(total, 256), 1, 1, 256, po);
        }
        case GGML_OP_POOL_2D_BACK: {
            const ggml_tensor* grad = src0;
            const ggml_tensor* fwd = src1;
            const uint32_t iw = static_cast<uint32_t>(fwd->ne[0]);
            const uint32_t ih = static_cast<uint32_t>(fwd->ne[1]);
            const uint32_t px = static_cast<uint32_t>(grad->ne[0]);
            const uint32_t py = static_cast<uint32_t>(grad->ne[1]);
            const uint32_t planes = static_cast<uint32_t>(fwd->ne[2] * fwd->ne[3]);
            const int32_t pop = op_i32(node, 0);
            const int32_t k0 = op_i32(node, 1), k1 = op_i32(node, 2);
            const int32_t s0 = op_i32(node, 3), s1 = op_i32(node, 4);
            const int32_t p0 = op_i32(node, 5), p1 = op_i32(node, 6);
            PoolOpArgs po;
            po.src = grad->data; po.fwd = fwd->data; po.dst = node->data;
            po.stype = static_cast<uint32_t>(type_code(fwd->type));
            po.pool_op = static_cast<uint32_t>(pop);
            po.IW = iw; po.IH = ih; po.OW = px; po.OH = py; po.rows = planes;
            po.k0 = k0; po.k1 = k1; po.s0 = s0; po.s1 = s1; po.p0 = p0; po.p1 = p1;
            if (pop == GGML_OP_POOL_AVG) {
                const uint64_t tot_out = static_cast<uint64_t>(iw) * ih * planes;
                if (tot_out == 0) return true;
                po.mode = 3u;
                return launch_pool_op(runtime, grid_for(tot_out, 256), 1, 1, 256, po);
            }
            if (pop == GGML_OP_POOL_MAX && s0 >= k0 && s1 >= k1 &&
                (fwd->type == GGML_TYPE_F32 || fwd->type == GGML_TYPE_F16)) {
                const uint64_t tot_out = static_cast<uint64_t>(iw) * ih * planes;
                const uint64_t tot_in = static_cast<uint64_t>(px) * py * planes;
                if (tot_out > 0 && tot_out <= 0xffffffffULL) {
                    if (!launch_fill_f32(runtime, node->data, 0.0f, static_cast<uint32_t>(tot_out))) return false;
                    if (tot_in == 0) return true;
                    if (!runtime.barrier()) return false;
                    po.mode = 4u;
                    return launch_pool_op(runtime, grid_for(tot_in, 256), 1, 1, 256, po);
                }
            }
            po.mode = 5u;
            return launch_pool_op(runtime, planes, 1, 1, 32, po);
        }
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_LIGHTNING_INDEXER:
            return dispatch_ssm_gdn_op(runtime, registry, node);
        case GGML_OP_DSV4_HC_COMB: {
            Dsv4HcOpArgs hc;
            hc.p0 = src0->data; hc.p1 = src1->data; hc.p2 = node->src[2]->data; hc.dst = node->data;
            hc.n_tokens = static_cast<uint32_t>(src0->ne[1]);
            hc.f0 = op_f32(node, 0); hc.flag = static_cast<uint32_t>(op_i32(node, 1));
            hc.nb[0] = src0->nb[0]; hc.nb[1] = src0->nb[1]; hc.nb[2] = src1->nb[0]; hc.nb[3] = node->src[2]->nb[0];
            hc.nb[4] = node->nb[0]; hc.nb[5] = node->nb[1]; hc.nb[6] = node->nb[2];
            hc.op = 0u;
            return launch_dsv4_hc_op(runtime, grid_for(static_cast<uint64_t>(src0->ne[1]), 32), 1, 1, 32, hc);
        }
        case GGML_OP_DSV4_HC_PRE: {
            const uint32_t n_embd = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t gated = op_i32(node, 1) != 0 ? 1u : 0u;
            if (src0->type == GGML_TYPE_F32 && (n_embd & 3u) == 0 &&
                src0->nb[0] == 4u && node->nb[0] == 4u && aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | node->nb[1]) & 15u) == 0 &&
                (!gated || (src1->nb[0] == 4u && aligned16(src1->data) && ((src1->nb[1] | src1->nb[2]) & 15u) == 0))) {
                const uint32_t bx = (nt <= 8u) ? 32u : 256u;
                Dsv4HcOpArgs h;
                h.p0 = src0->data; h.p1 = src1->data; h.dst = node->data;
                h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.bx = bx; h.flag = gated; h.f0 = op_f32(node, 0);
                h.nb[0] = src0->nb[1]; h.nb[1] = src0->nb[2];
                h.nb[2] = src1->nb[0]; h.nb[3] = src1->nb[1]; h.nb[4] = src1->nb[2]; h.nb[5] = node->nb[1];
                h.op = 1u;
                const KfdTuneKey hkey{TUNE_HC_NT, 1u | (gated << 8), nt, n_embd, hc};
                int hknob = 0;
                if (kfd_autotune_whole()) {
                    const int hsel = kfd_autotune_select(hkey, 0, (nt >= 128u && registry) ? 2 : 1);
                    h.flag = gated | (hsel ? 2u : 4u);
                } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                    h.flag = gated | (hknob ? 2u : 4u);
                }
                return launch_dsv4_hc_op(runtime, grid_for(n_embd >> 2, bx), nt, 1, bx, h);
            }
            Dsv4HcOpArgs h;
            h.p0 = src0->data; h.p1 = src1->data; h.dst = node->data;
            h.type = static_cast<uint32_t>(type_code(src0->type));
            h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.flag = gated; h.f0 = op_f32(node, 0);
            h.nb[0] = src0->nb[0]; h.nb[1] = src0->nb[1]; h.nb[2] = src0->nb[2];
            h.nb[3] = src1->nb[0]; h.nb[4] = src1->nb[1]; h.nb[5] = src1->nb[2];
            h.nb[6] = node->nb[0]; h.nb[7] = node->nb[1];
            h.op = 3u;
            return launch_dsv4_hc_op(runtime, grid_for(static_cast<uint64_t>(n_embd) * nt, 256), 1, 1, 256, h);
        }
        case GGML_OP_DSV4_HC_POST: {
            const ggml_tensor* residual = src1;
            const ggml_tensor* post = node->src[2];
            const ggml_tensor* comb = node->src[3];
            const uint32_t n_embd = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nt = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t hc = static_cast<uint32_t>(residual->ne[1]);
            if (src0->type == GGML_TYPE_F32 && (n_embd & 3u) == 0 &&
                src0->nb[0] == 4u && residual->nb[0] == 4u && node->nb[0] == 4u &&
                aligned16(src0->data) && aligned16(residual->data) && aligned16(node->data) &&
                ((src0->nb[1] | residual->nb[1] | residual->nb[2] | node->nb[1] | node->nb[2]) & 15u) == 0) {
                if (!comb && hc == 4u) {
                    HcPostOpArgs h;
                    h.x = src0->data; h.residual = residual->data; h.post_in = post->data; h.h_dst = node->data;
                    h.n_embd = n_embd; h.nt = nt;
                    h.x_nb1 = src0->nb[1]; h.r_nb1 = residual->nb[1]; h.r_nb2 = residual->nb[2];
                    h.p_nb0 = post->nb[0]; h.p_nb1 = post->nb[1];
                    h.d_nb1 = node->nb[1]; h.d_nb2 = node->nb[2];
                    if (nt <= 8u) {
                        h.mode = 1u;
                        return launch_hc_post_op(runtime, grid_for(n_embd >> 2, 32u), nt, 32u, h, false);
                    }
                    const uint64_t total_bytes = static_cast<uint64_t>(n_embd) * nt * (1u + 2u * hc) * 4u;
                    const bool use_nt = (total_bytes > (30ULL << 20));
                    h.mode = 2u; h.kfd_slc = use_nt ? 1u : 0u;
                    return launch_hc_post_op(runtime, grid_for(n_embd >> 2, 512u), nt, 256u, h, true);
                }
                const uint32_t bx = (nt <= 8u) ? 32u : 256u;
                Dsv4HcOpArgs h;
                h.p0 = src0->data; h.p1 = residual->data; h.p2 = post->data; h.p3 = comb ? comb->data : post->data; h.dst = node->data;
                h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.bx = bx; h.flag = comb ? 1u : 0u;
                h.nb[0] = src0->nb[1]; h.nb[1] = residual->nb[1]; h.nb[2] = residual->nb[2];
                h.nb[3] = post->nb[0]; h.nb[4] = post->nb[1];
                h.nb[5] = comb ? comb->nb[0] : 0u; h.nb[6] = comb ? comb->nb[1] : 0u; h.nb[7] = comb ? comb->nb[2] : 0u;
                h.nb[8] = node->nb[1]; h.nb[9] = node->nb[2];
                h.op = 2u;
                const uint32_t hcomb = comb ? 1u : 0u;
                const KfdTuneKey hkey{TUNE_HC_NT, 2u | (hcomb << 8), nt, n_embd, hc};
                int hknob = 0;
                if (kfd_autotune_whole()) {
                    const int hsel = kfd_autotune_select(hkey, 0, (nt >= 128u && registry && node->data != residual->data) ? 2 : 1);
                    h.flag = hcomb | (hsel ? 2u : 4u);
                } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                    h.flag = hcomb | (hknob ? 2u : 4u);
                }
                return launch_dsv4_hc_op(runtime, grid_for(n_embd >> 2, bx), nt, 1, bx, h);
            }
            const void* dummy = src0->data;
            Dsv4HcOpArgs h;
            h.p0 = src0->data; h.p1 = residual->data; h.p2 = post->data; h.p3 = comb ? comb->data : dummy; h.dst = node->data;
            h.type = static_cast<uint32_t>(type_code(src0->type));
            h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.flag = comb ? 1u : 0u;
            h.nb[0] = src0->nb[0]; h.nb[1] = src0->nb[1];
            h.nb[2] = residual->nb[0]; h.nb[3] = residual->nb[1]; h.nb[4] = residual->nb[2];
            h.nb[5] = post->nb[0]; h.nb[6] = post->nb[1];
            h.nb[7] = comb ? comb->nb[0] : 0u; h.nb[8] = comb ? comb->nb[1] : 0u; h.nb[9] = comb ? comb->nb[2] : 0u;
            h.nb[10] = node->nb[0]; h.nb[11] = node->nb[1]; h.nb[12] = node->nb[2];
            h.op = 4u;
            return launch_dsv4_hc_op(runtime, grid_for(static_cast<uint64_t>(n_embd) * hc * nt, 256), 1, 1, 256, h);
        }
        case GGML_OP_TOP_K_MASK: return dispatch_top_k_mask_op(runtime, registry, node);
        case GGML_OP_CUSTOM: {
            struct CustomParams { void* fun; int32_t n_tasks; void* userdata; };
            CustomParams cp{};
            std::memcpy(&cp, node->op_params, sizeof(cp));
            if (cp.fun != nullptr || cp.userdata == nullptr) return false;
            const char* id = static_cast<const char*>(cp.userdata);
            if (std::strcmp(id, "ggml_internal_saxpy") == 0) {
                if (total > 0xffffffffULL) return false;
                const uint32_t n = static_cast<uint32_t>(total);
                ArgBuf args;
                args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
                args.u32(0u); args.u32(0u); args.u32(0u); args.u32(0u);
                args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
                args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
                args.u64(4u); args.u64(0u); args.u64(0u); args.u64(0u);
                args.u64(4u); args.u64(0u); args.u64(0u); args.u64(0u);
                args.u64(4u); args.u64(0u); args.u64(0u); args.u64(0u);
                args.f32(op_f32(node, 8)); args.u32(4u);
                return launch_args(runtime, "k_binary_generic", grid_for(n, 256), 1, 1, 256, 1, 1, args);
            }
            if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                const ggml_tensor* top_k = src0;
                const ggml_tensor* score = src1;
                const ggml_tensor* blocks = node->src[2];
                const ggml_tensor* extra = node->src[3];
                const void* dummy = top_k->data;
                const int32_t n_kv = op_i32(node, 8);
                const int32_t n_group = op_i32(node, 9);
                const uint32_t n_blk = blocks ? static_cast<uint32_t>(blocks->ne[0]) : 1u;
                uint32_t n_pick;
                if (blocks) n_pick = static_cast<uint32_t>(blocks->ne[1]);
                else if (score) n_pick = static_cast<uint32_t>(score->ne[0]);
                else n_pick = static_cast<uint32_t>(n_kv);
                const uint32_t n_extra = extra ? static_cast<uint32_t>(extra->ne[0]) : 0u;
                uint32_t dtype = 0;
                uint32_t is_list = 0;
                if (node->type == GGML_TYPE_I32) { dtype = 3; is_list = 1; }
                else if (node->type == GGML_TYPE_F16) dtype = 1;
                if (n_group <= 1) {
                    const uint64_t grid = static_cast<uint64_t>(ne1) * ne2 * ne3;
                    if (grid > 0xffffffffULL) return false;
                    TopkOpArgs tk;
                    tk.p[0] = top_k->data; tk.p[1] = score ? score->data : dummy;
                    tk.p[2] = blocks ? blocks->data : dummy; tk.p[3] = extra ? extra->data : dummy; tk.dst = node->data;
                    tk.a[0] = dtype; tk.a[1] = static_cast<uint32_t>(node->ne[0]);
                    tk.a[2] = ne1; tk.a[3] = ne2; tk.a[4] = ne3;
                    tk.a[5] = static_cast<uint32_t>(top_k->ne[0]); tk.a[6] = static_cast<uint32_t>(n_kv);
                    tk.a[7] = n_blk; tk.a[8] = n_pick; tk.a[9] = n_extra;
                    tk.a[10] = score ? 1u : 0u; tk.a[11] = blocks ? 1u : 0u; tk.a[12] = extra ? 1u : 0u; tk.a[13] = is_list;
                    tk.nb[0] = top_k->nb[0]; tk.nb[1] = top_k->nb[1]; tk.nb[2] = top_k->nb[2]; tk.nb[3] = top_k->nb[3];
                    tk.nb[4] = score ? score->nb[0] : 0u; tk.nb[5] = score ? score->nb[1] : 0u;
                    tk.nb[6] = score ? score->nb[2] : 0u; tk.nb[7] = score ? score->nb[3] : 0u;
                    tk.nb[8] = blocks ? blocks->nb[0] : 0u; tk.nb[9] = blocks ? blocks->nb[1] : 0u;
                    tk.nb[10] = extra ? extra->nb[0] : 0u; tk.nb[11] = extra ? extra->nb[1] : 0u;
                    tk.nb[12] = extra ? extra->nb[2] : 0u; tk.nb[13] = extra ? extra->nb[3] : 0u;
                    tk.nb[14] = node->nb[1]; tk.nb[15] = node->nb[2]; tk.nb[16] = node->nb[3];
                    tk.op = 0u;
                    return launch_topk_op(runtime, static_cast<uint32_t>(grid), 1, 1, 256, tk);
                } else {
                    const uint64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
                    const uint64_t grid = n_grp1 * ne2 * ne3;
                    if (n_group <= 32 && grid <= 0xffffffffULL &&
                        top_k->nb[0] <= 0xffffULL && top_k->nb[1] <= 0xffffffffULL && node->nb[1] <= 0xffffffffULL &&
                        (!score || (score->nb[0] <= 0xffffULL && score->nb[1] <= 0xffffffffULL)) &&
                        (!blocks || (blocks->nb[0] <= 0xffffULL && blocks->nb[1] <= 0xffffffffULL)) &&
                        (!extra || (extra->nb[0] <= 0xffffULL && extra->nb[1] <= 0xffffffffULL))) {
                        const uint32_t tkr_flags = (static_cast<uint32_t>(type_code(node->type)) & 15u)
                            | ((score ? 1u : 0u) << 4) | ((blocks ? 1u : 0u) << 5)
                            | ((extra ? 1u : 0u) << 6) | ((is_list & 1u) << 7)
                            | ((static_cast<uint32_t>(n_group) & 63u) << 8);
                        TopkOpArgs tk;
                        tk.p[0] = top_k->data; tk.p[1] = score ? score->data : nullptr;
                        tk.p[2] = blocks ? blocks->data : nullptr; tk.p[3] = extra ? extra->data : nullptr; tk.dst = node->data;
                        tk.a[0] = tkr_flags; tk.a[1] = static_cast<uint32_t>(node->ne[0]);
                        tk.a[2] = ne1; tk.a[3] = ne2; tk.a[4] = ne3;
                        tk.a[5] = static_cast<uint32_t>(top_k->ne[0]); tk.a[6] = static_cast<uint32_t>(top_k->ne[1]);
                        tk.a[7] = static_cast<uint32_t>(n_kv); tk.a[8] = n_blk; tk.a[9] = n_pick; tk.a[10] = n_extra;
                        tk.a[11] = (static_cast<uint32_t>(top_k->nb[0]) & 0xffffu) |
                                   ((score ? static_cast<uint32_t>(score->nb[0]) : 0u) << 16);
                        tk.a[12] = static_cast<uint32_t>(top_k->nb[1]);
                        tk.a[13] = score ? static_cast<uint32_t>(score->nb[1]) : 0u;
                        tk.a[14] = ((blocks ? static_cast<uint32_t>(blocks->nb[0]) : 0u) & 0xffffu) |
                                   ((extra ? static_cast<uint32_t>(extra->nb[0]) : 0u) << 16);
                        tk.a[15] = blocks ? static_cast<uint32_t>(blocks->nb[1]) : 0u;
                        tk.a[16] = extra ? static_cast<uint32_t>(extra->nb[1]) : 0u;
                        tk.a[17] = static_cast<uint32_t>(node->nb[1]);
                        tk.nb[0] = top_k->nb[2]; tk.nb[1] = top_k->nb[3];
                        tk.nb[2] = score ? score->nb[2] : 0u; tk.nb[3] = score ? score->nb[3] : 0u;
                        tk.nb[4] = extra ? extra->nb[2] : 0u; tk.nb[5] = extra ? extra->nb[3] : 0u;
                        tk.nb[6] = node->nb[2]; tk.nb[7] = node->nb[3];
                        tk.op = (n_group <= 16) ? ((n_pick <= 8192u) ? 1u : 2u) : ((n_pick <= 4096u) ? 3u : 4u);
                        return launch_topk_op(runtime, static_cast<uint32_t>(grid), 1, 1, 256, tk);
                    }
                    return false;
                }
            }
            return false;
        }
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = static_cast<uint32_t>(src0->ne[0]); m.u[1] = static_cast<uint32_t>(src0->ne[1]);
            m.u[2] = static_cast<uint32_t>(src0->ne[2]); m.u[3] = static_cast<uint32_t>(src0->ne[3]);
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = src1->nb[1]; m.s[4] = src1->nb[2]; m.s[5] = src1->nb[3];
            m.opcode = 16u;
            return launch_tbo_math_op(runtime, 1, 256, m);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
            const ggml_tensor* logits = src1;
            const ggml_tensor* labels = node->src[2];
            const uint64_t r64_ce = static_cast<uint64_t>(ne1) * static_cast<uint64_t>(ne2);
            if (r64_ce > 0xffffffffULL || (r64_ce * static_cast<uint64_t>(ne3)) > 0xffffffffULL) return false;
            const uint32_t rows = static_cast<uint32_t>(r64_ce * static_cast<uint64_t>(ne3));
            if (rows == 0) return true;
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p2 = logits->data; m.p4 = labels->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = logits->nb[1]; m.s[1] = logits->nb[2]; m.s[2] = logits->nb[3];
            m.s[3] = labels->nb[1]; m.s[4] = labels->nb[2]; m.s[5] = labels->nb[3];
            m.s[6] = node->nb[1]; m.s[7] = node->nb[2]; m.s[8] = node->nb[3];
            m.opcode = 17u;
            return launch_tbo_math_op(runtime, rows, 256, m);
        }
        case GGML_OP_OPT_STEP_ADAMW: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* m_t = node->src[2];
            const ggml_tensor* v_t = node->src[3];
            const ggml_tensor* params = node->src[4];
            if (total == 0) return true;
            TboMathOpArgs m;
            m.p0 = src0->data; m.p1 = grad->data; m.p2 = m_t->data; m.p3 = v_t->data; m.p4 = params->data;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(grad) &&
                ggml_is_contiguous(m_t) && ggml_is_contiguous(v_t) &&
                (total & 3u) == 0 && (total >> 2) <= 0xffffffffULL &&
                aligned16(src0->data) && aligned16(grad->data) && aligned16(m_t->data) && aligned16(v_t->data)) {
                const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                m.u[0] = n4; m.opcode = 18u;
                return launch_tbo_math_op(runtime, grid_for(n4, 256), 256, m);
            }
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.opcode = 20u;
            return launch_tbo_math_op(runtime, grid_for(total, 256), 256, m);
        }
        case GGML_OP_OPT_STEP_SGD: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* params = node->src[2];
            if (total == 0) return true;
            TboMathOpArgs m;
            m.p0 = src0->data; m.p1 = grad->data; m.p4 = params->data;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(grad) &&
                (total & 3u) == 0 && (total >> 2) <= 0xffffffffULL &&
                aligned16(src0->data) && aligned16(grad->data)) {
                const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                m.u[0] = n4; m.opcode = 19u;
                return launch_tbo_math_op(runtime, grid_for(n4, 256), 256, m);
            }
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.opcode = 21u;
            return launch_tbo_math_op(runtime, grid_for(total, 256), 256, m);
        }
        case GGML_OP_CONCAT: {
            const int dim = op_i32(node, 0);
            const bool quant = ggml_is_quantized(src0->type);
            const uint32_t blk = quant ? static_cast<uint32_t>(ggml_blck_size(src0->type)) : 1u;
            const uint32_t d_ne0_units = quant ? static_cast<uint32_t>(ne0 / blk) : ne0;
            const uint32_t split_at = dim == 0
                ? (quant ? static_cast<uint32_t>(src0->ne[0] / blk) : static_cast<uint32_t>(src0->ne[0]))
                : static_cast<uint32_t>(src0->ne[dim]);
            const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
            const uint64_t total_units = static_cast<uint64_t>(d_ne0_units) * ne1 * ne2 * ne3;
            uint32_t cmode = 0u;
            uint32_t cgx = grid_for(total_units, 256), cgy = 1u, cgz = 1u;
            if (!quant && es == 4u && dim == 0 && node->nb[0] == 4u &&
                src1->nb[1] == 4u && src1->nb[0] > 4u && ne1 > 1u &&
                ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(src1->data) | reinterpret_cast<uintptr_t>(node->data)) & 3u) == 0 &&
                ((src0->nb[0] | src0->nb[1] | src0->nb[2] | src0->nb[3] |
                  src1->nb[0] | src1->nb[2] | src1->nb[3] |
                  node->nb[1] | node->nb[2] | node->nb[3]) & 3u) == 0) {
                const uint64_t gz = static_cast<uint64_t>(ne2) * ne3;
                if (gz > 0 && gz <= 0xffffffffULL) {
                    if (d_ne0_units <= 8u) {
                        cmode = 3u;
                        cgx = grid_for(ne1, 256); cgy = 1u; cgz = static_cast<uint32_t>(gz);
                    } else {
                        cmode = 4u;
                        cgx = (ne1 + 31u) / 32u; cgy = (d_ne0_units + 31u) / 32u; cgz = static_cast<uint32_t>(gz);
                    }
                }
            }
            if (cmode == 0u && !quant && (es == 4u || es == 2u) &&
                src0->nb[0] == es && src1->nb[0] == es && node->nb[0] == es) {
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(src0->data);
                const uintptr_t p1 = reinterpret_cast<uintptr_t>(src1->data);
                const uintptr_t pd = reinterpret_cast<uintptr_t>(node->data);
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const uint64_t nb_or = src0->nb[1] | src0->nb[2] | src0->nb[3] |
                                       src1->nb[1] | src1->nb[2] | src1->nb[3] |
                                       node->nb[1] | node->nb[2] | node->nb[3];
                if (es == 4u && rows > 0 && rows <= 0xffffffffULL &&
                    ((p0 | p1 | pd) & 3u) == 0u && (nb_or & 3u) == 0u) {
                    cmode = 5u;
                    cgx = grid_for((d_ne0_units + 3u) >> 2, 256u); cgy = static_cast<uint32_t>(rows); cgz = 1u;
                } else if (((p0 | p1 | pd) & (es - 1u)) == 0 && rows > 0 && rows <= 0xffffffffULL &&
                    (nb_or & (es - 1u)) == 0) {
                    cmode = (es == 4u) ? 1u : 2u;
                    cgx = grid_for(d_ne0_units, 256); cgy = static_cast<uint32_t>(rows); cgz = 1u;
                }
            }
            if (cmode == 5u) {
                static const bool no_concat_flat = (std::getenv("GGML_KFD_NO_CONCAT_FLAT") != nullptr);
                const bool elem_dbg = kfd_config().elem_dbg;
                const uint32_t n4_c = (d_ne0_units + 3u) >> 2;
                const uint64_t rows_c = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const bool use_flat = !no_concat_flat && n4_c > 0u && n4_c < 256u &&
                                      rows_c > 1ULL && (rows_c * n4_c) <= 0xffffffffULL;
                if (__builtin_expect(elem_dbg, 0)) {
                    static std::atomic<uint32_t> dbg_cc{0u};
                    if (dbg_cc.fetch_add(1u, std::memory_order_relaxed) < 32u) {
                        std::fprintf(stderr, "[elem-cc] flat=%d dim=%u split=%u d_ne0=%u ne=(%u,%u,%u) n4=%u rows=%llu\n",
                                     use_flat ? 1 : 0, static_cast<uint32_t>(dim), split_at, d_ne0_units,
                                     ne1, ne2, ne3, n4_c, (unsigned long long)rows_c);
                        std::fflush(stderr);
                    }
                }
                if (use_flat) {
                    ArgBuf args;
                    args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
                    args.u32(static_cast<uint32_t>(dim));
                    args.u32(split_at);
                    args.u32(d_ne0_units); args.u32(ne1); args.u32(ne2); args.u32(ne3); args.u32(n4_c);
                    args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                    args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
                    args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                    return launch_args_static(runtime, "k_concat_contig0_u32x4_flat",
                                              grid_for(rows_c * n4_c, 256u), 1, 1, 256, 1, 1, args);
                }
                ArgBuf args;
                args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
                args.u32(static_cast<uint32_t>(dim));
                args.u32(split_at);
                args.u32(d_ne0_units); args.u32(ne1); args.u32(ne2); args.u32(ne3);
                args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
                args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                return launch_args_static(runtime, "k_concat_contig0_u32x4", cgx, cgy, cgz, 256, 1, 1, args);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(dim));
            args.u32(split_at);
            args.u32(d_ne0_units); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(es);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(cmode);
            return launch_args(runtime, "k_concat_generic", cgx, cgy, cgz, 256, 1, 1, args);
        }
        default:
            return false;
    }
}


} // namespace kfd_backend
