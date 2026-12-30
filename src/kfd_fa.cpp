#include "kfd_internal.h"
#include "kfd_kernel_abi.h"

namespace kfd_backend {

// Wave 36a: ABI parity checks for the 10 new q8_0/q4_0 KV-cache kernels
static_assert(kfd_abi::k_fa_dec_wmma512_q8_0_nargs == kfd_abi::k_fa_dec_wmma512_f16_nargs &&
              kfd_abi::k_fa_dec_wmma512_q8_0_bytes == kfd_abi::k_fa_dec_wmma512_f16_bytes &&
              kfd_abi::k_fa_dec_wmma512_q4_0_nargs == kfd_abi::k_fa_dec_wmma512_f16_nargs &&
              kfd_abi::k_fa_dec_wmma512_q4_0_bytes == kfd_abi::k_fa_dec_wmma512_f16_bytes &&
              kfd_abi::k_fa_dec_wmma128_q8_0_nargs == kfd_abi::k_fa_dec_wmma128_f16_nargs &&
              kfd_abi::k_fa_dec_wmma128_q8_0_bytes == kfd_abi::k_fa_dec_wmma128_f16_bytes &&
              kfd_abi::k_fa_dec_wmma128_q4_0_nargs == kfd_abi::k_fa_dec_wmma128_f16_nargs &&
              kfd_abi::k_fa_dec_wmma128_q4_0_bytes == kfd_abi::k_fa_dec_wmma128_f16_bytes &&
              kfd_abi::k_fa_wmma64_q8_0_nargs == kfd_abi::k_fa_wmma64_f16_nargs &&
              kfd_abi::k_fa_wmma64_q8_0_bytes == kfd_abi::k_fa_wmma64_f16_bytes &&
              kfd_abi::k_fa_wmma64_q4_0_nargs == kfd_abi::k_fa_wmma64_f16_nargs &&
              kfd_abi::k_fa_wmma64_q4_0_bytes == kfd_abi::k_fa_wmma64_f16_bytes &&
              kfd_abi::k_fa_sp256_q8_0_nargs == kfd_abi::k_fa_sp256_f16_nargs &&
              kfd_abi::k_fa_sp256_q8_0_bytes == kfd_abi::k_fa_sp256_f16_bytes &&
              kfd_abi::k_fa_sp256_q4_0_nargs == kfd_abi::k_fa_sp256_f16_nargs &&
              kfd_abi::k_fa_sp256_q4_0_bytes == kfd_abi::k_fa_sp256_f16_bytes &&
              kfd_abi::k_fa_sp256_bc16_q8_0_nargs == kfd_abi::k_fa_sp256_bc16_f16_nargs &&
              kfd_abi::k_fa_sp256_bc16_q8_0_bytes == kfd_abi::k_fa_sp256_bc16_f16_bytes &&
              kfd_abi::k_fa_sp256_bc16_q4_0_nargs == kfd_abi::k_fa_sp256_bc16_f16_nargs &&
              kfd_abi::k_fa_sp256_bc16_q4_0_bytes == kfd_abi::k_fa_sp256_bc16_f16_bytes &&
              kfd_abi::k_fa_dec_anykv_d256_nargs == kfd_abi::k_fa_wmma64_f16_nargs + 1u &&
              kfd_abi::k_fa_dec_anykv_d256_bytes == kfd_abi::k_fa_wmma64_f16_bytes + 4u &&
              kfd_abi::k_fa_dec_anykv_d512_nargs == kfd_abi::k_fa_wmma64_f16_nargs + 1u &&
              kfd_abi::k_fa_dec_anykv_d512_bytes == kfd_abi::k_fa_wmma64_f16_bytes + 4u &&
              kfd_abi::k_fa_wmma_anykv_128_nargs == kfd_abi::k_fa_wmma128_f16_nargs + 1u &&
              kfd_abi::k_fa_wmma_anykv_128_bytes == kfd_abi::k_fa_wmma128_f16_bytes + 4u &&
              kfd_abi::k_fa_wmma_anykv_256_nargs == kfd_abi::k_fa_wmma256_f16_nargs + 1u &&
              kfd_abi::k_fa_wmma_anykv_256_bytes == kfd_abi::k_fa_wmma256_f16_bytes + 4u &&
              kfd_abi::k_fa_wmma_anykv_512_nargs == kfd_abi::k_fa_wmma512_f16_nargs + 1u &&
              kfd_abi::k_fa_wmma_anykv_512_bytes == kfd_abi::k_fa_wmma512_f16_bytes + 4u &&
              kfd_abi::k_fa_dec_anykv_dyn_nargs == kfd_abi::k_fa_dec_anykv_d512_nargs &&
              kfd_abi::k_fa_dec_anykv_dyn_bytes == kfd_abi::k_fa_dec_anykv_d512_bytes &&
              kfd_abi::k_fa_wmma_anykv_dyn_nargs == kfd_abi::k_fa_wmma_anykv_512_nargs &&
              kfd_abi::k_fa_wmma_anykv_dyn_bytes == kfd_abi::k_fa_wmma_anykv_512_bytes,
              "q8_0/q4_0/anykv/dyn FA ABI mismatch");

bool launch_fa_reduce(KfdRuntime& runtime, void* scratch, const ggml_tensor* sinks,
                             const ggml_tensor* node, FaGateOpt* fa_gate,
                             uint32_t dv_fa, uint32_t n_q, uint32_t n_h, uint32_t n_batch,
                             uint32_t split, uint64_t rows_total, bool vbatch_d) {
    if (!runtime.barrier()) return false;
    if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
    const uint32_t gy = (dv_fa + 63u) / 64u;
    ArgBuf rargs;
    rargs.ptr(scratch);
    rargs.ptr(sinks ? sinks->data : nullptr);
    rargs.ptr(fa_gate ? fa_gate->gate->data : nullptr);
    rargs.ptr(fa_gate ? fa_gate->out->data : node->data);
    rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
    rargs.u32(split); rargs.u32(fa_gate ? fa_gate->umode : 0u);
    rargs.u64(fa_gate ? fa_gate->g_nb1 : 0u);
    rargs.u64(fa_gate ? fa_gate->g_nb2 : 0u);
    rargs.u64(fa_gate ? (vbatch_d ? fa_gate->g_nb2 : fa_gate->g_nb3) : 0u);
    rargs.u64(fa_gate ? fa_gate->d_nb1 : node->nb[1]);
    rargs.u64(fa_gate ? fa_gate->d_nb2 : node->nb[2]);
    rargs.u64(fa_gate ? (vbatch_d ? fa_gate->d_nb2 : fa_gate->d_nb3) : (vbatch_d ? node->nb[2] : node->nb[3]));
    rargs.u32(0u); // op=0: reduce
    if (!launch_args_static(runtime, "k_fa_reduce",
                            static_cast<uint32_t>(rows_total), gy, 1, 128, 1, 1, rargs)) return false;
    if (fa_gate) fa_gate->applied = true;
    return true;
}

static inline void kfd_choose_split_kv(
    uint64_t base_wgs, uint32_t n_cols, uint32_t min_chunk,
    uint32_t target_wgs, uint32_t align_cols, bool prefer_floor,
    uint32_t& out_split, uint32_t& out_chunk) {
    out_split = 1u;
    out_chunk = n_cols;
    if (base_wgs == 0 || base_wgs >= target_wgs || n_cols <= min_chunk) return;
    uint64_t want = prefer_floor ? (target_wgs / base_wgs) : ((target_wgs + base_wgs - 1u) / base_wgs);
    const uint32_t max_split = std::min<uint32_t>(128u, (n_cols + min_chunk - 1u) / min_chunk);
    if (want > max_split) want = max_split;
    if (want <= 1u) return;

    auto eval_split = [&](uint32_t s, uint32_t& ch_out, uint32_t& eff_s_out) {
        uint32_t ch = (n_cols + s - 1u) / s;
        if (align_cols > 1u && n_cols >= 256u) {
            ch = (ch + align_cols - 1u) & ~(align_cols - 1u);
        }
        ch_out = ch;
        eff_s_out = (n_cols + ch - 1u) / ch;
    };

    uint32_t best_ch = n_cols, best_s = 1u;
    eval_split(static_cast<uint32_t>(want), best_ch, best_s);

    // For d >= 1024, snap grid = base_wgs * eff_s to a multiple of 40 CUs to avoid nearly-empty tail waves.
    if (n_cols >= 1024u && best_s > 1u && ((base_wgs * best_s) % 40u) != 0u) {
        uint64_t g = base_wgs, b40 = 40u;
        while (b40 != 0u) { uint64_t t = g % b40; g = b40; b40 = t; }
        const uint32_t s_step = static_cast<uint32_t>(40u / g);
        if (s_step > 0u && s_step <= max_split) {
            const uint32_t s_lo = (best_s / s_step) * s_step;
            const uint32_t s_hi = std::min<uint32_t>(max_split, s_lo + s_step);
            uint32_t cand_ch = 0u, cand_s = 0u;
            bool picked = false;
            if (s_hi > 1u && s_hi <= 128u && base_wgs * s_hi <= static_cast<uint64_t>(target_wgs) + 40u) {
                eval_split(s_hi, cand_ch, cand_s);
                if (((base_wgs * cand_s) % 40u) == 0u && cand_s > 1u) {
                    best_ch = cand_ch; best_s = cand_s; picked = true;
                }
            }
            if (!picked && s_lo > 1u && base_wgs * s_lo >= 40u) {
                eval_split(s_lo, cand_ch, cand_s);
                if (((base_wgs * cand_s) % 40u) == 0u && cand_s > 1u) {
                    best_ch = cand_ch; best_s = cand_s;
                }
            }
        }
    }
    out_split = best_s;
    out_chunk = best_ch;
}

bool launch_fa_pack_q_f16_d256(KfdRuntime& runtime, const void* q_data, void* q_f16_ptr,
                                      uint32_t dk_fa, uint32_t q_dpad, uint32_t n_q, uint32_t n_h,
                                      uint32_t k_h, uint32_t n_batch,
                                      uint64_t q_nb1, uint64_t q_nb2, uint64_t q_nb3, uint64_t total_g8) {
    ArgBuf qargs;
    qargs.ptr(q_data); qargs.ptr(nullptr); qargs.ptr(nullptr); qargs.ptr(q_f16_ptr);
    qargs.u32(dk_fa); qargs.u32(n_q); qargs.u32(n_h); qargs.u32(n_batch);
    qargs.u32(q_dpad); qargs.u32(k_h);
    qargs.u64(0u); qargs.u64(0u); qargs.u64(0u);
    qargs.u64(q_nb1); qargs.u64(q_nb2); qargs.u64(q_nb3);
    qargs.u32(1u); // op=1: pack_q_f16_d256
    return launch_args_static(runtime, "k_fa_reduce", grid_for(total_g8, 256u), 1, 1, 256, 1, 1, qargs);
}

bool launch_topk_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, const TopkOpArgs& c) {
    ArgBuf a;
    if (c.op == 0u) {
        // k_top_k_rows_single (36 args)
        a.ptr(c.p[0]); a.ptr(c.p[1]); a.ptr(c.p[2]); a.ptr(c.p[3]); a.ptr(c.dst);
        for (int i = 0; i < 14; ++i) a.u32(c.a[i]);
        for (int i = 0; i < 17; ++i) a.u64(c.nb[i]);
        return launch_args(rt, "k_top_k_rows_single", gx, gy, gz, bx, 1, 1, a);
    }
    if (c.op >= 1u && c.op <= 4u) {
        // k_top_k_rows_grouped (32 args)
        a.ptr(c.p[0]); a.ptr(c.p[1]); a.ptr(c.p[2]); a.ptr(c.p[3]); a.ptr(c.dst);
        for (int i = 0; i < 13; ++i) a.u32(c.a[i]);
        a.u64(c.nb[0]); a.u64(c.nb[1]);
        a.u32(c.a[13]);
        a.u64(c.nb[2]); a.u64(c.nb[3]);
        a.u32(c.a[14]); a.u32(c.a[15]); a.u32(c.a[16]);
        a.u64(c.nb[4]); a.u64(c.nb[5]);
        a.u32(c.a[17]);
        a.u64(c.nb[6]); a.u64(c.nb[7]);
        a.u32(c.op - 1u);
        return launch_args_static(rt, "k_top_k_rows_grouped", gx, gy, gz, bx, 1, 1, a);
    }
    if (c.op == 5u || c.op == 6u) {
        // k_topk_radix_f32 (13 args)
        a.ptr(c.p[0]); a.ptr(c.dst);
        a.u32(c.a[0]); a.u32(c.a[1]); a.u32(c.a[2]); a.u32(c.a[3]);
        for (int i = 0; i < 6; ++i) a.u64(c.nb[i]);
        a.u32(c.op == 6u ? 1u : 0u);
        return launch_args_static(rt, "k_topk_radix_f32", gx, gy, gz, bx, 1, 1, a);
    }
    // k_top_k_mask (44 args): op==7 generic, op==8 fast_vec
    if (c.op == 8u) {
        a.ptr(c.p[0]); a.ptr(c.p[1]); a.ptr(c.p[2]); a.ptr(c.p[0]); a.ptr(c.p[0]); a.ptr(c.dst);
        a.u32(c.a[0]); a.u32(c.a[1]);
        a.u32(c.a[3]); a.u32(c.a[4]); a.u32(c.a[5]);
        a.u32(c.a[6]); a.u32(c.a[7]); a.u32(c.a[8]);
        a.u32(c.a[9]); a.u32(0u); a.u32(c.a[10]); a.u32(0u);
        a.u32(c.a[11]); a.u32(0u); a.u32(0u);
        a.u64(c.nb[0]); a.u64(c.nb[1]); a.u64(c.nb[2]);
        a.u64(c.nb[3]); a.u64(c.nb[4]); a.u64(c.nb[5]);
        a.u64(0u); a.u64(c.nb[6]); a.u64(c.nb[7]); a.u64(c.nb[8]);
        a.u64(0u); a.u64(c.nb[9]); a.u64(c.nb[10]); a.u64(c.nb[11]);
        a.u64(0u); a.u64(0u);
        a.u64(0u); a.u64(0u); a.u64(0u); a.u64(0u);
        a.u32(c.a[2]); a.u32(c.a[12]); a.u32(1u);
        return launch_args_static(rt, "k_top_k_mask", gx, gy, gz, bx, 1, 1, a);
    }
    a.ptr(c.p[0]); a.ptr(c.p[1]); a.ptr(c.p[2]); a.ptr(c.p[3]); a.ptr(c.p[4]); a.ptr(c.dst);
    for (int i = 0; i < 15; ++i) a.u32(c.a[i]);
    for (int i = 0; i < 20; ++i) a.u64(c.nb[i]);
    a.u32(0u); a.u32(0u); a.u32(0u);
    return launch_args(rt, "k_top_k_mask", gx, gy, gz, bx, 1, 1, a);
}

bool launch_ssm_conv_op(KfdRuntime& rt, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                               const void* src, const void* coef, void* dst,
                               uint32_t type, uint32_t nc, uint32_t nr, uint32_t nt, uint32_t ns,
                               uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2,
                               uint64_t c_nb0, uint64_t c_nb1,
                               uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint32_t mode) {
    ArgBuf a;
    a.ptr(src); a.ptr(coef); a.ptr(dst);
    a.u32(type); a.u32(nc); a.u32(nr); a.u32(nt); a.u32(ns);
    a.u64(s_nb0); a.u64(s_nb1); a.u64(s_nb2);
    a.u64(c_nb0); a.u64(c_nb1);
    a.u64(d_nb0); a.u64(d_nb1); a.u64(d_nb2);
    a.u32(mode);
    return launch_args(rt, "k_ssm_conv", gx, gy, gz, bx, 1, 1, a);
}

bool launch_recurrent_op(KfdRuntime& rt, uint32_t gx, uint32_t bx,
                                const void* p0, const void* p1, const void* p2, const void* p3,
                                const void* p4, const void* p5, const void* state_in, void* dst,
                                uint32_t S, uint32_t H, uint32_t T, uint32_t ns, uint32_t tseq,
                                float scale, uint32_t op, uint32_t mode) {
    ArgBuf a;
    a.ptr(p0); a.ptr(p1); a.ptr(p2); a.ptr(p3); a.ptr(p4); a.ptr(p5); a.ptr(state_in); a.ptr(dst);
    a.u32(S); a.u32(H); a.u32(T); a.u32(ns); a.u32(tseq);
    a.f32(scale); a.u32(op); a.u32(mode);
    return launch_args(rt, "k_recurrent_f32", gx, 1, 1, bx, 1, 1, a);
}

bool launch_gdn_unified(KfdRuntime& rt, uint32_t gx, uint32_t bx,
                               const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                               const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state,
                               const ggml_tensor* pk, const ggml_tensor* pv, const ggml_tensor* pgb, const ggml_tensor* nrep,
                               void* dst, void* state_dst,
                               uint32_t qkv_type, uint32_t S, uint32_t H, uint32_t nt, uint32_t ns, uint32_t K,
                               uint32_t kda, uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                               int32_t n_pend, uint32_t keep, uint32_t has_replay,
                               float q_eps, float q_sc, float k_eps, float k_sc,
                               uint32_t kfd_slc, uint32_t fast_mode, int qid) {
    auto launch_q = [&](const char* name, uint32_t lx, uint32_t ly, uint32_t lz,
                        uint32_t lbx, uint32_t lby, uint32_t lbz, const ArgBuf& args) -> bool {
        return (qid != 0) ? rt.launch_on(qid, name, lx, ly, lz, lbx, lby, lbz, args.data, args.size)
                          : launch_args_static(rt, name, lx, ly, lz, lbx, lby, lbz, args);
    };
    if (fast_mode != 0u) {
        // k_gated_delta_net_fast (37 args): 0=s128, 1=s64, 2=s64_kda, 3=s128_kda (bits 8..23 = s128 pad/4D flags)
        const uint32_t fm = ((fast_mode & 7u) == 4u) ? (fast_mode & ~7u) : fast_mode;
        ArgBuf a;
        a.ptr(q->data); a.ptr(k->data); a.ptr(v->data);
        a.ptr(g->data); a.ptr(beta->data); a.ptr(state->data);
        a.ptr(dst); a.ptr(state_dst);
        a.u32(H); a.u32(nt); a.u32(ns); a.u32(neq1); a.u32(nek1); a.u32(rq3); a.u32(rk3);
        a.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
        a.u64(q->nb[1]); a.u64(q->nb[2]); a.u64(q->nb[3]);
        a.u64(k->nb[1]); a.u64(k->nb[2]); a.u64(k->nb[3]);
        a.u64(v->nb[1]); a.u64(v->nb[2]); a.u64(v->nb[3]);
        a.u64(g->nb[1]); a.u64(g->nb[2]); a.u64(g->nb[3]);
        a.u64(beta->nb[1]); a.u64(beta->nb[2]); a.u64(beta->nb[3]);
        a.f32(q_eps); a.f32(q_sc); a.f32(k_eps); a.f32(k_sc);
        a.u32(kfd_slc); a.u32(fm);
        // Fast 2-WG/head double-buffered GDP path for S_k=128, v_valid=64, r=3, 4D K/V, out_v_only & out_q_only
        static const bool no_gdp_fast = (std::getenv("GGML_KFD_NO_GDP_FAST") != nullptr);
        const uint32_t v_valid_f = (fast_mode >> 8) & 0xffu;
        const uint32_t r_eff_f   = (fast_mode >> 16) & 0xfu;
        const bool out_v_only_f  = ((fast_mode >> 20) & 1u) != 0u;
        const bool out_q_only_f  = ((fast_mode >> 21) & 1u) != 0u;
        const bool k4d_f         = ((fast_mode >> 22) & 1u) != 0u;
        const bool v4d_f         = ((fast_mode >> 23) & 1u) != 0u;
        if (!no_gdp_fast && (fm & 7u) == 0u && v_valid_f == 64u && r_eff_f == 3u &&
            out_v_only_f && out_q_only_f && k4d_f && v4d_f && ns == 1u &&
            nt >= 12u && (nt % 3u) == 0u &&
            aligned16(q->data) && aligned16(k->data) && aligned16(v->data) && aligned16(state->data) &&
            ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[1] | k->nb[2] | k->nb[3] | v->nb[1] | v->nb[2] | v->nb[3]) & 15u) == 0u) {
            static const bool no_gdp_asm = []() {
                const char* e = std::getenv("GGML_KFD_NO_GDP_ASM");
                return e != nullptr && std::strcmp(e, "0") != 0;
            }();
            const char* gdp_kn = no_gdp_asm ? "k_gdp_r3_v64_s128" : "k_gdp_r3_v64_s128_asm";
            return launch_q(gdp_kn, 2u, H, ns, 128u, 1, 1, a);
        }
        return launch_q("k_gated_delta_net_fast", gx, 1, 1, bx, 1, 1, a);
    }
    const void* dummy = q->data;
    ArgBuf a;
    a.ptr(q->data); a.ptr(k->data); a.ptr(v->data);
    a.ptr(g->data); a.ptr(beta->data); a.ptr(state->data);
    a.ptr(pk ? pk->data : dummy); a.ptr(pv ? pv->data : dummy);
    a.ptr(pgb ? pgb->data : dummy); a.ptr(nrep ? nrep->data : dummy);
    a.ptr(dst); a.ptr(state_dst);
    a.u32(qkv_type); a.u32(S); a.u32(H); a.u32(nt); a.u32(ns); a.u32(K);
    a.u32(kda); a.u32(neq1); a.u32(nek1); a.u32(rq3); a.u32(rk3);
    a.i32(n_pend); a.u32(keep); a.u32(has_replay);
    a.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
    a.u64(q->nb[1]); a.u64(q->nb[2]); a.u64(q->nb[3]);
    a.u64(k->nb[1]); a.u64(k->nb[2]); a.u64(k->nb[3]);
    a.u64(v->nb[1]); a.u64(v->nb[2]); a.u64(v->nb[3]);
    a.u64(g->nb[1]); a.u64(g->nb[2]); a.u64(g->nb[3]);
    a.u64(beta->nb[1]); a.u64(beta->nb[2]); a.u64(beta->nb[3]);
    a.u64(pk ? pk->nb[1] : 0u); a.u64(pk ? pk->nb[2] : 0u); a.u64(pk ? pk->nb[3] : 0u);
    a.u64(pv ? pv->nb[1] : 0u); a.u64(pv ? pv->nb[2] : 0u); a.u64(pv ? pv->nb[3] : 0u);
    a.u64(pgb ? pgb->nb[1] : 0u); a.u64(pgb ? pgb->nb[2] : 0u); a.u64(pgb ? pgb->nb[3] : 0u);
    return launch_q("k_gated_delta_net", gx, 1, 1, bx, 1, 1, a);
}

bool launch_gdn_wmma_c64(KfdRuntime& rt, KfdRegistry* registry,
                         const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                         const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state,
                         void* dst, void* state_dst,
                         uint32_t H, uint32_t nt, uint32_t ns, uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                         float q_eps, float q_sc, float k_eps, float k_sc,
                         uint32_t kfd_slc, uint32_t fast_mode, int qid) {
    const bool no_gdn_wmma = (std::getenv("GGML_KFD_NO_GDN_WMMA") != nullptr) ||
                             kfd_config().deterministic;
    static const bool use_bt16_env = []() -> bool {
        const char* e = std::getenv("GGML_KFD_GDN_BT16");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    static const bool no_bt16_split = (std::getenv("GGML_KFD_NO_BT16_SPLIT") != nullptr);
    const uint32_t v_valid = (fast_mode >> 8) & 0xffu;
    const uint32_t q_pad_r = (fast_mode >> 16) & 0xfu;
    const uint32_t fm = ((fast_mode & 7u) == 4u) ? (fast_mode & ~7u) : fast_mode;
    if (no_gdn_wmma || !registry || nt < 16u || nek1 == 0u || (H % nek1) != 0u ||
        v_valid != 0u || q_pad_r > 1u) return false;
    const bool use_bt16 = use_bt16_env && (fm == 0u);
    if (qid != 0 && (!use_bt16 || no_bt16_split)) return false;
    if (!use_bt16 && nt < 128u) return false;
    void* A_buf = nullptr;
    if (!use_bt16) {
        const size_t A_bytes = static_cast<size_t>(ns) * static_cast<size_t>(H) * static_cast<size_t>(nt) * 64u * sizeof(uint16_t);
        A_buf = registry->ensure_scratch(A_bytes);
        if (!A_buf) return false;
    }
    auto launch_q = [&](const char* name, uint32_t lx, uint32_t ly, uint32_t lz,
                        uint32_t lbx, uint32_t lby, uint32_t lbz, const ArgBuf& args) -> bool {
        return (qid != 0) ? rt.launch_on(qid, name, lx, ly, lz, lbx, lby, lbz, args.data, args.size)
                          : launch_args_static(rt, name, lx, ly, lz, lbx, lby, lbz, args);
    };
    auto run_wmma_c64 = [&](void* cur_state_dst) -> bool {
        if (!use_bt16) {
            ArgBuf a1;
            a1.ptr(k->data); a1.ptr(g->data); a1.ptr(beta->data); a1.ptr(A_buf);
            a1.u32(H); a1.u32(nt); a1.u32(ns); a1.u32(nek1); a1.u32(rk3);
            a1.u64(k->nb[1]); a1.u64(k->nb[2]); a1.u64(k->nb[3]);
            a1.u64(g->nb[1]); a1.u64(g->nb[2]); a1.u64(g->nb[3]);
            a1.u64(beta->nb[1]); a1.u64(beta->nb[2]); a1.u64(beta->nb[3]);
            a1.f32(k_eps); a1.f32(k_sc); a1.u32(fm);
            if (!launch_q("k_gdn_kkt_solve_c64", (nt + 63u) / 64u, nek1, ns, 128, 1, 1, a1)) return false;
            if (!((qid != 0) ? rt.barrier_on(qid) : rt.barrier())) return false;
        }
        ArgBuf a2;
        a2.ptr(q->data); a2.ptr(k->data); a2.ptr(v->data);
        a2.ptr(g->data); a2.ptr(beta->data); a2.ptr(state->data);
        a2.ptr(dst); a2.ptr(cur_state_dst); a2.ptr(use_bt16 ? nullptr : A_buf);
        a2.u32(H); a2.u32(nt); a2.u32(ns); a2.u32(neq1); a2.u32(nek1); a2.u32(rq3); a2.u32(rk3);
        a2.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
        a2.u64(q->nb[1]); a2.u64(q->nb[2]); a2.u64(q->nb[3]);
        a2.u64(k->nb[1]); a2.u64(k->nb[2]); a2.u64(k->nb[3]);
        a2.u64(v->nb[1]); a2.u64(v->nb[2]); a2.u64(v->nb[3]);
        a2.u64(g->nb[1]); a2.u64(g->nb[2]); a2.u64(g->nb[3]);
        a2.u64(beta->nb[1]); a2.u64(beta->nb[2]); a2.u64(beta->nb[3]);
        a2.f32(q_eps); a2.f32(q_sc); a2.f32(k_eps); a2.f32(k_sc);
        a2.u32(kfd_slc); a2.u32(use_bt16 ? (fm | (1u << 24)) : fm);
        if (use_bt16 && !no_bt16_split) {
            return launch_q("k_gdn_bt16_s128", 1u, H, ns, 256, 1, 1, a2);
        }
        return launch_q("k_gdn_chunk_scan_c64", use_bt16 ? 1u : 2u, H, ns, 256, 1, 1, a2);
    };

    const KfdTuneKey gdn_key{TUNE_GDN_PATH, use_bt16 ? 1u : 0u, nt, H, ns};
    if (kfd_autotune_select(gdn_key, 0, 2) == 1) return false; // caller falls back to k_gated_delta_net_fast
    return run_wmma_c64(state_dst);
}

bool kfd_gdn_tree_wy_verify(KfdRuntime& rt,
                            const void* q, const void* k, const void* v,
                            const void* g, const void* beta, const void* state_in,
                            const int32_t* parent, const uint64_t* anc_mask,
                            void* dst, void* u_out, void* k_norm_out, void* g_out,
                            uint64_t state_seq_stride_floats,
                            uint64_t q_nb1, uint64_t q_nb2, uint64_t q_nb3,
                            uint64_t k_nb1, uint64_t k_nb2, uint64_t k_nb3,
                            uint64_t v_nb1, uint64_t v_nb2, uint64_t v_nb3,
                            uint64_t g_nb1, uint64_t g_nb2, uint64_t g_nb3,
                            uint64_t b_nb1, uint64_t b_nb2, uint64_t b_nb3,
                            uint32_t H, uint32_t B, uint32_t ns,
                            uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                            float q_eps, float q_sc, float k_eps, float k_sc,
                            uint32_t flags, int qid) {
    static_assert(kfd_abi::k_gdn_tree_wy_verify_nargs == 40u);
    static_assert(kfd_abi::k_gdn_tree_wy_verify_bytes == 272u);
    if (!q || !k || !v || !g || !beta || !state_in || !parent || !anc_mask || !dst || !u_out) return false;
    if (B == 0u || B > 32u || H == 0u || ns == 0u || neq1 == 0u || nek1 == 0u ||
        (H % nek1) != 0u || rq3 == 0u || rk3 == 0u) return false;
    if (!aligned16(state_in) || (k_norm_out && !aligned16(k_norm_out))) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
          reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(g) |
          reinterpret_cast<uintptr_t>(beta) | reinterpret_cast<uintptr_t>(parent) |
          reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(u_out)) & 3u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(anc_mask) & 7u) != 0u) return false;

    ArgBuf a;
    a.ptr(q); a.ptr(k); a.ptr(v); a.ptr(g); a.ptr(beta); a.ptr(state_in);
    a.ptr(parent); a.ptr(anc_mask); a.ptr(dst); a.ptr(u_out); a.ptr(k_norm_out); a.ptr(g_out);
    a.u64(state_seq_stride_floats);
    a.u64(q_nb1); a.u64(q_nb2); a.u64(q_nb3);
    a.u64(k_nb1); a.u64(k_nb2); a.u64(k_nb3);
    a.u64(v_nb1); a.u64(v_nb2); a.u64(v_nb3);
    a.u64(g_nb1); a.u64(g_nb2); a.u64(g_nb3);
    a.u64(b_nb1); a.u64(b_nb2); a.u64(b_nb3);
    a.u32(H); a.u32(B); a.u32(ns);
    a.u32(neq1); a.u32(nek1); a.u32(rq3); a.u32(rk3);
    a.f32(q_eps); a.f32(q_sc); a.f32(k_eps); a.f32(k_sc);
    a.u32(flags);
    if (a.size != kfd_abi::k_gdn_tree_wy_verify_bytes) return false;
    return (qid != 0)
        ? rt.launch_on(qid, "k_gdn_tree_wy_verify", 4u, H, ns, 128u, 1u, 1u, a.data, a.size)
        : launch_args_static(rt, "k_gdn_tree_wy_verify", 4u, H, ns, 128u, 1u, 1u, a);
}

bool kfd_gdn_tree_commit(KfdRuntime& rt,
                         const void* state_in, void* state_out,
                         const void* u_buf, const void* k_norm_buf, const void* g_buf,
                         const int32_t* path_ids,
                         uint64_t state_seq_stride_floats,
                         uint32_t H, uint32_t B, uint32_t ns, uint32_t nek1,
                         uint32_t path_len, uint32_t flags, int qid) {
    static_assert(kfd_abi::k_gdn_tree_commit_nargs == 13u);
    static_assert(kfd_abi::k_gdn_tree_commit_bytes == 80u);
    if (!state_in || !state_out || !u_buf || !k_norm_buf || !g_buf) {
        std::fprintf(stderr, "[kfd-tree] gdn_commit fail: null ptr in=%p out=%p u=%p kn=%p g=%p\n",
                     state_in, state_out, u_buf, k_norm_buf, g_buf);
        return false;
    }
    if (path_len > 0u && !path_ids) {
        std::fprintf(stderr, "[kfd-tree] gdn_commit fail: null path_ids path_len=%u\n", path_len);
        return false;
    }
    if (B == 0u || B > 32u || path_len > B || H == 0u || ns == 0u || nek1 == 0u || (H % nek1) != 0u) {
        std::fprintf(stderr, "[kfd-tree] gdn_commit fail: bad dims B=%u path_len=%u H=%u ns=%u nek1=%u\n",
                     B, path_len, H, ns, nek1);
        return false;
    }
    if (!aligned16(state_in) || !aligned16(state_out) || !aligned16(k_norm_buf)) {
        std::fprintf(stderr, "[kfd-tree] gdn_commit fail: unaligned in=%p out=%p kn=%p\n",
                     state_in, state_out, k_norm_buf);
        return false;
    }

    ArgBuf a;
    a.ptr(state_in); a.ptr(state_out); a.ptr(u_buf); a.ptr(k_norm_buf); a.ptr(g_buf); a.ptr(path_ids);
    a.u64(state_seq_stride_floats);
    a.u32(H); a.u32(B); a.u32(ns); a.u32(nek1); a.u32(path_len); a.u32(flags);
    if (a.size != kfd_abi::k_gdn_tree_commit_bytes) return false;
    return (qid != 0)
        ? rt.launch_on(qid, "k_gdn_tree_commit", 8u, H, ns, 128u, 1u, 1u, a.data, a.size)
        : launch_args_static(rt, "k_gdn_tree_commit", 8u, H, ns, 128u, 1u, 1u, a);
}


bool dispatch_fa_back_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    switch (node->op) {
        case GGML_OP_FLASH_ATTN_BACK: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* dgrad = node->src[3];
            const uint32_t D = static_cast<uint32_t>(q->ne[0]);
            const uint32_t N = static_cast<uint32_t>(q->ne[1]);
            const uint32_t M = static_cast<uint32_t>(k->ne[1]);
            const uint32_t P = M - N;
            const uint32_t n_qh = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_kh = static_cast<uint32_t>(k->ne[2]);
            const uint32_t n_batch = static_cast<uint32_t>(q->ne[3]);
            const uint32_t masked = op_i32(node, 0) != 0 ? 1u : 0u;
            const uint64_t n_elem_out = static_cast<uint64_t>(ggml_nelements(node));
            if (n_elem_out > 0xffffffffULL) return false;
            if (n_elem_out != 0) {
                if (!launch_fill_f32(runtime, node->data, 0.0f, static_cast<uint32_t>(n_elem_out))) return false;
                if (!runtime.barrier()) return false;
            }
            const uint64_t elem_q = static_cast<uint64_t>(ggml_nelements(q));
            const uint64_t elem_k = static_cast<uint64_t>(ggml_nelements(k));
            const uint64_t off_k = GGML_PAD(elem_q * 4u, GGML_MEM_ALIGN);
            const uint64_t off_v = off_k + GGML_PAD(elem_k * 4u, GGML_MEM_ALIGN);
            const uint64_t scratch_bytes = static_cast<uint64_t>(n_kh) * n_batch * 2u * M * 4u;
            void * scratch = registry->ensure_scratch(static_cast<size_t>(scratch_bytes));
            if (!scratch) return false;
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(v->data); args.ptr(dgrad->data);
            args.ptr(node->data); args.ptr(scratch);
            args.u32(D); args.u32(N); args.u32(P); args.u32(M);
            args.u32(n_qh); args.u32(n_kh); args.u32(n_batch); args.u32(masked);
            args.f32(1.0f / std::sqrt(static_cast<float>(D)));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[1]); args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(v->nb[1]); args.u64(v->nb[2]); args.u64(v->nb[3]);
            args.u64(dgrad->nb[1]); args.u64(dgrad->nb[2]); args.u64(dgrad->nb[3]);
            args.u64(off_k); args.u64(off_v);
            return launch_args(runtime, "k_flash_attn_back_f32", n_kh * n_batch, 1, 1, 32, 1, 1, args);
        }
        default: return false;
    }
}
bool dispatch_fa_ext_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, FaGateOpt* fa_gate, const FaSparseOpt* fa_sparse) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    switch (node->op) {
        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* mask = node->src[3];
            const ggml_tensor* sinks = node->src[4];
            const ggml_tensor* kv_rows = node->src[5];
            const ggml_tensor* bias = node->src[6];
            const ggml_tensor* bias_idxs = node->src[7];
            const uint32_t n_q = static_cast<uint32_t>(q->ne[1]);
            const uint32_t n_h = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_batch = static_cast<uint32_t>(q->ne[3]);
            const uint32_t n_cols = static_cast<uint32_t>(kv_rows ? kv_rows->ne[0] : k->ne[1]);
            ggml_tensor tree_mask_local_{};
            if (__builtin_expect(kfd_tree_state().active, 0) && fa_sparse != nullptr) {
                static std::atomic<bool> warned_sp{false};
                if (!warned_sp.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "ggml-kfd: warning: TreeWY active with sparse FA mask (n_q=%u n_cols=%u); sparse tree mask patch not yet wired\n", n_q, n_cols);
                }
            }
            if (__builtin_expect(kfd_tree_state().active, 0) && registry &&
                mask != nullptr && !fa_sparse && !kv_rows &&
                n_q == kfd_tree_state().B && n_batch == 1u) {
                const void* patched_mask = nullptr;
                if (!kfd_tree_apply_mask_patch(runtime, registry, mask, n_q, n_cols, &patched_mask)) return false;
                tree_mask_local_ = *mask;
                tree_mask_local_.data = const_cast<void*>(patched_mask);
                mask = &tree_mask_local_;
            }
            const uint32_t mask_type = mask ? (mask->type == GGML_TYPE_F16 ? 1u : 2u) : 0u;
            const uint32_t dk_fa = static_cast<uint32_t>(q->ne[0]);
            const uint32_t dv_fa = static_cast<uint32_t>(v->ne[0]);
            const uint32_t nav_b = (dv_fa + 31u) / 32u;
            const bool f16_kv_al16 = (k->type != GGML_TYPE_F16) ||
                                     (((reinterpret_cast<uintptr_t>(k->data) | k->nb[1] | k->nb[2] | k->nb[3] |
                                        reinterpret_cast<uintptr_t>(v->data) | v->nb[1] | v->nb[2] | v->nb[3]) & 15u) == 0u);
            const bool fa_kv_same_fast = (k->type == v->type) &&
                                         ((k->type == GGML_TYPE_F16 && (dk_fa & 7u) == 0u && (dv_fa & 7u) == 0u) ||
                                          k->type == GGML_TYPE_F32 ||
                                          ((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                                           (dk_fa & 31u) == 0u && (dv_fa & 31u) == 0u));
            static const bool no_fa_wmma = std::getenv("GGML_KFD_NO_FA_WMMA") != nullptr;
            static const bool no_fa_dec_wmma128_qkv = std::getenv("GGML_KFD_NO_FA_DEC_WMMA128_QKV") != nullptr;
            // Fused TOP_K_MASK + FLASH_ATTN_EXT sparse-gather via per-token virtual batching on k_fa_dec_wmma{128,256,512}_{f16,q8_0,q4_0} / k_fa_sp256{,_bc16}_{f16,q8_0,q4_0}
            if (!no_fa_wmma && fa_sparse && fa_sparse->top_k && fa_sparse->base_mask &&
                !kv_rows && !bias &&
                q->type == GGML_TYPE_F32 && fa_kv_same_fast &&
                (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                n_batch == 1u && k->ne[3] == 1 && v->ne[3] == 1 &&
                dk_fa <= 512u && dv_fa <= 512u &&
                op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f) {
                const char* sp_kvsfx = (k->type == GGML_TYPE_F16) ? "f16"
                                     : (k->type == GGML_TYPE_Q8_0) ? "q8_0" : "q4_0";
                const ggml_tensor* sp_top_k = fa_sparse->top_k;
                const ggml_tensor* sp_mask  = fa_sparse->base_mask;
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = 1u;
                const uint32_t rk2 = n_h / k_h;
                const uint64_t k_span = static_cast<uint64_t>(k->ne[1]) * k->nb[1];
                const uint64_t v_span = static_cast<uint64_t>(v->ne[1]) * v->nb[1];
                const bool is_512 = (dk_fa > 256u || dv_fa > 256u);
                const bool use_w12_sp = !is_512 && (dk_fa > 128u || dv_fa > 128u) &&
                                        f16_kv_al16 && (!fa_gate || n_q >= 16u);
                if (k_span <= 0x70000000ULL && v_span <= 0x70000000ULL && (is_512 || rk2 >= 4u)) {
                    const bool vbatch = (n_q > 1u);
                    const uint32_t eff_n_q = 1u;
                    const uint32_t eff_n_batch = n_q;
                    const uint32_t eff_n_cols = static_cast<uint32_t>(sp_top_k->ne[0]);
                    const uint32_t eff_mask_type = (sp_mask->type == GGML_TYPE_F16 ? 1u : 2u) | 4u;
                    const uint32_t eff_mask_ne2 = 1u;
                    const uint32_t eff_mask_ne3 = vbatch ? n_q : static_cast<uint32_t>(sp_mask->ne[3]);
                    const uint64_t eff_q_nb3 = vbatch ? q->nb[1] : q->nb[3];
                    const uint64_t eff_m_nb3 = vbatch ? sp_mask->nb[1] : sp_mask->nb[3];
                    const uint64_t eff_rows_nb1 = sp_top_k->nb[1];
                    const uint64_t rows_total = static_cast<uint64_t>(eff_n_batch) * n_h * eff_n_q;
                    const uint64_t layer_kv_b = static_cast<uint64_t>(k->ne[1]) *
                        (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                         ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                    // ggml_gallocr may alias fa dst with top_k (since top_k died at elided TOP_K_MASK); stage top_k in scratch if aliased
                    const uintptr_t tk_lo = reinterpret_cast<uintptr_t>(sp_top_k->data);
                    const uintptr_t tk_hi = tk_lo + ggml_nbytes(sp_top_k);
                    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(node->data);
                    const uintptr_t dst_hi = dst_lo + ggml_nbytes(node);
                    bool tk_aliases_dst = (tk_lo < dst_hi && dst_lo < tk_hi);
                    if (!tk_aliases_dst && fa_gate && fa_gate->out) {
                        const uintptr_t fo_lo = reinterpret_cast<uintptr_t>(fa_gate->out->data);
                        const uintptr_t fo_hi = fo_lo + ggml_nbytes(fa_gate->out);
                        tk_aliases_dst = (tk_lo < fo_hi && fo_lo < tk_hi);
                    }
                    const uint64_t tk_copy_bytes = tk_aliases_dst
                        ? ((static_cast<uint64_t>(ggml_nbytes(sp_top_k)) + 255ULL) & ~255ULL) : 0ULL;
                    static const bool no_sc_g16 = (std::getenv("GGML_KFD_NO_FA_SC_G16") != nullptr);
                    const bool sc_g16_ok = !no_sc_g16 &&
                        k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                        dk_fa == 256u && dv_fa == 256u &&
                        n_h == 16u && k_h == 1u && rk2 == 16u &&
                        eff_n_batch == 1u && eff_n_cols <= 2048u &&
                        q->nb[0] == 4u && k->nb[0] == 2u && v->nb[0] == 2u &&
                        ((reinterpret_cast<uintptr_t>(q->data) | q->nb[1] | q->nb[2] |
                          reinterpret_cast<uintptr_t>(k->data) | k->nb[1] |
                          reinterpret_cast<uintptr_t>(v->data) | v->nb[1]) & 15u) == 0u;
                    if (sc_g16_ok) {
                        const uint32_t rows = eff_n_batch;
                        const uint64_t part_bytes = static_cast<uint64_t>(32u) * rows * 16u * 258u * sizeof(float);
                        void* sync_ptr = registry->ensure_fa_sc_sync_buf();
                        void* scratch_all = sync_ptr ? registry->ensure_scratch(static_cast<size_t>(tk_copy_bytes + part_bytes)) : nullptr;
                        if (sync_ptr && scratch_all) {
                            const void* kv_rows_ptr = sp_top_k->data;
                            if (tk_aliases_dst) {
                                if (!launch_copy(runtime, sp_top_k->data, scratch_all, static_cast<uint32_t>(ggml_nelements(sp_top_k)))) return false;
                                if (!runtime.barrier()) return false;
                                kv_rows_ptr = scratch_all;
                            }
                            void* part_ptr = static_cast<void*>(static_cast<uint8_t*>(scratch_all) + tk_copy_bytes);
                            const bool inline_gate = (fa_gate != nullptr);
                            const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                            const uint64_t eff_d_nb_tok = inline_gate ? (vbatch ? fa_gate->d_nb2 : fa_gate->d_nb3)
                                                                      : (vbatch ? dst_t->nb[2] : dst_t->nb[3]);
                            const uint64_t eff_d_nb_h   = inline_gate ? fa_gate->d_nb1 : dst_t->nb[1];
                            ArgBuf sargs;
                            sargs.ptr(q->data); sargs.ptr(k->data); sargs.ptr(v->data);
                            sargs.ptr(sp_mask->data);
                            sargs.ptr(sinks ? sinks->data : nullptr);
                            sargs.ptr(kv_rows_ptr);
                            sargs.ptr(nullptr);
                            sargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                            sargs.ptr(part_ptr); sargs.ptr(dst_t->data); sargs.ptr(sync_ptr);
                            sargs.u32(eff_n_cols); sargs.u32(rows); sargs.u32(eff_mask_type);
                            sargs.u32(inline_gate ? fa_gate->umode : 0u);
                            sargs.f32(op_f32(node, 0));
                            sargs.u64(q->nb[1]); sargs.u64(q->nb[2]);
                            sargs.u64(k->nb[1]); sargs.u64(v->nb[1]);
                            sargs.u64(sp_mask->nb[1]); sargs.u64(eff_rows_nb1);
                            sargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                            sargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                            sargs.u64(eff_d_nb_tok); sargs.u64(eff_d_nb_h);
                            if (!launch_args_static(runtime, "k_fa_split_comb_d256_g16",
                                                    40u * rows, 1, 1, 512, 1, 1, sargs)) return false;
                            if (inline_gate) fa_gate->applied = true;
                            return true;
                        }
                    }
                    if (use_w12_sp) {
                        const bool use_sp16 = (rk2 <= 16u);
                        static const bool no_sp_bc16 = []() {
                            const char* e = std::getenv("GGML_KFD_NO_FA_SP_BC16");
                            return e != nullptr && e[0] != '0';
                        }();
                        const bool use_sp16_bc16 = use_sp16 && !no_sp_bc16;
                        const uint32_t br_w12 = use_sp16 ? 16u : 64u;
                        const uint32_t bx_w12 = use_sp16 ? 64u : 256u;
                        const uint32_t row_tiles_w12 = (rk2 + br_w12 - 1u) / br_w12;
                        const uint64_t base_wgs_w12 = static_cast<uint64_t>(eff_n_batch) * k_h * row_tiles_w12;
                        const uint32_t q_dpad = 256u;
                        const uint64_t q_f16_bytes = (static_cast<uint64_t>(eff_n_batch) * k_h * rk2 * q_dpad * 2u + 255u) & ~255ULL;
                        void* scratch_all = registry->ensure_scratch(static_cast<size_t>(tk_copy_bytes + q_f16_bytes));
                        if (!scratch_all) return false;
                        const void* kv_rows_ptr = sp_top_k->data;
                        if (tk_aliases_dst) {
                            if (!launch_copy(runtime, sp_top_k->data, scratch_all, static_cast<uint32_t>(ggml_nelements(sp_top_k)))) return false;
                            if (!runtime.barrier()) return false;
                            kv_rows_ptr = scratch_all;
                        }
                        void* q_f16_ptr = static_cast<void*>(static_cast<uint8_t*>(scratch_all) + tk_copy_bytes);
                        {
                            const uint64_t total_g8 = static_cast<uint64_t>(eff_n_batch) * k_h * rk2 * (q_dpad >> 3);
                            if (!launch_fa_pack_q_f16_d256(runtime, q->data, q_f16_ptr, dk_fa, q_dpad, eff_n_q, n_h, k_h, eff_n_batch,
                                                           q->nb[1], q->nb[2], eff_q_nb3, total_g8)) return false;
                            if (!runtime.barrier()) return false;
                        }
                        const bool inline_gate = (fa_gate != nullptr);
                        const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                        const uint64_t eff_g_nb3 = inline_gate ? (vbatch ? fa_gate->g_nb2 : fa_gate->g_nb3) : 0u;
                        const uint64_t eff_d_nb3 = inline_gate ? (vbatch ? fa_gate->d_nb2 : fa_gate->d_nb3)
                                                               : (vbatch ? dst_t->nb[2] : dst_t->nb[3]);
                        ArgBuf fargs;
                        fargs.ptr(q_f16_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                        fargs.ptr(sp_mask->data);
                        fargs.ptr(sinks ? sinks->data : nullptr);
                        fargs.ptr(kv_rows_ptr);
                        fargs.ptr(nullptr); fargs.ptr(nullptr);
                        fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                        fargs.ptr(dst_t->data); fargs.ptr(nullptr);
                        fargs.u32(dk_fa); fargs.u32(dv_fa);
                        fargs.u32(eff_n_q); fargs.u32(n_h); fargs.u32(eff_n_batch); fargs.u32(eff_n_cols);
                        fargs.u32(k_h); fargs.u32(k_b);
                        fargs.u32(eff_mask_ne2); fargs.u32(eff_mask_ne3);
                        fargs.u32(eff_mask_type); fargs.u32(n_head_log2_of(n_h));
                        fargs.u32(1u); fargs.u32(0u);
                        fargs.u32(row_tiles_w12); fargs.u32(eff_n_cols);
                        fargs.u32(inline_gate ? fa_gate->umode : 0u);
                        fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                        fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                        fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                        fargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                        fargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                        fargs.u64(eff_g_nb3);
                        fargs.u64(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]);
                        fargs.u64(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]);
                        fargs.u64(eff_d_nb3);
                        fargs.u64(sp_mask->nb[1]); fargs.u64(sp_mask->nb[2]); fargs.u64(eff_m_nb3);
                        fargs.u64(0u); fargs.u64(0u); fargs.u64(0u);
                        fargs.u64(eff_rows_nb1);
                        char spname[64];
                        if (use_sp16_bc16) {
                            std::snprintf(spname, sizeof(spname), "k_fa_sp256_bc16_%s", sp_kvsfx);
                        } else if (use_sp16) {
                            std::snprintf(spname, sizeof(spname), "k_fa_sp256_%s", sp_kvsfx);
                        } else {
                            std::snprintf(spname, sizeof(spname), "k_fa_wmma256_%s", sp_kvsfx);
                        }
                        if (!launch_args(runtime, spname,
                                         static_cast<uint32_t>(base_wgs_w12), 1, 1, bx_w12, 1, 1, fargs)) return false;
                        if (inline_gate) fa_gate->applied = true;
                        return true;
                    }
                    if (!is_512 && dk_fa <= 128u && dv_fa <= 128u &&
                        (k->type == GGML_TYPE_F16 || !no_fa_dec_wmma128_qkv)) {
                        const bool dec128 = (dk_fa <= 128u && dv_fa <= 128u);
                        const uint32_t br = dec128 ? 16u : 8u;
                        const uint32_t bx = 128u;
                        const uint32_t row_tiles = (rk2 + br - 1u) / br;
                        const uint64_t base_wgs = static_cast<uint64_t>(eff_n_batch) * k_h * row_tiles;
                        uint32_t split = 1u;
                        uint32_t chunk_cols = eff_n_cols;
                        const uint32_t min_chunk = (eff_n_cols <= 256u) ? 64u : 32u;
                        kfd_choose_split_kv(base_wgs, eff_n_cols, min_chunk, 120u, 8u, true, split, chunk_cols);
                        const uint64_t part_bytes = (split > 1u) ? (rows_total * split * (2u + dv_fa) * 4u) : 0ULL;
                        void* scratch_all = nullptr;
                        if (tk_copy_bytes + part_bytes > 0ULL) {
                            scratch_all = registry->ensure_scratch(static_cast<size_t>(tk_copy_bytes + part_bytes));
                            if (!scratch_all) return false;
                        }
                        const void* kv_rows_ptr = sp_top_k->data;
                        if (tk_aliases_dst) {
                            if (!launch_copy(runtime, sp_top_k->data, scratch_all, static_cast<uint32_t>(ggml_nelements(sp_top_k)))) return false;
                            if (!runtime.barrier()) return false;
                            kv_rows_ptr = scratch_all;
                        }
                        void* scratch = (split > 1u) ? static_cast<void*>(static_cast<uint8_t*>(scratch_all) + tk_copy_bytes) : nullptr;
                        const uint64_t eff_d_nb3 = vbatch ? node->nb[2] : node->nb[3];
                        const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles);
                        char faname[64];
                        std::snprintf(faname, sizeof(faname), "k_fa_dec_wmma%u_%s", dec128 ? 128u : 256u, sp_kvsfx);
                        ArgBuf fargs;
                        fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                        fargs.ptr(sp_mask->data);
                        fargs.ptr(sinks ? sinks->data : nullptr);
                        fargs.ptr(kv_rows_ptr);
                        fargs.ptr(nullptr); fargs.ptr(nullptr);
                        fargs.ptr(node->data); fargs.ptr(scratch);
                        fargs.u32(dk_fa); fargs.u32(dv_fa);
                        fargs.u32(eff_n_q); fargs.u32(n_h); fargs.u32(eff_n_batch); fargs.u32(eff_n_cols);
                        fargs.u32(k_h); fargs.u32(k_b);
                        fargs.u32(eff_mask_ne2); fargs.u32(eff_mask_ne3);
                        fargs.u32(eff_mask_type); fargs.u32(n_head_log2_of(n_h));
                        fargs.u32(split); fargs.u32(split > 1u ? 1u : 0u);
                        fargs.u32(row_tiles); fargs.u32(chunk_cols);
                        fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                        fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(eff_q_nb3);
                        fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                        fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                        fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(eff_d_nb3);
                        fargs.u64(sp_mask->nb[1]); fargs.u64(sp_mask->nb[2]); fargs.u64(eff_m_nb3);
                        fargs.u64(0u); fargs.u64(0u); fargs.u64(0u);
                        fargs.u64(eff_rows_nb1);
                        fargs.u32(use_kv_slc ? 1u : 0u);
                        const uint64_t grid = base_wgs * split;
                        if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                        if (!launch_args(runtime, faname, static_cast<uint32_t>(grid), 1, 1, bx, 1, 1, fargs)) return false;
                        if (split > 1u) {
                            return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                    dv_fa, eff_n_q, n_h, eff_n_batch, split, rows_total, vbatch);
                        }
                        return true;
                    } else {
                        const uint32_t br_dec = 16u;
                        const uint32_t bx_dec = 256u;
                        const uint32_t row_tiles_dec = (rk2 + br_dec - 1u) / br_dec;
                        const uint64_t base_wgs_dec = static_cast<uint64_t>(eff_n_batch) * k_h * row_tiles_dec;
                        uint32_t split_dec = 1u;
                        uint32_t chunk_cols_dec = eff_n_cols;
                        const uint32_t min_chunk_dec = (eff_n_cols <= 256u) ? 64u : 32u;
                        kfd_choose_split_kv(base_wgs_dec, eff_n_cols, min_chunk_dec, 80u, 8u, true, split_dec, chunk_cols_dec);
                        const uint64_t part_bytes = (split_dec > 1u) ? (rows_total * split_dec * (2u + dv_fa) * 4u) : 0ULL;
                        void* scratch_all = nullptr;
                        if (tk_copy_bytes + part_bytes > 0ULL) {
                            scratch_all = registry->ensure_scratch(static_cast<size_t>(tk_copy_bytes + part_bytes));
                            if (!scratch_all) return false;
                        }
                        const void* kv_rows_ptr = sp_top_k->data;
                        if (tk_aliases_dst) {
                            if (!launch_copy(runtime, sp_top_k->data, scratch_all, static_cast<uint32_t>(ggml_nelements(sp_top_k)))) return false;
                            if (!runtime.barrier()) return false;
                            kv_rows_ptr = scratch_all;
                        }
                        void* scratch = (split_dec > 1u) ? static_cast<void*>(static_cast<uint8_t*>(scratch_all) + tk_copy_bytes) : nullptr;
                        const bool inline_gate = (fa_gate != nullptr && split_dec == 1u);
                        const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                        const uint64_t eff_g_nb3 = inline_gate ? (vbatch ? fa_gate->g_nb2 : fa_gate->g_nb3) : 0u;
                        const uint64_t eff_d_nb3 = inline_gate ? (vbatch ? fa_gate->d_nb2 : fa_gate->d_nb3)
                                                               : (vbatch ? dst_t->nb[2] : dst_t->nb[3]);
                        const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles_dec);
                        ArgBuf fargs;
                        fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                        fargs.ptr(sp_mask->data);
                        fargs.ptr(sinks ? sinks->data : nullptr);
                        fargs.ptr(kv_rows_ptr);
                        fargs.ptr(nullptr); fargs.ptr(nullptr);
                        fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                        fargs.ptr(dst_t->data); fargs.ptr(scratch);
                        fargs.u32(dk_fa); fargs.u32(dv_fa);
                        fargs.u32(eff_n_q); fargs.u32(n_h); fargs.u32(eff_n_batch); fargs.u32(eff_n_cols);
                        fargs.u32(k_h); fargs.u32(k_b);
                        fargs.u32(eff_mask_ne2); fargs.u32(eff_mask_ne3);
                        fargs.u32(eff_mask_type); fargs.u32(n_head_log2_of(n_h));
                        fargs.u32(split_dec); fargs.u32(split_dec > 1u ? 1u : 0u);
                        fargs.u32(row_tiles_dec); fargs.u32(chunk_cols_dec);
                        fargs.u32(inline_gate ? fa_gate->umode : 0u);
                        fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                        fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(eff_q_nb3);
                        fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                        fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                        fargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                        fargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                        fargs.u64(eff_g_nb3);
                        fargs.u64(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]);
                        fargs.u64(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]);
                        fargs.u64(eff_d_nb3);
                        fargs.u64(sp_mask->nb[1]); fargs.u64(sp_mask->nb[2]); fargs.u64(eff_m_nb3);
                        fargs.u64(0u); fargs.u64(0u); fargs.u64(0u);
                        fargs.u64(eff_rows_nb1);
                        fargs.u32(use_kv_slc ? 1u : 0u);
                        const uint64_t grid = base_wgs_dec * split_dec;
                        if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                        char spdecname[64];
                        std::snprintf(spdecname, sizeof(spdecname), "k_fa_dec_wmma512_%s", sp_kvsfx);
                        if (!launch_args(runtime, spdecname, static_cast<uint32_t>(grid), 1, 1, bx_dec, 1, 1, fargs)) return false;
                        if (inline_gate) fa_gate->applied = true;
                        if (split_dec > 1u) {
                            return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                    dv_fa, eff_n_q, n_h, eff_n_batch, split_dec, rows_total, vbatch);
                        }
                        return true;
                    }
                }
            }
            if (fa_kv_same_fast && dk_fa <= 256u && dv_fa <= 256u) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const bool kv_is_f32   = (k->type == GGML_TYPE_F32);
                const bool kv_is_float = (k->type == GGML_TYPE_F16 || kv_is_f32);
                const char* kvsfx = (k->type == GGML_TYPE_F16) ? "f16" :
                                    kv_is_f32 ? "f32" :
                                    (k->type == GGML_TYPE_Q8_0) ? "q8_0" : "q4_0";
                uint32_t fa_rg_min = 48u;
                if (!no_fa_wmma && kv_is_float && n_q >= 2u && n_q <= 16u &&
                    rows_group >= 16u && rows_group <= 64u) {
                    const KfdTuneKey fa_key{TUNE_FA_PATH, static_cast<uint32_t>(k->type),
                                            n_q, dk_fa, static_cast<uint32_t>(k->ne[1] / 256u)};
                    if (kfd_autotune_select(fa_key, 0, 2) == 1) {
                        fa_rg_min = (rows_group >= 48u) ? 999999u : 16u;
                    }
                }
                const bool use_w9b_wmma = !no_fa_wmma && !kv_is_float && (rows_group >= fa_rg_min && n_q >= 8u);
                // Wave 13: Long-context F16 speculative decode (n_q=2..7, rows_group>=16, n_cols>=1024)
                // uses br=64 prefill WMMA for 1x single-pass KV scan instead of 2x..6x decode-WMMA scans.
                const bool f16_long_spec_wmma = (k->type == GGML_TYPE_F16 &&
                                                 n_q >= 2u && rows_group >= 16u && n_cols >= 1024u &&
                                                 fa_rg_min != 999999u);
                // Wave 13: Short-context small-grid D<=128 F16 (e.g. DFlash2 n_q=8, k_h=2, n_cols<=256):
                // br=64 yields <=4 WGs with split=1, leaving 36+ CUs idle; fall through to
                // k_fa_dec_wmma128_f16 (br=16 -> 4x WGs + split-KV).
                const uint64_t base_wgs_br64 = static_cast<uint64_t>(n_batch) * k_h * ((rows_group + 63u) / 64u);
                const bool f16_short_dec128 = (k->type == GGML_TYPE_F16 && dk_fa <= 128u && dv_fa <= 128u &&
                                               n_cols <= 256u && base_wgs_br64 <= 4u &&
                                               rows_group >= 4u && !fa_gate && !bias &&
                                               op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                               (!mask || mask->ne[2] == 1));
                const bool use_wmma = use_w9b_wmma ||
                                      (!no_fa_wmma && kv_is_float && !f16_short_dec128 &&
                                       ((rows_group >= fa_rg_min && n_q >= 8u) || f16_long_spec_wmma) &&
                                       (op_i32(node, 3) != GGML_PREC_F32 || k->type == GGML_TYPE_F16));
                if (!kv_is_float && !use_w9b_wmma && rows_group >= fa_rg_min && n_q >= 8u) goto fa_tile_fallback;
                const bool w14e_nb_u32 =
                    q->nb[1] <= 0xffffffffULL && q->nb[2] <= 0xffffffffULL && q->nb[3] <= 0xffffffffULL &&
                    k->nb[1] <= 0xffffffffULL && k->nb[2] <= 0xffffffffULL && k->nb[3] <= 0xffffffffULL &&
                    v->nb[1] <= 0xffffffffULL && v->nb[2] <= 0xffffffffULL && v->nb[3] <= 0xffffffffULL &&
                    node->nb[1] <= 0xffffffffULL && node->nb[2] <= 0xffffffffULL && node->nb[3] <= 0xffffffffULL &&
                    (!mask || (mask->nb[1] <= 0xffffffffULL && mask->nb[2] <= 0xffffffffULL && mask->nb[3] <= 0xffffffffULL)) &&
                    (!bias || (bias->nb[1] <= 0xffffffffULL && bias->nb[2] <= 0xffffffffULL)) &&
                    (!bias_idxs || bias_idxs->nb[1] <= 0xffffffffULL) &&
                    (!kv_rows || kv_rows->nb[1] <= 0xffffffffULL) &&
                    (!fa_gate || (fa_gate->g_nb1 <= 0xffffffffULL && fa_gate->g_nb2 <= 0xffffffffULL && fa_gate->g_nb3 <= 0xffffffffULL &&
                                  fa_gate->d_nb1 <= 0xffffffffULL && fa_gate->d_nb2 <= 0xffffffffULL && fa_gate->d_nb3 <= 0xffffffffULL));
                // Wave 14E: Native D<=128 Prefill WMMA (F16/Q8_0/Q4_0, zero Q-pack, 0-BC!)
                if (use_wmma && !kv_is_f32 && dk_fa <= 128u && dv_fa <= 128u) {
                    if (!w14e_nb_u32 || q->type != GGML_TYPE_F32) goto fa_tile_fallback;
                    static const bool no_fa_wmma64 = (std::getenv("GGML_KFD_NO_FA_WMMA64") != nullptr);
                    const bool use_fa64 = (!no_fa_wmma64 &&
                                           (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                                           dk_fa <= 64u && dv_fa <= 64u && rows_group >= 128u);
                    const uint32_t br_14e = use_fa64 ? 128u : 64u;
                    const uint32_t bx_14e = 256u;
                    const uint32_t bc_14e = 32u;
                    const uint32_t row_tiles_14e = (rows_group + br_14e - 1u) / br_14e;
                    const uint64_t base_wgs_14e = static_cast<uint64_t>(n_batch) * k_h * row_tiles_14e;
                    uint32_t split_14e = 1u;
                    uint32_t chunk_cols_14e = n_cols;
                    const uint32_t min_chunk_14e = 256u;
                    if (base_wgs_14e > 0 && base_wgs_14e < 80u && n_cols > min_chunk_14e) {
                        uint64_t want = (160u + base_wgs_14e - 1u) / base_wgs_14e;
                        const uint32_t max_split = (n_cols + min_chunk_14e - 1u) / min_chunk_14e;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_14e = static_cast<uint32_t>(want);
                            chunk_cols_14e = (n_cols + split_14e - 1u) / split_14e;
                            chunk_cols_14e = (chunk_cols_14e + bc_14e - 1u) & ~(bc_14e - 1u);
                            split_14e = (n_cols + chunk_cols_14e - 1u) / chunk_cols_14e;
                        }
                    }
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    void * scratch = nullptr;
                    if (split_14e > 1u) {
                        const uint64_t part_bytes = rows_total * split_14e * (2u + dv_fa) * 4u;
                        scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                        if (!scratch) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_14e == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint32_t d_kv_14e = (dk_fa & 0xffffu) | (dv_fa << 16);
                    const uint32_t flags_14e = (mask_type & 3u)
                                             | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                             | ((split_14e > 1u ? 1u : 0u) << 8)
                                             | (n_head_log2_of(n_h) << 12);
                    ArgBuf fargs;
                    fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(d_kv_14e); fargs.u32(flags_14e);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(split_14e); fargs.u32(row_tiles_14e); fargs.u32(chunk_cols_14e);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                    fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                    fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                    const uint64_t grid = base_wgs_14e * split_14e;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    char prename[64];
                    if (use_fa64) {
                        std::snprintf(prename, sizeof(prename), "k_fa_wmma64_%s", kvsfx);
                    } else {
                        std::snprintf(prename, sizeof(prename), "k_fa_wmma128_%s", kvsfx);
                    }
                    if (!launch_args(runtime, prename, static_cast<uint32_t>(grid), 1, 1, bx_14e, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_14e > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_14e, rows_total);
                    }
                    return true;
                }
                // Wave 12: D in (128, 256] Prefill WMMA for F16 (zero Q-pack) and Q8_0/Q4_0
                if (use_wmma && !kv_is_f32 && f16_kv_al16) {
                    if (q->type != GGML_TYPE_F32) goto fa_tile_fallback;
                    const bool is_f16_kv = (k->type == GGML_TYPE_F16);
                    const uint32_t br_w12 = 64u;
                    const uint32_t bx_w12 = 256u;
                    const uint32_t row_tiles_w12 = (rows_group + br_w12 - 1u) / br_w12;
                    const uint64_t base_wgs_w12 = static_cast<uint64_t>(n_batch) * k_h * row_tiles_w12;
                    uint32_t split_w12 = 1u;
                    uint32_t chunk_cols_w12 = n_cols;
                    const uint32_t min_chunk_w12 = 256u;
                    if (base_wgs_w12 > 0 && base_wgs_w12 < 80u && n_cols > min_chunk_w12) {
                        uint64_t want = (160u + base_wgs_w12 - 1u) / base_wgs_w12;
                        const uint32_t max_split = (n_cols + min_chunk_w12 - 1u) / min_chunk_w12;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_w12 = static_cast<uint32_t>(want);
                            chunk_cols_w12 = (n_cols + split_w12 - 1u) / split_w12;
                            chunk_cols_w12 = (chunk_cols_w12 + 31u) & ~31u;
                            split_w12 = (n_cols + chunk_cols_w12 - 1u) / chunk_cols_w12;
                        }
                    } else if (is_f16_kv && !mask && base_wgs_w12 >= 80u && base_wgs_w12 < 160u &&
                               (base_wgs_w12 % 40u) > 0u && (base_wgs_w12 % 40u) <= 16u && n_cols >= 2048u) {
                        chunk_cols_w12 = ((n_cols + 1u) / 2u + 31u) & ~31u;
                        split_w12 = (n_cols + chunk_cols_w12 - 1u) / chunk_cols_w12;
                    }
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    const uint32_t q_dpad = 256u;
                    const uint64_t q_f16_bytes = (static_cast<uint64_t>(n_batch) * k_h * rows_group * q_dpad * 2u + 255u) & ~255ULL;
                    const uint64_t part_bytes = (split_w12 > 1u) ? (rows_total * split_w12 * (2u + dv_fa) * 4u) : 0ULL;
                    void * scratch_all = nullptr;
                    if (q_f16_bytes + part_bytes > 0ULL) {
                        scratch_all = registry->ensure_scratch(static_cast<size_t>(q_f16_bytes + part_bytes));
                        if (!scratch_all) return false;
                    }
                    void * q_f16_ptr = scratch_all;
                    void * scratch = (split_w12 > 1u) ? static_cast<void *>(static_cast<uint8_t *>(scratch_all) + q_f16_bytes) : nullptr;
                    {
                        const uint64_t total_g8 = static_cast<uint64_t>(n_batch) * k_h * rows_group * (q_dpad >> 3);
                        if (!launch_fa_pack_q_f16_d256(runtime, q->data, q_f16_ptr, dk_fa, q_dpad, n_q, n_h, k_h, n_batch,
                                                       q->nb[1], q->nb[2], q->nb[3], total_g8)) return false;
                        if (!runtime.barrier()) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_w12 == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    ArgBuf fargs;
                    fargs.ptr(q_f16_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(dk_fa); fargs.u32(dv_fa);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                    fargs.u32(split_w12); fargs.u32(split_w12 > 1u ? 1u : 0u);
                    fargs.u32(row_tiles_w12); fargs.u32(chunk_cols_w12);
                    fargs.u32(inline_gate ? fa_gate->umode : 0u);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                    fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                    fargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                    fargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                    fargs.u64(inline_gate ? fa_gate->g_nb3 : 0u);
                    fargs.u64(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]);
                    fargs.u64(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]);
                    fargs.u64(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]);
                    fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                    fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                    fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                    fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                    const uint64_t grid = base_wgs_w12 * split_w12;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    const char* w12_kname = is_f16_kv ? "k_fa_wmma256_f16"
                                          : (k->type == GGML_TYPE_Q8_0 ? "k_fa_wmma256_q8_0" : "k_fa_wmma256_q4_0");
                    if (!launch_args(runtime, w12_kname, static_cast<uint32_t>(grid), 1, 1, bx_w12, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_w12 > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_w12, rows_total);
                    }
                    return true;
                }
                const uint64_t w9b_k_span = static_cast<uint64_t>(k->ne[1]) * k->nb[1];
                const uint64_t w9b_v_span = static_cast<uint64_t>(v->ne[1]) * v->nb[1];
                if (!kv_is_f32 && (w9b_k_span > 0x70000000ULL || w9b_v_span > 0x70000000ULL)) goto fa_tile_fallback;
                const bool use_w11_f16_dec_wmma = !no_fa_wmma && !use_wmma &&
                                                  (k->type == GGML_TYPE_F16 ||
                                                   (!no_fa_dec_wmma128_qkv && (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0))) &&
                                                  (dk_fa <= 128u && dv_fa <= 128u) &&
                                                  (rows_group >= 4u) &&
                                                  !bias && op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                                  (!mask || mask->ne[2] == 1);
                // Wave 14E: Universal Fast Split-KV Decode FA (GQA=1..3, ALiBi, softcap, bias, mask_ne2>1, D<=256, F16/Q8_0/Q4_0)
                if (!kv_is_f32 && !use_wmma && !use_w11_f16_dec_wmma) {
                    if (!w14e_nb_u32 || q->type != GGML_TYPE_F32) goto fa_tile_fallback;
                    const bool is_dec128 = (dk_fa <= 128u && dv_fa <= 128u);
                    const bool is_g1 = (rows_group == 1u);
                    const uint32_t br_d = is_g1 ? 1u : 3u;
                    const uint32_t row_tiles_d = (rows_group + br_d - 1u) / br_d;
                    const uint64_t base_wgs_d = static_cast<uint64_t>(n_batch) * k_h * row_tiles_d;
                    uint32_t split_d = 1u;
                    uint32_t chunk_cols_d = n_cols;
                    const uint32_t min_chunk_d = (n_cols <= 256u) ? ((base_wgs_d >= 16u) ? 128u : 64u) : 32u;
                    const uint32_t target_wgs_d = 160u;
                    kfd_choose_split_kv(base_wgs_d, n_cols, min_chunk_d, target_wgs_d,
                                        is_dec128 ? 16u : 8u, false, split_d, chunk_cols_d);
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    void * scratch = nullptr;
                    if (split_d > 1u) {
                        const uint64_t part_bytes = rows_total * split_d * (2u + dv_fa) * 4u;
                        scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                        if (!scratch) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_d == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint64_t layer_kv_b = static_cast<uint64_t>(n_cols) *
                        (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                         ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                    const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles_d);
                    char decname[64];
                    std::snprintf(decname, sizeof(decname), "k_fa_dec%u_%s_%s",
                                  is_dec128 ? 128u : 256u, is_g1 ? "g1" : "g3", kvsfx);
                    const uint32_t d_kv_d = (dk_fa & 0xffffu) | (dv_fa << 16);
                    const uint32_t flags_d = (mask_type & 3u)
                                           | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                           | ((split_d > 1u ? 1u : 0u) << 8)
                                           | (n_head_log2_of(n_h) << 12);
                    ArgBuf fargs;
                    fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(d_kv_d); fargs.u32(flags_d);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(split_d); fargs.u32(row_tiles_d); fargs.u32(chunk_cols_d);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                    fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                    fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                    fargs.u32(use_kv_slc ? 1u : 0u);
                    const uint64_t grid = base_wgs_d * split_d;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    if (!launch_args(runtime, decname, static_cast<uint32_t>(grid), 1, 1, 128, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_d > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_d, rows_total);
                    }
                    return true;
                }
                // Remaining path here: W11 F16 decode WMMA (GQA >= 4); F32 KV falls back to k_flash_attn_generic
                if (!use_w11_f16_dec_wmma) goto fa_tile_fallback;
                const bool dec128 = (dk_fa <= 128u && dv_fa <= 128u);
                const uint32_t br = dec128 ? 16u : 8u;
                const uint32_t bx = 128u;
                const uint32_t row_tiles = (rows_group + br - 1u) / br;
                const uint64_t base_wgs = static_cast<uint64_t>(n_batch) * k_h * row_tiles;
                uint32_t split = 1u;
                uint32_t chunk_cols = n_cols;
                const uint32_t min_chunk = (n_cols <= 256u) ? 64u : 32u;
                const uint32_t target_wgs = 120u;
                kfd_choose_split_kv(base_wgs, n_cols, min_chunk, target_wgs, 8u, true, split, chunk_cols);
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                const uint64_t part_bytes = (split > 1u) ? (rows_total * split * (2u + dv_fa) * 4u) : 0u;
                void * scratch = nullptr;
                if (part_bytes > 0u) {
                    scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                    if (!scratch) return false;
                }
                char faname[64];
                std::snprintf(faname, sizeof(faname), "k_fa_dec_wmma%u_%s", dec128 ? 128u : 256u, kvsfx);
                ArgBuf fargs;
                fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                fargs.ptr(mask ? mask->data : nullptr);
                fargs.ptr(sinks ? sinks->data : nullptr);
                fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                fargs.ptr(bias ? bias->data : nullptr);
                fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                fargs.ptr(node->data); fargs.ptr(scratch);
                fargs.u32(dk_fa); fargs.u32(dv_fa);
                fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                fargs.u32(k_h); fargs.u32(k_b);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                fargs.u32(split); fargs.u32(split > 1u ? 1u : 0u);
                fargs.u32(row_tiles); fargs.u32(chunk_cols);
                fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(q->nb[3]);
                fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                {
                    const uint64_t layer_kv_b = static_cast<uint64_t>(n_cols) *
                        (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                         ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                    const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles);
                    fargs.u32(use_kv_slc ? 1u : 0u);
                }
                const uint64_t grid = base_wgs * split;
                if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                if (!launch_args(runtime, faname, static_cast<uint32_t>(grid), 1, 1, bx, 1, 1, fargs)) return false;
                if (split > 1u) {
                    return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                            dv_fa, n_q, n_h, n_batch, split, rows_total);
                }
                return true;
            }
            if (!no_fa_wmma && fa_kv_same_fast &&
                (dk_fa > 256u || dv_fa > 256u) && dk_fa <= 512u && dv_fa <= 512u &&
                q->type == GGML_TYPE_F32 &&
                (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                v->type == k->type) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const char* kvsfx = (k->type == GGML_TYPE_F16) ? "f16"
                                  : (k->type == GGML_TYPE_Q8_0) ? "q8_0" : "q4_0";
                const bool w13b_nb_u32 =
                    q->nb[1] <= 0xffffffffULL && q->nb[2] <= 0xffffffffULL && q->nb[3] <= 0xffffffffULL &&
                    k->nb[1] <= 0xffffffffULL && k->nb[2] <= 0xffffffffULL && k->nb[3] <= 0xffffffffULL &&
                    v->nb[1] <= 0xffffffffULL && v->nb[2] <= 0xffffffffULL && v->nb[3] <= 0xffffffffULL &&
                    node->nb[1] <= 0xffffffffULL && node->nb[2] <= 0xffffffffULL && node->nb[3] <= 0xffffffffULL &&
                    (!mask || (mask->nb[1] <= 0xffffffffULL && mask->nb[2] <= 0xffffffffULL && mask->nb[3] <= 0xffffffffULL)) &&
                    (!bias || (bias->nb[1] <= 0xffffffffULL && bias->nb[2] <= 0xffffffffULL)) &&
                    (!bias_idxs || bias_idxs->nb[1] <= 0xffffffffULL) &&
                    (!kv_rows || kv_rows->nb[1] <= 0xffffffffULL) &&
                    (!fa_gate || (fa_gate->g_nb1 <= 0xffffffffULL && fa_gate->g_nb2 <= 0xffffffffULL && fa_gate->g_nb3 <= 0xffffffffULL &&
                                  fa_gate->d_nb1 <= 0xffffffffULL && fa_gate->d_nb2 <= 0xffffffffULL && fa_gate->d_nb3 <= 0xffffffffULL));
                const bool use_w13b_pre = w13b_nb_u32 && (rows_group >= 16u && n_q >= 8u);
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                if (use_w13b_pre) {
                    const uint32_t br_pre = 64u;
                    const uint32_t bx_pre = 512u;
                    const uint32_t bc_pre = 32u;
                    const uint32_t row_tiles_pre = (rows_group + br_pre - 1u) / br_pre;
                    const uint64_t base_wgs_pre = static_cast<uint64_t>(n_batch) * k_h * row_tiles_pre;
                    uint32_t split_pre = 1u;
                    uint32_t chunk_cols_pre = n_cols;
                    const uint32_t min_chunk_pre = 256u;
                    if (base_wgs_pre > 0 && base_wgs_pre < 80u && n_cols > min_chunk_pre) {
                        uint64_t want = (160u + base_wgs_pre - 1u) / base_wgs_pre;
                        const uint32_t max_split = (n_cols + min_chunk_pre - 1u) / min_chunk_pre;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_pre = static_cast<uint32_t>(want);
                            chunk_cols_pre = (n_cols + split_pre - 1u) / split_pre;
                            chunk_cols_pre = (chunk_cols_pre + bc_pre - 1u) & ~(bc_pre - 1u);
                            split_pre = (n_cols + chunk_cols_pre - 1u) / chunk_cols_pre;
                        }
                    }
                    void * scratch = nullptr;
                    if (split_pre > 1u) {
                        const uint64_t part_bytes = rows_total * split_pre * (2u + dv_fa) * 4u;
                        scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                        if (!scratch) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_pre == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint32_t d_kv_p = (dk_fa & 0xffffu) | (dv_fa << 16);
                    const uint32_t flags_p = (mask_type & 3u)
                                           | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                           | ((split_pre > 1u ? 1u : 0u) << 8)
                                           | (n_head_log2_of(n_h) << 12);
                    ArgBuf fargs;
                    fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(d_kv_p); fargs.u32(flags_p);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(split_pre); fargs.u32(row_tiles_pre); fargs.u32(chunk_cols_pre);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                    fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                    fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                    const uint64_t grid = base_wgs_pre * split_pre;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    char prename[64];
                    std::snprintf(prename, sizeof(prename), "k_fa_wmma512_%s", kvsfx);
                    if (!launch_args(runtime, prename, static_cast<uint32_t>(grid), 1, 1, bx_pre, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_pre > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_pre, rows_total);
                    }
                    return true;
                }
                const uint64_t w13b_k_span = static_cast<uint64_t>(k->ne[1]) * k->nb[1];
                const uint64_t w13b_v_span = static_cast<uint64_t>(v->ne[1]) * v->nb[1];
                if (w13b_nb_u32 &&
                    (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                    w13b_k_span <= 0x70000000ULL && w13b_v_span <= 0x70000000ULL) {
                    const uint32_t br_dec = 16u;
                    const uint32_t bx_dec = 256u;
                    const uint32_t row_tiles_dec = (rows_group + br_dec - 1u) / br_dec;
                    const uint64_t base_wgs_dec = static_cast<uint64_t>(n_batch) * k_h * row_tiles_dec;
                    uint32_t split_dec = 1u;
                    uint32_t chunk_cols_dec = n_cols;
                    const uint32_t min_chunk_dec = (n_cols <= 256u) ? 64u : 32u;
                    const uint32_t target_wgs_dec = 80u;
                    kfd_choose_split_kv(base_wgs_dec, n_cols, min_chunk_dec, target_wgs_dec, 8u, true, split_dec, chunk_cols_dec);
                    void * scratch = nullptr;
                    if (split_dec > 1u) {
                        const uint64_t part_bytes = rows_total * split_dec * (2u + dv_fa) * 4u;
                        scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                        if (!scratch) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_dec == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint64_t layer_kv_b = static_cast<uint64_t>(n_cols) *
                        (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                         ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                    const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles_dec);
                    char decname[64];
                    std::snprintf(decname, sizeof(decname), "k_fa_dec_wmma512_%s", kvsfx);
                    ArgBuf fargs;
                    fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(dk_fa); fargs.u32(dv_fa);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                    fargs.u32(split_dec); fargs.u32(split_dec > 1u ? 1u : 0u);
                    fargs.u32(row_tiles_dec); fargs.u32(chunk_cols_dec);
                    fargs.u32(inline_gate ? fa_gate->umode : 0u);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(q->nb[3]);
                    fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                    fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                    fargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                    fargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                    fargs.u64(inline_gate ? fa_gate->g_nb3 : 0u);
                    fargs.u64(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]);
                    fargs.u64(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]);
                    fargs.u64(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]);
                    fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                    fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                    fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                    fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                    fargs.u32(use_kv_slc ? 1u : 0u);
                    const uint64_t grid = base_wgs_dec * split_dec;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    if (!launch_args(runtime, decname, static_cast<uint32_t>(grid), 1, 1, bx_dec, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_dec > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_dec, rows_total);
                    }
                    return true;
                }
            }
            fa_tile_fallback:
            (void)nav_b;
            const int kt_id = kv_type_id(k->type);
            const int vt_id = kv_type_id(v->type);
            if (kt_id < 0 || vt_id < 0) return false;
            static const bool no_fa_anykv = std::getenv("GGML_KFD_NO_FA_ANYKV") != nullptr;
            static const bool no_fa_wmma_anykv = std::getenv("GGML_KFD_NO_FA_WMMA_ANYKV") != nullptr;
            const uint32_t k_blk_a = static_cast<uint32_t>(ggml_blck_size(k->type));
            const uint32_t v_blk_a = static_cast<uint32_t>(ggml_blck_size(v->type));
            const bool anykv_nb_u32 =
                q->nb[1] <= 0xffffffffULL && q->nb[2] <= 0xffffffffULL && q->nb[3] <= 0xffffffffULL &&
                k->nb[1] <= 0xffffffffULL && k->nb[2] <= 0xffffffffULL && k->nb[3] <= 0xffffffffULL &&
                v->nb[1] <= 0xffffffffULL && v->nb[2] <= 0xffffffffULL && v->nb[3] <= 0xffffffffULL &&
                node->nb[1] <= 0xffffffffULL && node->nb[2] <= 0xffffffffULL && node->nb[3] <= 0xffffffffULL &&
                (!mask || (mask->nb[1] <= 0xffffffffULL && mask->nb[2] <= 0xffffffffULL && mask->nb[3] <= 0xffffffffULL)) &&
                (!bias || (bias->nb[1] <= 0xffffffffULL && bias->nb[2] <= 0xffffffffULL)) &&
                (!bias_idxs || bias_idxs->nb[1] <= 0xffffffffULL) &&
                (!kv_rows || kv_rows->nb[1] <= 0xffffffffULL) &&
                (!fa_gate || (fa_gate->g_nb1 <= 0xffffffffULL && fa_gate->g_nb2 <= 0xffffffffULL && fa_gate->g_nb3 <= 0xffffffffULL &&
                              fa_gate->d_nb1 <= 0xffffffffULL && fa_gate->d_nb2 <= 0xffffffffULL && fa_gate->d_nb3 <= 0xffffffffULL));
            auto anykv_wmma_ok = [](int id) {
                return (id >= 0 && id <= 7) || id == 13 || id == 17;
            };
            // Wave 37: Universal FP16-WMMA prefill for all 10 KV-cache types & mixed K!=V (keeps strict GGML_PREC_F32 on F32 KV in exact-FP32 dec_anykv; exotic QTYPE_META falls through to dec_anykv)
            if (!no_fa_wmma && !no_fa_wmma_anykv && anykv_nb_u32 &&
                anykv_wmma_ok(kt_id) && anykv_wmma_ok(vt_id) &&
                q->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                dk_fa > 0u && dv_fa > 0u && dk_fa <= 512u && dv_fa <= 512u &&
                k->ne[2] > 0 && k->ne[3] > 0 &&
                (dk_fa % k_blk_a) == 0u && (dv_fa % v_blk_a) == 0u &&
                ((k->type != GGML_TYPE_F32 && v->type != GGML_TYPE_F32) || op_i32(node, 3) != GGML_PREC_F32)) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const bool is_128_wa = (dk_fa <= 128u && dv_fa <= 128u);
                const bool is_512_wa = (dk_fa > 256u || dv_fa > 256u);
                const uint32_t rg_min_wa = is_512_wa ? 16u : 48u;
                if (n_q >= 8u && rows_group >= rg_min_wa) {
                    const uint32_t br_wa = 64u;
                    const uint32_t bc_wa = 32u;
                    const uint32_t row_tiles_wa = (rows_group + br_wa - 1u) / br_wa;
                    const uint64_t base_wgs_wa = static_cast<uint64_t>(n_batch) * k_h * row_tiles_wa;
                    uint32_t split_wa = 1u;
                    uint32_t chunk_cols_wa = n_cols;
                    const uint32_t min_chunk_wa = 256u;
                    if (base_wgs_wa > 0 && base_wgs_wa < 80u && n_cols > min_chunk_wa) {
                        uint64_t want = (160u + base_wgs_wa - 1u) / base_wgs_wa;
                        const uint32_t max_split = (n_cols + min_chunk_wa - 1u) / min_chunk_wa;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_wa = static_cast<uint32_t>(want);
                            chunk_cols_wa = (n_cols + split_wa - 1u) / split_wa;
                            chunk_cols_wa = (chunk_cols_wa + bc_wa - 1u) & ~(bc_wa - 1u);
                            split_wa = (n_cols + chunk_cols_wa - 1u) / chunk_cols_wa;
                        }
                    }
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    const uint32_t kv_types_wa = static_cast<uint32_t>(kt_id) | (static_cast<uint32_t>(vt_id) << 8);
                    const bool inline_gate = (fa_gate != nullptr && split_wa == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint64_t grid = base_wgs_wa * split_wa;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    void* scratch = nullptr;
                    if (is_128_wa || is_512_wa) {
                        if (split_wa > 1u) {
                            const uint64_t part_bytes = rows_total * split_wa * (2u + dv_fa) * 4u;
                            scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                            if (!scratch) return false;
                        }
                        const uint32_t d_kv_wa = (dk_fa & 0xffffu) | (dv_fa << 16);
                        const uint32_t flags_wa = (mask_type & 3u)
                                                | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                                | ((split_wa > 1u ? 1u : 0u) << 8)
                                                | (n_head_log2_of(n_h) << 12);
                        ArgBuf fargs;
                        fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                        fargs.ptr(mask ? mask->data : nullptr);
                        fargs.ptr(sinks ? sinks->data : nullptr);
                        fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                        fargs.ptr(bias ? bias->data : nullptr);
                        fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                        fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                        fargs.ptr(dst_t->data); fargs.ptr(scratch);
                        fargs.u32(d_kv_wa); fargs.u32(flags_wa);
                        fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                        fargs.u32(k_h); fargs.u32(k_b);
                        fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                        fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                        fargs.u32(split_wa); fargs.u32(row_tiles_wa); fargs.u32(chunk_cols_wa);
                        fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                        fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                        fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                        fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                        fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                        fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                        fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                        fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                        fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                        fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                        fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                        fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                        fargs.u32(kv_types_wa);
                        const uint32_t bx_wa = is_512_wa ? 512u : 256u;
                        const char* wa_name = is_512_wa ? "k_fa_wmma_anykv_512" : "k_fa_wmma_anykv_128";
                        if (!launch_args(runtime, wa_name, static_cast<uint32_t>(grid), 1, 1, bx_wa, 1, 1, fargs)) return false;
                    } else {
                        const uint32_t q_dpad = 256u;
                        const uint64_t q_f16_bytes = (static_cast<uint64_t>(n_batch) * k_h * rows_group * q_dpad * 2u + 255u) & ~255ULL;
                        const uint64_t part_bytes = (split_wa > 1u) ? (rows_total * split_wa * (2u + dv_fa) * 4u) : 0ULL;
                        void* scratch_all = registry->ensure_scratch(static_cast<size_t>(q_f16_bytes + part_bytes));
                        if (!scratch_all) return false;
                        void* q_f16_ptr = scratch_all;
                        scratch = (split_wa > 1u) ? static_cast<void*>(static_cast<uint8_t*>(scratch_all) + q_f16_bytes) : nullptr;
                        {
                            const uint64_t total_g8 = static_cast<uint64_t>(n_batch) * k_h * rows_group * (q_dpad >> 3);
                            if (!launch_fa_pack_q_f16_d256(runtime, q->data, q_f16_ptr, dk_fa, q_dpad, n_q, n_h, k_h, n_batch,
                                                           q->nb[1], q->nb[2], q->nb[3], total_g8)) return false;
                            if (!runtime.barrier()) return false;
                        }
                        ArgBuf fargs;
                        fargs.ptr(q_f16_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                        fargs.ptr(mask ? mask->data : nullptr);
                        fargs.ptr(sinks ? sinks->data : nullptr);
                        fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                        fargs.ptr(bias ? bias->data : nullptr);
                        fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                        fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                        fargs.ptr(dst_t->data); fargs.ptr(scratch);
                        fargs.u32(dk_fa); fargs.u32(dv_fa);
                        fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                        fargs.u32(k_h); fargs.u32(k_b);
                        fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                        fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                        fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                        fargs.u32(split_wa); fargs.u32(split_wa > 1u ? 1u : 0u);
                        fargs.u32(row_tiles_wa); fargs.u32(chunk_cols_wa);
                        fargs.u32(inline_gate ? fa_gate->umode : 0u);
                        fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                        fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                        fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                        fargs.u64(inline_gate ? fa_gate->g_nb1 : 0u);
                        fargs.u64(inline_gate ? fa_gate->g_nb2 : 0u);
                        fargs.u64(inline_gate ? fa_gate->g_nb3 : 0u);
                        fargs.u64(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]);
                        fargs.u64(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]);
                        fargs.u64(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]);
                        fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                        fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                        fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                        fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                        fargs.u32(kv_types_wa);
                        if (!launch_args(runtime, "k_fa_wmma_anykv_256", static_cast<uint32_t>(grid), 1, 1, 256, 1, 1, fargs)) return false;
                    }
                    if (inline_gate) fa_gate->applied = true;
                    if (split_wa > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_wa, rows_total);
                    }
                    return true;
                }
            }
            if (!no_fa_anykv && anykv_nb_u32 &&
                q->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                dk_fa > 0u && dv_fa > 0u && dk_fa <= 512u && dv_fa <= 512u &&
                k->ne[2] > 0 && k->ne[3] > 0 &&
                (dk_fa % k_blk_a) == 0u && (dv_fa % v_blk_a) == 0u) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const bool is_d512_a = (dk_fa > 256u || dv_fa > 256u);
                const uint32_t br_a = is_d512_a ? 2u : 4u;
                const uint32_t row_tiles_a = (rows_group + br_a - 1u) / br_a;
                const uint64_t base_wgs_a = static_cast<uint64_t>(n_batch) * k_h * row_tiles_a;
                uint32_t split_a = 1u;
                uint32_t chunk_cols_a = n_cols;
                const uint32_t min_chunk_a = (n_cols <= 256u) ? ((base_wgs_a >= 16u) ? 128u : 64u) : 32u;
                kfd_choose_split_kv(base_wgs_a, n_cols, min_chunk_a, 160u, 8u, false, split_a, chunk_cols_a);
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                void* scratch = nullptr;
                if (split_a > 1u) {
                    const uint64_t part_bytes = rows_total * split_a * (2u + dv_fa) * 4u;
                    scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes));
                    if (!scratch) return false;
                }
                const bool inline_gate = (fa_gate != nullptr && split_a == 1u);
                const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                const uint64_t layer_kv_b = static_cast<uint64_t>(n_cols) *
                    (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                     ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles_a);
                const uint32_t d_kv_a = (dk_fa & 0xffffu) | (dv_fa << 16);
                const uint32_t flags_a = (mask_type & 3u)
                                       | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                       | ((split_a > 1u ? 1u : 0u) << 8)
                                       | (n_head_log2_of(n_h) << 12);
                const uint32_t kv_types_a = static_cast<uint32_t>(kt_id)
                                          | (static_cast<uint32_t>(vt_id) << 8)
                                          | (use_kv_slc ? (1u << 16) : 0u);
                ArgBuf fargs;
                fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                fargs.ptr(mask ? mask->data : nullptr);
                fargs.ptr(sinks ? sinks->data : nullptr);
                fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                fargs.ptr(bias ? bias->data : nullptr);
                fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                fargs.ptr(dst_t->data); fargs.ptr(scratch);
                fargs.u32(d_kv_a); fargs.u32(flags_a);
                fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                fargs.u32(k_h); fargs.u32(k_b);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                fargs.u32(split_a); fargs.u32(row_tiles_a); fargs.u32(chunk_cols_a);
                fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                fargs.u32(kv_types_a);
                const uint64_t grid = base_wgs_a * split_a;
                if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                const char* ak_name = is_d512_a ? "k_fa_dec_anykv_d512" : "k_fa_dec_anykv_d256";
                if (!launch_args(runtime, ak_name, static_cast<uint32_t>(grid), 1, 1, 128, 1, 1, fargs)) return false;
                if (inline_gate) fa_gate->applied = true;
                if (split_a > 1u) {
                    return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                            dv_fa, n_q, n_h, n_batch, split_a, rows_total);
                }
                return true;
            }
            // Wave 38: Universal Dynamic-head_dim Fast Fallbacks (dk or dv > 512, up to 2048)
            if ((dk_fa > 512u || dv_fa > 512u) &&
                q->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                dk_fa > 0u && dv_fa > 0u && dk_fa <= 2048u && dv_fa <= 2048u &&
                k->ne[2] > 0 && k->ne[3] > 0 &&
                (dk_fa % k_blk_a) == 0u && (dv_fa % v_blk_a) == 0u && anykv_nb_u32) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                const bool strict_f32_kv = (k->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F32) &&
                                           (op_i32(node, 3) == GGML_PREC_F32);
                auto launch_dyn_args = [&](void* scratch_ptr, uint32_t split_d, uint32_t row_tiles_d,
                                           uint32_t chunk_cols_d, bool inline_gate, const ggml_tensor* dst_t,
                                           uint32_t kv_types_d, const char* kname, uint32_t grid_d, uint32_t bx_d) -> bool {
                    const uint32_t d_kv_d = (dk_fa & 0xffffu) | (dv_fa << 16);
                    const uint32_t flags_d = (mask_type & 3u)
                                           | ((inline_gate ? (fa_gate->umode & 3u) : 0u) << 4)
                                           | ((split_d > 1u ? 1u : 0u) << 8)
                                           | (n_head_log2_of(n_h) << 12);
                    ArgBuf fargs;
                    fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch_ptr);
                    fargs.u32(d_kv_d); fargs.u32(flags_d);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(split_d); fargs.u32(row_tiles_d); fargs.u32(chunk_cols_d);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u32(static_cast<uint32_t>(q->nb[1])); fargs.u32(static_cast<uint32_t>(q->nb[2])); fargs.u32(static_cast<uint32_t>(q->nb[3]));
                    fargs.u32(static_cast<uint32_t>(k->nb[1])); fargs.u32(static_cast<uint32_t>(k->nb[2])); fargs.u32(static_cast<uint32_t>(k->nb[3]));
                    fargs.u32(static_cast<uint32_t>(v->nb[1])); fargs.u32(static_cast<uint32_t>(v->nb[2])); fargs.u32(static_cast<uint32_t>(v->nb[3]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb1 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb2 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->g_nb3 : 0u));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb1 : dst_t->nb[1]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb2 : dst_t->nb[2]));
                    fargs.u32(static_cast<uint32_t>(inline_gate ? fa_gate->d_nb3 : dst_t->nb[3]));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(mask ? mask->nb[3] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias ? bias->nb[2] : 0u));
                    fargs.u32(static_cast<uint32_t>(bias_idxs ? bias_idxs->nb[1] : 0u));
                    fargs.u32(static_cast<uint32_t>(kv_rows ? kv_rows->nb[1] : 0u));
                    fargs.u32(kv_types_d);
                    return launch_args(runtime, kname, grid_d, 1, 1, bx_d, 1, 1, fargs);
                };
                if (!no_fa_wmma && !no_fa_wmma_anykv && !strict_f32_kv &&
                    anykv_wmma_ok(kt_id) && anykv_wmma_ok(vt_id) &&
                    n_q >= 8u && rows_group >= 16u) {
                    const uint32_t br_wd = 64u, bc_wd = 32u;
                    const uint32_t row_tiles_wd = (rows_group + br_wd - 1u) / br_wd;
                    const uint64_t base_wgs_wd = static_cast<uint64_t>(n_batch) * k_h * row_tiles_wd;
                    uint32_t split_wd = 1u, chunk_cols_wd = n_cols;
                    const uint32_t min_chunk_wd = 256u;
                    if (base_wgs_wd > 0 && base_wgs_wd < 80u && n_cols > min_chunk_wd) {
                        uint64_t want = (160u + base_wgs_wd - 1u) / base_wgs_wd;
                        const uint32_t max_split = (n_cols + min_chunk_wd - 1u) / min_chunk_wd;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_wd = static_cast<uint32_t>(want);
                            chunk_cols_wd = (n_cols + split_wd - 1u) / split_wd;
                            chunk_cols_wd = (chunk_cols_wd + bc_wd - 1u) & ~(bc_wd - 1u);
                            split_wd = (n_cols + chunk_cols_wd - 1u) / chunk_cols_wd;
                        }
                    }
                    const uint64_t total_wgs_wd = base_wgs_wd * split_wd;
                    if (total_wgs_wd == 0 || total_wgs_wd > 0xffffffffULL) return total_wgs_wd == 0;
                    const uint32_t grid_wd = static_cast<uint32_t>(std::min<uint64_t>(total_wgs_wd, 80ULL));
                    const uint64_t part_bytes = (split_wd > 1u) ? ((rows_total * split_wd * (2u + dv_fa) * 4u + 255u) & ~255ULL) : 0ULL;
                    const uint64_t obuf_bytes = static_cast<uint64_t>(grid_wd) * 64ULL * dv_fa * 4ULL;
                    void* scratch = registry->ensure_scratch(static_cast<size_t>(part_bytes + obuf_bytes));
                    if (!scratch) return false;
                    const bool inline_gate = (fa_gate != nullptr && split_wd == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint32_t kv_types_wd = static_cast<uint32_t>(kt_id) | (static_cast<uint32_t>(vt_id) << 8);
                    if (!launch_dyn_args(scratch, split_wd, row_tiles_wd, chunk_cols_wd, inline_gate, dst_t,
                                         kv_types_wd, "k_fa_wmma_anykv_dyn", grid_wd, 256u)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_wd > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_wd, rows_total);
                    }
                    return true;
                }
                if (!no_fa_anykv) {
                    const uint32_t br_dd = (dv_fa <= 640u) ? 2u : 1u;
                    const uint32_t row_tiles_dd = (rows_group + br_dd - 1u) / br_dd;
                    const uint64_t base_wgs_dd = static_cast<uint64_t>(n_batch) * k_h * row_tiles_dd;
                    uint32_t split_dd = 1u, chunk_cols_dd = n_cols;
                    const uint32_t min_chunk_dd = (n_cols <= 256u) ? ((base_wgs_dd >= 16u) ? 128u : 64u) : 32u;
                    kfd_choose_split_kv(base_wgs_dd, n_cols, min_chunk_dd, 160u, 8u, false, split_dd, chunk_cols_dd);
                    const uint64_t total_wgs_dd = base_wgs_dd * split_dd;
                    if (total_wgs_dd == 0 || total_wgs_dd > 0xffffffffULL) return total_wgs_dd == 0;
                    const bool need_obuf_dd = (dv_fa > 1280u);
                    const uint32_t grid_dd = need_obuf_dd ? static_cast<uint32_t>(std::min<uint64_t>(total_wgs_dd, 80ULL))
                                                          : static_cast<uint32_t>(total_wgs_dd);
                    const uint64_t part_bytes = (split_dd > 1u) ? ((rows_total * split_dd * (2u + dv_fa) * 4u + 255u) & ~255ULL) : 0ULL;
                    const uint64_t obuf_bytes = need_obuf_dd ? (static_cast<uint64_t>(grid_dd) * 4ULL * dv_fa * 4ULL) : 0ULL;
                    void* scratch = (part_bytes + obuf_bytes > 0u) ? registry->ensure_scratch(static_cast<size_t>(part_bytes + obuf_bytes)) : nullptr;
                    if (part_bytes + obuf_bytes > 0u && !scratch) return false;
                    const bool inline_gate = (fa_gate != nullptr && split_dd == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    const uint64_t layer_kv_b = static_cast<uint64_t>(n_cols) *
                        (ggml_row_size(k->type, k->ne[0]) * k->ne[2] * k->ne[3] +
                         ggml_row_size(v->type, v->ne[0]) * v->ne[2] * v->ne[3]);
                    const bool use_kv_slc = kfd_kv_use_slc(k, layer_kv_b, row_tiles_dd);
                    const uint32_t kv_types_dd = static_cast<uint32_t>(kt_id)
                                               | (static_cast<uint32_t>(vt_id) << 8)
                                               | (use_kv_slc ? (1u << 16) : 0u);
                    if (!launch_dyn_args(scratch, split_dd, row_tiles_dd, chunk_cols_dd, inline_gate, dst_t,
                                         kv_types_dd, "k_fa_dec_anykv_dyn", grid_dd, 128u)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_dd > 1u) {
                        return launch_fa_reduce(runtime, scratch, sinks, node, fa_gate,
                                                dv_fa, n_q, n_h, n_batch, split_dd, rows_total);
                    }
                    return true;
                }
            }
            if (dk_fa + dv_fa + 32u > 1280u) return false;
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(v->data);
            args.ptr(mask ? mask->data : nullptr);
            args.ptr(sinks ? sinks->data : nullptr);
            args.ptr(kv_rows ? kv_rows->data : nullptr);
            args.ptr(bias ? bias->data : nullptr);
            args.ptr(bias_idxs ? bias_idxs->data : nullptr);
            args.ptr(node->data);
            args.u32(static_cast<uint32_t>(q->ne[0]));
            args.u32(static_cast<uint32_t>(v->ne[0]));
            args.u32(n_q); args.u32(n_h); args.u32(n_batch); args.u32(n_cols);
            args.u32(static_cast<uint32_t>(k->ne[2])); args.u32(static_cast<uint32_t>(k->ne[3]));
            args.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
            args.u32(mask_type);
            args.u32(n_head_log2_of(n_h));
            args.f32(op_f32(node, 0)); args.f32(op_f32(node, 1)); args.f32(op_f32(node, 2));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[1]); args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(v->nb[1]); args.u64(v->nb[2]); args.u64(v->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u64(mask ? mask->nb[1] : 0u); args.u64(mask ? mask->nb[2] : 0u); args.u64(mask ? mask->nb[3] : 0u);
            args.u64(bias ? bias->nb[1] : 0u); args.u64(bias ? bias->nb[2] : 0u);
            args.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
            args.u64(kv_rows ? kv_rows->nb[1] : 0u);
            args.u32(static_cast<uint32_t>(kt_id));
            args.u32(static_cast<uint32_t>(vt_id));
            const uint64_t total_work = static_cast<uint64_t>(n_q) * n_h * n_batch;
            if (total_work == 0) return true;
            if (total_work > 0xffffffffULL) return false;
            return launch_args(runtime, "k_flash_attn_generic", static_cast<uint32_t>(total_work),
                               1, 1, 32, 1, 1, args);
        }
        default: return false;
    }
}
bool dispatch_top_k_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node) {
    (void)registry;
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    (void)src1;
    const uint32_t ne0 = static_cast<uint32_t>(node->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(node->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(node->ne[2]);
    const uint32_t ne3 = static_cast<uint32_t>(node->ne[3]);
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));
    (void)ne0; (void)ne1; (void)ne2; (void)ne3; (void)total;
    switch (node->op) {
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: {
            const uint32_t n = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t out_count = node->op == GGML_OP_ARGSORT ? n : static_cast<uint32_t>(node->ne[0]);
            const uint64_t n_rows64 = static_cast<uint64_t>(src0->ne[1]) * src0->ne[2] * src0->ne[3];
            if (n_rows64 == 0u || out_count == 0u) return true;
            if (n_rows64 > 0xffffffffULL || n > 0x80000000u) return false;
            const uint32_t n_rows = static_cast<uint32_t>(n_rows64);
            uint32_t P = 1;
            while (P < n) P <<= 1;
            const uint32_t asc = node->op == GGML_OP_TOP_K ? 0u :
                                 (op_i32(node, 0) == GGML_SORT_ORDER_ASC ? 1u : 0u);
            if (node->op == GGML_OP_TOP_K && n >= 256u && out_count > 0u && out_count < n) {
                if (n_rows >= 1u && n_rows <= 16u &&
                    src0->ne[2] == 1 && src0->ne[3] == 1 &&
                    node->ne[2] == 1 && node->ne[3] == 1 &&
                    n >= 16384u && out_count <= 2048u &&
                    src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_I32 &&
                    src0->nb[0] == 4u && node->nb[0] == 4u &&
                    src0->data != node->data && registry) {
                    if (void* topk_ws = registry->ensure_lmhead_topk_ws()) {
                        const uint32_t topk_nwg = std::max(10u, 80u / n_rows);
                        ArgBuf th;
                        th.ptr(src0->data); th.ptr(topk_ws); th.u32(n);
                        th.u64(src0->nb[1]); th.u32(topk_nwg);
                        if (!launch_args_static(runtime, "k_topk_40cu_hist", topk_nwg, n_rows, 1, 256, 1, 1, th)) return false;
                        if (!runtime.barrier()) return false;
                        ArgBuf te;
                        te.ptr(src0->data); te.ptr(node->data); te.ptr(topk_ws); te.u32(n); te.u32(out_count);
                        te.u64(src0->nb[1]); te.u64(node->nb[1]); te.u32(topk_nwg);
                        if (!launch_args_static(runtime, "k_topk_40cu_emit", topk_nwg, n_rows, 1, 256, 1, 1, te)) return false;
                        if (!runtime.barrier()) return false;
                        ArgBuf tf;
                        tf.ptr(src0->data); tf.ptr(node->data); tf.ptr(topk_ws); tf.u32(n); tf.u32(out_count);
                        tf.u64(src0->nb[1]); tf.u64(node->nb[1]);
                        return launch_args_static(runtime, "k_topk_40cu_finish", 1, n_rows, 1, 256, 1, 1, tf);
                    }
                }
                TopkOpArgs tk;
                tk.p[0] = src0->data; tk.dst = node->data;
                tk.a[0] = n; tk.a[1] = out_count;
                tk.a[2] = static_cast<uint32_t>(src0->ne[1]);
                tk.a[3] = static_cast<uint32_t>(src0->ne[2]);
                tk.nb[0] = src0->nb[1]; tk.nb[1] = src0->nb[2]; tk.nb[2] = src0->nb[3];
                tk.nb[3] = node->nb[1]; tk.nb[4] = node->nb[2]; tk.nb[5] = node->nb[3];
                tk.op = (n <= 4096u) ? 5u : 6u;
                return launch_topk_op(runtime, n_rows, 1, 1, 256, tk);
            }
            auto launch_argsort = [&](const void* s_ptr, void* d_ptr, uint32_t gx_a, uint32_t bx_a,
                                      uint32_t p0_a, uint32_t p1_a, uint32_t p2_a,
                                      uint32_t ne1_a, uint32_t ne2_a,
                                      uint64_t sn1, uint64_t sn2, uint64_t sn3,
                                      uint64_t dn1, uint64_t dn2, uint64_t dn3,
                                      uint32_t mode_a, bool is_st) -> bool {
                ArgBuf a;
                a.ptr(s_ptr); a.ptr(d_ptr);
                a.u32(n); a.u32(out_count); a.u32(asc); a.u32(n_rows);
                a.u32(p0_a); a.u32(p1_a); a.u32(p2_a);
                a.u32(ne1_a); a.u32(ne2_a);
                a.u64(sn1); a.u64(sn2); a.u64(sn3);
                a.u64(dn1); a.u64(dn2); a.u64(dn3);
                a.u32(mode_a);
                return is_st ? launch_args_static(runtime, "k_argsort_op", gx_a, 1, 1, bx_a, 1, 1, a)
                             : launch_args(runtime, "k_argsort_op", gx_a, 1, 1, bx_a, 1, 1, a);
            };
            if (n <= 8192u) {
                if (n_rows == 0u || out_count == 0u) return true;
                const uint32_t ne1_s = static_cast<uint32_t>(src0->ne[1]);
                const uint32_t ne2_s = static_cast<uint32_t>(src0->ne[2]);
                if (P <= 128u || (P == 256u && n_rows >= 20u) || (P == 512u && n_rows >= 40u)) {
                    const uint32_t wpr = (n_rows == 1u) ? 1u : 4u;
                    const uint32_t wm = (P <= 32u) ? 3u : (P == 64u) ? 4u : (P == 128u) ? 5u : (P == 256u) ? 6u : 7u;
                    return launch_argsort(src0->data, node->data, grid_for(n_rows, wpr), wpr * 32u,
                                          wpr, 0u, 0u, ne1_s, ne2_s,
                                          src0->nb[1], src0->nb[2], src0->nb[3],
                                          node->nb[1], node->nb[2], node->nb[3], wm, true);
                }
                if (P <= 1024u) {
                    const uint32_t lm = (P == 256u) ? 8u : (P == 512u) ? 9u : 10u;
                    const uint32_t lbx = (P == 256u) ? 64u : 128u;
                    return launch_argsort(src0->data, node->data, n_rows, lbx,
                                          0u, 0u, 0u, ne1_s, ne2_s,
                                          src0->nb[1], src0->nb[2], src0->nb[3],
                                          node->nb[1], node->nb[2], node->nb[3], lm, true);
                }
                const uint32_t rm = (n <= 2048u) ? 11u : (n <= 4096u) ? 12u : 13u;
                return launch_argsort(src0->data, node->data, n_rows, 256u,
                                      0u, 0u, 0u, ne1_s, ne2_s,
                                      src0->nb[1], src0->nb[2], src0->nb[3],
                                      node->nb[1], node->nb[2], node->nb[3], rm, true);
            }
            if (!registry) return false;
            const uint32_t ne1_s = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t ne2_s = static_cast<uint32_t>(src0->ne[2]);
            const uint64_t scratch_bytes = static_cast<uint64_t>(n_rows) * P * 4u;
            void * scratch = registry->ensure_scratch(static_cast<size_t>(scratch_bytes));
            if (!scratch) return false;
            if (!launch_argsort(nullptr, scratch, n_rows, 256u, P, 0u, 0u, ne1_s, ne2_s, 0, 0, 0, 0, 0, 0, 0u, false)) return false;
            if (!runtime.barrier()) return false;
            for (uint32_t ksz = 2u; ksz <= P; ksz <<= 1) {
                for (uint32_t j = ksz >> 1; j > 0u; j >>= 1) {
                    if (!launch_argsort(src0->data, scratch, n_rows, 256u, P, ksz, j, ne1_s, ne2_s,
                                        src0->nb[1], src0->nb[2], src0->nb[3], 0, 0, 0, 1u, false)) return false;
                    if (!runtime.barrier()) return false;
                }
            }
            return launch_argsort(scratch, node->data, n_rows, 256u, P, 0u, 0u, ne1_s, ne2_s,
                                  0, 0, 0, node->nb[1], node->nb[2], node->nb[3], 2u, false);
        }
        case GGML_OP_ADD_ID: {
            const ggml_tensor* ids = node->src[2];
            uint32_t amode = 0u, aslc = 0u;
            uint32_t agx = grid_for(total, 256), agy = 1u, abx = 256u;
            uint32_t ane0 = ne0;
            bool a_static = false;
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
                (ne0 & 3u) == 0u && ne0 > 0u &&
                src0->nb[0] == 4u && src1->nb[0] == 4u && node->nb[0] == 4u &&
                aligned16(src0->data) && aligned16(src1->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | src1->nb[1] |
                  node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0u) {
                const uint32_t n4 = ne0 >> 2;
                const uint64_t rows64 = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (n4 == 0u || rows64 == 0u) return true;
                if (rows64 <= 0xffffffffULL) {
                    ane0 = n4;
                    agy = static_cast<uint32_t>(rows64);
                    const uint64_t wg256 = rows64 * ((n4 + 511u) / 512u);
                    if (wg256 >= 40ULL) {
                        amode = 2u;
                        aslc = ((static_cast<uint64_t>(total) * 4ULL) >= (24ULL << 20)) ? 1u : 0u;
                        agx = grid_for(n4, 512u);
                        abx = 256u;
                        a_static = true;
                    } else {
                        amode = 1u;
                        agx = grid_for(n4, 64u);
                        abx = 64u;
                    }
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(ids->data); args.ptr(node->data);
            args.u32(ane0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(ids->nb[0]); args.u64(ids->nb[1]);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(amode); args.u32(aslc);
            return a_static ? launch_args_static(runtime, "k_add_id_f32", agx, agy, 1, abx, 1, 1, args)
                            : launch_args(runtime, "k_add_id_f32", agx, agy, 1, abx, 1, 1, args);
        }
        case GGML_OP_ACC:
        case GGML_OP_SET: {
            const bool is_acc = node->op == GGML_OP_ACC;
            const bool inplace = op_i32(node, 4) != 0;
            if (!inplace) {
                uint64_t rem = total;
                uint64_t off_e = 0u;
                const uint8_t* sp = static_cast<const uint8_t*>(src0->data);
                uint8_t* dp = static_cast<uint8_t*>(node->data);
                while (rem > 0u) {
                    const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(rem, 0xfffffffcu));
                    if (!launch_copy(runtime, sp + off_e * sizeof(float), dp + off_e * sizeof(float), chunk)) return false;
                    off_e += chunk;
                    rem -= chunk;
                }
                if (total > 0u && !runtime.barrier()) return false;
            }
            TboLayoutOpArgs o;
            o.p0 = src1->data; o.dst = node->data;
            o.a[0] = static_cast<uint32_t>(src1->ne[0]); o.a[1] = static_cast<uint32_t>(src1->ne[1]);
            o.a[2] = static_cast<uint32_t>(src1->ne[2]); o.a[3] = static_cast<uint32_t>(src1->ne[3]);
            o.s[0] = static_cast<uint32_t>(op_i32(node, 0));
            o.s[1] = static_cast<uint32_t>(op_i32(node, 1));
            o.s[2] = static_cast<uint32_t>(op_i32(node, 2));
            o.s[3] = static_cast<uint32_t>(op_i32(node, 3));
            o.s[4] = src1->nb[1]; o.s[5] = src1->nb[2]; o.s[6] = src1->nb[3];
            o.opcode = is_acc ? 0u : 1u;
            const uint64_t n = static_cast<uint64_t>(ggml_nelements(src1));
            return launch_tbo_layout_op(runtime, grid_for(n, 256), 1, 1, 256, o);
        }
        case GGML_OP_SUM: {
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = static_cast<uint32_t>(src0->ne[0]); m.u[1] = static_cast<uint32_t>(src0->ne[1]);
            m.u[2] = static_cast<uint32_t>(src0->ne[2]); m.u[3] = static_cast<uint32_t>(src0->ne[3]);
            m.u[4] = static_cast<uint32_t>(type_code(src0->type));
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.opcode = 3u;
            return launch_tbo_math_op(runtime, 1, 256, m);
        }
        case GGML_OP_CUMSUM: {
            const uint32_t rows = ne1 * ne2 * ne3;
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.s[0] = src0->nb[1]; m.s[1] = src0->nb[2]; m.s[2] = src0->nb[3];
            m.s[3] = node->nb[1]; m.s[4] = node->nb[2]; m.s[5] = node->nb[3];
            m.opcode = 4u;
            return launch_tbo_math_op(runtime, rows, 32, m);
        }
        case GGML_OP_COUNT_EQUAL: {
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = static_cast<uint32_t>(src0->ne[0]); m.u[1] = static_cast<uint32_t>(src0->ne[1]);
            m.u[2] = static_cast<uint32_t>(src0->ne[2]); m.u[3] = static_cast<uint32_t>(src0->ne[3]);
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.s[4] = src1->nb[0]; m.s[5] = src1->nb[1]; m.s[6] = src1->nb[2]; m.s[7] = src1->nb[3];
            m.opcode = 5u;
            return launch_tbo_math_op(runtime, 1, 256, m);
        }
        case GGML_OP_REPEAT: {
            if (total == 0) return true;
            uint32_t rmode = 0u, rtot = 0u, rslc = 0u;
            uint32_t rgx = grid_for(total, 256), rgy = 1u;
            bool r_static = false;
            {
                const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
                const uint32_t a_ne0 = static_cast<uint32_t>(src0->ne[0]);
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const bool use_nt_dst = (total * es) >= (24ULL << 20);
                const bool d_al16 = aligned16(node->data) && ((node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0u;
                const bool s_al16 = aligned16(src0->data) && ((src0->nb[1] | src0->nb[2] | src0->nb[3]) & 15u) == 0u;
                const bool s_ales = ((reinterpret_cast<uintptr_t>(src0->data) | src0->nb[1] | src0->nb[2] | src0->nb[3]) & (es - 1u)) == 0u;
                const bool can_v4 = (es == 4u && src0->nb[0] == 4u && node->nb[0] == 4u && (ne0 & 3u) == 0u &&
                                     d_al16 && ((a_ne0 == 1u && s_ales) || ((a_ne0 & 3u) == 0u && s_al16)));
                const bool can_v8 = (es == 2u && src0->nb[0] == 2u && node->nb[0] == 2u && (ne0 & 7u) == 0u &&
                                     d_al16 && ((a_ne0 == 1u && s_ales) || ((a_ne0 & 7u) == 0u && s_al16)));
                if (can_v4 || can_v8) {
                    const uint32_t sh_v = can_v4 ? 2u : 3u;
                    const uint32_t nv = ne0 >> sh_v;
                    const uint64_t total_v = static_cast<uint64_t>(nv) * rows;
                    rslc = use_nt_dst ? 1u : 0u;
                    if (nv >= 64u && rows <= 0xffffffffULL) {
                        rmode = can_v4 ? 1u : 3u;
                        rgx = grid_for(nv, 1024u);
                        rgy = static_cast<uint32_t>(rows);
                        r_static = true;
                    } else if (total_v <= 0x7fffffffULL) {
                        rmode = can_v4 ? 2u : 4u;
                        rtot = static_cast<uint32_t>(total_v) | (ggml_is_contiguous(node) ? (1u << 31) : 0u);
                        rgx = grid_for(total_v, 1024u);
                    }
                }
                if (rmode == 0u && (es == 4u || es == 2u) && total <= 0xffffffffULL &&
                    ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(node->data) |
                      src0->nb[0] | src0->nb[1] | src0->nb[2] | src0->nb[3] |
                      node->nb[0] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0u) {
                    rmode = (es == 4u) ? 5u : 6u;
                    rtot = static_cast<uint32_t>(total);
                    rgx = grid_for(total, 1024u);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u32(rtot); args.u32(rmode); args.u32(rslc);
            return r_static ? launch_args_static(runtime, "k_repeat_generic", rgx, rgy, 1, 256, 1, 1, args)
                            : launch_args(runtime, "k_repeat_generic", rgx, rgy, 1, 256, 1, 1, args);
        }
        case GGML_OP_REPEAT_BACK: {
            if (node->ne[0] <= 0 || node->ne[1] <= 0 || node->ne[2] <= 0 || node->ne[3] <= 0) return false;
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.u[4] = static_cast<uint32_t>(src0->ne[0] / node->ne[0]);
            m.u[5] = static_cast<uint32_t>(src0->ne[1] / node->ne[1]);
            m.u[6] = static_cast<uint32_t>(src0->ne[2] / node->ne[2]);
            m.u[7] = static_cast<uint32_t>(src0->ne[3] / node->ne[3]);
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.s[4] = node->nb[0]; m.s[5] = node->nb[1]; m.s[6] = node->nb[2]; m.s[7] = node->nb[3];
            m.opcode = 6u;
            return launch_tbo_math_op(runtime, grid_for(total, 256), 256, m);
        }
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK: {
            TboMathOpArgs m;
            m.p0 = node->data; m.p1 = src0->data; m.p4 = src1->data;
            m.u[0] = ne0; m.u[1] = ne1; m.u[2] = ne2; m.u[3] = ne3;
            m.u[4] = static_cast<uint32_t>(type_code(src0->type));
            m.u[5] = (node->op == GGML_OP_SILU_BACK) ? 1u : 0u;
            m.s[0] = src0->nb[0]; m.s[1] = src0->nb[1]; m.s[2] = src0->nb[2]; m.s[3] = src0->nb[3];
            m.s[4] = src1->nb[0]; m.s[5] = src1->nb[1]; m.s[6] = src1->nb[2]; m.s[7] = src1->nb[3];
            m.s[8] = node->nb[0]; m.s[9] = node->nb[1]; m.s[10] = node->nb[2]; m.s[11] = node->nb[3];
            m.opcode = 7u;
            return launch_tbo_math_op(runtime, grid_for(total, 256), 256, m);
        }
        default: return false;
    }
}
bool dispatch_ssm_gdn_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const uint32_t ne0 = static_cast<uint32_t>(node->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(node->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(node->ne[2]);
    const uint32_t ne3 = static_cast<uint32_t>(node->ne[3]);
    (void)ne0; (void)ne1; (void)ne2; (void)ne3;
    switch (node->op) {
        case GGML_OP_SSM_CONV: {
            const uint32_t nc = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(node->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(node->ne[2]);
            if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && src1->nb[0] == 4u && node->nb[0] == 4u) {
                if (__builtin_expect(kfd_tree_state().active, 0) && registry &&
                    nc == 4u && nt == kfd_tree_state().B && ns == 1u &&
                    src0->ne[0] == static_cast<int64_t>(3u + nt)) {
                    return kfd_tree_dispatch_conv_verify(runtime, registry, src0, nullptr, src1,
                                                         nullptr, node, nr, nt, ns, 0u, false, true);
                }
                if (nt == 1u) {
                    return launch_ssm_conv_op(runtime, grid_for(nr, 256), ns, 1, 256,
                                              src0->data, src1->data, node->data, 0u, nc, nr, 1u, ns,
                                              src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[0], src1->nb[1],
                                              node->nb[0], node->nb[1], node->nb[2], 1u);
                }
                if (nc <= 16u) {
                    if (nc == 4u && nr >= 64u && nt >= 32u &&
                        (src0->nb[1] & 3u) == 0u && (src0->nb[2] & 3u) == 0u &&
                        aligned16(node->data) && (node->nb[1] & 15u) == 0u && (node->nb[2] & 15u) == 0u &&
                        (static_cast<uint64_t>(nr - 1u) * src0->nb[1] + static_cast<uint64_t>(nt + 3u) * 4u) <= 0x7fffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data);
                        fargs.u32(nc); fargs.u32(nr); fargs.u32(nt); fargs.u32(ns);
                        fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src1->nb[1]);
                        fargs.u64(node->nb[1]); fargs.u64(node->nb[2]);
                        fargs.u32(0u);
                        fargs.ptr(nullptr); fargs.u64(0u); fargs.u64(0u);
                        fargs.ptr(nullptr); fargs.u64(0u); fargs.u64(0u);
                        return launch_args(runtime, "k_mall_ssm_conv_f32_64x64",
                                           (nr + 63u) / 64u, (nt + 63u) / 64u, ns, 256, 1, 1, fargs);
                    }
                    return launch_ssm_conv_op(runtime, (nr + 31u) / 32u, (nt + 31u) / 32u, ns, 256,
                                              src0->data, src1->data, node->data, 0u, nc, nr, nt, ns,
                                              src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[0], src1->nb[1],
                                              node->nb[0], node->nb[1], node->nb[2], 3u);
                }
            }
            return launch_ssm_conv_op(runtime, grid_for(static_cast<uint64_t>(nr) * nt * ns, 256), 1, 1, 256,
                                      src0->data, src1->data, node->data, static_cast<uint32_t>(type_code(src0->type)),
                                      nc, nr, nt, ns,
                                      src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[0], src1->nb[1],
                                      node->nb[0], node->nb[1], node->nb[2], 0u);
        }
        case GGML_OP_SSM_SCAN: {
            const ggml_tensor* s_in = src0;
            const ggml_tensor* x = src1;
            const ggml_tensor* dt = node->src[2];
            const ggml_tensor* A = node->src[3];
            const ggml_tensor* B = node->src[4];
            const ggml_tensor* C = node->src[5];
            const ggml_tensor* ids = node->src[6];
            const uint32_t nc = static_cast<uint32_t>(s_in->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(s_in->ne[1]);
            const uint32_t nh = static_cast<uint32_t>(x->ne[1]);
            const uint32_t ng = static_cast<uint32_t>(B->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(x->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(x->ne[3]);
            const uint32_t K = static_cast<uint32_t>(op_i32(node, 0));
            const uint64_t s_off = static_cast<uint64_t>(ggml_nelements(x)) * 4u;
            ArgBuf args;
            args.ptr(s_in->data); args.ptr(x->data); args.ptr(dt->data); args.ptr(A->data);
            args.ptr(B->data); args.ptr(C->data); args.ptr(ids->data); args.ptr(node->data); args.ptr(nullptr);
            args.u32(nc); args.u32(nr); args.u32(nh); args.u32(ng); args.u32(nt); args.u32(ns);
            args.u32(K); args.u32(static_cast<uint32_t>(A->ne[0]));
            args.u64(s_off);
            args.u64(s_in->nb[2]); args.u64(s_in->nb[3]);
            args.u64(x->nb[2]); args.u64(x->nb[3]);
            args.u64(dt->nb[1]); args.u64(dt->nb[2]);
            args.u64(B->nb[2]); args.u64(B->nb[3]);
            args.u64(C->nb[2]); args.u64(C->nb[3]);
            if (K == 1u && nc >= 1u && nr >= 1u &&
                nh >= 1u && ng >= 1u && (nh % ng) == 0u && ns >= 1u) {
                const bool no_wmma_ssm = kfd_config().no_wmma;
                const bool use_chunk_w14b = !no_wmma_ssm && A->ne[0] == 1 && nr >= 8u && registry &&
                    ((nc > 128u && nt >= 16u) || (nc <= 128u && nt >= 64u));
                if (use_chunk_w14b) {
                    const uint32_t nc_pad   = (nc + 15u) & ~15u;
                    const uint32_t c_tiles  = (nc_pad + 127u) / 128u;
                    const uint32_t M_tot    = (nt + 63u) / 64u;
                    const uint32_t r_tiles  = (nr + 15u) / 16u;
                    const uint32_t r_blks   = (nr + 63u) / 64u;
                    const uint64_t h32_per_m = static_cast<uint64_t>(ns) * nh * nr * nc_pad * sizeof(float);
                    const uint64_t h16_per_m = static_cast<uint64_t>(ns) * nh * nr * nc_pad * sizeof(uint16_t);
                    const uint64_t g_per_m   = static_cast<uint64_t>(ns) * nh * sizeof(float);
                    const uint64_t sc_per_m  = static_cast<uint64_t>(ns) * nh * c_tiles * r_tiles * sizeof(float);
                    const uint64_t cb_per_m  = static_cast<uint64_t>(ns) * ng * 4096u * sizeof(float);
                    const uint64_t per_m     = h32_per_m + h16_per_m + g_per_m + sc_per_m + cb_per_m + 1024u;
                    const uint64_t mall_budget = (30ULL << 20);
                    uint32_t M_seg = M_tot;
                    if (per_m * M_seg > mall_budget) {
                        M_seg = static_cast<uint32_t>(mall_budget / per_m);
                        if (M_seg < 1u) M_seg = 1u;
                        if (M_seg > M_tot) M_seg = M_tot;
                    }
                    const uint64_t h32_bytes = h32_per_m * M_seg;
                    const uint64_t h16_bytes = h16_per_m * M_seg;
                    const uint64_t g_bytes   = g_per_m * M_seg;
                    const uint64_t sc_bytes  = sc_per_m * M_seg;
                    const uint64_t cb_bytes  = cb_per_m * M_seg;
                    const uint64_t h16_off   = (h32_bytes + 255u) & ~uint64_t(255u);
                    const uint64_t g_off     = (h16_off + h16_bytes + 255u) & ~uint64_t(255u);
                    const uint64_t sc_off    = (g_off + g_bytes + 255u) & ~uint64_t(255u);
                    const uint64_t cb_off    = (sc_off + sc_bytes + 255u) & ~uint64_t(255u);
                    const uint64_t tot_scr   = cb_off + cb_bytes;
                    if (tot_scr <= (64ULL << 20)) {
                        void* scr_base = registry->ensure_scratch(static_cast<size_t>(tot_scr));
                        if (scr_base) {
                            uint8_t* sb   = static_cast<uint8_t*>(scr_base);
                            void* scr_H32 = sb;
                            void* scr_H16 = sb + h16_off;
                            void* scr_G   = sb + g_off;
                            void* scr_sc  = sb + sc_off;
                            void* scr_CB  = sb + cb_off;

                            for (uint32_t c_start = 0u; c_start < M_tot; c_start += M_seg) {
                                const uint32_t cur_M   = std::min(M_seg, M_tot - c_start);
                                const uint32_t seg_t0  = c_start * 64u;
                                const uint32_t use_ids = (c_start == 0u) ? 1u : 0u;
                                if (c_start > 0u) {
                                    if (!runtime.barrier()) return false;
                                }

                                ArgBuf s0_args;
                                s0_args.ptr(x->data); s0_args.ptr(dt->data); s0_args.ptr(A->data);
                                s0_args.ptr(B->data); s0_args.ptr(C->data);
                                s0_args.ptr(scr_CB); s0_args.ptr(nullptr);
                                s0_args.u32(nc); s0_args.u32(nc_pad); s0_args.u32(nr); s0_args.u32(nh);
                                s0_args.u32(ng); s0_args.u32(nt); s0_args.u32(ns);
                                s0_args.u32(cur_M); s0_args.u32(seg_t0); s0_args.u32(r_blks);
                                s0_args.u64(x->nb[2]); s0_args.u64(x->nb[3]);
                                s0_args.u64(dt->nb[1]); s0_args.u64(dt->nb[2]);
                                s0_args.u64(B->nb[2]); s0_args.u64(B->nb[3]);
                                s0_args.u64(C->nb[2]); s0_args.u64(C->nb[3]);
                                s0_args.u32(0u);
                                if (!launch_args(runtime, "k_ssm_chunk_prep_f32",
                                                 10u, ng * ns, cur_M, 128, 1, 1, s0_args)) return false;

                                ArgBuf s1_args;
                                s1_args.ptr(x->data); s1_args.ptr(dt->data); s1_args.ptr(A->data);
                                s1_args.ptr(B->data); s1_args.ptr(C->data);
                                s1_args.ptr(scr_H32); s1_args.ptr(scr_G);
                                s1_args.u32(nc); s1_args.u32(nc_pad); s1_args.u32(nr); s1_args.u32(nh);
                                s1_args.u32(ng); s1_args.u32(nt); s1_args.u32(ns);
                                s1_args.u32(cur_M); s1_args.u32(seg_t0); s1_args.u32(r_blks);
                                s1_args.u64(x->nb[2]); s1_args.u64(x->nb[3]);
                                s1_args.u64(dt->nb[1]); s1_args.u64(dt->nb[2]);
                                s1_args.u64(B->nb[2]); s1_args.u64(B->nb[3]);
                                s1_args.u64(C->nb[2]); s1_args.u64(C->nb[3]);
                                s1_args.u32(1u);
                                if (!launch_args(runtime, "k_ssm_chunk_prep_f32",
                                                 r_blks * c_tiles, nh * ns, cur_M, 128, 1, 1, s1_args)) return false;
                                if (!runtime.barrier()) return false;

                                ArgBuf s2_args;
                                s2_args.ptr(s_in->data); s2_args.ptr(ids->data); s2_args.ptr(A->data); s2_args.ptr(C->data);
                                s2_args.ptr(scr_H32); s2_args.ptr(scr_H16); s2_args.ptr(scr_G); s2_args.ptr(scr_sc);
                                s2_args.ptr(node->data); s2_args.ptr(nullptr);
                                s2_args.u32(nc); s2_args.u32(nc_pad); s2_args.u32(nr); s2_args.u32(nh);
                                s2_args.u32(ng); s2_args.u32(nt); s2_args.u32(ns);
                                s2_args.u32(cur_M); s2_args.u32(seg_t0); s2_args.u32(r_tiles); s2_args.u32(c_tiles);
                                s2_args.u32(use_ids);
                                s2_args.u64(s_off); s2_args.u64(s_in->nb[2]); s2_args.u64(s_in->nb[3]);
                                s2_args.u64(0u); s2_args.u64(0u); s2_args.u64(0u);
                                s2_args.u32(0u);
                                if (!launch_args(runtime, "k_ssm_chunk_post_f32",
                                                 r_tiles, c_tiles, nh * ns, 256, 1, 1, s2_args)) return false;
                                if (!runtime.barrier()) return false;

                                ArgBuf s3_args;
                                s3_args.ptr(x->data); s3_args.ptr(dt->data); s3_args.ptr(A->data); s3_args.ptr(C->data);
                                s3_args.ptr(scr_H32); s3_args.ptr(scr_H16); s3_args.ptr(scr_CB); s3_args.ptr(scr_sc);
                                s3_args.ptr(node->data); s3_args.ptr(nullptr);
                                s3_args.u32(nc); s3_args.u32(nc_pad); s3_args.u32(nr); s3_args.u32(nh);
                                s3_args.u32(ng); s3_args.u32(nt); s3_args.u32(ns);
                                s3_args.u32(cur_M); s3_args.u32(seg_t0); s3_args.u32(r_tiles); s3_args.u32(c_tiles);
                                s3_args.u32(0u);
                                s3_args.u64(x->nb[2]); s3_args.u64(x->nb[3]);
                                s3_args.u64(dt->nb[1]); s3_args.u64(dt->nb[2]);
                                s3_args.u64(C->nb[2]); s3_args.u64(C->nb[3]);
                                s3_args.u32(1u);
                                if (!launch_args(runtime, "k_ssm_chunk_post_f32",
                                                 r_blks, nh * ns, cur_M, 128, 1, 1, s3_args)) return false;
                            }
                            return true;
                        }
                    }
                }
                if (!(!no_wmma_ssm && A->ne[0] == 1 && nt >= 16u && nr >= 8u && nc <= 128u)) {
                    ArgBuf fargs;
                    fargs.ptr(s_in->data); fargs.ptr(x->data); fargs.ptr(dt->data);
                    fargs.ptr(A->data); fargs.ptr(B->data); fargs.ptr(C->data);
                    fargs.ptr(ids->data); fargs.ptr(node->data); fargs.ptr(nullptr);
                    fargs.u32(nc); fargs.u32(nr); fargs.u32(nh); fargs.u32(ng); fargs.u32(nt); fargs.u32(ns);
                    fargs.u32(static_cast<uint32_t>(A->ne[0]));
                    fargs.u64(s_off);
                    fargs.u64(s_in->nb[2]); fargs.u64(s_in->nb[3]);
                    fargs.u64(x->nb[2]); fargs.u64(x->nb[3]);
                    fargs.u64(dt->nb[1]); fargs.u64(dt->nb[2]);
                    fargs.u64(B->nb[2]); fargs.u64(B->nb[3]);
                    fargs.u64(C->nb[2]); fargs.u64(C->nb[3]);
                    fargs.u32((kfd_nt_enabled() && g_nt_ssm_large) ? 1u : 0u);
                    if (nc <= 256u) {
                        return launch_args(runtime, "k_ssm_scan_dec_f32", grid_for(nr, 4), nh, ns, 128, 1, 1, fargs);
                    }
                    args.u32((kfd_nt_enabled() && g_nt_ssm_large) ? 1u : 0u);
                    args.u32(1u); // is_dec_wide=1
                    return launch_args(runtime, "k_ssm_scan_f32", nr, nh, ns, 128, 1, 1, args);
                }
            }
            if (K == 1u && nc <= 128u) {
                const bool no_wmma_ssm = kfd_config().no_wmma;
                if (!no_wmma_ssm && A->ne[0] == 1 && nt >= 16u && nr >= 8u) {
                    ArgBuf cargs;
                    cargs.ptr(s_in->data); cargs.ptr(x->data); cargs.ptr(dt->data);
                    cargs.ptr(A->data); cargs.ptr(B->data); cargs.ptr(C->data);
                    cargs.ptr(ids->data); cargs.ptr(node->data); cargs.ptr(nullptr);
                    cargs.u32(nc); cargs.u32(nr); cargs.u32(nh); cargs.u32(ng); cargs.u32(nt); cargs.u32(ns);
                    cargs.u64(s_off);
                    cargs.u64(s_in->nb[2]); cargs.u64(s_in->nb[3]);
                    cargs.u64(x->nb[2]); cargs.u64(x->nb[3]);
                    cargs.u64(dt->nb[1]); cargs.u64(dt->nb[2]);
                    cargs.u64(B->nb[2]); cargs.u64(B->nb[3]);
                    cargs.u64(C->nb[2]); cargs.u64(C->nb[3]);
                    return launch_args(runtime, "k_ssm_scan_wmma_f32", grid_for(nr, 16), nh, ns, 128, 1, 1, cargs);
                }
            }
            args.u32(0u); args.u32(0u); // kfd_slc=0, is_dec_wide=0
            return launch_args(runtime, "k_ssm_scan_f32", ns * nh, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_RWKV_WKV6: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[5]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            if (S == 64u || S == 128u) {
                if (S == 64u && H > 0u && (T / ns) >= 16u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[4]->data) &&
                    aligned16(node->src[5]->data) && aligned16(node->data)) {
                    return launch_recurrent_op(runtime, ns * H * 2u, 128,
                        src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, nullptr,
                        node->src[5]->data, node->data, S, H, T, ns, T / ns, 0.0f, 0u, 1u);
                }
                return launch_recurrent_op(runtime, ns * H * (S / 16u), 128,
                    src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, nullptr,
                    node->src[5]->data, node->data, S, H, T, ns, T / ns, 0.0f, 0u, (S == 64u) ? 2u : 3u);
            }
            return launch_recurrent_op(runtime, ns * H, 32,
                src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, nullptr,
                node->src[5]->data, node->data, S, H, T, ns, T / ns, 0.0f, 0u, 0u);
        }
        case GGML_OP_GATED_LINEAR_ATTN: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[4]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            const float sc = op_f32(node, 0);
            if (S == 64u || S == 128u) {
                if (S == 128u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[3]->data) &&
                    aligned16(node->src[4]->data) && aligned16(node->data)) {
                    return launch_recurrent_op(runtime, ns * H * 8u, 128,
                        src0->data, src1->data, node->src[2]->data, node->src[3]->data, nullptr, nullptr,
                        node->src[4]->data, node->data, S, H, T, ns, T / ns, sc, 1u, 3u);
                }
                return launch_recurrent_op(runtime, ns * H * (S / 32u), 128,
                    src0->data, src1->data, node->src[2]->data, node->src[3]->data, nullptr, nullptr,
                    node->src[4]->data, node->data, S, H, T, ns, T / ns, sc, 1u, (S == 64u) ? 1u : 2u);
            }
            return launch_recurrent_op(runtime, ns * H, 32,
                src0->data, src1->data, node->src[2]->data, node->src[3]->data, nullptr, nullptr,
                node->src[4]->data, node->data, S, H, T, ns, T / ns, sc, 1u, 0u);
        }
        case GGML_OP_RWKV_WKV7: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[6]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            if (S == 64u || S == 128u) {
                if (S == 64u && H > 0u && (T / ns) >= 16u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[3]->data) &&
                    aligned16(node->src[4]->data) && aligned16(node->src[5]->data) && aligned16(node->data)) {
                    return launch_recurrent_op(runtime, ns * H * 2u, 128,
                        src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, node->src[5]->data,
                        node->src[6]->data, node->data, S, H, T, ns, T / ns, 0.0f, 2u, 1u);
                }
                return launch_recurrent_op(runtime, ns * H * (S / 16u), 128,
                    src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, node->src[5]->data,
                    node->src[6]->data, node->data, S, H, T, ns, T / ns, 0.0f, 2u, (S == 64u) ? 2u : 3u);
            }
            return launch_recurrent_op(runtime, ns * H, 32,
                src0->data, src1->data, node->src[2]->data, node->src[3]->data, node->src[4]->data, node->src[5]->data,
                node->src[6]->data, node->data, S, H, T, ns, T / ns, 0.0f, 2u, 0u);
        }
        case GGML_OP_GATED_DELTA_NET: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* g = node->src[3];
            const ggml_tensor* beta = node->src[4];
            const ggml_tensor* state = node->src[5];
            const ggml_tensor* pk = node->src[6];
            const ggml_tensor* pv = node->src[7];
            const ggml_tensor* pgb = node->src[8];
            const ggml_tensor* nrep = node->src[9];
            const uint32_t S = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t K = static_cast<uint32_t>(op_i32(node, 0));
            const uint32_t kda = (g->ne[0] == v->ne[0]) ? 1u : 0u;
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            const bool has_replay = pk != nullptr;
            const int32_t n_pend = has_replay ? op_i32(node, 1) : 0;
            const uint32_t keep = (has_replay && op_i32(node, 2) != 0) ? 1u : 0u;
            const uint32_t qkv_type = static_cast<uint32_t>(type_code(q->type));
            const bool gdn_al16 = aligned16(q->data) && aligned16(k->data) && aligned16(v->data) && aligned16(state->data) &&
                ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[1] | k->nb[2] | k->nb[3] | v->nb[1] | v->nb[2] | v->nb[3] |
                  (ns > 1u ? state->nb[3] : 0u)) & 15u) == 0u;
            if (__builtin_expect(kfd_tree_state().active, 0) && registry &&
                !has_replay && keep == 0u && K >= 1u && S == 128u && !kda && qkv_type == 0u &&
                nt == kfd_tree_state().B && ns == 1u &&
                q->nb[0] == 4u && k->nb[0] == 4u && v->nb[0] == 4u) {
                const uint64_t dst_elems = static_cast<uint64_t>(S) * H * nt * ns;
                void* state_out = static_cast<uint8_t*>(node->data) + dst_elems * sizeof(float);
                const void* tail_hi = static_cast<const uint8_t*>(node->data) + ggml_nbytes(node);
                if (!kfd_tree_dispatch_gdn_verify(runtime, registry, q, k, v, g, beta, state,
                                                  node->data, state_out, H, nt, ns, neq1, nek1, rq3, rk3,
                                                  0.0f, 0.0f, 0.0f, 0.0f,
                                                  (K > 1u) ? state_out : nullptr, (K > 1u) ? tail_hi : nullptr)) {
                    return false;
                }
                if (K == 1u) {
                    const uint64_t st_words = static_cast<uint64_t>(S) * S * H * ns;
                    if (st_words <= 0xffffffffULL) {
                        return launch_copy(runtime, state->data, state_out, static_cast<uint32_t>(st_words));
                    }
                    return false;
                }
                return true;
            }
            if (!has_replay && keep == 0u && K == 1u && (S == 64u || (S == 128u && (kda || gdn_al16))) && qkv_type == 0u &&
                q->nb[0] == 4u && k->nb[0] == 4u && v->nb[0] == 4u) {
                if (S == 128u && !kda && gdn_al16 && nt <= 31u && neq1 > 0u && nek1 > 0u && !kfd_gdn_use_nt(state->data)) {
                    ArgBuf fa;
                    fa.ptr(q->data); fa.ptr(k->data); fa.ptr(v->data);
                    fa.ptr(g->data); fa.ptr(beta->data); fa.ptr(state->data);
                    fa.ptr(node->data); fa.ptr(nullptr);
                    fa.u32(H); fa.u32(nt); fa.u32(ns); fa.u32(neq1); fa.u32(nek1);
                    fa.u32(rq3); fa.u32(rk3);
                    fa.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
                    fa.u64(q->nb[1]); fa.u64(q->nb[2]); fa.u64(q->nb[3]);
                    fa.u64(k->nb[1]); fa.u64(k->nb[2]); fa.u64(k->nb[3]);
                    fa.u64(v->nb[1]); fa.u64(v->nb[2]); fa.u64(v->nb[3]);
                    fa.u64(g->nb[1]); fa.u64(g->nb[2]); fa.u64(g->nb[3]);
                    fa.u64(beta->nb[1]); fa.u64(beta->nb[2]); fa.u64(beta->nb[3]);
                    return launch_args(runtime, "k_mall_gdn_s128_t1", 16u, H, ns, 64, 1, 1, fa);
                }
                const uint32_t wgs_per_head = (S == 128u) ? 8u : 4u;
                const uint32_t fmode = (S == 128u) ? (kda ? 3u : 4u) : (kda ? 2u : 1u);
                const uint32_t slc_u = (S == 128u && !kda && kfd_gdn_use_nt(state->data)) ? 1u : 0u;
                if (S == 128u && !kda && nt >= 16u && nek1 > 0u && (H % nek1) == 0u &&
                    launch_gdn_wmma_c64(runtime, registry, q, k, v, g, beta, state,
                                        node->data, nullptr, H, nt, ns, neq1, nek1, rq3, rk3,
                                        0.0f, 0.0f, 0.0f, 0.0f, slc_u, fmode)) {
                    return true;
                }
                return launch_gdn_unified(runtime, ns * H * wgs_per_head, 128,
                    q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr,
                    node->data, nullptr, qkv_type, S, H, nt, ns, K, kda, neq1, nek1, rq3, rk3,
                    0, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, slc_u, fmode);
            }
            const bool gdn_fast_s128 = (S == 128u && kda == 0u && qkv_type == 0u);
            const uint32_t gdn_gx = gdn_fast_s128 ? (ns * H * 8u) : (ns * H);
            const uint32_t gdn_bx = gdn_fast_s128 ? 128u : 32u;
            return launch_gdn_unified(runtime, gdn_gx, gdn_bx,
                q, k, v, g, beta, state, pk, pv, pgb, nrep,
                node->data, nullptr, qkv_type, S, H, nt, ns, K, kda, neq1, nek1, rq3, rk3,
                n_pend, keep, has_replay ? 1u : 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u);
        }
        case GGML_OP_LIGHTNING_INDEXER: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* w = node->src[2];
            const ggml_tensor* m = node->src[3];
            const uint32_t hsk = static_cast<uint32_t>(q->ne[0]);
            const uint32_t nh = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nb_tokens = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_streams = static_cast<uint32_t>(q->ne[3]);
            const uint32_t n_kv = static_cast<uint32_t>(k->ne[2]);
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(w->data); args.ptr(m->data); args.ptr(node->data);
            args.u32(hsk); args.u32(nh); args.u32(nb_tokens); args.u32(n_streams); args.u32(n_kv);
            args.u32(static_cast<uint32_t>(m->ne[3]));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(w->nb[1]); args.u64(w->nb[3]);
            args.u64(m->nb[1]); args.u64(m->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[3]);
            const bool no_wmma_li = kfd_config().no_wmma;
            const bool k_is_f16 = (k->type == GGML_TYPE_F16 && k->nb[0] == 2u);
            const bool k_is_f32 = (k->type == GGML_TYPE_F32 && k->nb[0] == 4u);
            if ((k_is_f32 || k_is_f16) && q->type == GGML_TYPE_F32 && q->nb[0] == 4u && w->nb[0] == 4u &&
                (reinterpret_cast<uintptr_t>(q->data) & 15u) == 0 && (reinterpret_cast<uintptr_t>(k->data) & 15u) == 0 &&
                (q->nb[1] & 15u) == 0 && (q->nb[2] & 15u) == 0 && (q->nb[3] & 15u) == 0 &&
                (k->nb[2] & 15u) == 0 && (k->nb[3] & 15u) == 0) {
                const uint32_t k_f16_bit = k_is_f16 ? 16u : 0u;
                if (!no_wmma_li && hsk == 128u && nh <= 16u && nb_tokens >= 16u && n_kv >= 16u) {
                    if (nh >= 1u && nh <= 4u) {
                        const uint32_t gy = grid_for(nb_tokens, 64u);
                        const uint32_t n_kv_tiles = grid_for(n_kv, 128u);
                        const uint32_t min_wgs = (nh <= 2u) ? 80u : 40u;
                        uint32_t gx = (min_wgs + gy * n_streams - 1u) / (gy * n_streams);
                        if (gx < 1u) gx = 1u;
                        if (n_kv_tiles >= 5u && ((gx * gy * n_streams) % 40u) != 0u) {
                            uint32_t best_gx = gx;
                            uint32_t best_waste = 40u - ((gx * gy * n_streams) % 40u);
                            for (uint32_t c = gx; c <= 5u && c <= n_kv_tiles; ++c) {
                                uint32_t w_rem = (c * gy * n_streams) % 40u;
                                uint32_t waste = (w_rem == 0u) ? 0u : (40u - w_rem);
                                if (waste < best_waste) { best_waste = waste; best_gx = c; }
                            }
                            gx = best_gx;
                        }
                        if (gx > n_kv_tiles) gx = n_kv_tiles;
                        args.u32(gx); args.u32(((nh <= 2u) ? 4u : 5u) | k_f16_bit);
                        return launch_args_static(runtime, "k_lightning_indexer", gx, gy, n_streams, 256, 1, 1, args);
                    }
                    args.u32(0u); args.u32(3u | k_f16_bit);
                    return launch_args_static(runtime, "k_lightning_indexer",
                                              grid_for(n_kv, 64), grid_for(nb_tokens, 128), n_streams, 256, 1, 1, args);
                }
                if (!no_wmma_li && nb_tokens >= 8u && n_kv >= 16u && hsk >= 16u) {
                    args.u32(0u); args.u32(1u | k_f16_bit);
                    return launch_args_static(runtime, "k_lightning_indexer",
                                              grid_for(n_kv, 64), grid_for(nb_tokens, 64), n_streams, 128, 1, 1, args);
                }
                if (hsk == 128u && nh >= 1u && nh <= 4u) {
                    args.u32(0u); args.u32(6u | k_f16_bit);
                    return launch_args_static(runtime, "k_lightning_indexer",
                                              grid_for(n_kv, 32u), nb_tokens, n_streams, 256, 1, 1, args);
                }
                if ((hsk & 3u) == 0 && nh * hsk <= 2048u && nh <= 64u) {
                    args.u32(0u); args.u32(2u | k_f16_bit);
                    return launch_args_static(runtime, "k_lightning_indexer",
                                              grid_for(n_kv, 8), nb_tokens, n_streams, 256, 1, 1, args);
                }
            }
            const int ktype = kv_type_id(k->type);
            if (ktype < 0) return false;
            const uint64_t li_grid = static_cast<uint64_t>(n_kv) * nb_tokens * n_streams;
            if (li_grid == 0 || li_grid > 0xffffffffULL) return li_grid == 0;
            args.u32(static_cast<uint32_t>(ktype)); args.u32(0u);
            return launch_args_static(runtime, "k_lightning_indexer",
                                      static_cast<uint32_t>(li_grid),
                                      1, 1, 32, 1, 1, args);
        }
        default: return false;
    }
}

static inline bool kfd_li_filter_enabled() {
    return kfd_config().li_filter;
}

static inline bool kfd_li_filter_kernels_ready(KfdRuntime& runtime) {
    static const KfdRuntime* cached_rt = nullptr;
    static bool cached_ok = false;
    if (cached_rt == &runtime) return cached_ok;
    const bool ok = runtime.find_kernel("k_li_sample_f16") != nullptr &&
                    runtime.find_kernel("k_li_topk_thresh") != nullptr &&
                    runtime.find_kernel("k_li_filter_prefill") != nullptr &&
                    runtime.find_kernel("k_li_filter_decode") != nullptr &&
                    runtime.find_kernel("k_li_topk_cand") != nullptr;
    cached_rt = &runtime;
    cached_ok = ok;
    return ok;
}

// Opt-in (GGML_KFD_LI_FILTER=1) fused 4-stage exact Lightning Indexer + Top-K launcher.
// Avoids materializing the [nb_tokens, n_kv] dense score matrix while staying 100% bit-exact
// (lowest-ID tie-breaking and in-kernel exact fallback on overflow or -inf threshold).
// Returns false if disabled, unsupported, or insufficient scratch -> caller runs dense LI + TOP_K.
bool kfd_li_topk_filtered(KfdRuntime& runtime, KfdRegistry* registry,
                          const ggml_tensor* li_node, const ggml_tensor* tk_node) {
    if (!kfd_li_filter_enabled() || !registry || !li_node || !tk_node) return false;
    if (li_node->op != GGML_OP_LIGHTNING_INDEXER || tk_node->op != GGML_OP_TOP_K) return false;
    if (tk_node->src[0] != li_node) return false;

    const ggml_tensor* q = li_node->src[0];
    const ggml_tensor* k = li_node->src[1];
    const ggml_tensor* w = li_node->src[2];
    const ggml_tensor* m = li_node->src[3];
    if (!q || !k || !w || !m) return false;

    if (q->type != GGML_TYPE_F32 || q->nb[0] != 4u ||
        w->type != GGML_TYPE_F32 || w->nb[0] != 4u ||
        m->type != GGML_TYPE_F16 || m->nb[0] != 2u ||
        tk_node->type != GGML_TYPE_I32 || tk_node->nb[0] != 4u) {
        return false;
    }
    const bool k_is_f16 = (k->type == GGML_TYPE_F16 && k->nb[0] == 2u);
    const bool k_is_f32 = (k->type == GGML_TYPE_F32 && k->nb[0] == 4u);
    if (!k_is_f16 && !k_is_f32) return false;

    if (!aligned16(q->data) || !aligned16(k->data) ||
        ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[2] | k->nb[3]) & 15u) != 0u) {
        return false;
    }

    const uint32_t hsk       = static_cast<uint32_t>(q->ne[0]);
    const uint32_t nh        = static_cast<uint32_t>(q->ne[1]);
    const uint32_t nb_tokens = static_cast<uint32_t>(q->ne[2]);
    const uint32_t n_streams = static_cast<uint32_t>(q->ne[3]);
    const uint32_t n_kv      = static_cast<uint32_t>(k->ne[2]);
    const uint32_t m_ne3     = static_cast<uint32_t>(m->ne[3]);
    const uint32_t k_top     = static_cast<uint32_t>(tk_node->ne[0]);

    if (hsk != 128u || nh < 1u || nh > 4u || nb_tokens == 0u || n_streams == 0u || m_ne3 == 0u) {
        return false;
    }
    if (li_node->ne[2] != 1 || tk_node->ne[2] != 1 ||
        tk_node->ne[1] != li_node->ne[1] || tk_node->ne[3] != li_node->ne[3]) {
        return false;
    }
    if (n_kv < 4096u || k_top == 0u || k_top >= n_kv || k_top > 2048u) {
        return false;
    }
    if (tk_node->data == q->data || tk_node->data == k->data ||
        tk_node->data == w->data || tk_node->data == m->data) {
        return false;
    }

    const uint64_t n_rows64 = static_cast<uint64_t>(nb_tokens) * n_streams;
    if (n_rows64 == 0u || n_rows64 > 0xffffffffULL) return false;
    const uint32_t n_rows = static_cast<uint32_t>(n_rows64);

    const bool no_wmma_li = kfd_config().no_wmma;
    static const bool no_skip_m  = std::getenv("GGML_KFD_LI_FILTER_NO_SKIP") != nullptr;
    const bool is_prefill = (!no_wmma_li && nb_tokens >= 16u && n_kv >= 16u);
    if (!kfd_li_filter_kernels_ready(runtime)) return false;

    // Sample size: keep <= 4096 so k_li_topk_thresh stays in the 1-pass LDS-cached path.
    uint32_t n_samp = std::max<uint32_t>(k_top + std::max<uint32_t>(256u, k_top / 2u), 2048u);
    n_samp = (n_samp + 15u) & ~15u;
    if (n_samp > 4096u) n_samp = 4096u;
    if (n_samp >= n_kv) return false;

    // Candidate capacity per row (cand_k aliases samp_scores, so max_cand >= n_samp).
    uint32_t max_cand = std::min<uint32_t>(n_kv, std::max<uint32_t>(k_top * 2u, 4096u));
    max_cand = (max_cand + 15u) & ~15u;
    if (max_cand < n_samp) max_cand = n_samp;

    auto align256 = [](uint64_t b) -> uint64_t { return (b + 255ULL) & ~255ULL; };
    const uint64_t thresh_off = 0ULL;
    const uint64_t cnt_off    = align256(n_rows64 * 4ULL);
    const uint64_t ovf_off    = cnt_off + align256(n_rows64 * 4ULL);
    const uint64_t ck_off     = ovf_off + align256(n_rows64 * 4ULL); // aliased with samp_scores
    const uint64_t ci_off     = ck_off + align256(n_rows64 * max_cand * 4ULL);
    const uint64_t total_ws   = ci_off + align256(n_rows64 * max_cand * 4ULL);
    if (total_ws > (128ULL << 20)) return false;

    uint8_t* ws = static_cast<uint8_t*>(registry->ensure_scratch(static_cast<size_t>(total_ws)));
    if (!ws) return false;

    uint8_t* p_thresh = ws + thresh_off;
    uint8_t* p_cnt    = ws + cnt_off;
    uint8_t* p_ovf    = ws + ovf_off;
    uint8_t* p_ck     = ws + ck_off; // also samp_scores during Stages 1-2
    uint8_t* p_ci     = ws + ci_off;

    const uint32_t k_f16_u    = k_is_f16 ? 1u : 0u;
    const uint32_t is_causal  = (nb_tokens <= n_kv) ? 1u : 0u;
    const uint32_t skip_mask  = no_skip_m ? 0u : 1u;
    const uint32_t filt_flags = k_f16_u | (skip_mask << 1);
    const uint32_t cand_flags = k_f16_u | ((is_prefill ? 1u : 0u) << 1);

    // Stage 1: Sample exact scores on strictly-increasing (sink + strided-middle + recent) subset.
    {
        ArgBuf a1;
        a1.ptr(q->data); a1.ptr(k->data); a1.ptr(w->data); a1.ptr(m->data); a1.ptr(p_ck);
        a1.u32(hsk); a1.u32(nh); a1.u32(nb_tokens); a1.u32(n_streams); a1.u32(n_kv); a1.u32(m_ne3);
        a1.u64(q->nb[1]); a1.u64(q->nb[2]); a1.u64(q->nb[3]);
        a1.u64(k->nb[2]); a1.u64(k->nb[3]);
        a1.u64(w->nb[1]); a1.u64(w->nb[3]);
        a1.u64(m->nb[1]); a1.u64(m->nb[3]);
        a1.u32(n_samp); a1.u32(k_f16_u); a1.u32(is_prefill ? 1u : 0u); a1.u32(is_causal);
        const uint32_t gx1 = is_prefill ? grid_for(n_samp >> 4, 8u) : grid_for(n_samp, 32u);
        const uint32_t gy1 = is_prefill ? grid_for(nb_tokens, 16u) : nb_tokens;
        if (!launch_args_static(runtime, "k_li_sample_f16", gx1, gy1, n_streams, 256, 1, 1, a1)) return false;
    }
    if (!runtime.barrier()) return false;

    // Stage 2: Exact k_top-th sampled ordered threshold + reset cand_cnt & overflow flags.
    {
        ArgBuf a2;
        a2.ptr(p_ck); a2.ptr(p_thresh); a2.ptr(p_cnt); a2.ptr(p_ovf);
        a2.u32(n_samp); a2.u32(k_top); a2.u32(n_rows);
        if (!launch_args_static(runtime, "k_li_topk_thresh", n_rows, 1, 1, 256, 1, 1, a2)) return false;
    }
    if (!runtime.barrier()) return false;

    // Stage 3: Full-range exact scoring with threshold filtering into compact (cand_k, cand_i).
    if (is_prefill) {
        const uint32_t gy3 = grid_for(nb_tokens, 64u);
        const uint32_t n_kv_tiles = grid_for(n_kv, 128u);
        uint32_t gx3 = (40u + gy3 * n_streams - 1u) / (gy3 * n_streams);
        if (gx3 < 1u) gx3 = 1u;
        if (n_kv_tiles >= 5u && ((gx3 * gy3 * n_streams) % 40u) != 0u) {
            uint32_t best_gx = gx3;
            uint32_t best_waste = 40u - ((gx3 * gy3 * n_streams) % 40u);
            for (uint32_t c = gx3; c <= 5u && c <= n_kv_tiles; ++c) {
                uint32_t w_rem = (c * gy3 * n_streams) % 40u;
                uint32_t waste = (w_rem == 0u) ? 0u : (40u - w_rem);
                if (waste < best_waste) { best_waste = waste; best_gx = c; }
            }
            gx3 = best_gx;
        }
        if (gx3 > n_kv_tiles) gx3 = n_kv_tiles;

        ArgBuf a3;
        a3.ptr(q->data); a3.ptr(k->data); a3.ptr(w->data); a3.ptr(m->data);
        a3.ptr(p_thresh); a3.ptr(p_cnt); a3.ptr(p_ovf); a3.ptr(p_ck); a3.ptr(p_ci);
        a3.u32(hsk); a3.u32(nh); a3.u32(nb_tokens); a3.u32(n_streams); a3.u32(n_kv); a3.u32(m_ne3); a3.u32(max_cand);
        a3.u64(q->nb[1]); a3.u64(q->nb[2]); a3.u64(q->nb[3]);
        a3.u64(k->nb[2]); a3.u64(k->nb[3]);
        a3.u64(w->nb[1]); a3.u64(w->nb[3]);
        a3.u64(m->nb[1]); a3.u64(m->nb[3]);
        a3.u32(gx3); a3.u32(filt_flags);
        if (!launch_args_static(runtime, "k_li_filter_prefill", gx3, gy3, n_streams, 256, 1, 1, a3)) return false;
    } else {
        ArgBuf a3;
        a3.ptr(q->data); a3.ptr(k->data); a3.ptr(w->data); a3.ptr(m->data);
        a3.ptr(p_thresh); a3.ptr(p_cnt); a3.ptr(p_ovf); a3.ptr(p_ck); a3.ptr(p_ci);
        a3.u32(hsk); a3.u32(nh); a3.u32(nb_tokens); a3.u32(n_streams); a3.u32(n_kv); a3.u32(m_ne3); a3.u32(max_cand);
        a3.u64(q->nb[1]); a3.u64(q->nb[2]); a3.u64(q->nb[3]);
        a3.u64(k->nb[2]); a3.u64(k->nb[3]);
        a3.u64(w->nb[1]); a3.u64(w->nb[3]);
        a3.u64(m->nb[1]); a3.u64(m->nb[3]);
        a3.u32(filt_flags);
        if (!launch_args_static(runtime, "k_li_filter_decode", grid_for(n_kv, 32u), nb_tokens, n_streams, 256, 1, 1, a3)) return false;
    }
    if (!runtime.barrier()) return false;

    // Stage 4: Exact radix top-K over candidates with lowest-ID tie-break (+ exact in-kernel fallback on overflow).
    {
        ArgBuf a4;
        a4.ptr(q->data); a4.ptr(k->data); a4.ptr(w->data); a4.ptr(m->data);
        a4.ptr(p_cnt); a4.ptr(p_ovf); a4.ptr(p_ck); a4.ptr(p_ci); a4.ptr(tk_node->data);
        a4.u32(hsk); a4.u32(nh); a4.u32(nb_tokens); a4.u32(n_streams); a4.u32(n_kv); a4.u32(m_ne3);
        a4.u32(max_cand); a4.u32(k_top);
        a4.u64(q->nb[1]); a4.u64(q->nb[2]); a4.u64(q->nb[3]);
        a4.u64(k->nb[2]); a4.u64(k->nb[3]);
        a4.u64(w->nb[1]); a4.u64(w->nb[3]);
        a4.u64(m->nb[1]); a4.u64(m->nb[3]);
        a4.u64(tk_node->nb[1]); a4.u64(tk_node->nb[3]);
        a4.u32(cand_flags);
        if (!launch_args_static(runtime, "k_li_topk_cand", n_rows, 1, 1, 256, 1, 1, a4)) return false;
    }
    return true;
}

bool dispatch_top_k_mask_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node) {
    (void)registry;
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const uint32_t ne0 = static_cast<uint32_t>(node->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(node->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(node->ne[2]);
    const uint32_t ne3 = static_cast<uint32_t>(node->ne[3]);
    (void)ne0; (void)ne1; (void)ne2; (void)ne3;
    switch (node->op) {
        case GGML_OP_TOP_K_MASK: {
            const ggml_tensor* mask = src0;
            const ggml_tensor* top_k = src1;
            const ggml_tensor* score = node->src[2];
            const ggml_tensor* blocks = node->src[3];
            const ggml_tensor* extra = node->src[4];
            const void* dummy = mask->data;
            const uint32_t n_blk = blocks ? static_cast<uint32_t>(blocks->ne[0]) : 1u;
            uint32_t n_pick;
            if (blocks) n_pick = static_cast<uint32_t>(blocks->ne[1]);
            else if (score) n_pick = static_cast<uint32_t>(score->ne[0]);
            else n_pick = static_cast<uint32_t>(mask->ne[0]);
            const uint32_t n_kv_u = static_cast<uint32_t>(mask->ne[0]);
            if (n_kv_u == 0u) return false;
            const uint64_t n_rows_tk = static_cast<uint64_t>(ne1) * ne2 * ne3;
            const bool fast_tkm = !blocks && !extra && top_k->nb[0] == 4u &&
                (!score || (score->nb[0] == 4u && aligned16(score->data) && ((score->nb[1] | score->nb[2] | score->nb[3]) & 15u) == 0)) &&
                (mask->type == GGML_TYPE_F16 || (aligned16(node->data) && ((node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0));
            if (fast_tkm) {
                auto ceil_div_u32 = [](uint32_t a, uint32_t b) -> uint32_t {
                    return (a == 0u) ? 0u : ((a - 1u) / b + 1u);
                };
                uint32_t kv_splits = 1u;
                if (n_rows_tk <= 4u && n_kv_u >= 2048u) kv_splits = 8u;
                else if (n_rows_tk <= 16u && n_kv_u >= 2048u) kv_splits = 4u;
                while (ceil_div_u32(n_kv_u, kv_splits) > 32768u) kv_splits *= 2u;
                const uint32_t chunk_kv = (ceil_div_u32(n_kv_u, kv_splits) + 31u) & ~31u;
                const uint32_t gy = ceil_div_u32(n_kv_u, chunk_kv);
                const uint64_t elem_b = (mask->type == GGML_TYPE_F16) ? 2ULL : 4ULL;
                const uint64_t m_rows = static_cast<uint64_t>(mask->ne[1]) * mask->ne[2] * mask->ne[3];
                const uint64_t foot_b = (m_rows * n_kv_u * elem_b)
                                      + (n_rows_tk * n_kv_u * elem_b)
                                      + (n_rows_tk * static_cast<uint64_t>(top_k->ne[0]) * 4ULL)
                                      + (score ? (n_rows_tk * n_pick * 4ULL) : 0ULL);
                const uint32_t use_nt_dst = (kfd_nt_enabled() && n_rows_tk > 4u && foot_b > (28ULL << 20)) ? 1u : 0u;
                TopkOpArgs tk;
                tk.p[0] = mask->data; tk.p[1] = top_k->data; tk.p[2] = score ? score->data : dummy; tk.dst = node->data;
                tk.a[0] = (mask->type == GGML_TYPE_F16 ? 1u : 0u);
                tk.a[1] = n_kv_u; tk.a[2] = chunk_kv;
                tk.a[3] = ne1; tk.a[4] = ne2; tk.a[5] = ne3;
                tk.a[6] = static_cast<uint32_t>(mask->ne[1]); tk.a[7] = static_cast<uint32_t>(mask->ne[2]);
                tk.a[8] = static_cast<uint32_t>(mask->ne[3]);
                tk.a[9] = static_cast<uint32_t>(top_k->ne[0]); tk.a[10] = n_pick;
                tk.a[11] = score ? 1u : 0u; tk.a[12] = use_nt_dst;
                tk.nb[0] = mask->nb[1]; tk.nb[1] = mask->nb[2]; tk.nb[2] = mask->nb[3];
                tk.nb[3] = node->nb[1]; tk.nb[4] = node->nb[2]; tk.nb[5] = node->nb[3];
                tk.nb[6] = top_k->nb[1]; tk.nb[7] = top_k->nb[2]; tk.nb[8] = top_k->nb[3];
                tk.nb[9] = score ? score->nb[1] : 0u; tk.nb[10] = score ? score->nb[2] : 0u; tk.nb[11] = score ? score->nb[3] : 0u;
                tk.op = 8u;
                return launch_topk_op(runtime, static_cast<uint32_t>(n_rows_tk), gy, 1, 256, tk);
            }
            TopkOpArgs tk;
            tk.p[0] = mask->data; tk.p[1] = top_k->data; tk.p[2] = score ? score->data : dummy;
            tk.p[3] = blocks ? blocks->data : dummy; tk.p[4] = extra ? extra->data : dummy; tk.dst = node->data;
            tk.a[0] = (mask->type == GGML_TYPE_F16 ? 1u : 0u);
            tk.a[1] = static_cast<uint32_t>(mask->ne[0]);
            tk.a[2] = ne1; tk.a[3] = ne2; tk.a[4] = ne3;
            tk.a[5] = static_cast<uint32_t>(mask->ne[1]); tk.a[6] = static_cast<uint32_t>(mask->ne[2]);
            tk.a[7] = static_cast<uint32_t>(mask->ne[3]);
            tk.a[8] = static_cast<uint32_t>(top_k->ne[0]);
            tk.a[9] = n_blk; tk.a[10] = n_pick;
            tk.a[11] = extra ? static_cast<uint32_t>(extra->ne[0]) : 0u;
            tk.a[12] = score ? 1u : 0u; tk.a[13] = blocks ? 1u : 0u; tk.a[14] = extra ? 1u : 0u;
            tk.nb[0] = mask->nb[1]; tk.nb[1] = mask->nb[2]; tk.nb[2] = mask->nb[3];
            tk.nb[3] = node->nb[1]; tk.nb[4] = node->nb[2]; tk.nb[5] = node->nb[3];
            tk.nb[6] = top_k->nb[0]; tk.nb[7] = top_k->nb[1]; tk.nb[8] = top_k->nb[2]; tk.nb[9] = top_k->nb[3];
            tk.nb[10] = score ? score->nb[0] : 0u; tk.nb[11] = score ? score->nb[1] : 0u;
            tk.nb[12] = score ? score->nb[2] : 0u; tk.nb[13] = score ? score->nb[3] : 0u;
            tk.nb[14] = blocks ? blocks->nb[0] : 0u; tk.nb[15] = blocks ? blocks->nb[1] : 0u;
            tk.nb[16] = extra ? extra->nb[0] : 0u; tk.nb[17] = extra ? extra->nb[1] : 0u;
            tk.nb[18] = extra ? extra->nb[2] : 0u; tk.nb[19] = extra ? extra->nb[3] : 0u;
            tk.op = 7u;
            return launch_topk_op(runtime, static_cast<uint32_t>(static_cast<uint64_t>(ne1) * ne2 * ne3), 1, 1, 256, tk);
        }
        default: return false;
    }
}

} // namespace kfd_backend
