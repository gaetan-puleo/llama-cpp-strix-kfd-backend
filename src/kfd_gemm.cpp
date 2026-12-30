#include "kfd_internal.h"
#include "kfd_kernel_abi.h"
#include "kfd_v2_bridge.h"

namespace kfd_backend {

uint32_t w8b_wmma_sk64_factor(const ggml_tensor* a, uint32_t n, uint32_t m, uint32_t k, uint32_t bz) {
    if (k < 2048u || m < 24u || n == 0u || bz == 0u) return 1u;
    if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_F16 && a->type != GGML_TYPE_F32) return 1u;
    const uint64_t nt64 = (m + 63u) / 64u;
    const uint64_t mt64 = (n + 63u) / 64u;
    const uint64_t wgs64 = nt64 * mt64 * bz;
    const uint64_t max_wgs = 24u;
    if (wgs64 == 0u || wgs64 > max_wgs) return 1u;
    uint32_t sk = (wgs64 <= 12u) ? 8u : 4u;
    while (sk > 1u && (k / sk < 512u || static_cast<uint64_t>(n) * m * bz * sk * sizeof(float) > (16ULL << 20))) sk >>= 1;
    return sk;
}

bool launch_w12_pack_b_pad(
    KfdRuntime& runtime, const void* src_ptr, ggml_type src_type, void* dst_ptr, bool dst_bf16,
    uint32_t m, uint32_t k, uint32_t k_pad, uint32_t batch2, uint32_t batch3,
    uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3,
    uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3, uint64_t pbytes, uint32_t extra_flags) {
    const uint32_t cpr = (k_pad + 255u) >> 8;
    const uint64_t tw = static_cast<uint64_t>(m) * cpr;
    const uint64_t src_bytes = static_cast<uint64_t>(m) * batch2 * batch3 * k * (src_type == GGML_TYPE_F32 ? 4ULL : 2ULL);
    uint32_t flags = extra_flags;
    if (extra_flags == 0u) {
        const KfdTuneKey pbkey{TUNE_PACK_B_PAD, static_cast<uint32_t>(src_type), m, k, k_pad};
        const int pb_knob = kfd_autotune_select(pbkey, 0, 4);
        if (pb_knob == 0) {
            if (src_bytes > (24ULL << 20)) flags |= 1u;
            if (pbytes > (24ULL << 20))    flags |= 2u;
        } else if (pb_knob == 1) {
            flags |= 3u;
        } else if (pb_knob == 3) {
            flags |= 1u;
        }
    } else {
        if (src_bytes > (24ULL << 20)) flags |= 1u;
        if (pbytes > (24ULL << 20))    flags |= 2u;
    }
    if (dst_bf16)                  flags |= 4u;
    const uint32_t bz = batch2 * batch3;
    ArgBuf pargs;
    pargs.ptr(src_ptr); pargs.ptr(dst_ptr);
    pargs.u32(static_cast<uint32_t>(type_code(src_type)));
    pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
    pargs.u64(s_nb1); pargs.u64(s_nb2); pargs.u64(s_nb3);
    pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
    pargs.u32(flags);
    return launch_args(runtime, "k_pack_b_pad", grid_for(tw, 8u), 1, bz, 256, 1, 1, pargs);
}

int kfd_pick_pack_victim(KfdRegistry* registry, int exclude_slot, int exclude_slot2) {
    int victim = -1;
    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
        if (s == exclude_slot || s == exclude_slot2 || registry->pack_slots[s].pin_uses > 0u) continue;
        if (!registry->pack_slots[s].in_use && !registry->pack_slots[s].cache.valid) return s;
        if (victim < 0) { victim = s; continue; }
        if (!registry->pack_slots[s].in_use && registry->pack_slots[victim].in_use) { victim = s; continue; }
        if (registry->pack_slots[s].in_use == registry->pack_slots[victim].in_use &&
            registry->pack_slots[s].cache.lru < registry->pack_slots[victim].cache.lru) {
            victim = s;
        }
    }
    return victim;
}

bool kfd_will_use_wmma_pack_b(const ggml_tensor* mm, bool* out_need_bf16) {
    const bool no_wmma = kfd_config().no_wmma;
    if (no_wmma || !mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] || mm->src[2] || mm->src[3]) return false;
    if (op_i32(mm, 1) != 0) return false;
    const ggml_tensor* a = mm->src[0];
    const ggml_tensor* b = mm->src[1];
    const enum ggml_prec prec_s0 = ggml_prec_get_src(mm, 0);
    const enum ggml_prec prec_s1 = ggml_prec_get_src(mm, 1);
    const bool allow_f16_wmma = (prec_s0 == GGML_PREC_UNDEFINED || prec_s0 >= GGML_PREC_F16) &&
                                (prec_s1 == GGML_PREC_UNDEFINED || prec_s1 >= GGML_PREC_F16);
    if (!allow_f16_wmma || b->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) return false;
    if (a->type == GGML_TYPE_F32 && op_i32(mm, 0) == GGML_PREC_F32) return false;
    const uint32_t k = static_cast<uint32_t>(a->ne[0]);
    const uint32_t n = static_cast<uint32_t>(a->ne[1]);
    const uint32_t m = static_cast<uint32_t>(b->ne[1]);
    const uint32_t batch2 = static_cast<uint32_t>(b->ne[2]);
    const uint32_t batch3 = static_cast<uint32_t>(b->ne[3]);
    if (m <= 32u || k < 64u || n == 0u || batch2 != 1u || batch3 != 1u) return false;
    if (a->ne[2] != 1 || a->ne[3] != 1) return false;
    if (a->type == GGML_TYPE_F32 && n <= 16u) return false;
    if (b->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) return false;
    if (((reinterpret_cast<uintptr_t>(b->data) | b->nb[1] | b->nb[2] | b->nb[3]) & 15u) != 0u) return false;
    const uint64_t a_al = reinterpret_cast<uintptr_t>(a->data) | a->nb[1] | a->nb[2] | a->nb[3];
    bool wok = false;
    switch (a->type) {
        case GGML_TYPE_F16: case GGML_TYPE_BF16:
            wok = (a_al & 15u) == 0u; break;
        case GGML_TYPE_F32:
            wok = (a_al & 15u) == 0u; break;
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_IQ4_NL:
            wok = (k & 31u) == 0u && (a_al & 1u) == 0u; break;
        case GGML_TYPE_MXFP4: case GGML_TYPE_F8_E4M3:
            wok = (k & 31u) == 0u; break;
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_XS:
            wok = (k & 255u) == 0u && (a_al & 1u) == 0u; break;
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_TQ1_0: case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
            wok = (k & 255u) == 0u; break;
        case GGML_TYPE_NVFP4: case GGML_TYPE_Q2_0:
            wok = (k & 63u) == 0u; break;
        case GGML_TYPE_Q1_0: case GGML_TYPE_PTQ1_0:
            wok = (k & 127u) == 0u; break;
        default: wok = false; break;
    }
    if (!wok) return false;
    const PackBLayout lay = kfd_compute_pack_b_layout(m, k, 1u, 1u);
    constexpr uint64_t pack_b_cap = (512ULL << 20);
    if (lay.pbytes > pack_b_cap) return false;
    if (out_need_bf16) *out_need_bf16 = (a->type == GGML_TYPE_BF16);
    return true;
}

int kfd_alloc_prepack_slot(KfdRuntime& runtime, KfdRegistry* registry,
                                  const ggml_tensor* b_cons, bool is_bf16,
                                  int exclude_slot, uint32_t pin_uses,
                                  PackBLayout* out_lay, void** out_ptr,
                                  int exclude_slot2) {
    if (!registry || !b_cons || !b_cons->data) return -1;
    const uint32_t m = static_cast<uint32_t>(b_cons->ne[1]);
    const uint32_t k = static_cast<uint32_t>(b_cons->ne[0]);
    const PackBLayout lay = kfd_compute_pack_b_layout(m, k, 1u, 1u);
    constexpr uint64_t pack_b_cap = (512ULL << 20);
    if (lay.pbytes > pack_b_cap) return -1;
    const int vic = kfd_pick_pack_victim(registry, exclude_slot, exclude_slot2);
    if (vic < 0) return -1;
    void* ptr = registry->ensure_pack_slot(vic, static_cast<size_t>(lay.pbytes));
    if (!ptr) return -1;
    if (registry->pack_slots[vic].in_use) {
        if (!runtime.barrier_flush_only()) return -1;
        registry->clear_in_use();
    }
    const uintptr_t slo = reinterpret_cast<uintptr_t>(b_cons->data);
    registry->pack_slots[vic].cache = {
        true, is_bf16, b_cons->data, slo, slo + ggml_nbytes(b_cons), m, k, lay.k_pad, 1u, 1u,
        b_cons->nb[1], b_cons->nb[2], b_cons->nb[3], lay.d_nb1, lay.d_nb2, lay.d_nb3,
        ptr, ++registry->pack_lru_clock, static_cast<int>(b_cons->type), true};
    registry->pack_slots[vic].in_use = true;
    registry->pack_slots[vic].pin_uses = pin_uses;
    if (out_lay) *out_lay = lay;
    if (out_ptr) *out_ptr = ptr;
    return vic;
}

void kfd_invalidate_prepack_slot(KfdRegistry* registry, int slot) {
    if (!registry || slot < 0 || slot >= KfdRegistry::kPackSlots) return;
    auto& sl = registry->pack_slots[slot];
    sl.cache.valid = false;
    sl.in_use = false;
    sl.pin_uses = 0u;
}

bool dispatch_fast_mv_mm(
    KfdRuntime& runtime, KfdRegistry* registry,
    const ggml_tensor* mm, const ggml_tensor* dst, const ggml_tensor* add_other,
    bool src0_readonly, bool* handled, bool allow_m4_16) {
    *handled = false;
    const ggml_tensor* a = mm->src[0];
    const ggml_tensor* b = mm->src[1];
    if (!a || !b || mm->src[2] || mm->src[3] || op_i32(mm, 1) != 0) return true;
    const uint32_t n = static_cast<uint32_t>(a->ne[1]);
    const uint32_t m = static_cast<uint32_t>(b->ne[1]);
    const uint32_t k = static_cast<uint32_t>(a->ne[0]);
    const uint32_t batch2 = static_cast<uint32_t>(b->ne[2]);
    const uint32_t batch3 = static_cast<uint32_t>(b->ne[3]);
    const uint32_t a_ne2 = static_cast<uint32_t>(a->ne[2]);
    const uint32_t a_ne3 = static_cast<uint32_t>(a->ne[3]);
    if (n == 0u || m == 0u || m > 32u || k == 0u || a_ne2 == 0u || a_ne3 == 0u) return true;
    if (b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        b->nb[0] != sizeof(float) || b->nb[1] == 0 || dst->nb[0] != sizeof(float)) return true;
    const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
    const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
    if ((b_addr & 15u) != 0u) return true;
    const void* add_ptr = add_other ? add_other->data : nullptr;
    const uint32_t add_sm = (!add_other || add_other->ne[1] == 1)
        ? 0u : static_cast<uint32_t>(add_other->nb[1] / sizeof(float));

    auto try_drafter_vocab_trim = [&]() -> int {
        // returns 0 = not handled, 1 = handled ok, -1 = launch error
        // Dormant fast path for AR (single relaxed atomic load).
        if (__builtin_expect(!kfd_vocab_trim_enabled(), 1)) return 0;
        if (!src0_readonly || !registry || add_ptr ||
            batch2 != 1u || batch3 != 1u || a_ne2 != 1u || a_ne3 != 1u ||
            m == 0u || m > 8u || n < 65536u ||
            dst->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            dst->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) ||
            (m > 1u && dst->nb[1] != static_cast<size_t>(n) * sizeof(float))) {
            return 0;
        }
        const char* kname = nullptr;
        switch (a->type) {
            case GGML_TYPE_Q4_K: kname = "k_lmhead_subset_q4_k_f32"; break;
            case GGML_TYPE_Q8_0: kname = "k_lmhead_subset_q8_0_f32"; break;
            case GGML_TYPE_Q6_K: kname = "k_lmhead_subset_q6_k_f32"; break;
            default: return 0;
        }
        if (!runtime.find_kernel(kname)) return 0;
        const uint32_t* ids_gpu = nullptr;
        uint32_t n_sub = 0u;
        if (!kfd_vocab_trim_sync_gpu(runtime, registry, a->data, &ids_gpu, &n_sub) || n_sub == 0u) return 0;
        kfd_ensure_aos(registry, a, true);
        *handled = true;
        if (!launch_fill_f32(runtime, dst->data, -std::numeric_limits<float>::infinity(), n * m)) return -1;
        if (!runtime.barrier()) return -1;
        // Exact ABI: (w, x, ids_u32, dst, n_sub, V, m, k, w_nb1, x_nb1, dst_nb1)
        // bx=128 (4 Wave32 warps), 4 rows/WG, m-shared -> grid=(ceil(n_sub/4), 1, 1).
        static_assert(kfd_abi::k_lmhead_subset_q4_k_f32_nargs == 11u &&
                      kfd_abi::k_lmhead_subset_q4_k_f32_bytes == 72u);
        static_assert(kfd_abi::k_lmhead_subset_q6_k_f32_nargs == 11u &&
                      kfd_abi::k_lmhead_subset_q6_k_f32_bytes == 72u);
        static_assert(kfd_abi::k_lmhead_subset_q8_0_f32_nargs == 11u &&
                      kfd_abi::k_lmhead_subset_q8_0_f32_bytes == 72u);
        ArgBuf vt;
        vt.ptr(a->data); vt.ptr(b->data); vt.ptr(ids_gpu); vt.ptr(dst->data);
        vt.u32(n_sub); vt.u32(n); vt.u32(m); vt.u32(k);
        vt.u64(a->nb[1]); vt.u64(b->nb[1]); vt.u64(dst->nb[1]);
        return launch_args(runtime, kname, grid_for(n_sub, 4u), 1, 1, 128, 1, 1, vt) ? 1 : -1;
    };

    auto try_lmhead_2stage = [&]() -> int {
        // returns 0 = not handled, 1 = handled ok, -1 = launch error
        static const bool no_batch_lmhead = (std::getenv("GGML_KFD_NO_BATCH_LMHEAD_2STAGE") != nullptr);
        if (m > 1u && no_batch_lmhead) return 0;
        if (!src0_readonly || !kfd_lmhead_2stage_enabled() || !registry || add_ptr) return 0;
        if (batch2 != 1u || batch3 != 1u || a_ne2 != 1u || a_ne3 != 1u) return 0;
        if (n < 65536u || (k & 63u) != 0u || dst->nb[0] != sizeof(float)) return 0;
        if (m > 1u && ((b->nb[1] & 15u) != 0u || (dst->nb[1] & 3u) != 0u)) return 0;
        if (!(a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_BF16 ||
              ((a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q4_K) && (k & 255u) == 0u))) return 0;
        const auto ze = registry->find_lmhead_2bit(a);
        if (!ze) return 0;
        void* cand_buf = registry->ensure_lmhead_cand_buf();
        void* topk_ws  = registry->ensure_lmhead_topk_ws();
        if (!cand_buf || !topk_ws) return 0;
        const uint32_t n_cand = std::min(kfd_lmhead_topk(), n);
        if (static_cast<uint64_t>(m) * n_cand * sizeof(int32_t) > 131072ULL) return 0;
        if (m > 16u) return 0;
        *handled = true;
        const bool slc_scr = kfd_use_nt_for(ze->zip_bytes, ze->ptr);
        ArgBuf s1;
        s1.ptr(ze->ptr); s1.ptr(b->data); s1.ptr(dst->data); s1.ptr(nullptr);
        s1.u32(n); s1.u32(k); s1.u64(ze->row_stride); s1.u32(slc_scr ? 1u : 0u);
        s1.u32(m); s1.u64(b->nb[1]); s1.u64(dst->nb[1]);
        if (!launch_args_static(runtime, "k_lmhead_2bit_screen", grid_for(n, 16u), (m + 3u) / 4u, 1, 128, 1, 1, s1)) return -1;
        if (!runtime.barrier()) return -1;
        const uint32_t topk_nwg = std::max(10u, 80u / m);
        const uint64_t cand_nb1 = static_cast<uint64_t>(n_cand) * sizeof(int32_t);
        ArgBuf th;
        th.ptr(dst->data); th.ptr(topk_ws); th.u32(n); th.u64(dst->nb[1]); th.u32(topk_nwg);
        if (!launch_args_static(runtime, "k_topk_40cu_hist", topk_nwg, m, 1, 256, 1, 1, th)) return -1;
        if (!runtime.barrier()) return -1;
        ArgBuf te;
        te.ptr(dst->data); te.ptr(cand_buf); te.ptr(topk_ws); te.u32(n); te.u32(n_cand);
        te.u64(dst->nb[1]); te.u64(cand_nb1); te.u32(topk_nwg);
        if (!launch_args_static(runtime, "k_topk_40cu_emit", topk_nwg, m, 1, 256, 1, 1, te)) return -1;
        if (!runtime.barrier()) return -1;
        ArgBuf tf;
        tf.ptr(dst->data); tf.ptr(cand_buf); tf.ptr(topk_ws); tf.u32(n); tf.u32(n_cand);
        tf.u64(dst->nb[1]); tf.u64(cand_nb1);
        if (!launch_args_static(runtime, "k_topk_40cu_finish", 1, m, 1, 256, 1, 1, tf)) return -1;
        if (!runtime.barrier()) return -1;
        const bool use_soa = registry->find_soa_exact(a, n, k);
        if (!use_soa) kfd_ensure_aos(registry, a, false);
        const bool use_nt_rs = kfd_use_nt_for(static_cast<size_t>(n_cand) * a->nb[1], a->data);
        ArgBuf s2;
        s2.ptr(a->data); s2.ptr(b->data); s2.ptr(dst->data); s2.ptr(nullptr);
        s2.ptr(cand_buf); s2.u32(n_cand); s2.u32(k); s2.u64(a->nb[1]);
        s2.u32(static_cast<uint32_t>(kv_type_id(a->type)));
        s2.u32((use_nt_rs ? 1u : 0u) | (use_soa ? 2u : 0u));
        s2.u64(b->nb[1]); s2.u64(dst->nb[1]); s2.u64(static_cast<uint64_t>(n_cand));
        return launch_args_static(runtime, "k_lmhead_exact_rescore", n_cand, m, 1, 256, 1, 1, s2) ? 1 : -1;
    };

    auto try_lmhead_rabitq = [&]() -> int {
        // returns 0 = not handled, 1 = handled ok, -1 = launch error
        const int rq_env = kfd_lmhead_rabitq_env();
        if (rq_env == 0 || (rq_env < 0 && kfd_lmhead_q4_exact_enabled()) ||
            !src0_readonly || !registry || add_ptr ||
            batch2 != 1u || batch3 != 1u || a_ne2 != 1u || a_ne3 != 1u ||
            m == 0u || m > 32u ||
            (a->type != GGML_TYPE_Q8_0 && a->type != GGML_TYPE_Q6_K) ||
            (!(k == 2048u || k == 3072u ||
               (a->type == GGML_TYPE_Q8_0 && k >= 1536u && k <= 3072u && (k & 31u) == 0u))) || n < 65536u ||
            dst->nb[0] != sizeof(float) ||
            b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
            (reinterpret_cast<uintptr_t>(b->data) & 3u) != 0u ||
            (m > 1u && ((b->nb[1] | dst->nb[1]) & 3u) != 0u)) {
            return 0;
        }
        const uint32_t k_pad = (k + 511u) & ~511u;
        const uint32_t k_arg_exact = (k_pad != k) ? (k | (k_pad << 16)) : k;
        const uint32_t total_steps = k_pad / 128u;
        const uint32_t pfx_env = kfd_lmhead_rabitq_prefix_env(k);
        const KfdTuneKey lkey1{TUNE_LMHEAD_RABITQ, static_cast<uint32_t>(a->type), 1u, n, k};
        const KfdTuneKey lkeym{TUNE_LMHEAD_RABITQ, static_cast<uint32_t>(a->type), m, n, k};
        int lknob = 1;
        bool have_lknob = (rq_env == 1) || (pfx_env != 0u) ||
                          KfdAutotuneCache::instance().lookup(lkeym, lknob);
        if (m > 1u && !have_lknob) {
            have_lknob = KfdAutotuneCache::instance().lookup(lkey1, lknob);
        }
        if (kfd_autotune_whole() && kfd_autotune_approx_enabled() && rq_env < 0 && pfx_env == 0u && m == 1u) {
            lknob = kfd_autotune_select(lkey1, 1, 2);
            have_lknob = true;
        }
        const bool rq_cached_off = (rq_env < 0 && pfx_env == 0u && have_lknob && lknob == 0);
        if (rq_cached_off) return 0;

        kfd_ensure_aos(registry, a, true);
        const uint32_t psteps = (pfx_env != 0u) ? pfx_env
            : ((have_lknob && (lknob == 8 || lknob == 12 || lknob == 16 || lknob == 24) &&
                static_cast<uint32_t>(lknob) <= total_steps)
               ? static_cast<uint32_t>(lknob)
               : ((total_steps == 24u && (k != 3072u || a->type == GGML_TYPE_Q8_0)) ? 24u
                  : (total_steps >= 16u ? 16u : (total_steps >= 12u ? 12u : 8u))));
        const uint32_t wtype = (a->type == GGML_TYPE_Q8_0) ? 8u : 14u;
        auto write_rq_col_dir = [&](uint8_t* bp_, uint64_t col_off_, uint64_t col_inv_off_,
                                    const float* mean_p, const float* rms_w_p,
                                    const float* ema_x2_p, uint32_t n_ema,
                                    const float* loaded_col_w = nullptr) -> bool {
            std::vector<double> cw_vec(k, 1.0);
            if (loaded_col_w) {
                for (uint32_t i = 0; i < k; ++i) {
                    const float c = loaded_col_w[i];
                    if (!std::isfinite(c) || c < (1.0f / 32.0f) || c > 32.0f) return false;
                    cw_vec[i] = static_cast<double>(c);
                }
            } else {
                std::vector<double> col_raw(k, 1.0);
                for (uint32_t i = 0; i < k; ++i) {
                    const double rw = std::max<double>(static_cast<double>(rms_w_p[i]), 1e-12);
                    const double gx = ema_x2_p
                        ? std::sqrt(std::max<double>(static_cast<double>(ema_x2_p[i]) / static_cast<double>(n_ema), 0.0))
                        : 1.0;
                    const double g_eff = (gx > 0.0 && std::isfinite(gx)) ? gx : 1.0;
                    col_raw[i] = std::sqrt(g_eff / rw);
                }
                std::vector<double> tmp = col_raw;
                std::nth_element(tmp.begin(), tmp.begin() + (k / 2u), tmp.end());
                double med = tmp[k / 2u];
                if (!(med > 0.0) || !std::isfinite(med)) med = 1.0;
                for (uint32_t i = 0; i < k; ++i) {
                    cw_vec[i] = std::clamp(col_raw[i] / med, 1.0 / 32.0, 32.0);
                }
            }
            float* dirp = reinterpret_cast<float*>(bp_);
            float* col_w = reinterpret_cast<float*>(bp_ + col_off_);
            float* col_i = reinterpret_cast<float*>(bp_ + col_inv_off_);
            double sq = 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                const double cw = cw_vec[i];
                const double dm = static_cast<double>(mean_p[i]) * cw;
                col_w[i] = static_cast<float>(cw);
                col_i[i] = static_cast<float>(1.0 / cw);
                dirp[i]  = static_cast<float>(dm);
                sq += dm * dm;
            }
            if (!std::isfinite(sq)) return false;
            const double inv = (sq > 0.0) ? (1.0 / std::sqrt(sq)) : 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                dirp[i] = static_cast<float>(static_cast<double>(dirp[i]) * inv);
            }
            return true;
        };
        static const bool no_col_cache = []() {
            const char* e = std::getenv("GGML_KFD_NO_COL_CACHE");
            return e && e[0] && std::strcmp(e, "0") != 0;
        }();
        auto rq_col_cache_path = [&](uint64_t sig) -> std::string {
            std::string dir;
            if (const char* d = std::getenv("GGML_KFD_COL_CACHE_DIR"); d && d[0]) {
                dir = d;
            } else if (const char* h = std::getenv("HOME"); h && h[0]) {
                dir = std::string(h) + "/.cache/ggml-kfd";
            } else {
                dir = "/tmp";
            }
            char name[64];
            std::snprintf(name, sizeof(name), "/lmhrq_col_%016llx.bin",
                          static_cast<unsigned long long>(sig));
            return dir + name;
        };
        auto rq_compute_col_sig = [&](const float* mean_p, const float* rms_p) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            auto mix_bytes = [&](const void* p, size_t nb) {
                const uint8_t* u = static_cast<const uint8_t*>(p);
                for (size_t i = 0; i < nb; ++i) {
                    h ^= static_cast<uint64_t>(u[i]);
                    h *= 1099511628211ULL;
                }
            };
            const uint32_t meta[4] = {n, k, wtype, psteps};
            mix_bytes(meta, sizeof(meta));
            mix_bytes(mean_p, static_cast<size_t>(k) * sizeof(float));
            mix_bytes(rms_p, static_cast<size_t>(k) * sizeof(float));
            return h ? h : 1ULL;
        };
        auto rq_load_col_cache = [&](uint64_t sig, std::vector<float>& out_cw) -> bool {
            if (no_col_cache || sig == 0ULL) return false;
            const std::string path = rq_col_cache_path(sig);
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) return false;
            uint32_t hdr[8] = {};
            const bool hok = (std::fread(hdr, sizeof(uint32_t), 8, f) == 8);
            const uint64_t hsig = static_cast<uint64_t>(hdr[6]) | (static_cast<uint64_t>(hdr[7]) << 32);
            if (!hok || hdr[0] != 0x4351524cu || hdr[1] != 1u ||
                hdr[2] != n || hdr[3] != k || hdr[4] != wtype || hdr[5] != psteps || hsig != sig) {
                std::fclose(f);
                return false;
            }
            out_cw.resize(k);
            const bool dok = (std::fread(out_cw.data(), sizeof(float), k, f) == k);
            uint8_t extra = 0;
            const bool eof_ok = (std::fread(&extra, 1, 1, f) == 0);
            std::fclose(f);
            if (!dok || !eof_ok) { out_cw.clear(); return false; }
            for (uint32_t i = 0; i < k; ++i) {
                if (!std::isfinite(out_cw[i]) || out_cw[i] < (1.0f / 32.0f) || out_cw[i] > 32.0f) {
                    out_cw.clear();
                    return false;
                }
            }
            return true;
        };
        auto rq_save_col_cache = [&](uint64_t sig, const float* cw) {
            if (no_col_cache || sig == 0ULL || !cw) return;
            const std::string path = rq_col_cache_path(sig);
            const size_t slash = path.rfind('/');
            if (slash != std::string::npos && slash > 0) {
                const std::string dir = path.substr(0, slash);
                for (size_t i = 1; i <= dir.size(); ++i) {
                    if (i == dir.size() || dir[i] == '/') ::mkdir(dir.substr(0, i).c_str(), 0755);
                }
            }
            std::string tmp_tmpl = path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".XXXXXX";
            std::vector<char> tmp_buf(tmp_tmpl.begin(), tmp_tmpl.end());
            tmp_buf.push_back('\0');
            const int fd = ::mkstemp(tmp_buf.data());
            if (fd < 0) return;
            const std::string tmp(tmp_buf.data());
            FILE* f = ::fdopen(fd, "wb");
            if (!f) {
                ::close(fd);
                std::remove(tmp.c_str());
                return;
            }
            const uint32_t hdr[8] = {
                0x4351524cu, 1u, n, k, wtype, psteps,
                static_cast<uint32_t>(sig), static_cast<uint32_t>(sig >> 32)
            };
            const bool ok = (std::fwrite(hdr, sizeof(uint32_t), 8, f) == 8) &&
                            (std::fwrite(cw, sizeof(float), k, f) == k);
            const bool ferr = (std::ferror(f) != 0);
            const bool cerr = (std::fclose(f) != 0);
            if (!ok || ferr || cerr || ::rename(tmp.c_str(), path.c_str()) != 0) {
                std::remove(tmp.c_str());
            }
        };
        auto qe = registry->find_lmh_rq(a, n, k, psteps);
        if (!qe) {
            const uint64_t padded = (static_cast<uint64_t>(n) + 255ULL) & ~255ULL;
            const uint64_t words = k_pad >> 5;
            const uint64_t pwords = psteps * 4u;
            const uint64_t rwords = (words > pwords) ? (words - pwords) : 1u;
            const uint64_t chunks = (static_cast<uint64_t>(n) + 255ULL) / 256ULL;
            const uint64_t dir_bytes = static_cast<uint64_t>(k) * 4ULL;
            const uint64_t dir_pad_bytes = static_cast<uint64_t>(k_pad) * 4ULL;
            const uint64_t prefix_off = (dir_pad_bytes + 255ULL) & ~255ULL;
            const uint64_t prefix_bytes = std::max<uint64_t>(padded * pwords * 4ULL, 2ULL * chunks * k * 4ULL);
            const uint64_t pcoef_off = (prefix_off + prefix_bytes + 255ULL) & ~255ULL;
            const uint64_t pcoef_bytes = padded * 8ULL;
            const uint64_t rest_b1_off = (pcoef_off + pcoef_bytes + 255ULL) & ~255ULL;
            const uint64_t rest_b1_bytes = (psteps < total_steps) ? (padded * rwords * 4ULL) : 256ULL;
            const uint64_t second_b2_off = (rest_b1_off + rest_b1_bytes + 255ULL) & ~255ULL;
            const uint64_t second_b2_bytes = padded * words * 4ULL;
            static const bool no_lmhrq_b3 = (std::getenv("GGML_KFD_NO_LMHRQ_B3") != nullptr);
            const bool use_b3 = !no_lmhrq_b3;
            const uint64_t rcoef_off = (second_b2_off + second_b2_bytes + 255ULL) & ~255ULL;
            const uint64_t rcoef_bytes = padded * 16ULL;
            const uint64_t third_b3_off = (rcoef_off + rcoef_bytes + 255ULL) & ~255ULL;
            const uint64_t third_b3_bytes = use_b3 ? (padded * words * 4ULL) : 256ULL;
            const uint64_t tcoef_off = (third_b3_off + third_b3_bytes + 255ULL) & ~255ULL;
            const uint64_t tcoef_bytes = use_b3 ? (padded * 16ULL) : 256ULL;
            const uint64_t b3coef_off = (tcoef_off + tcoef_bytes + 255ULL) & ~255ULL;
            const uint64_t b3coef_bytes = use_b3 ? (padded * 8ULL) : 256ULL;
            const uint64_t bounds_off = (b3coef_off + b3coef_bytes + 255ULL) & ~255ULL;
            const uint64_t bounds_bytes = padded * 4ULL;
            const uint64_t left_off = (bounds_off + bounds_bytes + 255ULL) & ~255ULL;
            const uint64_t rest_list_off = (left_off + bounds_bytes + 255ULL) & ~255ULL;
            const uint64_t scratch_off = (rest_list_off + bounds_bytes + 255ULL) & ~255ULL;
            const uint64_t col_off = (scratch_off + 8192ULL + 255ULL) & ~255ULL;
            const uint64_t col_inv_off = (col_off + dir_bytes + 255ULL) & ~255ULL;
            const uint64_t ema_x2_off = (col_inv_off + dir_bytes + 255ULL) & ~255ULL;
            const uint64_t mean_off = (ema_x2_off + dir_bytes + 255ULL) & ~255ULL;
            const uint64_t rms_w_off = (mean_off + dir_bytes + 255ULL) & ~255ULL;
            const size_t alloc_sz = static_cast<size_t>((rms_w_off + dir_bytes + 4095ULL) & ~4095ULL);
            KfdAllocation alloc = runtime.alloc(alloc_sz, false);
            if (alloc.va) {
                uint8_t* bp = static_cast<uint8_t*>(runtime.address(alloc));
                if (k_pad > k) std::memset(bp + dir_bytes, 0, static_cast<size_t>(dir_pad_bytes - dir_bytes));
                std::memset(bp + scratch_off, 0, 8192u);
                std::memset(bp + left_off, 0, 8u);
                std::memset(bp + ema_x2_off, 0, static_cast<size_t>(dir_bytes));
                runtime.mark_host_written();
                const uint64_t sq_sums_off = chunks * static_cast<uint64_t>(k) * 4ULL;
                ArgBuf c1;
                c1.ptr(a->data); c1.ptr(bp + prefix_off); c1.ptr(bp + prefix_off + sq_sums_off);
                c1.u32(n); c1.u32(k); c1.u64(a->nb[1]); c1.u32(wtype);
                ArgBuf c2;
                c2.ptr(bp + prefix_off); c2.ptr(bp + mean_off);
                c2.u32(static_cast<uint32_t>(chunks)); c2.u32(k);
                ArgBuf c3;
                c3.ptr(bp + prefix_off + sq_sums_off); c3.ptr(bp + rms_w_off);
                c3.u32(static_cast<uint32_t>(chunks)); c3.u32(k);
                bool ok = launch_args_static(runtime, "k_lmh_rq_chunk_sum", static_cast<uint32_t>(chunks), 1, 1, 128, 1, 1, c1) &&
                          runtime.barrier() &&
                          launch_args_static(runtime, "k_lmh_rq_col_sum", (k + 255u) / 256u, 1, 1, 256, 1, 1, c2) &&
                          launch_args_static(runtime, "k_lmh_rq_col_sum", (k + 255u) / 256u, 1, 1, 256, 1, 1, c3) &&
                          runtime.barrier() &&
                          runtime.finish();
                bool valid = false;
                uint64_t col_sig = 0ULL;
                bool col_cache_hit = false;
                if (ok) {
                    float* mean_p = reinterpret_cast<float*>(bp + mean_off);
                    float* rms_p  = reinterpret_cast<float*>(bp + rms_w_off);
                    const double inv_n = 1.0 / static_cast<double>(n);
                    for (uint32_t i = 0; i < k; ++i) {
                        mean_p[i] = static_cast<float>(static_cast<double>(mean_p[i]) * inv_n);
                        rms_p[i]  = static_cast<float>(std::sqrt(std::max<double>(static_cast<double>(rms_p[i]) * inv_n, 0.0)));
                    }
                    col_sig = rq_compute_col_sig(mean_p, rms_p);
                    std::vector<float> cached_cw;
                    col_cache_hit = rq_load_col_cache(col_sig, cached_cw);
                    bool dir_ok = false;
                    if (col_cache_hit) {
                        dir_ok = write_rq_col_dir(bp, col_off, col_inv_off, mean_p, rms_p, nullptr, 0u, cached_cw.data());
                        if (!dir_ok) col_cache_hit = false;
                    }
                    if (!dir_ok) {
                        dir_ok = write_rq_col_dir(bp, col_off, col_inv_off, mean_p, rms_p, nullptr, 0u);
                    }
                    if (dir_ok) {
                        runtime.mark_host_written();
                        ArgBuf enc;
                        enc.ptr(a->data); enc.ptr(bp); enc.ptr(bp + col_off);
                        enc.ptr(bp + prefix_off); enc.ptr(bp + pcoef_off);
                        enc.ptr(bp + rest_b1_off); enc.ptr(bp + second_b2_off);
                        enc.ptr(bp + rcoef_off);
                        if (use_b3) {
                            enc.ptr(bp + third_b3_off); enc.ptr(bp + tcoef_off); enc.ptr(bp + b3coef_off);
                        }
                        enc.ptr(bp + left_off);
                        enc.u32(k); enc.u32(psteps); enc.u64(a->nb[1]); enc.u32(wtype);
                        ok = launch_args_static(runtime, use_b3 ? "k_lmh_rq_encode_b3" : "k_lmh_rq_encode",
                                                n, 1, 1, 64, 1, 1, enc) &&
                             runtime.barrier() && runtime.finish();
                        if (ok) {
                            uint32_t* fl = reinterpret_cast<uint32_t*>(bp + left_off);
                            valid = (fl[0] == 0u && fl[1] != 0u);
                            std::memset(bp + left_off, 0, 8u);
                            std::memset(bp + scratch_off, 0, 8192u);
                            runtime.mark_host_written();
                        }
                    }
                }
                KfdRegistry::LmheadRqEntry e;
                e.src_ptr = a->data;
                e.src_lo = reinterpret_cast<uintptr_t>(a->data);
                const uint64_t rbytes = (wtype == 8u) ? static_cast<uint64_t>(k >> 5) * 34ULL : static_cast<uint64_t>(k >> 8) * 210ULL;
                e.src_hi = e.src_lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(rbytes);
                e.n = n; e.k = k; e.psteps = psteps; e.wtype = wtype; e.nb1 = a->nb[1];
                e.alloc = alloc; e.ptr = bp;
                e.prefix_off = prefix_off; e.pcoef_off = pcoef_off;
                e.rest_b1_off = rest_b1_off; e.second_b2_off = second_b2_off;
                e.rcoef_off = rcoef_off; e.third_b3_off = third_b3_off;
                e.tcoef_off = tcoef_off; e.b3coef_off = b3coef_off; e.use_b3 = use_b3;
                e.bounds_off = bounds_off;
                e.left_off = left_off; e.rest_list_off = rest_list_off;
                e.scratch_off = scratch_off;
                e.col_off = col_off; e.col_inv_off = col_inv_off;
                e.ema_x2_off = ema_x2_off; e.mean_off = mean_off; e.rms_w_off = rms_w_off;
                e.alloc_bytes = alloc_sz;
                e.col_sig = col_sig;
                if (col_cache_hit && valid) {
                    e.adapted = true;
                    e.sample_cnt = 16u;
                }
                e.valid = valid;
                std::fprintf(stderr, "ggml-kfd: lmh_rq built V=%u K=%u type=%s psteps=%u/%u VRAM=%.1f MiB valid=%d col_cache=%d\n",
                             n, k, wtype == 8u ? "Q8_0" : "Q6_K", psteps, total_steps,
                             static_cast<double>(alloc_sz) / (1024.0 * 1024.0), valid ? 1 : 0,
                             (col_cache_hit && valid) ? 1 : 0);
                {
                    std::lock_guard<std::mutex> lk(registry->lmh_rq_mutex);
                    registry->lmh_rq_entries.push_back(e);
                    registry->layout_reg.register_entry(KfdSidecarKind::LmheadRq, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.alloc_bytes);
                }
                qe = e;
            }
        }
        if (!qe || !qe->valid) return 0;

        uint8_t* bp = static_cast<uint8_t*>(qe->ptr);
        const bool use_rest = (psteps < total_steps);
        if (m == 1u) {
            const char* scr_kn = (psteps == 8u) ? "k_lmh_rq_screen_p8" :
                                 (psteps == 12u) ? "k_lmh_rq_screen_p12" :
                                 (psteps == 16u) ? "k_lmh_rq_screen_p16" : "k_lmh_rq_screen_p24";
            const bool track_ema = (!qe->adapted && qe->sample_cnt < 16u && !runtime.is_capturing());
            if (track_ema && !qe->adapting_armed) {
                std::lock_guard<std::mutex> lk(registry->lmh_rq_mutex);
                for (auto& ent : registry->lmh_rq_entries) {
                    if (ent.ptr == qe->ptr && !ent.adapted && !ent.adapting_armed) {
                        ent.adapting_armed = true;
                        registry->lmh_rq_adapting_cnt.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            auto launch_rq = [&]() -> bool {
                ArgBuf a0;
                a0.ptr(bp); a0.ptr(bp + qe->col_inv_off);
                a0.ptr(track_ema ? (bp + qe->ema_x2_off) : nullptr);
                a0.ptr(b->data); a0.ptr(bp + qe->scratch_off);
                a0.u32(k); a0.u32(psteps);
                if (!launch_args_static(runtime, "k_lmh_rq_prepare", 1, 1, 1, 256, 1, 1, a0) || !runtime.barrier()) return false;
                ArgBuf a1;
                a1.ptr(bp + qe->prefix_off); a1.ptr(bp + qe->pcoef_off);
                a1.ptr(bp + qe->bounds_off); a1.ptr(dst->data);
                a1.ptr(bp + qe->scratch_off); a1.u32(n);
                if (!launch_args_static(runtime, scr_kn, (n + 255u) / 256u, 1, 1, 256, 1, 1, a1) || !runtime.barrier()) return false;
                ArgBuf a2;
                a2.ptr(a->data); a2.ptr(b->data); a2.ptr(bp + qe->scratch_off);
                a2.u32(k); a2.u64(a->nb[1]); a2.u32(wtype);
                if (!launch_args_static(runtime, "k_lmh_rq_nominee", 256, 1, 1, 32, 1, 1, a2) || !runtime.barrier()) return false;
                if (use_rest) {
                    ArgBuf a4;
                    a4.ptr(bp + qe->rest_b1_off); a4.ptr(bp + qe->pcoef_off); a4.ptr(bp + qe->rcoef_off);
                    a4.ptr(bp + qe->bounds_off); a4.ptr(bp + qe->scratch_off);
                    a4.ptr(bp + qe->rest_list_off);
                    a4.u32(n); a4.u32(k_pad); a4.u32(psteps); a4.u32(80u);
                    if (!launch_args_static(runtime, "k_lmh_rq_rest_scan", 80, 1, 1, 256, 1, 1, a4) || !runtime.barrier()) return false;
                    if (qe->use_b3) {
                        ArgBuf a5;
                        a5.ptr(a->data); a5.ptr(b->data); a5.ptr(bp + qe->second_b2_off); a5.ptr(bp + qe->third_b3_off);
                        a5.ptr(bp + qe->pcoef_off); a5.ptr(bp + qe->rcoef_off);
                        a5.ptr(bp + qe->tcoef_off); a5.ptr(bp + qe->b3coef_off);
                        a5.ptr(bp + qe->bounds_off); a5.ptr(bp + qe->scratch_off);
                        a5.ptr(bp + qe->rest_list_off);
                        a5.ptr(dst->data); a5.u32(k_arg_exact); a5.u64(a->nb[1]); a5.u32(wtype); a5.u32(1u); a5.u32(240u);
                        return launch_args_static(runtime, "k_lmh_rq_exact_b3", 240, 1, 1, 256, 1, 1, a5);
                    }
                    ArgBuf a5;
                    a5.ptr(a->data); a5.ptr(b->data); a5.ptr(bp + qe->second_b2_off);
                    a5.ptr(bp + qe->pcoef_off); a5.ptr(bp + qe->rcoef_off);
                    a5.ptr(bp + qe->bounds_off); a5.ptr(bp + qe->scratch_off);
                    a5.ptr(bp + qe->rest_list_off);
                    a5.ptr(dst->data); a5.u32(k_arg_exact); a5.u64(a->nb[1]); a5.u32(wtype); a5.u32(1u); a5.u32(240u);
                    return launch_args_static(runtime, "k_lmh_rq_exact", 240, 1, 1, 256, 1, 1, a5);
                }
                if (qe->use_b3) {
                    ArgBuf a5;
                    a5.ptr(a->data); a5.ptr(b->data); a5.ptr(bp + qe->second_b2_off); a5.ptr(bp + qe->third_b3_off);
                    a5.ptr(bp + qe->pcoef_off); a5.ptr(bp + qe->rcoef_off);
                    a5.ptr(bp + qe->tcoef_off); a5.ptr(bp + qe->b3coef_off);
                    a5.ptr(bp + qe->bounds_off); a5.ptr(bp + qe->scratch_off);
                    a5.ptr(dst->data); a5.u32(n); a5.u32(k_arg_exact); a5.u64(a->nb[1]); a5.u32(wtype); a5.u32(240u);
                    return launch_args_static(runtime, "k_lmh_rq_exact_scan_b3", 240, 1, 1, 256, 1, 1, a5);
                }
                ArgBuf a5;
                a5.ptr(a->data); a5.ptr(b->data); a5.ptr(bp + qe->second_b2_off);
                a5.ptr(bp + qe->pcoef_off); a5.ptr(bp + qe->rcoef_off);
                a5.ptr(bp + qe->bounds_off); a5.ptr(bp + qe->scratch_off);
                a5.ptr(dst->data); a5.u32(n); a5.u32(k_arg_exact); a5.u64(a->nb[1]); a5.u32(wtype); a5.u32(240u);
                return launch_args_static(runtime, "k_lmh_rq_exact_scan", 240, 1, 1, 256, 1, 1, a5);
            };
            *handled = true;
            const bool ok_ex = launch_rq();
            static const bool rq_stats = (std::getenv("GGML_KFD_LMHEAD_RABITQ_STATS") != nullptr);
            static std::atomic<uint64_t> calls{0};
            const uint64_t c_prev = calls.load(std::memory_order_relaxed);
            const bool need_stats = (rq_stats && c_prev < 16u);
            if (ok_ex) calls.fetch_add(1u, std::memory_order_relaxed);
            if (ok_ex && (track_ema || need_stats)) {
                if (runtime.barrier() && runtime.finish()) {
                    const uint32_t* sc_u = reinterpret_cast<const uint32_t*>(bp + qe->scratch_off + 2048u);
                    if (need_stats) {
                        const float alpha_x = *reinterpret_cast<const float*>(bp + qe->scratch_off + 2068u);
                        std::fprintf(stderr, "ggml-kfd: lmh_rq stats[%llu]: left=%u rest=%u alpha_x=%.5f\n",
                                     (unsigned long long)calls, sc_u[1], sc_u[2], alpha_x);
                    }
                    if (track_ema) {
                        bool do_rebuild = false;
                        uint32_t sc_cnt = 0u;
                        uint64_t lsum = 0u;
                        {
                            std::lock_guard<std::mutex> lk(registry->lmh_rq_mutex);
                            for (auto& ent : registry->lmh_rq_entries) {
                                if (ent.ptr == qe->ptr && !ent.adapted && ent.sample_cnt < 16u) {
                                    const uint32_t eff_left = sc_u[1] ? sc_u[1] : sc_u[2];
                                    ent.left_sum += eff_left;
                                    sc_cnt = ++ent.sample_cnt;
                                    lsum = ent.left_sum;
                                    if (sc_cnt == 16u) {
                                        ent.adapted = true;
                                        if (ent.adapting_armed) {
                                            ent.adapting_armed = false;
                                            registry->lmh_rq_adapting_cnt.fetch_sub(1u, std::memory_order_relaxed);
                                        }
                                        do_rebuild = (static_cast<double>(lsum) / (16.0 * static_cast<double>(n)) > 0.30);
                                    }
                                    break;
                                }
                            }
                        }
                        if (do_rebuild) {
                            const float* mean_p = reinterpret_cast<const float*>(bp + qe->mean_off);
                            const float* rms_p  = reinterpret_cast<const float*>(bp + qe->rms_w_off);
                            const float* ema_p  = reinterpret_cast<const float*>(bp + qe->ema_x2_off);
                            bool reb_ok = write_rq_col_dir(bp, qe->col_off, qe->col_inv_off, mean_p, rms_p, ema_p, 16u);
                            if (reb_ok) {
                                std::memset(bp + qe->left_off, 0, 8u);
                                std::memset(bp + qe->scratch_off, 0, 8192u);
                                runtime.mark_host_written();
                                ArgBuf enc;
                                enc.ptr(a->data); enc.ptr(bp); enc.ptr(bp + qe->col_off);
                                enc.ptr(bp + qe->prefix_off); enc.ptr(bp + qe->pcoef_off);
                                enc.ptr(bp + qe->rest_b1_off); enc.ptr(bp + qe->second_b2_off);
                                enc.ptr(bp + qe->rcoef_off);
                                if (qe->use_b3) {
                                    enc.ptr(bp + qe->third_b3_off); enc.ptr(bp + qe->tcoef_off); enc.ptr(bp + qe->b3coef_off);
                                }
                                enc.ptr(bp + qe->left_off);
                                enc.u32(k); enc.u32(psteps); enc.u64(a->nb[1]); enc.u32(wtype);
                                reb_ok = launch_args_static(runtime, qe->use_b3 ? "k_lmh_rq_encode_b3" : "k_lmh_rq_encode",
                                                            n, 1, 1, 64, 1, 1, enc) &&
                                         runtime.barrier() && runtime.finish();
                                if (reb_ok) {
                                    const uint32_t* fl = reinterpret_cast<const uint32_t*>(bp + qe->left_off);
                                    reb_ok = (fl[0] == 0u && fl[1] != 0u);
                                    std::memset(bp + qe->left_off, 0, 8u);
                                    std::memset(bp + qe->scratch_off, 0, 8192u);
                                    runtime.mark_host_written();
                                }
                            }
                            if (!reb_ok) {
                                std::lock_guard<std::mutex> lk(registry->lmh_rq_mutex);
                                for (auto& ent : registry->lmh_rq_entries) {
                                    if (ent.ptr == qe->ptr) { ent.valid = false; break; }
                                }
                            } else {
                                rq_save_col_cache(qe->col_sig, reinterpret_cast<const float*>(bp + qe->col_off));
                            }
                            std::fprintf(stderr, "ggml-kfd: lmh_rq adaptive col rebuild V=%u K=%u avg_left=%.3f ok=%d\n",
                                         n, k, static_cast<double>(lsum) / (16.0 * static_cast<double>(n)), reb_ok ? 1 : 0);
                        } else if (sc_cnt == 16u) {
                            rq_save_col_cache(qe->col_sig, reinterpret_cast<const float*>(bp + qe->col_off));
                        }
                    }
                }
            }
            return ok_ex ? 1 : -1;
        }

        // Batched M=2..32 RaBitQ (chunked <=8 tokens/pass; reuses M=1 encoded weights & batch_ws, 0 extra VRAM)
        uint64_t b_bounds_off = 0ULL, b_sc_off = 0ULL;
        void* batch_ptr = registry->ensure_lmh_rq_batch_ws(*qe, &b_bounds_off, &b_sc_off);
        if (!batch_ptr) return 0;
        uint8_t* bws = static_cast<uint8_t*>(batch_ptr);
        const uint64_t padded = (static_cast<uint64_t>(n) + 255ULL) & ~255ULL;
        const uint64_t dst_stride_f32 = dst->nb[1] / sizeof(float);
        *handled = true;
        uint32_t m_off = 0u;
        while (m_off < m) {
            if (m_off > 0u && !runtime.barrier()) return -1;
            const uint32_t rem = m - m_off;
            const uint32_t cm = (rem == 9u) ? 5u : std::min<uint32_t>(8u, rem);
            const uint8_t* b_cur = static_cast<const uint8_t*>(b->data) + static_cast<size_t>(m_off) * b->nb[1];
            uint8_t* d_cur = static_cast<uint8_t*>(dst->data) + static_cast<size_t>(m_off) * dst->nb[1];
            const char* scr_m_kn = (cm <= 4u) ? "k_lmh_rq_screen_m4" : "k_lmh_rq_screen_m8";
            ArgBuf p0;
            p0.ptr(bp); p0.ptr(bp + qe->col_inv_off); p0.ptr(nullptr);
            p0.ptr(b_cur); p0.ptr(bws + b_sc_off);
            p0.u32(k); p0.u32(psteps); p0.u64(b->nb[1]);
            if (!launch_args_static(runtime, "k_lmh_rq_prepare_m", cm, 1, 1, 256, 1, 1, p0) || !runtime.barrier()) return -1;
            ArgBuf p1;
            p1.ptr(bp + qe->prefix_off); p1.ptr(bp + qe->pcoef_off);
            p1.ptr(bws + b_bounds_off); p1.ptr(d_cur); p1.ptr(bws + b_sc_off);
            p1.u32(n); p1.u32(cm); p1.u32(psteps); p1.u64(padded); p1.u64(dst_stride_f32);
            if (!launch_args_static(runtime, scr_m_kn, (n + 255u) / 256u, 1, 1, 256, 1, 1, p1) || !runtime.barrier()) return -1;
            ArgBuf p2;
            p2.ptr(a->data); p2.ptr(b_cur); p2.ptr(bws + b_sc_off);
            p2.u32(k); p2.u64(a->nb[1]); p2.u32(wtype); p2.u64(b->nb[1]);
            if (!launch_args_static(runtime, "k_lmh_rq_nominee_m", 256, cm, 1, 32, 1, 1, p2) || !runtime.barrier()) return -1;
            ArgBuf p3;
            p3.ptr(a->data); p3.ptr(b_cur); p3.ptr(bp + qe->rest_b1_off); p3.ptr(bp + qe->second_b2_off);
            p3.ptr(bp + qe->pcoef_off); p3.ptr(bp + qe->rcoef_off);
            p3.ptr(bws + b_bounds_off); p3.ptr(bws + b_sc_off); p3.ptr(d_cur);
            p3.u32(n); p3.u32(k_arg_exact); p3.u32(cm); p3.u32(psteps);
            p3.u64(padded); p3.u64(dst_stride_f32); p3.u64(b->nb[1]); p3.u64(a->nb[1]);
            p3.u32(wtype); p3.u32(use_rest ? 1u : 0u); p3.u32(240u);
            if (!launch_args_static(runtime, "k_lmh_rq_exact_scan_m", 240, 1, 1, 256, 1, 1, p3)) return -1;
            m_off += cm;
        }
        return 1;
    };

    // ---- M = 1: Decode Matrix-Vector ----
    auto try_ensure_q8_kmaj = [&](bool allow_repack) -> std::optional<KfdRegistry::Q8KmajEntry> {
        static const bool q8_kmaj_en = (std::getenv("GGML_KFD_NO_Q8_KMAJ") == nullptr);
        if (!q8_kmaj_en || !registry) return std::nullopt;
        if (auto km = registry->find_q8_kmaj(a, n, k)) return km;
        if (!allow_repack) return std::nullopt;
        auto is_relu_op = [](auto&& self, const ggml_tensor* u, int dep) -> bool {
            if (!u || dep > 4) return false;
            if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_RELU) return true;
            if ((u->op == GGML_OP_VIEW || u->op == GGML_OP_CONT) && u->src[0]) return self(self, u->src[0], dep + 1);
            return false;
        };
        auto is_relu2_like = [&](auto&& self, const ggml_tensor* t, int dep) -> bool {
            if (!t || dep > 4) return false;
            if (is_relu_op(is_relu_op, t, dep)) return true;
            if (t->op == GGML_OP_SQR && is_relu_op(is_relu_op, t->src[0], dep + 1)) return true;
            if (t->op == GGML_OP_MUL && t->src[0] && t->src[1] && t->src[0] == t->src[1] &&
                is_relu_op(is_relu_op, t->src[0], dep + 1)) return true;
            if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT) && t->src[0]) return self(self, t->src[0], dep + 1);
            return false;
        };
        if (!is_relu2_like(is_relu2_like, b, 0)) return std::nullopt;
        const uint64_t q_bytes = static_cast<uint64_t>(n) * k;
        const uint64_t d_off   = (q_bytes + 255ULL) & ~255ULL;
        const uint64_t d_bytes = static_cast<uint64_t>(k >> 5) * n * 2ULL;
        const size_t alloc_sz  = static_cast<size_t>((d_off + d_bytes + 4095ULL) & ~4095ULL);
        bool budget_ok = false;
        {
            std::lock_guard<std::mutex> lk(registry->q8_kmaj_mutex);
            budget_ok = (registry->q8_kmaj_total_bytes + alloc_sz <= (2048ULL << 20));
        }
        if (!budget_ok) return std::nullopt;
        KfdAllocation alloc = runtime.alloc(alloc_sz, false);
        if (!alloc.va) return std::nullopt;
        uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
        ArgBuf rp;
        rp.ptr(a->data); rp.ptr(dst_base); rp.ptr(dst_base + d_off);
        rp.u32(n); rp.u32(k); rp.u64(a->nb[1]);
        const uint32_t nb = k >> 5;
        const bool rpok = launch_args_static(runtime, "k_repack_q8_0_kmaj",
            (n + 3u) / 4u, (nb + 63u) / 64u, 1, 256, 1, 1, rp) && runtime.barrier();
        if (!rpok) { runtime.release(alloc); return std::nullopt; }
        KfdRegistry::Q8KmajEntry e;
        e.src_ptr = a->data;
        e.src_lo = reinterpret_cast<uintptr_t>(a->data);
        e.src_hi = e.src_lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(nb) * 34u;
        e.n = n; e.k = k; e.nb1 = a->nb[1];
        e.alloc = alloc; e.ptr = dst_base; e.d_off = d_off; e.alloc_bytes = alloc_sz;
        {
            std::lock_guard<std::mutex> lk(registry->q8_kmaj_mutex);
            registry->q8_kmaj_entries.push_back(e);
            registry->layout_reg.register_entry(KfdSidecarKind::Q8Kmaj, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.alloc_bytes);
            registry->q8_kmaj_total_bytes += alloc_sz;
            registry->rebuild_q8_kmaj_index_locked();
        }
        registry->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        return e;
    };

    if (m == 1u) {
        if (batch2 != 1u || batch3 != 1u || a_ne2 != 1u || a_ne3 != 1u) return true;
        bool mv_ok = false;
        switch (a->type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:   mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_IQ4_NL: mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_MXFP4:  mv_ok = (k & 31u) == 0; break;
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS: mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_TQ1_0:
            case GGML_TYPE_TQ2_0:  mv_ok = (k & 255u) == 0; break;
            case GGML_TYPE_F8_E4M3: mv_ok = (k & 31u) == 0; break;
            case GGML_TYPE_NVFP4:
            case GGML_TYPE_Q2_0:    mv_ok = (k & 63u) == 0; break;
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_PTQ1_0:  mv_ok = (k & 127u) == 0; break;
            default: break;
        }
        if (!mv_ok) return true;

        if (const int r_vt = try_drafter_vocab_trim(); r_vt != 0) return r_vt > 0;
        if (const int r_lh = try_lmhead_2stage(); r_lh != 0) return r_lh > 0;
        if (const int r_rq = try_lmhead_rabitq(); r_rq != 0) return r_rq > 0;
        static const bool v2_bf16_raw = (std::getenv("GGML_KFD_V2_BF16_RAW") != nullptr);
        static const bool v2_f32_raw  = (std::getenv("GGML_KFD_V2_F32_RAW") != nullptr);
        if (src0_readonly && !kfd_zip_disabled() && registry) {
            if (a->type == GGML_TYPE_BF16 && !v2_bf16_raw) {
                const int c11_env = kfd_config().c11_mode;
                const auto ze = registry->find_zip(a);
                auto launch_z3 = [&]() -> bool {
                    ArgBuf zc;
                    zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(dst->data); zc.ptr(add_ptr);
                    zc.u32(n); zc.u32(k);
                    zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte)); zc.u64(dst->nb[0]);
                    zc.u32(kfd_use_nt_for(ze->zip_bytes, a->data) ? 1u : 0u);
                    if (k >= 2048u && n >= 2048u && n <= 16384u) {
                        return launch_args_static(runtime, "k_mv_sk2_bx64_zip3c_bf16_slc", n, 1, 1, 64, 1, 1, zc);
                    }
                    const bool use_sk_zc = (k >= 1024u) && ((n <= 16384u) || k >= 8192u);
                    zc.u32(use_sk_zc ? 4u : 1u);
                    return launch_args_static(runtime, "k_mv_sk_zip3c_bf16_slc",
                                              use_sk_zc ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, zc);
                };
                if (c11_env != 0 && n >= kfd_c11::kMinRows && b->nb[0] == sizeof(float) && (reinterpret_cast<uintptr_t>(b->data) & 15u) == 0u) {
                    if (const auto ce = registry->find_c11(a)) {
                        void* claims_ptr = registry->ensure_c11_claims_buf();
                        if (claims_ptr && ce->claims_slot < KfdRegistry::kMaxC11ClaimSlots) {
                            const KfdTuneKey ckey{TUNE_MV_BF16_C11, static_cast<uint32_t>(a->type), 1u, n, k};
                            int use_c11 = (c11_env == 1 || n >= 2048u) ? 1 : 0;
                            const bool c_whole = (c11_env != 1) && kfd_autotune_whole() && ze && ze->fmt == 3;
                            if (c_whole) {
                                use_c11 = kfd_autotune_select(ckey, use_c11, 2);
                            } else if (c11_env != 1) {
                                (void)KfdAutotuneCache::instance().lookup(ckey, use_c11);
                            }
                            auto launch_c11 = [&]() -> bool {
                                const uint32_t c11_k4096_wg = kfd_config().c11_k4096_wg;
                                const int c11_slc_env = kfd_config().c11_slc;
                                const uint32_t max_wg = (k == 4096u) ? c11_k4096_wg : 40u;
                                const uint32_t n_wg = std::min<uint32_t>(max_wg, (ce->units + 7u) / 8u);
                                void* claims_slot_ptr = static_cast<uint8_t*>(claims_ptr) +
                                    static_cast<size_t>(ce->claims_slot) * 2u * 64u;
                                const uint32_t slc_flag = static_cast<uint32_t>(c11_slc_env);
                                ArgBuf ca;
                                ca.ptr(ce->data_ptr); ca.ptr(ce->hdr_ptr); ca.ptr(ce->tbl_ptr); ca.ptr(claims_slot_ptr);
                                ca.ptr(b->data); ca.ptr(dst->data); ca.ptr(add_ptr);
                                ca.u32(ce->units); ca.u32(ce->min_length); ca.u64(dst->nb[0]);
                                ca.u32(slc_flag);
                                ca.u32(n_wg);
                                return launch_args_static(runtime,
                                                          (k == 2048u) ? "k_mv_c11_bf16_k2048" : "k_mv_c11_bf16_k4096",
                                                          n_wg, 1, 1, 256, 1, 1, ca);
                            };
                            if (use_c11) {
                                *handled = true;
                                return launch_c11();
                            }
                        }
                    }
                }
                if (ze) {
                    *handled = true;
                    if (ze->fmt == 3) return launch_z3();
                    *handled = false;
                }
            } else if (a->type == GGML_TYPE_F32 && !v2_f32_raw) {
                if (const auto ze = registry->find_zip_f32(a)) {
                    if (ze->fmt == 6) {
                        *handled = true;
                        ArgBuf zc;
                        zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(dst->data); zc.ptr(add_ptr);
                        zc.u32(n); zc.u32(k);
                        zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte)); zc.u64(dst->nb[0]);
                        zc.u32(kfd_use_nt_for(ze->zip_bytes, a->data) ? 1u : 0u);
                        if ((k == 512u && n >= 1024u) || n > 16384u || k < 512u) {
                            zc.u32(1u);
                            return launch_args_static(runtime, "k_mv_sk_zip3c_bf16_slc", (n + 3u) / 4u, 1, 1, 128, 1, 1, zc);
                        }
                        if (n >= 2048u || k <= 1024u) {
                            return launch_args_static(runtime, "k_mv_sk2_bx64_zip3c_bf16_slc", n, 1, 1, 64, 1, 1, zc);
                        }
                        zc.u32(4u);
                        return launch_args_static(runtime, "k_mv_sk_zip3c_bf16_slc", n, 1, 1, 128, 1, 1, zc);
                    }
                }
            }
        }

        ArgBuf fargs;
        if ((!add_other || (add_other->type == GGML_TYPE_F32 && add_other->nb[0] == sizeof(float))) &&
            (!registry || !registry->has_soa_overlap(a)) &&
            kfd_v2::bridge_try_dispatch_gemv(&runtime, a, b, dst, add_ptr)) {
            *handled = true;
            return true;
        }
        fargs.ptr(a->data); fargs.ptr(b->data); fargs.ptr(dst->data); fargs.ptr(add_ptr);
        fargs.u32(n); fargs.u32(k);
        fargs.u64(a->nb[1]); fargs.u64(dst->nb[0]);
        const bool use_nt = kfd_use_nt_for(static_cast<size_t>(n) * a->nb[1], a->data);
        if (w14d_type_ok(a->type, k, true, false)) {
            *handled = true;
            return launch_w14d_mv1(runtime, a->type, n, k, use_nt, fargs);
        }
        if (a->type == GGML_TYPE_Q8_0 && (k & 31u) == 0u &&
            static_cast<uint64_t>(k >> 5) * 34ULL <= 0x7fffffffULL) {
            const bool use_soa = registry && registry->find_soa_exact(a, n, k);
            if (!use_soa) kfd_ensure_aos(registry, a, false);
            if (kfd_lmhead_q4_exact_enabled() && src0_readonly && registry && !use_soa && !add_ptr &&
                n >= 65536u && k >= 512u && dst->nb[0] == sizeof(float) &&
                b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) &&
                (reinterpret_cast<uintptr_t>(b->data) & 3u) == 0u) {
                auto qe = registry->find_lmh_q4(a, n, k);
                if (!qe) {
                    const uint64_t nb = k >> 5;
                    const uint64_t q_bytes = static_cast<uint64_t>(n) * nb * 16ULL;
                    const uint64_t d_off = (q_bytes + 255ULL) & ~255ULL;
                    const uint64_t d_bytes = static_cast<uint64_t>(n) * nb * 2ULL;
                    const uint64_t c_off = (d_off + d_bytes + 255ULL) & ~255ULL;
                    const uint64_t c_bytes = static_cast<uint64_t>(n) * 4ULL;
                    const uint64_t ub_off = (c_off + c_bytes + 255ULL) & ~255ULL;
                    const uint64_t cand_off = (ub_off + c_bytes + 255ULL) & ~255ULL;
                    const uint64_t meta_off = (cand_off + c_bytes + 255ULL) & ~255ULL;
                    const uint64_t thresh_off = meta_off + 256ULL;
                    const size_t alloc_sz = static_cast<size_t>((thresh_off + 4095ULL) & ~4095ULL);
                    KfdAllocation alloc = runtime.alloc(alloc_sz, false);
                    if (alloc.va) {
                        uint8_t* bp = static_cast<uint8_t*>(runtime.address(alloc));
                        ArgBuf ba;
                        ba.ptr(a->data); ba.ptr(bp); ba.ptr(bp + d_off); ba.ptr(bp + c_off);
                        ba.u32(n); ba.u32(k); ba.u64(a->nb[1]);
                        if (launch_args_static(runtime, "k_lmhead_q4_build", (n + 127u) / 128u, 1, 1, 128, 1, 1, ba) &&
                            runtime.barrier()) {
                            KfdRegistry::LmheadQ4Entry e;
                            e.src_ptr = a->data;
                            e.src_lo = reinterpret_cast<uintptr_t>(a->data);
                            e.src_hi = e.src_lo + static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(nb) * 34u;
                            e.n = n; e.k = k; e.nb1 = a->nb[1];
                            e.alloc = alloc; e.ptr = bp;
                            e.d_off = d_off; e.c_off = c_off; e.ub_off = ub_off;
                            e.cand_off = cand_off; e.meta_off = meta_off; e.thresh_off = thresh_off;
                            e.alloc_bytes = alloc_sz;
                            {
                                std::lock_guard<std::mutex> lk(registry->lmh_q4_mutex);
                                registry->lmh_q4_entries.push_back(e);
                                registry->layout_reg.register_entry(KfdSidecarKind::LmheadQ4, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.alloc_bytes);
                            }
                            registry->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
                            qe = e;
                        } else {
                            runtime.release(alloc);
                        }
                    }
                }
                if (qe) {
                    *handled = true;
                    uint8_t* bp = static_cast<uint8_t*>(qe->ptr);
                    ArgBuf a0;
                    a0.ptr(b->data); a0.ptr(bp + qe->meta_off); a0.u32(k);
                    if (!launch_args_static(runtime, "k_lmhead_q4_xnorm_init", 1, 1, 1, 256, 1, 1, a0) || !runtime.barrier()) return false;
                    ArgBuf a1;
                    a1.ptr(bp); a1.ptr(bp + qe->d_off); a1.ptr(bp + qe->c_off); a1.ptr(b->data);
                    a1.ptr(bp + qe->meta_off); a1.ptr(bp + qe->ub_off); a1.ptr(dst->data);
                    a1.u32(n); a1.u32(k);
                    if (!launch_args_static(runtime, "k_lmhead_q4_screen", (n + 3u) / 4u, 1, 1, 128, 1, 1, a1) || !runtime.barrier()) return false;
                    ArgBuf a2;
                    a2.ptr(a->data); a2.ptr(b->data); a2.ptr(bp + qe->meta_off); a2.ptr(bp + qe->thresh_off);
                    a2.u32(k); a2.u64(a->nb[1]); a2.f32(kfd_lmhead_q4_margin());
                    if (!launch_args_static(runtime, "k_lmhead_q4_top1_thresh", 1, 1, 1, 32, 1, 1, a2) || !runtime.barrier()) return false;
                    ArgBuf a3;
                    a3.ptr(bp + qe->ub_off); a3.ptr(bp + qe->thresh_off); a3.ptr(bp + qe->cand_off);
                    a3.ptr(bp + qe->meta_off); a3.u32(n);
                    if (!launch_args_static(runtime, "k_lmhead_q4_filter", (n + 255u) / 256u, 1, 1, 256, 1, 1, a3) || !runtime.barrier()) return false;
                    ArgBuf a4;
                    a4.ptr(a->data); a4.ptr(b->data); a4.ptr(bp + qe->cand_off); a4.ptr(bp + qe->meta_off);
                    a4.ptr(dst->data); a4.u32(k); a4.u64(a->nb[1]);
                    return launch_args_static(runtime, "k_lmhead_q4_rescore", 160, 1, 1, 128, 1, 1, a4);
                }
            }
            if (src0_readonly && k >= 2048u && n >= 512u && (n & 1u) == 0u && !use_soa &&
                b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) &&
                (reinterpret_cast<uintptr_t>(b->data) & 3u) == 0u &&
                static_cast<uint64_t>(k) * n <= 0x7fffffffULL) {
                if (auto km = try_ensure_q8_kmaj(true)) {
                    *handled = true;
                    uint8_t* kp = static_cast<uint8_t*>(km->ptr);
                    ArgBuf ka;
                    ka.ptr(kp); ka.ptr(kp + km->d_off); ka.ptr(b->data); ka.ptr(dst->data); ka.ptr(add_ptr);
                    ka.u32(n); ka.u32(k); ka.u64(dst->nb[0]);
                    return launch_args_static(runtime, "k_mv_kmaj_q8_0_64r16w_nt",
                        (n + 63u) / 64u, 1, 1, 512, 1, 1, ka);
                }
            }
            if (!use_soa && (k <= 256u || (k == 512u && n >= 1024u))) {
                *handled = true;
                ArgBuf sargs = fargs;
                sargs.u32((use_nt ? 1u : 0u) | 4u);
                return launch_args_static(runtime, "k_mv1_q8_0",
                    (n + 7u) / 8u, 1, 1, 128, 1, 1, sargs);
            }
            if (n <= 128u && k >= 2048u) {
                *handled = true;
                ArgBuf sargs = fargs;
                sargs.u32((use_nt ? 1u : 0u) | (use_soa ? 2u : 0u));
                return launch_args_static(runtime, "k_mv_sk8_2l_q8_0",
                    n, 1, 1, 256, 1, 1, sargs);
            }
            if (k >= 512u) {
                *handled = true;
                return launch_w13e_q8_mv1(runtime, n, k, use_nt, fargs, use_soa);
            }
        }
        if (w12_mvq_type_ok(a->type, k, n, false)) {
            *handled = true;
            const bool use_w12_sk = w12_mvq_use_sk(a->type, n, k);
            const char* w12_kn = w12_mvq_kernel_name(a->type, use_w12_sk);
            const bool use_soa = registry && registry->find_soa_exact(a, n, k);
            if (!use_soa) kfd_ensure_aos(registry, a, false);
            ArgBuf sargs = fargs;
            sargs.u32((use_nt ? 1u : 0u) | (use_soa ? 2u : 0u));
            return launch_args_static(runtime, w12_kn, use_w12_sk ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, sargs);
        }
        const bool force_sk = (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16 ||
                               a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q5_1);
        const bool use_sk = force_sk || ((a->type != GGML_TYPE_Q8_0) && (k >= 1024u) && (n <= 4096u || k >= 8192u));
        const char* kname = mv_kernel_name(a->type, use_sk);
        if (!kname) return true;
        *handled = true;
        const bool mv_soa_ok = (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 ||
                                a->type == GGML_TYPE_Q5_1 || a->type == GGML_TYPE_MXFP4);
        const bool use_soa = mv_soa_ok && registry && registry->find_soa_exact(a, n, k);
        if (!use_soa) kfd_ensure_aos(registry, a, false);
        if (mv_kernel_has_rt_slc(a->type, use_sk)) fargs.u32((use_nt ? 1u : 0u) | (use_soa ? 2u : 0u));
        if (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) {
            fargs.u32(a->type == GGML_TYPE_BF16 ? 1u : 0u);
            fargs.u32(1u); fargs.u64(0u); fargs.u64(0u); fargs.u32(0u);
        }
        return launch_args_static(runtime, kname, use_sk ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, fargs);
    }

    // ---- M = 2..16: Batched 2-Stage 2-Bit lm_head; M = 2..8 (or M <= 16 when autotuned): Small-Batch Register-Tiled MatMul ----
    if (const int r_vt = try_drafter_vocab_trim(); r_vt != 0) return r_vt > 0;
    if (const int r_lh = try_lmhead_2stage(); r_lh != 0) return r_lh > 0;
    if (const int r_rq = try_lmhead_rabitq(); r_rq != 0) return r_rq > 0;
    if (src0_readonly && m >= 2u && m <= 6u && a->type == GGML_TYPE_Q8_0 && registry && !add_ptr &&
        batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
        n >= 512u && (n & 1u) == 0u && (k & 31u) == 0u &&
        ((m == 2u && k >= 4096u) || (m >= 3u && k >= 8192u)) &&
        b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        (reinterpret_cast<uintptr_t>(b->data) & 3u) == 0u && (b->nb[1] & 3u) == 0u &&
        static_cast<uint64_t>(k) * n <= 0x7fffffffULL) {
        if (auto km = try_ensure_q8_kmaj(true)) {
            *handled = true;
            uint8_t* kp = static_cast<uint8_t*>(km->ptr);
            ArgBuf ka;
            ka.ptr(kp); ka.ptr(kp + km->d_off); ka.ptr(b->data); ka.ptr(dst->data);
            ka.u32(n); ka.u32(m); ka.u32(k);
            ka.u64(b->nb[1]); ka.u64(dst->nb[0]); ka.u64(dst->nb[1]);
            const char* km_kn = (m <= 4u) ? "k_mm_kmaj_q8_0_64r16w_m_nt" : "k_mm_kmaj_q8_0_64r16w_m6_nt";
            return launch_args_static(runtime, km_kn,
                (n + 63u) / 64u, 1, 1, 512, 1, 1, ka);
        }
    }
    const bool m16_zip_cand = (src0_readonly && !kfd_zip_disabled() && registry &&
                               batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                               m >= 9u && m <= 32u && n >= 256u && a->type == GGML_TYPE_BF16 &&
                               ((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u &&
                               registry->find_zip(a).has_value() && registry->find_zip(a)->fmt == 3);
    const bool m16_q8_cand = (m >= 9u && m <= 32u && a->type == GGML_TYPE_Q8_0 &&
                              (k & 31u) == 0u && (k % 512u) == 0u &&
                              ((a_addr | a->nb[1] | (batch2 > 1u ? a->nb[2] : 0ULL) | (batch3 > 1u ? a->nb[3] : 0ULL)) & 1u) == 0u &&
                              a->nb[1] <= 0x3fffffffULL &&
                              static_cast<uint64_t>(k >> 5) * 34ULL <= 0x7fffffffULL &&
                              ((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u &&
                              static_cast<uint64_t>(batch2) * batch3 <= 0xffffffffULL &&
                              (!add_other || (batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u)));
    if (m > 8u && !allow_m4_16 && !m16_zip_cand && !m16_q8_cand) return true;
    const bool m4_soa_cand = (w14d_prec_ok(mm) &&
                             (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K ||
                              a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q5_1) &&
                             batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                             ((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u &&
                             w14d_type_ok(a->type, k, false, false)) ||
                             (m <= 16u && a->type == GGML_TYPE_MXFP4 && (k & 31u) == 0u &&
                              batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                              ((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u);
    if (!m4_soa_cand && registry && registry->has_soa_overlap(a)) {
        const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
        registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
    }
    if (((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) != 0u) return true;
    if (static_cast<uint64_t>(batch2) * batch3 > 0xffffffffULL) return true;
    if (add_other && (batch2 != 1u || batch3 != 1u || a_ne2 != 1u || a_ne3 != 1u)) return true;
    const uint32_t r2 = batch2 / a_ne2;
    const uint32_t r3 = batch3 / a_ne3;
    const uint32_t bz = batch2 * batch3;

    if (src0_readonly && !kfd_zip_disabled() && registry && bz == 1u && a_ne2 == 1u && a_ne3 == 1u &&
        m <= 32u && n >= 256u) {
        if (a->type == GGML_TYPE_BF16) {
            if (const auto ze = registry->find_zip(a); ze && ze->fmt == 3) {
                *handled = true;
                ArgBuf zc;
                zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(dst->data); zc.ptr(add_ptr);
                zc.u32(n); zc.u32(m); zc.u32(k);
                zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte));
                zc.u64(b->nb[1]); zc.u64(dst->nb[0]); zc.u64(dst->nb[1]); zc.u32(add_sm);
                const bool slc_z = kfd_use_slc_m4(ze->zip_bytes, a->data);
                zc.u32(slc_z ? 1u : 0u);
                if (m >= 9u) {
                    static_assert(kfd_abi::k_mall_mm_r2_zip3c_bf16_m16_nargs == 14u &&
                                  kfd_abi::k_mall_mm_r2_zip3c_bf16_m16_bytes == 96u);
                    return launch_args_static(runtime, "k_mall_mm_r2_zip3c_bf16_m16",
                                              grid_for(n, 8), (m + 15u) / 16u, 1, 128, 1, 1, zc);
                }
                return launch_args_static(runtime, "k_mall_mm_r2_zip3c_bf16_m4",
                                          grid_for(n, 8), (m + 7u) / 8u, 1, 128, 1, 1, zc);
            }
        }
    }

    const uint64_t a_al = a_addr | a->nb[1] | (batch2 > 1u ? a->nb[2] : 0ULL) | (batch3 > 1u ? a->nb[3] : 0ULL);
    if (!add_other && batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
        m >= 2u && m <= 8u && (!registry || !registry->has_soa_overlap(a)) &&
        kfd_v2::bridge_try_dispatch_mm(&runtime, a, b, dst)) {
        *handled = true;
        return true;
    }
    if (w14d_prec_ok(mm) && w14d_type_ok(a->type, k, false, false)) {
        *handled = true;
        const bool m4_soa_ok = m4_soa_cand && registry && registry->find_soa_exact(a, n, k);
        if (!m4_soa_ok && registry && registry->has_soa_overlap(a)) {
            const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
            registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
        }
        return launch_w14d_mm(runtime, a, b, dst, add_ptr, add_sm, n, m, k, batch2, r2, r3, bz, m4_soa_ok);
    }
    if (a->type == GGML_TYPE_Q8_0 && (k & 31u) == 0u && (a_al & 1u) == 0u &&
        static_cast<uint64_t>(k >> 5) * 34ULL <= 0x7fffffffULL) {
        *handled = true;
        kfd_ensure_aos(registry, a, false);
        const uint32_t gy_m = (m + 7u) / 8u;
        ArgBuf w9a;
        w9a.ptr(a->data); w9a.ptr(b->data); w9a.ptr(dst->data); w9a.ptr(add_ptr);
        w9a.u32(n); w9a.u32(m); w9a.u32(k);
        w9a.u32(batch2); w9a.u32(r2); w9a.u32(r3);
        w9a.u64(a->nb[1]); w9a.u64(a->nb[2]); w9a.u64(a->nb[3]);
        w9a.u64(b->nb[1]); w9a.u64(b->nb[2]); w9a.u64(b->nb[3]);
        w9a.u64(dst->nb[0]); w9a.u64(dst->nb[1]); w9a.u64(dst->nb[2]); w9a.u64(dst->nb[3]);
        w9a.u32(add_sm);
        if (m >= 9u && k % 512u == 0u && a->nb[1] <= 0x3fffffffULL) {
            static_assert(kfd_abi::k_sp_mm_r8_q8_0_m16_slc_nargs == 21u &&
                          kfd_abi::k_sp_mm_r8_q8_0_m16_slc_bytes == 140u);
            return launch_args_static(runtime, "k_sp_mm_r8_q8_0_m16_slc",
                                      (n + 7u) / 8u, (m + 15u) / 16u, bz, 128, 1, 1, w9a);
        }
        if (m >= kfd_q8_m8_from() && k % 512u == 0u && a->nb[1] <= 0x3fffffffULL) {
            return launch_args_static(runtime, "k_sp_mm_r8_q8_0_m8_slc",
                                      (n + 7u) / 8u, gy_m, bz, 128, 1, 1, w9a);
        }
        return launch_args_static(runtime, "k_sp_mm_r4_q8_0_m4_slc",
                                  (n + 3u) / 4u, gy_m, bz, 128, 1, 1, w9a);
    }
    if (m <= 16u && a->type == GGML_TYPE_MXFP4 && (k & 31u) == 0 && static_cast<uint64_t>(k >> 5) * 17u <= 0x7fffffffULL) {
        *handled = true;
        const bool mxfp4_soa = m4_soa_cand && registry && registry->find_soa_exact(a, n, k);
        if (!mxfp4_soa && registry && registry->has_soa_overlap(a)) {
            const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
            registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
        }
        const bool slc_m4 = kfd_use_slc_m4(static_cast<size_t>(n) * a->nb[1], a->data);
        ArgBuf w12m4;
        w12m4.ptr(a->data); w12m4.ptr(b->data); w12m4.ptr(dst->data); w12m4.ptr(add_ptr);
        w12m4.u32(n); w12m4.u32(m); w12m4.u32(k);
        w12m4.u32(batch2); w12m4.u32(r2); w12m4.u32(r3);
        w12m4.u64(a->nb[1]); w12m4.u64(a->nb[2]); w12m4.u64(a->nb[3]);
        w12m4.u64(b->nb[1]); w12m4.u64(b->nb[2]); w12m4.u64(b->nb[3]);
        w12m4.u64(dst->nb[0]); w12m4.u64(dst->nb[1]); w12m4.u64(dst->nb[2]); w12m4.u64(dst->nb[3]);
        w12m4.u32(add_sm);
        w12m4.u32((slc_m4 ? 1u : 0u) | (mxfp4_soa ? 2u : 0u));
        return launch_args_static(runtime, "k_mall_mm_r4_mxfp4_m4", grid_for(n, 16), (m + 3u) / 4u, bz, 128, 1, 1, w12m4);
    }
    if ((a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) &&
        bz == 1u && a_ne2 == 1u && a_ne3 == 1u && (a_al & 15u) == 0u) {
        *handled = true;
        const bool slc_fp16 = kfd_use_slc_m4(static_cast<size_t>(n) * a->nb[1], a->data);
        ArgBuf fp;
        fp.ptr(a->data); fp.ptr(b->data); fp.ptr(dst->data); fp.ptr(add_ptr);
        fp.u32(n); fp.u32(k); fp.u64(a->nb[1]); fp.u64(dst->nb[0]);
        fp.u32(slc_fp16 ? 1u : 0u);
        fp.u32(a->type == GGML_TYPE_BF16 ? 1u : 0u);
        fp.u32(m); fp.u64(b->nb[1]); fp.u64(dst->nb[1]); fp.u32(add_sm);
        return launch_args_static(runtime, "k_mv_sk_fp16",
                                  (n + 3u) / 4u, (m + 7u) / 8u, 1, 128, 1, 1, fp);
    }
    return true;
}


bool dispatch_mul_mat_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool src0_readonly, bool dual_pack_b, const MmDstOpt* dst_opt) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    void* const dst_ptr = (dst_opt && dst_opt->data) ? dst_opt->data : node->data;
    const uint64_t dst_nb1 = (dst_opt && dst_opt->data) ? dst_opt->nb1 : node->nb[1];
    switch (node->op) {
        case GGML_OP_MUL_MAT: {
            const ggml_tensor* a = src0;
            const ggml_tensor* b = src1;
            if (op_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD && node->type == GGML_TYPE_F32) {
                const uint32_t n = static_cast<uint32_t>(b->ne[0]);
                const uint32_t ne11 = static_cast<uint32_t>(b->ne[1]);
                const uint32_t ne12 = static_cast<uint32_t>(b->ne[2]);
                const uint32_t ne13 = static_cast<uint32_t>(b->ne[3]);
                const uint64_t rows = static_cast<uint64_t>(ne11) * ne12 * ne13;
                if (n == 0 || rows == 0) return true;
                if (rows > 0xffffffffULL) return false;
                TboMathOpArgs m;
                m.p0 = node->data; m.p1 = b->data;
                m.u[0] = n; m.u[1] = ne11; m.u[2] = ne12; m.u[3] = ne13;
                m.u[4] = (b->type == GGML_TYPE_F16) ? 1u : 0u;
                m.s[0] = b->nb[1]; m.s[1] = b->nb[2]; m.s[2] = b->nb[3];
                m.s[3] = node->nb[1]; m.s[4] = node->nb[2]; m.s[5] = node->nb[3];
                m.opcode = (n <= 2048u) ? 14u : 15u;
                return launch_tbo_math_op(runtime, static_cast<uint32_t>(rows), 256, m);
            }
            const ggml_tensor* sa = node->src[2];
            const uint32_t n = static_cast<uint32_t>(a->ne[1]);
            const uint32_t m = static_cast<uint32_t>(b->ne[1]);
            const uint32_t k = static_cast<uint32_t>(a->ne[0]);
            const uint32_t btype = static_cast<uint32_t>(type_code(b->type));
            const uint32_t dtype = static_cast<uint32_t>(type_code(node->type));
            const uint32_t batch2 = static_cast<uint32_t>(b->ne[2]);
            const uint32_t batch3 = static_cast<uint32_t>(b->ne[3]);
            const uint32_t a_ne2 = static_cast<uint32_t>(a->ne[2]);
            const uint32_t a_ne3 = static_cast<uint32_t>(a->ne[3]);
            if (a_ne2 == 0 || a_ne3 == 0) return false;
            const ggml_tensor* sb = node->src[3];
            const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
            const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
            if (m == 1u && (!dst_opt || (dst_opt->data && !dst_opt->act_op && !dst_opt->conv_raw))) {
                ggml_tensor dst_redir;
                const ggml_tensor* dst_t = node;
                if (dst_opt) {
                    dst_redir = *node;
                    dst_redir.data = dst_opt->data;
                    dst_redir.nb[1] = dst_opt->nb1;
                    dst_t = &dst_redir;
                }
                static const bool v2_force_raw = (std::getenv("GGML_KFD_V2_FORCE_RAW") != nullptr);
                if (v2_force_raw && !sa && !sb && (!registry || !registry->has_soa_overlap(a)) &&
                    kfd_v2::bridge_try_dispatch_gemv(&runtime, a, b, dst_t)) {
                    return true;
                }
                bool fast_handled = false;
                const bool fast_ok = dispatch_fast_mv_mm(runtime, registry, node, dst_t, nullptr, src0_readonly, &fast_handled);
                if (fast_handled) return fast_ok;
            }
            // WAVE-13A small F32 MUL_MAT consolidated into k_mm_generic
            if (m >= 2u && m <= 32u && !dst_opt) {
                bool allow_m4_16 = false;
                bool skip_m4_tune = false;
                const bool m4_b_ok = (b->nb[0] == sizeof(float) && b->nb[1] > 0 && node->nb[0] == sizeof(float) &&
                                      ((b_addr | b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u);
                const uint64_t m4_a_al = a_addr | a->nb[1];
                const bool m4_type_ok =
                    (w14d_prec_ok(node) && w14d_type_ok(a->type, k, false, false)) ||
                    (a->type == GGML_TYPE_Q8_0 && (k & 31u) == 0u && (m4_a_al & 1u) == 0u &&
                     static_cast<uint64_t>(k >> 5) * 34ULL <= 0x7fffffffULL) ||
                    (a->type == GGML_TYPE_MXFP4 && (k & 31u) == 0u &&
                     static_cast<uint64_t>(k >> 5) * 17ULL <= 0x7fffffffULL) ||
                    ((a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) && (m4_a_al & 15u) == 0u);
                const bool tune_gemm_cand = registry && m >= 5u && m <= 16u && !sa && !sb &&
                                            batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                                            n < 65536u && b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                                            m4_b_ok && m4_type_ok &&
                                            (node->data != a->data) && (node->data != b->data);
                if (tune_gemm_cand) {
                    const KfdTuneKey gkey{TUNE_GEMM_PATH, static_cast<uint32_t>(a->type), m, n, k};
                    int gknob = 0;
                    const uintptr_t d0_w = reinterpret_cast<uintptr_t>(node->data);
                    const uintptr_t d1_w = d0_w + ggml_nbytes(node);
                    const uintptr_t a1_w = a_addr + ggml_nbytes(a);
                    const uintptr_t b1_w = b_addr + ggml_nbytes(b);
                    const bool g_no_alias = !(d0_w < a1_w && a_addr < d1_w) && !(d0_w < b1_w && b_addr < d1_w);
                    if (kfd_autotune_whole() && g_no_alias) {
                        gknob = kfd_autotune_select(gkey, 0, 2);
                        if (gknob == 1) {
                            if (m <= 8u) skip_m4_tune = true;
                            else allow_m4_16 = true;
                        }
                    } else if (KfdAutotuneCache::instance().lookup(gkey, gknob)) {
                        if (gknob == 1) {
                            if (m <= 8u) skip_m4_tune = true;
                            else allow_m4_16 = true;
                        }
                    }
                }
                if (!skip_m4_tune) {
                    bool fast_handled = false;
                    const bool fast_ok = dispatch_fast_mv_mm(runtime, registry, node, node, nullptr, src0_readonly, &fast_handled, allow_m4_16);
                    if (fast_handled) return fast_ok;
                }
            }
            // Small-K, small-N F32/F16 x F32 GEMM (e.g. Hyper-Connections k=3, n=1..3, m=3072..1.5M)
            if (!sa && !sb &&
                (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16) && b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                a->nb[0] == ggml_type_size(a->type) && b->nb[0] == sizeof(float) && node->nb[0] == sizeof(float) &&
                k >= 1u && k <= 16u && n >= 1u && n <= 16u && m >= 64u &&
                (batch2 % a_ne2) == 0u && (batch3 % a_ne3) == 0u) {
                static_assert(kfd_abi::k_mm_smallk_f16_nargs == kfd_abi::k_mm_smallk_f32_nargs &&
                              kfd_abi::k_mm_smallk_f16_bytes == kfd_abi::k_mm_smallk_f32_bytes &&
                              kfd_abi::k_mm_smallk_f16_bytes == 224u);
                const uint64_t gy = static_cast<uint64_t>(batch2) * batch3;
                if (gy > 0u && gy <= 0xffffffffULL) {
                    ArgBuf skargs;
                    skargs.ptr(a->data); skargs.ptr(b->data); skargs.ptr(dst_ptr);
                    skargs.u32(n); skargs.u32(m); skargs.u32(k);
                    skargs.u32(batch2); skargs.u32(batch2 / a_ne2); skargs.u32(batch3 / a_ne3);
                    skargs.u64(a->nb[1]); skargs.u64(a->nb[2]); skargs.u64(a->nb[3]);
                    skargs.u64(b->nb[1]); skargs.u64(b->nb[2]); skargs.u64(b->nb[3]);
                    skargs.u64(dst_nb1); skargs.u64(node->nb[2]); skargs.u64(node->nb[3]);
                    skargs.ptr(nullptr); skargs.u64(0u); skargs.u64(0u); skargs.u64(0u);
                    skargs.ptr(nullptr); skargs.ptr(nullptr); skargs.u32(0u);
                    skargs.u64(0u); skargs.u64(0u); skargs.u64(0u);
                    skargs.u64(0u); skargs.u64(0u); skargs.u64(0u);
                    return launch_args_static(runtime,
                                              a->type == GGML_TYPE_F16 ? "k_mm_smallk_f16" : "k_mm_smallk_f32",
                                              grid_for(m, 256u), static_cast<uint32_t>(gy), 1, 256, 1, 1, skargs);
                }
            }
            const bool no_wmma = kfd_config().no_wmma;
            const enum ggml_prec prec_s0 = ggml_prec_get_src(node, 0);
            const enum ggml_prec prec_s1 = ggml_prec_get_src(node, 1);
            const bool allow_f16_wmma = (prec_s0 == GGML_PREC_UNDEFINED || prec_s0 >= GGML_PREC_F16) &&
                                        (prec_s1 == GGML_PREC_UNDEFINED || prec_s1 >= GGML_PREC_F16);
            const bool wmma_sa_ok = (!sa || sa->type == GGML_TYPE_F32);
            const bool b_is_fp = (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16);
            const size_t b_esz = ggml_type_size(b->type);
            const bool wmma_layout = !no_wmma && registry && allow_f16_wmma && wmma_sa_ok && !sb &&
                                     b_is_fp && node->type == GGML_TYPE_F32 &&
                                     b->nb[0] == b_esz && b->nb[1] > 0 &&
                                     node->nb[0] == sizeof(float) &&
                                     m >= 2u && n > 0 && k > 0 &&
                                     (b->type != GGML_TYPE_F32 || ((b_addr & 15u) == 0 && (b->nb[1] & 15u) == 0 &&
                                                                   (b->nb[2] & 15u) == 0 && (b->nb[3] & 15u) == 0)) &&
                                     (static_cast<uint64_t>(batch2) * batch3) <= 0xffffffffULL;
            if (wmma_layout) {
                const char* wsfx = nullptr;
                bool wok = false;
                const uint64_t a_al = a_addr | a->nb[1] | a->nb[2] | a->nb[3];
                switch (a->type) {
                    case GGML_TYPE_F16:    wsfx = "f16";    wok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_BF16:   wsfx = "bf16";   wok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_F32:    wsfx = "f32";    wok = m >= 8u && (a_al & 15u) == 0 && op_i32(node, 0) != GGML_PREC_F32; break;
                    case GGML_TYPE_Q8_0:   wsfx = "q8_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q4_0:   wsfx = "q4_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q4_1:   wsfx = "q4_1";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_0:   wsfx = "q5_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_1:   wsfx = "q5_1";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_IQ4_NL: wsfx = "iq4_nl"; wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_MXFP4:  wsfx = "mxfp4";  wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q2_K:   wsfx = "q2_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q3_K:   wsfx = "q3_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q4_K:   wsfx = "q4_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_K:   wsfx = "q5_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q6_K:   wsfx = "q6_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_IQ4_XS: wsfx = "iq4_xs"; wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_NVFP4:  wsfx = "nvfp4";  wok = (k & 63u) == 0; break;
                    case GGML_TYPE_F8_E4M3:wsfx = "f8_e4m3";wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q1_0:   wsfx = "q1_0";   wok = (k & 127u) == 0; break;
                    case GGML_TYPE_Q2_0:   wsfx = "q2_0";   wok = (k & 63u) == 0; break;
                    case GGML_TYPE_TQ1_0:  wsfx = "tq1_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_TQ2_0:  wsfx = "tq2_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_PTQ1_0: wsfx = "ptq1_0"; wok = (k & 127u) == 0; break;
                    case GGML_TYPE_IQ2_XXS:wsfx = "iq2_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_XS: wsfx = "iq2_xs"; wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_S:  wsfx = "iq2_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_XXS:wsfx = "iq3_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_S:  wsfx = "iq3_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_S:  wsfx = "iq1_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_M:  wsfx = "iq1_m";  wok = (k & 255u) == 0; break;
                    default: break;
                }
                if (wsfx && wok) {
                    const uint32_t bz = batch2 * batch3;
                    const char* cfg = "64";
                    uint32_t bx = 128u;
                    uint32_t nt = (m + 63u) / 64u;
                    uint32_t mt = (n + 63u) / 64u;
                    const bool has_128x256 = true;
                    static const bool no_256 = std::getenv("GGML_KFD_NO_256") != nullptr;
                    const uint32_t nt256 = (m + 255u) / 256u;
                    const uint32_t mt128 = (n + 127u) / 128u;
                    const uint64_t wgs_256 = static_cast<uint64_t>(nt256) * mt128 * bz;
                    const bool pow2_fp_alias = (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) &&
                                               ((a->nb[1] & 2047u) == 0u);
                    if (has_128x256 && !no_256 && m >= 256u && n >= 128u && k >= 128u &&
                        (wgs_256 >= 20u || (wgs_256 >= 16u && k >= 1024u))) {
                        const bool a_has_soa = registry && registry->has_soa_overlap(a);
                        const bool can_tune_wtile = (batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                                                     !sa && !sb && !a_has_soa && node->data != a->data && node->data != b->data &&
                                                     !(dst_opt && (dst_opt->act_op || (dst_opt->conv_coef && dst_opt->conv_raw))));
                        int wknob = 0;
                        bool have_wknob = false;
                        const KfdTuneKey wkey{TUNE_WMMA_TILE, static_cast<uint32_t>(a->type), m, n, k};
                        if (can_tune_wtile) {
                            if (kfd_autotune_whole() && wgs_256 < 64u && registry) {
                                wknob = kfd_autotune_select(wkey, 0, 2);
                                have_wknob = true;
                            } else {
                                have_wknob = KfdAutotuneCache::instance().lookup(wkey, wknob);
                            }
                        }
                        const bool no_dc_tail_t = kfd_config().no_dc_tail;
                        const bool no_regw_q8_t = kfd_config().no_regw_q8;
                        const bool no_q8_dc_t = kfd_config().no_q8_dc;
                        const bool prefer_dc_tail = !no_dc_tail_t && !no_regw_q8_t && !no_q8_dc_t &&
                            a->type == GGML_TYPE_Q8_0 && n >= 256u && (n & 255u) != 0u && (n & 255u) <= 32u &&
                            m >= 2048u && k >= 1024u && (k & 63u) == 0u && can_tune_wtile &&
                            a->nb[1] == static_cast<uint64_t>(k >> 5) * 34ULL;
                        if (!have_wknob || wknob == 0 || a_has_soa || prefer_dc_tail) {
                            cfg = "128x256"; bx = 256u; nt = nt256; mt = mt128;
                        }
                    }
                    const uint64_t gx = static_cast<uint64_t>(nt) * mt;
                    if (gx > 0 && gx <= 0xffffffffULL) {
                        const void* a_ptr = a->data;
                        uint64_t a_nb1_eff = a->nb[1], a_nb2_eff = a->nb[2], a_nb3_eff = a->nb[3];
                        const char* wsfx_eff = wsfx;
                        int used_pack_a_slot = -1;
                        const void* b_ptr = b->data;
                        int used_pack_slot = -1;
                        uint64_t b_nb1_eff = b->nb[1], b_nb2_eff = b->nb[2], b_nb3_eff = b->nb[3];
                        bool need_pack_barrier = false;
                        if (cfg[0] != 's') {
                            const PackBLayout pb_lay = kfd_compute_pack_b_layout(m, k, batch2, batch3);
                            const uint32_t k_pad = pb_lay.k_pad;
                            const uint64_t d_nb1 = pb_lay.d_nb1;
                            const uint64_t d_nb2 = pb_lay.d_nb2;
                            const uint64_t d_nb3 = pb_lay.d_nb3;
                            const uint64_t pbytes = pb_lay.pbytes;
                            const bool need_bf16 = (a->type == GGML_TYPE_BF16);
                            auto pick_pack_victim = [&](int exclude_slot) {
                                return kfd_pick_pack_victim(registry, exclude_slot);
                            };
                            const bool b_batch_contig =
                                (batch2 == 1u || b->nb[2] == b->nb[1] * m) &&
                                (batch3 == 1u || b->nb[3] == b->nb[2] * batch2);
                            const uint64_t b_tot_rows = static_cast<uint64_t>(m) * batch2 * batch3;
                            const int b_src_type = static_cast<int>(b->type);
                            auto match_pack_b_slot = [&](bool target_bf16) -> int {
                                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                                    const auto& pc = registry->pack_slots[s].cache;
                                    if (!pc.valid || pc.is_bf16 != target_bf16 ||
                                        pc.src_ptr != b->data ||
                                        pc.src_type != b_src_type || pc.k != k || pc.k_pad != k_pad) continue;
                                    if (pc.m == m && pc.batch2 == batch2 && pc.batch3 == batch3 &&
                                        (m == 1u || pc.s_nb1 == b->nb[1]) &&
                                        (batch2 == 1u || pc.s_nb2 == b->nb[2]) &&
                                        (batch3 == 1u || pc.s_nb3 == b->nb[3])) {
                                        return s;
                                    }
                                    if (b_batch_contig && pc.batch_contig &&
                                        static_cast<uint64_t>(pc.m) * pc.batch2 * pc.batch3 == b_tot_rows &&
                                        (b_tot_rows == 1u || pc.s_nb1 == b->nb[1])) {
                                        return s;
                                    }
                                }
                                return -1;
                            };
                            const int hit_slot = match_pack_b_slot(need_bf16);
                            if (hit_slot >= 0) {
                                auto& sl = registry->pack_slots[hit_slot];
                                sl.cache.lru = ++registry->pack_lru_clock;
                                if (sl.pin_uses > 0u) --sl.pin_uses;
                                b_ptr = sl.cache.dst_ptr;
                                b_nb1_eff = sl.cache.d_nb1;
                                b_nb2_eff = sl.cache.d_nb1 * m;
                                b_nb3_eff = b_nb2_eff * batch2;
                                used_pack_slot = hit_slot;
                            } else {
                                const int victim = pick_pack_victim(-1);
                                const uint64_t pack_b_cap = (512ULL << 20);
                                void* b_pad = (victim >= 0 && pbytes <= pack_b_cap) ? registry->ensure_pack_slot(victim, static_cast<size_t>(pbytes)) : nullptr;
                                if (!b_pad) {
                                    cfg = nullptr;
                                } else {
                                    const uint32_t cpr_b = (k_pad + 255u) >> 8;
                                    const uint64_t tw_b = static_cast<uint64_t>(m) * cpr_b;
                                    const bool b_al16 = ((reinterpret_cast<uintptr_t>(b->data) |
                                                          (m > 1u ? b->nb[1] : 0ULL) |
                                                          (batch2 > 1u ? b->nb[2] : 0ULL) |
                                                          (batch3 > 1u ? b->nb[3] : 0ULL)) & 15u) == 0ULL;
                                    const bool use_w12_b = b_al16 && tw_b > 0 && tw_b <= 0xffffffffULL;
                                    const bool want_dual = use_w12_b && dual_pack_b && b->type == GGML_TYPE_F32 &&
                                                           pbytes <= (32ULL << 20) && match_pack_b_slot(!need_bf16) < 0;
                                    int victim2 = -1;
                                    void* b_pad2 = nullptr;
                                    if (want_dual) {
                                        victim2 = pick_pack_victim(victim);
                                        b_pad2 = (victim2 >= 0) ? registry->ensure_pack_slot(victim2, static_cast<size_t>(pbytes)) : nullptr;
                                        if (!b_pad2) victim2 = -1;
                                    }
                                    if (registry->pack_slots[victim].in_use ||
                                        (victim2 >= 0 && registry->pack_slots[victim2].in_use)) {
                                        if (!runtime.barrier_flush_only()) return false;
                                        registry->clear_in_use();
                                    }
                                    if (victim2 >= 0) {
                                        if (!launch_w12_pack_b_pad(runtime, b->data, b->type, b_pad, need_bf16,
                                                                   m, k, k_pad, batch2, batch3,
                                                                   b->nb[1], b->nb[2], b->nb[3],
                                                                   d_nb1, d_nb2, d_nb3, pbytes)) return false;
                                        if (!launch_w12_pack_b_pad(runtime, b->data, b->type, b_pad2, !need_bf16,
                                                                   m, k, k_pad, batch2, batch3,
                                                                   b->nb[1], b->nb[2], b->nb[3],
                                                                   d_nb1, d_nb2, d_nb3, pbytes)) return false;
                                        const uintptr_t slo = reinterpret_cast<uintptr_t>(b->data);
                                        registry->pack_slots[victim2].cache = {
                                            true, !need_bf16, b->data, slo, slo + ggml_nbytes(b), m, k, k_pad, batch2, batch3,
                                            b->nb[1], b->nb[2], b->nb[3], d_nb1, d_nb2, d_nb3, b_pad2,
                                            ++registry->pack_lru_clock, b_src_type, b_batch_contig};
                                    } else if (use_w12_b) {
                                        if (!launch_w12_pack_b_pad(runtime, b->data, b->type, b_pad, need_bf16,
                                                                   m, k, k_pad, batch2, batch3,
                                                                   b->nb[1], b->nb[2], b->nb[3],
                                                                   d_nb1, d_nb2, d_nb3, pbytes)) return false;
                                    } else {
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(b_pad);
                                        pargs.u32(static_cast<uint32_t>(type_code(b->type)));
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        pargs.u32((need_bf16 ? 4u : 0u) | 8u);
                                        if (!launch_args(runtime, "k_pack_b_pad",
                                                         grid_for(k_pad / 8u, 32), grid_for(m, 8), bz, 256, 1, 1, pargs)) return false;
                                    }
                                    need_pack_barrier = true;
                                    const uintptr_t slo = reinterpret_cast<uintptr_t>(b->data);
                                    registry->pack_slots[victim].cache = {
                                        true, need_bf16, b->data, slo, slo + ggml_nbytes(b), m, k, k_pad, batch2, batch3,
                                        b->nb[1], b->nb[2], b->nb[3], d_nb1, d_nb2, d_nb3, b_pad,
                                        ++registry->pack_lru_clock, b_src_type, b_batch_contig};
                                    b_ptr = b_pad;
                                    b_nb1_eff = d_nb1; b_nb2_eff = d_nb2; b_nb3_eff = d_nb3;
                                    used_pack_slot = victim;
                                }
                            }
                            const bool has_ded_256 =
                                a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16 ||
                                a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 ||
                                a->type == GGML_TYPE_Q4_1 || a->type == GGML_TYPE_Q5_0 ||
                                a->type == GGML_TYPE_Q5_1 || a->type == GGML_TYPE_MXFP4 ||
                                a->type == GGML_TYPE_Q3_K || a->type == GGML_TYPE_Q4_K ||
                                a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
                                a->type == GGML_TYPE_IQ4_NL || a->type == GGML_TYPE_IQ4_XS ||
                                a->type == GGML_TYPE_TQ1_0 || a->type == GGML_TYPE_TQ2_0 ||
                                a->type == GGML_TYPE_IQ3_S ||
                                a->type == GGML_TYPE_Q2_K || a->type == GGML_TYPE_Q2_0 ||
                                a->type == GGML_TYPE_Q1_0 || a->type == GGML_TYPE_IQ3_XXS ||
                                a->type == GGML_TYPE_IQ2_XXS || a->type == GGML_TYPE_IQ2_XS ||
                                a->type == GGML_TYPE_IQ2_S || a->type == GGML_TYPE_IQ1_S ||
                                a->type == GGML_TYPE_PTQ1_0 || a->type == GGML_TYPE_IQ1_M ||
                                a->type == GGML_TYPE_F8_E4M3 || a->type == GGML_TYPE_NVFP4;
                            const bool is_pack_a_q = (!has_ded_256 && a->type != GGML_TYPE_F32) ||
                                a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
                                a->type == GGML_TYPE_Q5_0 || a->type == GGML_TYPE_Q3_K ||
                                a->type == GGML_TYPE_IQ4_NL || a->type == GGML_TYPE_IQ4_XS ||
                                a->type == GGML_TYPE_TQ1_0 ||
                                a->type == GGML_TYPE_Q2_K || a->type == GGML_TYPE_Q2_0 ||
                                a->type == GGML_TYPE_Q1_0 || a->type == GGML_TYPE_IQ3_XXS ||
                                a->type == GGML_TYPE_IQ2_XXS || a->type == GGML_TYPE_IQ2_XS ||
                                a->type == GGML_TYPE_IQ2_S || a->type == GGML_TYPE_IQ1_S ||
                                a->type == GGML_TYPE_PTQ1_0 || a->type == GGML_TYPE_IQ1_M ||
                                a->type == GGML_TYPE_F8_E4M3 || a->type == GGML_TYPE_NVFP4;
                            const bool can_dbA64 = pow2_fp_alias && (k & 63u) == 0u && k >= 128u && !(n >= 4096u && k >= 4096u && m >= 4096u);
                            const bool a_is_soa_cand = registry && (a_ptr == a->data) && (a->ne[2] == 1 && a->ne[3] == 1) &&
                                                       registry->find_soa_exact(a, n, k);
                            static thread_local int g_force_pack_a = -1;
                            const bool pack_a_tunable = cfg && (std::strcmp(cfg, "128x256") == 0) &&
                                                        batch2 == 1u && batch3 == 1u &&
                                                        has_ded_256 && is_pack_a_q && !a_is_soa_cand;
                            bool pack_a_tuned_on = false;
                            if (pack_a_tunable) {
                                if (g_force_pack_a >= 0) {
                                    pack_a_tuned_on = (g_force_pack_a == 1);
                                } else {
                                    const KfdTuneKey pkey{TUNE_WMMA_PACK_A, static_cast<uint32_t>(a->type), m, n, k};
                                    int pknob = 0;
                                    if (kfd_autotune_whole() && m >= 128u && registry) {
                                        pack_a_tuned_on = (kfd_autotune_select(pkey, 0, 2) == 1);
                                    } else if (KfdAutotuneCache::instance().lookup(pkey, pknob)) {
                                        pack_a_tuned_on = (pknob == 1);
                                    }
                                }
                            }
                            const bool want_pack_a = cfg && (std::strcmp(cfg, "128x256") == 0) &&
                                                     batch2 == 1u && batch3 == 1u &&
                                                     (!has_ded_256 ||
                                                      (m >= 1024u && !a_is_soa_cand && pow2_fp_alias && !can_dbA64) ||
                                                      pack_a_tuned_on);
                            if (want_pack_a) {
                                const uint64_t a_pbytes = d_nb1 * n;
                                const uint64_t pack_a_cap = (128ULL << 20);
                                if (a_pbytes <= pack_a_cap) {
                                    const int a_src_type = static_cast<int>(a->type);
                                    int ahit = -1;
                                    if (g_force_pack_a != 1) {
                                        for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                                            if (s == used_pack_slot) continue;
                                            const auto& pc = registry->pack_slots[s].cache;
                                            if (pc.valid && pc.is_bf16 == need_bf16 && pc.src_type == a_src_type &&
                                                pc.src_ptr == a->data &&
                                                pc.m == n && pc.k == k && pc.k_pad == k_pad &&
                                                pc.batch2 == 1u && pc.batch3 == 1u &&
                                                (n == 1u || pc.s_nb1 == a->nb[1])) {
                                                ahit = s;
                                                break;
                                            }
                                        }
                                    }
                                    if (ahit >= 0) {
                                        auto& sl = registry->pack_slots[ahit];
                                        sl.cache.lru = ++registry->pack_lru_clock;
                                        a_ptr = sl.cache.dst_ptr;
                                        a_nb1_eff = sl.cache.d_nb1; a_nb2_eff = sl.cache.d_nb2; a_nb3_eff = sl.cache.d_nb3;
                                        wsfx_eff = need_bf16 ? "bf16" : "f16";
                                        used_pack_a_slot = ahit;
                                    } else {
                                        const int avic = pick_pack_victim(used_pack_slot);
                                        void* a_pad = (avic >= 0) ? registry->ensure_pack_slot(avic, static_cast<size_t>(a_pbytes)) : nullptr;
                                        if (a_pad) {
                                            if (registry->pack_slots[avic].in_use) {
                                                if (!runtime.barrier_flush_only()) return false;
                                                registry->clear_in_use();
                                            }
                                            bool pok = false;
                                            if (is_pack_a_q) {
                                                kfd_ensure_aos(registry, a, false);
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad);
                                                pargs.u64(a->nb[1]); pargs.u64(d_nb1);
                                                pargs.u32(static_cast<uint32_t>(kv_type_id(a->type)));
                                                pok = launch_args_static(runtime, "k_pack_a_generic_to_f16_pad",
                                                                         grid_for(k_pad / 8u, 32), grid_for(n, 8), 1, 256, 1, 1, pargs);
                                            } else {
                                                const bool a_dst_bf16 = (a->type != GGML_TYPE_F32) && need_bf16;
                                                const uint32_t cpr_a = (k_pad + 255u) >> 8;
                                                const uint64_t tw_a = static_cast<uint64_t>(n) * cpr_a;
                                                const bool a_al16 = ((reinterpret_cast<uintptr_t>(a->data) |
                                                                      (n > 1u ? a->nb[1] : 0ULL)) & 15u) == 0ULL;
                                                if (a_al16 && tw_a > 0 && tw_a <= 0xffffffffULL) {
                                                    pok = launch_w12_pack_b_pad(
                                                        runtime, a->data, a->type, a_pad, a_dst_bf16,
                                                        n, k, k_pad, 1u, 1u,
                                                        a->nb[1], a->nb[2], a->nb[3],
                                                        d_nb1, a_pbytes, a_pbytes, a_pbytes, 1u);
                                                } else {
                                                    ArgBuf pargs;
                                                    pargs.ptr(a->data); pargs.ptr(a_pad);
                                                    pargs.u32(static_cast<uint32_t>(type_code(a->type)));
                                                    pargs.u32(n); pargs.u32(k); pargs.u32(k_pad); pargs.u32(1u); pargs.u32(1u);
                                                    pargs.u64(a->nb[1]); pargs.u64(a->nb[2]); pargs.u64(a->nb[3]);
                                                    pargs.u64(d_nb1); pargs.u64(a_pbytes); pargs.u64(a_pbytes);
                                                    pargs.u32((a_dst_bf16 ? 4u : 0u) | 8u);
                                                    pok = launch_args(runtime, "k_pack_b_pad",
                                                                      grid_for(k_pad / 8u, 32), grid_for(n, 8), 1, 256, 1, 1, pargs);
                                                }
                                            }
                                            if (!pok) return false;
                                            need_pack_barrier = true;
                                            const uintptr_t slo = reinterpret_cast<uintptr_t>(a->data);
                                            registry->pack_slots[avic].cache = {
                                                true, need_bf16, a->data, slo, slo + ggml_nbytes(a), n, k, k_pad, 1u, 1u,
                                                a->nb[1], a->nb[2], a->nb[3], d_nb1, a_pbytes, a_pbytes, a_pad,
                                                ++registry->pack_lru_clock, a_src_type, true};
                                            a_ptr = a_pad;
                                            a_nb1_eff = d_nb1; a_nb2_eff = a_pbytes; a_nb3_eff = a_pbytes;
                                            wsfx_eff = need_bf16 ? "bf16" : "f16";
                                            used_pack_a_slot = avic;
                                        }
                                    }
                                }
                            }
                            if (need_pack_barrier) {
                                if (!runtime.barrier()) return false;
                                registry->clear_in_use();
                            }
                            if (cfg && (std::strcmp(cfg, "128x256") == 0) && a_ptr == a->data && !has_ded_256) {
                                cfg = "64"; bx = 128u;
                                nt = (m + 63u) / 64u;
                                mt = (n + 63u) / 64u;
                            }
                        }
                        const uint64_t gx_eff = static_cast<uint64_t>(nt) * mt;
                        if (cfg) {
                        const bool is_256 = (std::strcmp(cfg, "128x256") == 0);
                        const bool is_64  = (std::strcmp(cfg, "64") == 0);
                        const bool fold_sa_ok = (!sa || (sa->type == GGML_TYPE_F32 && ggml_nelements(sa) == 1));
                        const uint32_t w8b_r2 = batch2 / a_ne2;
                        const uint32_t w8b_r3 = batch3 / a_ne3;
                        const bool w8b_fp_align4 = ((reinterpret_cast<uintptr_t>(a_ptr) & 3u) == 0u && (a_nb1_eff & 3u) == 0u &&
                                                    (reinterpret_cast<uintptr_t>(b_ptr) & 3u) == 0u && (b_nb1_eff & 3u) == 0u);
                        const bool w8b_a_need_align4 = (std::strcmp(wsfx_eff, "bf16") == 0 || std::strcmp(wsfx_eff, "f16") == 0 || std::strcmp(wsfx_eff, "f32") == 0);
                        const bool w8b_align_ok = (!w8b_a_need_align4 || w8b_fp_align4) && ((reinterpret_cast<uintptr_t>(b_ptr) & 3u) == 0u && (b_nb1_eff & 3u) == 0u);
                        // Wave-8B Target 3A: Double-buffered 64x64 Split-K WMMA for starved small-grid large-K GEMMs!
                        if (is_64 && fold_sa_ok && w8b_align_ok && registry) {
                            const uint32_t sk = w8b_wmma_sk64_factor(a, n, m, k, bz);
                            if (sk > 1u) {
                                if (a_ptr == a->data && registry->has_soa_overlap(a)) {
                                    const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
                                    registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
                                }
                                const uint64_t plane = static_cast<uint64_t>(n) * m * bz;
                                void* scr = registry->ensure_scratch(static_cast<size_t>(plane * sk * sizeof(float)));
                                if (scr) {
                                    const uint32_t sk_at = (std::strcmp(wsfx_eff, "f32") == 0) ? 0u :
                                                           (std::strcmp(wsfx_eff, "f16") == 0 ? 1u : 2u);
                                    ArgBuf ska;
                                    ska.ptr(a_ptr); ska.ptr(b_ptr); ska.ptr(scr);
                                    ska.u32(n); ska.u32(m); ska.u32(k); ska.u32(nt); ska.u32(sk); ska.u32(bz);
                                    ska.u32(batch2); ska.u32(w8b_r2); ska.u32(w8b_r3);
                                    ska.u64(a_nb1_eff); ska.u64(a_nb2_eff); ska.u64(a_nb3_eff);
                                    ska.u64(b_nb1_eff); ska.u64(b_nb2_eff); ska.u64(b_nb3_eff);
                                    ska.u32(sk_at);
                                    if (!launch_args(runtime, "k_wmma_64_sk_any",
                                                     static_cast<uint32_t>(gx_eff), sk, bz, 128, 1, 1, ska)) return false;
                                    if (!runtime.barrier()) return false;
                                    ArgBuf ra;
                                    ra.ptr(scr); ra.ptr(dst_ptr); ra.ptr(sa ? sa->data : nullptr);
                                    ra.u32(n); ra.u32(m); ra.u32(bz); ra.u32(sk);
                                    ra.u64(node->nb[0]); ra.u64(dst_nb1); ra.u64(node->nb[2]); ra.u64(node->nb[3]);
                                    ra.u32(batch2);
                                    if (!launch_args(runtime, "k_splitk_reduce_f32", grid_for(plane, 256u), 1, 1, 256, 1, 1, ra)) return false;
                                    if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                                    if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                                    return true;
                                }
                            }
                        }
                        const bool is_fp16_eff = (std::strcmp(wsfx_eff, "f16") == 0 || std::strcmp(wsfx_eff, "bf16") == 0);
                        const uint32_t is_bf16_u = (std::strcmp(wsfx_eff, "bf16") == 0) ? 1u : 0u;
                        const bool use_dbA64 = is_256 && is_fp16_eff;
                        const bool mm_conv_256 = (dst_opt && dst_opt->conv_coef && dst_opt->conv_raw && !sa &&
                                                  n >= 128u && ((n & 127u) == 0u));
                        const bool mm_conv_fp16 = use_dbA64 && mm_conv_256;
                        const bool mm_conv_iq4 = is_256 && (a->type == GGML_TYPE_IQ4_XS) && mm_conv_256;
                        const bool mm_conv_kq = is_256 && mm_conv_256 &&
                            (a->type == GGML_TYPE_IQ4_XS || a->type == GGML_TYPE_Q4_K ||
                             a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
                             a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q4_1 ||
                             a->type == GGML_TYPE_Q5_0 || a->type == GGML_TYPE_Q5_1 ||
                             a->type == GGML_TYPE_Q3_K || a->type == GGML_TYPE_Q1_0 ||
                             a->type == GGML_TYPE_Q2_0 || a->type == GGML_TYPE_TQ1_0 ||
                             a->type == GGML_TYPE_PTQ1_0 || a->type == GGML_TYPE_IQ4_NL);
                        #define KFD_ASSERT_W256(sym) static_assert(kfd_abi::sym##_nargs == 21u && kfd_abi::sym##_bytes == 144u)
                        #define KFD_ASSERT_WCONV(sym) static_assert(kfd_abi::sym##_nargs == 29u && kfd_abi::sym##_bytes == 200u)
                        KFD_ASSERT_W256(k_wmma_128x256_f8_e4m3); KFD_ASSERT_W256(k_wmma_128x256_iq1_m);
                        KFD_ASSERT_W256(k_wmma_128x256_nvfp4);   KFD_ASSERT_W256(k_wmma_128x256_ptq1_0);
                        KFD_ASSERT_WCONV(k_wmma_128x256_iq4_nl_conv); KFD_ASSERT_WCONV(k_wmma_128x256_ptq1_0_conv);
                        KFD_ASSERT_WCONV(k_wmma_128x256_q1_0_conv);   KFD_ASSERT_WCONV(k_wmma_128x256_q2_0_conv);
                        KFD_ASSERT_WCONV(k_wmma_128x256_q3_k_conv);   KFD_ASSERT_WCONV(k_wmma_128x256_q4_0_conv);
                        KFD_ASSERT_WCONV(k_wmma_128x256_q4_1_conv);   KFD_ASSERT_WCONV(k_wmma_128x256_q5_0_conv);
                        KFD_ASSERT_WCONV(k_wmma_128x256_q5_1_conv);   KFD_ASSERT_WCONV(k_wmma_128x256_tq1_0_conv);
                        #undef KFD_ASSERT_W256
                        #undef KFD_ASSERT_WCONV
                        const bool is_dbA64_q_type =
                            a_ptr == a->data && (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_MXFP4);
                        const bool dbA64_q_elig = is_256 && !use_dbA64 && !mm_conv_256 &&
                            !(dst_opt && dst_opt->act_op) && is_dbA64_q_type &&
                            ((n & 127u) == 0u) && ((m & 255u) == 0u) && ((k & 63u) == 0u) && (k >= 128u) &&
                            ((((reinterpret_cast<uintptr_t>(b_ptr) | b_nb1_eff) & 15u) == 0ULL));
                        bool use_dbA64_q = false;
                        const bool use_64_fp16 = is_64 && is_fp16_eff;
                        const bool has_ded_64_eff = is_fp16_eff ||
                            a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_Q8_0 ||
                            a->type == GGML_TYPE_Q4_K;
                        const bool use_64_generic = is_64 && !has_ded_64_eff;
                        const bool fold_sa = is_256 && sa && sa->type == GGML_TYPE_F32 && ggml_nelements(sa) == 1;
                        const bool wmma256_soa_ok = is_256 && !use_dbA64 && !mm_conv_iq4 && (a_ptr == a->data) &&
                                                    a_ne2 == 1u && a_ne3 == 1u &&
                                                    KfdRegistry::soa_type_ok(a->type) &&
                                                    registry && registry->find_soa_exact(a, n, k);
                        if (!wmma256_soa_ok && registry && a_ptr == a->data && registry->has_soa_overlap(a)) {
                            const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
                            registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
                        }
                        const uint64_t a_nb1_arg = wmma256_soa_ok ? (a_nb1_eff | (1ULL << 63)) : a_nb1_eff;
                        if (is_256 && !(sa && !fold_sa) && !(dst_opt && (dst_opt->act_op || (dst_opt->conv_coef && dst_opt->conv_raw))) &&
                            ((use_dbA64 && !mm_conv_fp16) || dbA64_q_elig)) {
                            const int eff_type = is_fp16_eff ? (is_bf16_u ? int(GGML_TYPE_BF16) : int(GGML_TYPE_F16)) : int(a->type);
                            if (kfd_v2::bridge_try_dispatch_wmma_dba64(
                                    &runtime, registry ? &registry->autotune_ts_buf : nullptr,
                                    eff_type, is_bf16_u != 0u,
                                    a_ptr, b_ptr, dst_ptr,
                                    n, m, k, batch2, batch2 / a_ne2, batch3 / a_ne3, nt,
                                    a_nb1_arg, a_nb2_eff, a_nb3_eff,
                                    b_nb1_eff, b_nb2_eff, b_nb3_eff,
                                    node->nb[0], dst_nb1, node->nb[2], node->nb[3],
                                    fold_sa ? sa->data : nullptr,
                                    static_cast<uint32_t>(gx_eff), bz)) {
                                if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                                if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                                return true;
                            }
                        }
                        ArgBuf wargs;
                        wargs.ptr(a_ptr); wargs.ptr(b_ptr); wargs.ptr(dst_ptr);
                        wargs.u32(n); wargs.u32(m); wargs.u32(k);
                        wargs.u32(batch2); wargs.u32(batch2 / a_ne2); wargs.u32(batch3 / a_ne3); wargs.u32(nt);
                        wargs.u64(a_nb1_arg); wargs.u64(a_nb2_eff); wargs.u64(a_nb3_eff);
                        wargs.u64(b_nb1_eff); wargs.u64(b_nb2_eff); wargs.u64(b_nb3_eff);
                        wargs.u64(node->nb[0]); wargs.u64(dst_nb1); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                        if (is_256) wargs.ptr(fold_sa ? sa->data : nullptr);
                        if (use_dbA64 || use_64_fp16) wargs.u32(is_bf16_u);
                        else if (use_64_generic) wargs.u32(static_cast<uint32_t>(kv_type_id(a->type)));
                        const bool no_regw_q8 = kfd_config().no_regw_q8;
                        const bool regw_q8_elig = !no_regw_q8 && is_256 && !use_dbA64 &&
                            a_ptr == a->data && a->type == GGML_TYPE_Q8_0 &&
                            ((k & 63u) == 0u) && (k >= 128u) &&
                            ((((reinterpret_cast<uintptr_t>(b_ptr) | b_nb1_eff) & 15u) == 0ULL)) &&
                            (static_cast<uint64_t>(a_nb1_eff) * n <= 0xffffffffULL) &&
                            (static_cast<uint64_t>(b_nb1_eff) * m <= 0xffffffffULL) &&
                            ((static_cast<uint64_t>(k >> 6) * 1088ULL) * ((n + 15u) >> 4) <= 0xffffffffULL);
                        bool q8_dc_forced_tile = false;
                        if (regw_q8_elig) {
                            const uint64_t gx_rw = static_cast<uint64_t>((m + 127u) >> 7) * ((n + 255u) >> 8);
                            if (gx_rw > 0 && gx_rw <= 0xffffffffULL) {
                                const bool mm_conv = (dst_opt && dst_opt->conv_coef && dst_opt->conv_raw && !sa && ((n & 255u) == 0u));
                                const uint32_t mm_act_op = (!mm_conv && dst_opt && dst_opt->act_op && !sa) ? dst_opt->act_op : 0u;
                                const bool no_q8_dc = kfd_config().no_q8_dc;
                                bool force_skip_dc = no_q8_dc;
                                bool skip_regw_for_tune = false;
                                if (!no_q8_dc) {
                                    const KfdTuneKey qd_key{TUNE_Q8_DC, static_cast<uint32_t>(a->type), m, n, k};
                                    const int qd_nc = (!mm_conv && !mm_act_op && dbA64_q_elig) ? 4 : 2;
                                    const int qd_sel = kfd_autotune_select(qd_key, 0, qd_nc);
                                    if (qd_sel == 1) {
                                        force_skip_dc = true;
                                    } else if (qd_nc == 4 && (qd_sel == 2 || qd_sel == 3)) {
                                        skip_regw_for_tune = true;
                                        q8_dc_forced_tile = true;
                                        use_dbA64_q = (qd_sel == 3);
                                    }
                                }
                                if (!skip_regw_for_tune) {
                                bool launched_dc = false;
                                if (!force_skip_dc && src0_readonly && registry &&
                                    batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                                    a_nb1_eff == static_cast<uint64_t>(k >> 5) * 34ULL &&
                                    !registry->has_soa_overlap(a) &&
                                    static_cast<uint64_t>(n) * k <= 0xffffffffULL &&
                                    static_cast<uint64_t>(k >> 6) * n * 4ULL <= 0xffffffffULL) {
                                    auto dc = registry->find_q8_dc(a, n, k);
                                    if (!dc) {
                                        const uint64_t q_bytes = static_cast<uint64_t>(n) * k;
                                        const uint64_t dc_off = (q_bytes + 255ULL) & ~255ULL;
                                        const uint64_t dc_bytes = static_cast<uint64_t>(k >> 6) * n * 4ULL;
                                        const size_t alloc_sz = static_cast<size_t>((dc_off + dc_bytes + 4095ULL) & ~4095ULL);
                                        bool budget_ok = false;
                                        {
                                            std::lock_guard<std::mutex> lk(registry->q8_dc_mutex);
                                            budget_ok = (registry->q8_dc_total_bytes + alloc_sz <= (4096ULL << 20));
                                        }
                                        if (budget_ok) {
                                            KfdAllocation alloc = runtime.alloc(alloc_sz, false);
                                            if (alloc.va) {
                                                uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
                                                ArgBuf rp;
                                                rp.ptr(a->data); rp.ptr(dst_base); rp.ptr(dst_base + dc_off);
                                                rp.u32(n); rp.u32(k); rp.u64(a_nb1_eff);
                                                const bool rpok = launch_args_static(runtime, "k_repack_q8_0_dc",
                                                    ((k >> 6) + 1u) >> 1, (n + 31u) >> 5, 1, 256, 1, 1, rp) && runtime.barrier();
                                                if (rpok) {
                                                    KfdRegistry::Q8DcEntry e;
                                                    e.src_ptr = a->data;
                                                    e.src_lo = reinterpret_cast<uintptr_t>(a->data);
                                                    e.src_hi = e.src_lo + static_cast<size_t>(n) * a_nb1_eff;
                                                    e.n = n; e.k = k; e.nb1 = a_nb1_eff;
                                                    e.alloc = alloc; e.ptr = dst_base; e.dc_off = dc_off; e.alloc_bytes = alloc_sz;
                                                    {
                                                        std::lock_guard<std::mutex> lk(registry->q8_dc_mutex);
                                                        registry->q8_dc_entries.push_back(e);
                                                        registry->layout_reg.register_entry(KfdSidecarKind::Q8Dc, e.src_ptr, e.src_lo, e.src_hi, e.alloc, e.alloc_bytes);
                                                        registry->q8_dc_total_bytes += alloc_sz;
                                                        registry->rebuild_q8_dc_index_locked();
                                                    }
                                                    dc = e;
                                                } else {
                                                    runtime.release(alloc);
                                                }
                                            }
                                        }
                                    }
                                    if (dc) {
                                        const bool no_dc_tail = kfd_config().no_dc_tail;
                                        const uint32_t dc_rem = n & 255u;
                                        const bool use_dc_tail = !no_dc_tail && n >= 256u && dc_rem != 0u && dc_rem <= 32u &&
                                            !mm_conv && !mm_act_op && batch2 == 1u && batch3 == 1u && a_ne2 == 1u && a_ne3 == 1u;
                                        const uint32_t dc_n_arg = use_dc_tail ? (n & ~255u) : n;
                                        const uint64_t gx_dc = use_dc_tail
                                            ? static_cast<uint64_t>((m + 127u) >> 7) * (dc_n_arg >> 8)
                                            : gx_rw;
                                        uint8_t* dp = static_cast<uint8_t*>(dc->ptr);
                                        ArgBuf dcargs;
                                        dcargs.ptr(dp); dcargs.ptr(b_ptr); dcargs.ptr(dst_ptr);
                                        dcargs.u32(dc_n_arg); dcargs.u32(m); dcargs.u32(k);
                                        dcargs.u32(batch2); dcargs.u32(batch2 / a_ne2); dcargs.u32(batch3 / a_ne3); dcargs.u32(nt);
                                        dcargs.u64(a_nb1_arg); dcargs.u64(a_nb2_eff); dcargs.u64(a_nb3_eff);
                                        dcargs.u64(b_nb1_eff); dcargs.u64(b_nb2_eff); dcargs.u64(b_nb3_eff);
                                        dcargs.u64(node->nb[0]); dcargs.u64(dst_nb1); dcargs.u64(node->nb[2]); dcargs.u64(node->nb[3]);
                                        dcargs.ptr(fold_sa ? sa->data : nullptr);
                                        dcargs.ptr(dp + dc->dc_off);
                                        const char* dc_kn = "k_wmma_regw_q8_0_dc";
                                        if (mm_conv) {
                                            dcargs.ptr(dst_opt->conv_coef);
                                            dcargs.ptr(dst_opt->conv_raw);
                                            dcargs.u64(dst_opt->conv_coef_nb1);
                                            dcargs.u64(dst_opt->conv_raw_nb1);
                                            dcargs.u32(dst_opt->conv_c_off);
                                            dcargs.u32(dst_opt->conv_nr);
                                            dcargs.ptr(dst_opt->conv_orig_dst);
                                            dcargs.u64(dst_opt->conv_orig_nb1);
                                            dc_kn = "k_wmma_regw_q8_0_dc_conv";
                                        } else if (mm_act_op) {
                                            dcargs.u32(mm_act_op);
                                            dc_kn = "k_wmma_regw_q8_0_dc_act";
                                        } else {
                                            dcargs.u32(use_dc_tail ? n : 0u);
                                        }
                                        if (!launch_args(runtime, dc_kn, static_cast<uint32_t>(gx_dc), 1, bz, 256, 1, 1, dcargs)) return false;
                                        if (use_dc_tail) {
                                            ArgBuf targs;
                                            targs.ptr(dp); targs.ptr(dp + dc->dc_off); targs.ptr(b_ptr); targs.ptr(dst_ptr);
                                            targs.u32(dc_n_arg); targs.u32(dc_rem); targs.u32(n); targs.u32(m); targs.u32(k);
                                            targs.u64(b_nb1_eff); targs.u64(node->nb[0]); targs.u64(dst_nb1);
                                            targs.ptr(fold_sa ? sa->data : nullptr);
                                            if (!launch_args(runtime, "k_mm_q8_dc_tail",
                                                             (m + 31u) / 32u, (dc_rem + 3u) / 4u, 1, 256, 1, 1, targs)) return false;
                                        }
                                        launched_dc = true;
                                    }
                                }
                                if (!launched_dc) {
                                    const char* rw_kn = "k_wmma_regw_q8_0";
                                    if (mm_conv) {
                                        wargs.ptr(dst_opt->conv_coef);
                                        wargs.ptr(dst_opt->conv_raw);
                                        wargs.u64(dst_opt->conv_coef_nb1);
                                        wargs.u64(dst_opt->conv_raw_nb1);
                                        wargs.u32(dst_opt->conv_c_off);
                                        wargs.u32(dst_opt->conv_nr);
                                        wargs.ptr(dst_opt->conv_orig_dst);
                                        wargs.u64(dst_opt->conv_orig_nb1);
                                        rw_kn = "k_wmma_regw_q8_0_conv";
                                    } else if (mm_act_op) {
                                        wargs.u32(mm_act_op);
                                        rw_kn = "k_wmma_regw_q8_0_act";
                                    }
                                    if (!launch_args(runtime, rw_kn, static_cast<uint32_t>(gx_rw), 1, bz, 256, 1, 1, wargs)) return false;
                                }
                                if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                                if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                                if (sa && !fold_sa) {
                                    if (!runtime.barrier()) return false;
                                    const uint64_t c_tot = static_cast<uint64_t>(n) * m * batch2 * batch3;
                                    ArgBuf sargs;
                                    sargs.ptr(dst_ptr); sargs.ptr(sa->data); sargs.ptr(dst_ptr);
                                    sargs.u32(0u); sargs.u32(0u); sargs.u32(0u); sargs.u32(2u);
                                    sargs.u32(n); sargs.u32(m); sargs.u32(batch2); sargs.u32(batch3);
                                    sargs.u32(static_cast<uint32_t>(sa->ne[0])); sargs.u32(static_cast<uint32_t>(sa->ne[1]));
                                    sargs.u32(static_cast<uint32_t>(sa->ne[2])); sargs.u32(static_cast<uint32_t>(sa->ne[3]));
                                    sargs.u64(node->nb[0]); sargs.u64(dst_nb1); sargs.u64(node->nb[2]); sargs.u64(node->nb[3]);
                                    sargs.u64(sa->nb[0]); sargs.u64(sa->nb[1]); sargs.u64(sa->nb[2]); sargs.u64(sa->nb[3]);
                                    sargs.u64(node->nb[0]); sargs.u64(dst_nb1); sargs.u64(node->nb[2]); sargs.u64(node->nb[3]);
                                    sargs.f32(0.0f); sargs.u32(0u);
                                    return launch_args(runtime, "k_binary_generic", grid_for(c_tot, 256), 1, 1, 256, 1, 1, sargs);
                                }
                                return true;
                                }
                            }
                        }
                        if (dbA64_q_elig && !q8_dc_forced_tile) {
                            const KfdTuneKey dkey{TUNE_WMMA_DBA64, static_cast<uint32_t>(a->type), m, n, k};
                            const int def_dba64 = (m >= 2048u && k >= 2560u && a->type == GGML_TYPE_Q8_0) ? 1 : 0;
                            int dknob = def_dba64;
                            if (kfd_autotune_whole() && registry) {
                                use_dbA64_q = (kfd_autotune_select(dkey, def_dba64, 2) == 1);
                            } else if (KfdAutotuneCache::instance().lookup(dkey, dknob)) {
                                use_dbA64_q = (dknob == 1);
                            } else {
                                use_dbA64_q = (def_dba64 == 1);
                            }
                        }
                        char wname[48];
                        if (use_dbA64) {
                            if (mm_conv_fp16) {
                                wargs.ptr(dst_opt->conv_coef);
                                wargs.ptr(dst_opt->conv_raw);
                                wargs.u64(dst_opt->conv_coef_nb1);
                                wargs.u64(dst_opt->conv_raw_nb1);
                                wargs.u32(dst_opt->conv_c_off);
                                wargs.u32(dst_opt->conv_nr);
                                wargs.ptr(dst_opt->conv_orig_dst);
                                wargs.u64(dst_opt->conv_orig_nb1);
                                static const bool no_dba64_conv_mallb = (std::getenv("GGML_KFD_NO_DBA64_CONV_MALLB") != nullptr);
                                const KfdTuneKey mkey{TUNE_DBA64_FP16_MALL, is_bf16_u, m, n, k};
                                int mknob = 0;
                                if (kfd_autotune_whole()) {
                                    mknob = kfd_autotune_select(mkey, 0, no_dba64_conv_mallb ? 1 : 2);
                                } else {
                                    (void)KfdAutotuneCache::instance().lookup(mkey, mknob);
                                }
                                const bool use_mallb_c = !no_dba64_conv_mallb && (mknob != 0);
                                std::snprintf(wname, sizeof(wname), "%s",
                                              use_mallb_c ? "k_wmma_128x256_dbA64_fp16_mallb_conv"
                                                          : "k_wmma_128x256_dbA64_fp16_conv");
                            } else {
                                const KfdTuneKey mkey{TUNE_DBA64_FP16_MALL, is_bf16_u, m, n, k};
                                int mknob = 0;
                                if (kfd_autotune_whole() && registry) {
                                    mknob = kfd_autotune_select(mkey, 0, 2);
                                } else {
                                    (void)KfdAutotuneCache::instance().lookup(mkey, mknob);
                                }
                                std::snprintf(wname, sizeof(wname), "%s",
                                              mknob == 1 ? "k_wmma_128x256_dbA64_fp16_mallb" : "k_wmma_128x256_dbA64_fp16");
                            }
                        } else if (use_dbA64_q) {
                            std::snprintf(wname, sizeof(wname), "k_wmma_128x256_dbA64_%s", wsfx_eff);
                        } else if (mm_conv_kq) {
                            wargs.ptr(dst_opt->conv_coef);
                            wargs.ptr(dst_opt->conv_raw);
                            wargs.u64(dst_opt->conv_coef_nb1);
                            wargs.u64(dst_opt->conv_raw_nb1);
                            wargs.u32(dst_opt->conv_c_off);
                            wargs.u32(dst_opt->conv_nr);
                            wargs.ptr(dst_opt->conv_orig_dst);
                            wargs.u64(dst_opt->conv_orig_nb1);
                            std::snprintf(wname, sizeof(wname), "k_wmma_128x256_%s_conv", wsfx_eff);
                        } else if (use_64_fp16) {
                            std::snprintf(wname, sizeof(wname), "k_wmma_64_fp16");
                        } else if (use_64_generic) {
                            std::snprintf(wname, sizeof(wname), "k_wmma_64_generic");
                        } else {
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_%s", cfg, wsfx_eff);
                        }
                        const size_t expected_wargs = is_256
                            ? (use_dbA64 ? (mm_conv_fp16 ? kfd_abi::k_wmma_128x256_dbA64_fp16_conv_bytes
                                                         : kfd_abi::k_wmma_128x256_dbA64_fp16_bytes)
                                         : (mm_conv_kq ? kfd_abi::k_wmma_regw_q8_0_conv_bytes
                                                       : kfd_abi::k_wmma_128x256_dbA64_q8_0_bytes))
                            : ((use_64_fp16 || use_64_generic) ? kfd_abi::k_wmma_64_fp16_bytes
                                                               : kfd_abi::k_wmma_64_q8_0_bytes);
                        if (__builtin_expect(wargs.size != expected_wargs, 0)) {
                            std::fprintf(stderr, "ggml-kfd: ArgBuf size mismatch for %s: got=%zu expected=%zu\n",
                                         wname, wargs.size, expected_wargs);
                            return false;
                        }
                        if (!launch_args(runtime, wname, static_cast<uint32_t>(gx_eff), 1, bz, bx, 1, 1, wargs)) return false;
                        if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                        if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                        if (sa && !fold_sa) {
                            if (!runtime.barrier()) return false;
                            const uint64_t c_tot = static_cast<uint64_t>(n) * m * batch2 * batch3;
                            ArgBuf sargs;
                            sargs.ptr(dst_ptr); sargs.ptr(sa->data); sargs.ptr(dst_ptr);
                            sargs.u32(0u); sargs.u32(0u); sargs.u32(0u); sargs.u32(2u);
                            sargs.u32(n); sargs.u32(m); sargs.u32(batch2); sargs.u32(batch3);
                            sargs.u32(static_cast<uint32_t>(sa->ne[0])); sargs.u32(static_cast<uint32_t>(sa->ne[1]));
                            sargs.u32(static_cast<uint32_t>(sa->ne[2])); sargs.u32(static_cast<uint32_t>(sa->ne[3]));
                            sargs.u64(node->nb[0]); sargs.u64(dst_nb1); sargs.u64(node->nb[2]); sargs.u64(node->nb[3]);
                            sargs.u64(sa->nb[0]); sargs.u64(sa->nb[1]); sargs.u64(sa->nb[2]); sargs.u64(sa->nb[3]);
                            sargs.u64(node->nb[0]); sargs.u64(dst_nb1); sargs.u64(node->nb[2]); sargs.u64(node->nb[3]);
                            sargs.f32(0.0f); sargs.u32(0u);
                            return launch_args(runtime, "k_binary_generic", grid_for(c_tot, 256), 1, 1, 256, 1, 1, sargs);
                        }
                        return true;
                        }
                    }
                }
            }
            if (registry && registry->has_soa_overlap(a)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(a->data);
                registry->restore_aos_range(alo, alo + ggml_nbytes(a), false);
            }
            const uint64_t n_tiles = (static_cast<uint64_t>(n) + 7u) / 8u;
            const uint64_t total_wgs = n_tiles * ((static_cast<uint64_t>(m) + 3u) / 4u) * batch2 * batch3;
            const int atype_id = kv_type_id(a->type);
            if (atype_id < 0) return false;
            ArgBuf args;
            args.ptr(a->data); args.ptr(b->data); args.ptr(dst_ptr);
            args.ptr(sa ? sa->data : nullptr);
            args.u32(n); args.u32(m); args.u32(k);
            args.u32(btype); args.u32(dtype);
            args.u32(batch2); args.u32(batch3); args.u32(a_ne2); args.u32(a_ne3);
            args.u32(b->type == GGML_TYPE_F32 ? 4u : 2u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[0]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[1]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[2]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[3]) : 1u);
            args.u64(a->nb[1]); args.u64(a->nb[2]); args.u64(a->nb[3]);
            args.u64(b->nb[1]); args.u64(b->nb[2]); args.u64(b->nb[3]);
            args.u64(node->nb[0]); args.u64(dst_nb1); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u64(sa ? sa->nb[0] : 0u); args.u64(sa ? sa->nb[1] : 0u);
            args.u64(sa ? sa->nb[2] : 0u); args.u64(sa ? sa->nb[3] : 0u);
            args.u32(static_cast<uint32_t>(atype_id));
            if (total_wgs == 0 || total_wgs > 0xffffffffULL) return total_wgs == 0;
            return launch_args_static(runtime, "k_mm_generic", static_cast<uint32_t>(total_wgs),
                                      1, 1, 256, 1, 1, args);
        }
        default: return false;
    }
}

} // namespace kfd_backend
