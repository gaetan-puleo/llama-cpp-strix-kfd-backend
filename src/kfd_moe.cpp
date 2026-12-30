#include "kfd_internal.h"
#include "kfd_kernel_abi.h"

namespace kfd_backend {

void* w9a_ensure_moe_tasks(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* ids) {
    if (!registry || !ids || !ids->data) return nullptr;
    const uint32_t n_slots  = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
    if (n_slots < 1u || n_slots > 16u || n_tokens < 2u || n_tokens > 16u) return nullptr;
    const uint32_t P = n_slots * n_tokens;
    if (P > 256u) return nullptr;
    auto& wc = registry->w9a_moe_cache;
    if (wc.valid && wc.ids_ptr == ids->data && wc.n_slots == n_slots && wc.n_tokens == n_tokens &&
        wc.ids_nb0 == ids->nb[0] && wc.ids_nb1 == ids->nb[1] && registry->moe_buf_bytes >= 8192u) {
        return wc.p_tasks;
    }
    void* buf = registry->ensure_moe_buf(8192u);
    if (!buf) return nullptr;
    if (registry->moe_buf_in_use) {
        if (!runtime.barrier_flush_only()) return nullptr;
        registry->clear_in_use();
    }
    registry->moe_cache.valid = false;
    ArgBuf ga;
    ga.ptr(ids->data); ga.ptr(buf);
    ga.u32(n_slots); ga.u32(n_tokens);
    ga.u64(ids->nb[0]); ga.u64(ids->nb[1]);
    if (!launch_args(runtime, "k_moe_group_m2_8", 1, 1, 1, 256, 1, 1, ga)) return nullptr;
    if (!runtime.barrier()) return nullptr;
    registry->clear_in_use();
    const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
    wc = {true, ids->data, ilo, ilo + ggml_nbytes(ids), n_slots, n_tokens, ids->nb[0], ids->nb[1], buf};
    return buf;
}

bool w12_launch_moe_group(
    KfdRuntime& runtime, const ggml_tensor* ids,
    uint8_t* p_meta, uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_desc,
    uint32_t n_experts, uint32_t n_slots, uint32_t n_tokens, uint32_t tile_bn) {
    ArgBuf gargs;
    gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_tokpos); gargs.ptr(p_desc);
    gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
    gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
    return launch_args(runtime, "k_moe_group_pairs_tokpos", 1, 1, 1, 256, 1, 1, gargs);
}

bool w12_launch_moe_pack_b(
    KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* b,
    uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_meta, uint8_t* p_bpad,
    uint32_t n_tokens, uint32_t n_slots, uint32_t k, uint32_t k_pad,
    uint64_t d_nb1, uint64_t bpad_sz, bool moe_bf16) {
    const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
    const uint32_t P_tot = n_slots * n_tokens;
    {
        const uint32_t cpr = (k_pad + 255u) >> 8;
        if (b_ne1_u == 1u && p_tokpos != nullptr) {
            const void* src_ptr = b->data;
            uint32_t src_btype = static_cast<uint32_t>(type_code(b->type));
            uint64_t src_nb2 = b->nb[2];
            bool src_from_cache = false;
            if (registry) {
                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                    auto& sl = registry->pack_slots[s];
                    const auto& pc = sl.cache;
                    const bool rows_match = (pc.batch2 == 1u && pc.batch3 == 1u && pc.m == n_tokens) ||
                                            (pc.batch_contig && static_cast<uint64_t>(pc.m) * pc.batch2 * pc.batch3 == n_tokens);
                    if (pc.valid && pc.is_bf16 == moe_bf16 && pc.src_type == static_cast<int>(b->type) &&
                        pc.src_ptr == b->data && pc.k == k && pc.k_pad == k_pad && rows_match &&
                        (n_tokens == 1u || pc.s_nb1 == b->nb[2])) {
                        sl.cache.lru = ++registry->pack_lru_clock;
                        src_ptr = pc.dst_ptr;
                        src_btype = moe_bf16 ? 2u : 1u;
                        src_nb2 = pc.d_nb1;
                        src_from_cache = true;
                        break;
                    }
                }
            }
            const bool al16 = src_from_cache ||
                (((reinterpret_cast<uintptr_t>(src_ptr) | (n_tokens > 1u ? src_nb2 : 0ULL)) & 15u) == 0ULL);
            const uint64_t tw = static_cast<uint64_t>(n_tokens) * cpr;
            if (al16 && tw > 0 && tw <= 0xffffffffULL) {
                const uint64_t src_bytes = static_cast<uint64_t>(n_tokens) * k * (src_btype == 0u ? 4ULL : 2ULL);
                uint32_t flags = (moe_bf16 ? 4u : 0u) | 16u;
                if (src_bytes > (24ULL << 20)) flags |= 1u;
                if (bpad_sz > (24ULL << 20))   flags |= 2u;
                ArgBuf sargs;
                sargs.ptr(src_ptr); sargs.ptr(p_tokpos); sargs.ptr(nullptr); sargs.ptr(p_bpad);
                sargs.u32(n_tokens); sargs.u32(n_slots); sargs.u32(k); sargs.u32(k_pad); sargs.u32(src_btype);
                sargs.u64(0u); sargs.u64(src_nb2); sargs.u64(d_nb1); sargs.u32(flags);
                return launch_args(runtime, "k_moe_pack_b_pad",
                                   grid_for(tw, 8u), 1, 1, 256, 1, 1, sargs);
            }
        }
        const bool al16 = ((reinterpret_cast<uintptr_t>(b->data) |
                            (b_ne1_u > 1u ? b->nb[1] : 0ULL) |
                            (n_tokens > 1u ? b->nb[2] : 0ULL)) & 15u) == 0ULL;
        const uint64_t tw = static_cast<uint64_t>(P_tot) * cpr;
        if (al16 && tw > 0 && tw <= 0xffffffffULL) {
            const uint32_t btype = static_cast<uint32_t>(type_code(b->type));
            const uint64_t src_bytes = static_cast<uint64_t>(n_tokens) * b_ne1_u * k * (btype == 0u ? 4ULL : 2ULL);
            uint32_t flags = moe_bf16 ? 4u : 0u;
            if (src_bytes > (24ULL << 20)) flags |= 1u;
            if (bpad_sz > (24ULL << 20))   flags |= 2u;
            ArgBuf bargs;
            bargs.ptr(b->data); bargs.ptr(p_pairs); bargs.ptr(p_meta); bargs.ptr(p_bpad);
            bargs.u32(b_ne1_u); bargs.u32(0u); bargs.u32(k); bargs.u32(k_pad); bargs.u32(btype);
            bargs.u64(b->nb[1]); bargs.u64(b->nb[2]); bargs.u64(d_nb1); bargs.u32(flags);
            return launch_args(runtime, "k_moe_pack_b_pad",
                               grid_for(tw, 8u), 1, 1, 256, 1, 1, bargs);
        }
    }
    ArgBuf bargs;
    bargs.ptr(b->data); bargs.ptr(p_pairs); bargs.ptr(p_meta); bargs.ptr(p_bpad);
    bargs.u32(b_ne1_u); bargs.u32(0u); bargs.u32(k); bargs.u32(k_pad);
    bargs.u32(static_cast<uint32_t>(type_code(b->type)));
    bargs.u64(b->nb[1]); bargs.u64(b->nb[2]); bargs.u64(d_nb1);
    bargs.u32((moe_bf16 ? 4u : 0u) | 8u);
    const uint32_t gy_pack = grid_for(P_tot, 8u);
    if (gy_pack > 65535u) return false;
    return launch_args(runtime, "k_moe_pack_b_pad",
                       grid_for(k_pad / 8u, 32), gy_pack, 1, 256, 1, 1, bargs);
}

// Universal All-Quants Standalone MUL_MAT_ID dispatcher
//   - Decode M=1: 4 rows/wave (k_moe_mv1_*)
//   - Small-Batch M=2..8: expert-dedup 4 rows/wave (k_moe_m4_dedup_*)
//   - Prefill M>=8: BK=32 24KB-LDS WMMA BN={16,64} (k_moe_wmma_{16,64}_std_*)
bool moe_dispatch_mul_mat_id(
    KfdRuntime& runtime, KfdRegistry* registry,
    const ggml_tensor* as, const ggml_tensor* b, const ggml_tensor* ids,
    const ggml_tensor* sa, const ggml_tensor* out,
    uint32_t sa_mode, bool moe_allow_wmma, bool* handled,
    uint32_t act_op, bool out_sorted_f16) {
    *handled = false;
    if (!as || !b || !ids || !out) return true;
    const uint32_t n         = static_cast<uint32_t>(as->ne[1]);
    const uint32_t k         = static_cast<uint32_t>(as->ne[0]);
    const uint32_t n_experts = static_cast<uint32_t>(as->ne[2]);
    const uint32_t n_slots   = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
    if (n == 0u || k == 0u || n_experts == 0u || n_slots == 0u || n_tokens == 0u) return true;
    if (out->type != GGML_TYPE_F32 || out->nb[0] != 4u) return true;
    if (sa && sa->type != GGML_TYPE_F32) return true;
    const uintptr_t out_lo = reinterpret_cast<uintptr_t>(out->data);
    const uintptr_t out_hi = out_lo + ggml_nbytes(out);
    auto overlaps_out = [&](const ggml_tensor* t) -> bool {
        if (!t || !t->data) return false;
        const uintptr_t t_lo = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t t_hi = t_lo + ggml_nbytes(t);
        return t_lo < out_hi && out_lo < t_hi;
    };
    if (overlaps_out(as) || overlaps_out(b) || overlaps_out(ids) || (sa && overlaps_out(sa))) return true;

    const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
    const bool f32_b_al16 = (b->type == GGML_TYPE_F32 && b->nb[0] == 4u && b_ne1_u > 0u &&
                             (reinterpret_cast<uintptr_t>(b->data) & 15u) == 0u &&
                             ((b->nb[1] | b->nb[2]) & 15u) == 0u);
    const uint64_t P_tot64 = static_cast<uint64_t>(n_slots) * n_tokens;
    const uint64_t avg_tok = (P_tot64 + n_experts - 1ULL) / n_experts;

    // 1. Decode M=1: unified k_moe_down_wsum_m1_* with probs=nullptr (direct per-slot store, bd_nb1=out->nb[1])
    auto moe_m14_soa_ok = [](ggml_type tp) -> bool {
        return moe_has_ded_dn_m1_wmma(tp) && KfdRegistry::soa_type_ok(tp);
    };
    if (!out_sorted_f16 && act_op == 0u && n_tokens == 1u && moe_std_m1_ok(as->type, k) && f32_b_al16 && n_slots <= 65535u) {
        const bool slc = kfd_use_nt_for(static_cast<size_t>(n) * as->nb[1] * n_slots, as->data);
        uint8_t as_cm_em = 0u;
        const bool as_cm64 = (as->type == GGML_TYPE_MXFP4) && ((k & 63u) == 0u) && registry &&
                             registry->find_cm64_exact(as, n, k, &as_cm_em) &&
                             (as_cm_em == 0u || as_cm_em == 2u || as_cm_em == 3u || as_cm_em == 4u || as_cm_em == 5u);
        const bool as_soa = !as_cm64 && moe_m14_soa_ok(as->type) && registry && registry->find_soa_exact(as, n, k);
        if (!as_cm64 && !as_soa && registry && registry->has_soa_overlap(as)) {
            const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
            registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
        }
        ArgBuf a;
        a.ptr(as->data); a.ptr(b->data); a.ptr(nullptr); a.ptr(out->data);
        a.ptr(ids->data); a.ptr(nullptr); a.ptr(sa ? sa->data : nullptr);
        a.u32(n); a.u32(k); a.u32(n_slots); a.u32(b_ne1_u); a.u32(sa_mode);
        a.u64(ids->nb[0]); a.u64(as->nb[1]); a.u64(as->nb[2]);
        a.u64(b->nb[1]); a.u64(out->nb[0]); a.u64(out->nb[1]);
        a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
        a.u32((slc ? 1u : 0u) | (as_cm64 ? (static_cast<uint32_t>(as_cm_em) << 1) : (as_soa ? 2u : 0u)));
        char kn[64];
        if (as_cm64) {
            std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_cm_mxfp4");
        } else if (moe_has_ded_dn_m1_wmma(as->type)) {
            std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
        } else {
            a.u32(static_cast<uint32_t>(kv_type_id(as->type)));
            std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_rare");
        }
        *handled = true;
        return launch_args(runtime, kn, grid_for(n, 8u), n_slots, 1, 64, 1, 1, a);
    }

    // 2. Small-Batch M=2..16 standalone (un-fused): deduplicated k_moe_down_wsum_m4_* (probs=nullptr + act_op) for core types,
    //    falling back to per-token k_moe_down_wsum_m1_* for M=2..8 rare types
    const bool m4_up_type_ok = (as->type == GGML_TYPE_MXFP4 || as->type == GGML_TYPE_Q4_K ||
                                as->type == GGML_TYPE_Q5_1  || as->type == GGML_TYPE_Q8_0);
    bool moe_up_use_m4 = (n_tokens >= 2u && n_tokens <= 8u && P_tot64 <= 128ULL && avg_tok <= 4u);
    if (!out_sorted_f16 && act_op <= 5u && m4_up_type_ok && moe_std_m4_ok(as->type, k) &&
        n_tokens >= 8u && n_tokens <= 16u && n_slots >= 1u && n_slots <= 16u && P_tot64 <= 256ULL) {
        const KfdTuneKey mkey{TUNE_MOE_PATH, static_cast<uint32_t>(as->type), n_tokens, n, k};
        if (kfd_autotune_select(mkey, 0, 2) == 1) {
            moe_up_use_m4 = !moe_up_use_m4;
        }
    }
    if (!out_sorted_f16 && act_op <= 5u && m4_up_type_ok && moe_std_m4_ok(as->type, k) &&
        moe_up_use_m4 && n_tokens >= 2u && n_tokens <= 16u && n_slots >= 1u && n_slots <= 16u &&
        P_tot64 <= 256ULL && f32_b_al16 && registry) {
        void* tbuf = w9a_ensure_moe_tasks(runtime, registry, ids);
        if (tbuf) {
            const bool slc = kfd_use_nt_for(static_cast<size_t>(n) * as->nb[1] * n_slots, as->data);
            uint8_t as_cm_em = 0u;
            const bool as_cm64 = (as->type == GGML_TYPE_MXFP4) && ((k & 63u) == 0u) &&
                                 ((out->nb[0] | out->nb[1] | out->nb[2]) & 3u) == 0u &&
                                 registry->find_cm64_exact(as, n, k, &as_cm_em) &&
                                 (as_cm_em == 0u || as_cm_em == 2u || as_cm_em == 3u || as_cm_em == 4u || as_cm_em == 5u);
            const bool as_soa = !as_cm64 && moe_m14_soa_ok(as->type) && registry->find_soa_exact(as, n, k);
            if (!as_cm64 && !as_soa && registry->has_soa_overlap(as)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
            }
            char kn[64];
            if (as_cm64) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m4_cm_mxfp4");
            else std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m4_%s", type_suffix(as->type));
            ArgBuf a;
            a.ptr(as->data); a.ptr(b->data); a.ptr(nullptr); a.ptr(out->data);
            a.ptr(tbuf); a.ptr(nullptr); a.ptr(sa ? sa->data : nullptr);
            a.u32(n); a.u32(n_tokens); a.u32(k); a.u32(b_ne1_u); a.u32(sa_mode);
            a.u64(as->nb[1]); a.u64(as->nb[2]);
            a.u64(b->nb[1]); a.u64(b->nb[2]);
            a.u64(out->nb[1]); a.u64(out->nb[2]);
            a.u64(out->nb[0]); a.u64(0u);
            a.u64(0u);
            a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
            a.u32((slc ? 1u : 0u) | (as_cm64 ? (static_cast<uint32_t>(as_cm_em) << 1) : (as_soa ? 2u : 0u)) | ((act_op & 7u) << 8u));
            *handled = true;
            const bool ok = launch_args(runtime, kn, grid_for(n, as_cm64 ? 8u : 4u), static_cast<uint32_t>(P_tot64), 1, 64, 1, 1, a);
            if (ok) registry->moe_buf_in_use = true;
            return ok;
        }
    }
    const bool prefer_wmma_m8 = (n_tokens == 8u && moe_allow_wmma && moe_std_m1_ok(as->type, k) &&
                                 n >= 16u && k >= 32u && n_experts <= 512u && avg_tok >= 8u);
    if (!out_sorted_f16 && act_op == 0u && n_tokens >= 2u && n_tokens <= 8u && !prefer_wmma_m8 && moe_std_m4_ok(as->type, k) &&
        f32_b_al16 && n_slots <= 65535u) {
        const bool slc = kfd_use_nt_for(static_cast<size_t>(n) * as->nb[1] * n_slots, as->data);
        uint8_t as_cm_em = 0u;
        const bool as_cm64 = (as->type == GGML_TYPE_MXFP4) && ((k & 63u) == 0u) && registry &&
                             registry->find_cm64_exact(as, n, k, &as_cm_em) &&
                             (as_cm_em == 0u || as_cm_em == 2u || as_cm_em == 3u || as_cm_em == 4u || as_cm_em == 5u);
        const bool as_soa = !as_cm64 && moe_m14_soa_ok(as->type) && registry && registry->find_soa_exact(as, n, k);
        if (!as_cm64 && !as_soa && registry && registry->has_soa_overlap(as)) {
            const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
            registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
        }
        const bool is_ded = moe_has_ded_dn_m1_wmma(as->type);
        char kn[64];
        if (as_cm64) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_cm_mxfp4");
        else if (is_ded) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
        else std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_rare");
        *handled = true;
        for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
            ArgBuf a;
            a.ptr(as->data);
            a.ptr(static_cast<const uint8_t*>(b->data) + static_cast<size_t>(tok) * b->nb[2]);
            a.ptr(nullptr);
            a.ptr(static_cast<uint8_t*>(out->data) + static_cast<size_t>(tok) * out->nb[2]);
            a.ptr(static_cast<const uint8_t*>(ids->data) + static_cast<size_t>(tok) * ids->nb[1]);
            a.ptr(nullptr);
            a.ptr(sa ? sa->data : nullptr);
            a.u32(n); a.u32(k); a.u32(n_slots); a.u32(b_ne1_u); a.u32(sa_mode);
            a.u64(ids->nb[0]); a.u64(as->nb[1]); a.u64(as->nb[2]);
            a.u64(b->nb[1]); a.u64(out->nb[0]); a.u64(out->nb[1]);
            a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
            a.u32((slc ? 1u : 0u) | (as_cm64 ? (static_cast<uint32_t>(as_cm_em) << 1) : (as_soa ? 2u : 0u)));
            if (!is_ded && !as_cm64) a.u32(static_cast<uint32_t>(kv_type_id(as->type)));
            if (!launch_args(runtime, kn, grid_for(n, 8u), n_slots, 1, 64, 1, 1, a)) return false;
        }
        return true;
    }

    // 3. Prefill M>=8: unified k_moe_wmma_64_down_wsum_* with probs=nullptr (direct F32 B, zero B-pack!)
    if (moe_allow_wmma && moe_std_m1_ok(as->type, k) && registry &&
        n_tokens >= 8u && n_tokens < 65536u && n_slots < 65536u &&
        n_experts <= 512u && n >= 16u && k >= 32u &&
        b->type == GGML_TYPE_F32 && b->nb[0] == 4u) {
        const uint32_t P_tot    = static_cast<uint32_t>(P_tot64);
        const bool ded_wmma     = moe_has_ded_dn_m1_wmma(as->type);
        const bool env_no_moe_bn128 = kfd_config().no_moe_bn128;
        const bool env_force_moe_bn128 = kfd_config().moe_bn128;
        const bool can_bn128_up = ded_wmma &&
            (as->type == GGML_TYPE_MXFP4 ||
             (as->type == GGML_TYPE_Q4_K && out_sorted_f16 && ((k & 255u) == 0u))) &&
            ((k & 63u) == 0u) && (k >= 64u) &&
            (static_cast<uint64_t>(as->nb[1]) * n <= 0xffffffffULL) &&
            ((static_cast<uint64_t>(as->nb[1]) * 4ULL) * ((n + 3u) >> 2) <= 0xffffffffULL);
        uint32_t tile_bn = 64u;
        if (can_bn128_up && !env_no_moe_bn128) {
            if (env_force_moe_bn128) {
                tile_bn = 128u;
            } else if (as->type == GGML_TYPE_Q4_K && out_sorted_f16 && avg_tok >= 40u) {
                const KfdTuneKey mbn_key{TUNE_MOE_BN, 0u, n_tokens, n_experts, n_slots};
                tile_bn = (kfd_autotune_select(mbn_key, 0, 2) == 1) ? 128u : 64u;
            } else if (as->type == GGML_TYPE_MXFP4 && avg_tok >= 56u) {
                tile_bn = 128u;
            }
        }
        const uint32_t T_max    = (P_tot / tile_bn) + std::min(P_tot, n_experts + 1u);
        const uint32_t n_groups = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
        const uint64_t meta_sz  = 256ULL;
        const uint64_t pairs_sz = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
        const uint64_t desc_sz  = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
        const uint64_t hist_sz  = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
        const uint64_t probs_sz = out_sorted_f16 ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
        const uint64_t tot_sz   = meta_sz + pairs_sz + desc_sz + hist_sz + probs_sz;
        if (tot_sz <= (1024ULL << 20)) {
            auto& mc = registry->moe_cache;
            const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                 mc.ids_ptr == ids->data &&
                                 mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                 mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                 mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                 tot_sz <= registry->moe_buf_bytes;
            void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                : registry->ensure_moe_buf(static_cast<size_t>(tot_sz));
            if (buf) {
                uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                uint8_t* p_pairs = p_meta + meta_sz;
                uint8_t* p_desc  = p_pairs + pairs_sz;
                uint8_t* p_hist  = p_desc + desc_sz;
                bool ok_p = true;
                if (!ids_hit && registry->moe_buf_in_use) {
                    ok_p = runtime.barrier_flush_only();
                    if (ok_p) registry->clear_in_use();
                }
                if (ok_p && !ids_hit) {
                    registry->w9a_moe_cache.valid = false;
                    if (n_groups > 1u) {
                        ArgBuf hargs;
                        hargs.ptr(ids->data); hargs.ptr(p_hist);
                        hargs.u32(n_experts); hargs.u32(n_slots); hargs.u32(n_tokens); hargs.u32(n_groups);
                        hargs.u64(ids->nb[0]); hargs.u64(ids->nb[1]);
                        ok_p = launch_args(runtime, "k_moe_group_hist", n_groups, 1, 1, 256, 1, 1, hargs) &&
                               runtime.barrier();
                        if (ok_p) {
                            ArgBuf sargs;
                            sargs.ptr(ids->data); sargs.ptr(p_hist);
                            sargs.ptr(p_meta); sargs.ptr(p_pairs); sargs.ptr(p_desc);
                            sargs.u32(n_experts); sargs.u32(n_slots); sargs.u32(n_tokens);
                            sargs.u32(tile_bn); sargs.u32(n_groups);
                            sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                        }
                    } else {
                        ArgBuf gargs;
                        gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                        gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
                        gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                        ok_p = launch_args(runtime, "k_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                    }
                    if (ok_p) {
                        ok_p = runtime.barrier();
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  nullptr, 0u, 0u, 0,
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], 0u, 0u,
                                  p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                            registry->clear_in_use();
                        }
                    }
                }
                if (!ok_p) { *handled = true; return false; }
                const bool env_no_moe_regw_up = kfd_config().no_moe_regw;
                const bool use_moe_regw_up = !env_no_moe_regw_up && ded_wmma &&
                    (tile_bn == 64u || tile_bn == 128u) &&
                    as->type == GGML_TYPE_MXFP4 &&
                    ((k & 63u) == 0u) && (k >= 64u) &&
                    (((reinterpret_cast<uintptr_t>(b->data) | b->nb[1] | b->nb[2]) & 15u) == 0u) &&
                    (static_cast<uint64_t>(as->nb[1]) * n <= 0xffffffffULL) &&
                    ((static_cast<uint64_t>(as->nb[1]) * 4ULL) * ((n + 3u) >> 2) <= 0xffffffffULL);
                const bool up_regw_q4_elig = !kfd_config().no_moe_dn_regw && !use_moe_regw_up &&
                    ded_wmma && (tile_bn == 64u || tile_bn == 128u) &&
                    as->type == GGML_TYPE_Q4_K && out_sorted_f16 &&
                    ((k & 255u) == 0u) &&
                    (((reinterpret_cast<uintptr_t>(b->data) | b->nb[1] | b->nb[2]) & 15u) == 0u);
                bool use_up_regw_q4 = false;
                if (up_regw_q4_elig) {
                    const KfdTuneKey uk{TUNE_MOE_UP_REGW, static_cast<uint32_t>(as->type), n_tokens, n_experts, n_slots};
                    use_up_regw_q4 = (kfd_autotune_select(uk, 0, 2) == 1);
                }
                const uint32_t bm_w = use_moe_regw_up ? 256u : 128u;
                const uint32_t m_tiles = (n + bm_w - 1u) / bm_w;
                const uint64_t exp_bytes_a = static_cast<uint64_t>(n) * as->nb[1];
                const uint64_t wbytes_a = static_cast<uint64_t>(n_experts) * exp_bytes_a;
                const bool multi_tile_a = ((avg_tok * 4u >= tile_bn * 3u) && (exp_bytes_a <= (12ULL << 20))) ||
                                          ((avg_tok >= 24u) && (exp_bytes_a <= (4ULL << 20)));
                uint8_t as_em = 0u;
                const bool as_cm64 = use_moe_regw_up && registry && registry->find_cm64_exact(as, n, k, &as_em) &&
                                     (as_em == 0u || as_em == 2u || as_em == 3u);
                const bool as_soa  = !as_cm64 && ded_wmma && KfdRegistry::soa_type_ok(as->type) &&
                                     registry && registry->find_soa_exact(as, n, k);
                if (!as_cm64 && !as_soa) kfd_ensure_aos(registry, as, false);
                const uint32_t fl_w = ((kfd_nt_enabled() && !multi_tile_a && wbytes_a > (16ULL << 20) && !kfd_is_mall_pinned(as->data)) ? 1u : 0u)
                                    | (as_soa ? 16u : 0u)
                                    | (out_sorted_f16 ? 64u : 0u)
                                    | ((act_op & 7u) << 8u);
                ArgBuf wargs;
                wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(nullptr); wargs.ptr(out->data);
                wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                wargs.ptr(nullptr); wargs.ptr(sa ? sa->data : nullptr);
                wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(b_ne1_u);
                wargs.u32(fl_w); wargs.u32(sa_mode);
                wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                wargs.u64(out->nb[1]); wargs.u64(out->nb[2]);
                wargs.u64(out->nb[0]); wargs.u64(0u);
                wargs.u64(0u);
                wargs.u64(sa ? sa->nb[0] : 0u); wargs.u64(sa ? sa->nb[1] : 0u);
                char kn[64];
                if (use_moe_regw_up) {
                    const char* fmt_r = (as_em == 2u) ? "k_moe_regw_%u_cm_e2_mxfp4"
                        : ((as_em == 3u) ? "k_moe_regw_%u_cm_e3_mxfp4"
                        : (as_cm64 ? "k_moe_regw_%u_cm_mxfp4"
                                   : "k_moe_regw_%u_down_wsum_mxfp4"));
                    std::snprintf(kn, sizeof(kn), fmt_r, tile_bn);
                } else if (use_up_regw_q4) {
                    static_assert(kfd_abi::k_moe_wmma_64_down_regw_q4_k_bytes == kfd_abi::k_moe_wmma_64_down_wsum_q4_k_bytes &&
                                  kfd_abi::k_moe_wmma_128_down_regw_q4_k_bytes == kfd_abi::k_moe_wmma_128_down_wsum_q4_k_bytes);
                    std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_down_regw_q4_k", tile_bn);
                } else if (moe_has_ded_dn_m1_wmma(as->type)) {
                    std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_down_wsum_%s", tile_bn, type_suffix(as->type));
                } else {
                    wargs.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                    std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_down_wsum_rare");
                }
                const uint64_t gx_wmma = static_cast<uint64_t>(m_tiles) * T_max;
                if (gx_wmma == 0u || gx_wmma > 0xffffffffULL) return true;
                *handled = true;
                if (!launch_args(runtime, kn, static_cast<uint32_t>(gx_wmma), 1, 1, 256, 1, 1, wargs)) return false;
                registry->moe_buf_in_use = true;
                return true;
            }
        }
    }
    return true;
}

// Unified Fast Dense MV (M=1) & Small-Batch MM (M=2..8) Dispatcher
// Handles both standalone GGML_OP_MUL_MAT (add_other == nullptr) and fused FK_MM_ADD (add_other != nullptr).

bool dispatch_mul_mat_id_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool /*skip_moe_zero_neg*/) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    switch (node->op) {
        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor* as = src0;
            const ggml_tensor* b = src1;
            const ggml_tensor* ids = node->src[2];
            const ggml_tensor* sa = node->src[3];
            const uint32_t n = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k = static_cast<uint32_t>(as->ne[0]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            uint32_t sa_mode = 0;
            if (sa) {
                const bool per_ch_exp = sa->ne[0] == as->ne[1] && sa->ne[1] == as->ne[2] &&
                                        sa->ne[2] == 1 && sa->ne[3] == 1;
                if (per_ch_exp) sa_mode = 3;
                else if (ggml_nelements(sa) == as->ne[2]) sa_mode = 2;
                else sa_mode = 1;
            }
            const bool no_wmma_moe = kfd_config().no_wmma;
            (void)as->ne[2];
            const enum ggml_prec mp0 = ggml_prec_get_src(node, 0);
            const enum ggml_prec mp1 = ggml_prec_get_src(node, 1);
            const bool moe_allow_wmma = !no_wmma_moe &&
                                        (mp0 == GGML_PREC_UNDEFINED || mp0 >= GGML_PREC_F16) &&
                                        (mp1 == GGML_PREC_UNDEFINED || mp1 >= GGML_PREC_F16);
            // Unified Universal All-Quants MUL_MAT_ID (M=1 r4, M=2..8 dedup, M>=8 BK=32 WMMA)
            if (!node->src[4]) {
                bool moe_u_handled = false;
                const bool moe_u_ok = moe_dispatch_mul_mat_id(
                    runtime, registry, as, b, ids, sa, node,
                    sa_mode, moe_allow_wmma, &moe_u_handled);
                if (moe_u_handled) return moe_u_ok;
            }
            if (registry && registry->has_soa_overlap(as)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
            }
            const int atype_id = kv_type_id(as->type);
            if (atype_id < 0) return false;
            ArgBuf args;
            args.ptr(as->data); args.ptr(b->data); args.ptr(node->data);
            args.ptr(ids->data); args.ptr(sa ? sa->data : nullptr); args.ptr(nullptr);
            args.u32(n); args.u32(k); args.u32(n_slots); args.u32(n_tokens);
            args.u32(static_cast<uint32_t>(b->ne[1]));
            args.u32(static_cast<uint32_t>(type_code(b->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(sa_mode); args.u32(0u);
            args.u32(b->type == GGML_TYPE_F32 ? 4u : 2u);
            args.u64(ids->nb[0]); args.u64(ids->nb[1]);
            args.u64(as->nb[1]); args.u64(as->nb[2]);
            args.u64(b->nb[1]); args.u64(b->nb[2]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]);
            args.u64(sa ? sa->nb[0] : 0u); args.u64(sa ? sa->nb[1] : 0u);
            args.u32(static_cast<uint32_t>(atype_id));
            const uint64_t tw_ns = static_cast<uint64_t>(n) * n_slots;
            if (n_slots > 0u && tw_ns / n_slots != n) return false;
            const uint64_t total_waves = tw_ns * n_tokens;
            if (n_tokens > 0u && total_waves / n_tokens != tw_ns) return false;
            if (total_waves > 0xffffffffULL) return false;
            const uint32_t gx = grid_for(total_waves, 4);
            if (gx == 0) return true;
            return launch_args_static(runtime, "k_mm_id_generic", gx, 1, 1, 128, 1, 1, args);
        }
        default: return false;
    }
}

} // namespace kfd_backend
