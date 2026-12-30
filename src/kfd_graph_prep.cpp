#include "kfd_graph_internal.h"

namespace kfd_backend {
namespace graph_impl {

    bool dispatch_f24_unit(KfdGraphState& st, const ggml_tensor* node, const ggml_tensor* w,
                                 const ggml_tensor* rn, const ggml_tensor* sr,
                                 const ggml_tensor* fuse_out) {
        KfdRuntime& runtime = *st.runtime;
        const bool do_norm = (node->op == GGML_OP_RMS_NORM);
        const ggml_tensor* x = node->src[0];
        const ggml_tensor* pos  = rn ? rn->src[1] : nullptr;
        const ggml_tensor* freq = rn ? rn->src[2] : nullptr;
        const int n_dims = rn ? op_i32(rn, 1) : 0;
        const int mode   = rn ? op_i32(rn, 2) : 0;
        const int n_offs = rn ? op_i32(rn, 15) : 0;
        const int32_t s0 = rn ? op_i32(rn, 11) : 0, s1 = rn ? op_i32(rn, 12) : 0;
        const int32_t s2 = rn ? op_i32(rn, 13) : 0, s3 = rn ? op_i32(rn, 14) : 0;
        float log2_ts = 0.0f, freq_scale = 1.0f, ext_factor = 0.0f, mscale = 1.0f, corr0 = 0.0f, inv_corr = 0.0f;
        if (rn && n_dims > 0) {
            const int n_ctx_orig = op_i32(rn, 4);
            const bool truncate = op_i32(rn, 3) == 0;
            const float freq_base = op_f32(rn, 5);
            freq_scale = op_f32(rn, 6);
            ext_factor = op_f32(rn, 7);
            const float attn_factor = op_f32(rn, 8);
            const float beta_fast = op_f32(rn, 9);
            const float beta_slow = op_f32(rn, 10);
            const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
            log2_ts = std::log2(theta_scale);
            auto corr_dim = [&](float n_rot) -> float {
                return static_cast<float>(n_dims) *
                       std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * KFD_PI)) /
                       (2.0f * std::log(freq_base));
            };
            corr0 = corr_dim(beta_fast);
            float corr1 = corr_dim(beta_slow);
            if (truncate) { corr0 = std::floor(corr0); corr1 = std::ceil(corr1); }
            corr0 = std::max(0.0f, corr0);
            corr1 = std::min(static_cast<float>(n_dims - 1), corr1);
            mscale = attn_factor;
            if (ext_factor != 0.0f) {
                mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
                inv_corr = 1.0f / std::max(0.001f, corr1 - corr0);
            }
        }
        const uint32_t ne0_ = static_cast<uint32_t>(x->ne[0]);
        const uint32_t ne1_ = static_cast<uint32_t>(x->ne[1]);
        const uint32_t ne2_ = static_cast<uint32_t>(x->ne[2]);
        const uint32_t ne3_ = static_cast<uint32_t>(x->ne[3]);
        const uint32_t rows = ne1_ * ne2_ * ne3_;
        if (rows == 0u) return true;
        const uint32_t npairs = static_cast<uint32_t>(n_dims) >> 1;
        const bool rn_al16 = (sr != nullptr) ||
            (rn && aligned16(rn->data) && ((rn->nb[1] | rn->nb[2] | rn->nb[3]) & 15u) == 0u);
        const bool use_reg = rn_al16 && (ne0_ <= 256u) && (n_offs == 0) &&
            (n_dims == 0 || mode == 0 || npairs == 16u || npairs == 32u || npairs == 64u || npairs == 128u);
        const uint32_t h_chunk = (ne1_ >= 4u && rows >= 1280u) ? 4u : ((ne1_ >= 2u && rows >= 640u) ? 2u : 1u);
        const uint32_t h_groups = (ne1_ + h_chunk - 1u) / h_chunk;
        const uint32_t total_work = h_groups * ne2_ * ne3_;
        const uint32_t wpw = (total_work <= 64u) ? 1u : 4u;
        const uint32_t sect_dims_u = static_cast<uint32_t>(s0 + s1 + s2 + s3);
        const KfdFastDiv32 fd_sect = kfd_make_fast_div32(sect_dims_u > 0u ? sect_dims_u : 1u);
        const KfdFastDiv32 fd_hg   = kfd_make_fast_div32(h_groups);
        const KfdFastDiv32 fd_ne2  = kfd_make_fast_div32(ne2_);
        const bool use_nt = use_reg && (sr == nullptr) && (static_cast<uint64_t>(rows) * ne0_ * 4ULL >= (24ULL << 20));
        const void* pos_ptr = pos ? pos->data : nullptr;
        if (__builtin_expect(kfd_tree_state().active, 0) && st.ctx && st.ctx->registry) {
            const auto& ts = kfd_tree_state();
            if (sr != nullptr) kfd_tree_record_kv(st.ctx->registry, sr, ts.B);
            if (rn != nullptr && pos != nullptr && ne2_ == ts.B && ne3_ == 1u) {
                pos_ptr = kfd_tree_rope_pos_ptr(st.ctx->registry, pos, ts.B);
            }
        }
        ArgBuf fa;
        fa.ptr(x->data); fa.ptr(w ? w->data : nullptr); fa.ptr(rn ? rn->data : fuse_out->data);
        fa.ptr(pos_ptr); fa.ptr(freq ? freq->data : nullptr);
        fa.ptr(sr ? sr->src[2]->data : nullptr);
        fa.ptr(sr ? sr->src[1]->data : nullptr);
        fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
        fa.u32(static_cast<uint32_t>(n_dims)); fa.u32(static_cast<uint32_t>(mode)); fa.u32(static_cast<uint32_t>(n_offs));
        fa.u32(static_cast<uint32_t>(s0)); fa.u32(static_cast<uint32_t>(s1));
        fa.u32(static_cast<uint32_t>(s2)); fa.u32(static_cast<uint32_t>(s3));
        fa.u32(fd_sect.mul); fa.u32(fd_sect.sh);
        fa.f32(do_norm ? op_f32(node, 0) : -1.0f); fa.f32(1.0f / static_cast<float>(ne0_));
        fa.f32(log2_ts); fa.f32(freq_scale);
        fa.f32(ext_factor); fa.f32(mscale); fa.f32(corr0); fa.f32(inv_corr); fa.f32(1.0f);
        fa.u32(sr && sr->src[1]->type == GGML_TYPE_I64 ? 1u : 0u);
        fa.u32(wpw); fa.u32(h_chunk); fa.u32(h_groups);
        fa.u32(fd_hg.mul); fa.u32(fd_hg.sh); fa.u32(fd_ne2.mul); fa.u32(fd_ne2.sh);
        fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
        fa.u64((w && w->ne[1] > 1) ? w->nb[1] : 0u);
        fa.u64((w && w->ne[2] > 1) ? w->nb[2] : 0u);
        fa.u64((w && w->ne[3] > 1) ? w->nb[3] : 0u);
        fa.u64(rn ? rn->nb[1] : fuse_out->nb[1]);
        fa.u64(rn ? rn->nb[2] : fuse_out->nb[2]);
        fa.u64(rn ? rn->nb[3] : fuse_out->nb[3]);
        fa.u64(sr ? sr->src[2]->nb[1] : 0u);
        fa.u64(sr ? sr->src[1]->nb[0] : 0u);
        fa.u32(use_reg ? 0u : 1u);
        fa.u32((use_reg && use_nt) ? 1u : 0u);
        return launch_args_static(runtime, "k_rms_norm_mul_rope_f32", grid_for(total_work, wpw), 1, 1, wpw * 32u, 1, 1, fa);
}

    bool dispatch_f32_unit(KfdGraphState& st, ggml_tensor* node, const ggml_tensor* gate, ggml_tensor* fuse_out,
                                 int fuse_umode,
                                 uint64_t g_nb1, uint64_t g_nb2, uint64_t g_nb3,
                                 uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3,
                                 const FaSparseOpt* fa_sparse) {
        KfdBackend* ctx = st.ctx;
        KfdRuntime& runtime = *st.runtime;
        FaGateOpt fg{gate, fuse_out, static_cast<uint32_t>(fuse_umode), false,
                     g_nb1, g_nb2, g_nb3, d_nb1, d_nb2, d_nb3};
        bool ok = dispatch_op(runtime, ctx->registry, node, false, &fg, false, false, fa_sparse);
        if (ok && !fg.applied) {
            if (!runtime.barrier()) return false;
            const uint32_t g_ne0 = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t g_ne1 = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t g_ne2 = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t g_ne3 = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t total4 = static_cast<uint64_t>(g_ne0 >> 2) * g_ne1 * g_ne2 * g_ne3;
            if (g_ne0 >= 4u && total4 > 0 && total4 <= 0xffffffffULL) {
                const KfdFastDiv32 fd_n4  = kfd_make_fast_div32(g_ne0 >> 2);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(g_ne1);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(g_ne2);
                const bool use_nt = (total4 * 16ULL) >= (24ULL << 20);
                ArgBuf ga;
                ga.ptr(gate->data); ga.ptr(node->data); ga.ptr(fuse_out->data);
                ga.u32(g_ne0); ga.u32(g_ne1); ga.u32(g_ne2); ga.u32(g_ne3);
                ga.u64(gate->nb[1]); ga.u64(gate->nb[2]); ga.u64(gate->nb[3]);
                ga.u32(fd_n4.mul); ga.u32(fd_n4.sh);
                ga.u32(fd_ne1.mul); ga.u32(fd_ne1.sh); ga.u32(fd_ne2.mul); ga.u32(fd_ne2.sh);
                ga.u32(static_cast<uint32_t>(total4));
                ga.u32(fuse_umode == 0 ? 0u : 1u);
                ga.u32(use_nt ? 1u : 0u);
                ok = launch_args_static(runtime, "k_act_strided_mul_f32_v4", grid_for(total4, 1024u), 1, 1, 256, 1, 1, ga);
            } else {
                ok = false;
            }
        }
        return ok;
}

    bool dispatch_f56_dec_unit(KfdGraphState& st, const ggml_tensor* node, const ggml_tensor* fuse_out) {
        KfdRuntime& runtime = *st.runtime;
        const ggml_tensor* s_in = node->src[0];
        const ggml_tensor* x    = node->src[1];
        const ggml_tensor* dt   = node->src[2];
        const ggml_tensor* A    = node->src[3];
        const ggml_tensor* B    = node->src[4];
        const ggml_tensor* C    = node->src[5];
        const ggml_tensor* ids  = node->src[6];
        void* state_dst         = fuse_out->data;
        const uint32_t nc = static_cast<uint32_t>(s_in->ne[0]);
        const uint32_t nr = static_cast<uint32_t>(s_in->ne[1]);
        const uint32_t nh = static_cast<uint32_t>(x->ne[1]);
        const uint32_t ng = static_cast<uint32_t>(B->ne[1]);
        const uint32_t nt = static_cast<uint32_t>(x->ne[2]);
        const uint32_t ns = static_cast<uint32_t>(x->ne[3]);
        const uint64_t s_off = static_cast<uint64_t>(ggml_nelements(x)) * 4u;
        ArgBuf fargs;
        fargs.ptr(s_in->data); fargs.ptr(x->data); fargs.ptr(dt->data);
        fargs.ptr(A->data); fargs.ptr(B->data); fargs.ptr(C->data);
        fargs.ptr(ids->data); fargs.ptr(node->data); fargs.ptr(state_dst);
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
        ArgBuf wargs;
        wargs.ptr(s_in->data); wargs.ptr(x->data); wargs.ptr(dt->data);
        wargs.ptr(A->data); wargs.ptr(B->data); wargs.ptr(C->data);
        wargs.ptr(ids->data); wargs.ptr(node->data); wargs.ptr(state_dst);
        wargs.u32(nc); wargs.u32(nr); wargs.u32(nh); wargs.u32(ng); wargs.u32(nt); wargs.u32(ns);
        wargs.u32(1u); wargs.u32(static_cast<uint32_t>(A->ne[0]));
        wargs.u64(s_off);
        wargs.u64(s_in->nb[2]); wargs.u64(s_in->nb[3]);
        wargs.u64(x->nb[2]); wargs.u64(x->nb[3]);
        wargs.u64(dt->nb[1]); wargs.u64(dt->nb[2]);
        wargs.u64(B->nb[2]); wargs.u64(B->nb[3]);
        wargs.u64(C->nb[2]); wargs.u64(C->nb[3]);
        wargs.u32((kfd_nt_enabled() && g_nt_ssm_large) ? 1u : 0u);
        wargs.u32(1u);
        return launch_args(runtime, "k_ssm_scan_f32", nr, nh, ns, 128, 1, 1, wargs);
}



bool kfd_graph_prep(KfdGraphState& st, ggml_status& early_ret) {
    KfdBackend* ctx = st.ctx;
    KfdRuntime& runtime = *st.runtime;
    ggml_cgraph* cgraph = st.cgraph;
    auto& replay_cache = st.replay_cache;
    auto& replay_lru = st.replay_lru;
    auto& last_v2_at_gen = st.last_v2_at_gen;
    auto& t_last_exit = st.t_last_exit;
    const bool kfd_timing = kfd_config().timing;
    const bool strict_barrier = kfd_config().strict_barrier;
    const bool kfd_trace = kfd_config().trace;
    const bool no_replay = kfd_config().no_replay;
    const bool has_zipf_dump = kfd_config().zipf_dump;
    const bool do_ts = st.do_ts;
    const auto& t_enter = st.t_enter;
    const char* t_tag = st.t_tag;
    auto& allow_replay = st.allow_replay;
    auto& allow_param_replay = st.allow_param_replay;
    const bool tree_active = __builtin_expect(kfd_tree_state().active, 0);
    if (tree_active) kfd_tree_set_registry(ctx->registry);
    allow_replay = !no_replay && !has_zipf_dump && !do_ts && !kfd_trace && !strict_barrier &&
                   !tree_active &&
                   !kfd_profile_enabled() && !kfd_autotune_probing() && !kfd_v2::bridge_autotune_probing();
    auto& is_prefill_graph = st.is_prefill_graph;
    auto& do_capture = st.do_capture;
    auto& cg_first_data = st.cg_first_data;
    auto& cg_last_data = st.cg_last_data;
    auto& cur_zip_epoch = st.cur_zip_epoch;
    auto& use_tbl = st.use_tbl;
    auto& use_gen = st.use_gen;
    auto& use_mask = st.use_mask;
    auto& next_real_arr = st.next_real_arr;
    auto& real_nodes = st.real_nodes;
    auto& n_nodes_g = st.n_nodes_g;
    auto& cur_mall_kv_budget = st.cur_mall_kv_budget;
    auto& cur_mall_base_gdn_ws = st.cur_mall_base_gdn_ws;
    auto& cur_mall_tier3_pinned_bytes = st.cur_mall_tier3_pinned_bytes;
    auto& cur_fa_node_indices = st.cur_fa_node_indices;
    auto& graph_written_ranges = st.graph_written_ranges;
    auto& node_absorbed = st.node_absorbed;
    auto& gdn_l2_map = st.gdn_l2_map;
    auto& gdn_l2_infos = st.gdn_l2_infos;
    static constexpr int kReplayMaxSlots = KfdGraphState::kReplayMaxSlots;
    const int n_replay_slots = kfd_config().replay_slots;
    graph_written_ranges.clear();

    const uint64_t cur_v2_at_gen = (kfd_v2::bridge_autotune_gen() * 1315423911ULL) ^ kfd_whole_autotune_gen();
    if (__builtin_expect(cur_v2_at_gen != last_v2_at_gen, 0)) {
        last_v2_at_gen = cur_v2_at_gen;
        for (auto& cg_ : replay_cache) cg_.valid = false;
    }
    cg_first_data = (cgraph->n_nodes > 0 && cgraph->nodes[0]) ? cgraph->nodes[0]->data : nullptr;
    cg_last_data  = (cgraph->n_nodes > 0 && cgraph->nodes[cgraph->n_nodes - 1]) ? cgraph->nodes[cgraph->n_nodes - 1]->data : nullptr;

    static thread_local std::vector<uint32_t> param_dirty_units;
    static thread_local std::vector<ChangedNodeRec> param_changed_nodes;
    static thread_local std::vector<uint32_t> param_unit_mark;
    static thread_local uint32_t param_unit_gen = 0u;
    static thread_local std::vector<KfdKargPatch> param_patches;
    static thread_local std::vector<uint8_t> param_patch_bytes;
    static thread_local std::vector<MemRange> param_new_r;
    static thread_local std::vector<MemRange> param_new_w;
    static thread_local std::vector<std::pair<uint32_t, uint32_t>> param_new_r_slice;
    static thread_local std::vector<std::pair<uint32_t, uint32_t>> param_new_w_slice;

    auto eq32_fast = [](const void* a, const void* b) -> bool {
#if defined(__AVX2__)
        const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
        return _mm256_testz_si256(x, x) != 0;
#else
        return std::memcmp(a, b, 32) == 0;
#endif
    };
    auto eq64_fast = [](const void* a, const void* b) -> bool {
#if defined(__AVX2__)
        const auto* pa = reinterpret_cast<const __m256i*>(a);
        const auto* pb = reinterpret_cast<const __m256i*>(b);
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(pa),     _mm256_loadu_si256(pb));
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(pa + 1), _mm256_loadu_si256(pb + 1));
        const __m256i xr = _mm256_or_si256(x0, x1);
        return _mm256_testz_si256(xr, xr) != 0;
#else
        return std::memcmp(a, b, 64) == 0;
#endif
    };

    cur_zip_epoch = ctx->registry->zip_epoch.load(std::memory_order_acquire);

    auto match_cached_graph = [&](const CachedGraph& cg, bool try_param, bool& out_exact) -> bool {
        out_exact = true;
        if (!cg.valid || cg.reg_ptr != ctx->registry || cg.n_nodes != cgraph->n_nodes) return false;
        if (!try_param && (cg.first_data != cg_first_data || cg.last_data != cg_last_data)) return false;
        if (cg.scratch_va != ctx->registry->scratch.va || cg.moe_va != ctx->registry->moe_buf.va ||
            cg.lmhead_cand_va != ctx->registry->lmhead_cand_buf.va ||
            cg.lmhead_topk_ws_va != ctx->registry->lmhead_topk_ws.va ||
            cg.mega_sync_va != ctx->registry->mega_sync_buf.va ||
            cg.mega_moe_sync_va != ctx->registry->mega_moe_sync_buf.va) return false;
        for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
            if (cg.pack_va[s] != ctx->registry->pack_slots[s].buf.va) return false;
        }
        if (cg.zip_epoch != cur_zip_epoch) return false;
        const MetaSnap* ms = cg.meta.data();
        const ComputeSnap* cs = cg.comp.data();
        const SrcSnap* ss = cg.srcs.data();
        ggml_tensor* const* nodes_p = cgraph->nodes;
        const int n_nodes_c = cgraph->n_nodes;
        size_t ci = 0, si = 0;
        const size_t n_comp = cg.comp.size(), n_srcs = cg.srcs.size();
        param_dirty_units.clear();
        param_changed_nodes.clear();
        if (try_param) {
            if (param_unit_mark.size() < cg.units.size()) param_unit_mark.assign(cg.units.size(), 0u);
            if (++param_unit_gen == 0u) {
                std::fill(param_unit_mark.begin(), param_unit_mark.end(), 0u);
                param_unit_gen = 1u;
            }
        }
        bool any_changed = false;
        for (int j = 0; j < n_nodes_c; ++j) {
            if (j + 8 < n_nodes_c) {
                const char* p = reinterpret_cast<const char*>(nodes_p[j + 8]);
                if (p) {
                    __builtin_prefetch(p, 0, 3);
                    __builtin_prefetch(p + 192, 0, 3);
                }
            }
            const ggml_tensor* t = nodes_p[j];
            const MetaSnap& m = ms[j];
            if (__builtin_expect(!t, 0)) { if (m.op != 0xff) return false; continue; }
            if (__builtin_expect(m.op != static_cast<uint8_t>(t->op) ||
                                 m.type != static_cast<uint8_t>(t->type) ||
                                 m.flags != static_cast<uint16_t>(t->flags & 0xffff), 0)) return false;
            const bool vs_match = (!any_changed && m.view_src_node >= 0 && t->view_src == nodes_p[m.view_src_node])
                                ? true
                                : (m.view_src_data == (t->view_src ? t->view_src->data : nullptr));
            if (m.is_non_comp) {
                if (__builtin_expect(m.data != t->data || !vs_match, 0)) {
                    if (!try_param) return false;
                    const ggml_tensor* rt = root_tensor_of(t);
                    if (!rt || rt->data != m.root_data) return false;
                    any_changed = true;
                }
                continue;
            }
            if (__builtin_expect(ci >= n_comp, 0)) return false;
            const uint32_t comp_idx = static_cast<uint32_t>(ci);
            const ComputeSnap& c = cs[ci++];
            if (__builtin_expect(c.node_idx != j, 0)) return false;
            const bool op_params_diff = !eq64_fast(c.op_params, t->op_params);
            if (__builtin_expect(op_params_diff, 0)) {
                if (!try_param || t->op != GGML_OP_GATED_DELTA_NET ||
                    c.op_params[0] != t->op_params[0]) return false;
            }
            const bool ne_nb_diff = (!eq32_fast(c.ne, t->ne) || !eq32_fast(c.nb, t->nb));
            bool node_diff = (m.data != t->data || !vs_match || ne_nb_diff || op_params_diff);
            const uint32_t src_begin = static_cast<uint32_t>(si);
            uint32_t mask = 0u;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                mask |= (t->src[s] != nullptr) ? (1u << s) : 0u;
            }
            if (__builtin_expect(mask != m.src_mask, 0)) return false;
            bool src0_diff = false;
            bool src_ne_nb_diff = false;
            bool src2_ne0_diff = false;
            for (uint32_t mm = mask; mm; mm &= (mm - 1u)) {
                const int s = __builtin_ctz(mm);
                const ggml_tensor* st = t->src[s];
                if (__builtin_expect(si >= n_srcs, 0)) return false;
                const SrcSnap& sc = ss[si++];
                if (__builtin_expect(!any_changed && sc.src_node_idx >= 0 && st == nodes_p[sc.src_node_idx], 1)) {
                    continue;
                }
                if (__builtin_expect(sc.is_static_weight && st == sc.tensor_ptr && st->data == sc.data, 1)) {
                    continue;
                }
                if (__builtin_expect(sc.type != static_cast<uint8_t>(st->type), 0)) return false;
                const bool s_shape_diff = (!eq32_fast(sc.ne, st->ne) || !eq32_fast(sc.nb, st->nb));
                const bool sdiff = (sc.data != st->data || s_shape_diff);
                if (__builtin_expect(sdiff, 0)) {
                    if (!try_param) return false;
                    // Moving source pointers must remain inside the same root buffer
                    if (sc.data != st->data) {
                        const ggml_tensor* srt = root_tensor_of(st);
                        if (!srt || srt->data != sc.root_data) return false;
                    }
                    node_diff = true;
                    if (s == 0) src0_diff = true;
                    if (s_shape_diff) src_ne_nb_diff = true;
                    if (s == 2 && sc.ne[0] != st->ne[0]) src2_ne0_diff = true;
                }
            }
            if (__builtin_expect(node_diff, 0)) {
                if (!try_param) return false;
                if (m.data != t->data) {
                    const ggml_tensor* rt = root_tensor_of(t);
                    if (!rt || rt->data != m.root_data) return false;
                }
                const int32_t ui = (j < static_cast<int>(cg.node_to_unit.size())) ? cg.node_to_unit[j] : -1;
                if (ui < 0 || static_cast<size_t>(ui) >= cg.units.size()) return false;
                const PatchableUnit& pu = cg.units[static_cast<size_t>(ui)];
                if (!pu.can_patch) return false;
                if (pu.fuse_kind == 0 && t->op == GGML_OP_MUL_MAT && src0_diff) return false;
                if (pu.fuse_kind == 32) {
                    // For f32 (FA+gate), only FA KV/mask/kv_rows inputs may vary; Q/dv/output/gate layout must stay identical
                    if (j != pu.node_idx || m.data != t->data || ne_nb_diff || src0_diff || src2_ne0_diff) return false;
                } else if (pu.fuse_kind == 24) {
                    // For f24 (RMS+RoPE+SET_ROWS), shapes/strides stay fixed; only KV/pos view pointers or KV capacity ne[1] may vary
                    if (ne_nb_diff) return false;
                    if (t->op != GGML_OP_SET_ROWS && src_ne_nb_diff) return false;
                    if (t->op == GGML_OP_SET_ROWS && (src0_diff || src2_ne0_diff)) return false;
                } else if (pu.fuse_kind == FK_SSM_SCAN_CPY || pu.fuse_kind == 11 || pu.fuse_kind == 20) {
                    if (ne_nb_diff || src_ne_nb_diff || op_params_diff) return false;
                }
                out_exact = false;
                any_changed = true;
                param_changed_nodes.push_back({j, comp_idx, src_begin, static_cast<uint32_t>(si) - src_begin});
                if (param_unit_mark[static_cast<size_t>(ui)] != param_unit_gen) {
                    param_unit_mark[static_cast<size_t>(ui)] = param_unit_gen;
                    param_dirty_units.push_back(static_cast<uint32_t>(ui));
                }
            }
        }
        return ci == n_comp && si == n_srcs;
    };

    if (__builtin_expect(kfd_vocab_trim_enabled(), 0) &&
        !kfd_vocab_trim_resync_if_dirty(runtime, ctx->registry)) {
        allow_replay = false;
    }
    cur_zip_epoch = ctx->registry->zip_epoch.load(std::memory_order_acquire);

    if (allow_replay && cgraph->n_nodes >= 4) {
        int cand_slots[kReplayMaxSlots];
        int n_cands = 0;
        for (int s_i = 0; s_i < n_replay_slots; ++s_i) {
            const CachedGraph& cg_c = replay_cache[s_i];
            if (cg_c.valid && cg_c.n_nodes == cgraph->n_nodes && cg_c.reg_ptr == ctx->registry) {
                cand_slots[n_cands++] = s_i;
            }
        }
        // Sort matching n_nodes slots by MRU (descending lru) so alternating graphs (e.g. DFlash2 + verify) hit on attempt #1.
        for (int a = 1; a < n_cands; ++a) {
            const int key = cand_slots[a];
            const uint64_t key_lru = replay_cache[key].lru;
            int b = a - 1;
            while (b >= 0 && replay_cache[cand_slots[b]].lru < key_lru) {
                cand_slots[b + 1] = cand_slots[b];
                --b;
            }
            cand_slots[b + 1] = key;
        }
        for (int c_i = 0; c_i < n_cands; ++c_i) {
            const int slot = cand_slots[c_i];
            CachedGraph& cg = replay_cache[slot];
            bool is_exact = false;
            if (!match_cached_graph(cg, allow_param_replay, is_exact)) continue;
            const auto t_after_match_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (is_exact) {
                uint64_t new_gen = 0;
                if (runtime.replay(cg.pm4, cg.karg, cg.karg_gen, new_gen, cg.side_cap.pm4.empty() ? nullptr : &cg.side_cap)) {
                    cg.karg_gen = new_gen;
                    cg.lru = ++replay_lru;
                    const auto t_before_fin_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!runtime.finish()) {
                        std::fprintf(stderr, "ggml-kfd: replay finish failed: %s\n", runtime.last_error().c_str());
                        { early_ret = GGML_STATUS_FAILED; return true; }
                    }
                    if (kfd_timing) {
                        const auto t_exit_r = std::chrono::steady_clock::now();
                        double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
                        double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin_r - t_enter).count();
                        double m_ms   = std::chrono::duration<double, std::milli>(t_after_match_r - t_enter).count();
                        double s_ms   = std::chrono::duration<double, std::milli>(t_before_fin_r - t_after_match_r).count();
                        double gpu_ms = std::chrono::duration<double, std::milli>(t_exit_r - t_before_fin_r).count();
                        t_last_exit = t_exit_r;
                        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms(m=%.3f,p=0.000,s=%.3f) gpu=%.3fms tot=%.3fms%s [REPLAY]\n",
                                     cgraph->n_nodes, cg.stat_bars, cg.stat_fbars, out_ms, enc_ms, m_ms, s_ms, gpu_ms, out_ms + enc_ms + gpu_ms, t_tag);
                    }
                    { early_ret = GGML_STATUS_SUCCESS; return true; }
                }
            } else if (allow_param_replay && !param_dirty_units.empty() && !cg.events.empty()) {
                // Step 1: Verify MALL KV regime stability across dynamic kv_len changes
                size_t new_kv_active = 0;
                size_t new_kv_pinned = 0;
                bool kv_regime_ok = true;
                g_nt_graph_large = cg.mall_nt_graph_large;
                g_nt_m8_graph_large = cg.mall_nt_m8_graph_large;
                g_nt_gdn_large = cg.mall_nt_gdn_large;
                g_nt_ssm_large = cg.mall_nt_ssm_large;
                g_kv_all_fit = cg.mall_kv_all_fit;
                g_mall_pinned_ptrs = cg.mall_pinned_ptrs;
                if (!cg.fa_node_indices.empty()) {
                    for (int32_t fi : cg.fa_node_indices) {
                        const ggml_tensor* ft = cgraph->nodes[fi];
                        if (!ft || !ft->src[1] || !ft->src[2]) { kv_regime_ok = false; break; }
                        const ggml_tensor* fk = ft->src[1];
                        const ggml_tensor* fv = ft->src[2];
                        const ggml_tensor* kv_rows = ft->src[5];
                        if (kv_rows && kv_rows->ne[0] <= 0) { kv_regime_ok = false; break; }
                        const size_t n_cols = static_cast<size_t>(kv_rows ? kv_rows->ne[0] : fk->ne[1]);
                        const size_t layer_b = n_cols * ggml_row_size(fk->type, fk->ne[0]) * static_cast<size_t>(fk->ne[2] * fk->ne[3])
                                             + n_cols * ggml_row_size(fv->type, fv->ne[0]) * static_cast<size_t>(fv->ne[2] * fv->ne[3]);
                        new_kv_active += layer_b;
                        if (kfd_is_mall_pinned(kfd_root_data(fk))) new_kv_pinned += layer_b;
                    }
                    if (kv_regime_ok) {
                        if (kfd_kv_mall_pin_enabled()) {
                            if (cg.mall_kv_all_fit) {
                                if (new_kv_active > cg.mall_kv_budget ||
                                    (cg.mall_tier3_pinned_bytes > 0 &&
                                     cg.mall_base_gdn_ws + new_kv_active + cg.mall_tier3_pinned_bytes > (26ULL << 20))) {
                                    kv_regime_ok = false;
                                }
                            } else {
                                if (new_kv_active <= cg.mall_kv_budget || new_kv_pinned > cg.mall_kv_budget ||
                                    (cg.mall_tier3_pinned_bytes > 0 &&
                                     cg.mall_base_gdn_ws + new_kv_pinned + cg.mall_tier3_pinned_bytes > (26ULL << 20))) {
                                    kv_regime_ok = false;
                                }
                            }
                        } else {
                            if ((new_kv_active > (24ULL << 20)) != (cg.mall_kv_active_bytes > (24ULL << 20))) kv_regime_ok = false;
                        }
                    }
                }
                g_kv_active_bytes = new_kv_active;
                if (!kv_regime_ok) continue;

                // Step 2: Verify inv_epoch memory hazard soundness for all dirty units
                bool hazard_ok = true;
                param_new_r.clear();
                param_new_w.clear();
                param_new_r_slice.assign(cg.units.size(), {0u, 0u});
                param_new_w_slice.assign(cg.units.size(), {0u, 0u});
                auto collect_unit_rw = [&](uint32_t ui) -> bool {
                    const PatchableUnit& pu = cg.units[ui];
                    const ggml_tensor* nd = cgraph->nodes[pu.node_idx];
                    if (!nd) return false;
                    const uint32_t ro = static_cast<uint32_t>(param_new_r.size());
                    const uint32_t wo = static_cast<uint32_t>(param_new_w.size());
                    auto add_r = [&](const ggml_tensor* t) {
                        if (!t) return;
                        const MemRange r = tensor_range(t);
                        if (r.lo < r.hi) param_new_r.push_back(r);
                    };
                    auto add_w = [&](const ggml_tensor* t) {
                        if (!t) return;
                        const MemRange r = tensor_range(t);
                        if (r.lo < r.hi) param_new_w.push_back(r);
                    };
                    if (pu.fuse_kind == 0) {
                        add_w(nd);
                        if (nd->op == GGML_OP_SET_ROWS && nd->src[2]) add_w(nd->src[2]);
                        for (int s = 0; s < GGML_MAX_SRC; ++s) add_r(nd->src[s]);
                        if (pu.fa_sparse_tkm_idx >= 0) {
                            const ggml_tensor* tkm = cgraph->nodes[pu.fa_sparse_tkm_idx];
                            if (!tkm) return false;
                            add_r(tkm->src[0]); add_r(tkm->src[1]);
                        }
                    } else if (pu.fuse_kind == 32) {
                        const ggml_tensor* un = cgraph->nodes[pu.f32_unary_idx];
                        const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                        if (!un || !un->src[0] || !fo) return false;
                        add_w(nd); add_w(fo);
                        for (int s = 0; s < GGML_MAX_SRC; ++s) add_r(nd->src[s]);
                        add_r(un->src[0]);
                        if (pu.fa_sparse_tkm_idx >= 0) {
                            const ggml_tensor* tkm = cgraph->nodes[pu.fa_sparse_tkm_idx];
                            if (!tkm) return false;
                            add_r(tkm->src[0]); add_r(tkm->src[1]);
                        }
                    } else if (pu.fuse_kind == 24) {
                        const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                        const ggml_tensor* rn = (pu.f24_rope_idx >= 0) ? cgraph->nodes[pu.f24_rope_idx] : nullptr;
                        const ggml_tensor* sr = (pu.f24_set_rows_idx >= 0) ? cgraph->nodes[pu.f24_set_rows_idx] : nullptr;
                        const ggml_tensor* w_ = (pu.f24_mul_idx >= 0 && pu.f24_w_slot >= 0) ? cgraph->nodes[pu.f24_mul_idx]->src[pu.f24_w_slot] : nullptr;
                        if (!fo || !nd->src[0]) return false;
                        add_w(fo);
                        if (sr && sr->src[2]) add_w(sr->src[2]);
                        add_r(nd->src[0]);
                        add_r(w_);
                        if (rn) { add_r(rn->src[1]); add_r(rn->src[2]); }
                        if (sr) { add_r(sr->src[1]); }
                    } else if (pu.fuse_kind == FK_SSM_SCAN_CPY || pu.fuse_kind == 11) {
                        const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                        if (!fo) return false;
                        add_w(nd); add_w(fo);
                        for (int s = 0; s < GGML_MAX_SRC; ++s) add_r(nd->src[s]);
                    } else if (pu.fuse_kind == 20) {
                        const ggml_tensor* fo  = cgraph->nodes[pu.fuse_out_idx];
                        const ggml_tensor* fo2 = cgraph->nodes[pu.fuse_out2_idx];
                        const ggml_tensor* cv  = (pu.f20_conv_idx >= 0) ? cgraph->nodes[pu.f20_conv_idx] : nullptr;
                        if (!fo || !fo2 || !cv || !cv->src[1]) return false;
                        add_w(fo); add_w(fo2);
                        add_r(nd->src[0]); add_r(nd->src[1]); add_r(cv->src[1]);
                    } else {
                        return false;
                    }
                    param_new_r_slice[ui] = {ro, static_cast<uint32_t>(param_new_r.size()) - ro};
                    param_new_w_slice[ui] = {wo, static_cast<uint32_t>(param_new_w.size()) - wo};
                    return true;
                };
                for (uint32_t ui : param_dirty_units) {
                    if (!collect_unit_rw(ui)) { hazard_ok = false; break; }
                }
                if (hazard_ok) {
                    auto get_r_ptr = [&](uint32_t u_id, uint32_t& cnt) -> const MemRange* {
                        if (param_unit_mark[u_id] == param_unit_gen) {
                            cnt = param_new_r_slice[u_id].second;
                            return param_new_r.data() + param_new_r_slice[u_id].first;
                        }
                        cnt = cg.units[u_id].read_cnt;
                        return cg.unit_reads_cap.data() + cg.units[u_id].read_off;
                    };
                    auto get_w_ptr = [&](uint32_t u_id, uint32_t& cnt) -> const MemRange* {
                        if (param_unit_mark[u_id] == param_unit_gen) {
                            cnt = param_new_w_slice[u_id].second;
                            return param_new_w.data() + param_new_w_slice[u_id].first;
                        }
                        cnt = cg.units[u_id].write_cnt;
                        return cg.unit_writes_cap.data() + cg.units[u_id].write_off;
                    };
                    auto any_ov = [&](const MemRange* a, uint32_t na, const MemRange* b, uint32_t nb) -> bool {
                        for (uint32_t ia = 0u; ia < na; ++ia) {
                            for (uint32_t ib = 0u; ib < nb; ++ib) {
                                if (a[ia].lo < b[ib].hi && b[ib].lo < a[ia].hi) return true;
                            }
                        }
                        return false;
                    };
                    for (uint32_t ui : param_dirty_units) {
                        const PatchableUnit& pu = cg.units[ui];
                        uint32_t urc = 0u, uwc = 0u;
                        const MemRange* ur = get_r_ptr(ui, urc);
                        const MemRange* uw = get_w_ptr(ui, uwc);
                        for (uint32_t ep = pu.ep_start; ep <= pu.ep_end && hazard_ok; ++ep) {
                            if (ep + 1u >= cg.ep_unit_off.size()) break;
                            const uint32_t b0 = cg.ep_unit_off[ep], b1 = cg.ep_unit_off[ep + 1u];
                            for (uint32_t bi = b0; bi < b1; ++bi) {
                                const uint32_t oj = cg.ep_unit_idx[bi];
                                if (oj == ui) continue;
                                uint32_t orc = 0u, owc = 0u;
                                const MemRange* or_ = get_r_ptr(oj, orc);
                                const MemRange* ow_ = get_w_ptr(oj, owc);
                                if (any_ov(ur, urc, ow_, owc) || any_ov(uw, uwc, or_, orc) || any_ov(uw, uwc, ow_, owc)) {
                                    hazard_ok = false;
                                    break;
                                }
                            }
                        }
                        if (!hazard_ok) break;
                    }
                }
                if (!hazard_ok) continue;

                // Step 3: Record in-place karg patches for ONLY the dirty units (validating identical PM4 stream!)
                bool patch_ok = runtime.begin_patch(cg.events.data(), cg.events.size(),
                                                    &param_patches, &param_patch_bytes);
                if (patch_ok) {
                    ctx->registry->patch_no_realloc = true;
                    for (uint32_t ui : param_dirty_units) {
                        const PatchableUnit& pu = cg.units[ui];
                        runtime.set_patch_range(pu.ev_begin, pu.ev_end);
                        ggml_tensor* nd = cgraph->nodes[pu.node_idx];
                        bool uok = false;
                        if (pu.fuse_kind == 0) {
                            FaSparseOpt fa_sp{};
                            const FaSparseOpt* fa_sp_ptr = nullptr;
                            if (pu.fa_sparse_tkm_idx >= 0) {
                                const ggml_tensor* tkm = cgraph->nodes[pu.fa_sparse_tkm_idx];
                                if (tkm && tkm->op == GGML_OP_TOP_K_MASK && tkm->src[0] && tkm->src[1] &&
                                    nd->src[1] && nd->src[1]->ne[1] >= 8 * tkm->src[1]->ne[0]) {
                                    fa_sp.base_mask = tkm->src[0];
                                    fa_sp.top_k = tkm->src[1];
                                    fa_sp_ptr = &fa_sp;
                                } else {
                                    uok = false;
                                }
                            }
                            if (pu.fa_sparse_tkm_idx < 0 || fa_sp_ptr != nullptr) {
                                uok = dispatch_op(runtime, ctx->registry, nd, pu.src0_ro, nullptr, false, pu.moe_ids_valid, fa_sp_ptr);
                            }
                        } else if (pu.fuse_kind == 32) {
                            ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            const ggml_tensor* gate = cgraph->nodes[pu.f32_unary_idx]->src[0];
                            FaSparseOpt fa_sp{};
                            const FaSparseOpt* fa_sp_ptr = nullptr;
                            if (pu.fa_sparse_tkm_idx >= 0) {
                                const ggml_tensor* tkm = cgraph->nodes[pu.fa_sparse_tkm_idx];
                                if (tkm && tkm->op == GGML_OP_TOP_K_MASK && tkm->src[0] && tkm->src[1] &&
                                    nd->src[1] && nd->src[1]->ne[1] >= 8 * tkm->src[1]->ne[0]) {
                                    fa_sp.base_mask = tkm->src[0];
                                    fa_sp.top_k = tkm->src[1];
                                    fa_sp_ptr = &fa_sp;
                                } else {
                                    uok = false;
                                }
                            }
                            if (pu.fa_sparse_tkm_idx < 0 || fa_sp_ptr != nullptr) {
                                uok = dispatch_f32_unit(st, nd, gate, fo, pu.fuse_umode,
                                                        pu.f32_g_nb1, pu.f32_g_nb2, pu.f32_g_nb3,
                                                        pu.f32_d_nb1, pu.f32_d_nb2, pu.f32_d_nb3, fa_sp_ptr);
                            }
                        } else if (pu.fuse_kind == 24) {
                            const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            const ggml_tensor* rn = (pu.f24_rope_idx >= 0) ? cgraph->nodes[pu.f24_rope_idx] : nullptr;
                            const ggml_tensor* sr = (pu.f24_set_rows_idx >= 0) ? cgraph->nodes[pu.f24_set_rows_idx] : nullptr;
                            const ggml_tensor* w_ = (pu.f24_mul_idx >= 0 && pu.f24_w_slot >= 0) ? cgraph->nodes[pu.f24_mul_idx]->src[pu.f24_w_slot] : nullptr;
                            uok = dispatch_f24_unit(st, nd, w_, rn, sr, fo);
                        } else if (pu.fuse_kind == FK_SSM_SCAN_CPY) {
                            const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            uok = dispatch_f56_dec_unit(st, nd, fo);
                        } else if (pu.fuse_kind == 11) {
                            const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            const ggml_tensor* q_ = nd->src[0];
                            const ggml_tensor* k_ = nd->src[1];
                            const ggml_tensor* v_ = nd->src[2];
                            const ggml_tensor* st_ = nd->src[5];
                            const uint32_t S_ = static_cast<uint32_t>(v_->ne[0]);
                            const uint32_t H_ = static_cast<uint32_t>(v_->ne[1]);
                            const uint32_t nt_ = static_cast<uint32_t>(v_->ne[2]);
                            const uint32_t ns_ = static_cast<uint32_t>(v_->ne[3]);
                            const uint32_t kda_ = (nd->src[3]->ne[0] == v_->ne[0]) ? 1u : 0u;
                            const uint32_t neq1_ = static_cast<uint32_t>(q_->ne[1]);
                            const uint32_t nek1_ = static_cast<uint32_t>(k_->ne[1]);
                            const uint32_t rq3_ = static_cast<uint32_t>(q_->ne[3] > 0 ? v_->ne[3] / q_->ne[3] : 1);
                            const uint32_t rk3_ = static_cast<uint32_t>(k_->ne[3] > 0 ? v_->ne[3] / k_->ne[3] : 1);
                            const uint32_t wgs_ph = (S_ == 128u) ? 8u : 4u;
                            const bool use_nt_ = (S_ == 128u) && !kda_ && kfd_gdn_use_nt(st_->data);
                            const uint32_t fm_ = (S_ == 128u) ? (kda_ ? 3u : 4u) : (kda_ ? 2u : 1u);
                            uok = launch_gdn_unified(runtime, ns_ * H_ * wgs_ph, 128,
                                q_, k_, v_, nd->src[3], nd->src[4], st_, nullptr, nullptr, nullptr, nullptr,
                                nd->data, fo->data, 0u, S_, H_, nt_, ns_, 1u, kda_, neq1_, nek1_, rq3_, rk3_,
                                0, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, use_nt_ ? 1u : 0u, fm_);
                        } else if (pu.fuse_kind == 20) {
                            const ggml_tensor* fo  = cgraph->nodes[pu.fuse_out_idx];
                            const ggml_tensor* fo2 = cgraph->nodes[pu.fuse_out2_idx];
                            const ggml_tensor* cf  = cgraph->nodes[pu.f20_conv_idx]->src[1];
                            const ggml_tensor* si_ = nd->src[0];
                            const ggml_tensor* qv_ = nd->src[1];
                            const uint32_t nr_ = static_cast<uint32_t>(nd->ne[1]);
                            const uint32_t nt_c = static_cast<uint32_t>(qv_->ne[0]);
                            const uint32_t ns_ = static_cast<uint32_t>(nd->ne[2]);
                            const uint64_t sd_nb2_ = (ns_ == 1u)
                                ? (static_cast<uint64_t>(nr_) * 12u)
                                : ((fo2->ne[0] == static_cast<int64_t>(3u) * nr_ && fo2->ne[1] == ns_) ? fo2->nb[1] : fo2->nb[2]);
                            if (nt_c == 1u) {
                                DecodeFusedOpArgs o;
                                o.p[0] = si_->data; o.p[1] = qv_->data; o.p[2] = cf->data; o.p[3] = nullptr;
                                o.d[0] = fo2->data; o.d[1] = fo->data;
                                o.op = 15u; o.u[0] = nr_; o.u[1] = ns_; o.u[2] = 1u;
                                o.s[0] = si_->nb[0]; o.s[1] = si_->nb[1]; o.s[2] = si_->nb[2];
                                o.s[3] = qv_->nb[1]; o.s[4] = qv_->nb[2];
                                o.s[5] = cf->nb[1];
                                o.s[6] = 4u; o.s[7] = 12u; o.s[8] = sd_nb2_;
                                o.s[9] = fo->nb[2];
                                uok = launch_decode_fused_op(runtime, grid_for(nr_, 64u), ns_, 1, 64, o);
                            } else {
                                if (pu.fuse_umode != 0) {
                                    uok = false;
                                } else {
                                    ArgBuf ca;
                                    ca.ptr(si_->data); ca.ptr(qv_->data); ca.ptr(cf->data); ca.ptr(nullptr);
                                    ca.ptr(fo2->data); ca.ptr(fo->data);
                                    ca.u32(nr_); ca.u32(nt_c); ca.u32(ns_); ca.u32(1u);
                                    ca.u64(si_->nb[1]); ca.u64(si_->nb[2]);
                                    ca.u64(qv_->nb[0]); ca.u64(qv_->nb[2]);
                                    ca.u64(cf->nb[1]); ca.u64(sd_nb2_);
                                    ca.u64(fo->nb[1]); ca.u64(fo->nb[2]);
                                    uok = launch_args_static(runtime, "k_concat_ssm_conv_bias_silu_f32",
                                                             grid_for(nr_ >> 2, 64u), grid_for(nt_c, 32u), ns_, 64, 1, 1, ca);
                                }
                            }
                        }
                        if (!uok || !runtime.finish_patch_range()) {
                            patch_ok = false;
                            break;
                        }
                    }
                    ctx->registry->patch_no_realloc = false;
                    runtime.end_patch();
                }
                if (patch_ok && cg.zip_epoch == ctx->registry->zip_epoch.load(std::memory_order_acquire)) {
                    bool rw_counts_ok = true;
                    for (uint32_t ui : param_dirty_units) {
                        const PatchableUnit& pu = cg.units[ui];
                        if (param_new_r_slice[ui].second != pu.read_cnt ||
                            param_new_w_slice[ui].second != pu.write_cnt) {
                            rw_counts_ok = false;
                            break;
                        }
                    }
                    const auto t_after_patch_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    uint64_t new_gen = 0;
                    if (!rw_counts_ok) {
                        cg.valid = false;
                    } else if (runtime.replay_patched(cg.pm4, cg.karg, param_patches, param_patch_bytes, cg.karg_gen, new_gen, cg.side_cap.pm4.empty() ? nullptr : &cg.side_cap)) {
                        // Sync cached snapshot metadata with the newly patched karg state
                        for (const auto& ch : param_changed_nodes) {
                            const ggml_tensor* t = cgraph->nodes[ch.node_idx];
                            cg.meta[static_cast<size_t>(ch.node_idx)].data = t->data;
                            cg.meta[static_cast<size_t>(ch.node_idx)].view_src_data = t->view_src ? t->view_src->data : nullptr;
                            ComputeSnap& cs_u = cg.comp[ch.comp_idx];
                            std::memcpy(cs_u.ne, t->ne, sizeof(cs_u.ne));
                            std::memcpy(cs_u.nb, t->nb, sizeof(cs_u.nb));
                            std::memcpy(cs_u.op_params, t->op_params, sizeof(cs_u.op_params));
                            uint32_t si_u = ch.src_begin;
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                const ggml_tensor* st = t->src[s];
                                if (!st) continue;
                                SrcSnap& ss_u = cg.srcs[si_u++];
                                ss_u.data = st->data;
                                std::memcpy(ss_u.ne, st->ne, sizeof(ss_u.ne));
                                std::memcpy(ss_u.nb, st->nb, sizeof(ss_u.nb));
                            }
                        }
                        // Also update non-compute VIEW node data pointers to stay in sync
                        for (int j = 0; j < cgraph->n_nodes; ++j) {
                            const ggml_tensor* t = cgraph->nodes[j];
                            if (!t) continue;
                            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                                t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                                t->op == GGML_OP_TRANSPOSE) {
                                cg.meta[static_cast<size_t>(j)].data = t->data;
                                cg.meta[static_cast<size_t>(j)].view_src_data = t->view_src ? t->view_src->data : nullptr;
                            }
                        }
                        // Update captured read/write slices for dirty units (same-size in-place; counts verified above)
                        for (uint32_t ui : param_dirty_units) {
                            PatchableUnit& pu = cg.units[ui];
                            for (uint32_t k_ = 0u; k_ < pu.read_cnt; ++k_) {
                                cg.unit_reads_cap[pu.read_off + k_] = param_new_r[param_new_r_slice[ui].first + k_];
                            }
                            for (uint32_t k_ = 0u; k_ < pu.write_cnt; ++k_) {
                                cg.unit_writes_cap[pu.write_off + k_] = param_new_w[param_new_w_slice[ui].first + k_];
                            }
                        }
                        cg.first_data = cg_first_data;
                        cg.last_data = cg_last_data;
                        cg.mall_kv_active_bytes = new_kv_active;
                        cg.karg_gen = new_gen;
                        cg.lru = ++replay_lru;
                        const auto t_before_fin_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (!runtime.finish()) {
                            std::fprintf(stderr, "ggml-kfd: param replay finish failed: %s\n", runtime.last_error().c_str());
                            { early_ret = GGML_STATUS_FAILED; return true; }
                        }
                        if (kfd_timing) {
                            const auto t_exit_r = std::chrono::steady_clock::now();
                            double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
                            double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin_r - t_enter).count();
                            double m_ms   = std::chrono::duration<double, std::milli>(t_after_match_r - t_enter).count();
                            double p_ms   = std::chrono::duration<double, std::milli>(t_after_patch_r - t_after_match_r).count();
                            double s_ms   = std::chrono::duration<double, std::milli>(t_before_fin_r - t_after_patch_r).count();
                            double gpu_ms = std::chrono::duration<double, std::milli>(t_exit_r - t_before_fin_r).count();
                            t_last_exit = t_exit_r;
                            std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms(m=%.3f,p=%.3f,s=%.3f) gpu=%.3fms tot=%.3fms%s [PARAM-REPLAY u=%zu p=%zu]\n",
                                         cgraph->n_nodes, cg.stat_bars, cg.stat_fbars, out_ms, enc_ms, m_ms, p_ms, s_ms, gpu_ms, out_ms + enc_ms + gpu_ms, t_tag,
                                         param_dirty_units.size(), param_patches.size());
                        }
                        { early_ret = GGML_STATUS_SUCCESS; return true; }
                    } else {
                        // replay_patched may have mutated cg.karg before failing; invalidate to avoid desync.
                        cg.valid = false;
                    }
                }
            }
        }
    }

    is_prefill_graph = false;
    if (cgraph->n_nodes >= 4) {
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                t->op == GGML_OP_MUL_MAT &&
                op_i32(t, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                (t->src[0] && t->src[0]->ne[0] >= 32 && t->src[0]->ne[1] >= 32) &&
                t->src[1] && t->src[1]->ne[1] >= 17) {
                is_prefill_graph = true;
                break;
            }
        }
    }
    const bool no_mega_gdn_pre = kfd_config().no_mega;
    if (!no_mega_gdn_pre && !is_prefill_graph) {
        ctx->registry->ensure_mega_sync_slot(0);
    }
    if (!is_prefill_graph && cgraph->n_nodes >= 2) {
        ctx->registry->ensure_moe_buf(8192u);
    }
    // WAVE-7B: Pre-pack HC_UP 4-row interleaved buffers BEFORE begin_capture() so PM4 replay never hangs!
    if (!is_prefill_graph && cgraph->n_nodes >= 2) {
        static thread_local std::vector<MemRange> pre_wr;
        pre_wr.clear();
        bool has_hc_pre = false;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                t->op == GGML_OP_DSV4_HC_PRE && op_i32(t, 1) != 0) { has_hc_pre = true; break; }
        }
        if (has_hc_pre) {
            pre_wr.reserve(static_cast<size_t>(cgraph->n_nodes));
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* t = cgraph->nodes[j];
                if (!t || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                const ggml_op op = t->op;
                if (op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW ||
                    op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) continue;
                const MemRange wr = tensor_range(t);
                if (wr.lo < wr.hi) pre_wr.push_back(wr);
                if (op == GGML_OP_SET_ROWS && t->src[2]) {
                    const MemRange wr2 = tensor_range(t->src[2]);
                    if (wr2.lo < wr2.hi) pre_wr.push_back(wr2);
                } else if (op == GGML_OP_SET || op == GGML_OP_ACC ||
                           op == GGML_OP_OPT_STEP_ADAMW || op == GGML_OP_OPT_STEP_SGD) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (t->src[s]) {
                            const MemRange wr2 = tensor_range(t->src[s]);
                            if (wr2.lo < wr2.hi) pre_wr.push_back(wr2);
                        }
                    }
                }
            }
            auto pre_is_written = [&](const ggml_tensor* a) -> bool {
                if (!a || !a->data || a->op != GGML_OP_NONE) return true;
                const MemRange ar = tensor_range(a);
                if (ar.lo >= ar.hi) return true;
                for (const auto& wr : pre_wr) {
                    if (ar.lo < wr.hi && wr.lo < ar.hi) return true;
                }
                return false;
            };
            bool hc_created = false;
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* hn = cgraph->nodes[j];
                if (!hn || (hn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    hn->op != GGML_OP_DSV4_HC_PRE || op_i32(hn, 1) == 0) continue;
                if (!hn->src[0] || !hn->src[1] || hn->src[0]->ne[1] != 4) continue;
                const ggml_tensor* mm = hn->src[1];
                while (mm && mm->op != GGML_OP_MUL_MAT && mm->view_src) mm = mm->view_src;
                if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) continue;
                const ggml_tensor* a = mm->src[0];
                if (a->ne[0] != 256 || a->ne[1] != hn->src[0]->ne[0] * 4) continue;
                const int64_t hc_m = mm->src[1]->ne[1];
                if (hc_m < 1 || hc_m > 8 || hn->src[0]->ne[2] != hc_m || a->ne[2] != 1 || a->ne[3] != 1) continue;
                if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_Q8_0) continue;
                if (pre_is_written(a)) continue;
                ctx->registry->ensure_hc_pack(a, hc_created);
            }
            if (hc_created) {
#if defined(__x86_64__) && defined(__AVX2__)
                _mm_sfence();
#endif
                runtime.mark_host_written();
            }
        }
    }

    // Build exact consumer counts for safe universal 2-op fusion (RMS_NORM+MUL, SILU+MUL, MUL_MAT(m=1)+ADD)
    const bool no_fuse = kfd_config().no_fuse;
    use_mask = 0u;

    n_nodes_g = cgraph->n_nodes;
    real_nodes.clear();
    if (static_cast<int>(real_nodes.capacity()) < n_nodes_g) real_nodes.reserve(n_nodes_g);
    next_real_arr.resize(static_cast<size_t>(n_nodes_g));

    if (!no_fuse && n_nodes_g >= 2) {
        size_t need = static_cast<size_t>(n_nodes_g) * 2u + 16u;
        size_t cap = 64u;
        while (cap < need) cap <<= 1;
        if (use_tbl.size() < cap) use_tbl.assign(cap, {nullptr, 0u, 0u});
        use_mask = static_cast<uint32_t>(use_tbl.size() - 1u);
        if (++use_gen == 0u) {
            for (auto& sl : use_tbl) sl.gen = 0u;
            use_gen = 1u;
        }
        auto add_use = [&](const ggml_tensor* k, uint32_t delta) {
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(k) >> 5) * 2654435761u) & use_mask;
            while (use_tbl[h].gen == use_gen && use_tbl[h].key != k) h = (h + 1u) & use_mask;
            if (use_tbl[h].gen != use_gen) { use_tbl[h] = {k, use_gen, delta}; }
            else { use_tbl[h].cnt += delta; }
        };
        for (int j = 0; j < n_nodes_g; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (!t || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (t->view_src) add_use(t->view_src, 2u);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = t->src[s];
                if (src && src->op != GGML_OP_NONE) add_use(src, 1u);
            }
            const ggml_op op = t->op;
            if (op != GGML_OP_NONE && op != GGML_OP_RESHAPE && op != GGML_OP_VIEW &&
                op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE &&
                t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
                real_nodes.push_back(j);
            }
        }
    } else {
        for (int j = 0; j < n_nodes_g; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (!t || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            const ggml_op op = t->op;
            if (op != GGML_OP_NONE && op != GGML_OP_RESHAPE && op != GGML_OP_VIEW &&
                op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE &&
                t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
                real_nodes.push_back(j);
            }
        }
    }
    cur_mall_kv_budget = (24ULL << 20);
    cur_mall_base_gdn_ws = 0;
    cur_mall_tier3_pinned_bytes = 0;
    cur_fa_node_indices.clear();
    {
        size_t decode_wbytes = 0;
        size_t spec_m8_wbytes = 0;
        size_t small_cached_wbytes = 0;
        size_t gdn_state_bytes = 0;
        size_t ssm_state_bytes = 0;
        size_t conv_state_bytes = 0;
        size_t kv_active_bytes = 0;
        struct MallCand { const void* ptr; size_t bytes; };
        static thread_local std::vector<MallCand> mall_cands;
        static thread_local std::vector<MallCand> small_cands;
        static thread_local std::vector<MallCand> gdn_cands;
        static thread_local std::vector<MallCand> kv_cands;
        mall_cands.clear();
        small_cands.clear();
        gdn_cands.clear();
        kv_cands.clear();
        auto eff_weight_bytes = [&](const ggml_tensor* w, size_t raw_wb) -> size_t {
            if (!w || !w->data || w->op != GGML_OP_NONE) return raw_wb;
            if (w->type == GGML_TYPE_BF16) {
                if (const auto hc = ctx->registry->find_hc_pack(w)) return hc->pack_bytes;
                if (const auto ze = ctx->registry->find_zip(w)) return ze->zip_bytes;
            } else if (w->type == GGML_TYPE_F16) {
                if (const auto ze = ctx->registry->find_zip_f16(w)) return ze->zip_bytes;
            } else if (w->type == GGML_TYPE_F32) {
                if (const auto ze = ctx->registry->find_zip_f32(w)) return ze->zip_bytes;
            } else if (w->type == GGML_TYPE_F8_E4M3) {
                if (const auto ze = ctx->registry->find_zip_fp8(w)) return ze->zip_bytes;
            }
            return raw_wb;
        };
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                t->src[1]->ne[1] == 1 && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1) {
                const size_t raw_wb = static_cast<size_t>(t->src[0]->ne[1]) * t->src[0]->nb[1];
                const size_t wb = eff_weight_bytes(t->src[0], raw_wb);
                decode_wbytes += wb;
                if (wb < (32ULL << 10)) {
                    if (t->src[0]->data) small_cands.push_back({t->src[0]->data, wb});
                } else if (t->src[0]->data && t->src[0]->op == GGML_OP_NONE) {
                    mall_cands.push_back({t->src[0]->data, wb});
                }
            } else if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                       t->src[1]->ne[1] >= 2 && t->src[1]->ne[1] <= 8 &&
                       t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1) {
                const size_t raw_wb = static_cast<size_t>(t->src[0]->ne[1]) * t->src[0]->nb[1];
                const size_t wb = eff_weight_bytes(t->src[0], raw_wb);
                spec_m8_wbytes += wb;
                if (wb < (32ULL << 10)) {
                    if (t->src[0]->data) small_cands.push_back({t->src[0]->data, wb});
                } else if (t->src[0]->data && t->src[0]->op == GGML_OP_NONE) {
                    mall_cands.push_back({t->src[0]->data, wb});
                }
            } else if (t->op == GGML_OP_MUL_MAT_ID && t->src[0] && t->src[2] &&
                       t->src[2]->ne[1] >= 1 && t->src[2]->ne[1] <= 8) {
                const size_t per_exp = static_cast<size_t>(t->src[0]->ne[1]) * t->src[0]->nb[1];
                const size_t active_exp = std::min<size_t>(static_cast<size_t>(t->src[0]->ne[2]),
                                                           static_cast<size_t>(t->src[2]->ne[0]) * static_cast<size_t>(t->src[2]->ne[1]));
                if (t->src[2]->ne[1] == 1) decode_wbytes += per_exp * active_exp;
                else spec_m8_wbytes += per_exp * active_exp;
                const size_t full_moe_b = per_exp * static_cast<size_t>(t->src[0]->ne[2]);
                if (t->src[0]->data && t->src[0]->op == GGML_OP_NONE &&
                    full_moe_b >= (32ULL << 10) && full_moe_b <= (8ULL << 20)) {
                    mall_cands.push_back({t->src[0]->data, full_moe_b});
                }
            } else if (t->op == GGML_OP_GATED_DELTA_NET && t->src[5]) {
                const size_t sb = ggml_nbytes(t->src[5]);
                if (t->src[5]->data && sb > 0) gdn_cands.push_back({t->src[5]->data, sb});
            } else if (t->op == GGML_OP_SSM_SCAN && t->src[0]) {
                ssm_state_bytes += ggml_nbytes(t->src[0]);
            } else if (t->op == GGML_OP_SSM_CONV && t->src[0]) {
                conv_state_bytes += ggml_nbytes(t->src[0]);
            } else if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] && t->src[2]) {
                cur_fa_node_indices.push_back(idx_r);
                const ggml_tensor* fk = t->src[1];
                const ggml_tensor* fv = t->src[2];
                const ggml_tensor* kv_rows = t->src[5];
                if (kv_rows && kv_rows->ne[0] <= 0) continue;
                const size_t n_cols = static_cast<size_t>(kv_rows ? kv_rows->ne[0] : fk->ne[1]);
                const size_t k_row_b = ggml_row_size(fk->type, fk->ne[0]);
                const size_t v_row_b = ggml_row_size(fv->type, fv->ne[0]);
                const size_t layer_kv = n_cols * k_row_b * static_cast<size_t>(fk->ne[2] * fk->ne[3])
                                      + n_cols * v_row_b * static_cast<size_t>(fv->ne[2] * fv->ne[3]);
                kv_active_bytes += layer_kv;
                if (const void* kroot = kfd_root_data(fk); kroot && layer_kv > 0) kv_cands.push_back({kroot, layer_kv});
            }
        }
        if (!small_cands.empty()) {
            std::sort(small_cands.begin(), small_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr < b.ptr; });
            small_cands.erase(std::unique(small_cands.begin(), small_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr == b.ptr; }), small_cands.end());
            for (const auto& sc : small_cands) small_cached_wbytes += sc.bytes;
        }
        if (!gdn_cands.empty()) {
            // Preserve layer order while deduplicating by pointer
            size_t gdn_u = 0u;
            for (size_t gi = 0u; gi < gdn_cands.size(); ++gi) {
                bool dup = false;
                for (size_t gj = 0u; gj < gdn_u; ++gj) {
                    if (gdn_cands[gj].ptr == gdn_cands[gi].ptr) { dup = true; break; }
                }
                if (!dup) {
                    gdn_cands[gdn_u++] = gdn_cands[gi];
                    gdn_state_bytes += gdn_cands[gi].bytes;
                }
            }
            gdn_cands.resize(gdn_u);
        }
        if (!kv_cands.empty()) {
            std::sort(kv_cands.begin(), kv_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr < b.ptr; });
            kv_cands.erase(std::unique(kv_cands.begin(), kv_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr == b.ptr; }), kv_cands.end());
        }
        const bool no_gdn_nt = kfd_config().no_gdn_nt;
        g_kv_active_bytes = kv_active_bytes;
        g_nt_ssm_large = (ssm_state_bytes > (24ULL << 20));
        const size_t ssm_res = g_nt_ssm_large ? (4ULL << 20) : ssm_state_bytes;
        const size_t conv_res = (conv_state_bytes > (8ULL << 20)) ? (4ULL << 20) : conv_state_bytes;
        const size_t act_res  = (3ULL << 20);
        const size_t base_ws  = act_res + ssm_res + conv_res + small_cached_wbytes;
        const size_t mall_cap = kfd_mall_budget_cap();
        const size_t gdn_ceiling = kfd_gdn_ceiling_cap(mall_cap);
        // Tier 1 (2x DRAM ROI: read+write state): GDN states capped at gdn_ceiling <= mall_cap
        const size_t kv_res_legacy = (kv_active_bytes > (24ULL << 20)) ? 0 : kv_active_bytes;
        const size_t gdn_fixed_ws  = kfd_kv_mall_pin_enabled() ? base_ws : (base_ws + kv_res_legacy);
        const size_t gdn_avail     = (gdn_ceiling > gdn_fixed_ws) ? (gdn_ceiling - gdn_fixed_ws) : 0;
        g_mall_pinned_ptrs.clear();
        size_t gdn_res = 0;
        if (no_gdn_nt || gdn_state_bytes <= gdn_avail) {
            g_nt_gdn_large = false;
            gdn_res = gdn_state_bytes;
        } else {
            g_nt_gdn_large = true;
            if (kfd_nt_enabled() && kfd_mall_pin_enabled()) {
                size_t gdn_pinned = 0;
                for (const auto& gc : gdn_cands) {
                    if (gdn_pinned + gc.bytes <= gdn_avail) {
                        g_mall_pinned_ptrs.push_back(gc.ptr);
                        gdn_pinned += gc.bytes;
                    }
                }
                gdn_res = gdn_pinned;
            }
        }
        // Tier 2 (1x DRAM ROI: hot KV cache slices): granular per-layer pinning inside 32 MiB MALL!
        size_t kv_res = 0;
        if (kfd_kv_mall_pin_enabled()) {
            const size_t rem_ws = ((26ULL << 20) > (base_ws + gdn_res)) ? ((26ULL << 20) - (base_ws + gdn_res)) : 0;
            const size_t kv_budget = std::min<size_t>(24ULL << 20, rem_ws);
            cur_mall_kv_budget = kv_budget;
            if (kv_active_bytes <= kv_budget) {
                g_kv_all_fit = true;
                kv_res = kv_active_bytes;
            } else {
                g_kv_all_fit = false;
                if (kfd_nt_enabled() && kfd_mall_pin_enabled() && !kv_cands.empty() && kv_budget > 0) {
                    // Pin smallest KV layers first (e.g., SWA / compact layers) for max 100%-hit layer residency
                    std::sort(kv_cands.begin(), kv_cands.end(),
                              [](const MallCand& a, const MallCand& b) {
                                  return (a.bytes != b.bytes) ? (a.bytes < b.bytes) : (a.ptr < b.ptr);
                              });
                    size_t kv_pinned = 0;
                    for (const auto& kc : kv_cands) {
                        if (kv_pinned + kc.bytes <= kv_budget) {
                            g_mall_pinned_ptrs.push_back(kc.ptr);
                            kv_pinned += kc.bytes;
                        }
                    }
                    kv_res = kv_pinned;
                }
            }
        } else {
            cur_mall_kv_budget = (24ULL << 20);
            g_kv_all_fit = (kv_active_bytes <= (24ULL << 20));
            kv_res = kv_res_legacy;
        }
        g_nt_graph_large = (decode_wbytes + kv_res + gdn_res + ssm_res + conv_res > (30ULL << 20));
        g_nt_m8_graph_large = (spec_m8_wbytes + kv_res + gdn_res + ssm_res + conv_res > (30ULL << 20));
        cur_mall_base_gdn_ws = base_ws + gdn_res;

        // Tier 3 (1x DRAM ROI: hot reusable weights — shared experts, Zip3c streams, small dense/MoE weights)
        // Skip Tier-3 weight pinning on GDN models (gdn_state_bytes > 0): 2x-ROI GDN recurrent states perform
        // better with uncontested MALL residence (#273: +0.54-0.87% on qwen4_q4 without hurting non-GDN models).
        if (kfd_nt_enabled() && kfd_mall_pin_enabled() && gdn_state_bytes == 0 && (g_nt_graph_large || g_nt_m8_graph_large)) {
            const size_t used_ws  = base_ws + gdn_res + kv_res;
            const size_t free_mall = ((26ULL << 20) > used_ws) ? ((26ULL << 20) - used_ws) : 0;
            const size_t avail_mall = std::min(mall_cap, free_mall);
            // Deduplicate candidates by weight pointer, then greedy knapsack by smallest 100%-hit tensors
            std::sort(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr < b.ptr; });
            mall_cands.erase(std::unique(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr == b.ptr; }), mall_cands.end());
            std::sort(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) {
                          return (a.bytes != b.bytes) ? (a.bytes < b.bytes) : (a.ptr < b.ptr);
                      });
            size_t pinned_bytes = 0;
            for (const auto& c : mall_cands) {
                if (pinned_bytes + c.bytes <= avail_mall) {
                    g_mall_pinned_ptrs.push_back(c.ptr);
                    pinned_bytes += c.bytes;
                }
            }
            cur_mall_tier3_pinned_bytes = pinned_bytes;
        }
        if (!g_mall_pinned_ptrs.empty()) {
            std::sort(g_mall_pinned_ptrs.begin(), g_mall_pinned_ptrs.end());
            g_mall_pinned_ptrs.erase(std::unique(g_mall_pinned_ptrs.begin(), g_mall_pinned_ptrs.end()),
                                     g_mall_pinned_ptrs.end());
        }
    }
    if (!is_prefill_graph) {
        for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
            auto& sl = ctx->registry->pack_slots[s];
            if (sl.buf.va && !sl.in_use && sl.bytes > (16ULL << 20)) {
                ctx->registry->retired_scratch.push_back(sl.buf);
                sl.buf = {};
                sl.bytes = 0;
                sl.cache.valid = false;
                sl.pin_uses = 0;
            }
        }
    }
    {
        int prev_r = -1;
        for (int idx_r : real_nodes) {
            if (prev_r >= 0) next_real_arr[prev_r] = idx_r;
            prev_r = idx_r;
        }
        if (prev_r >= 0) next_real_arr[prev_r] = -1;
    }

    // Build sorted + merged written byte-ranges for O(log K) read-only weight detection
    const bool no_mega_moe_pre = kfd_config().no_mega_moe;
    graph_written_ranges.reserve(real_nodes.size());
    for (int idx_r : real_nodes) {
        const ggml_tensor* t = cgraph->nodes[idx_r];
        if (!t) continue;
        const MemRange wr = tensor_range(t);
        if (wr.lo < wr.hi) graph_written_ranges.push_back(wr);
        if (t->op == GGML_OP_SET_ROWS && t->src[2]) {
            const MemRange wr2 = tensor_range(t->src[2]);
            if (wr2.lo < wr2.hi) graph_written_ranges.push_back(wr2);
        } else if (t->op == GGML_OP_SET || t->op == GGML_OP_ACC ||
                   t->op == GGML_OP_OPT_STEP_ADAMW || t->op == GGML_OP_OPT_STEP_SGD) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s]) {
                    const MemRange wr2 = tensor_range(t->src[s]);
                    if (wr2.lo < wr2.hi) graph_written_ranges.push_back(wr2);
                }
            }
        }
    }
    if (graph_written_ranges.size() > 1u) {
        std::sort(graph_written_ranges.begin(), graph_written_ranges.end(),
                  [](const MemRange& a, const MemRange& b) { return a.lo < b.lo; });
        size_t out_n = 0u;
        for (const auto& r : graph_written_ranges) {
            if (out_n > 0u && r.lo <= graph_written_ranges[out_n - 1u].hi) {
                if (r.hi > graph_written_ranges[out_n - 1u].hi) graph_written_ranges[out_n - 1u].hi = r.hi;
            } else {
                graph_written_ranges[out_n++] = r;
            }
        }
        graph_written_ranges.resize(out_n);
    }
    if (!kfd_zip_disabled() || KfdRegistry::soa_enabled() || ctx->registry->has_soa_overlap(0, UINTPTR_MAX)) {
        for (const auto& wr : graph_written_ranges) {
            ctx->registry->drop_soa_range(wr.lo, wr.hi);
        }
        if (KfdRegistry::soa_enabled() || ctx->registry->has_soa_overlap(0, UINTPTR_MAX)) {
            const bool no_wmma_soa = kfd_config().no_wmma;
            static thread_local std::vector<const ggml_tensor*> soa_cands;
            static thread_local std::vector<std::pair<MemRange, bool>> aos_reqs;
            soa_cands.clear();
            aos_reqs.clear();
            auto mark_aos = [&](const ggml_tensor* x, bool perm) {
                if (!x || !x->data) return;
                const MemRange xr = tensor_range(x);
                if (xr.lo < xr.hi) aos_reqs.push_back({xr, perm});
            };
            for (int idx_r : real_nodes) {
                const ggml_tensor* t = cgraph->nodes[idx_r];
                if (!t) continue;
                bool s0_soa_ok = false;
                if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] && !t->src[3] &&
                    op_i32(t, 1) == 0 && t->type == GGML_TYPE_F32 &&
                    KfdRegistry::soa_type_ok(t->src[0]->type) &&
                    t->src[0]->type != GGML_TYPE_Q8_0 &&
                    t->src[0]->op == GGML_OP_NONE && !st.is_tensor_written(t->src[0]) &&
                    t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                    t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1) {
                    const ggml_tensor* a = t->src[0];
                    const ggml_tensor* b = t->src[1];
                    const uint32_t k_ = static_cast<uint32_t>(a->ne[0]);
                    const uint32_t n_ = static_cast<uint32_t>(a->ne[1]);
                    const uint32_t m_ = static_cast<uint32_t>(b->ne[1]);
                    const bool b_al16 = (b->type == GGML_TYPE_F32 && b->nb[0] == 4u && aligned16(b->data));
                    const bool m1_ok = (m_ == 1u && !t->src[2] && b_al16 &&
                        ((a->type == GGML_TYPE_Q8_0 && (k_ & 31u) == 0u) ||
                         (a->type == GGML_TYPE_Q4_0 && (k_ & 31u) == 0u) ||
                         (a->type == GGML_TYPE_Q5_1 && (k_ & 31u) == 0u) ||
                         (a->type == GGML_TYPE_MXFP4 && (k_ & 31u) == 0u) ||
                         w12_mvq_type_ok(a->type, k_, n_, false)));
                    const bool m4_ok = (m_ >= 2u && m_ <= 8u && b_al16 && ((b->nb[1] | b->nb[2] | b->nb[3]) & 15u) == 0u &&
                        (((a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K ||
                           a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q5_1) &&
                          w14d_prec_ok(t) && w14d_type_ok(a->type, k_, false, false)) ||
                         (m_ <= 4u && a->type == GGML_TYPE_MXFP4 && (k_ & 31u) == 0u)));
                    const bool wmma_ok = (!no_wmma_soa && m_ >= 128u && n_ >= 128u && k_ >= 64u &&
                        b->type == GGML_TYPE_F32 && b->nb[0] == 4u &&
                        (ggml_prec_get_src(t, 0) == GGML_PREC_UNDEFINED || ggml_prec_get_src(t, 0) >= GGML_PREC_F16) &&
                        (ggml_prec_get_src(t, 1) == GGML_PREC_UNDEFINED || ggml_prec_get_src(t, 1) >= GGML_PREC_F16) &&
                        !(a->type == GGML_TYPE_Q8_0 && ((n_ + 127u) / 128u) * ((m_ + 255u) / 256u) <= 24u));
                    if (m1_ok || m4_ok || wmma_ok) {
                        s0_soa_ok = true;
                        if (KfdRegistry::soa_enabled()) soa_cands.push_back(a);
                    }
                } else if (t->op == GGML_OP_MUL_MAT_ID && t->src[0] && t->src[1] && t->src[2] &&
                           KfdRegistry::soa_type_ok(t->src[0]->type) &&
                           (moe_has_ded_glu_m1_wmma(t->src[0]->type) || moe_has_ded_dn_m1_wmma(t->src[0]->type)) &&
                           t->src[0]->op == GGML_OP_NONE && !st.is_tensor_written(t->src[0]) &&
                           t->src[0]->ne[3] == 1) {
                    const ggml_tensor* a = t->src[0];
                    const ggml_tensor* ids = t->src[2];
                    const uint32_t n_exp_ = static_cast<uint32_t>(a->ne[2]);
                    const uint32_t n_tok_ = static_cast<uint32_t>(ids->ne[1]);
                    const bool moe_m14_ok = (n_tok_ >= 1u && n_tok_ <= 8u) &&
                        (a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K ||
                         a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q5_1 || a->type == GGML_TYPE_MXFP4) &&
                        aligned16(t->src[1]->data) && ((t->src[1]->nb[1] | t->src[1]->nb[2]) & 15u) == 0u;
                    const bool moe_wmma_ok = (!no_wmma_soa && n_tok_ >= 8u);
                    if (n_exp_ > 0u && n_exp_ <= 512u && (moe_m14_ok || moe_wmma_ok) &&
                        t->src[1]->type == GGML_TYPE_F32 && t->src[1]->nb[0] == 4u &&
                        a->ne[1] >= 16 && (static_cast<uint32_t>(a->ne[1]) & (KfdRegistry::soa_panel_rows(a->type) - 1u)) == 0u &&
                        a->nb[1] == ggml_row_size(a->type, a->ne[0])) {
                        s0_soa_ok = true;
                        if (KfdRegistry::soa_enabled() && (a->type != GGML_TYPE_MXFP4 || moe_wmma_ok)) soa_cands.push_back(a);
                    }
                }
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor* sx = t->src[s];
                    if (!sx || !sx->data) continue;
                    if (s == 0 && s0_soa_ok) continue;
                    if (KfdRegistry::soa_type_ok(sx->type) && (sx->op == GGML_OP_NONE || sx->view_src != nullptr)) {
                        const bool perm = (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID);
                        mark_aos(sx, perm);
                    }
                }
            }
            for (const auto& ar : aos_reqs) {
                ctx->registry->restore_aos_range(ar.first.lo, ar.first.hi, ar.second);
            }
            if (KfdRegistry::soa_enabled() && !soa_cands.empty()) {
                // Skip CM64 repack on MXFP4 weights belonging to a gated MoE (gate+up pair sharing x & ids).
                std::unordered_set<const ggml_tensor*> glu_mxfp4_w;
                std::unordered_set<const ggml_tensor*> relu2_mxfp4_w;
                {
                    auto is_relu_op_m = [](auto&& self, const ggml_tensor* u, int dep) -> bool {
                        if (!u || dep > 4) return false;
                        if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_RELU) return true;
                        if ((u->op == GGML_OP_VIEW || u->op == GGML_OP_CONT) && u->src[0]) return self(self, u->src[0], dep + 1);
                        return false;
                    };
                    auto is_relu2_m = [&](auto&& self, const ggml_tensor* t, int dep) -> bool {
                        if (!t || dep > 4) return false;
                        if (is_relu_op_m(is_relu_op_m, t, dep)) return true;
                        if (t->op == GGML_OP_SQR && is_relu_op_m(is_relu_op_m, t->src[0], dep + 1)) return true;
                        if (t->op == GGML_OP_MUL && t->src[0] && t->src[1] && t->src[0] == t->src[1] &&
                            is_relu_op_m(is_relu_op_m, t->src[0], dep + 1)) return true;
                        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT) && t->src[0]) return self(self, t->src[0], dep + 1);
                        return false;
                    };
                    struct MmKey {
                        const ggml_tensor* x;
                        const ggml_tensor* ids;
                        bool operator==(const MmKey& o) const { return x == o.x && ids == o.ids; }
                    };
                    struct MmKeyHash {
                        size_t operator()(const MmKey& k) const {
                            return std::hash<const void*>{}(k.x) ^ (std::hash<const void*>{}(k.ids) * 0x9e3779b97f4a7c15ULL);
                        }
                    };
                    std::unordered_map<MmKey, const ggml_tensor*, MmKeyHash> seen_mmid;
                    for (int idx_r : real_nodes) {
                        const ggml_tensor* t = cgraph->nodes[idx_r];
                        if (!t || t->op != GGML_OP_MUL_MAT_ID || !t->src[0] || !t->src[1] || !t->src[2]) continue;
                        if (t->src[0]->type != GGML_TYPE_MXFP4) continue;
                        if (is_relu2_m(is_relu2_m, t->src[1], 0) &&
                            ((t->src[0]->ne[0] & 63) == 0) && ((t->src[0]->ne[1] & 255) == 0)) {
                            relu2_mxfp4_w.insert(t->src[0]);
                        }
                        const MmKey key{t->src[1], t->src[2]};
                        auto it = seen_mmid.find(key);
                        if (it == seen_mmid.end()) {
                            seen_mmid.emplace(key, t->src[0]);
                        } else if (it->second != t->src[0] &&
                                   it->second->ne[0] == t->src[0]->ne[0] &&
                                   it->second->ne[1] == t->src[0]->ne[1] &&
                                   it->second->ne[2] == t->src[0]->ne[2]) {
                            glu_mxfp4_w.insert(it->second);
                            glu_mxfp4_w.insert(t->src[0]);
                        }
                    }
                }
                for (const ggml_tensor* a : soa_cands) {
                    const MemRange ar = tensor_range(a);
                    bool blocked = false;
                    for (const auto& req : aos_reqs) {
                        if (ranges_overlap(ar, req.first)) { blocked = true; break; }
                    }
                    if (!blocked) {
                        const bool allow_cm64 = (glu_mxfp4_w.count(a) == 0u);
                        const bool allow_k2   = allow_cm64 && (relu2_mxfp4_w.count(a) != 0u) && KfdRegistry::mxfp4_k2_enabled();
                        ctx->registry->ensure_soa_tensor(a, true, allow_cm64, allow_k2);
                    }
                }
            }
        }
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (t && t->op == GGML_OP_TOP_K && t->src[0] &&
                t->src[0]->ne[0] >= 16384 && t->src[0]->ne[1] == 1 && t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                t->ne[0] >= 1 && t->ne[0] <= 2048) {
                ctx->registry->ensure_lmhead_topk_ws();
                break;
            }
        }
        bool zip_created = false;
        if (kfd_lmhead_2stage_enabled()) for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (!t || t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1] || t->src[2] || t->src[3]) continue;
            const ggml_tensor* a = t->src[0];
            const ggml_tensor* b = t->src[1];
            if (b->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32) continue;
            if (b->ne[1] < 1 || b->ne[1] > 16 || a->ne[1] < 65536 || a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) continue;
            if (a->type != GGML_TYPE_Q8_0 && a->type != GGML_TYPE_Q6_K &&
                a->type != GGML_TYPE_Q4_K && a->type != GGML_TYPE_BF16) continue;
            if (st.is_tensor_written(a)) continue;
            if (ctx->registry->ensure_lmhead_2bit(a, zip_created)) {
                ctx->registry->ensure_lmhead_cand_buf();
                ctx->registry->ensure_lmhead_topk_ws();
            }
        }
        if (!kfd_zip_disabled()) for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (!t) continue;
            if (t->op == GGML_OP_MUL_MAT) {
                const ggml_tensor* a = t->src[0];
                const ggml_tensor* b = t->src[1];
                if (!a || !b || t->src[3]) continue;
                if (b->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32) continue;
                if (b->ne[1] < 1 || b->ne[1] > 16 || a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) continue;
                if (st.is_tensor_written(a)) continue;
                if (!t->src[2] && a->type == GGML_TYPE_BF16) {
                    if (!ctx->registry->find_hc_pack(a).has_value()) {
                        ctx->registry->ensure_c11_bf16(a, zip_created, static_cast<uint32_t>(b->ne[1]));
                        ctx->registry->ensure_zip_bf16(a, zip_created);
                    }
                } else if (!t->src[2] && a->type == GGML_TYPE_F32 && !no_mega_moe_pre && a->ne[1] >= 8 && a->ne[1] <= 256) {
                    ctx->registry->ensure_f32_router_zip(a, zip_created);
                } else if (!t->src[2] && a->type == GGML_TYPE_F16) {
                    ctx->registry->ensure_zip_f16(a, zip_created);
                } else if (!t->src[2] && a->type == GGML_TYPE_F32 && a->ne[1] > 256) {
                    ctx->registry->ensure_zip_f32(a, zip_created);
                } else if (a->type == GGML_TYPE_F8_E4M3 &&
                           (!t->src[2] || t->src[2]->type == GGML_TYPE_F32)) {
                    ctx->registry->ensure_zip_fp8(a, zip_created);
                }
            }
        }
        if (zip_created) {
#if defined(__x86_64__) && defined(__AVX2__)
            _mm_sfence();
#endif
            runtime.mark_host_written();
        }
    }
    if (!no_mega_moe_pre) {
        if (!ctx->registry->mega_moe_sync_buf.va) {
            bool sync_created = false;
            ctx->registry->ensure_mega_moe_sync_slot(0, &sync_created);
            if (sync_created) runtime.mark_host_written();
        }
    }
    bool block_capture_for_rq = false;
    if (allow_replay && !is_prefill_graph && cgraph->n_nodes >= 4 &&
        ctx->registry->lmh_rq_adapting_cnt.load(std::memory_order_relaxed) != 0u) {
        for (int j = cgraph->n_nodes - 1; j >= 0; --j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] && t->src[0]->ne[1] >= 32768) {
                block_capture_for_rq = (t->ne[1] == 1);
                break;
            }
        }
    }
    cur_zip_epoch = ctx->registry->zip_epoch.load(std::memory_order_acquire);
    do_capture = allow_replay && !is_prefill_graph && cgraph->n_nodes >= 4 &&
                            !block_capture_for_rq && runtime.begin_capture();


    const bool no_prefill_gdn_l2 = kfd_config().no_prefill_gdn_l2;
    const bool no_gdn_pad_fuse   = kfd_config().no_gdn_pad_fuse;
    node_absorbed.assign(static_cast<size_t>(n_nodes_g), 0u);
    gdn_l2_map.assign(static_cast<size_t>(n_nodes_g), -1);
    gdn_l2_infos.clear();
    if (!no_fuse && real_nodes.size() >= 2u) {
        struct NodeIdxSlot { const ggml_tensor* key; uint32_t gen; int idx; };
        static thread_local std::vector<NodeIdxSlot> nidx_tbl;
        static thread_local uint32_t nidx_gen = 0u;
        size_t need_ni = real_nodes.size() * 2u + 16u;
        size_t cap_ni = 64u;
        while (cap_ni < need_ni) cap_ni <<= 1;
        if (nidx_tbl.size() < cap_ni) nidx_tbl.assign(cap_ni, {nullptr, 0u, -1});
        const uint32_t ni_mask = static_cast<uint32_t>(nidx_tbl.size() - 1u);
        if (++nidx_gen == 0u) { for (auto& s : nidx_tbl) s.gen = 0u; nidx_gen = 1u; }
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(t) >> 5) * 2654435761u) & ni_mask;
            while (nidx_tbl[h].gen == nidx_gen && nidx_tbl[h].key != t) h = (h + 1u) & ni_mask;
            nidx_tbl[h] = {t, nidx_gen, idx_r};
        }
        auto find_real_idx = [&](const ggml_tensor* t) -> int {
            if (!t) return -1;
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(t) >> 5) * 2654435761u) & ni_mask;
            while (nidx_tbl[h].gen == nidx_gen && nidx_tbl[h].key != t) h = (h + 1u) & ni_mask;
            return (nidx_tbl[h].gen == nidx_gen) ? nidx_tbl[h].idx : -1;
        };
        for (size_t ri0 = 0; ri0 < real_nodes.size(); ++ri0) {
            int idx_g = real_nodes[ri0];
            const ggml_tensor* g = cgraph->nodes[idx_g];
            if (!g || g->op != GGML_OP_GATED_DELTA_NET) continue;
            if (!g->src[0] || !g->src[1] || !g->src[2] || !g->src[3] || !g->src[4] || !g->src[5] || g->src[6] != nullptr) continue;
            if (op_i32(g, 0) != 1) continue;
            const int64_t gdn_nt = g->src[2]->ne[2];
            const int64_t gdn_ns = g->src[2]->ne[3];
            if (g->src[2]->ne[0] != 128 || g->src[3]->ne[0] == g->src[2]->ne[0]) continue; // S==128, non-KDA
            const bool allow_pure_l2 = (gdn_nt <= 4) || !no_prefill_gdn_l2;
            if (!allow_pure_l2 && no_gdn_pad_fuse) continue;
            if (g->src[0]->type != GGML_TYPE_F32 || g->src[1]->type != GGML_TYPE_F32 || g->src[2]->type != GGML_TYPE_F32) continue;
            if (g->src[0]->nb[0] != 4u || g->src[1]->nb[0] != 4u || g->src[2]->nb[0] != 4u) continue;
            if (!aligned16(g->src[2]->data) || !aligned16(g->src[5]->data) ||
                ((g->src[2]->nb[1] | g->src[2]->nb[2] | g->src[2]->nb[3]) & 15u) != 0u) continue;
            auto range_unclobbered = [&](int from_idx, int skip_a, int skip_b, const MemRange& r) -> bool {
                for (int k_ = next_real_arr[from_idx]; k_ >= 0 && k_ < idx_g; k_ = next_real_arr[k_]) {
                    if (k_ == skip_a || k_ == skip_b || node_absorbed[k_]) continue;
                    const ggml_tensor* kn = cgraph->nodes[k_];
                    if (ranges_overlap(tensor_range(kn), r)) return false;
                    if (kn->op == GGML_OP_SET_ROWS && kn->src[2] && ranges_overlap(tensor_range(kn->src[2]), r)) return false;
                    if (kn->op == GGML_OP_SET || kn->op == GGML_OP_ACC) {
                        for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                            if (kn->src[s_] && ranges_overlap(tensor_range(kn->src[s_]), r)) return false;
                        }
                    }
                    if (kn->op == GGML_OP_OPT_STEP_ADAMW || kn->op == GGML_OP_OPT_STEP_SGD) return false;
                }
                return true;
            };
            auto try_l2 = [&](const ggml_tensor* inp, const ggml_tensor*& raw_out, float& eps_out, float& sc_out,
                              size_t (&nb_out)[4], bool& use_nb_out, int& m_a, int& m_b,
                              uint32_t expected_r4d, bool& strided_4d_out) -> bool {
                use_nb_out = false;
                strided_4d_out = false;
                const ggml_tensor* prod = inp;
                while (prod && prod->view_src &&
                       (prod->op == GGML_OP_VIEW || prod->op == GGML_OP_RESHAPE ||
                        prod->op == GGML_OP_PERMUTE || prod->op == GGML_OP_TRANSPOSE ||
                        prod->op == GGML_OP_NONE)) {
                    if (prod->data != prod->view_src->data || prod->nb[0] != 4u || prod->ne[0] != 128 ||
                        ggml_nelements(prod) != ggml_nelements(prod->view_src)) return false;
                    prod = prod->view_src;
                }
                int idx_p = find_real_idx(prod);
                if (idx_p < 0 || idx_p >= idx_g || node_absorbed[idx_p]) return false;
                const ggml_tensor* rms = nullptr;
                int idx_rms = -1;
                float sc = 1.0f;
                if (prod->op == GGML_OP_SCALE && prod->src[0] && op_f32(prod, 1) == 0.0f && op_f32(prod, 0) != 0.0f) {
                    rms = prod->src[0];
                    idx_rms = find_real_idx(rms);
                    if (idx_rms < 0 || idx_rms >= idx_p || node_absorbed[idx_rms] ||
                        (rms->op != GGML_OP_RMS_NORM && rms->op != GGML_OP_L2_NORM)) return false;
                    if (!st.can_skip_producer(rms) || !st.is_dead_outside(prod, idx_p + 1, idx_g)) return false;
                    sc = op_f32(prod, 0);
                    m_a = idx_rms; m_b = idx_p;
                } else if (prod->op == GGML_OP_RMS_NORM || prod->op == GGML_OP_L2_NORM) {
                    rms = prod; idx_rms = idx_p;
                    if (!st.is_dead_outside(rms, idx_rms + 1, idx_g)) return false;
                    sc = 1.0f;
                    m_a = idx_rms; m_b = -1;
                } else {
                    return false;
                }
                const ggml_tensor* raw = rms->src[0];
                if (!raw || raw->type != GGML_TYPE_F32 || raw->ne[0] != 128 || raw->nb[0] != 4u) return false;
                if (!aligned16(raw->data) || !ggml_are_same_shape(raw, prod)) return false;
                bool cand_use_nb = false;
                bool cand_strided_4d = false;
                size_t cand_nb[4] = {0, 0, 0, 0};
                const bool same_lay = ggml_are_same_shape(inp, prod) &&
                                      inp->nb[0] == prod->nb[0] && inp->nb[1] == prod->nb[1] &&
                                      inp->nb[2] == prod->nb[2] && inp->nb[3] == prod->nb[3];
                if (same_lay) {
                    if (((raw->nb[1] | raw->nb[2] | raw->nb[3]) & 15u) != 0u) return false;
                    cand_nb[0] = raw->nb[0]; cand_nb[1] = raw->nb[1];
                    cand_nb[2] = raw->nb[2]; cand_nb[3] = raw->nb[3];
                    cand_use_nb = false;
                } else {
                    if (!ggml_is_contiguous(prod)) return false;
                    if (ggml_is_contiguous(raw)) {
                        if (((inp->nb[1] | inp->nb[2] | inp->nb[3]) & 15u) != 0u) return false;
                        cand_nb[0] = inp->nb[0]; cand_nb[1] = inp->nb[1];
                        cand_nb[2] = inp->nb[2]; cand_nb[3] = inp->nb[3];
                        cand_use_nb = true;
                    } else if (expected_r4d >= 2u && gdn_ns == 1 && ggml_is_contiguous(inp) &&
                               inp->ne[0] == 128 && inp->ne[1] == prod->ne[1] && inp->ne[3] == 1 &&
                               prod->ne[2] == static_cast<int64_t>(expected_r4d) &&
                               prod->ne[2] * prod->ne[3] == inp->ne[2] &&
                               ((raw->nb[1] | raw->nb[2] | raw->nb[3]) & 15u) == 0u) {
                        // 4D r-stepped view [128, H_k, r, nt_tok] flattened via RESHAPE to [128, H_k, r*nt_tok, 1]
                        cand_nb[0] = 4u; cand_nb[1] = raw->nb[1];
                        cand_nb[2] = raw->nb[2]; cand_nb[3] = raw->nb[3];
                        cand_use_nb = true;
                        cand_strided_4d = (raw->nb[3] != static_cast<size_t>(expected_r4d) * raw->nb[2]);
                    } else {
                        // Map pure dim-1/2/3 axis permutation of contiguous prod onto strided raw
                        bool used_p[4] = {true, false, false, false};
                        cand_nb[0] = 4u;
                        for (int d_ = 1; d_ < 4; ++d_) {
                            int match_p = -1;
                            for (int p_ = 1; p_ < 4; ++p_) {
                                if (used_p[p_]) continue;
                                if (inp->ne[d_] == prod->ne[p_] &&
                                    (inp->ne[d_] == 1 || inp->nb[d_] == prod->nb[p_])) {
                                    match_p = p_; break;
                                }
                            }
                            if (match_p < 0) return false;
                            used_p[match_p] = true;
                            cand_nb[d_] = raw->nb[match_p];
                        }
                        if (((cand_nb[1] | cand_nb[2] | cand_nb[3]) & 15u) != 0u) return false;
                        cand_use_nb = true;
                    }
                }
                if (!range_unclobbered(idx_rms, m_b, -1, tensor_range(raw))) return false;
                if (!range_unclobbered(idx_p, -1, -1, tensor_range(inp))) return false;
                nb_out[0] = cand_nb[0]; nb_out[1] = cand_nb[1];
                nb_out[2] = cand_nb[2]; nb_out[3] = cand_nb[3];
                use_nb_out = cand_use_nb;
                strided_4d_out = cand_strided_4d;
                raw_out = raw;
                if (rms->op == GGML_OP_L2_NORM) {
                    const float raw_eps = op_f32(rms, 0);
                    if (!(raw_eps > 0.0f)) return false;
                    eps_out = -raw_eps;
                    sc_out  = sc * 0.08838834764831845f; // 1 / sqrt(128)
                } else {
                    const float raw_eps = op_f32(rms, 0);
                    if (!(raw_eps >= 0.0f)) return false;
                    eps_out = raw_eps;
                    sc_out  = sc;
                }
                return true;
            };
            GdnL2Info info;
            int qa = -1, qb = -1, q_pad_idx = -1;
            int ka = -1, kb = -1;
            int v_pad_idx = -1;
            bool ok_q = false, ok_k = false, ok_v = false;

            // Wave 6: Match Q = PAD_EXT(dim2 left: r-1) [+ optional RMS_NORM/L2_NORM [+ SCALE]] -> RESHAPE -> GDN
            if (!no_gdn_pad_fuse && gdn_ns == 1 && ggml_is_contiguous(g->src[0])) {
                const ggml_tensor* qp = g->src[0];
                while (qp && qp->view_src && qp->op != GGML_OP_PAD) {
                    if (qp->data != qp->view_src->data || qp->nb[0] != 4u || qp->ne[0] != 128 ||
                        ggml_nelements(qp) != ggml_nelements(qp->view_src)) { qp = nullptr; break; }
                    qp = qp->view_src;
                }
                int idx_qp = find_real_idx(qp);
                if (qp && idx_qp >= 0 && idx_qp < idx_g && !node_absorbed[idx_qp] &&
                    qp->op == GGML_OP_PAD && qp->src[0] &&
                    op_i32(qp, 0) == 0 && op_i32(qp, 1) == 0 &&
                    op_i32(qp, 2) == 0 && op_i32(qp, 3) == 0 &&
                    op_i32(qp, 4) >= 1 && op_i32(qp, 4) <= 14 && op_i32(qp, 5) == 0 &&
                    op_i32(qp, 6) == 0 && op_i32(qp, 7) == 0 && op_i32(qp, 8) == 0 &&
                    qp->src[0]->type == GGML_TYPE_F32 && qp->src[0]->nb[0] == 4u &&
                    qp->src[0]->ne[0] == 128 && qp->src[0]->ne[1] == g->src[0]->ne[1] &&
                    qp->src[0]->ne[2] == 1 &&
                    qp->ne[2] * qp->ne[3] == g->src[0]->ne[2] &&
                    st.is_dead_outside(qp, idx_qp + 1, idx_g)) {
                    const uint32_t r_q = static_cast<uint32_t>(op_i32(qp, 4) + 1);
                    const ggml_tensor* q_pre = qp->src[0];
                    // Try absorbing RMS_NORM/L2_NORM [+ SCALE] before Q PAD as well!
                    int idx_qpre = find_real_idx(q_pre);
                    bool matched_q_l2 = false;
                    if (idx_qpre >= 0 && idx_qpre < idx_qp && !node_absorbed[idx_qpre]) {
                        const ggml_tensor* q_rms = nullptr;
                        int idx_qrms = -1;
                        float q_sc_v = 1.0f;
                        int cand_qa = -1, cand_qb = -1;
                        if (q_pre->op == GGML_OP_SCALE && q_pre->src[0] && op_f32(q_pre, 1) == 0.0f && op_f32(q_pre, 0) != 0.0f) {
                            q_rms = q_pre->src[0];
                            idx_qrms = find_real_idx(q_rms);
                            if (idx_qrms >= 0 && idx_qrms < idx_qpre && !node_absorbed[idx_qrms] &&
                                (q_rms->op == GGML_OP_RMS_NORM || q_rms->op == GGML_OP_L2_NORM) &&
                                st.can_skip_producer(q_rms) && st.is_dead_outside(q_pre, idx_qpre + 1, idx_g)) {
                                q_sc_v = op_f32(q_pre, 0);
                                cand_qa = idx_qrms; cand_qb = idx_qpre;
                            } else {
                                q_rms = nullptr;
                            }
                        } else if ((q_pre->op == GGML_OP_RMS_NORM || q_pre->op == GGML_OP_L2_NORM) &&
                                   st.is_dead_outside(q_pre, idx_qpre + 1, idx_g)) {
                            q_rms = q_pre; idx_qrms = idx_qpre;
                            cand_qa = idx_qrms; cand_qb = -1;
                        }
                        const float raw_q_eps = q_rms ? op_f32(q_rms, 0) : 0.0f;
                        const bool q_eps_ok = q_rms && ((q_rms->op == GGML_OP_L2_NORM) ? (raw_q_eps > 0.0f) : (raw_q_eps >= 0.0f));
                        if (q_eps_ok && q_rms->src[0] && q_rms->src[0]->type == GGML_TYPE_F32 &&
                            q_rms->src[0]->nb[0] == 4u && ggml_are_same_shape(q_rms->src[0], q_pre) &&
                            aligned16(q_rms->src[0]->data) &&
                            ((q_rms->src[0]->nb[1] | q_rms->src[0]->nb[3]) & 15u) == 0u &&
                            range_unclobbered(idx_qrms, cand_qb, idx_qp, tensor_range(q_rms->src[0]))) {
                            const ggml_tensor* q_r = q_rms->src[0];
                            info.q_raw = q_r;
                            if (q_rms->op == GGML_OP_L2_NORM) {
                                info.q_eps = -raw_q_eps;
                                info.q_sc  = q_sc_v * 0.08838834764831845f;
                            } else {
                                info.q_eps = raw_q_eps;
                                info.q_sc  = q_sc_v;
                            }
                            info.q_nb[0] = 4u; info.q_nb[1] = q_r->nb[1];
                            info.q_nb[2] = q_r->nb[3]; info.q_nb[3] = 0u; // token stride in q_nb2!
                            info.q_use_nb = true;
                            info.q_pad_r = r_q;
                            qa = cand_qa; qb = cand_qb; q_pad_idx = idx_qp;
                            ok_q = true; matched_q_l2 = true;
                        }
                    }
                    if (!matched_q_l2 && aligned16(q_pre->data) &&
                        ((q_pre->nb[1] | q_pre->nb[3]) & 15u) == 0u &&
                        range_unclobbered(idx_qp, -1, -1, tensor_range(q_pre))) {
                        info.q_raw = q_pre;
                        info.q_eps = 0.0f; info.q_sc = 0.0f;
                        info.q_nb[0] = 4u; info.q_nb[1] = q_pre->nb[1];
                        info.q_nb[2] = q_pre->nb[3]; info.q_nb[3] = 0u;
                        info.q_use_nb = true;
                        info.q_pad_r = r_q;
                        q_pad_idx = idx_qp;
                        ok_q = true;
                    }
                }
            }
            if (!ok_q && allow_pure_l2) {
                bool dummy_k4d = false;
                ok_q = try_l2(g->src[0], info.q_raw, info.q_eps, info.q_sc, info.q_nb, info.q_use_nb, qa, qb, 0u, dummy_k4d);
            }

            // Match K (supports both normal L2-norm and 4D r-stepped view when q_pad_r >= 2!)
            if (allow_pure_l2 || info.q_pad_r >= 2u) {
                ok_k = try_l2(g->src[1], info.k_raw, info.k_eps, info.k_sc, info.k_nb, info.k_use_nb,
                              ka, kb, info.q_pad_r, info.k_strided_4d);
            }
            if (ok_q && ok_k &&
                ((qa >= 0 && (qa == ka || qa == kb)) ||
                 (qb >= 0 && (qb == ka || qb == kb)))) {
                ok_k = false; info.k_raw = nullptr; info.k_eps = 0.0f; info.k_sc = 0.0f;
                info.k_use_nb = false; info.k_strided_4d = false; ka = -1; kb = -1;
            }

            // Wave 6: Match V = PAD(dim0 right: v_valid -> 128) -> RESHAPE -> GDN
            if (!no_gdn_pad_fuse && ggml_is_contiguous(g->src[2])) {
                const ggml_tensor* vp = g->src[2];
                while (vp && vp->view_src && vp->op != GGML_OP_PAD) {
                    if (vp->data != vp->view_src->data || vp->nb[0] != 4u || vp->ne[0] != 128 ||
                        ggml_nelements(vp) != ggml_nelements(vp->view_src)) { vp = nullptr; break; }
                    vp = vp->view_src;
                }
                int idx_vp = find_real_idx(vp);
                if (vp && idx_vp >= 0 && idx_vp < idx_g && !node_absorbed[idx_vp] &&
                    vp->op == GGML_OP_PAD && vp->src[0] &&
                    op_i32(vp, 0) == 0 && op_i32(vp, 1) > 0 &&
                    op_i32(vp, 2) == 0 && op_i32(vp, 3) == 0 &&
                    op_i32(vp, 4) == 0 && op_i32(vp, 5) == 0 &&
                    op_i32(vp, 6) == 0 && op_i32(vp, 7) == 0 && op_i32(vp, 8) == 0 &&
                    vp->src[0]->type == GGML_TYPE_F32 && vp->src[0]->nb[0] == 4u &&
                    vp->src[0]->ne[0] > 0 && vp->src[0]->ne[0] < 128 &&
                    (static_cast<uint32_t>(vp->src[0]->ne[0]) & 15u) == 0u &&
                    vp->src[0]->ne[1] == g->src[2]->ne[1] &&
                    aligned16(vp->src[0]->data) &&
                    ((vp->src[0]->nb[1] | vp->src[0]->nb[2] | vp->src[0]->nb[3]) & 15u) == 0u &&
                    st.is_dead_outside(vp, idx_vp + 1, idx_g) &&
                    range_unclobbered(idx_vp, -1, -1, tensor_range(vp->src[0]))) {
                    const ggml_tensor* vr = vp->src[0];
                    const bool v_same_3d = (vr->ne[2] == g->src[2]->ne[2] && vr->ne[3] == g->src[2]->ne[3]);
                    const bool v_4d_r    = (!v_same_3d && gdn_ns == 1 && info.q_pad_r >= 2u &&
                                            vr->ne[2] == static_cast<int64_t>(info.q_pad_r) &&
                                            vr->ne[2] * vr->ne[3] == g->src[2]->ne[2]);
                    if (v_same_3d || v_4d_r) {
                        info.v_raw = vr;
                        info.v_nb[0] = 4u; info.v_nb[1] = vr->nb[1];
                        info.v_nb[2] = vr->nb[2]; info.v_nb[3] = vr->nb[3];
                        info.v_use_nb = true;
                        info.v_valid = static_cast<uint32_t>(vr->ne[0]);
                        info.v_strided_4d = v_4d_r && (vr->nb[3] != static_cast<size_t>(info.q_pad_r) * vr->nb[2]);
                        v_pad_idx = idx_vp;
                        ok_v = true;
                    }
                }
            }

            if (ok_q || ok_k || ok_v) {
                const ggml_tensor* raws_chk[3] = {
                    ok_q ? info.q_raw : nullptr,
                    ok_k ? info.k_raw : nullptr,
                    ok_v ? info.v_raw : nullptr
                };
                const int abs_chk[6] = {
                    ok_q ? qa : -1, ok_q ? qb : -1, ok_q ? q_pad_idx : -1,
                    ok_k ? ka : -1, ok_k ? kb : -1, ok_v ? v_pad_idx : -1
                };
                bool cross_hazard = false;
                for (int ri_h = 0; ri_h < 3 && !cross_hazard; ++ri_h) {
                    const ggml_tensor* rt = raws_chk[ri_h];
                    if (!rt) continue;
                    const MemRange rr = tensor_range(rt);
                    for (int ai_h = 0; ai_h < 6; ++ai_h) {
                        const int ai = abs_chk[ai_h];
                        if (ai < 0) continue;
                        const ggml_tensor* at = cgraph->nodes[ai];
                        if (at && (rt == at || ranges_overlap(rr, tensor_range(at)))) {
                            cross_hazard = true;
                            break;
                        }
                    }
                }
                if (cross_hazard) { ok_q = false; ok_k = false; ok_v = false; }
            }
            if ((ok_q || ok_k || ok_v) && (allow_pure_l2 || info.v_valid > 0u || info.q_pad_r >= 2u)) {
                // Verify all 3 inputs are aligned16 for k_gated_delta_net_fast
                const ggml_tensor* qe = ok_q ? info.q_raw : g->src[0];
                const ggml_tensor* ke = ok_k ? info.k_raw : g->src[1];
                const ggml_tensor* ve = ok_v ? info.v_raw : g->src[2];
                const size_t qnb_or = ok_q ? (info.q_nb[1] | info.q_nb[2] | info.q_nb[3])
                                           : (qe->nb[1] | qe->nb[2] | qe->nb[3]);
                const size_t knb_or = ok_k ? (info.k_nb[1] | info.k_nb[2] | info.k_nb[3])
                                           : (ke->nb[1] | ke->nb[2] | ke->nb[3]);
                const size_t vnb_or = ok_v ? (info.v_nb[1] | info.v_nb[2] | info.v_nb[3])
                                           : (ve->nb[1] | ve->nb[2] | ve->nb[3]);
                if (aligned16(qe->data) && aligned16(ke->data) && aligned16(ve->data) &&
                    ((qnb_or | knb_or | vnb_or) & 15u) == 0u) {
                    // Check if out_part [0, 128*H*nt*ns*4) is only read in [0..v_valid) and/or (t % r == r-1)
                    if ((info.v_valid > 0u || info.q_pad_r >= 2u) && !(g->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const uint64_t H_g = static_cast<uint64_t>(g->src[2]->ne[1]);
                        const uintptr_t g_base = reinterpret_cast<uintptr_t>(g->data);
                        const uintptr_t out_end = g_base + 128ULL * H_g * static_cast<uint64_t>(gdn_nt) * static_cast<uint64_t>(gdn_ns) * 4ULL;
                        bool ov_ok = (info.v_valid > 0u);
                        bool oq_ok = (info.q_pad_r >= 2u && gdn_ns == 1);
                        const uint64_t step_b = 128ULL * H_g * 4ULL;
                        const uint64_t tok_b  = static_cast<uint64_t>(info.q_pad_r) * step_b;
                        const uint64_t want_qoff = static_cast<uint64_t>(info.q_pad_r > 0u ? (info.q_pad_r - 1u) : 0u) * step_b;
                        // Reject if any view of g overlapping out_part is flagged OUTPUT
                        for (int ni_ = idx_g + 1; ni_ < n_nodes_g && (ov_ok || oq_ok); ++ni_) {
                            const ggml_tensor* ct = cgraph->nodes[ni_];
                            if (!ct) continue;
                            if ((ct->flags & GGML_TENSOR_FLAG_OUTPUT) && ct->view_src) {
                                const ggml_tensor* anc = ct->view_src;
                                int hops = 0;
                                while (anc && anc != g && anc->view_src && hops < 64) { anc = anc->view_src; ++hops; }
                                if (anc != g && anc && anc->view_src) { ov_ok = false; oq_ok = false; }
                                else if (anc == g) {
                                    const MemRange rc = tensor_range(ct);
                                    if (rc.lo < out_end && g_base < rc.hi) { ov_ok = false; oq_ok = false; }
                                }
                            }
                        }
                        for (size_t ri_c = ri0 + 1u; ri_c < real_nodes.size() && (ov_ok || oq_ok); ++ri_c) {
                            const int ck = real_nodes[ri_c];
                            if (node_absorbed[ck]) continue;
                            const ggml_tensor* cn = cgraph->nodes[ck];
                            if (!cn) continue;
                            for (int s_ = 0; s_ < GGML_MAX_SRC && (ov_ok || oq_ok); ++s_) {
                                const ggml_tensor* st = cn->src[s_];
                                if (!st) continue;
                                const ggml_tensor* anc = st;
                                int hops = 0;
                                while (anc && anc != g && anc->view_src && hops < 64) { anc = anc->view_src; ++hops; }
                                if (anc != g && anc && anc->view_src) { ov_ok = false; oq_ok = false; continue; }
                                if (anc != g) continue;
                                const MemRange rs = tensor_range(st);
                                if (!(rs.lo < out_end && g_base < rs.hi)) continue; // e.g. new_state view
                                const uint64_t off_b = rs.lo - g_base;
                                if (ov_ok) {
                                    if (st->nb[0] != 4u || st->ne[0] > static_cast<int64_t>(info.v_valid) ||
                                        (off_b % 512ULL) != 0ULL ||
                                        (st->nb[1] % 512ULL) != 0ULL || (st->nb[2] % 512ULL) != 0ULL || (st->nb[3] % 512ULL) != 0ULL) {
                                        ov_ok = false;
                                    }
                                }
                                if (oq_ok) {
                                    if (st->nb[0] != 4u || st->ne[3] != 1 ||
                                        st->ne[0] > 128 || st->ne[1] > static_cast<int64_t>(H_g) ||
                                        st->ne[2] > gdn_nt / static_cast<int64_t>(info.q_pad_r) ||
                                        off_b != want_qoff || st->nb[1] != 512ULL || st->nb[2] != tok_b) {
                                        oq_ok = false;
                                    }
                                }
                            }
                        }
                        info.out_v_only = ov_ok;
                        info.out_q_only = oq_ok;
                    }
                    if (ok_q) {
                        if (qa >= 0) node_absorbed[qa] = 1u;
                        if (qb >= 0) node_absorbed[qb] = 1u;
                        if (q_pad_idx >= 0) node_absorbed[q_pad_idx] = 1u;
                    }
                    if (ok_k) {
                        if (ka >= 0) node_absorbed[ka] = 1u;
                        if (kb >= 0) node_absorbed[kb] = 1u;
                    }
                    if (ok_v && v_pad_idx >= 0) node_absorbed[v_pad_idx] = 1u;
                    gdn_l2_map[idx_g] = static_cast<int>(gdn_l2_infos.size());
                    gdn_l2_infos.push_back(info);
                }
            }
        }
    }



    return false;
}

} // namespace graph_impl
} // namespace kfd_backend
