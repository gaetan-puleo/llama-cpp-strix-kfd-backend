#include "kfd_internal.h"

namespace kfd_backend {

ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    KfdBackend* ctx = backend_from(backend);
    if (!ctx || !ctx->registry || !cgraph) return GGML_STATUS_FAILED;
    if (!ctx->registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", ctx->registry->error.c_str());
        return GGML_STATUS_FAILED;
    }
    KfdRuntime& runtime = ctx->registry->runtime;
    KfdRuntime::BatchGuard batch_guard(runtime);
    static const bool kfd_timing = std::getenv("GGML_KFD_TIMING") != nullptr;
    static const char* kfd_ts_env = std::getenv("GGML_KFD_TS");
    static const int kfd_ts_target = kfd_ts_env ? (std::atoi(kfd_ts_env) > 1 ? std::atoi(kfd_ts_env) : 4) : -1;
    static thread_local int ts_graph_num = 0;
    static thread_local std::vector<TsRec> ts_recs;
    const bool do_ts = (kfd_ts_target >= 0) && (ts_graph_num == kfd_ts_target);
    ++ts_graph_num;
    struct TsScopeGuard {
        bool active;
        ~TsScopeGuard() {
            if (active) { g_ts_recs = nullptr; g_ts_va = 0; }
        }
    } ts_scope_guard{do_ts};
    if (do_ts) {
        if (!ctx->registry->hw_ts_buf.va) ctx->registry->hw_ts_buf = runtime.alloc(8192u * 8u, true);
        ts_recs.clear(); ts_recs.reserve(4096);
        g_ts_recs = &ts_recs; g_ts_va = ctx->registry->hw_ts_buf.va; g_ts_idx = 0u;
    }
    const auto t_enter = (kfd_timing || do_ts) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    static thread_local auto t_last_exit = std::chrono::steady_clock::now();
    uint32_t stat_barriers = 0u;
    uint32_t stat_flush_barriers = 0u;
    uint32_t stat_fuse[64] = {};
    uint32_t stat_op[128] = {};
    // Host-side tensor writes may have modified GTT memory.
    if (!runtime.mark_host_written()) {
        std::fprintf(stderr, "ggml-kfd: cache invalidation failed: %s\n", runtime.last_error().c_str());
        return GGML_STATUS_FAILED;
    }

    static const bool strict_barrier = std::getenv("GGML_KFD_STRICT_BARRIER") != nullptr;
    static const bool no_sched = std::getenv("GGML_KFD_NO_SCHED") != nullptr;
    static const bool kfd_trace = std::getenv("GGML_KFD_TRACE") != nullptr;
    if (__builtin_expect(kfd_trace, 0)) std::fprintf(stderr, "[kfd] graph nodes=%d\n", cgraph->n_nodes);

    struct TypeMetaCache {
        uint16_t blk[64];
        uint16_t sz[64];
        TypeMetaCache() {
            for (int t = 0; t < 64; ++t) {
                if (t < GGML_TYPE_COUNT) {
                    blk[t] = static_cast<uint16_t>(ggml_blck_size(static_cast<ggml_type>(t)));
                    sz[t]  = static_cast<uint16_t>(ggml_type_size(static_cast<ggml_type>(t)));
                } else {
                    blk[t] = 1; sz[t] = 0;
                }
            }
        }
    };
    static const TypeMetaCache tmeta;

    struct MemRange { uintptr_t lo; uintptr_t hi; };
    auto tensor_range = [](const ggml_tensor* t) -> MemRange {
        if (!t || !t->data) return {0, 0};
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        const int ti = static_cast<int>(t->type);
        const size_t blk = (ti >= 0 && ti < 64) ? tmeta.blk[ti] : static_cast<size_t>(ggml_blck_size(t->type));
        const size_t ts  = (ti >= 0 && ti < 64) ? tmeta.sz[ti]  : ggml_type_size(t->type);
        size_t span = ts;
        if (__builtin_expect(t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0, 1)) {
            const size_t n0 = static_cast<size_t>(t->ne[0]);
            const size_t nb0_steps = (blk == 1u) ? n0 : ((n0 + blk - 1u) / blk);
            span += (nb0_steps > 0 ? nb0_steps - 1u : 0u) * t->nb[0];
            span += static_cast<size_t>(t->ne[1] - 1) * t->nb[1];
            span += static_cast<size_t>(t->ne[2] - 1) * t->nb[2];
            span += static_cast<size_t>(t->ne[3] - 1) * t->nb[3];
        }
        return {lo, lo + span};
    };
    auto ranges_overlap = [](const MemRange& a, const MemRange& b) -> bool {
        return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
    };

    // Reset B-pack cache at graph start (host may have written tensors)
    ctx->registry->invalidate_caches();

    auto root_tensor_of = [](const ggml_tensor* t) -> const ggml_tensor* {
        for (int d_ = 0; d_ < 8 && t && t->view_src; ++d_) t = t->view_src;
        return t;
    };
    auto dispatch_f24_unit = [&](const ggml_tensor* node, const ggml_tensor* w,
                                 const ggml_tensor* rn, const ggml_tensor* sr,
                                 const ggml_tensor* fuse_out) -> bool {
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
        ArgBuf fa;
        fa.ptr(x->data); fa.ptr(w ? w->data : nullptr); fa.ptr(rn ? rn->data : fuse_out->data);
        fa.ptr(pos ? pos->data : nullptr); fa.ptr(freq ? freq->data : nullptr);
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
    };
    auto dispatch_f32_unit = [&](ggml_tensor* node, const ggml_tensor* gate, ggml_tensor* fuse_out,
                                 int fuse_umode,
                                 uint64_t g_nb1, uint64_t g_nb2, uint64_t g_nb3,
                                 uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3,
                                 const FaSparseOpt* fa_sparse = nullptr) -> bool {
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
    };
    auto dispatch_f56_dec_unit = [&](const ggml_tensor* node, const ggml_tensor* fuse_out) -> bool {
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
    };

    // PM4 Ring-Image Graph Replay Cache (32-slot LRU, exact + parameterized karg patching!)
    static const bool no_replay = std::getenv("GGML_KFD_NO_REPLAY") != nullptr;
    static const bool no_param_replay = std::getenv("GGML_KFD_NO_PARAM_REPLAY") != nullptr;
    static const bool has_zipf_dump = std::getenv("GGML_KFD_ZIPF_DUMP") != nullptr;
    const bool allow_replay = !no_replay && !has_zipf_dump && !do_ts && !kfd_trace && !strict_barrier && !kfd_profile_enabled() && !kfd_autotune_probing();
    const bool allow_param_replay = allow_replay && !no_param_replay;
    struct MetaSnap {
        uint8_t op;
        uint8_t type;
        uint16_t flags;
        uint16_t src_mask;
        uint8_t is_non_comp;
        uint8_t _pad;
        int32_t view_src_node; // >= 0 if view_src == nodes[view_src_node] (with view_src_node < j)
        int32_t _pad2;
        const void* data;
        const void* view_src_data;
        const void* root_data;
    };
    struct ComputeSnap {
        int32_t node_idx;
        int32_t _pad;
        int64_t ne[4];
        size_t nb[4];
        int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    };
    struct SrcSnap {
        const void* data;
        const ggml_tensor* tensor_ptr;
        int32_t src_node_idx; // >= 0 if src == nodes[src_node_idx] (compute node, < j)
        uint8_t type;
        uint8_t slot;
        uint8_t is_static_weight;
        uint8_t _pad;
        const void* root_data;
        int64_t ne[4];
        size_t nb[4];
    };
    struct PatchableUnit {
        int32_t node_idx = -1;
        int32_t fuse_kind = 0;
        int32_t fuse_out_idx = -1;
        int32_t fuse_out2_idx = -1;
        int32_t f20_conv_idx = -1;
        int32_t f24_mul_idx = -1;
        int32_t f24_w_slot = -1;
        int32_t f24_rope_idx = -1;
        int32_t f24_set_rows_idx = -1;
        int32_t f32_unary_idx = -1;
        int32_t fa_sparse_tkm_idx = -1;
        int32_t fuse_umode = 0;
        uint32_t ev_begin = 0;
        uint32_t ev_end = 0;
        uint32_t ep_start = 0;
        uint32_t ep_end = 0;
        uint32_t read_off = 0, read_cnt = 0;
        uint32_t write_off = 0, write_cnt = 0;
        uint64_t f32_g_nb1 = 0, f32_g_nb2 = 0, f32_g_nb3 = 0;
        uint64_t f32_d_nb1 = 0, f32_d_nb2 = 0, f32_d_nb3 = 0;
        bool src0_ro = false;
        bool moe_ids_valid = false;
        bool can_patch = false;
    };
    struct CachedGraph {
        bool valid = false;
        int n_nodes = 0;
        const void* first_data = nullptr;
        const void* last_data = nullptr;
        const KfdRegistry* reg_ptr = nullptr;
        uint64_t lru = 0;
        uint64_t struct_hash = 0;
        uint64_t scratch_va = 0;
        uint64_t moe_va = 0;
        uint64_t lmhead_cand_va = 0;
        uint64_t lmhead_topk_ws_va = 0;
        uint64_t mega_sync_va = 0;
        uint64_t mega_moe_sync_va = 0;
        uint64_t pack_va[KfdRegistry::kPackSlots] = {};
        uint64_t zip_epoch = 0;
        uint64_t karg_gen = 0;
        uint32_t stat_bars = 0;
        uint32_t stat_fbars = 0;
        // Saved MALL state for parameterized replay consistency
        bool mall_nt_graph_large = false;
        bool mall_nt_m8_graph_large = false;
        bool mall_nt_gdn_large = false;
        bool mall_nt_ssm_large = false;
        bool mall_kv_all_fit = true;
        size_t mall_kv_active_bytes = 0;
        size_t mall_kv_budget = 0;
        size_t mall_base_gdn_ws = 0;
        size_t mall_tier3_pinned_bytes = 0;
        std::vector<const void*> mall_pinned_ptrs;
        std::vector<MetaSnap> meta;
        std::vector<ComputeSnap> comp;
        std::vector<SrcSnap> srcs;
        std::vector<uint32_t> pm4;
        std::vector<uint8_t> karg;
        std::vector<KfdCaptureEvent> events;
        std::vector<PatchableUnit> units;
        std::vector<int32_t> node_to_unit;
        std::vector<int32_t> fa_node_indices;
        std::vector<MemRange> unit_reads_cap;
        std::vector<MemRange> unit_writes_cap;
        std::vector<uint32_t> ep_unit_off;
        std::vector<uint32_t> ep_unit_idx;
    };
    static constexpr int kReplayMaxSlots = 32;
    const int n_replay_slots = kReplayMaxSlots;
    static thread_local CachedGraph replay_cache[kReplayMaxSlots];
    static thread_local uint64_t replay_lru = 0;
    const void* cg_first_data = (cgraph->n_nodes > 0 && cgraph->nodes[0]) ? cgraph->nodes[0]->data : nullptr;
    const void* cg_last_data  = (cgraph->n_nodes > 0 && cgraph->nodes[cgraph->n_nodes - 1]) ? cgraph->nodes[cgraph->n_nodes - 1]->data : nullptr;

    struct ChangedNodeRec {
        int32_t node_idx;
        uint32_t comp_idx;
        uint32_t src_begin;
        uint32_t src_cnt;
    };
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

    const uint64_t cur_zip_epoch = ctx->registry->zip_epoch.load(std::memory_order_acquire);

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
                if (runtime.replay(cg.pm4, cg.karg, cg.karg_gen, new_gen)) {
                    cg.karg_gen = new_gen;
                    cg.lru = ++replay_lru;
                    const auto t_before_fin_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!runtime.finish()) {
                        std::fprintf(stderr, "ggml-kfd: replay finish failed: %s\n", runtime.last_error().c_str());
                        return GGML_STATUS_FAILED;
                    }
                    if (kfd_timing) {
                        const auto t_exit_r = std::chrono::steady_clock::now();
                        double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
                        double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin_r - t_enter).count();
                        double m_ms   = std::chrono::duration<double, std::milli>(t_after_match_r - t_enter).count();
                        double s_ms   = std::chrono::duration<double, std::milli>(t_before_fin_r - t_after_match_r).count();
                        double gpu_ms = std::chrono::duration<double, std::milli>(t_exit_r - t_before_fin_r).count();
                        t_last_exit = t_exit_r;
                        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms(m=%.3f,p=0.000,s=%.3f) gpu=%.3fms tot=%.3fms [REPLAY]\n",
                                     cgraph->n_nodes, cg.stat_bars, cg.stat_fbars, out_ms, enc_ms, m_ms, s_ms, gpu_ms, out_ms + enc_ms + gpu_ms);
                    }
                    return GGML_STATUS_SUCCESS;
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
                                uok = dispatch_f32_unit(nd, gate, fo, pu.fuse_umode,
                                                        pu.f32_g_nb1, pu.f32_g_nb2, pu.f32_g_nb3,
                                                        pu.f32_d_nb1, pu.f32_d_nb2, pu.f32_d_nb3, fa_sp_ptr);
                            }
                        } else if (pu.fuse_kind == 24) {
                            const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            const ggml_tensor* rn = (pu.f24_rope_idx >= 0) ? cgraph->nodes[pu.f24_rope_idx] : nullptr;
                            const ggml_tensor* sr = (pu.f24_set_rows_idx >= 0) ? cgraph->nodes[pu.f24_set_rows_idx] : nullptr;
                            const ggml_tensor* w_ = (pu.f24_mul_idx >= 0 && pu.f24_w_slot >= 0) ? cgraph->nodes[pu.f24_mul_idx]->src[pu.f24_w_slot] : nullptr;
                            uok = dispatch_f24_unit(nd, w_, rn, sr, fo);
                        } else if (pu.fuse_kind == FK_SSM_SCAN_CPY) {
                            const ggml_tensor* fo = cgraph->nodes[pu.fuse_out_idx];
                            uok = dispatch_f56_dec_unit(nd, fo);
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
                                DecodeFusedOpArgs o;
                                o.p[0] = si_->data; o.p[1] = qv_->data; o.p[2] = cf->data; o.p[3] = nullptr;
                                o.d[0] = fo2->data; o.d[1] = fo->data;
                                o.op = (pu.fuse_umode != 0) ? 16u : 17u;
                                o.u[0] = nr_; o.u[1] = nt_c; o.u[2] = ns_; o.u[3] = 1u;
                                o.s[0] = si_->nb[1]; o.s[1] = si_->nb[2];
                                o.s[2] = qv_->nb[0]; o.s[3] = qv_->nb[2];
                                o.s[4] = cf->nb[1]; o.s[5] = sd_nb2_;
                                o.s[6] = fo->nb[1]; o.s[7] = fo->nb[2];
                                if (pu.fuse_umode != 0) {
                                    uok = launch_decode_fused_op(runtime, grid_for(nr_, 64u), ns_, 1, 64, o);
                                } else {
                                    uok = launch_decode_fused_op(runtime, grid_for(nr_ >> 2, 64u), grid_for(nt_c, 32u), ns_, 64, o);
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
                    const auto t_after_patch_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    uint64_t new_gen = 0;
                    if (runtime.replay_patched(cg.pm4, cg.karg, param_patches, param_patch_bytes, cg.karg_gen, new_gen)) {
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
                        // Update captured read/write slices for dirty units (same-size in-place)
                        for (uint32_t ui : param_dirty_units) {
                            PatchableUnit& pu = cg.units[ui];
                            if (param_new_r_slice[ui].second == pu.read_cnt) {
                                for (uint32_t k_ = 0u; k_ < pu.read_cnt; ++k_) {
                                    cg.unit_reads_cap[pu.read_off + k_] = param_new_r[param_new_r_slice[ui].first + k_];
                                }
                            }
                            if (param_new_w_slice[ui].second == pu.write_cnt) {
                                for (uint32_t k_ = 0u; k_ < pu.write_cnt; ++k_) {
                                    cg.unit_writes_cap[pu.write_off + k_] = param_new_w[param_new_w_slice[ui].first + k_];
                                }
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
                            return GGML_STATUS_FAILED;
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
                            std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms(m=%.3f,p=%.3f,s=%.3f) gpu=%.3fms tot=%.3fms [PARAM-REPLAY u=%zu p=%zu]\n",
                                         cgraph->n_nodes, cg.stat_bars, cg.stat_fbars, out_ms, enc_ms, m_ms, p_ms, s_ms, gpu_ms, out_ms + enc_ms + gpu_ms,
                                         param_dirty_units.size(), param_patches.size());
                        }
                        return GGML_STATUS_SUCCESS;
                    } else {
                        // replay_patched may have mutated cg.karg before failing; invalidate to avoid desync.
                        cg.valid = false;
                    }
                }
            }
        }
    }

    bool is_prefill_graph = false;
    if (allow_replay && cgraph->n_nodes >= 4) {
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
    static const bool no_mega_gdn_pre = (std::getenv("GGML_KFD_NO_MEGA") != nullptr);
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
    static const bool no_fuse = std::getenv("GGML_KFD_NO_FUSE") != nullptr;
    static const bool no_wmma_f29 = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
    static const bool kfd_deterministic = std::getenv("GGML_KFD_DETERMINISTIC") != nullptr;
    struct UseSlot { const ggml_tensor* key; uint32_t gen; uint32_t cnt; };
    static thread_local std::vector<UseSlot> use_tbl;
    static thread_local uint32_t use_gen = 0;
    static thread_local std::vector<int> next_real_arr;
    static thread_local std::vector<int> real_nodes;
    uint32_t use_mask = 0;

    const int n_nodes_g = cgraph->n_nodes;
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
    size_t cur_mall_kv_budget = (24ULL << 20);
    size_t cur_mall_base_gdn_ws = 0;
    size_t cur_mall_tier3_pinned_bytes = 0;
    static thread_local std::vector<int32_t> cur_fa_node_indices;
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
        static const bool no_gdn_nt = std::getenv("GGML_KFD_NO_GDN_NT") != nullptr;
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
    static thread_local std::vector<MemRange> graph_written_ranges;
    graph_written_ranges.clear();
    auto is_tensor_written = [&](const ggml_tensor* a) -> bool {
        if (!a || !a->data) return true;
        if (a->op != GGML_OP_NONE) return true;
        const MemRange ar = tensor_range(a);
        if (ar.lo >= ar.hi) return true;
        auto it = std::upper_bound(graph_written_ranges.begin(), graph_written_ranges.end(), ar.lo,
                                   [](uintptr_t lo, const MemRange& wr) { return lo < wr.hi; });
        return it != graph_written_ranges.end() && it->lo < ar.hi;
    };
    static const bool no_mega_moe_pre = std::getenv("GGML_KFD_NO_MEGA_MOE") != nullptr;
    if (!kfd_zip_disabled() || KfdRegistry::soa_enabled() || ctx->registry->has_soa_overlap(0, UINTPTR_MAX)) {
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
        for (const auto& wr : graph_written_ranges) {
            ctx->registry->drop_soa_range(wr.lo, wr.hi);
        }
        if (KfdRegistry::soa_enabled() || ctx->registry->has_soa_overlap(0, UINTPTR_MAX)) {
            static const bool no_wmma_soa = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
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
                    t->src[0]->op == GGML_OP_NONE && !is_tensor_written(t->src[0]) &&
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
                           t->src[0]->op == GGML_OP_NONE && !is_tensor_written(t->src[0]) &&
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
                        if (KfdRegistry::soa_enabled()) soa_cands.push_back(a);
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
                for (const ggml_tensor* a : soa_cands) {
                    const MemRange ar = tensor_range(a);
                    bool blocked = false;
                    for (const auto& req : aos_reqs) {
                        if (ranges_overlap(ar, req.first)) { blocked = true; break; }
                    }
                    if (!blocked) ctx->registry->ensure_soa_tensor(a);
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
            if (is_tensor_written(a)) continue;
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
                if (is_tensor_written(a)) continue;
                if (!t->src[2] && a->type == GGML_TYPE_BF16) {
                    if (!ctx->registry->find_hc_pack(a).has_value()) {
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
    const bool do_capture = allow_replay && !is_prefill_graph && cgraph->n_nodes >= 4 && runtime.begin_capture();

    auto get_use_cnt = [&](const ggml_tensor* prod) -> uint32_t {
        if (!prod || use_mask == 0u) return 0u;
        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(prod) >> 5) * 2654435761u) & use_mask;
        while (use_tbl[h].gen == use_gen && use_tbl[h].key != prod) h = (h + 1u) & use_mask;
        return (use_tbl[h].gen == use_gen) ? use_tbl[h].cnt : 0u;
    };
    auto can_skip_producer = [&](const ggml_tensor* prod) -> bool {
        if (no_fuse || !prod || use_mask == 0u) return false;
        if (prod->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
        if (prod->view_src != nullptr) return false;
        return get_use_cnt(prod) == 1u;
    };
    auto is_dead_outside = [&](const ggml_tensor* prod, int from_idx, int to_idx) -> bool {
        if (no_fuse || !prod || use_mask == 0u || (prod->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        const bool is_view_op = (prod->op == GGML_OP_VIEW || prod->op == GGML_OP_RESHAPE ||
                                 prod->op == GGML_OP_PERMUTE || prod->op == GGML_OP_TRANSPOSE);
        if (!is_view_op && prod->view_src != nullptr) return false;
        const uint32_t total_u = get_use_cnt(prod);
        if (total_u == 0u) return false;
        uint32_t inside_u = 0u;
        for (int k_ = from_idx; k_ <= to_idx; ++k_) {
            const ggml_tensor* t_ = cgraph->nodes[k_];
            if (!t_ || (t_->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (t_->view_src == prod) {
                inside_u += 2u;
                if (t_->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
                const uint32_t vu_tot = get_use_cnt(t_);
                uint32_t vu_in = 0u;
                for (int m_ = k_ + 1; m_ <= to_idx; ++m_) {
                    const ggml_tensor* u_ = cgraph->nodes[m_];
                    if (!u_ || (u_->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                    if (u_->view_src == t_) {
                        if (u_->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
                        const uint32_t wu_tot = get_use_cnt(u_);
                        uint32_t wu_in = 0u;
                        for (int p_ = m_ + 1; p_ <= to_idx; ++p_) {
                            const ggml_tensor* w_ = cgraph->nodes[p_];
                            if (!w_ || (w_->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                            if (w_->view_src == u_) return false;
                            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) if (w_->src[s_] == u_) wu_in += 1u;
                        }
                        if (wu_in != wu_tot) return false;
                        vu_in += 2u;
                    }
                    for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) if (u_->src[s_] == t_) vu_in += 1u;
                }
                if (vu_in != vu_tot) return false;
            }
            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                if (t_->src[s_] == prod) inside_u += 1u;
            }
        }
        return inside_u == total_u;
    };
    auto same_or_view_of = [](const ggml_tensor* t, const ggml_tensor* base) -> bool {
        for (int d_ = 0; d_ < 4 && t; ++d_) {
            if (t == base) return true;
            t = t->view_src;
        }
        return false;
    };

    auto can_fast_mv_fused = [&](const ggml_tensor* mm, const ggml_tensor* add_node, const ggml_tensor* other) -> bool {
        const ggml_tensor* a = mm->src[0];
        const ggml_tensor* b = mm->src[1];
        if (!a || !b || mm->src[2] || mm->src[3] || op_i32(mm, 1) != 0) return false;
        if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint32_t m = static_cast<uint32_t>(b->ne[1]);
        if (n == 0u || k == 0u) return false;
        if (m != 1u && !(m >= 2u && m <= 8u && (b->nb[1] & 15u) == 0)) return false;
        if (b->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            other->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32) return false;
        const bool other_same = ggml_are_same_shape(mm, other);
        const bool other_bias1d = !other_same && m >= 2u &&
                                  other->ne[0] == mm->ne[0] && other->ne[1] == 1 &&
                                  other->ne[2] == 1 && other->ne[3] == 1;
        if ((!other_same && !other_bias1d) || !ggml_are_same_shape(mm, add_node)) return false;
        if (!ggml_is_contiguous(other) || !ggml_is_contiguous(add_node)) return false;
        if (ranges_overlap(tensor_range(add_node), tensor_range(b)) ||
            ranges_overlap(tensor_range(add_node), tensor_range(a)) ||
            (other_bias1d && ranges_overlap(tensor_range(add_node), tensor_range(other))) ||
            (other_same && ranges_overlap(tensor_range(add_node), tensor_range(other)) && add_node->data != other->data)) return false;
        if (b->nb[0] != sizeof(float) || b->nb[1] == 0) return false;
        const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
        const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
        if ((b_addr & 15u) != 0) return false;
        if (m >= 2u) {
            if (w14d_prec_ok(mm) && w14d_type_ok(a->type, k, false, false)) {
                return true;
            }
            switch (a->type) {
                case GGML_TYPE_MXFP4: return m <= 8u && (k & 31u) == 0 && static_cast<uint64_t>(k >> 5) * 17u <= 0x7fffffffULL;
                case GGML_TYPE_Q8_0:  return (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:  return (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0;
                default: return false;
            }
        }
        if (w14d_type_ok(a->type, k, true, false)) {
            const bool need_al2 = (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 ||
                                   a->type == GGML_TYPE_Q4_1 || a->type == GGML_TYPE_Q5_0 ||
                                   a->type == GGML_TYPE_Q5_1 || a->type == GGML_TYPE_IQ4_NL ||
                                   a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K ||
                                   a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_IQ4_XS);
            return !need_al2 || ((a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0);
        }
        switch (a->type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:   return (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0;
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_1:   return (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
            case GGML_TYPE_MXFP4:  return (k & 31u) == 0;
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:   return (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0 && w12_mvq_type_ok(a->type, k, n, false);
            default: return false;
        }
    };

    // Phase 0: Pre-check GDN Q & K L2-Norm (RMS_NORM / L2_NORM [+ SCALE(bias==0)]) + PAD/4D-view absorption into k_gated_delta_net_fast!
    struct GdnL2Info {
        const ggml_tensor* q_raw = nullptr;
        float q_eps = 0.0f, q_sc = 0.0f;
        size_t q_nb[4] = {0, 0, 0, 0};
        bool q_use_nb = false;
        const ggml_tensor* k_raw = nullptr;
        float k_eps = 0.0f, k_sc = 0.0f;
        size_t k_nb[4] = {0, 0, 0, 0};
        bool k_use_nb = false;
        const ggml_tensor* v_raw = nullptr;
        size_t v_nb[4] = {0, 0, 0, 0};
        bool v_use_nb = false;
        uint32_t v_valid = 0u;   // 0 => 128; else unpadded V dim (multiple of 16, < 128)
        uint32_t q_pad_r = 0u;   // 0/1 => normal; 2..15 => Q left-padded by r-1 zeros on dim 2
        bool out_v_only = false;
        bool out_q_only = false;
        bool k_strided_4d = false;
        bool v_strided_4d = false;
        uint32_t extra_fast_mode() const {
            return ((v_valid & 0xffu) << 8) |
                   ((q_pad_r & 0xfu) << 16) |
                   (out_v_only ? (1u << 20) : 0u) |
                   (out_q_only ? (1u << 21) : 0u) |
                   (k_strided_4d ? (1u << 22) : 0u) |
                   (v_strided_4d ? (1u << 23) : 0u);
        }
    };
    static const bool no_prefill_gdn_l2 = (std::getenv("GGML_KFD_NO_PREFILL_GDN_L2") != nullptr);
    static const bool no_gdn_pad_fuse   = (std::getenv("GGML_KFD_NO_GDN_PAD_FUSE") != nullptr);
    static thread_local std::vector<uint8_t> node_absorbed;
    static thread_local std::vector<int> gdn_l2_map;
    static thread_local std::vector<GdnL2Info> gdn_l2_infos;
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
                       prod->op != GGML_OP_RMS_NORM && prod->op != GGML_OP_L2_NORM && prod->op != GGML_OP_SCALE) {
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
                    if (!can_skip_producer(rms) || !is_dead_outside(prod, idx_p + 1, idx_g)) return false;
                    sc = op_f32(prod, 0);
                    m_a = idx_rms; m_b = idx_p;
                } else if (prod->op == GGML_OP_RMS_NORM || prod->op == GGML_OP_L2_NORM) {
                    rms = prod; idx_rms = idx_p;
                    if (!is_dead_outside(rms, idx_rms + 1, idx_g)) return false;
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
                nb_out[0] = cand_nb[0]; nb_out[1] = cand_nb[1];
                nb_out[2] = cand_nb[2]; nb_out[3] = cand_nb[3];
                use_nb_out = cand_use_nb;
                strided_4d_out = cand_strided_4d;
                raw_out = raw;
                if (rms->op == GGML_OP_L2_NORM) {
                    eps_out = op_f32(rms, 0) * (1.0f / 128.0f);
                    sc_out  = sc * 0.08838834764831845f; // 1 / sqrt(128)
                } else {
                    eps_out = op_f32(rms, 0);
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
                    is_dead_outside(qp, idx_qp + 1, idx_g)) {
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
                                can_skip_producer(q_rms) && is_dead_outside(q_pre, idx_qpre + 1, idx_g)) {
                                q_sc_v = op_f32(q_pre, 0);
                                cand_qa = idx_qrms; cand_qb = idx_qpre;
                            } else {
                                q_rms = nullptr;
                            }
                        } else if ((q_pre->op == GGML_OP_RMS_NORM || q_pre->op == GGML_OP_L2_NORM) &&
                                   is_dead_outside(q_pre, idx_qpre + 1, idx_g)) {
                            q_rms = q_pre; idx_qrms = idx_qpre;
                            cand_qa = idx_qrms; cand_qb = -1;
                        }
                        if (q_rms && q_rms->src[0] && q_rms->src[0]->type == GGML_TYPE_F32 &&
                            q_rms->src[0]->nb[0] == 4u && ggml_are_same_shape(q_rms->src[0], q_pre) &&
                            aligned16(q_rms->src[0]->data) &&
                            ((q_rms->src[0]->nb[1] | q_rms->src[0]->nb[3]) & 15u) == 0u &&
                            range_unclobbered(idx_qrms, cand_qb, idx_qp, tensor_range(q_rms->src[0]))) {
                            const ggml_tensor* q_r = q_rms->src[0];
                            info.q_raw = q_r;
                            if (q_rms->op == GGML_OP_L2_NORM) {
                                info.q_eps = op_f32(q_rms, 0) * (1.0f / 128.0f);
                                info.q_sc  = q_sc_v * 0.08838834764831845f;
                            } else {
                                info.q_eps = op_f32(q_rms, 0);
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
            if (ok_q && ok_k && ((qa >= 0 && qa == ka) || (qb >= 0 && qb == kb))) {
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
                    is_dead_outside(vp, idx_vp + 1, idx_g) &&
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
                                while (anc && anc != g && anc->view_src && hops < 8) { anc = anc->view_src; ++hops; }
                                if (anc == g) {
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
                                while (anc && anc != g && anc->view_src && hops < 8) { anc = anc->view_src; ++hops; }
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

    // Phase 1: Build OpUnit list (universal fusion matching + exact memory read/write footprints)
    struct OpUnit {
        int node_idx;
        int fuse_kind;
        int fuse_end_idx;
        ggml_tensor* fuse_out;
        ggml_tensor* fuse_out2;
        ggml_tensor* fuse_out3;
        const ggml_tensor* extra_srcs[8];
        uint32_t extra_cnt;
        int fuse_umode;
        const ggml_tensor* sw_ag;
        const ggml_tensor* sw_au;
        const ggml_tensor* f24_rope;
        const ggml_tensor* f24_set_rows;
        uint32_t f27_beta_first;
        float fuse_f0, fuse_f1, fuse_f2, fuse_f3;
        int gdn_l2_idx;
        int conv_pf_idx;
        int w14a_conv_idx = -1;
        uint32_t moe_slot_idx;
        uint32_t read_off, read_cnt;
        uint32_t write_off, write_cnt;
        uintptr_t r_min, r_max, w_min, w_max;
        bool uses_scratch;
        bool uses_moe_buf;
        bool mutates_opt_srcs;
        bool is_anchor;
        // Wave-6A Mega-GDN (f34) fields
        int mega_aux_idx = -1;
        const ggml_tensor* mega_t0 = nullptr;
        const ggml_tensor* mega_t1 = nullptr;
        const ggml_tensor* mega_t2 = nullptr;
        const ggml_tensor* mega_t3 = nullptr;
        ggml_tensor* mega_t4 = nullptr;
        const ggml_tensor* mega_beta_raw = nullptr;
        uint32_t mega_u0 = 0, mega_u1 = 0, mega_u2 = 0;
        uint32_t mega_slot_idx = 0;
        float mega_f0 = 0.0f;
        bool mega_has_ng = false;
        bool mega_dead = false;
        // Wave-12 (#24) fields
        uint64_t f32_g_nb1 = 0, f32_g_nb2 = 0, f32_g_nb3 = 0;
        uint64_t f32_d_nb1 = 0, f32_d_nb2 = 0, f32_d_nb3 = 0;
        bool moe_ids_valid = false;
        const ggml_tensor* pack_bf16_b = nullptr;
        const ggml_tensor* pack_f16_b  = nullptr;
        uint32_t pack_bf16_uses = 0;
        uint32_t pack_f16_uses  = 0;
        bool pack_elide_f32     = false;
        // Unified Universal MoE Engine fields (FK_MOE_GLU=42, FK_MOE_DOWN=44 across all 20 quants)
        const ggml_tensor* moe_bg = nullptr;
        const ggml_tensor* moe_bu = nullptr;
        const ggml_tensor* moe_bd = nullptr;
        uint64_t moe_ag_off = 0, moe_au_off = 0;
        uint64_t moe_bg_off = 0, moe_bu_off = 0;
        uint32_t moe_glu_op = 0;
        bool moe_use_wmma = false;
        bool moe_f16_bridge = false;
        uint32_t moe_up_act_op = 0u;
        ggml_tensor* moe_up_out = nullptr;
        // Wave-13F elementwise chain (f51) fields (up to 6 ops!)
        uint64_t f41_ops = 0;
        uint32_t f41_n   = 0;
        float f41_p0[6]  = {};
        float f41_p1[6]  = {};
        // Sparse-gather TOP_K_MASK -> FLASH_ATTN_EXT fusion fields
        const ggml_tensor* fa_sparse_top_k = nullptr;
        const ggml_tensor* fa_sparse_base_mask = nullptr;
        int fa_sparse_tkm_idx = -1;
        // Fused CONCAT(state_in, x) + [CPY(state_out)] + SSM_CONV(nc=4) + [SiLU] -> k_mall_ssm_conv_f32_64x64 (fuse_kind=57)
        const ggml_tensor* mc_x = nullptr;
        const ggml_tensor* mc_state_in = nullptr;
        ggml_tensor* mc_state_out = nullptr;
        uint64_t mc_so_nb1 = 0u, mc_so_nb2 = 0u;
        uint32_t mc_flags = 0u;
        void* mc_bounce_ptr = nullptr;
        // Fused small-K F32 MUL_MAT + [ADD] + [dual-output sharing b] -> k_mm_smallk_f32 (fuse_kind=58)
        const ggml_tensor* sk_add = nullptr;
        const ggml_tensor* sk_a2  = nullptr;
        ggml_tensor* sk_dst2      = nullptr;
        // Direct strided MUL_MAT -> CONCAT(dim=0) output redirection
        void* mm_dst_ptr = nullptr;
        uint64_t mm_dst_nb1 = 0u;
    };
    // Phase 0.5 (Wave-8B): Non-adjacent Prefill CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) + SILU fusion!
    // Handles both 35B-Q8 (intervening disjoint FILL/GET_ROWS/CPY) and 0.8B (intervening GET_ROWS+CPY reusing s1 buffer).
    struct ConvPrefillFuseInfo {
        ggml_tensor* cat_node;
        ggml_tensor* cpy_node;
        ggml_tensor* coef_node;
        ggml_tensor* silu_node;
        ggml_tensor* mid_gr;   // optional intervening GET_ROWS (0.8B) redirected via scratch
        ggml_tensor* mid_cpy;  // optional intervening CPY consuming mid_gr
        bool inplace_s1_dst;
        uint64_t sd_nb2;
    };
    static thread_local std::vector<ConvPrefillFuseInfo> conv_pf_infos;
    static thread_local std::vector<int> conv_pf_map;
    conv_pf_infos.clear();
    conv_pf_map.assign(cgraph->n_nodes, -1);
    if (!no_fuse) {
        auto ranges_ov = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
            const MemRange ra = tensor_range(a), rb = tensor_range(b);
            return ra.lo < ra.hi && rb.lo < rb.hi && ra.lo < rb.hi && rb.lo < ra.hi;
        };
        for (size_t ri = 0; ri + 3 < real_nodes.size(); ++ri) {
            const int i_cat = real_nodes[ri];
            if (node_absorbed[i_cat]) continue;
            ggml_tensor* cat = cgraph->nodes[i_cat];
            if (cat->op != GGML_OP_CONCAT || op_i32(cat, 0) != 0) continue;
            if (!cat->src[0] || !cat->src[1]) continue;
            if (cat->type != GGML_TYPE_F32 || cat->src[0]->type != GGML_TYPE_F32 || cat->src[1]->type != GGML_TYPE_F32) continue;
            if (cat->src[0]->ne[0] != 3 || cat->src[1]->ne[0] < 2 || cat->ne[0] != cat->src[1]->ne[0] + 3 || cat->ne[3] != 1) continue;
            if ((cat->ne[1] & 3) != 0 || cat->src[0]->nb[0] != 4u || cat->src[1]->nb[1] != 4u) continue;
            if (!aligned16(cat->src[1]->data) || ((cat->src[1]->nb[0] | cat->src[1]->nb[2]) & 15u) != 0) continue;
            if (cat->flags & GGML_TENSOR_FLAG_OUTPUT) continue;

            const int i_cpy = real_nodes[ri + 1];
            if (node_absorbed[i_cpy]) continue;
            ggml_tensor* cpy = cgraph->nodes[i_cpy];
            if (cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F32 || !cpy->src[0] || cpy->src[0]->type != GGML_TYPE_F32) continue;
            {
                const ggml_tensor* cv = cpy->src[0];
                int hops = 0;
                while (cv && cv != cat && cv->view_src && hops < 4) { cv = cv->view_src; ++hops; }
                if (cv != cat) continue;
            }
            if (reinterpret_cast<uintptr_t>(cpy->src[0]->data) != reinterpret_cast<uintptr_t>(cat->data) + static_cast<uintptr_t>(cat->src[1]->ne[0]) * 4u) continue;
            if (cpy->src[0]->ne[0] != 3 || cpy->src[0]->ne[1] != cat->ne[1] || cpy->src[0]->ne[2] != cat->ne[2] ||
                cpy->src[0]->nb[0] != 4u || cpy->src[0]->nb[1] != cat->nb[1]) continue;
            if (!ggml_is_contiguous(cpy) || ggml_nelements(cpy) != 3 * cat->ne[1] * cat->ne[2]) continue;
            uint64_t sd_nb2_pf = static_cast<uint64_t>(cat->ne[1]) * 12u;
            if (cat->ne[2] > 1) {
                if (cpy->ne[0] == 3 * cat->ne[1] && cpy->ne[1] == cat->ne[2]) sd_nb2_pf = cpy->nb[1];
                else if (cpy->ne[0] == 3 && cpy->ne[1] == cat->ne[1] && cpy->ne[2] == cat->ne[2]) sd_nb2_pf = cpy->nb[2];
                else continue;
            }

            size_t r_conv = 0;
            for (size_t rk = ri + 2; rk < real_nodes.size() && rk <= ri + 10; ++rk) {
                ggml_tensor* cand = cgraph->nodes[real_nodes[rk]];
                if (cand->op == GGML_OP_SSM_CONV && cand->src[0] == cat) {
                    r_conv = rk;
                    break;
                }
            }
            if (r_conv == 0 || r_conv + 1 >= real_nodes.size()) continue;
            const int i_conv = real_nodes[r_conv];
            const int i_silu = real_nodes[r_conv + 1];
            if (node_absorbed[i_conv] || node_absorbed[i_silu]) continue;
            ggml_tensor* conv = cgraph->nodes[i_conv];
            ggml_tensor* silu = cgraph->nodes[i_silu];
            if (!conv->src[1] || conv->src[1]->type != GGML_TYPE_F32 || conv->src[1]->ne[0] != 4 || conv->src[1]->nb[0] != 4u) continue;
            if (conv->type != GGML_TYPE_F32 || conv->ne[0] != cat->ne[1] || conv->ne[1] != cat->src[1]->ne[0] || conv->ne[2] != cat->ne[2]) continue;
            if (!aligned16(conv->src[1]->data) || (conv->src[1]->nb[1] & 15u) != 0) continue;
            if (!can_skip_producer(conv)) continue;
            if (silu->op != GGML_OP_UNARY || op_i32(silu, 0) != GGML_UNARY_OP_SILU || silu->src[0] != conv) continue;
            if (silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu)) continue;
            if (!aligned16(silu->data) || ((silu->nb[1] | silu->nb[2]) & 15u) != 0) continue;
            if (!is_dead_outside(cat, i_cat + 1, i_conv)) continue;

            // Verify aliasing safety between outputs {cpy, silu} and inputs {s0, s1, coef}
            const ggml_tensor* pf_s0 = cat->src[0];
            const ggml_tensor* pf_s1 = cat->src[1];
            const ggml_tensor* pf_cf = conv->src[1];
            if (ranges_ov(cpy, silu) || ranges_ov(cpy, pf_s1) || ranges_ov(cpy, pf_cf)) continue;
            if (ranges_ov(silu, pf_s0) || ranges_ov(silu, pf_cf)) continue;
            const bool ov_s0_cpy_pf = ranges_ov(pf_s0, cpy);
            if (ov_s0_cpy_pf) {
                const bool s0_same_cpy = (pf_s0->data == cpy->data && pf_s0->nb[0] == 4u && pf_s0->nb[1] == 12u &&
                                          (cat->ne[2] == 1 || pf_s0->nb[2] == sd_nb2_pf));
                if (!s0_same_cpy) continue;
            }
            const bool ov_s1_dst_pf = ranges_ov(pf_s1, silu);
            if (ov_s1_dst_pf) {
                const bool s1_same_dst = (pf_s1->data == silu->data && pf_s1->nb[1] == 4u &&
                                          pf_s1->nb[0] == silu->nb[1] &&
                                          (cat->ne[2] == 1 || pf_s1->nb[2] == silu->nb[2]));
                if (!s1_same_dst) continue;
            }

            bool ok_mid = true;
            bool need_mid_redirect = false;
            int i_mid_gr = -1, i_mid_cpy = -1;
            for (size_t rk = ri + 2; rk < r_conv; ++rk) {
                if (node_absorbed[real_nodes[rk]]) continue;
                ggml_tensor* mn = cgraph->nodes[real_nodes[rk]];
                bool touches = ranges_ov(mn, cat->src[0]) || ranges_ov(mn, cat->src[1]) ||
                               ranges_ov(mn, cpy) || ranges_ov(mn, conv->src[1]) || ranges_ov(mn, silu);
                for (int ms = 0; ms < GGML_MAX_SRC && !touches; ++ms) {
                    if (!mn->src[ms]) continue;
                    if (ranges_ov(mn->src[ms], cpy) || ranges_ov(mn->src[ms], silu) || ranges_ov(mn->src[ms], cat)) touches = true;
                }
                if (touches) {
                    if (!need_mid_redirect && rk + 1 == r_conv - 1 &&
                        mn->op == GGML_OP_GET_ROWS && mn->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(mn) && ggml_nbytes(mn) <= (16ULL << 20) &&
                        !(mn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        ggml_tensor* mc = cgraph->nodes[real_nodes[rk + 1]];
                        bool mc_from_mn = false;
                        if (mc->src[0]) {
                            const ggml_tensor* mv = mc->src[0];
                            int hops = 0;
                            while (mv && mv != mn && mv->view_src && mv->data == mn->data && hops < 4) { mv = mv->view_src; ++hops; }
                            mc_from_mn = (mv == mn);
                        }
                        if (mc->op == GGML_OP_CPY && mc_from_mn && mc->type == GGML_TYPE_F32 &&
                            is_dead_outside(mn, real_nodes[rk] + 1, i_conv - 1) &&
                            ggml_is_contiguous(mc) && ggml_nelements(mc) == ggml_nelements(mn) &&
                            !ranges_ov(mc, cat->src[0]) && !ranges_ov(mc, cat->src[1]) &&
                            !ranges_ov(mc, cpy) && !ranges_ov(mc, conv->src[1]) && !ranges_ov(mc, silu) &&
                            !ranges_ov(mn->src[0], cpy) && !ranges_ov(mn->src[0], silu) && !ranges_ov(mn->src[0], cat->src[1]) &&
                            !ranges_ov(mn->src[1], cpy) && !ranges_ov(mn->src[1], silu) && !ranges_ov(mn->src[1], cat->src[1])) {
                            need_mid_redirect = true;
                            i_mid_gr = real_nodes[rk];
                            i_mid_cpy = real_nodes[rk + 1];
                            break;
                        }
                    }
                    ok_mid = false;
                    break;
                }
            }
            if (!ok_mid) continue;

            node_absorbed[i_cat]  = 1;
            node_absorbed[i_cpy]  = 1;
            node_absorbed[i_conv] = 1;
            if (need_mid_redirect) {
                node_absorbed[i_mid_gr]  = 1;
                node_absorbed[i_mid_cpy] = 1;
            }
            ConvPrefillFuseInfo info{};
            info.cat_node  = cat;
            info.cpy_node  = cpy;
            info.coef_node = conv->src[1];
            info.silu_node = silu;
            info.mid_gr    = need_mid_redirect ? cgraph->nodes[i_mid_gr] : nullptr;
            info.mid_cpy   = need_mid_redirect ? cgraph->nodes[i_mid_cpy] : nullptr;
            info.inplace_s1_dst = ov_s1_dst_pf;
            info.sd_nb2    = sd_nb2_pf;
            conv_pf_map[i_silu] = static_cast<int>(conv_pf_infos.size());
            conv_pf_infos.push_back(info);
        }
    }

    // Phase 0.5B (Wave-14A): Universal CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) [+ ADD(bias1d)] [+ SILU]
    // Covers Mamba/Mamba2/Granite-Hybrid (decode nt==1 AND prefill nt>=2, with bias1d, in-place conv_state, and intervening disjoint ops).
    struct W14aConvFuseInfo {
        ggml_tensor* cat_node;
        ggml_tensor* cpy_node;
        const ggml_tensor* coef_node;
        const ggml_tensor* bias_node;
        ggml_tensor* out_node;
        bool apply_silu;
        bool use_inplace;
        uint64_t sd_nb2;
    };
    static thread_local std::vector<W14aConvFuseInfo> w14a_conv_infos;
    static thread_local std::vector<int> w14a_conv_map;
    w14a_conv_infos.clear();
    w14a_conv_map.assign(cgraph->n_nodes, -1);
    if (!no_fuse) {
        auto ranges_ov14 = [&](const ggml_tensor* a, const ggml_tensor* b) -> bool {
            if (!a || !b) return false;
            const MemRange ra = tensor_range(a), rb = tensor_range(b);
            return ra.lo < ra.hi && rb.lo < rb.hi && ra.lo < rb.hi && rb.lo < ra.hi;
        };
        for (size_t ri = 0; ri + 2 < real_nodes.size(); ++ri) {
            const int i_cat = real_nodes[ri];
            if (node_absorbed[i_cat]) continue;
            ggml_tensor* cat = cgraph->nodes[i_cat];
            if (cat->op != GGML_OP_CONCAT || op_i32(cat, 0) != 0) continue;
            if (!cat->src[0] || !cat->src[1]) continue;
            if (cat->type != GGML_TYPE_F32 || cat->src[0]->type != GGML_TYPE_F32 || cat->src[1]->type != GGML_TYPE_F32) continue;
            if (cat->src[0]->ne[0] != 3 || cat->src[1]->ne[0] < 1 || cat->ne[0] != cat->src[1]->ne[0] + 3 || cat->ne[3] != 1) continue;
            if (cat->flags & GGML_TENSOR_FLAG_OUTPUT) continue;
            const uint32_t nr_c = static_cast<uint32_t>(cat->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(cat->src[1]->ne[0]);
            const uint32_t ns_c = static_cast<uint32_t>(cat->ne[2]);
            if (nr_c == 0u || ns_c == 0u) continue;
            if (nt_c >= 2u && (cat->src[0]->nb[0] != 4u || cat->src[1]->nb[1] != 4u)) continue;

            const int i_cpy = real_nodes[ri + 1];
            if (node_absorbed[i_cpy]) continue;
            ggml_tensor* cpy = cgraph->nodes[i_cpy];
            if (cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F32 || !cpy->src[0] || cpy->src[0]->type != GGML_TYPE_F32) continue;
            {
                const ggml_tensor* cv = cpy->src[0];
                int hops = 0;
                while (cv && cv != cat && cv->view_src && hops < 4) { cv = cv->view_src; ++hops; }
                if (cv != cat) continue;
            }
            if (reinterpret_cast<uintptr_t>(cpy->src[0]->data) !=
                reinterpret_cast<uintptr_t>(cat->data) + static_cast<uintptr_t>(nt_c) * 4u) continue;
            if (cpy->src[0]->ne[0] != 3 || cpy->src[0]->ne[1] != nr_c || cpy->src[0]->ne[2] != ns_c ||
                cpy->src[0]->nb[0] != 4u || cpy->src[0]->nb[1] != cat->nb[1]) continue;
            if (!ggml_is_contiguous(cpy) || ggml_nelements(cpy) != static_cast<int64_t>(3u) * nr_c * ns_c) continue;
            uint64_t sd_nb2 = static_cast<uint64_t>(nr_c) * 12u;
            if (ns_c > 1u) {
                if (cpy->ne[0] == static_cast<int64_t>(3u) * nr_c && cpy->ne[1] == ns_c) sd_nb2 = cpy->nb[1];
                else if (cpy->ne[0] == 3 && cpy->ne[1] == nr_c && cpy->ne[2] == ns_c) sd_nb2 = cpy->nb[2];
                else continue;
            }

            size_t r_conv = 0;
            for (size_t rk = ri + 2; rk < real_nodes.size() && rk <= ri + 10; ++rk) {
                if (node_absorbed[real_nodes[rk]]) continue;
                ggml_tensor* cand = cgraph->nodes[real_nodes[rk]];
                if (cand->op == GGML_OP_SSM_CONV && cand->src[0] == cat) {
                    r_conv = rk;
                    break;
                }
            }
            if (r_conv == 0) continue;
            const int i_conv = real_nodes[r_conv];
            ggml_tensor* conv = cgraph->nodes[i_conv];
            if (!conv->src[1] || conv->src[1]->type != GGML_TYPE_F32 || conv->src[1]->ne[0] != 4 || conv->src[1]->nb[0] != 4u) continue;
            if (conv->type != GGML_TYPE_F32 || conv->ne[0] != cat->ne[1] || conv->ne[1] != nt_c || conv->ne[2] != ns_c) continue;
            if (!is_dead_outside(cat, i_cat + 1, i_conv)) continue;

            // Optional ADD(bias1d) and optional SILU immediately after SSM_CONV
            size_t r_tail = r_conv;
            ggml_tensor* tail = conv;
            ggml_tensor* add_n = nullptr;
            const ggml_tensor* bias_n = nullptr;
            ggml_tensor* silu_n = nullptr;
            if (r_tail + 1 < real_nodes.size() && can_skip_producer(tail)) {
                const int i_next = real_nodes[r_tail + 1];
                if (!node_absorbed[i_next]) {
                    ggml_tensor* cand = cgraph->nodes[i_next];
                    if (cand->op == GGML_OP_ADD && cand->src[0] && cand->src[1] &&
                        (cand->src[0] == tail || cand->src[1] == tail)) {
                        const ggml_tensor* b = (cand->src[0] == tail) ? cand->src[1] : cand->src[0];
                        if (b && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                            b->ne[0] == conv->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                            cand->type == GGML_TYPE_F32 && ggml_are_same_shape(conv, cand) && ggml_is_contiguous(cand)) {
                            add_n = cand;
                            bias_n = b;
                            tail = cand;
                            r_tail = r_tail + 1;
                        }
                    }
                }
            }
            if (r_tail + 1 < real_nodes.size() && can_skip_producer(tail)) {
                const int i_next = real_nodes[r_tail + 1];
                if (!node_absorbed[i_next]) {
                    ggml_tensor* cand = cgraph->nodes[i_next];
                    if (cand->op == GGML_OP_UNARY && op_i32(cand, 0) == GGML_UNARY_OP_SILU &&
                        cand->src[0] == tail && cand->type == GGML_TYPE_F32 &&
                        ggml_are_same_shape(tail, cand) && ggml_is_contiguous(cand)) {
                        silu_n = cand;
                        tail = cand;
                        r_tail = r_tail + 1;
                    }
                }
            }
            if (!ggml_is_contiguous(tail)) continue;
            const int i_tail = real_nodes[r_tail];
            if (conv_pf_map[i_tail] >= 0) continue;
            // Preserve adjacent no-bias CONCAT+CPY+SSM_CONV+SILU for fuse_kind == 20 (used by Phase 1.5 Mega-GDN!)
            if (bias_n == nullptr && silu_n != nullptr && r_conv == ri + 2) continue;

            // Verify aliasing safety between outputs {cpy, tail} and inputs {s0, s1, coef, bias_n}
            const ggml_tensor* s0 = cat->src[0];
            const ggml_tensor* s1 = cat->src[1];
            const ggml_tensor* cf = conv->src[1];
            if (ranges_ov14(cpy, tail) || ranges_ov14(cpy, s1) || ranges_ov14(cpy, cf) || ranges_ov14(cpy, bias_n)) continue;
            if (ranges_ov14(tail, s0) || ranges_ov14(tail, cf) || ranges_ov14(tail, bias_n)) continue;
            const bool ov_s0_cpy = ranges_ov14(s0, cpy);
            if (ov_s0_cpy) {
                const bool s0_same_cpy = (s0->data == cpy->data && s0->nb[0] == 4u && s0->nb[1] == 12u &&
                                          (ns_c == 1u || s0->nb[2] == sd_nb2));
                if (!s0_same_cpy) continue;
            }
            const bool ov_s1_out = ranges_ov14(s1, tail);
            if (ov_s1_out) {
                const bool s1_same_out = (nt_c == 1u)
                    ? (s1->data == tail->data && s1->nb[1] == 4u && (ns_c == 1u || s1->nb[2] == tail->nb[2]))
                    : (s1->data == tail->data && s1->nb[1] == 4u && s1->nb[0] == tail->nb[1] &&
                       (ns_c == 1u || s1->nb[2] == tail->nb[2]));
                if (!s1_same_out) continue;
            }

            // Verify ALL intervening nodes between cpy and conv are 100% disjoint from our inputs/outputs
            bool ok_mid = true;
            for (size_t rk = ri + 2; rk < r_conv; ++rk) {
                if (node_absorbed[real_nodes[rk]]) continue;
                ggml_tensor* mn = cgraph->nodes[real_nodes[rk]];
                if (mn->op == GGML_OP_OPT_STEP_ADAMW || mn->op == GGML_OP_OPT_STEP_SGD) { ok_mid = false; break; }
                bool touches = ranges_ov14(mn, s0) || ranges_ov14(mn, s1) ||
                               ranges_ov14(mn, cpy) || ranges_ov14(mn, cf) ||
                               ranges_ov14(mn, bias_n) || ranges_ov14(mn, tail);
                if (mn->op == GGML_OP_SET_ROWS && mn->src[2]) {
                    touches = touches || ranges_ov14(mn->src[2], s0) || ranges_ov14(mn->src[2], s1) ||
                              ranges_ov14(mn->src[2], cpy) || ranges_ov14(mn->src[2], cf) ||
                              ranges_ov14(mn->src[2], bias_n) || ranges_ov14(mn->src[2], tail);
                }
                for (int ms = 0; ms < GGML_MAX_SRC && !touches; ++ms) {
                    if (!mn->src[ms]) continue;
                    if (ranges_ov14(mn->src[ms], cat) || ranges_ov14(mn->src[ms], cpy) || ranges_ov14(mn->src[ms], tail)) {
                        touches = true;
                    }
                }
                if (touches) { ok_mid = false; break; }
            }
            if (!ok_mid) continue;

            node_absorbed[i_cat] = 1;
            node_absorbed[i_cpy] = 1;
            if (i_conv != i_tail) node_absorbed[i_conv] = 1;
            if (add_n && add_n != tail) node_absorbed[real_nodes[r_conv + 1]] = 1;

            const bool use_inplace = ov_s1_out || ((nr_c & 3u) != 0u) ||
                !aligned16(s1->data) || ((s1->nb[0] | s1->nb[2]) & 15u) != 0u ||
                !aligned16(cf->data) || (cf->nb[1] & 15u) != 0u ||
                !aligned16(tail->data) || ((tail->nb[1] | tail->nb[2]) & 15u) != 0u ||
                (bias_n != nullptr && !aligned16(bias_n->data));

            W14aConvFuseInfo info{};
            info.cat_node   = cat;
            info.cpy_node   = cpy;
            info.coef_node  = cf;
            info.bias_node  = bias_n;
            info.out_node   = tail;
            info.apply_silu = (silu_n != nullptr);
            info.use_inplace = use_inplace;
            info.sd_nb2     = sd_nb2;
            w14a_conv_map[i_tail] = static_cast<int>(w14a_conv_infos.size());
            w14a_conv_infos.push_back(info);
        }
    }

    static thread_local std::vector<OpUnit> op_units;
    static thread_local std::vector<MemRange> unit_reads;
    static thread_local std::vector<MemRange> unit_writes;
    op_units.clear();
    unit_reads.clear();
    unit_writes.clear();
    if (op_units.capacity() < real_nodes.size()) op_units.reserve(real_nodes.size());
    if (unit_reads.capacity() < real_nodes.size() * 4u) unit_reads.reserve(real_nodes.size() * 4u);
    if (unit_writes.capacity() < real_nodes.size() * 2u) unit_writes.reserve(real_nodes.size() * 2u);

    uint32_t cur_moe_swiglu_idx = 0, cur_moe_down_idx = 0;
    uint32_t cur_mega_router_idx = 0;
    static const bool no_mega_moe = std::getenv("GGML_KFD_NO_MEGA_MOE") != nullptr;
    static const bool no_mega_moe_router = std::getenv("GGML_KFD_MEGA_MOE_ROUTER_OFF") != nullptr;

    auto next_real_idx = [&](int from) -> int {
        int cur = (from >= 0 && from < n_nodes_g) ? next_real_arr[from] : -1;
        while (cur >= 0 && node_absorbed[cur]) cur = next_real_arr[cur];
        return cur;
    };
    auto is_valid_moe_ids = [&](const ggml_tensor* ids, uint32_t n_experts, int before_idx) -> bool {
        if (!ids || n_experts == 0u) return false;
        const ggml_tensor* root = ids;
        for (int d = 0; d < 8 && root->view_src; ++d) root = root->view_src;
        if (root->op != GGML_OP_ARGSORT && root->op != GGML_OP_TOP_K) return false;
        if (!root->src[0] || root->src[0]->ne[0] <= 0 ||
            static_cast<uint64_t>(root->src[0]->ne[0]) > static_cast<uint64_t>(n_experts)) return false;
        int prod_idx = -1;
        for (int j = before_idx - 1; j >= 0; --j) {
            const ggml_tensor* cj = cgraph->nodes[j];
            if (cj == root && (cj->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) { prod_idx = j; break; }
        }
        if (prod_idx < 0) return false;
        const MemRange id_r = tensor_range(ids);
        for (int j = prod_idx + 1; j < before_idx; ++j) {
            const ggml_tensor* n_ = cgraph->nodes[j];
            if (!n_ || (n_->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                n_->op == GGML_OP_NONE || n_->op == GGML_OP_VIEW ||
                n_->op == GGML_OP_RESHAPE || n_->op == GGML_OP_PERMUTE || n_->op == GGML_OP_TRANSPOSE) continue;
            if (ranges_overlap(tensor_range(n_), id_r)) return false;
        }
        return true;
    };
    auto append_simple_unit = [&](int u_idx) {
        ggml_tensor* un = cgraph->nodes[u_idx];
        OpUnit u{};
        u.node_idx = u_idx;
        u.fuse_kind = 0;
        u.fuse_end_idx = u_idx;
        u.gdn_l2_idx = gdn_l2_map[u_idx];
        u.conv_pf_idx = -1;
        u.moe_ids_valid = (un->op == GGML_OP_MUL_MAT_ID && un->src[0] && un->src[2])
            ? is_valid_moe_ids(un->src[2], static_cast<uint32_t>(un->src[0]->ne[2]), u_idx) : false;
        const uint64_t w8b_b23_s = (un->op == GGML_OP_MUL_MAT && un->src[1])
            ? (static_cast<uint64_t>(un->src[1]->ne[2]) * static_cast<uint64_t>(un->src[1]->ne[3])) : 0ULL;
        const bool w8b_gdn_scr_s = un->op == GGML_OP_MUL_MAT &&
            un->src[0] && un->src[1] && w8b_b23_s <= 0xffffffffULL &&
            w8b_wmma_sk64_factor(un->src[0], static_cast<uint32_t>(un->src[0]->ne[1]),
                static_cast<uint32_t>(un->src[1]->ne[1]), static_cast<uint32_t>(un->src[0]->ne[0]),
                static_cast<uint32_t>(w8b_b23_s)) > 1u;
        auto ssm_uses_scratch = [](const ggml_tensor* sn) -> bool {
            if (!sn || sn->op != GGML_OP_SSM_SCAN) return false;
            if (!sn->src[0] || !sn->src[1] || !sn->src[3]) return true;
            const int64_t nc = sn->src[0]->ne[0];
            const int64_t nr = sn->src[1]->ne[0];
            const int64_t nt = sn->src[1]->ne[2];
            return sn->src[3]->ne[0] == 1 && nr >= 8 && ((nc > 128 && nt >= 16) || (nc <= 128 && nt >= 64));
        };
        const bool gdn_wmma_scr_s = un->op == GGML_OP_GATED_DELTA_NET &&
            un->src[2] && un->src[3] && un->src[2]->ne[0] == 128 &&
            un->src[3]->ne[0] != 128 && un->src[2]->ne[2] >= 128;
        u.uses_scratch = (w8b_gdn_scr_s || gdn_wmma_scr_s || un->op == GGML_OP_FLASH_ATTN_EXT || un->op == GGML_OP_FLASH_ATTN_BACK ||
                          ssm_uses_scratch(un) ||
                          ((un->op == GGML_OP_ARGSORT || un->op == GGML_OP_TOP_K) && un->src[0] && un->src[0]->ne[0] > 8192) ||
                          un->op == GGML_OP_CONV_2D || un->op == GGML_OP_CONV_3D ||
                          un->op == GGML_OP_CONV_TRANSPOSE_1D || un->op == GGML_OP_CONV_TRANSPOSE_2D);
        u.uses_moe_buf = (un->op == GGML_OP_MUL_MAT_ID && un->src[2] && un->src[2]->ne[1] >= 2);
        u.mutates_opt_srcs = (un->op == GGML_OP_OPT_STEP_ADAMW || un->op == GGML_OP_OPT_STEP_SGD);
        u.is_anchor = u.mutates_opt_srcs || un->op == GGML_OP_FLASH_ATTN_BACK;
        u.read_off = static_cast<uint32_t>(unit_reads.size());
        u.write_off = static_cast<uint32_t>(unit_writes.size());
        u.r_min = UINTPTR_MAX; u.r_max = 0; u.w_min = UINTPTR_MAX; u.w_max = 0;
        auto add_w = [&](const ggml_tensor* t) {
            const MemRange r = tensor_range(t);
            if (r.lo < r.hi) {
                unit_writes.push_back(r);
                if (r.lo < u.w_min) u.w_min = r.lo;
                if (r.hi > u.w_max) u.w_max = r.hi;
            }
        };
        auto add_r = [&](const ggml_tensor* t) {
            const MemRange r = tensor_range(t);
            if (r.lo < r.hi) {
                unit_reads.push_back(r);
                if (r.lo < u.r_min) u.r_min = r.lo;
                if (r.hi > u.r_max) u.r_max = r.hi;
            }
        };
        add_w(un);
        if (un->op == GGML_OP_SET_ROWS && un->src[2]) add_w(un->src[2]);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor* st = un->src[s];
            if (!st) continue;
            if (u.gdn_l2_idx >= 0) {
                const GdnL2Info& gi = gdn_l2_infos[u.gdn_l2_idx];
                if (s == 0 && gi.q_raw) st = gi.q_raw;
                if (s == 1 && gi.k_raw) st = gi.k_raw;
                if (s == 2 && gi.v_raw) st = gi.v_raw;
            }
            add_r(st);
            if (u.mutates_opt_srcs && (s == 0 || (un->op == GGML_OP_OPT_STEP_ADAMW && (s == 2 || s == 3)))) add_w(st);
        }
        u.read_cnt = static_cast<uint32_t>(unit_reads.size()) - u.read_off;
        u.write_cnt = static_cast<uint32_t>(unit_writes.size()) - u.write_off;
        op_units.push_back(u);
    };

    for (size_t ri = 0; ri < real_nodes.size(); ++ri) {
        int i = real_nodes[ri];
        if (node_absorbed[i]) continue;
        ggml_tensor* node = cgraph->nodes[i];
        if (__builtin_expect(!supports_op(node), 0)) {
            if (do_capture) runtime.abort_capture();
            std::fprintf(stderr, "ggml-kfd: unsupported op %d (%s)\n",
                         static_cast<int>(node->op), ggml_op_name(node->op));
            return GGML_STATUS_FAILED;
        }
        int hoisted_pre_idx = -1;

        const bool ssm_scr_n = (node->op == GGML_OP_SSM_SCAN && node->src[0] && node->src[1] && node->src[3])
            ? (node->src[3]->ne[0] == 1 && node->src[1]->ne[0] >= 8 &&
               ((node->src[0]->ne[0] > 128 && node->src[1]->ne[2] >= 16) ||
                (node->src[0]->ne[0] <= 128 && node->src[1]->ne[2] >= 64)))
            : (node->op == GGML_OP_SSM_SCAN);
        const bool uses_scratch = (node->op == GGML_OP_FLASH_ATTN_EXT ||
                                   ssm_scr_n ||
                                   ((node->op == GGML_OP_ARGSORT || node->op == GGML_OP_TOP_K) && node->src[0] && node->src[0]->ne[0] > 8192) ||
                                   node->op == GGML_OP_CONV_2D || node->op == GGML_OP_CONV_3D ||
                                   node->op == GGML_OP_CONV_TRANSPOSE_1D || node->op == GGML_OP_CONV_TRANSPOSE_2D);
        const bool uses_moe_buf_base = (node->op == GGML_OP_MUL_MAT_ID && node->src[2] && node->src[2]->ne[1] >= 2);
        const bool mutates_opt_srcs = (node->op == GGML_OP_OPT_STEP_ADAMW ||
                                       node->op == GGML_OP_OPT_STEP_SGD);

        // Universal multi-op graph fusion (skipping intervening VIEW/RESHAPE metadata nodes):
        //  1=RMS_NORM+MUL, 2=SILU+MUL, 3=MV+ADD, 4=SIGMOID+MUL, 5=SCALE+UNARY, 6=UNARY+SCALE,
        //  7=ADD_CHAIN(3..8 inputs), 8=MV(gate)+MV(up)+GLU(SWIGLU), 9=MM_ID(gate)+MM_ID(up)+GLU(SWIGLU)
        int fuse_kind = 0;
        int fuse_end_idx = i;
        ggml_tensor* fuse_out = nullptr;
        const ggml_tensor* extra_srcs[8] = {};
        uint32_t extra_cnt = 0;
        int fuse_umode = -1;
        const ggml_tensor* sw_ag = nullptr;
        const ggml_tensor* sw_au = nullptr;
        ggml_tensor* fuse_out2 = nullptr;
        ggml_tensor* fuse_out3 = nullptr;
        if (conv_pf_map[i] >= 0) {
            const ConvPrefillFuseInfo& ci = conv_pf_infos[conv_pf_map[i]];
            fuse_kind = 37;
            fuse_end_idx = i;
            fuse_out = ci.silu_node;
            fuse_out2 = ci.cpy_node;
        } else if (w14a_conv_map[i] >= 0) {
            const W14aConvFuseInfo& ci = w14a_conv_infos[w14a_conv_map[i]];
            fuse_kind = 55;
            fuse_end_idx = i;
            fuse_out = ci.out_node;
            fuse_out2 = ci.cpy_node;
        }
        const ggml_tensor* f24_rope = nullptr;
        const ggml_tensor* f24_set_rows = nullptr;
        uint32_t f27_beta_first = 1u;
        float fuse_f0 = 0.0f, fuse_f1 = 0.0f, fuse_f2 = 1.0f, fuse_f3 = 0.0f;
        uint64_t f41_ops_ = 0ULL;
        uint32_t f41_n_ = 0u;
        float f41_p0_[6] = {}, f41_p1_[6] = {};
        uint64_t f32_gnb1_ = 0, f32_gnb2_ = 0, f32_gnb3_ = 0;
        uint64_t f32_dnb1_ = 0, f32_dnb2_ = 0, f32_dnb3_ = 0;
        const ggml_tensor* moe_bg_ = nullptr;
        const ggml_tensor* moe_bu_ = nullptr;
        const ggml_tensor* moe_bd_ = nullptr;
        uint64_t moe_ag_off_ = 0, moe_au_off_ = 0;
        uint64_t moe_bg_off_ = 0, moe_bu_off_ = 0;
        uint32_t moe_glu_op_ = 0;
        bool moe_use_wmma_ = false;

        const int i1 = next_real_idx(i);
        ggml_tensor* next_node = (i1 >= 0) ? cgraph->nodes[i1] : nullptr;
        if (fuse_kind == 0 && next_node && can_skip_producer(node)) {
            // 3-op FFN Gate + Up + SwiGLU fusion (dense m=1 and MoE m=1..4)
            const int i2 = next_real_idx(i1);
            ggml_tensor* third_node = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (third_node && can_skip_producer(next_node) &&
                third_node->op == GGML_OP_GLU && op_i32(third_node, 0) == GGML_GLU_OP_SWIGLU &&
                third_node->src[1] != nullptr &&
                ((third_node->src[0] == node && third_node->src[1] == next_node) ||
                 (third_node->src[0] == next_node && third_node->src[1] == node))) {
                const ggml_tensor* g_mm = third_node->src[0];
                const ggml_tensor* u_mm = third_node->src[1];
                if (node->op == GGML_OP_MUL_MAT && next_node->op == GGML_OP_MUL_MAT &&
                    op_i32(node, 1) == 0 && op_i32(next_node, 1) == 0 &&
                    !node->src[2] && !next_node->src[2] &&
                    node->src[1] == next_node->src[1] && node->src[1] &&
                    (node->src[1]->ne[1] == 1 ||
                     (node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
                      g_mm->src[0]->ne[1] <= 2048 && (node->src[1]->nb[1] & 15u) == 0)) &&
                    node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                    node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                    next_node->src[0]->ne[2] == 1 && next_node->src[0]->ne[3] == 1 &&
                    g_mm->src[0]->type == u_mm->src[0]->type &&
                    g_mm->src[0]->ne[0] == u_mm->src[0]->ne[0] && g_mm->src[0]->ne[1] == u_mm->src[0]->ne[1] &&
                    node->src[1]->type == GGML_TYPE_F32 && third_node->type == GGML_TYPE_F32 &&
                    node->src[1]->nb[0] == 4u && third_node->nb[0] == 4u &&
                    (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                    ggml_are_same_shape(node, third_node)) {
                    const ggml_type at = g_mm->src[0]->type;
                    const uint32_t kk = static_cast<uint32_t>(g_mm->src[0]->ne[0]);
                    const uint64_t aal = reinterpret_cast<uintptr_t>(g_mm->src[0]->data) |
                                         reinterpret_cast<uintptr_t>(u_mm->src[0]->data) |
                                         g_mm->src[0]->nb[1] | u_mm->src[0]->nb[1];
                    const bool no_ovl8 = !ranges_overlap(tensor_range(third_node), tensor_range(node->src[1])) &&
                                         !ranges_overlap(tensor_range(third_node), tensor_range(g_mm->src[0])) &&
                                         !ranges_overlap(tensor_range(third_node), tensor_range(u_mm->src[0]));
                    const bool bf16_zip_ok8 = (at == GGML_TYPE_BF16 && !kfd_zip_disabled() &&
                                               !is_tensor_written(g_mm->src[0]) && !is_tensor_written(u_mm->src[0]) &&
                                               ctx->registry->find_zip(g_mm->src[0]).has_value() &&
                                               ctx->registry->find_zip(u_mm->src[0]).has_value());
                    const bool ok_t = no_ovl8 && ((node->src[1]->ne[1] == 1)
                        ? ((bf16_zip_ok8 && (kk & 255u) == 0 && (aal & 15u) == 0) ||
                           (at == GGML_TYPE_Q8_0 && (kk & 31u) == 0 && (aal & 1u) == 0) ||
                           w14d_type_ok(at, kk, true, true) ||
                           ((at == GGML_TYPE_Q4_K || at == GGML_TYPE_Q5_K || at == GGML_TYPE_Q6_K) &&
                            w12_mvq_type_ok(at, kk, static_cast<uint32_t>(g_mm->src[0]->ne[1]), true) && (aal & 1u) == 0))
                        : ((bf16_zip_ok8 && g_mm->src[0]->ne[1] <= 8192 && kk >= 256u && (aal & 15u) == 0) ||
                           (at == GGML_TYPE_Q8_0 && (kk & 31u) == 0 && (aal & 1u) == 0)));
                    if (ok_t) {
                        fuse_kind = 8;
                        fuse_end_idx = i2;
                        fuse_out = third_node;
                        sw_ag = g_mm->src[0];
                        sw_au = u_mm->src[0];
                        extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au; extra_srcs[2] = node->src[1];
                        extra_cnt = 3;
                    }
                } else if (node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL_MAT_ID &&
                           !node->src[3] && !next_node->src[3] && !node->src[4] && !next_node->src[4] &&
                           node->src[1] == next_node->src[1] && node->src[2] == next_node->src[2] &&
                           g_mm->src[0]->type == u_mm->src[0]->type &&
                           (g_mm->src[0]->type == GGML_TYPE_Q8_0 || g_mm->src[0]->type == GGML_TYPE_Q4_K ||
                            g_mm->src[0]->type == GGML_TYPE_Q5_K || g_mm->src[0]->type == GGML_TYPE_Q6_K ||
                            (node->src[2]->ne[1] >= 2 && node->src[2]->ne[1] <= 8 &&
                             node->src[2]->ne[0] >= 1 && node->src[2]->ne[0] <= 16 &&
                             (node->src[2]->ne[0] * node->src[2]->ne[1] <= 128) &&
                             (g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16)) ||
                            (node->src[2]->ne[1] >= 8 &&
                             (g_mm->src[0]->type == GGML_TYPE_Q4_0 || g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16))) &&
                           g_mm->src[0]->ne[0] == u_mm->src[0]->ne[0] && g_mm->src[0]->ne[1] == u_mm->src[0]->ne[1] &&
                           g_mm->src[0]->ne[2] == u_mm->src[0]->ne[2] &&
                           (node->src[1]->type == GGML_TYPE_F32 || node->src[1]->type == GGML_TYPE_F16 || node->src[1]->type == GGML_TYPE_BF16) &&
                           third_node->type == GGML_TYPE_F32 &&
                           node->src[1]->nb[0] == ggml_type_size(node->src[1]->type) &&
                           (static_cast<uint32_t>(g_mm->src[0]->ne[0]) &
                            ((g_mm->src[0]->type == GGML_TYPE_Q4_K || g_mm->src[0]->type == GGML_TYPE_Q5_K || g_mm->src[0]->type == GGML_TYPE_Q6_K) ? 255u : 31u)) == 0 &&
                           ((reinterpret_cast<uintptr_t>(g_mm->src[0]->data) | reinterpret_cast<uintptr_t>(u_mm->src[0]->data) |
                             g_mm->src[0]->nb[1] | g_mm->src[0]->nb[2] | u_mm->src[0]->nb[1] | u_mm->src[0]->nb[2]) &
                            ((g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16) ? 15u : 1u)) == 0 &&
                           ggml_are_same_shape(node, third_node)) {
                    const uint32_t n_tok_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                    const uint32_t n_sl_  = static_cast<uint32_t>(node->src[2]->ne[0]);
                    const uint32_t n_exp_ = static_cast<uint32_t>(g_mm->src[0]->ne[2]);
                    const uint32_t n_out_ = static_cast<uint32_t>(g_mm->src[0]->ne[1]);
                    const uint32_t k_in_  = static_cast<uint32_t>(g_mm->src[0]->ne[0]);
                    const uint64_t tw = static_cast<uint64_t>(n_out_) * n_sl_ * n_tok_;
                    const bool f9_allow = false;
                    if (f9_allow &&
                        node->src[1]->type == GGML_TYPE_F32 &&
                        (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                        ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                        g_mm->src[0]->nb[1] <= 0x10000000ULL && u_mm->src[0]->nb[1] <= 0x10000000ULL &&
                        !ranges_overlap(tensor_range(third_node), tensor_range(g_mm->src[0])) &&
                        !ranges_overlap(tensor_range(third_node), tensor_range(u_mm->src[0])) &&
                        !ranges_overlap(tensor_range(third_node), tensor_range(node->src[1])) &&
                        !ranges_overlap(tensor_range(third_node), tensor_range(node->src[2])) &&
                        tw > 0 && tw <= 0xffffffffULL) {
                        fuse_kind = 9;
                        fuse_end_idx = i2;
                        fuse_out = third_node;
                        sw_ag = g_mm->src[0];
                        sw_au = u_mm->src[0];
                        extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au;
                        extra_srcs[2] = node->src[1]; extra_srcs[3] = node->src[2];
                        extra_cnt = 4;
                    } else if (false && !no_wmma_f29 &&
                               op_i32(node, 0) != GGML_PREC_F32 && op_i32(next_node, 0) != GGML_PREC_F32 &&
                               n_tok_ >= 8u && n_exp_ > 0u && n_exp_ <= 512u && n_tok_ < 65536u && n_sl_ < 65536u &&
                               n_out_ >= 32u && k_in_ >= 64u && (k_in_ & 63u) == 0u &&
                               !ranges_overlap(tensor_range(third_node), tensor_range(g_mm->src[0])) &&
                               !ranges_overlap(tensor_range(third_node), tensor_range(u_mm->src[0])) &&
                               !ranges_overlap(tensor_range(third_node), tensor_range(node->src[1])) &&
                               !ranges_overlap(tensor_range(third_node), tensor_range(node->src[2]))) {
                        const uint32_t P_t = n_sl_ * n_tok_;
                        const uint32_t avg_t = (P_t + n_exp_ - 1u) / n_exp_;
                        const uint32_t kp_10 = (k_in_ + 63u) & ~63u;
                        const uint64_t bpad_10 = static_cast<uint64_t>(P_t) * (kp_10 + 64u) * 2ULL;
                        const uint64_t f10_cap_ = (1024ULL << 20);
                        const bool f10_mem_ok = (bpad_10 + static_cast<uint64_t>(P_t) * 32ULL + 65536ULL <= f10_cap_);
                        const bool kq_f10 = kfd_moe_wmma_kquant(g_mm->src[0]->type);
                        const bool defer_q84_f10 = (g_mm->src[0]->type == GGML_TYPE_Q8_0 || g_mm->src[0]->type == GGML_TYPE_Q4_0) && (avg_t <= 64u);
                        const bool f10_ok = !defer_q84_f10 && ((n_tok_ >= 9u && avg_t >= 2u) || avg_t >= 9u);
                        const bool kq_f10_ok = kq_f10 && avg_t > 64u && node->src[1]->type == GGML_TYPE_F32 &&
                                               node->src[1]->ne[1] == 1 &&
                                               ((reinterpret_cast<uintptr_t>(node->src[1]->data) | node->src[1]->nb[2]) & 15u) == 0 &&
                                               static_cast<uint64_t>(P_t) * k_in_ * 2ULL <= (512ULL << 20);
                        if (f10_ok && (kq_f10 ? kq_f10_ok : f10_mem_ok)) {
                            fuse_kind = 10;
                            fuse_end_idx = i2;
                            fuse_out = third_node;
                            sw_ag = g_mm->src[0];
                            sw_au = u_mm->src[0];
                            extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au;
                            extra_srcs[2] = node->src[1]; extra_srcs[3] = node->src[2];
                            extra_cnt = 4;
                        }
                    }
                }
            }

            // 4-op FFN Gate + Up + UNARY(SILU) + MUL fusion (dense m=1, both graph orders!)
            if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT && !node->src[2] && !node->src[3] &&
                node->src[0] && node->src[1] && node->src[1]->ne[1] == 1 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == 4u &&
                (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0) {
                const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
                ggml_tensor* n3 = (i3 >= 0) ? cgraph->nodes[i3] : nullptr;
                if (third_node && n3 && can_skip_producer(next_node) && can_skip_producer(third_node) &&
                    n3->op == GGML_OP_MUL && n3->type == GGML_TYPE_F32 && n3->nb[0] == 4u &&
                    ggml_are_same_shape(node, n3)) {
                    const ggml_tensor* g_mm = nullptr;
                    const ggml_tensor* u_mm = nullptr;
                    // Order A: i=MUL_MAT(g), i1=SILU(g), i2=MUL_MAT(u), i3=MUL(i1, i2)
                    if (next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SILU &&
                        next_node->src[0] == node && third_node->op == GGML_OP_MUL_MAT &&
                        ((n3->src[0] == next_node && n3->src[1] == third_node) ||
                         (n3->src[1] == next_node && n3->src[0] == third_node))) {
                        g_mm = node;
                        u_mm = third_node;
                    }
                    // Order B: i=MUL_MAT(u), i1=MUL_MAT(g), i2=SILU(g), i3=MUL(i, i2)
                    else if (next_node->op == GGML_OP_MUL_MAT &&
                             third_node->op == GGML_OP_UNARY && op_i32(third_node, 0) == GGML_UNARY_OP_SILU &&
                             third_node->src[0] == next_node &&
                             ((n3->src[0] == third_node && n3->src[1] == node) ||
                              (n3->src[1] == third_node && n3->src[0] == node))) {
                        g_mm = next_node;
                        u_mm = node;
                    }
                    if (g_mm && u_mm && !g_mm->src[2] && !u_mm->src[2] &&
                        op_i32(g_mm, 1) == 0 && op_i32(u_mm, 1) == 0 &&
                        g_mm->src[1] == u_mm->src[1] &&
                        g_mm->src[0]->ne[2] == 1 && g_mm->src[0]->ne[3] == 1 &&
                        u_mm->src[0]->ne[2] == 1 && u_mm->src[0]->ne[3] == 1 &&
                        g_mm->src[0]->type == u_mm->src[0]->type &&
                        g_mm->src[0]->ne[0] == u_mm->src[0]->ne[0] &&
                        g_mm->src[0]->ne[1] == u_mm->src[0]->ne[1]) {
                        const ggml_type at = g_mm->src[0]->type;
                        const uint32_t kk = static_cast<uint32_t>(g_mm->src[0]->ne[0]);
                        const uint64_t aal = reinterpret_cast<uintptr_t>(g_mm->src[0]->data) |
                                             reinterpret_cast<uintptr_t>(u_mm->src[0]->data) |
                                             g_mm->src[0]->nb[1] | u_mm->src[0]->nb[1];
                        const uint32_t nn = static_cast<uint32_t>(g_mm->src[0]->ne[1]);
                        const bool no_ovl8 = !ranges_overlap(tensor_range(n3), tensor_range(node->src[1])) &&
                                             !ranges_overlap(tensor_range(n3), tensor_range(g_mm->src[0])) &&
                                             !ranges_overlap(tensor_range(n3), tensor_range(u_mm->src[0]));
                        const bool ok_w12_q = w12_mvq_type_ok(at, kk, nn, true) && (aal & 1u) == 0 &&
                                              !g_mm->src[3] && !u_mm->src[3];
                        const bool bf16_zip_ok4 = (at == GGML_TYPE_BF16 && (kk & 255u) == 0 && (aal & 15u) == 0 &&
                                                   !kfd_zip_disabled() &&
                                                   !is_tensor_written(g_mm->src[0]) && !is_tensor_written(u_mm->src[0]) &&
                                                   ctx->registry->find_zip(g_mm->src[0]).has_value() &&
                                                   ctx->registry->find_zip(u_mm->src[0]).has_value());
                        const bool ok_t = no_ovl8 && (ok_w12_q || bf16_zip_ok4 || ((nn <= 4096u) &&
                                          (at == GGML_TYPE_Q8_0 && (kk & 31u) == 0 && (aal & 1u) == 0)));
                        if (ok_t) {
                            fuse_kind = 8;
                            fuse_end_idx = i3;
                            fuse_out = n3;
                            sw_ag = g_mm->src[0];
                            sw_au = u_mm->src[0];
                            extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au; extra_srcs[2] = node->src[1];
                            extra_cnt = 3;
                        }
                    }
                }
            }

            // Wave-13A Universal 3-op fusion (fuse_kind = 48) disabled (k_mm2_add_f32_kn4 consolidated)
            if (false && fuse_kind == 0 &&
                node->op == GGML_OP_MUL_MAT && next_node->op == GGML_OP_MUL_MAT &&
                third_node && third_node->op == GGML_OP_ADD && can_skip_producer(next_node) &&
                ((third_node->src[0] == node && third_node->src[1] == next_node) ||
                 (third_node->src[0] == next_node && third_node->src[1] == node)) &&
                op_i32(node, 1) == 0 && op_i32(next_node, 1) == 0 &&
                !node->src[2] && !node->src[3] && !next_node->src[2] && !next_node->src[3] &&
                node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
                const ggml_tensor* a1 = node->src[0];
                const ggml_tensor* b1 = node->src[1];
                const ggml_tensor* a2 = next_node->src[0];
                const ggml_tensor* b2 = next_node->src[1];
                if (a1->type == GGML_TYPE_F32 && b1->type == GGML_TYPE_F32 &&
                    a2->type == GGML_TYPE_F32 && b2->type == GGML_TYPE_F32 &&
                    node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 && third_node->type == GGML_TYPE_F32 &&
                    a1->nb[0] == sizeof(float) && b1->nb[0] == sizeof(float) &&
                    a2->nb[0] == sizeof(float) && b2->nb[0] == sizeof(float) &&
                    third_node->nb[0] == sizeof(float) &&
                    ggml_are_same_shape(node, next_node) && ggml_are_same_shape(node, third_node) &&
                    a1->ne[1] >= 1 && a1->ne[1] <= 4 &&
                    a1->ne[0] >= 1 && a1->ne[0] <= 4 &&
                    a2->ne[0] >= 1 && a2->ne[0] <= 4 &&
                    b1->ne[1] >= 1 && a1->ne[2] > 0 && a1->ne[3] > 0 && a2->ne[2] > 0 && a2->ne[3] > 0 &&
                    (b1->ne[2] % a1->ne[2]) == 0 && (b1->ne[3] % a1->ne[3]) == 0 &&
                    (b2->ne[2] % a2->ne[2]) == 0 && (b2->ne[3] % a2->ne[3]) == 0 &&
                    static_cast<uint64_t>(b1->ne[2]) * static_cast<uint64_t>(b1->ne[3]) <= 0xffffffffULL) {
                    const MemRange r_n1  = tensor_range(node);
                    const MemRange r_a1  = tensor_range(a1);
                    const MemRange r_b1  = tensor_range(b1);
                    const MemRange r_a2  = tensor_range(a2);
                    const MemRange r_b2  = tensor_range(b2);
                    const MemRange r_out = tensor_range(third_node);
                    auto same_exact_lay = [](const ggml_tensor* dst, const ggml_tensor* src) -> bool {
                        return dst->data == src->data && ggml_are_same_shape(dst, src) &&
                               dst->nb[0] == src->nb[0] && dst->nb[1] == src->nb[1] &&
                               dst->nb[2] == src->nb[2] && dst->nb[3] == src->nb[3] &&
                               dst->nb[1] >= static_cast<size_t>(dst->ne[0]) * sizeof(float);
                    };
                    const bool ind_mm2 = !ranges_overlap(r_n1, r_a2) && !ranges_overlap(r_n1, r_b2);
                    const bool a_safe  = !ranges_overlap(r_out, r_a1) && !ranges_overlap(r_out, r_a2);
                    const bool b1_safe = !ranges_overlap(r_out, r_b1) ||
                                         (same_exact_lay(third_node, b1) && !ranges_overlap(r_b1, r_b2) &&
                                          !ranges_overlap(r_b1, r_a1) && !ranges_overlap(r_b1, r_a2));
                    const bool b2_safe = !ranges_overlap(r_out, r_b2) ||
                                         (same_exact_lay(third_node, b2) && !ranges_overlap(r_b2, r_b1) &&
                                          !ranges_overlap(r_b2, r_a1) && !ranges_overlap(r_b2, r_a2));
                    if (ind_mm2 && a_safe && b1_safe && b2_safe) {
                        fuse_kind = 48;
                        fuse_end_idx = i2;
                        fuse_out = third_node;
                        extra_srcs[0] = a2;
                        extra_srcs[1] = b2;
                        extra_cnt = 2;
                    }
                }
            }

            // Chained contiguous F32 ADD (3..8 inputs in ONE launch!)
            if (fuse_kind == 0 && node->op == GGML_OP_ADD && next_node->op == GGML_OP_ADD &&
                node->type == GGML_TYPE_F32 && node->src[0] && node->src[1] &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node->src[0], node) && ggml_are_same_shape(node->src[1], node) &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                aligned16(node->src[0]->data) && aligned16(node->src[1]->data) && aligned16(node->data)) {
                const uint64_t tot = static_cast<uint64_t>(ggml_nelements(node));
                if ((tot & 3u) == 0 && tot > 0 && tot <= 0xffffffffULL) {
                    const ggml_tensor* add_ins[8];
                    add_ins[0] = node->src[0];
                    add_ins[1] = node->src[1];
                    uint32_t acnt = 2u;
                    ggml_tensor* cur = node;
                    int cur_idx = i;
                    while (acnt < 8u) {
                        if (!can_skip_producer(cur)) break;
                        int ni = next_real_idx(cur_idx);
                        if (ni < 0) break;
                        ggml_tensor* nn = cgraph->nodes[ni];
                        if (nn->op != GGML_OP_ADD || nn->type != GGML_TYPE_F32 ||
                            (nn->src[0] != cur && nn->src[1] != cur)) break;
                        const ggml_tensor* oth = (nn->src[0] == cur) ? nn->src[1] : nn->src[0];
                        if (!oth || oth->type != GGML_TYPE_F32 ||
                            !ggml_are_same_shape(oth, cur) || !ggml_are_same_shape(nn, cur) ||
                            !ggml_is_contiguous(oth) || !ggml_is_contiguous(nn) ||
                            !aligned16(oth->data) || !aligned16(nn->data)) break;
                        add_ins[acnt++] = oth;
                        cur = nn;
                        cur_idx = ni;
                    }
                    if (acnt >= 3u) {
                        fuse_kind = 7;
                        fuse_end_idx = cur_idx;
                        fuse_out = cur;
                        for (uint32_t a_ = 0; a_ < acnt; ++a_) extra_srcs[a_] = add_ins[a_];
                        extra_cnt = acnt;
                    }
                }
            }

            if (fuse_kind == 0 && node->op == GGML_OP_RMS_NORM && next_node->op == GGML_OP_MUL &&
                (next_node->src[0] == node || next_node->src[1] == node)) {
                const ggml_tensor* w = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                const ggml_tensor* x = node->src[0];
                if (x && w && x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(node, next_node) &&
                    x->nb[0] == 4u && w->nb[0] == 4u && next_node->nb[0] == 4u &&
                    (node->ne[0] & 3u) == 0 && w->ne[0] == node->ne[0] &&
                    (w->ne[1] == 1 || w->ne[1] == node->ne[1]) &&
                    (w->ne[2] == 1 || w->ne[2] == node->ne[2]) &&
                    (w->ne[3] == 1 || w->ne[3] == node->ne[3]) &&
                    aligned16(x->data) && aligned16(w->data) && aligned16(next_node->data) &&
                    ((x->nb[1] | x->nb[2] | x->nb[3] | w->nb[1] | w->nb[2] | w->nb[3] |
                      next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0) {
                    const MemRange r1_d = tensor_range(next_node);
                    const MemRange r1_x = tensor_range(x);
                    const MemRange r1_w = tensor_range(w);
                    const bool f1_dx_ok = !ranges_overlap(r1_d, r1_x) ||
                        (next_node->data == x->data && next_node->nb[1] == x->nb[1] &&
                         next_node->nb[2] == x->nb[2] && next_node->nb[3] == x->nb[3]);
                    if (f1_dx_ok && !ranges_overlap(r1_d, r1_w)) {
                    fuse_kind = 1; fuse_end_idx = i1; fuse_out = next_node;
                    extra_srcs[0] = w; extra_cnt = 1;
                    // Upgrade f1 -> f24: RMS_NORM + MUL + ROPE (+ optional F16 SET_ROWS!)
                    const int i2_r = next_real_idx(i1);
                    if (i2_r >= 0 && node->ne[0] <= 512) {
                        ggml_tensor* n2 = cgraph->nodes[i2_r];
                        if (n2 && n2->op == GGML_OP_ROPE && n2->src[0] && n2->src[1] &&
                            same_or_view_of(n2->src[0], next_node) &&
                            n2->src[0]->data == next_node->data &&
                            ggml_are_same_shape(n2->src[0], next_node) &&
                            n2->src[0]->nb[0] == next_node->nb[0] && n2->src[0]->nb[1] == next_node->nb[1] &&
                            n2->src[0]->nb[2] == next_node->nb[2] && n2->src[0]->nb[3] == next_node->nb[3] &&
                            ggml_are_same_shape(n2, next_node) &&
                            n2->type == GGML_TYPE_F32 && n2->nb[0] == 4u &&
                            n2->src[1]->type == GGML_TYPE_I32 &&
                            (!n2->src[2] || (n2->src[2]->type == GGML_TYPE_F32 && !same_or_view_of(n2->src[2], next_node) && !same_or_view_of(n2->src[2], node))) &&
                            op_i32(n2, 1) >= 0 &&
                            op_i32(n2, 2) != 24 && // non-vision RoPE
                            is_dead_outside(next_node, i1 + 1, i2_r)) {
                            const MemRange r24_d = tensor_range(n2);
                            const bool f24_dx_ok = !ranges_overlap(r24_d, r1_x) ||
                                (n2->data == x->data && n2->nb[1] == x->nb[1] &&
                                 n2->nb[2] == x->nb[2] && n2->nb[3] == x->nb[3]);
                            const bool f24_r_ok = f24_dx_ok &&
                                !ranges_overlap(r24_d, r1_w) &&
                                !ranges_overlap(r24_d, tensor_range(n2->src[1])) &&
                                (!n2->src[2] || !ranges_overlap(r24_d, tensor_range(n2->src[2])));
                            if (f24_r_ok) {
                            fuse_kind = 24;
                            fuse_end_idx = i2_r;
                            fuse_out = n2;
                            f24_rope = n2;
                            extra_srcs[1] = n2->src[1];
                            extra_cnt = 2;
                            if (n2->src[2]) { extra_srcs[2] = n2->src[2]; extra_cnt = 3; }
                            // Check optional 4th op: SET_ROWS into F16 KV cache!
                            const int i3_sr = next_real_idx(i2_r);
                            if (i3_sr >= 0 && n2->ne[3] == 1) {
                                ggml_tensor* n3 = cgraph->nodes[i3_sr];
                                if (n3 && n3->op == GGML_OP_SET_ROWS &&
                                    n3->src[0] && n3->src[1] && n3->src[2] &&
                                    same_or_view_of(n3->src[0], n2) &&
                                    n3->src[0]->data == n2->data &&
                                    n3->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n3->src[0]) &&
                                    n3->src[2]->type == GGML_TYPE_F16 && n3->src[2]->nb[0] == 2u &&
                                    n3->src[0]->ne[0] == n2->ne[0] * n2->ne[1] &&
                                    n3->src[0]->ne[1] == n2->ne[2] &&
                                    n3->src[0]->ne[2] == 1 && n3->src[0]->ne[3] == 1 &&
                                    n3->src[2]->ne[0] == n3->src[0]->ne[0] &&
                                    (n3->src[1]->type == GGML_TYPE_I64 || n3->src[1]->type == GGML_TYPE_I32) &&
                                    n3->src[1]->ne[0] == n2->ne[2] &&
                                    n3->src[1]->ne[1] == 1 && n3->src[1]->ne[2] == 1 &&
                                    !ranges_overlap(tensor_range(n3->src[2]), r1_x) &&
                                    !ranges_overlap(tensor_range(n3->src[2]), r1_w) &&
                                    !ranges_overlap(tensor_range(n3->src[2]), tensor_range(n2->src[1])) &&
                                    (!n2->src[2] || !ranges_overlap(tensor_range(n3->src[2]), tensor_range(n2->src[2]))) &&
                                    !ranges_overlap(tensor_range(n3->src[2]), tensor_range(n3->src[1])) &&
                                    is_dead_outside(n2, i2_r + 1, i3_sr)) {
                                    f24_set_rows = n3;
                                    fuse_end_idx = i3_sr;
                                    fuse_out = n3;
                                    extra_srcs[extra_cnt++] = n3->src[1];
                                }
                            }
                            }
                        } else if (n2 && n2->op == GGML_OP_SET_ROWS && next_node->ne[3] == 1 &&
                                   n2->src[0] && n2->src[1] && n2->src[2] &&
                                   same_or_view_of(n2->src[0], next_node) &&
                                   n2->src[0]->data == next_node->data &&
                                   n2->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n2->src[0]) &&
                                   n2->src[2]->type == GGML_TYPE_F16 && n2->src[2]->nb[0] == 2u &&
                                   n2->src[0]->ne[0] == next_node->ne[0] * next_node->ne[1] &&
                                   n2->src[0]->ne[1] == next_node->ne[2] &&
                                   n2->src[0]->ne[2] == 1 && n2->src[0]->ne[3] == 1 &&
                                   n2->src[2]->ne[0] == n2->src[0]->ne[0] &&
                                   (n2->src[1]->type == GGML_TYPE_I64 || n2->src[1]->type == GGML_TYPE_I32) &&
                                   n2->src[1]->ne[0] == next_node->ne[2] &&
                                   n2->src[1]->ne[1] == 1 && n2->src[1]->ne[2] == 1 &&
                                   !ranges_overlap(tensor_range(n2->src[2]), r1_x) &&
                                   !ranges_overlap(tensor_range(n2->src[2]), r1_w) &&
                                   !ranges_overlap(tensor_range(n2->src[2]), tensor_range(n2->src[1])) &&
                                   is_dead_outside(next_node, i1 + 1, i2_r)) {
                            // Upgrade f1 -> f24: RMS_NORM + MUL(w) + SET_ROWS(F16) (eliminates F32 round-trip!)
                            fuse_kind = 24;
                            fuse_end_idx = i2_r;
                            fuse_out = n2;
                            f24_rope = nullptr;
                            f24_set_rows = n2;
                            extra_srcs[1] = n2->src[1];
                            extra_cnt = 2;
                        } else if (n2 && n2->op == GGML_OP_UNARY &&
                                   (op_i32(n2, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n2, 0) == GGML_UNARY_OP_SILU) &&
                                   n2->src[0] && can_skip_producer(n2)) {
                            // Upgrade f1 -> f28: RMS_NORM + MUL(w) + UNARY(SIGMOID/SILU, z) + MUL (GDN output norm+gate!)
                            const int i3_m = next_real_idx(i2_r);
                            ggml_tensor* n3 = (i3_m >= 0) ? cgraph->nodes[i3_m] : nullptr;
                            if (n3 && n3->op == GGML_OP_MUL && n3->src[0] && n3->src[1] &&
                                (n3->src[0] == n2 || n3->src[1] == n2)) {
                                const ggml_tensor* other_n = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                                const ggml_tensor* z = n2->src[0];
                                if (same_or_view_of(other_n, next_node) && other_n->data == next_node->data &&
                                    ggml_are_same_shape(other_n, next_node) &&
                                    ggml_are_same_shape(z, next_node) && ggml_are_same_shape(n3, next_node) &&
                                    z->type == GGML_TYPE_F32 && n3->type == GGML_TYPE_F32 &&
                                    z->nb[0] == 4u && n3->nb[0] == 4u &&
                                    aligned16(z->data) && aligned16(n3->data) &&
                                    ((z->nb[1] | z->nb[2] | z->nb[3] | n3->nb[1] | n3->nb[2] | n3->nb[3]) & 15u) == 0 &&
                                    is_dead_outside(next_node, i1 + 1, i3_m)) {
                                    fuse_kind = 28;
                                    fuse_umode = (op_i32(n2, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                                    fuse_end_idx = i3_m;
                                    fuse_out = n3;
                                    extra_srcs[1] = z;
                                    extra_cnt = 2;
                                }
                            }
                        } else if (n2 && n2->op != GGML_OP_FLASH_ATTN_EXT && n2->op != GGML_OP_FLASH_ATTN_BACK &&
                                   n2->op != GGML_OP_ARGSORT && n2->op != GGML_OP_TOP_K &&
                                   n2->op != GGML_OP_CONV_2D && n2->op != GGML_OP_CONV_3D &&
                                   n2->op != GGML_OP_CONV_TRANSPOSE_1D && n2->op != GGML_OP_CONV_TRANSPOSE_2D &&
                                   n2->op != GGML_OP_SET_ROWS && n2->op != GGML_OP_SET && n2->op != GGML_OP_ACC &&
                                   n2->op != GGML_OP_OPT_STEP_ADAMW && n2->op != GGML_OP_OPT_STEP_SGD &&
                                   !(n2->op == GGML_OP_MUL_MAT_ID && n2->src[2] && n2->src[2]->ne[1] >= 8) &&
                                   supports_op(n2)) {
                            // Qwen3.5 GDN pattern: RMS_NORM + MUL(w) -> independent z_proj(MUL_MAT) -> UNARY(SILU/SIGMOID, z) + MUL!
                            const int i3_u = next_real_idx(i2_r);
                            const int i4_m = (i3_u >= 0) ? next_real_idx(i3_u) : -1;
                            if (i4_m >= 0) {
                                ggml_tensor* n3 = cgraph->nodes[i3_u];
                                ggml_tensor* n4 = cgraph->nodes[i4_m];
                                if (n3 && n4 && n3->op == GGML_OP_UNARY &&
                                    (op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n3, 0) == GGML_UNARY_OP_SILU) &&
                                    n3->src[0] && can_skip_producer(n3) &&
                                    n4->op == GGML_OP_MUL && n4->src[0] && n4->src[1] &&
                                    (n4->src[0] == n3 || n4->src[1] == n3)) {
                                    const ggml_tensor* other_n = (n4->src[0] == n3) ? n4->src[1] : n4->src[0];
                                    const ggml_tensor* z = n3->src[0];
                                    if (same_or_view_of(z, n2) &&
                                        same_or_view_of(other_n, next_node) && other_n->data == next_node->data &&
                                        ggml_are_same_shape(other_n, next_node) &&
                                        ggml_are_same_shape(z, next_node) && ggml_are_same_shape(n4, next_node) &&
                                        z->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                                        z->nb[0] == 4u && n4->nb[0] == 4u &&
                                        aligned16(z->data) && aligned16(n4->data) &&
                                        ((z->nb[1] | z->nb[2] | z->nb[3] | n4->nb[1] | n4->nb[2] | n4->nb[3]) & 15u) == 0 &&
                                        is_dead_outside(next_node, i1 + 1, i4_m)) {
                                        // Verify n2 is 100% disjoint from {node, next_node} (no RAW/WAR/WAW)
                                        const MemRange n2_w = tensor_range(n2);
                                        const MemRange rn_r0 = tensor_range(node->src[0]);
                                        const MemRange rn_rw = tensor_range(w);
                                        const MemRange rn_w0 = tensor_range(node);
                                        const MemRange rn_w1 = tensor_range(next_node);
                                        bool disjoint = !ranges_overlap(n2_w, rn_r0) && !ranges_overlap(n2_w, rn_rw) &&
                                                        !ranges_overlap(n2_w, rn_w0) && !ranges_overlap(n2_w, rn_w1);
                                        for (int s_ = 0; s_ < GGML_MAX_SRC && disjoint; ++s_) {
                                            if (!n2->src[s_]) continue;
                                            const MemRange sr = tensor_range(n2->src[s_]);
                                            if (ranges_overlap(sr, rn_w0) || ranges_overlap(sr, rn_w1)) disjoint = false;
                                        }
                                        if (disjoint) {
                                            hoisted_pre_idx = i2_r;
                                            fuse_kind = 28;
                                            fuse_umode = (op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                                            fuse_end_idx = i4_m;
                                            fuse_out = n4;
                                            extra_srcs[1] = z;
                                            extra_cnt = 2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Wave-13F: Upgrade f1 -> f42: RMS_NORM(x) + MUL(w) + ADD(res) (Post-Norm + Residual Add!)
                    if (fuse_kind == 1 && i2_r >= 0 && can_skip_producer(next_node)) {
                        ggml_tensor* n2 = cgraph->nodes[i2_r];
                        if (n2 && n2->op == GGML_OP_ADD && n2->src[0] && n2->src[1] &&
                            (n2->src[0] == next_node || n2->src[1] == next_node)) {
                            const ggml_tensor* res = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                            if (res && res->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                                ggml_are_same_shape(next_node, n2) &&
                                res->nb[0] == 4u && n2->nb[0] == 4u &&
                                res->ne[0] == node->ne[0] &&
                                (res->ne[1] == 1 || res->ne[1] == node->ne[1]) &&
                                (res->ne[2] == 1 || res->ne[2] == node->ne[2]) &&
                                (res->ne[3] == 1 || res->ne[3] == node->ne[3]) &&
                                aligned16(res->data) && aligned16(n2->data) &&
                                ((res->nb[1] | res->nb[2] | res->nb[3] |
                                  n2->nb[1] | n2->nb[2] | n2->nb[3]) & 15u) == 0u) {
                                const MemRange r_d = tensor_range(n2);
                                const MemRange r_x = tensor_range(x);
                                const MemRange r_w = tensor_range(w);
                                const MemRange r_r = tensor_range(res);
                                const bool res_bcast = (res->ne[1] != n2->ne[1] || res->ne[2] != n2->ne[2] || res->ne[3] != n2->ne[3]);
                                const bool dx_ok = !ranges_overlap(r_d, r_x) ||
                                    (n2->data == x->data && n2->nb[1] == x->nb[1] && n2->nb[2] == x->nb[2] && n2->nb[3] == x->nb[3]);
                                const bool dr_ok = !ranges_overlap(r_d, r_r) ||
                                    (!res_bcast && n2->data == res->data && n2->nb[1] == res->nb[1] && n2->nb[2] == res->nb[2] && n2->nb[3] == res->nb[3]);
                                if (dx_ok && dr_ok && !ranges_overlap(r_d, r_w)) {
                                    fuse_kind = 49;
                                    fuse_end_idx = i2_r;
                                    fuse_out = n2;
                                    extra_srcs[1] = res;
                                    extra_cnt = 2;
                                    fuse_f0 = 1.0f;
                                }
                            }
                        }
                    }
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_NORM && next_node->op == GGML_OP_MUL &&
                       (next_node->src[0] == node || next_node->src[1] == node)) {
                // Wave-14A Fusion 52: Universal LayerNorm NORM(x) + MUL(w) [+ optional ADD(b)]
                const ggml_tensor* w = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                const ggml_tensor* x = node->src[0];
                const uint64_t rows52 = static_cast<uint64_t>(node->ne[1]) * node->ne[2] * node->ne[3];
                if (x && w && rows52 > 0ULL && rows52 <= 0xffffffffULL &&
                    node->ne[0] > 0 && static_cast<uint64_t>(node->ne[0]) <= 0xffffffffULL &&
                    x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(node, next_node) &&
                    x->nb[0] == 4u && w->nb[0] == 4u && next_node->nb[0] == 4u &&
                    (node->ne[0] & 3u) == 0 && w->ne[0] == node->ne[0] &&
                    (w->ne[1] == 1 || w->ne[1] == node->ne[1]) &&
                    (w->ne[2] == 1 || w->ne[2] == node->ne[2]) &&
                    (w->ne[3] == 1 || w->ne[3] == node->ne[3]) &&
                    aligned16(x->data) && aligned16(w->data) && aligned16(next_node->data) &&
                    ((x->nb[1] | x->nb[2] | x->nb[3] | w->nb[1] | w->nb[2] | w->nb[3] |
                      next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0u) {
                    const MemRange r_x = tensor_range(x), r_w = tensor_range(w), r_d1 = tensor_range(next_node);
                    const bool d1_x_ok = !ranges_overlap(r_d1, r_x) ||
                        (next_node->data == x->data && next_node->nb[1] == x->nb[1] &&
                         next_node->nb[2] == x->nb[2] && next_node->nb[3] == x->nb[3]);
                    if (d1_x_ok && !ranges_overlap(r_d1, r_w)) {
                        fuse_kind = 52; fuse_end_idx = i1; fuse_out = next_node;
                        extra_srcs[0] = w; extra_cnt = 1;
                    }
                    const int i2_ln = next_real_idx(i1);
                    if (i2_ln >= 0 && can_skip_producer(next_node)) {
                        ggml_tensor* n2 = cgraph->nodes[i2_ln];
                        if (n2 && n2->op == GGML_OP_ADD && n2->src[0] && n2->src[1] &&
                            (n2->src[0] == next_node || n2->src[1] == next_node)) {
                            const ggml_tensor* b = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                            if (b && b->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                                ggml_are_same_shape(next_node, n2) &&
                                b->nb[0] == 4u && n2->nb[0] == 4u && b->ne[0] == node->ne[0] &&
                                (b->ne[1] == 1 || b->ne[1] == node->ne[1]) &&
                                (b->ne[2] == 1 || b->ne[2] == node->ne[2]) &&
                                (b->ne[3] == 1 || b->ne[3] == node->ne[3]) &&
                                aligned16(b->data) && aligned16(n2->data) &&
                                ((b->nb[1] | b->nb[2] | b->nb[3] | n2->nb[1] | n2->nb[2] | n2->nb[3]) & 15u) == 0u) {
                                const MemRange r_b = tensor_range(b), r_d2 = tensor_range(n2);
                                const bool b_bcast = (b->ne[1] != n2->ne[1] || b->ne[2] != n2->ne[2] || b->ne[3] != n2->ne[3]);
                                const bool d2_x_ok = !ranges_overlap(r_d2, r_x) ||
                                    (n2->data == x->data && n2->nb[1] == x->nb[1] &&
                                     n2->nb[2] == x->nb[2] && n2->nb[3] == x->nb[3]);
                                const bool d2_b_ok = !ranges_overlap(r_d2, r_b) ||
                                    (!b_bcast && n2->data == b->data && n2->nb[1] == b->nb[1] &&
                                     n2->nb[2] == b->nb[2] && n2->nb[3] == b->nb[3]);
                                if (d2_x_ok && d2_b_ok && !ranges_overlap(r_d2, r_w)) {
                                    fuse_kind = 52; fuse_end_idx = i2_ln; fuse_out = n2;
                                    extra_srcs[0] = w; extra_srcs[1] = b; extra_cnt = 2;
                                }
                            }
                        }
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_UNARY &&
                       (op_i32(node, 0) == GGML_UNARY_OP_SILU || op_i32(node, 0) == GGML_UNARY_OP_SIGMOID) &&
                       next_node->op == GGML_OP_MUL &&
                       (next_node->src[0] == node || next_node->src[1] == node)) {
                const ggml_tensor* y = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                const ggml_tensor* x = node->src[0];
                const uint64_t tot = static_cast<uint64_t>(ggml_nelements(next_node));
                const bool x_ok_contig = x && ggml_is_contiguous(x);
                const bool x_ok_strided = x && !x_ok_contig && x->nb[0] == 4u && (x->ne[0] & 3u) == 0 &&
                                          ((x->nb[1] | x->nb[2] | x->nb[3]) & 15u) == 0;
                if (x && y && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                    next_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(x, y) && ggml_are_same_shape(x, next_node) &&
                    (x_ok_contig || x_ok_strided) && ggml_is_contiguous(y) && ggml_is_contiguous(next_node) &&
                    (tot & 3u) == 0 && tot <= 0xffffffffULL &&
                    aligned16(x->data) && aligned16(y->data) && aligned16(next_node->data)) {
                    fuse_kind = (op_i32(node, 0) == GGML_UNARY_OP_SILU) ? 2 : 4;
                    fuse_end_idx = i1; fuse_out = next_node;
                    extra_srcs[0] = y; extra_cnt = 1;
                }
            }
            // Wave-13F: Universal 2..4 Op F32 Elementwise Chain (SCALE/CLAMP/SQR/SQRT/LEAKY_RELU/UNARY)
            if (fuse_kind == 0) {
                auto elem_stage_code = [](const ggml_tensor* t, float& p0, float& p1) -> uint32_t {
                    p0 = 0.0f; p1 = 0.0f;
                    if (!t || t->type != GGML_TYPE_F32) return 0u;
                    switch (t->op) {
                        case GGML_OP_SCALE:      p0 = op_f32(t, 0); p1 = op_f32(t, 1); return 1u;
                        case GGML_OP_CLAMP:      p0 = op_f32(t, 0); p1 = op_f32(t, 1); return 2u;
                        case GGML_OP_SQR:        return 3u;
                        case GGML_OP_SQRT:       return 4u;
                        case GGML_OP_LEAKY_RELU: p0 = op_f32(t, 0); return 16u;
                        case GGML_OP_UNARY: {
                            switch (op_i32(t, 0)) {
                                case GGML_UNARY_OP_RELU:       return 5u;
                                case GGML_UNARY_OP_SILU:       return 6u;
                                case GGML_UNARY_OP_SIGMOID:    return 7u;
                                case GGML_UNARY_OP_TANH:       return 8u;
                                case GGML_UNARY_OP_EXP:        return 9u;
                                case GGML_UNARY_OP_GELU:       return 10u;
                                case GGML_UNARY_OP_GELU_ERF:   return 11u;
                                case GGML_UNARY_OP_GELU_QUICK: return 12u;
                                case GGML_UNARY_OP_SOFTPLUS:   return 13u;
                                case GGML_UNARY_OP_NEG:        return 14u;
                                case GGML_UNARY_OP_ABS:        return 15u;
                                default: return 0u;
                            }
                        }
                        default: return 0u;
                    }
                };
                float sp0 = 0.0f, sp1 = 0.0f;
                const uint32_t op0 = elem_stage_code(node, sp0, sp1);
                const ggml_tensor* x0 = node->src[0];
                const uint64_t tot = op0 ? static_cast<uint64_t>(ggml_nelements(node)) : 0ULL;
                if (op0 != 0u && x0 && x0->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(x0) && ggml_is_contiguous(node) &&
                    static_cast<uint64_t>(ggml_nelements(x0)) == tot &&
                    (tot & 3u) == 0u && tot > 0ULL && tot <= 0xffffffffULL &&
                    aligned16(x0->data) && aligned16(node->data)) {
                    uint32_t ops_c[6] = {op0, 0u, 0u, 0u, 0u, 0u};
                    float cp0[6] = {sp0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float cp1[6] = {sp1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t clen = 1u;
                    ggml_tensor* cur = node;
                    int cur_idx = i;
                    while (clen < 6u && can_skip_producer(cur)) {
                        const int ni = next_real_idx(cur_idx);
                        if (ni < 0) break;
                        ggml_tensor* nn = cgraph->nodes[ni];
                        float np0 = 0.0f, np1 = 0.0f;
                        const uint32_t nop = elem_stage_code(nn, np0, np1);
                        if (nop == 0u || nn->src[0] != cur || !ggml_is_contiguous(nn) ||
                            static_cast<uint64_t>(ggml_nelements(nn)) != tot || !aligned16(nn->data)) break;
                        ops_c[clen] = nop; cp0[clen] = np0; cp1[clen] = np1;
                        ++clen;
                        cur = nn;
                        cur_idx = ni;
                    }
                    const bool skip_hc_post = (clen == 2u && ops_c[0] == 7u && ops_c[1] == 1u &&
                                               next_real_idx(cur_idx) >= 0 &&
                                               cgraph->nodes[next_real_idx(cur_idx)]->op == GGML_OP_DSV4_HC_POST);
                    if (clen >= 2u && !skip_hc_post) {
                        const MemRange r_d = tensor_range(cur);
                        const MemRange r_x = tensor_range(x0);
                        if (!ranges_overlap(r_d, r_x) || cur->data == x0->data) {
                            fuse_kind = 51;
                            fuse_end_idx = cur_idx;
                            fuse_out = cur;
                            f41_ops_ = 0ULL;
                            for (uint32_t k_ = 0u; k_ < 6u; ++k_) {
                                f41_ops_ |= (static_cast<uint64_t>(ops_c[k_]) << (k_ * 8u));
                                f41_p0_[k_] = cp0[k_];
                                f41_p1_[k_] = cp1[k_];
                            }
                            f41_n_ = clen;
                        }
                    }
                }
            }
            if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT && next_node->op == GGML_OP_ADD &&
                       (next_node->src[0] == node || next_node->src[1] == node)) {
                const ggml_tensor* other = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                if (other && can_fast_mv_fused(node, next_node, other)) {
                    fuse_kind = 3; fuse_end_idx = i1; fuse_out = next_node;
                    extra_srcs[0] = other; extra_cnt = 1;
                } else if (other &&
                           op_i32(node, 1) == 0 && !node->src[2] && !node->src[3] &&
                           node->src[0] && node->src[1] &&
                           node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                           other->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                           node->src[0]->nb[0] == sizeof(float) && node->src[1]->nb[0] == sizeof(float) &&
                           other->nb[0] == sizeof(float) && next_node->nb[0] == sizeof(float) &&
                           ggml_are_same_shape(node, next_node) &&
                           node->src[0]->ne[0] >= 1 && node->src[0]->ne[0] <= 16 &&
                           node->src[0]->ne[1] >= 1 && node->src[0]->ne[1] <= 16 &&
                           node->src[1]->ne[1] >= 1 && node->src[0]->ne[2] > 0 && node->src[0]->ne[3] > 0 &&
                           (node->src[1]->ne[2] % node->src[0]->ne[2]) == 0 &&
                           (node->src[1]->ne[3] % node->src[0]->ne[3]) == 0 &&
                           (other->ne[0] == 1 || other->ne[0] == next_node->ne[0]) &&
                           (other->ne[1] == 1 || other->ne[1] == next_node->ne[1]) &&
                           (other->ne[2] == 1 || other->ne[2] == next_node->ne[2]) &&
                           (other->ne[3] == 1 || other->ne[3] == next_node->ne[3]) &&
                           static_cast<uint64_t>(node->src[1]->ne[2]) * static_cast<uint64_t>(node->src[1]->ne[3]) <= 0xffffffffULL) {
                    const ggml_tensor* a_t = node->src[0];
                    const ggml_tensor* b_t = node->src[1];
                    const MemRange r_a   = tensor_range(a_t);
                    const MemRange r_b   = tensor_range(b_t);
                    const MemRange r_d   = tensor_range(other);
                    const MemRange r_out = tensor_range(next_node);
                    auto same_exact_lay = [](const ggml_tensor* dst, const ggml_tensor* src) -> bool {
                        return dst->data == src->data && ggml_are_same_shape(dst, src) &&
                               dst->nb[0] == src->nb[0] && dst->nb[1] == src->nb[1] &&
                               dst->nb[2] == src->nb[2] && dst->nb[3] == src->nb[3] &&
                               dst->nb[1] >= static_cast<size_t>(dst->ne[0]) * sizeof(float);
                    };
                    const bool b_safe = !ranges_overlap(r_out, r_b) ||
                                        (same_exact_lay(next_node, b_t) && !ranges_overlap(r_b, r_d) && !ranges_overlap(r_b, r_a));
                    const bool d_safe = !ranges_overlap(r_out, r_d) ||
                                        (same_exact_lay(next_node, other) && !ranges_overlap(r_d, r_b) && !ranges_overlap(r_d, r_a));
                    if (false && !ranges_overlap(r_out, r_a) && b_safe && d_safe) {
                        fuse_kind = 47; fuse_end_idx = i1; fuse_out = next_node;
                        extra_srcs[0] = other; extra_cnt = 1;
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_SSM_CONV && next_node->op == GGML_OP_UNARY &&
                       op_i32(next_node, 0) == GGML_UNARY_OP_SILU && next_node->src[0] == node &&
                       node->src[0] && node->src[1] &&
                       node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                       node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                       node->ne[1] == 1 && ggml_are_same_shape(node, next_node) &&
                       ggml_is_contiguous(node) && ggml_is_contiguous(next_node) &&
                       node->src[0]->nb[0] == 4u && node->src[1]->nb[0] == 4u && next_node->nb[0] == 4u &&
                       !ranges_overlap(tensor_range(next_node), tensor_range(node->src[0])) &&
                       !ranges_overlap(tensor_range(next_node), tensor_range(node->src[1]))) {
                fuse_kind = 12; fuse_end_idx = i1; fuse_out = next_node;
            } else if (fuse_kind == 0 && node->op == GGML_OP_RMS_NORM && next_node->op == GGML_OP_SCALE &&
                       next_node->src[0] == node && node->src[0] &&
                       node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                       ggml_are_same_shape(node, next_node) &&
                       node->src[0]->nb[0] == 4u && next_node->nb[0] == 4u && (node->ne[0] & 3u) == 0 &&
                       aligned16(node->src[0]->data) && aligned16(next_node->data) &&
                       ((node->src[0]->nb[1] | node->src[0]->nb[2] | node->src[0]->nb[3] |
                         next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0 &&
                       (!ranges_overlap(tensor_range(next_node), tensor_range(node->src[0])) ||
                        (next_node->data == node->src[0]->data &&
                         next_node->nb[1] == node->src[0]->nb[1] &&
                         next_node->nb[2] == node->src[0]->nb[2] &&
                         next_node->nb[3] == node->src[0]->nb[3]))) {
                fuse_kind = 13; fuse_end_idx = i1; fuse_out = next_node;
                // Wave-13F: Upgrade f13 -> f42: RMS_NORM + SCALE(b==0) + MUL(w) [+ ADD(res)]!
                if (op_f32(next_node, 1) == 0.0f && can_skip_producer(next_node)) {
                    const int i2_m = next_real_idx(i1);
                    ggml_tensor* n2 = (i2_m >= 0) ? cgraph->nodes[i2_m] : nullptr;
                    if (n2 && n2->op == GGML_OP_MUL && n2->src[0] && n2->src[1] &&
                        (n2->src[0] == next_node || n2->src[1] == next_node)) {
                        const ggml_tensor* w = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                        const ggml_tensor* x = node->src[0];
                        if (w && w->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(next_node, n2) &&
                            w->nb[0] == 4u && n2->nb[0] == 4u && w->ne[0] == node->ne[0] &&
                            (w->ne[1] == 1 || w->ne[1] == node->ne[1]) &&
                            (w->ne[2] == 1 || w->ne[2] == node->ne[2]) &&
                            (w->ne[3] == 1 || w->ne[3] == node->ne[3]) &&
                            aligned16(w->data) && aligned16(n2->data) &&
                            ((w->nb[1] | w->nb[2] | w->nb[3] | n2->nb[1] | n2->nb[2] | n2->nb[3]) & 15u) == 0u) {
                            const MemRange r_d = tensor_range(n2), r_x = tensor_range(x), r_w = tensor_range(w);
                            const bool dx_ok = !ranges_overlap(r_d, r_x) ||
                                (n2->data == x->data && n2->nb[1] == x->nb[1] && n2->nb[2] == x->nb[2] && n2->nb[3] == x->nb[3]);
                            if (dx_ok && !ranges_overlap(r_d, r_w)) {
                                fuse_kind = 49;
                                fuse_end_idx = i2_m;
                                fuse_out = n2;
                                extra_srcs[0] = w;
                                extra_cnt = 1;
                                fuse_f0 = op_f32(next_node, 0);
                            }
                        }
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_ADD && next_node->op == GGML_OP_UNARY &&
                       op_i32(next_node, 0) == GGML_UNARY_OP_SOFTPLUS && next_node->src[0] == node &&
                       can_skip_producer(next_node)) {
                const int i2_s = next_real_idx(i1);
                ggml_tensor* n2 = (i2_s >= 0) ? cgraph->nodes[i2_s] : nullptr;
                if (n2 && n2->op == GGML_OP_MUL && (n2->src[0] == next_node || n2->src[1] == next_node)) {
                    const ggml_tensor* mul_c = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                    const ggml_tensor* add_a = node->src[0];
                    const ggml_tensor* add_b = node->src[1];
                    if (add_a && add_b && mul_c &&
                        add_a->type == GGML_TYPE_F32 && add_b->type == GGML_TYPE_F32 &&
                        mul_c->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(add_a) && ggml_is_contiguous(add_b) &&
                        ggml_is_contiguous(mul_c) && ggml_is_contiguous(n2) &&
                        ggml_are_same_shape(add_a, n2) &&
                        add_b->ne[1] == 1 && add_b->ne[2] == 1 && add_b->ne[3] == 1 &&
                        mul_c->ne[1] == 1 && mul_c->ne[2] == 1 && mul_c->ne[3] == 1 &&
                        (ggml_nelements(n2) % add_b->ne[0]) == 0 && (ggml_nelements(n2) % mul_c->ne[0]) == 0) {
                        fuse_kind = 14; fuse_end_idx = i2_s; fuse_out = n2;
                        extra_srcs[0] = add_a; extra_srcs[1] = add_b; extra_srcs[2] = mul_c;
                        extra_cnt = 3;
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT_ID &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[4] &&
                       node->src[0]->type == GGML_TYPE_MXFP4 && node->type == GGML_TYPE_F32 &&
                       node->src[0]->ne[0] >= 32 && (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0u &&
                       (next_node->op == GGML_OP_MUL || next_node->op == GGML_OP_ADD_ID)) {
                // WAVE-13C: Universal MXFP4 MoE Fusions:
                //   - MUL_MAT_ID(MXFP4) [+ ADD_ID(bias)] + MUL(probs) + ADD-chain -> fuse_kind 15 (M=1..8) or 29 (M>=8)
                //   - MUL_MAT_ID(MXFP4) + ADD_ID(bias) -> fuse_kind 46 (all M!)
                const ggml_tensor* as_ = node->src[0];
                const ggml_tensor* b_  = node->src[1];
                const ggml_tensor* ids_ = node->src[2];
                const uint32_t n_out_ = static_cast<uint32_t>(as_->ne[1]);
                const uint32_t k_in_  = static_cast<uint32_t>(as_->ne[0]);
                const uint32_t ne_    = static_cast<uint32_t>(as_->ne[2]);
                const uint32_t ns_    = static_cast<uint32_t>(ids_->ne[0]);
                const uint32_t nt_    = static_cast<uint32_t>(ids_->ne[1]);
                const bool has_bias =
                    (next_node->op == GGML_OP_ADD_ID && next_node->src[0] == node &&
                     next_node->src[1] && next_node->src[2] == ids_ &&
                     next_node->type == GGML_TYPE_F32 && next_node->nb[0] == 4u &&
                     next_node->src[1]->type == GGML_TYPE_F32 &&
                     next_node->src[1]->ne[0] == as_->ne[1] && next_node->src[1]->ne[1] == as_->ne[2] &&
                     ggml_are_same_shape(next_node, node));
                const ggml_tensor* bias_t = has_bias ? next_node->src[1] : nullptr;
                ggml_tensor* after_n = has_bias ? next_node : node;
                const int i_mul = has_bias ? next_real_idx(i1) : i1;
                ggml_tensor* mul_n = (i_mul >= 0) ? cgraph->nodes[i_mul] : nullptr;
                auto ovl_13c = [&](const ggml_tensor* a1, const ggml_tensor* a2) -> bool {
                    if (!a1 || !a2 || !a1->data || !a2->data) return false;
                    return ranges_overlap(tensor_range(a1), tensor_range(a2));
                };
                const bool b_f32_al16 = (b_->type == GGML_TYPE_F32 && b_->nb[0] == 4u && b_->ne[1] > 0 &&
                                         (reinterpret_cast<uintptr_t>(b_->data) & 15u) == 0u &&
                                         ((b_->nb[1] | b_->nb[2]) & 15u) == 0u);
                const bool rbuf_ok = (static_cast<uint64_t>(k_in_ >> 5) * 17ULL <= 0x7fffffffULL);
                const enum ggml_prec mp0_ = ggml_prec_get_src(node, 0);
                const enum ggml_prec mp1_ = ggml_prec_get_src(node, 1);
                const bool allow_wmma_13c = !no_wmma_f29 && !kfd_deterministic &&
                                            (mp0_ == GGML_PREC_UNDEFINED || mp0_ >= GGML_PREC_F16) &&
                                            (mp1_ == GGML_PREC_UNDEFINED || mp1_ >= GGML_PREC_F16);

                // 1) Try down_wsum: MUL_MAT_ID [+ ADD_ID] + MUL(probs) + ADD-chain
                if (!node->src[3] && mul_n && mul_n->op == GGML_OP_MUL &&
                    (!has_bias || can_skip_producer(after_n)) &&
                    mul_n->src[0] == after_n && mul_n->src[1] &&
                    mul_n->type == GGML_TYPE_F32 && mul_n->src[1]->type == GGML_TYPE_F32 &&
                    ns_ >= 2u && ns_ <= 16u && nt_ >= 1u && nt_ < 65536u &&
                    mul_n->src[1]->ne[0] == 1 && mul_n->src[1]->ne[1] == ids_->ne[0] &&
                    mul_n->src[1]->ne[2] == ids_->ne[1] && ggml_is_contiguous(mul_n->src[1]) &&
                    ggml_is_contiguous(mul_n) && !(mul_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    const uintptr_t mul_base = reinterpret_cast<uintptr_t>(mul_n->data);
                    const size_t slice_stride = mul_n->nb[1];
                    const size_t tok_stride   = mul_n->nb[2];
                    uint32_t mul_uses = 0u;
                    {
                        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(mul_n) >> 5) * 2654435761u) & use_mask;
                        while (use_tbl[h].gen == use_gen && use_tbl[h].key != mul_n) h = (h + 1u) & use_mask;
                        if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                    }
                    if (mul_uses == 3u * ns_) {
                        uint32_t seen_mask = 0u;
                        int cur_i = i_mul;
                        ggml_tensor* cur_sum = nullptr;
                        bool ok_chain = true;
                        for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                            int ni = next_real_idx(cur_i);
                            if (ni < 0) { ok_chain = false; break; }
                            ggml_tensor* an = cgraph->nodes[ni];
                            if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(an) || an->ne[0] != n_out_ ||
                                (nt_ > 1u && an->ne[1] != nt_) ||
                                ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_) {
                                ok_chain = false; break;
                            }
                            if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                            auto match_slice = [&](const ggml_tensor* s) -> int {
                                if (!s || s->op != GGML_OP_VIEW || s->view_src != mul_n ||
                                    s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->nb[0] != 4u ||
                                    (s->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(s) != 1u) return -1;
                                if (nt_ == 1u) {
                                    if (!ggml_is_contiguous(s)) return -1;
                                } else {
                                    if (s->ne[1] != nt_ || s->nb[1] != tok_stride) return -1;
                                }
                                uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                                if (p < mul_base || ((p - mul_base) % slice_stride) != 0) return -1;
                                size_t sl = (p - mul_base) / slice_stride;
                                return (sl < ns_) ? static_cast<int>(sl) : -1;
                            };
                            if (step == 0u) {
                                int s0 = match_slice(an->src[0]), s1 = match_slice(an->src[1]);
                                if (s0 < 0 || s1 < 0 || s0 == s1) { ok_chain = false; break; }
                                seen_mask |= (1u << s0) | (1u << s1);
                            } else {
                                const ggml_tensor* oth = (an->src[0] == cur_sum) ? an->src[1] : ((an->src[1] == cur_sum) ? an->src[0] : nullptr);
                                int s1 = match_slice(oth);
                                if (s1 < 0 || (seen_mask & (1u << s1))) { ok_chain = false; break; }
                                seen_mask |= (1u << s1);
                            }
                            cur_sum = an;
                            cur_i = ni;
                        }
                        if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum &&
                            !ovl_13c(cur_sum, as_) && !ovl_13c(cur_sum, bias_t)) {
                            const bool b_no_al13c = !ovl_13c(cur_sum, b_);
                            const bool b_copy_ok13c = b_no_al13c ||
                                (b_->type == GGML_TYPE_F32 && ggml_is_contiguous(b_) &&
                                 b_->ne[2] == 1 && b_->ne[3] == 1 && ggml_nelements(b_) <= 65536);
                            const bool ids_no_al13c = !ovl_13c(cur_sum, ids_);
                            const uint32_t P_t_ = ns_ * nt_;
                            const uint32_t avg_t_ = (P_t_ + ne_ - 1u) / ne_;
                            const bool pref_wmma8 = (nt_ == 8u && allow_wmma_13c && ne_ <= 512u && n_out_ >= 32u && (n_out_ & 3u) == 0u && avg_t_ >= 8u);
                            if (false && nt_ == 1u && b_f32_al16 && rbuf_ok && b_copy_ok13c && (ids_no_al13c || ids_->nb[0] == 4u)) {
                                fuse_kind = 15;
                                fuse_end_idx = cur_i;
                                fuse_out = cur_sum;
                                extra_srcs[0] = mul_n->src[1];
                                extra_srcs[1] = bias_t;
                                extra_cnt = bias_t ? 2u : 1u;
                            } else if (false && nt_ >= 2u && nt_ <= 8u && !pref_wmma8 && P_t_ <= 128u &&
                                       b_f32_al16 && rbuf_ok && b_no_al13c && ids_no_al13c &&
                                       (as_->nb[1] * 3ULL + static_cast<uint64_t>(k_in_ >> 5) * 17ULL) <= 0x7fffffffULL &&
                                       !ovl_13c(cur_sum, mul_n->src[1])) {
                                fuse_kind = 15;
                                fuse_end_idx = cur_i;
                                fuse_out = cur_sum;
                                extra_srcs[0] = mul_n->src[1];
                                extra_srcs[1] = bias_t;
                                extra_cnt = bias_t ? 2u : 1u;
                            } else if (false && nt_ >= 8u && allow_wmma_13c && b_no_al13c && ids_no_al13c && ne_ > 0u && ne_ <= 512u &&
                                       n_out_ >= 32u && (n_out_ & 3u) == 0u && aligned16(cur_sum->data) &&
                                       (b_->type == GGML_TYPE_F32 || b_->type == GGML_TYPE_F16 || b_->type == GGML_TYPE_BF16) &&
                                       b_->ne[1] > 0 && b_->nb[0] == ggml_type_size(b_->type)) {
                                fuse_kind = 29;
                                fuse_end_idx = cur_i;
                                fuse_out = cur_sum;
                                extra_srcs[0] = mul_n->src[1];
                                extra_srcs[1] = bias_t;
                                extra_cnt = bias_t ? 2u : 1u;
                            }
                        }
                    }
                }

                // 2) Standalone MUL_MAT_ID(MXFP4) + ADD_ID(bias) -> fuse_kind 46
                // Defer gated GLU pairs (followed by MUL_MAT_ID/GLU/VIEW) to universal FK_MOE_GLU (f42)
                // which fuses Gate+Up+Bias+GLU in a single pass across all batch sizes (M=1..8 & WMMA)!
                const int i_after_13c = next_real_idx(i1);
                const ggml_tensor* after_13c_n = (i_after_13c >= 0) ? cgraph->nodes[i_after_13c] : nullptr;
                const bool defer_to_13d_glu = after_13c_n &&
                    (after_13c_n->op == GGML_OP_MUL_MAT_ID || after_13c_n->op == GGML_OP_GLU || after_13c_n->op == GGML_OP_VIEW);
                if (false && fuse_kind == 0 && has_bias && !defer_to_13d_glu &&
                    !ovl_13c(after_n, as_) && !ovl_13c(after_n, b_) &&
                    !ovl_13c(after_n, ids_) && !ovl_13c(after_n, bias_t) && !ovl_13c(after_n, node->src[3])) {
                    const bool can_wmma_42 = allow_wmma_13c && nt_ >= 8u && nt_ < 65536u && ns_ < 65536u &&
                                             ne_ > 0u && ne_ <= 512u && n_out_ >= 32u && b_->ne[1] > 0 &&
                                             (b_->type == GGML_TYPE_F32 || b_->type == GGML_TYPE_F16 || b_->type == GGML_TYPE_BF16) &&
                                             (!node->src[3] || node->src[3]->type == GGML_TYPE_F32) &&
                                             b_->nb[0] == ggml_type_size(b_->type);
                    const bool can_r4_42 = (!node->src[3] && b_f32_al16 && rbuf_ok && ns_ <= 65535u && nt_ <= 65535u);
                    if (can_wmma_42 || can_r4_42) {
                        fuse_kind = 46;
                        fuse_end_idx = i1;
                        fuse_out = after_n;
                        extra_srcs[0] = bias_t;
                        extra_cnt = 1u;
                    }
                }
            } else if (false && fuse_kind == 0 && node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[3] && !node->src[4] &&
                       ((node->src[0]->type == GGML_TYPE_Q8_0 &&
                         node->src[0]->ne[0] == 512 && node->src[0]->ne[1] >= 256 &&
                         !ctx->registry->has_soa_overlap(node->src[0])) ||
                        false) &&
                       node->src[1]->type == GGML_TYPE_F32 &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] == 1 && node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == 1 && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == 4u &&
                       (static_cast<uint32_t>(node->src[0]->ne[0]) & (node->src[0]->type == GGML_TYPE_Q8_0 ? 31u : 255u)) == 0 &&
                       ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) &
                        (node->src[0]->type == GGML_TYPE_BF16 ? 15u : 1u)) == 0 &&
                       (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                       ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                const size_t slice_bytes = static_cast<size_t>(n_out_) * 4u;
                uint32_t mul_uses = 0u;
                {
                    uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                    while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                    if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                }
                if (mul_uses == 3u * ns_) {
                    uint32_t seen_mask = 0u;
                    int cur_i = i1;
                    ggml_tensor* cur_sum = nullptr;
                    bool ok_chain = true;
                    for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                        int ni = next_real_idx(cur_i);
                        if (ni < 0) { ok_chain = false; break; }
                        ggml_tensor* an = cgraph->nodes[ni];
                        if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(an) || an->ne[0] != n_out_ || ggml_nelements(an) != n_out_) {
                            ok_chain = false; break;
                        }
                        if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                        auto match_slice = [&](const ggml_tensor* s) -> int {
                            if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != n_out_ ||
                                (s->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(s) != 1u) return -1;
                            uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                            if (p < mul_base || ((p - mul_base) % slice_bytes) != 0) return -1;
                            size_t sl = (p - mul_base) / slice_bytes;
                            return (sl < ns_) ? static_cast<int>(sl) : -1;
                        };
                        if (step == 0u) {
                            int s0 = match_slice(an->src[0]), s1 = match_slice(an->src[1]);
                            if (s0 < 0 || s1 < 0 || s0 == s1) { ok_chain = false; break; }
                            seen_mask |= (1u << s0) | (1u << s1);
                        } else {
                            const ggml_tensor* oth = (an->src[0] == cur_sum) ? an->src[1] : ((an->src[1] == cur_sum) ? an->src[0] : nullptr);
                            int s1 = match_slice(oth);
                            if (s1 < 0 || (seen_mask & (1u << s1))) { ok_chain = false; break; }
                            seen_mask |= (1u << s1);
                        }
                        cur_sum = an;
                        cur_i = ni;
                    }
                    if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum &&
                        !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[0])) &&
                        (!ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[1])) ||
                         (ggml_is_contiguous(node->src[1]) && node->src[1]->ne[2] == 1 &&
                          node->src[1]->ne[3] == 1 && ggml_nelements(node->src[1]) <= 65536)) &&
                        (!ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[2])) || node->src[2]->nb[0] == 4u)) {
                        fuse_kind = 15;
                        fuse_end_idx = cur_i;
                        fuse_out = cur_sum;
                        extra_srcs[0] = next_node->src[1];
                        extra_cnt = 1;
                    }
                }
            } else if (false && fuse_kind == 0 &&
                       node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[3] && !node->src[4] &&
                       (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16) &&
                       ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 15u) == 0 &&
                       node->src[0]->nb[1] <= 0x10000000ULL &&
                       node->src[1]->type == GGML_TYPE_F32 &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] >= 2 && node->src[2]->ne[1] <= 8 &&
                       node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == node->src[2]->ne[1] && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == 4u &&
                       (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                       ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t nt_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                const size_t slice_stride = next_node->nb[1];
                const size_t tok_stride = next_node->nb[2];
                uint32_t mul_uses = 0u;
                {
                    uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                    while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                    if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                }
                if (mul_uses == 3u * ns_) {
                    uint32_t seen_mask = 0u;
                    int cur_i = i1;
                    ggml_tensor* cur_sum = nullptr;
                    bool ok_chain = true;
                    for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                        int ni = next_real_idx(cur_i);
                        if (ni < 0) { ok_chain = false; break; }
                        ggml_tensor* an = cgraph->nodes[ni];
                        if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(an) || an->ne[0] != n_out_ || an->ne[1] != nt_ ||
                            ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_) {
                            ok_chain = false; break;
                        }
                        if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                        auto match_slice = [&](const ggml_tensor* s) -> int {
                            if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->ne[1] != nt_ ||
                                s->nb[0] != 4u || s->nb[1] != tok_stride ||
                                (s->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(s) != 1u) return -1;
                            uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                            if (p < mul_base || ((p - mul_base) % slice_stride) != 0) return -1;
                            size_t sl = (p - mul_base) / slice_stride;
                            return (sl < ns_) ? static_cast<int>(sl) : -1;
                        };
                        if (step == 0u) {
                            int s0 = match_slice(an->src[0]), s1 = match_slice(an->src[1]);
                            if (s0 < 0 || s1 < 0 || s0 == s1) { ok_chain = false; break; }
                            seen_mask |= (1u << s0) | (1u << s1);
                        } else {
                            const ggml_tensor* oth = (an->src[0] == cur_sum) ? an->src[1] : ((an->src[1] == cur_sum) ? an->src[0] : nullptr);
                            int s1 = match_slice(oth);
                            if (s1 < 0 || (seen_mask & (1u << s1))) { ok_chain = false; break; }
                            seen_mask |= (1u << s1);
                        }
                        cur_sum = an;
                        cur_i = ni;
                    }
                    if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum &&
                        !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[0])) &&
                        !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[1])) &&
                        !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[2])) &&
                        !ranges_overlap(tensor_range(cur_sum), tensor_range(next_node->src[1]))) {
                        fuse_kind = 15;
                        fuse_end_idx = cur_i;
                        fuse_out = cur_sum;
                        extra_srcs[0] = next_node->src[1];
                        extra_cnt = 1;
                    }
                }
            } else if (false && fuse_kind == 0 && node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[4] &&
                       ((!node->src[3] &&
                         ((node->src[0]->type == GGML_TYPE_Q8_0 &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                          ((node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K || node->src[0]->type == GGML_TYPE_Q6_K) &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 255u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                          ((node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16) &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 15u) == 0) ||
                          (node->src[0]->type == GGML_TYPE_Q4_0 &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0))) ||
                        false) &&
                       (node->src[1]->type == GGML_TYPE_F32 || node->src[1]->type == GGML_TYPE_F16 || node->src[1]->type == GGML_TYPE_BF16) &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] >= 8 && node->src[2]->ne[1] < 65536 &&
                       node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       node->src[0]->ne[2] > 0 && node->src[0]->ne[2] <= 512 &&
                       node->src[0]->ne[1] >= 32 && (node->src[0]->ne[1] & 3) == 0 &&
                       node->src[0]->ne[0] >= 32 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == node->src[2]->ne[1] && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == ggml_type_size(node->src[1]->type) &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                       !no_wmma_f29 && !kfd_deterministic && op_i32(node, 0) != GGML_PREC_F32) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t nt_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                const uint32_t ne_ = static_cast<uint32_t>(node->src[0]->ne[2]);
                const uint32_t P_t_ = ns_ * nt_;
                const uint32_t avg_t_ = (P_t_ + ne_ - 1u) / ne_;
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uint32_t kp_29_ = (static_cast<uint32_t>(node->src[0]->ne[0]) + 63u) & ~63u;
                const uint64_t bpad_29_ = static_cast<uint64_t>(P_t_) * (kp_29_ + 64u) * 2ULL;
                const uint64_t f29_cap_ = (1024ULL << 20);
                const bool f29_mem_ok_ = (bpad_29_ + static_cast<uint64_t>(P_t_) * 36ULL + 65536ULL <= f29_cap_);
                const bool kq_f29 = !node->src[3] && kfd_moe_wmma_kquant(node->src[0]->type);
                const bool defer_q84_f29 = (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_0) && (avg_t_ <= 64u);
                const bool f29_ok_ = !defer_q84_f29 && ((nt_ >= 9u && avg_t_ >= 2u) || avg_t_ >= 9u);
                const bool f29_q51_ = (node->src[0]->type == GGML_TYPE_Q5_1);
                if ((kq_f29 && avg_t_ > 64u && node->src[1]->type == GGML_TYPE_F32) || (!kq_f29 && f29_mem_ok_ && (f29_q51_ ? (avg_t_ >= 9u) : f29_ok_))) {
                    const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                    const size_t slice_stride = next_node->nb[1];
                    const size_t tok_stride = next_node->nb[2];
                    uint32_t mul_uses = 0u;
                    {
                        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                        while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                        if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                    }
                    if (mul_uses == 3u * ns_) {
                        uint32_t seen_mask = 0u;
                        int cur_i = i1;
                        ggml_tensor* cur_sum = nullptr;
                        bool ok_chain = true;
                        for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                            int ni = next_real_idx(cur_i);
                            if (ni < 0) { ok_chain = false; break; }
                            ggml_tensor* an = cgraph->nodes[ni];
                            if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(an) || an->ne[0] != n_out_ || an->ne[1] != nt_ ||
                                ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_) {
                                ok_chain = false; break;
                            }
                            if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                            auto match_slice = [&](const ggml_tensor* s) -> int {
                                if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                    s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->ne[1] != nt_ ||
                                    s->nb[0] != 4u || s->nb[1] != tok_stride ||
                                    (s->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(s) != 1u) return -1;
                                uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                                if (p < mul_base || ((p - mul_base) % slice_stride) != 0) return -1;
                                size_t sl = (p - mul_base) / slice_stride;
                                return (sl < ns_) ? static_cast<int>(sl) : -1;
                            };
                            if (step == 0u) {
                                int s0 = match_slice(an->src[0]), s1 = match_slice(an->src[1]);
                                if (s0 < 0 || s1 < 0 || s0 == s1) { ok_chain = false; break; }
                                seen_mask |= (1u << s0) | (1u << s1);
                            } else {
                                const ggml_tensor* oth = (an->src[0] == cur_sum) ? an->src[1] : ((an->src[1] == cur_sum) ? an->src[0] : nullptr);
                                int s1 = match_slice(oth);
                                if (s1 < 0 || (seen_mask & (1u << s1))) { ok_chain = false; break; }
                                seen_mask |= (1u << s1);
                            }
                            cur_sum = an;
                            cur_i = ni;
                        }
                        if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum && aligned16(cur_sum->data) &&
                            !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[0])) &&
                            (!node->src[3] || !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[3]))) &&
                            (!kq_f29 || (!ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[1])) &&
                                         !ranges_overlap(tensor_range(cur_sum), tensor_range(node->src[2])) &&
                                         !ranges_overlap(tensor_range(cur_sum), tensor_range(next_node->src[1]))))) {
                            fuse_kind = 29;
                            fuse_end_idx = cur_i;
                            fuse_out = cur_sum;
                            extra_srcs[0] = next_node->src[1];
                            extra_cnt = 1;
                        }
                    }
                }
            }
        }
        // Unified Universal MoE Fusions (FK_MOE_GLU=42, FK_MOE_DOWN=44 across ALL 20 quants: M=1, M=2..8, WMMA):
        //   1) Gate + Up (separate OR merged gate_up) + optional ADD_ID bias(es) + ANY GLU (all 7 variants!)
        //   2) Down + optional ADD_ID bias + optional scale_as + MUL(probs) + ADD-chain
        if (fuse_kind == 0 && !no_fuse &&
            node->op == GGML_OP_MUL_MAT_ID && node->src[0] && node->src[1] && node->src[2] && !node->src[4]) {
            auto match_add_id_on = [&](const ggml_tensor* prod, int prod_idx, const ggml_tensor* ids_t,
                                       int64_t n_out_exp, int64_t n_exp_exp,
                                       const ggml_tensor*& res_out, const ggml_tensor*& bias_out, int& idx_out) -> bool {
                const int inext = next_real_idx(prod_idx);
                ggml_tensor* nn = (inext >= 0) ? cgraph->nodes[inext] : nullptr;
                if (nn && nn->op == GGML_OP_ADD_ID && nn->src[0] == prod && nn->src[1] && nn->src[2] == ids_t &&
                    nn->type == GGML_TYPE_F32 && ggml_are_same_shape(prod, nn) && ggml_is_contiguous(nn) &&
                    nn->src[1]->type == GGML_TYPE_F32 && nn->src[1]->nb[0] == 4u &&
                    nn->src[1]->ne[0] == n_out_exp && nn->src[1]->ne[1] == n_exp_exp) {
                    res_out = nn;
                    bias_out = nn->src[1];
                    idx_out = inext;
                    return true;
                }
                res_out = prod;
                bias_out = nullptr;
                idx_out = prod_idx;
                return false;
            };

            // (A) FK_MOE_GLU (42): Universal MoE Gate + Up + (Optional ADD_ID Bias) + ANY GLU (0..6)
            if (!node->src[3]) {
                const ggml_tensor* ag_t = nullptr;
                const ggml_tensor* au_t = nullptr;
                const ggml_tensor* bg_t = nullptr;
                const ggml_tensor* bu_t = nullptr;
                uint64_t ag_off = 0, au_off = 0, bg_off = 0, bu_off = 0;
                ggml_tensor* glu_n = nullptr;
                int i_glu_end = -1;
                uint32_t n_ff_w = 0;

                // Sub-pattern A1: Separate gate & up MUL_MAT_ID [+ optional ADD_ID on either/both] + split GLU
                if (can_skip_producer(node)) {
                    const ggml_tensor* res0 = nullptr; const ggml_tensor* bias0 = nullptr; int cur0 = i;
                    const bool has_b0 = match_add_id_on(node, i, node->src[2], node->src[0]->ne[1], node->src[0]->ne[2],
                                                        res0, bias0, cur0);
                    if (!has_b0 || can_skip_producer(res0)) {
                        const int i_mm1 = next_real_idx(cur0);
                        ggml_tensor* mm1 = (i_mm1 >= 0) ? cgraph->nodes[i_mm1] : nullptr;
                        if (mm1 && mm1->op == GGML_OP_MUL_MAT_ID && can_skip_producer(mm1) &&
                            mm1->src[0] && mm1->src[1] == node->src[1] && mm1->src[2] == node->src[2] &&
                            !mm1->src[3] && !mm1->src[4] &&
                            mm1->src[0]->type == node->src[0]->type &&
                            mm1->src[0]->ne[0] == node->src[0]->ne[0] &&
                            mm1->src[0]->ne[1] == node->src[0]->ne[1] &&
                            mm1->src[0]->ne[2] == node->src[0]->ne[2]) {
                            const ggml_tensor* res1 = nullptr; const ggml_tensor* bias1 = nullptr; int cur1 = i_mm1;
                            const bool has_b1 = match_add_id_on(mm1, i_mm1, node->src[2], mm1->src[0]->ne[1], mm1->src[0]->ne[2],
                                                                res1, bias1, cur1);
                            if (!has_b1 || can_skip_producer(res1)) {
                                const int ig = next_real_idx(cur1);
                                ggml_tensor* gn = (ig >= 0) ? cgraph->nodes[ig] : nullptr;
                                const int32_t gop = gn ? op_i32(gn, 0) : -1;
                                if (gn && gn->op == GGML_OP_GLU && gn->src[0] && gn->src[1] &&
                                    gop >= 0 && gop < GGML_GLU_OP_COUNT &&
                                    gn->type == GGML_TYPE_F32 && ggml_are_same_shape(node, gn)) {
                                    if (gn->src[0] == res0 && gn->src[1] == res1) {
                                        ag_t = node->src[0]; au_t = mm1->src[0];
                                        bg_t = bias0;        bu_t = bias1;
                                        n_ff_w = static_cast<uint32_t>(ag_t->ne[1]);
                                        glu_n = gn; i_glu_end = ig;
                                    } else if (gn->src[0] == res1 && gn->src[1] == res0) {
                                        ag_t = mm1->src[0];  au_t = node->src[0];
                                        bg_t = bias1;        bu_t = bias0;
                                        n_ff_w = static_cast<uint32_t>(ag_t->ne[1]);
                                        glu_n = gn; i_glu_end = ig;
                                    }
                                }
                            }
                        }
                    }
                }

                // Sub-pattern A2: Merged gate_up MUL_MAT_ID [+ optional ADD_ID] + ([VIEW_g, VIEW_u] or combined) + GLU
                if (!glu_n && node->src[0]->ne[1] > 0 && (node->src[0]->ne[1] & 1) == 0 &&
                    node->type == GGML_TYPE_F32 && node->nb[0] == 4u) {
                    const int64_t n_ff64 = node->src[0]->ne[1] / 2;
                    const ggml_tensor* gu_res = node;
                    const ggml_tensor* gu_bias = nullptr;
                    int gu_idx = i;
                    bool gu_ok = true;
                    {
                        const ggml_tensor* r_ = nullptr; const ggml_tensor* b_ = nullptr; int idx_ = i;
                        if (match_add_id_on(node, i, node->src[2], node->src[0]->ne[1], node->src[0]->ne[2],
                                            r_, b_, idx_)) {
                            if (can_skip_producer(node)) { gu_res = r_; gu_bias = b_; gu_idx = idx_; }
                            else gu_ok = false;
                        }
                    }
                    if (gu_ok) {
                        const int ig = next_real_idx(gu_idx);
                        ggml_tensor* gn = (ig >= 0) ? cgraph->nodes[ig] : nullptr;
                        const int32_t gop = gn ? op_i32(gn, 0) : -1;
                        if (gn && gn->op == GGML_OP_GLU && gop >= 0 && gop < GGML_GLU_OP_COUNT &&
                            gn->type == GGML_TYPE_F32 &&
                            gn->ne[0] == n_ff64 && gn->ne[1] == node->ne[1] &&
                            gn->ne[2] == node->ne[2] && gn->ne[3] == 1 &&
                            is_dead_outside(gu_res, gu_idx + 1, ig)) {
                            const uintptr_t gbase = reinterpret_cast<uintptr_t>(gu_res->data);
                            const size_t half_b = static_cast<size_t>(n_ff64) * 4u;
                            bool matched_views = false;
                            bool swapped_gu = false;
                            if (gn->src[0] && gn->src[1]) {
                                const ggml_tensor* v0 = gn->src[0];
                                const ggml_tensor* v1 = gn->src[1];
                                auto view_ok = [&](const ggml_tensor* v) -> bool {
                                    return v->op == GGML_OP_VIEW && v->view_src == gu_res &&
                                           v->type == GGML_TYPE_F32 &&
                                           v->ne[0] == n_ff64 && v->ne[1] == node->ne[1] &&
                                           v->ne[2] == node->ne[2] && v->ne[3] == 1 &&
                                           v->nb[0] == 4u && v->nb[1] == gu_res->nb[1] && v->nb[2] == gu_res->nb[2];
                                };
                                if (view_ok(v0) && view_ok(v1)) {
                                    const uintptr_t p0 = reinterpret_cast<uintptr_t>(v0->data);
                                    const uintptr_t p1 = reinterpret_cast<uintptr_t>(v1->data);
                                    if (p0 == gbase && p1 == gbase + half_b) {
                                        matched_views = true; swapped_gu = false;
                                    } else if (p1 == gbase && p0 == gbase + half_b) {
                                        matched_views = true; swapped_gu = true;
                                    }
                                }
                            } else if (gn->src[0] == gu_res && !gn->src[1]) {
                                matched_views = true;
                                swapped_gu = (op_i32(gn, 1) != 0);
                            }
                            if (matched_views) {
                                ag_t = node->src[0]; au_t = node->src[0];
                                bg_t = gu_bias;      bu_t = gu_bias;
                                const uint64_t w_half = static_cast<uint64_t>(n_ff64) * ag_t->nb[1];
                                ag_off = swapped_gu ? w_half : 0u;
                                au_off = swapped_gu ? 0u : w_half;
                                bg_off = swapped_gu ? half_b : 0u;
                                bu_off = swapped_gu ? 0u : half_b;
                                n_ff_w = static_cast<uint32_t>(n_ff64);
                                glu_n = gn; i_glu_end = ig;
                            }
                        }
                    }
                }

                if (glu_n && ag_t && au_t && n_ff_w > 0u) {
                    const ggml_tensor* xb = node->src[1];
                    const ggml_tensor* ids_t = node->src[2];
                    const uint32_t k_in_  = static_cast<uint32_t>(ag_t->ne[0]);
                    const uint32_t n_exp_ = static_cast<uint32_t>(ag_t->ne[2]);
                    const uint32_t n_sl_  = static_cast<uint32_t>(ids_t->ne[0]);
                    const uint32_t n_tok_ = static_cast<uint32_t>(ids_t->ne[1]);
                    const uint64_t a_al = (reinterpret_cast<uintptr_t>(ag_t->data) + ag_off) |
                                          (reinterpret_cast<uintptr_t>(au_t->data) + au_off) |
                                          ag_t->nb[1] | ag_t->nb[2] | au_t->nb[1] | au_t->nb[2];
                    const MemRange rout = tensor_range(glu_n);
                    const bool no_alias = !ranges_overlap(rout, tensor_range(xb)) &&
                                          !ranges_overlap(rout, tensor_range(ids_t)) &&
                                          !ranges_overlap(rout, tensor_range(ag_t)) &&
                                          !ranges_overlap(rout, tensor_range(au_t)) &&
                                          (!bg_t || !ranges_overlap(rout, tensor_range(bg_t))) &&
                                          (!bu_t || !ranges_overlap(rout, tensor_range(bu_t)));
                    const bool is_ext15 = moe_ext15_quant_ok(ag_t->type, k_in_);
                    const bool is_core5 = !is_ext15 && moe_core5_quant_ok(ag_t->type, k_in_, a_al);
                    if (no_alias && (is_core5 || is_ext15) && glu_n->nb[0] == 4u) {
                        const bool x_f32_al16 = xb->type == GGML_TYPE_F32 && xb->nb[0] == 4u &&
                                                aligned16(xb->data) && ((xb->nb[1] | xb->nb[2]) & 15u) == 0u;
                        const uint32_t P_tot_ = n_sl_ * n_tok_;
                        const uint32_t avg_t_ = (n_exp_ > 0u) ? ((P_tot_ + n_exp_ - 1u) / n_exp_) : 0u;
                        const uint64_t bpad_est = static_cast<uint64_t>(P_tot_) * ((((k_in_ + 63u) & ~63u) + 64u) * 2ULL);
                        const bool wmma_ok = !no_wmma_f29 && op_i32(node, 0) != GGML_PREC_F32 &&
                                             n_tok_ >= 8u && n_tok_ < 65536u &&
                                             n_sl_ >= 1u && n_sl_ < 65536u &&
                                             n_exp_ > 0u && n_exp_ <= 512u && n_ff_w >= 16u && k_in_ >= 32u &&
                                             (xb->type == GGML_TYPE_F32 || xb->type == GGML_TYPE_F16 || xb->type == GGML_TYPE_BF16) &&
                                             xb->nb[0] == ggml_type_size(xb->type) &&
                                             bpad_est <= (1024ULL << 20);
                        bool prefer_wmma = (is_ext15 || is_core5) && wmma_ok && (n_tok_ > 8u || avg_t_ >= 8u);
                        if (wmma_ok && n_tok_ >= 5u && n_tok_ <= 16u && P_tot_ <= 256u) {
                            const KfdTuneKey mkey{TUNE_MOE_PATH, static_cast<uint32_t>(ag_t->type), n_tok_, n_ff_w, k_in_};
                            int mknob = 0;
                            if (KfdAutotuneCache::instance().lookup(mkey, mknob) && mknob == 1) {
                                prefer_wmma = !prefer_wmma;
                            }
                        }
                        const bool m1_ok = (n_tok_ == 1u) && x_f32_al16 && n_sl_ >= 1u &&
                                           (is_ext15 ? (n_sl_ <= 65535u)
                                                     : ((static_cast<uint64_t>((n_ff_w + 1u) >> 1) * n_sl_) <= 0xffffffffULL));
                        const bool is_u32_m4 = is_ext15 || (ag_t->type == GGML_TYPE_Q4_0);
                        const bool m2_8_ok = !prefer_wmma && (n_tok_ >= 2u && n_tok_ <= 16u) && x_f32_al16 &&
                                             n_sl_ >= 1u && n_sl_ <= 16u && (P_tot_ <= 256u) &&
                                             (!is_u32_m4 || (moe_span_ok(ag_t->type, k_in_, ag_t->nb[1], 2u) &&
                                                             moe_span_ok(au_t->type, k_in_, au_t->nb[1], 2u) &&
                                                             moe_glu_m4_u32_ok(xb, glu_n, bg_t, bu_t)));
                        if (m1_ok || m2_8_ok || wmma_ok) {
                            fuse_kind = FK_MOE_GLU;
                            moe_use_wmma_ = !(m1_ok || m2_8_ok);
                            fuse_end_idx = i_glu_end;
                            fuse_out = glu_n;
                            sw_ag = ag_t; sw_au = au_t;
                            moe_bg_ = bg_t; moe_bu_ = bu_t;
                            moe_ag_off_ = ag_off; moe_au_off_ = au_off;
                            moe_bg_off_ = bg_off; moe_bu_off_ = bu_off;
                            moe_glu_op_ = static_cast<uint32_t>(op_i32(glu_n, 0));
                            fuse_f0 = op_f32(glu_n, 2); // alpha
                            fuse_f1 = op_f32(glu_n, 3); // limit
                            extra_cnt = 0;
                            extra_srcs[extra_cnt++] = ag_t;
                            if (au_t != ag_t) extra_srcs[extra_cnt++] = au_t;
                            extra_srcs[extra_cnt++] = xb;
                            extra_srcs[extra_cnt++] = ids_t;
                            if (bg_t) extra_srcs[extra_cnt++] = bg_t;
                            if (bu_t && bu_t != bg_t) extra_srcs[extra_cnt++] = bu_t;
                        }
                    }
                }
            }

            // (B) FK_MOE_DOWN (44): Universal MoE Down + (Optional ADD_ID Bias) + (Optional scale_as) + MUL(probs) + ADD-chain
            if (fuse_kind == 0 && can_skip_producer(node) &&
                (!node->src[3] || node->src[3]->type == GGML_TYPE_F32)) {
                const ggml_tensor* as_t  = node->src[0];
                const ggml_tensor* xb    = node->src[1];
                const ggml_tensor* ids_t = node->src[2];
                const ggml_tensor* sa_t  = node->src[3];
                const uint32_t k_in_  = static_cast<uint32_t>(as_t->ne[0]);
                const uint32_t n_out_ = static_cast<uint32_t>(as_t->ne[1]);
                const uint32_t n_exp_ = static_cast<uint32_t>(as_t->ne[2]);
                const uint32_t ns_    = static_cast<uint32_t>(ids_t->ne[0]);
                const uint32_t nt_    = static_cast<uint32_t>(ids_t->ne[1]);
                const uint64_t a_al = reinterpret_cast<uintptr_t>(as_t->data) | as_t->nb[1] | as_t->nb[2];
                const bool is_ext15 = moe_ext15_quant_ok(as_t->type, k_in_);
                const bool is_core5 = !is_ext15 && moe_core5_quant_ok(as_t->type, k_in_, a_al);
                if (ns_ >= 2u && ns_ <= 16u && n_out_ > 0u && (is_core5 || is_ext15)) {
                    const ggml_tensor* dn_res = nullptr; const ggml_tensor* bd_t = nullptr; int dn_idx = i;
                    const bool has_bd = match_add_id_on(node, i, ids_t, as_t->ne[1], as_t->ne[2],
                                                        dn_res, bd_t, dn_idx);
                    if (!has_bd || can_skip_producer(dn_res)) {
                        const int i_mul = next_real_idx(dn_idx);
                        ggml_tensor* mul_n = (i_mul >= 0) ? cgraph->nodes[i_mul] : nullptr;
                        if (mul_n && mul_n->op == GGML_OP_MUL && mul_n->type == GGML_TYPE_F32 &&
                            (mul_n->src[0] == dn_res || mul_n->src[1] == dn_res) &&
                            ggml_is_contiguous(mul_n) && !(mul_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            const ggml_tensor* probs_t = (mul_n->src[0] == dn_res) ? mul_n->src[1] : mul_n->src[0];
                            if (probs_t && probs_t->type == GGML_TYPE_F32 &&
                                probs_t->ne[0] == 1 && probs_t->ne[1] == ns_ && probs_t->ne[2] == nt_ && probs_t->ne[3] == 1 &&
                                ggml_is_contiguous(probs_t) && get_use_cnt(mul_n) == 3u * ns_) {
                                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(mul_n->data);
                                const size_t slice_stride = mul_n->nb[1];
                                const size_t tok_stride = mul_n->nb[2];
                                uint32_t seen_mask = 0u;
                                int cur_i = i_mul;
                                ggml_tensor* cur_sum = nullptr;
                                bool ok_chain = true;
                                for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                                    int ni = next_real_idx(cur_i);
                                    if (ni < 0) { ok_chain = false; break; }
                                    ggml_tensor* an = cgraph->nodes[ni];
                                    if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                        !ggml_is_contiguous(an) || an->ne[0] != n_out_ ||
                                        (nt_ == 1u ? (ggml_nelements(an) != n_out_)
                                                   : (an->ne[1] != nt_ || ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_))) {
                                        ok_chain = false; break;
                                    }
                                    if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                                    auto match_slice = [&](const ggml_tensor* s) -> int {
                                        if (!s || s->op != GGML_OP_VIEW || s->view_src != mul_n ||
                                            s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->nb[0] != 4u ||
                                            (s->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(s) != 1u) return -1;
                                        if (nt_ == 1u) {
                                            if (!ggml_is_contiguous(s)) return -1;
                                        } else {
                                            if (s->ne[1] != nt_ || s->nb[1] != tok_stride) return -1;
                                        }
                                        uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                                        if (p < mul_base || ((p - mul_base) % slice_stride) != 0) return -1;
                                        size_t sl = (p - mul_base) / slice_stride;
                                        return (sl < ns_) ? static_cast<int>(sl) : -1;
                                    };
                                    if (step == 0u) {
                                        int s0 = match_slice(an->src[0]), s1 = match_slice(an->src[1]);
                                        if (s0 < 0 || s1 < 0 || s0 == s1) { ok_chain = false; break; }
                                        seen_mask |= (1u << s0) | (1u << s1);
                                    } else {
                                        const ggml_tensor* oth = (an->src[0] == cur_sum) ? an->src[1] : ((an->src[1] == cur_sum) ? an->src[0] : nullptr);
                                        int s1 = match_slice(oth);
                                        if (s1 < 0 || (seen_mask & (1u << s1))) { ok_chain = false; break; }
                                        seen_mask |= (1u << s1);
                                    }
                                    cur_sum = an;
                                    cur_i = ni;
                                }
                                if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum) {
                                    const MemRange rout = tensor_range(cur_sum);
                                    const bool static_no_alias = !ranges_overlap(rout, tensor_range(as_t)) &&
                                                                 (!sa_t || !ranges_overlap(rout, tensor_range(sa_t))) &&
                                                                 (!bd_t || !ranges_overlap(rout, tensor_range(bd_t)));
                                    const bool b_no_alias = !ranges_overlap(rout, tensor_range(xb));
                                    const bool base_no_alias = static_no_alias && b_no_alias;
                                    const bool ids_no_alias = !ranges_overlap(rout, tensor_range(ids_t));
                                    const bool x_f32_al16 = xb->type == GGML_TYPE_F32 && xb->nb[0] == 4u &&
                                                            aligned16(xb->data) && ((xb->nb[1] | xb->nb[2]) & 15u) == 0u;
                                    const uint32_t P_tot_ = ns_ * nt_;
                                    const uint32_t avg_t_ = (n_exp_ > 0u) ? ((P_tot_ + n_exp_ - 1u) / n_exp_) : 0u;
                                    const bool wmma_ok = base_no_alias &&
                                                         !no_wmma_f29 && !kfd_deterministic && op_i32(node, 0) != GGML_PREC_F32 &&
                                                         nt_ >= 8u && nt_ < 65536u && n_exp_ > 0u && n_exp_ <= 512u &&
                                                         n_out_ >= 32u && (n_out_ & 3u) == 0u && k_in_ >= 32u &&
                                                         xb->type == GGML_TYPE_F32 && xb->nb[0] == 4u &&
                                                         aligned16(cur_sum->data);
                                    bool prefer_wmma = (is_ext15 || is_core5) && wmma_ok && (nt_ > 8u || avg_t_ >= 8u);
                                    if (wmma_ok && nt_ >= 5u && nt_ <= 16u && P_tot_ <= 256u) {
                                        const KfdTuneKey mkey{TUNE_MOE_PATH, static_cast<uint32_t>(as_t->type), nt_, n_out_, k_in_};
                                        int mknob = 0;
                                        if (KfdAutotuneCache::instance().lookup(mkey, mknob) && mknob == 1) {
                                            prefer_wmma = !prefer_wmma;
                                        }
                                    }
                                    const bool b_m1_ok = b_no_alias ||
                                                         (ggml_is_contiguous(xb) && xb->ne[2] == 1 && xb->ne[3] == 1 &&
                                                          ggml_nelements(xb) <= 65536);
                                    const bool m1_ok = static_no_alias && b_m1_ok &&
                                                       (ids_no_alias || ids_t->nb[0] == 4u) &&
                                                       (nt_ == 1u) && x_f32_al16;
                                    const bool is_u32_m4 = is_ext15 || (as_t->type == GGML_TYPE_Q4_0);
                                    const bool dn_blk32_u32 = (as_t->type == GGML_TYPE_Q4_0 || as_t->type == GGML_TYPE_Q4_1 ||
                                                               as_t->type == GGML_TYPE_Q5_0 || as_t->type == GGML_TYPE_IQ4_NL);
                                    const bool m2_8_ok = !prefer_wmma && base_no_alias &&
                                                         (ids_no_alias || moe_has_ded_dn_m4(as_t->type) ||
                                                          (ids_t->nb[0] == 4u && ids_t->nb[1] == static_cast<size_t>(ns_) * 4u)) &&
                                                         (nt_ >= 2u && nt_ <= 16u) && x_f32_al16 && (P_tot_ <= 256u) &&
                                                         (is_u32_m4 ? (moe_span_ok(as_t->type, k_in_, as_t->nb[1], dn_blk32_u32 ? 4u : 2u) &&
                                                                       moe_dn_m4_u32_ok(xb, probs_t, cur_sum, bd_t, sa_t))
                                                                    : (as_t->nb[1] <= 0x10000000ULL));
                                    if (m1_ok || m2_8_ok || wmma_ok) {
                                        fuse_kind = FK_MOE_DOWN;
                                        moe_use_wmma_ = !(m1_ok || m2_8_ok);
                                        fuse_end_idx = cur_i;
                                        fuse_out = cur_sum;
                                        moe_bd_ = bd_t;
                                        extra_srcs[0] = probs_t;
                                        extra_cnt = 1u;
                                        if (bd_t) extra_srcs[extra_cnt++] = bd_t;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Generalized f24: Standalone ROPE + SET_ROWS(F16) OR RMS_NORM + SET_ROWS(F16) (0 new kernels, eliminates F32 KV round-trip!)
        if (fuse_kind == 0 && !no_fuse && next_node && next_node->op == GGML_OP_SET_ROWS &&
            (node->op == GGML_OP_ROPE || node->op == GGML_OP_RMS_NORM) &&
            node->src[0] && node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
            node->ne[0] <= 512 && (node->ne[0] & 3u) == 0 && node->ne[3] == 1 &&
            node->src[0]->nb[0] == 4u && node->nb[0] == 4u &&
            aligned16(node->src[0]->data) &&
            ((node->src[0]->nb[1] | node->src[0]->nb[2] | node->src[0]->nb[3]) & 15u) == 0 &&
            (node->op == GGML_OP_RMS_NORM ||
             (node->src[1] && node->src[1]->type == GGML_TYPE_I32 &&
              (!node->src[2] || node->src[2]->type == GGML_TYPE_F32) &&
              op_i32(node, 1) >= 0 && op_i32(node, 2) != 24)) &&
            next_node->src[0] && next_node->src[1] && next_node->src[2] &&
            same_or_view_of(next_node->src[0], node) &&
            next_node->src[0]->data == node->data &&
            next_node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(next_node->src[0]) &&
            next_node->src[2]->type == GGML_TYPE_F16 && next_node->src[2]->nb[0] == 2u &&
            next_node->src[0]->ne[0] == node->ne[0] * node->ne[1] &&
            next_node->src[0]->ne[1] == node->ne[2] &&
            next_node->src[0]->ne[2] == 1 && next_node->src[0]->ne[3] == 1 &&
            next_node->src[2]->ne[0] == next_node->src[0]->ne[0] &&
            (next_node->src[1]->type == GGML_TYPE_I64 || next_node->src[1]->type == GGML_TYPE_I32) &&
            next_node->src[1]->ne[0] == node->ne[2] &&
            next_node->src[1]->ne[1] == 1 && next_node->src[1]->ne[2] == 1 &&
            !ranges_overlap(tensor_range(next_node->src[2]), tensor_range(node->src[0])) &&
            is_dead_outside(node, i + 1, i1)) {
            fuse_kind = 24;
            fuse_end_idx = i1;
            fuse_out = next_node;
            f24_rope = (node->op == GGML_OP_ROPE) ? node : nullptr;
            f24_set_rows = next_node;
            extra_srcs[0] = nullptr; // no MUL weight
            extra_srcs[1] = next_node->src[1];
            extra_cnt = 2;
        }
        // Wave-6B Fusion 34: MoE Router MUL_MAT(F32, n<=256) + (SOFT_MAX+ARGSORT+GET_ROWS+SUM+CLAMP+DIV OR [ADD]+ARGSORT+GET_ROWS+SOFT_MAX) -> 1 launch!
        if (fuse_kind == 0 && !no_fuse && !no_mega_moe && !no_mega_moe_router && cur_mega_router_idx < 128u &&
            node->op == GGML_OP_MUL_MAT && op_i32(node, 1) == 0 && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 ||
             (node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              (node->src[1]->nb[1] & 15u) == 0)) &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->ne[0] >= 8 && node->ne[0] <= 256 &&
            node->src[0]->ne[0] >= 16 && (node->src[0]->ne[0] & 15) == 0 &&
            node->src[0]->nb[0] == 4u && node->src[1]->nb[0] == 4u && node->nb[0] == 4u &&
            (reinterpret_cast<uintptr_t>(node->src[0]->data) & 15u) == 0 &&
            (node->src[0]->nb[1] & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
            ggml_is_contiguous(node) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            next_node->op == GGML_OP_SOFT_MAX && next_node->src[0] && !next_node->src[1] && !next_node->src[2] &&
            next_node->src[0]->data == node->data && next_node->type == GGML_TYPE_F32 &&
            next_node->ne[0] == node->ne[0] && next_node->ne[1] == node->src[1]->ne[1] &&
            next_node->ne[2] == 1 && next_node->ne[3] == 1 &&
            ggml_is_contiguous(next_node) && op_f32(next_node, 1) == 0.0f &&
            !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i_as = next_real_idx(i1);
            const int i_gr = (i_as >= 0) ? next_real_idx(i_as) : -1;
            const int i_sr = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? next_real_idx(i_cl) : -1;
            if (i_dv >= 0) {
                ggml_tensor* n_as = cgraph->nodes[i_as];
                ggml_tensor* n_gr = cgraph->nodes[i_gr];
                ggml_tensor* n_sr = cgraph->nodes[i_sr];
                ggml_tensor* n_cl = cgraph->nodes[i_cl];
                ggml_tensor* n_dv = cgraph->nodes[i_dv];
                if (n_as->op == GGML_OP_ARGSORT && op_i32(n_as, 0) == GGML_SORT_ORDER_DESC &&
                    n_as->src[0] && n_as->src[0]->data == next_node->data &&
                    n_as->ne[0] == next_node->ne[0] && n_as->ne[1] == next_node->ne[1] && ggml_is_contiguous(n_as) &&
                    n_gr->op == GGML_OP_GET_ROWS && n_gr->src[0] && n_gr->src[1] &&
                    n_gr->src[0]->data == next_node->data && n_gr->src[1]->data == n_as->data &&
                    n_gr->type == GGML_TYPE_F32 && n_gr->ne[0] == 1 &&
                    n_gr->ne[1] >= 1 && n_gr->ne[1] <= 16 && n_gr->ne[2] == next_node->ne[1] &&
                    n_sr->op == GGML_OP_SUM_ROWS && n_sr->src[0] && n_sr->src[0]->data == n_gr->data &&
                    n_cl->op == GGML_OP_CLAMP && n_cl->src[0] == n_sr && op_f32(n_cl, 0) >= 0.0f &&
                    n_dv->op == GGML_OP_DIV && n_dv->src[0] && n_dv->src[0]->data == n_gr->data &&
                    n_dv->src[1] == n_cl && n_dv->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n_dv) && can_skip_producer(n_sr) && can_skip_producer(n_cl)) {
                    auto ovl34 = [&](const ggml_tensor* a_, const ggml_tensor* b_) -> bool {
                        const MemRange ra = tensor_range(a_), rb = tensor_range(b_);
                        return ra.lo < rb.hi && rb.lo < ra.hi;
                    };
                    bool f34_safe = is_dead_outside(node, i + 1, i_dv) &&
                                    is_dead_outside(next_node, i1 + 1, i_dv) &&
                                    is_dead_outside(n_gr, i_gr + 1, i_dv) &&
                                    !(n_as->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !ovl34(node, n_as) && !ovl34(node, n_dv) && !ovl34(n_as, n_dv) &&
                                    !ovl34(node, node->src[1]) && !ovl34(n_as, node->src[1]) && !ovl34(n_dv, node->src[1]);
                    if (f34_safe && n_gr->ne[1] < next_node->ne[0]) {
                        const int64_t k_written = n_gr->ne[1];
                        for (int c_ = i_dv + 1; c_ < n_nodes_g && f34_safe; ++c_) {
                            const ggml_tensor* ct = cgraph->nodes[c_];
                            if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                            if (ct->view_src == n_as) {
                                if (ct->data != n_as->data || ct->ne[0] > k_written ||
                                    ct->ne[1] > n_as->ne[1] || ct->ne[2] != 1 || ct->ne[3] != 1) {
                                    f34_safe = false;
                                }
                            } else {
                                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                    if (ct->src[s_] == n_as) { f34_safe = false; break; }
                                }
                            }
                        }
                    }
                    if (f34_safe && !kfd_zip_disabled() && !is_tensor_written(node->src[0]) &&
                        [&]() {
                            auto r = ctx->registry->find_f32_router_zip(node->src[0]);
                            if (!r || r->fmt != 2) return false;
                            if (node->src[1]->ne[1] == 1) {
                                return node->src[0]->ne[0] == 2048 && n_gr->ne[1] <= node->ne[0] &&
                                       kfd_use_nt_for(r->zip_bytes, node->src[0]->data);
                            }
                            return true;
                        }()) {
                        fuse_kind = 34;
                        fuse_end_idx = i_dv;
                        fuse_out = n_dv;
                        fuse_out2 = n_as;
                        fuse_f0 = op_f32(n_cl, 0);
                        fuse_f1 = op_f32(n_cl, 1);
                        const float sm_sc_ = op_f32(next_node, 0);
                        std::memcpy(&fuse_umode, &sm_sc_, 4);
                    }
                }
            }
        }
        // Fusion 34B: disabled (only k_mega_moe_router_zip3_40cu_k2048_slc remains for m=1, which requires fuse_f0 >= 0; f16 handles TopK-then-Softmax)
        if (false && fuse_kind == 0 && !no_fuse && !no_mega_moe && !no_mega_moe_router && cur_mega_router_idx < 128u &&
            node->op == GGML_OP_MUL_MAT && op_i32(node, 1) == 0 && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->ne[0] >= 8 && node->ne[0] <= 256 &&
            node->src[0]->ne[0] >= 16 && (node->src[0]->ne[0] & 15) == 0 &&
            node->src[0]->nb[0] == 4u && node->src[1]->nb[0] == 4u && node->nb[0] == 4u &&
            (reinterpret_cast<uintptr_t>(node->src[0]->data) & 15u) == 0 &&
            (node->src[0]->nb[1] & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
            ggml_is_contiguous(node) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            ggml_tensor* n_log = node;
            const ggml_tensor* bias_t = nullptr;
            int i_as = i1;
            if (next_node->op == GGML_OP_ADD && next_node->type == GGML_TYPE_F32 &&
                next_node->src[0] && next_node->src[1] &&
                (next_node->src[0] == node || next_node->src[1] == node) &&
                ggml_are_same_shape(next_node, node) && ggml_is_contiguous(next_node) &&
                !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor* bt = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                if (bt->type == GGML_TYPE_F32 && ggml_is_contiguous(bt) &&
                    bt->ne[0] == node->ne[0] && bt->ne[1] == 1 && bt->ne[2] == 1 && bt->ne[3] == 1) {
                    bias_t = bt;
                    n_log = next_node;
                    i_as = next_real_idx(i1);
                }
            }
            const int i_gr = (i_as >= 0) ? next_real_idx(i_as) : -1;
            const int i_sm = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
            if (i_sm >= 0) {
                ggml_tensor* n_as = cgraph->nodes[i_as];
                ggml_tensor* n_gr = cgraph->nodes[i_gr];
                ggml_tensor* n_sm = cgraph->nodes[i_sm];
                if (n_as->op == GGML_OP_ARGSORT && op_i32(n_as, 0) == GGML_SORT_ORDER_DESC &&
                    n_as->src[0] && n_as->src[0]->data == n_log->data &&
                    n_as->ne[0] == node->ne[0] && n_as->ne[1] == 1 && ggml_is_contiguous(n_as) &&
                    n_gr->op == GGML_OP_GET_ROWS && n_gr->src[0] && n_gr->src[1] &&
                    n_gr->src[0]->data == n_log->data && n_gr->src[1]->data == n_as->data &&
                    n_gr->type == GGML_TYPE_F32 && n_gr->ne[0] == 1 &&
                    n_gr->ne[1] >= 1 && n_gr->ne[1] <= 16 && n_gr->ne[2] == 1 &&
                    n_sm->op == GGML_OP_SOFT_MAX && n_sm->src[0] && !n_sm->src[1] && !n_sm->src[2] &&
                    n_sm->src[0]->data == n_gr->data && n_sm->type == GGML_TYPE_F32 &&
                    n_sm->ne[0] == n_gr->ne[1] && n_sm->ne[1] == 1 && n_sm->ne[2] == 1 && n_sm->ne[3] == 1 &&
                    ggml_is_contiguous(n_sm) && op_f32(n_sm, 1) == 0.0f) {
                    auto ovl34b = [&](const ggml_tensor* a_, const ggml_tensor* b_) -> bool {
                        const MemRange ra = tensor_range(a_), rb = tensor_range(b_);
                        return ra.lo < rb.hi && rb.lo < ra.hi;
                    };
                    bool ok34b = is_dead_outside(node, i + 1, i_sm) &&
                                 (n_log == node || is_dead_outside(n_log, i1 + 1, i_sm)) &&
                                 is_dead_outside(n_gr, i_gr + 1, i_sm) &&
                                 !(n_as->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                 !ovl34b(node, n_as) && !ovl34b(node, n_sm) && !ovl34b(n_as, n_sm) &&
                                 !ovl34b(node, node->src[1]) && !ovl34b(n_as, node->src[1]) && !ovl34b(n_sm, node->src[1]) &&
                                 (!bias_t || (!ovl34b(node, bias_t) && !ovl34b(n_as, bias_t) && !ovl34b(n_sm, bias_t)));
                    if (ok34b && n_gr->ne[1] < node->ne[0]) {
                        const int64_t k_written = n_gr->ne[1];
                        for (int c_ = i_sm + 1; c_ < n_nodes_g && ok34b; ++c_) {
                            const ggml_tensor* ct = cgraph->nodes[c_];
                            if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                            if (ct->view_src == n_as) {
                                if (ct->data != n_as->data || ct->ne[0] > k_written ||
                                    ct->ne[1] > n_as->ne[1] || ct->ne[2] != 1 || ct->ne[3] != 1) {
                                    ok34b = false;
                                }
                            } else {
                                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                    if (ct->src[s_] == n_as) { ok34b = false; break; }
                                }
                            }
                        }
                    }
                    if (ok34b && (node->src[1]->ne[1] == 1 || (!kfd_zip_disabled() && !is_tensor_written(node->src[0]) &&
                        [&]() { auto r = ctx->registry->find_f32_router_zip(node->src[0]); return r && r->fmt == 2; }()))) {
                        fuse_kind = 34;
                        fuse_end_idx = i_sm;
                        fuse_out = n_sm;
                        fuse_out2 = n_as;
                        fuse_f0 = -1.0f; // sentinel: TopK-then-Softmax!
                        fuse_f1 = 0.0f;
                        const float sm_sc_ = op_f32(n_sm, 0);
                        std::memcpy(&fuse_umode, &sm_sc_, 4);
                        if (bias_t) { extra_srcs[0] = bias_t; extra_cnt = 1; }
                    }
                }
            }
        }
        // Fusion 16: MoE Router SOFT_MAX(n<=512) + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV -> 1 WG!
        static const bool no_router_512 = (std::getenv("GGML_KFD_NO_ROUTER_512") != nullptr);
        const int64_t f16_max_exp = no_router_512 ? 256 : 512;
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_SOFT_MAX && next_node &&
            node->src[0] && !node->src[1] && !node->src[2] &&
            node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->ne[0] >= 8 && node->ne[0] <= f16_max_exp && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
            op_f32(node, 1) == 0.0f && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            next_node->op == GGML_OP_ARGSORT && op_i32(next_node, 0) == GGML_SORT_ORDER_DESC &&
            next_node->src[0] && next_node->src[0]->type == GGML_TYPE_F32 && next_node->src[0]->data == node->data &&
            next_node->ne[0] == node->ne[0] && next_node->ne[1] == node->ne[1] &&
            ggml_is_contiguous(next_node)) {
            const int i_gr = next_real_idx(i1);
            const int i_sr = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? next_real_idx(i_cl) : -1;
            if (i_dv >= 0) {
                ggml_tensor* n_gr = cgraph->nodes[i_gr];
                ggml_tensor* n_sr = cgraph->nodes[i_sr];
                ggml_tensor* n_cl = cgraph->nodes[i_cl];
                ggml_tensor* n_dv = cgraph->nodes[i_dv];
                if (n_gr->op == GGML_OP_GET_ROWS && n_gr->src[0] && n_gr->src[1] &&
                    n_gr->src[0]->data == node->data && n_gr->src[1]->data == next_node->data &&
                    n_gr->type == GGML_TYPE_F32 && n_gr->ne[0] == 1 &&
                    n_gr->ne[1] >= 1 && n_gr->ne[1] <= 16 && n_gr->ne[2] == node->ne[1] &&
                    n_sr->op == GGML_OP_SUM_ROWS && n_sr->src[0] && n_sr->src[0]->data == n_gr->data &&
                    n_cl->op == GGML_OP_CLAMP && n_cl->src[0] == n_sr && op_f32(n_cl, 0) >= 0.0f &&
                    n_dv->op == GGML_OP_DIV && n_dv->src[0] && n_dv->src[0]->data == n_gr->data &&
                    n_dv->src[1] == n_cl && n_dv->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n_dv) && can_skip_producer(n_sr) && can_skip_producer(n_cl)) {
                    // Verify node (SOFT_MAX) and n_gr (GET_ROWS) are dead outside F16, and ARGSORT consumers only read top-k!
                    bool f16_safe = is_dead_outside(node, i + 1, i_dv) &&
                                    is_dead_outside(n_gr, i_gr + 1, i_dv) &&
                                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT);
                    if (f16_safe && n_gr->ne[1] < node->ne[0]) {
                        const int64_t k_written = n_gr->ne[1];
                        for (int c_ = i_dv + 1; c_ < n_nodes_g && f16_safe; ++c_) {
                            const ggml_tensor* ct = cgraph->nodes[c_];
                            if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                            if (ct->view_src == next_node) {
                                if (ct->data != next_node->data || ct->ne[0] > k_written ||
                                    ct->ne[1] > next_node->ne[1] || ct->ne[2] != 1 || ct->ne[3] != 1) {
                                    f16_safe = false;
                                }
                            } else {
                                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                    if (ct->src[s_] == next_node) { f16_safe = false; break; }
                                }
                            }
                        }
                    }
                    if (f16_safe) {
                        const MemRange r_log = tensor_range(node->src[0]);
                        const MemRange r_o1  = tensor_range(n_dv);
                        const MemRange r_o2  = tensor_range(next_node);
                        if (ranges_overlap(r_o1, r_o2) || ranges_overlap(r_o1, r_log) || ranges_overlap(r_o2, r_log)) {
                            f16_safe = false;
                        }
                    }
                    if (f16_safe) {
                    fuse_kind = 16;
                    fuse_end_idx = i_dv;
                    fuse_out = n_dv;
                    fuse_out2 = next_node; // ARGSORT buffer (holds top-k expert indices!)
                    fuse_f0 = op_f32(n_cl, 0);
                    fuse_f1 = op_f32(n_cl, 1);
                    }
                }
            }
        }
        // Fusion 16B: TopK-then-Softmax MoE Router [ADD(bias)] + ARGSORT(DESC, n<=512) + GET_ROWS(top-k) + SOFT_MAX -> 1 launch!
        if (fuse_kind == 0 && !no_fuse && next_node &&
            (node->op == GGML_OP_ADD || node->op == GGML_OP_ARGSORT)) {
            const ggml_tensor* logits_t = nullptr;
            const ggml_tensor* bias_t   = nullptr;
            ggml_tensor* n_as = nullptr;
            int i_as = -1;
            if (node->op == GGML_OP_ADD && node->type == GGML_TYPE_F32 &&
                node->src[0] && node->src[1] && ggml_is_contiguous(node) &&
                node->ne[0] >= 8 && node->ne[0] <= f16_max_exp && node->ne[2] == 1 && node->ne[3] == 1 &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                next_node->op == GGML_OP_ARGSORT && op_i32(next_node, 0) == GGML_SORT_ORDER_DESC &&
                next_node->src[0] && next_node->src[0]->type == GGML_TYPE_F32 && next_node->src[0]->data == node->data &&
                next_node->ne[0] == node->ne[0] && next_node->ne[1] == node->ne[1] &&
                ggml_is_contiguous(next_node)) {
                const ggml_tensor* s0 = node->src[0];
                const ggml_tensor* s1 = node->src[1];
                if (s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(s0) && ggml_is_contiguous(s1)) {
                    if (ggml_are_same_shape(s0, node) && s1->ne[0] == node->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1) {
                        logits_t = s0; bias_t = s1; n_as = next_node; i_as = i1;
                    } else if (ggml_are_same_shape(s1, node) && s0->ne[0] == node->ne[0] && s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1) {
                        logits_t = s1; bias_t = s0; n_as = next_node; i_as = i1;
                    }
                }
            } else if (node->op == GGML_OP_ARGSORT && op_i32(node, 0) == GGML_SORT_ORDER_DESC &&
                       node->src[0] && node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) &&
                       node->ne[0] >= 8 && node->ne[0] <= f16_max_exp && node->ne[2] == 1 && node->ne[3] == 1 &&
                       ggml_is_contiguous(node)) {
                logits_t = node->src[0]; n_as = node; i_as = i;
            }
            if (n_as) {
                const int i_gr = next_real_idx(i_as);
                const int i_sm = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
                if (i_sm >= 0) {
                    ggml_tensor* n_gr = cgraph->nodes[i_gr];
                    ggml_tensor* n_sm = cgraph->nodes[i_sm];
                    const ggml_tensor* log_ref = (node->op == GGML_OP_ADD) ? node : logits_t;
                    if (n_gr->op == GGML_OP_GET_ROWS && n_gr->src[0] && n_gr->src[1] &&
                        n_gr->src[0]->data == log_ref->data && n_gr->src[1]->data == n_as->data &&
                        n_gr->type == GGML_TYPE_F32 && n_gr->ne[0] == 1 &&
                        n_gr->ne[1] >= 1 && n_gr->ne[1] <= 16 && n_gr->ne[2] == n_as->ne[1] &&
                        n_sm->op == GGML_OP_SOFT_MAX && n_sm->src[0] && !n_sm->src[1] && !n_sm->src[2] &&
                        n_sm->src[0]->data == n_gr->data && n_sm->type == GGML_TYPE_F32 &&
                        n_sm->ne[0] == n_gr->ne[1] && n_sm->ne[1] == n_as->ne[1] && n_sm->ne[2] == 1 && n_sm->ne[3] == 1 &&
                        ggml_is_contiguous(n_sm) && op_f32(n_sm, 1) == 0.0f) {
                        bool ok16b = (node->op != GGML_OP_ADD || is_dead_outside(node, i + 1, i_sm)) &&
                                     is_dead_outside(n_gr, i_gr + 1, i_sm) &&
                                     !(n_as->flags & GGML_TENSOR_FLAG_OUTPUT);
                        if (ok16b && n_gr->ne[1] < n_as->ne[0]) {
                            const int64_t k_written = n_gr->ne[1];
                            for (int c_ = i_sm + 1; c_ < n_nodes_g && ok16b; ++c_) {
                                const ggml_tensor* ct = cgraph->nodes[c_];
                                if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                                if (ct->view_src == n_as) {
                                    if (ct->data != n_as->data || ct->ne[0] > k_written ||
                                        ct->ne[1] > n_as->ne[1] || ct->ne[2] != 1 || ct->ne[3] != 1) {
                                        ok16b = false;
                                    }
                                } else {
                                    for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                        if (ct->src[s_] == n_as) { ok16b = false; break; }
                                    }
                                }
                            }
                        }
                        if (ok16b) {
                            const MemRange r_log = tensor_range(logits_t);
                            const MemRange r_o1  = tensor_range(n_sm);
                            const MemRange r_o2  = tensor_range(n_as);
                            if (ranges_overlap(r_o1, r_o2) || ranges_overlap(r_o1, r_log) || ranges_overlap(r_o2, r_log) ||
                                (bias_t && (ranges_overlap(r_o1, tensor_range(bias_t)) || ranges_overlap(r_o2, tensor_range(bias_t))))) {
                                ok16b = false;
                            }
                        }
                        if (ok16b) {
                            fuse_kind = 16;
                            fuse_end_idx = i_sm;
                            fuse_out = n_sm;
                            fuse_out2 = n_as;
                            fuse_f0 = -1.0f; // sentinel: TopK-then-Softmax!
                            fuse_f1 = 0.0f;
                            const float sm_sc_ = op_f32(n_sm, 0);
                            std::memcpy(&fuse_umode, &sm_sc_, 4);
                            extra_srcs[0] = logits_t;
                            extra_cnt = 1;
                            if (bias_t) { extra_srcs[1] = bias_t; extra_cnt = 2; }
                        }
                    }
                }
            }
        }
        // Fusion 21: 8-warp Split-K MUL_MAT(Q8_0 [k>=4096, n<=512]) + SCALE + UNARY(SILU on [0..silu_n-1]) -> -160 barriers/tok!
        if (false && fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            next_node->op == GGML_OP_SCALE && next_node->src[0] == node &&
            can_skip_producer(node) &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_Q8_0 && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
            (node->src[1]->ne[1] == 1 ||
             (node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              (node->src[1]->nb[1] & 15u) == 0) ||
             (node->src[1]->ne[1] >= 24 && op_i32(node, 0) != GGML_PREC_F32 &&
              (node->src[1]->nb[1] & 15u) == 0)) &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[0]->ne[0] >= 4096 && (node->src[0]->ne[0] & 255) == 0 &&
            node->src[0]->ne[1] <= 512 &&
            node->src[1]->nb[0] == 4u && aligned16(node->src[1]->data) &&
            ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1]) & 1u) == 0 &&
            ggml_is_contiguous(next_node)) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SILU &&
                n2->src[0] && n2->src[0]->data == next_node->data &&
                n2->type == GGML_TYPE_F32 && ggml_is_contiguous(n2) &&
                n2->ne[1] == node->src[1]->ne[1] && n2->ne[2] == 1 && n2->ne[3] == 1 &&
                n2->ne[0] <= next_node->ne[0] &&
                n2->src[0]->ne[0] == n2->ne[0] && n2->src[0]->ne[1] == n2->ne[1] &&
                n2->src[0]->nb[0] == 4u && (n2->ne[1] == 1 || n2->src[0]->nb[1] == next_node->nb[1])) {
                const MemRange r21_a = tensor_range(node->src[0]), r21_b = tensor_range(node->src[1]);
                const MemRange r21_s = tensor_range(next_node), r21_l = tensor_range(n2);
                if (!ranges_overlap(r21_s, r21_l) &&
                    !ranges_overlap(r21_s, r21_a) && !ranges_overlap(r21_s, r21_b) &&
                    !ranges_overlap(r21_l, r21_a) && !ranges_overlap(r21_l, r21_b)) {
                    fuse_kind = 21;
                    fuse_end_idx = i2;
                    fuse_out = n2;         // silu_dst!
                    fuse_out2 = next_node; // scale_dst (also holds inject[256..259]!)
                    fuse_f0 = op_f32(next_node, 0);
                    fuse_f1 = op_f32(next_node, 1);
                }
            }
        }
        // Fusion 59: SCALE + UNARY(SILU on [0..silu_n-1]) -> k_decode_fused_op(op=5, split_k=1) (-80 dispatches & barriers/tok!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_SCALE && next_node &&
            next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SILU &&
            node->src[0] && node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
            node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
            next_node->src[0] && next_node->src[0]->type == GGML_TYPE_F32 && next_node->src[0]->data == node->data &&
            next_node->type == GGML_TYPE_F32 && ggml_is_contiguous(next_node) &&
            next_node->ne[1] == node->ne[1] && next_node->ne[2] == 1 && next_node->ne[3] == 1 &&
            next_node->ne[0] > 0 && next_node->ne[0] <= node->ne[0] &&
            next_node->src[0]->ne[0] == next_node->ne[0] && next_node->src[0]->ne[1] == next_node->ne[1] &&
            next_node->src[0]->nb[0] == 4u && (next_node->ne[1] == 1 || next_node->src[0]->nb[1] == node->nb[1])) {
            const MemRange r59_in = tensor_range(node->src[0]);
            const MemRange r59_s  = tensor_range(node);
            const MemRange r59_l  = tensor_range(next_node);
            const bool in_s_ok = !ranges_overlap(r59_s, r59_in) ||
                (node->data == node->src[0]->data && node->nb[1] == node->src[0]->nb[1]);
            if (in_s_ok && !ranges_overlap(r59_s, r59_l) && !ranges_overlap(r59_l, r59_in)) {
                fuse_kind = 59;
                fuse_end_idx = i1;
                fuse_out = next_node; // silu_dst
                fuse_out2 = node;     // scale_dst
                fuse_f0 = op_f32(node, 0);
                fuse_f1 = op_f32(node, 1);
            }
        }
        // Fusion 20: 4-in-1 CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) + SILU -> 1 kernel!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_CONCAT && op_i32(node, 0) == 0 &&
            next_node && next_node->op == GGML_OP_CPY &&
            node->src[0] && node->src[1] &&
            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[0]->ne[0] == 3 && node->ne[0] == node->src[1]->ne[0] + 3 && node->ne[3] == 1 &&
            (node->src[1]->ne[0] == 1 ||
             (node->src[1]->ne[0] >= 2 &&
              (node->ne[1] & 3) == 0 && node->src[0]->nb[0] == 4u && node->src[1]->nb[1] == 4u &&
              aligned16(node->src[1]->data) && ((node->src[1]->nb[0] | node->src[1]->nb[2]) & 15u) == 0)) &&
            next_node->type == GGML_TYPE_F32 && next_node->src[0] && next_node->src[0]->type == GGML_TYPE_F32 &&
            next_node->src[0]->view_src == node &&
            next_node->src[0]->ne[0] == 3 && next_node->src[0]->ne[1] == node->ne[1] && next_node->src[0]->ne[2] == node->ne[2] &&
            next_node->src[0]->nb[0] == 4u && next_node->src[0]->nb[1] == node->nb[1] &&
            reinterpret_cast<uintptr_t>(next_node->src[0]->data) == reinterpret_cast<uintptr_t>(node->data) + static_cast<uintptr_t>(node->src[1]->ne[0]) * 4u &&
            ggml_is_contiguous(next_node) && ggml_nelements(next_node) == 3 * node->ne[1] * node->ne[2] &&
            (node->ne[2] == 1 ||
             (next_node->ne[0] == 3 * node->ne[1] && next_node->ne[1] == node->ne[2]) ||
             (next_node->ne[0] == 3 && next_node->ne[1] == node->ne[1] && next_node->ne[2] == node->ne[2])) &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i2 = next_real_idx(i1);
            const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
            if (i3 >= 0) {
                ggml_tensor* n2 = cgraph->nodes[i2];
                ggml_tensor* n3 = cgraph->nodes[i3];
                if (n2->op == GGML_OP_SSM_CONV && n2->src[0] == node && n2->src[1] &&
                    n2->src[1]->type == GGML_TYPE_F32 && n2->src[1]->ne[0] == 4 &&
                    n2->src[1]->nb[0] == 4u && n2->type == GGML_TYPE_F32 && n2->ne[1] == node->src[1]->ne[0] &&
                    n2->ne[0] == node->ne[1] && n2->ne[2] == node->ne[2] &&
                    (n2->ne[1] == 1 || (aligned16(n2->src[1]->data) && (n2->src[1]->nb[1] & 15u) == 0)) &&
                    can_skip_producer(n2) &&
                    n3->op == GGML_OP_UNARY && op_i32(n3, 0) == GGML_UNARY_OP_SILU &&
                    n3->src[0] == n2 && n3->type == GGML_TYPE_F32 && ggml_is_contiguous(n3) &&
                    (n2->ne[1] == 1 || (aligned16(n3->data) && ((n3->nb[1] | n3->nb[2]) & 15u) == 0))) {
                    // Verify node (CONCAT) has ONLY 2 consumers: next_node->src[0] (VIEW: adds 2+1=3) + n2 (SSM_CONV: adds 1) = 4!
                    uint32_t c_uses = 0u;
                    {
                        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(node) >> 5) * 2654435761u) & use_mask;
                        while (use_tbl[h].gen == use_gen && use_tbl[h].key != node) h = (h + 1u) & use_mask;
                        if (use_tbl[h].gen == use_gen) c_uses = use_tbl[h].cnt;
                    }
                    const ggml_tensor* f20_s0 = node->src[0];
                    const ggml_tensor* f20_s1 = node->src[1];
                    const ggml_tensor* f20_cf = n2->src[1];
                    const uint64_t f20_sd_nb2 = (node->ne[2] == 1)
                        ? (static_cast<uint64_t>(node->ne[1]) * 12u)
                        : ((next_node->ne[0] == 3 * node->ne[1] && next_node->ne[1] == node->ne[2]) ? next_node->nb[1] : next_node->nb[2]);
                    bool f20_alias_ok = !ranges_overlap(tensor_range(next_node), tensor_range(n3)) &&
                                        !ranges_overlap(tensor_range(next_node), tensor_range(f20_s1)) &&
                                        !ranges_overlap(tensor_range(next_node), tensor_range(f20_cf)) &&
                                        !ranges_overlap(tensor_range(n3), tensor_range(f20_s0)) &&
                                        !ranges_overlap(tensor_range(n3), tensor_range(f20_cf));
                    const bool f20_ov_s0 = ranges_overlap(tensor_range(f20_s0), tensor_range(next_node));
                    if (f20_ov_s0) {
                        f20_alias_ok = f20_alias_ok && (f20_s0->data == next_node->data && f20_s0->nb[0] == 4u &&
                                                        f20_s0->nb[1] == 12u && (node->ne[2] == 1 || f20_s0->nb[2] == f20_sd_nb2));
                    }
                    const bool f20_ov_s1 = ranges_overlap(tensor_range(f20_s1), tensor_range(n3));
                    if (f20_ov_s1) {
                        const bool s1_same = (f20_s1->ne[0] == 1)
                            ? (f20_s1->data == n3->data && f20_s1->nb[1] == 4u && (node->ne[2] == 1 || f20_s1->nb[2] == n3->nb[2]))
                            : (f20_s1->data == n3->data && f20_s1->nb[1] == 4u && f20_s1->nb[0] == n3->nb[1] &&
                               (node->ne[2] == 1 || f20_s1->nb[2] == n3->nb[2]));
                        f20_alias_ok = f20_alias_ok && s1_same;
                    }
                    if (c_uses == 4u && f20_alias_ok) {
                        fuse_kind = 20;
                        fuse_umode = f20_ov_s1 ? 1 : 0;
                        fuse_end_idx = i3;
                        fuse_out = n3;       // silu output!
                        fuse_out2 = next_node; // conv_state dst!
                        extra_srcs[0] = n2->src[1]; // conv coef!
                        extra_cnt = 1;
                    }
                }
            }
        }
        // Fusion 11: GATED_DELTA_NET + immediate state CPY (writes new_state directly to state_dst, saves 180MB/tok on Qwen4 & 54MB/tok on 0.8B!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_GATED_DELTA_NET && next_node &&
            next_node->op == GGML_OP_CPY && next_node->src[0] && next_node->type == GGML_TYPE_F32 &&
            next_node->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(next_node->src[0]) && ggml_is_contiguous(next_node) &&
            node->src[0] && node->src[1] && node->src[2] && node->src[3] && node->src[4] && node->src[5] &&
            node->src[6] == nullptr && op_i32(node, 0) == 1 &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[0]->nb[0] == 4u &&
            node->src[1]->nb[0] == 4u && node->src[2]->nb[0] == 4u) {
            const ggml_tensor* sv = next_node->src[0];
            bool sv_from_gdn = false;
            for (int d_ = 0; d_ < 4 && sv; ++d_) {
                if (sv->view_src == node) { sv_from_gdn = true; break; }
                sv = sv->view_src;
            }
            const uint32_t S_ = static_cast<uint32_t>(node->src[2]->ne[0]);
            const uint32_t H_ = static_cast<uint32_t>(node->src[2]->ne[1]);
            const uint32_t nt_ = static_cast<uint32_t>(node->src[2]->ne[2]);
            const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[3]);
            const uint64_t attn_bytes = static_cast<uint64_t>(S_) * H_ * nt_ * ns_ * 4u;
            const uint64_t state_elems = static_cast<uint64_t>(S_) * S_ * H_ * ns_;
            const bool kda_ = (node->src[3]->ne[0] == node->src[2]->ne[0]);
            const bool gdn_al16_ = aligned16(node->src[0]->data) && aligned16(node->src[1]->data) &&
                aligned16(node->src[2]->data) && aligned16(node->src[5]->data) && aligned16(next_node->data) &&
                ((node->src[0]->nb[1] | node->src[0]->nb[2] | node->src[0]->nb[3] |
                  node->src[1]->nb[1] | node->src[1]->nb[2] | node->src[1]->nb[3] |
                  node->src[2]->nb[1] | node->src[2]->nb[2] | node->src[2]->nb[3]) & 15u) == 0u;
            const uintptr_t expected_state_view = reinterpret_cast<uintptr_t>(node->data) + attn_bytes;
            if (sv_from_gdn && (S_ == 64u || (S_ == 128u && (kda_ || gdn_al16_))) &&
                reinterpret_cast<uintptr_t>(next_node->src[0]->data) == expected_state_view &&
                static_cast<uint64_t>(ggml_nelements(next_node)) == state_elems &&
                (ns_ == 1u || static_cast<uint64_t>(node->src[5]->nb[3]) == static_cast<uint64_t>(S_) * S_ * H_ * 4u)) {
                const ggml_tensor* st_root = next_node->src[0];
                while (st_root && st_root->view_src && st_root->view_src != node) st_root = st_root->view_src;
                bool f11_safe = !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && node->view_src == nullptr &&
                                st_root && is_dead_outside(st_root, i + 1, i1);
                if (f11_safe) {
                    const uintptr_t st_lo = expected_state_view;
                    const uintptr_t st_hi = expected_state_view + state_elems * 4u;
                    for (int c_ = i + 1; c_ < n_nodes_g && f11_safe; ++c_) {
                        if (c_ == i1) continue;
                        const ggml_tensor* ct = cgraph->nodes[c_];
                        if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                        if (same_or_view_of(next_node->src[0], ct)) continue;
                        if (same_or_view_of(ct, node)) {
                            const MemRange vr = tensor_range(ct);
                            if (vr.lo < st_hi && st_lo < vr.hi) f11_safe = false;
                        }
                        if (c_ > i1 && ct->op != GGML_OP_VIEW && ct->op != GGML_OP_RESHAPE &&
                            ct->op != GGML_OP_PERMUTE && ct->op != GGML_OP_TRANSPOSE) {
                            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                if (ct->src[s_] == node) { f11_safe = false; break; }
                            }
                        }
                    }
                }
                if (f11_safe) {
                    fuse_kind = 11;
                    fuse_end_idx = i1;
                    fuse_out = next_node;
                }
            }
        }
        // Fusion 56 (FK_SSM_SCAN_CPY): SSM_SCAN(K=1) + immediate state CPY (eliminates 5.24 MiB/layer state copy on Mamba/Mamba2/Granite-Hybrid!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_SSM_SCAN && op_i32(node, 0) == 1 && next_node &&
            next_node->op == GGML_OP_CPY && next_node->src[0] && next_node->type == GGML_TYPE_F32 &&
            next_node->src[0]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(next_node->src[0]) && ggml_is_contiguous(next_node) &&
            node->src[0] && node->src[1] && node->src[2] && node->src[3] &&
            node->src[4] && node->src[5] && node->src[6]) {
            const ggml_tensor* s_in_s = node->src[0];
            const ggml_tensor* x_s    = node->src[1];
            const ggml_tensor* B_s    = node->src[4];
            const uint32_t nc_s = static_cast<uint32_t>(s_in_s->ne[0]);
            const uint32_t nr_s = static_cast<uint32_t>(s_in_s->ne[1]);
            const uint32_t nh_s = static_cast<uint32_t>(x_s->ne[1]);
            const uint32_t ng_s = static_cast<uint32_t>(B_s->ne[1]);
            const uint32_t ns_s = static_cast<uint32_t>(x_s->ne[3]);
            const ggml_tensor* sv = next_node->src[0];
            bool sv_from_ssm = false;
            for (int d_ = 0; d_ < 4 && sv; ++d_) {
                if (sv->view_src == node) { sv_from_ssm = true; break; }
                sv = sv->view_src;
            }
            const uint64_t s_off_s = static_cast<uint64_t>(ggml_nelements(x_s)) * 4u;
            const uint64_t st_elems_s = static_cast<uint64_t>(nc_s) * nr_s * nh_s * ns_s;
            const uintptr_t expected_st = reinterpret_cast<uintptr_t>(node->data) + s_off_s;
            const MemRange r_dst = tensor_range(next_node);
            const MemRange r_sin = tensor_range(s_in_s);
            bool sin_alias_ok = !ranges_overlap(r_dst, r_sin);
            if (!sin_alias_ok && ns_s == 1u && s_in_s->nb[3] > 0u) {
                const uintptr_t d_ptr = reinterpret_cast<uintptr_t>(next_node->data);
                const uintptr_t s_ptr = reinterpret_cast<uintptr_t>(s_in_s->data);
                sin_alias_ok = (d_ptr >= s_ptr) && (((d_ptr - s_ptr) % s_in_s->nb[3]) == 0u);
            }
            const bool other_disjoint = !ranges_overlap(r_dst, tensor_range(node)) &&
                !ranges_overlap(r_dst, tensor_range(x_s)) &&
                !ranges_overlap(r_dst, tensor_range(node->src[2])) &&
                !ranges_overlap(r_dst, tensor_range(node->src[3])) &&
                !ranges_overlap(r_dst, tensor_range(B_s)) &&
                !ranges_overlap(r_dst, tensor_range(node->src[5])) &&
                !ranges_overlap(r_dst, tensor_range(node->src[6]));
            if (sv_from_ssm && nc_s >= 1u && nr_s >= 1u && nh_s >= 1u && ng_s >= 1u &&
                (nh_s % ng_s) == 0u && ns_s >= 1u && sin_alias_ok && other_disjoint &&
                reinterpret_cast<uintptr_t>(next_node->src[0]->data) == expected_st &&
                static_cast<uint64_t>(ggml_nelements(next_node)) == st_elems_s &&
                (ns_s == 1u || static_cast<uint64_t>(s_in_s->nb[3]) == static_cast<uint64_t>(nc_s) * nr_s * nh_s * 4u)) {
                const ggml_tensor* st_root = next_node->src[0];
                while (st_root && st_root->view_src && st_root->view_src != node) st_root = st_root->view_src;
                bool f56_safe = !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && node->view_src == nullptr &&
                                st_root && is_dead_outside(st_root, i + 1, i1);
                if (f56_safe) {
                    const uintptr_t st_lo = expected_st;
                    const uintptr_t st_hi = expected_st + st_elems_s * 4u;
                    for (int c_ = i + 1; c_ < n_nodes_g && f56_safe; ++c_) {
                        if (c_ == i1) continue;
                        const ggml_tensor* ct = cgraph->nodes[c_];
                        if (!ct || (ct->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                        if (same_or_view_of(next_node->src[0], ct)) continue;
                        if (same_or_view_of(ct, node)) {
                            const MemRange vr = tensor_range(ct);
                            if (vr.lo < st_hi && st_lo < vr.hi) f56_safe = false;
                        }
                        if (c_ > i1 && ct->op != GGML_OP_VIEW && ct->op != GGML_OP_RESHAPE &&
                            ct->op != GGML_OP_PERMUTE && ct->op != GGML_OP_TRANSPOSE) {
                            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                if (ct->src[s_] == node) { f56_safe = false; break; }
                            }
                        }
                    }
                }
                if (f56_safe) {
                    fuse_kind = FK_SSM_SCAN_CPY;
                    fuse_end_idx = i1;
                    fuse_out = next_node;
                }
            }
        }
        // Fusion 17: MUL_MAT(hc_up BF16/Q8_0 [k=256, n_embd*4]) + DSV4_HC_PRE(gated, hc=4) -> 1 kernel!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && op_i32(node, 1) == 0 && next_node &&
            next_node->op == GGML_OP_DSV4_HC_PRE && op_i32(next_node, 1) != 0 &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_Q8_0) &&
            node->src[1]->type == GGML_TYPE_F32 &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 ||
             (node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              node->src[1]->nb[0] == 4u && (node->src[1]->nb[1] & 15u) == 0 &&
              (node->src[0]->type == GGML_TYPE_Q8_0 ||
               (!no_wmma_f29 && op_i32(node, 0) != GGML_PREC_F32 &&
                aligned16(next_node->src[0]->data) && aligned16(next_node->data) &&
                ((next_node->src[0]->nb[1] | next_node->src[0]->nb[2] | next_node->nb[1]) & 15u) == 0))) ||
             (!no_wmma_f29 && node->src[1]->ne[1] >= 2 &&
              node->src[0]->type == GGML_TYPE_BF16 && op_i32(node, 0) != GGML_PREC_F32 &&
              node->src[1]->nb[0] == 4u && (node->src[1]->nb[1] & 15u) == 0 &&
              aligned16(next_node->src[0]->data) && aligned16(next_node->data) &&
              ((next_node->src[0]->nb[1] | next_node->src[0]->nb[2] | next_node->nb[1]) & 15u) == 0)) &&
            node->src[0]->ne[0] == 256 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            next_node->src[0] && next_node->src[1] &&
            next_node->src[1]->data == node->data &&
            next_node->src[0]->ne[1] == 4 && next_node->src[0]->ne[2] == node->src[1]->ne[1] &&
            next_node->src[0]->ne[3] == 1 &&
            next_node->src[0]->ne[0] * 4 == node->src[0]->ne[1] &&
            next_node->src[0]->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
            next_node->src[0]->nb[0] == 4u && next_node->nb[0] == 4u &&
            (node->src[0]->type == GGML_TYPE_BF16
                ? (aligned16(node->src[0]->data) && (node->src[0]->nb[1] & 15u) == 0)
                : (((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1]) & 1u) == 0)) &&
            aligned16(node->src[1]->data) &&
            !ranges_overlap(tensor_range(next_node), tensor_range(node->src[0])) &&
            (!ranges_overlap(tensor_range(next_node), tensor_range(node->src[1])) ||
             (node->src[1]->ne[1] == 1 && ggml_is_contiguous(node->src[1]) &&
              node->src[1]->ne[0] == 256)) &&
            (!ranges_overlap(tensor_range(next_node), tensor_range(next_node->src[0])) ||
             (node->src[1]->ne[1] == 1 && next_node->data == next_node->src[0]->data &&
              next_node->src[0]->nb[1] >= static_cast<size_t>(next_node->src[0]->ne[0]) * 4u)) &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            bool only_hc = (next_node->src[1] == node || next_node->src[1]->view_src == node) &&
                           is_dead_outside(node, i + 1, i1);
            if (only_hc) {
                fuse_kind = 17;
                fuse_end_idx = i1;
                fuse_out = next_node;
                extra_srcs[0] = next_node->src[0];
                extra_cnt = 1;
            }
        }
        // Fusion 18: UNARY(SIGMOID) + SCALE + DSV4_HC_POST (comb==null) -> 1 kernel (-82 launches/barriers!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_UNARY && op_i32(node, 0) == GGML_UNARY_OP_SIGMOID &&
            next_node && next_node->op == GGML_OP_SCALE && next_node->src[0] == node &&
            can_skip_producer(node) && can_skip_producer(next_node)) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_DSV4_HC_POST && n2->src[2] == next_node && n2->src[3] == nullptr &&
                n2->src[0] && n2->src[1] && node->src[0] &&
                node->src[0]->type == GGML_TYPE_F32 && n2->src[0]->type == GGML_TYPE_F32 &&
                n2->src[1]->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                (n2->ne[0] & 3u) == 0 && n2->src[0]->nb[0] == 4u && n2->src[1]->nb[0] == 4u && n2->nb[0] == 4u &&
                aligned16(n2->src[0]->data) && aligned16(n2->src[1]->data) && aligned16(n2->data) &&
                ((n2->src[0]->nb[1] | n2->src[1]->nb[1] | n2->src[1]->nb[2] | n2->nb[1] | n2->nb[2]) & 15u) == 0) {
                const MemRange r18_h = tensor_range(n2);
                const MemRange r18_x = tensor_range(n2->src[0]);
                const MemRange r18_r = tensor_range(n2->src[1]);
                const MemRange r18_p = tensor_range(node->src[0]);
                const bool f18_hr_ok = !ranges_overlap(r18_h, r18_r) ||
                    (n2->data == n2->src[1]->data && n2->nb[1] == n2->src[1]->nb[1] && n2->nb[2] == n2->src[1]->nb[2]);
                if (f18_hr_ok && !ranges_overlap(r18_h, r18_x) && !ranges_overlap(r18_h, r18_p)) {
                fuse_kind = 18;
                fuse_end_idx = i2;
                fuse_out = n2;
                fuse_f0 = op_f32(next_node, 0);
                fuse_f1 = op_f32(next_node, 1);
                extra_srcs[0] = n2->src[0];
                extra_srcs[1] = n2->src[1];
                extra_cnt = 2;
                // Upgrade to 5-in-1 Fusion 22 if immediately followed by RMS_NORM + MUL(hc_*_norm) for hc=4, n_embd<=2048!
                if (n2->ne[2] >= 1 &&
                    n2->ne[1] == 4 && n2->ne[0] <= 2048 && ggml_is_contiguous(n2)) {
                    const int i3 = next_real_idx(i2);
                    const int i4 = (i3 >= 0) ? next_real_idx(i3) : -1;
                    if (i4 >= 0) {
                        ggml_tensor* n3 = cgraph->nodes[i3];
                        ggml_tensor* n4 = cgraph->nodes[i4];
                        if (n3->op == GGML_OP_RMS_NORM && n3->src[0] && n3->src[0]->data == n2->data &&
                            n3->type == GGML_TYPE_F32 && n3->ne[0] == n2->ne[0] &&
                            n3->ne[1] == n2->ne[1] && n3->ne[2] == n2->ne[2] && n3->ne[3] == 1 &&
                            can_skip_producer(n3) &&
                            n4->op == GGML_OP_MUL && (n4->src[0] == n3 || n4->src[1] == n3)) {
                            const ggml_tensor* rw = (n4->src[0] == n3) ? n4->src[1] : n4->src[0];
                            if (rw && rw->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                                rw->ne[0] == n3->ne[0] && rw->ne[1] == n3->ne[1] &&
                                rw->ne[2] == 1 && rw->ne[3] == 1 &&
                                n4->ne[0] == n3->ne[0] && n4->ne[1] == n3->ne[1] &&
                                n4->ne[2] == n3->ne[2] && n4->ne[3] == 1 &&
                                rw->nb[0] == 4u && n4->nb[0] == 4u &&
                                ((rw->nb[1] | n4->nb[1] | n4->nb[2]) & 15u) == 0 &&
                                aligned16(rw->data) && aligned16(n4->data)) {
                                const MemRange r22_n = tensor_range(n4);
                                const MemRange r22_w = tensor_range(rw);
                                const bool f22_nr_ok = !ranges_overlap(r22_n, r18_r) ||
                                    (n4->data == n2->src[1]->data && n4->nb[1] == n2->src[1]->nb[1] && n4->nb[2] == n2->src[1]->nb[2]);
                                const bool f22_alias_ok = f22_nr_ok &&
                                    !ranges_overlap(r18_h, r22_n) && !ranges_overlap(r18_h, r22_w) &&
                                    !ranges_overlap(r22_n, r18_x) && !ranges_overlap(r22_n, r18_p) && !ranges_overlap(r22_n, r22_w);
                                if (f22_alias_ok) {
                                fuse_kind = 22;
                                fuse_end_idx = i4;
                                fuse_out = n4;     // norm_dst!
                                fuse_out2 = n2;    // h_dst (updated residual stream)!
                                extra_srcs[2] = rw;
                                extra_cnt = 3;
                                std::memcpy(&fuse_umode, n3->op_params, 4);

                                // Wave-12: Upgrade to 6/8-in-1 Fusion 38 if dead norm_dst feeds MUL_MAT(hc_down Q8_0/BF16) [+ SCALE + SILU]!
                                if (ggml_is_contiguous(n4)) {
                                    const uint32_t nt38 = static_cast<uint32_t>(n2->ne[2]);
                                    const uint32_t ne38 = static_cast<uint32_t>(n2->ne[0]);
                                    const int i5 = next_real_idx(i4);
                                    ggml_tensor* n5 = (i5 >= 0) ? cgraph->nodes[i5] : nullptr;
                                    if (n5 && n5->op == GGML_OP_MUL_MAT && n5->src[0] && n5->src[1] && !n5->src[2] && !n5->src[3] &&
                                        n5->type == GGML_TYPE_F32 && n5->nb[0] == 4u &&
                                        same_or_view_of(n5->src[1], n4) && n5->src[1]->data == n4->data &&
                                        ggml_is_contiguous(n5->src[1]) &&
                                        n5->src[1]->ne[0] == n4->ne[0] * 4 && n5->src[1]->ne[1] == n4->ne[2] &&
                                        n5->src[1]->ne[2] == 1 && n5->src[1]->ne[3] == 1 &&
                                        n5->src[0]->ne[0] == n4->ne[0] * 4 && n5->src[0]->ne[1] > 0 &&
                                        n5->src[0]->ne[2] == 1 && n5->src[0]->ne[3] == 1 &&
                                        n5->ne[0] == n5->src[0]->ne[1] && n5->ne[1] == n4->ne[2] &&
                                        n5->ne[2] == 1 && n5->ne[3] == 1 &&
                                        is_dead_outside(n4, i4 + 1, i5)) {
                                        const ggml_tensor* wd = n5->src[0];
                                        const uint32_t n_out38 = static_cast<uint32_t>(wd->ne[1]);
                                        const bool wd_q8_ok = (wd->type == GGML_TYPE_Q8_0) &&
                                            (((reinterpret_cast<uintptr_t>(wd->data) | wd->nb[1]) & 1u) == 0u);
                                        const bool wd_bf_ok = (wd->type == GGML_TYPE_BF16) &&
                                            aligned16(wd->data) && ((wd->nb[1] & 15u) == 0u);
                                        const bool shape_ok =
                                            (nt38 == 1u && wd_q8_ok && (ne38 & 31u) == 0u && n_out38 <= 512u) ||
                                            (nt38 >= 64u && nt38 < 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 384u) ||
                                            (nt38 >= 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 320u);
                                        if (shape_ok) {
                                            ggml_tensor* s_dst = n5;
                                            ggml_tensor* l_dst = nullptr;
                                            int end38 = i5;
                                            float dsc38 = 1.0f, dbias38 = 0.0f;
                                            const int i6 = next_real_idx(i5);
                                            const int i7 = (i6 >= 0) ? next_real_idx(i6) : -1;
                                            if (i6 >= 0 && i7 >= 0 && can_skip_producer(n5)) {
                                                ggml_tensor* n6 = cgraph->nodes[i6];
                                                ggml_tensor* n7 = cgraph->nodes[i7];
                                                if (n6 && n6->op == GGML_OP_SCALE && n6->src[0] == n5 &&
                                                    n6->type == GGML_TYPE_F32 && n6->nb[0] == 4u &&
                                                    n6->ne[0] == n5->ne[0] && n6->ne[1] == n5->ne[1] && n6->ne[2] == 1 && n6->ne[3] == 1 &&
                                                    n7 && n7->op == GGML_OP_UNARY && op_i32(n7, 0) == GGML_UNARY_OP_SILU &&
                                                    n7->src[0] && same_or_view_of(n7->src[0], n6) && n7->src[0]->data == n6->data &&
                                                    n7->type == GGML_TYPE_F32 && n7->nb[0] == 4u &&
                                                    n7->ne[1] == n6->ne[1] && n7->ne[2] == 1 && n7->ne[3] == 1 &&
                                                    n7->ne[0] > 0 && n7->ne[0] <= n6->ne[0] &&
                                                    n7->src[0]->ne[0] == n7->ne[0] && n7->src[0]->ne[1] == n7->ne[1] &&
                                                    n7->src[0]->nb[0] == 4u && (nt38 == 1u || n7->src[0]->nb[1] == n6->nb[1])) {
                                                    s_dst = n6;
                                                    l_dst = n7;
                                                    end38 = i7;
                                                    dsc38 = op_f32(n6, 0);
                                                    dbias38 = op_f32(n6, 1);
                                                }
                                            }
                                            const MemRange r_h = tensor_range(n2);
                                            const MemRange r_s = tensor_range(s_dst);
                                            const MemRange r_l = l_dst ? tensor_range(l_dst) : MemRange{0, 0};
                                            const MemRange r_x = tensor_range(n2->src[0]);
                                            const MemRange r_r = tensor_range(n2->src[1]);
                                            const MemRange r_p = tensor_range(node->src[0]);
                                            const MemRange r_w = tensor_range(rw);
                                            const MemRange r_wd = tensor_range(wd);
                                            const bool h_res_ok = !ranges_overlap(r_h, r_r) ||
                                                (nt38 >= 64u && n2->data == n2->src[1]->data &&
                                                 n2->nb[1] == n2->src[1]->nb[1] && n2->nb[2] == n2->src[1]->nb[2]);
                                            const bool alias_ok = h_res_ok &&
                                                !ranges_overlap(r_h, r_x) && !ranges_overlap(r_h, r_p) &&
                                                !ranges_overlap(r_h, r_w) && !ranges_overlap(r_h, r_wd) &&
                                                !ranges_overlap(r_s, r_x) && !ranges_overlap(r_s, r_r) &&
                                                !ranges_overlap(r_s, r_p) && !ranges_overlap(r_s, r_w) &&
                                                !ranges_overlap(r_s, r_wd) && !ranges_overlap(r_s, r_h) &&
                                                (!l_dst || (!ranges_overlap(r_l, r_x) && !ranges_overlap(r_l, r_r) &&
                                                            !ranges_overlap(r_l, r_p) && !ranges_overlap(r_l, r_w) &&
                                                            !ranges_overlap(r_l, r_wd) && !ranges_overlap(r_l, r_h) &&
                                                            !ranges_overlap(r_l, r_s)));
                                            if (alias_ok) {
                                                fuse_kind = 38;
                                                fuse_end_idx = end38;
                                                fuse_out = s_dst;
                                                fuse_out2 = n2;
                                                fuse_out3 = l_dst;
                                                fuse_f2 = dsc38;
                                                fuse_f3 = dbias38;
                                                extra_srcs[3] = wd;
                                                extra_cnt = 4;
                                            }
                                        }
                                    }
                                }
                                }
                            }
                        }
                    }
                }
                }
            }
        }
        // Fusion 19/23: MUL_MAT(ffn_gate_inp_shexp [n,1] F32, gx [n,nt] F32) + SIGMOID + MUL(shexp) + ADD(moe) [+ HC_POST + RMS + MUL]
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[0]->ne[1] == 1 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 || (node->src[1]->ne[1] >= 2 && (node->src[1]->nb[1] & 15u) == 0)) &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            (node->src[0]->ne[0] & 3u) == 0 && ggml_is_contiguous(node->src[0]) &&
            node->src[1]->nb[0] == 4u && aligned16(node->src[0]->data) && aligned16(node->src[1]->data) &&
            can_skip_producer(node) &&
            next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID &&
            next_node->src[0] == node && can_skip_producer(next_node)) {
            const int64_t ne_f19 = node->src[0]->ne[0];
            const int64_t nt_f19 = node->src[1]->ne[1];
            const int i2 = next_real_idx(i1);
            const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
            if (i3 >= 0) {
                ggml_tensor* n2 = cgraph->nodes[i2];
                ggml_tensor* n3 = cgraph->nodes[i3];
                const bool s0_is_sig = n2->src[0] && same_or_view_of(n2->src[0], next_node) &&
                                       n2->src[0]->data == next_node->data &&
                                       n2->src[0]->ne[0] == 1 && n2->src[0]->ne[1] == nt_f19 &&
                                       n2->src[0]->ne[2] == 1 && n2->src[0]->ne[3] == 1;
                const bool s1_is_sig = n2->src[1] && same_or_view_of(n2->src[1], next_node) &&
                                       n2->src[1]->data == next_node->data &&
                                       n2->src[1]->ne[0] == 1 && n2->src[1]->ne[1] == nt_f19 &&
                                       n2->src[1]->ne[2] == 1 && n2->src[1]->ne[3] == 1;
                if (n2->op == GGML_OP_MUL && (s0_is_sig || s1_is_sig) &&
                    can_skip_producer(n2) &&
                    n3->op == GGML_OP_ADD && (n3->src[0] == n2 || n3->src[1] == n2)) {
                    const ggml_tensor* sh = s0_is_sig ? n2->src[1] : n2->src[0];
                    const ggml_tensor* mo = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                    if (sh && mo && sh->type == GGML_TYPE_F32 && mo->type == GGML_TYPE_F32 && n3->type == GGML_TYPE_F32 &&
                        sh->ne[0] == ne_f19 && sh->ne[1] == nt_f19 && sh->ne[2] == 1 && sh->ne[3] == 1 &&
                        mo->ne[0] == ne_f19 && mo->ne[1] == nt_f19 && mo->ne[2] == 1 && mo->ne[3] == 1 &&
                        n3->ne[0] == ne_f19 && n3->ne[1] == nt_f19 && n3->ne[2] == 1 && n3->ne[3] == 1 &&
                        sh->nb[0] == 4u && mo->nb[0] == 4u && n3->nb[0] == 4u &&
                        ((sh->nb[1] | mo->nb[1] | n3->nb[1]) & 15u) == 0 &&
                        aligned16(sh->data) && aligned16(mo->data) && aligned16(n3->data)) {
                        const MemRange r19_o  = tensor_range(n3);
                        const MemRange r19_gw = tensor_range(node->src[0]);
                        const MemRange r19_gx = tensor_range(node->src[1]);
                        const MemRange r19_sh = tensor_range(sh);
                        const MemRange r19_mo = tensor_range(mo);
                        auto f19_ok_in = [&](const ggml_tensor* inp, const MemRange& ri_m) -> bool {
                            return !ranges_overlap(r19_o, ri_m) ||
                                   (n3->data == inp->data && n3->nb[1] == inp->nb[1]);
                        };
                        const bool f19_alias_ok = !ranges_overlap(r19_o, r19_gw) &&
                            f19_ok_in(node->src[1], r19_gx) && f19_ok_in(sh, r19_sh) && f19_ok_in(mo, r19_mo);
                        if (f19_alias_ok) {
                            fuse_kind = 19;
                            fuse_end_idx = i3;
                            fuse_out = n3;
                            extra_srcs[0] = sh;
                            extra_srcs[1] = mo;
                            extra_cnt = 2;
                        }
                        // Upgrade to 9-op MEGA-FUSION 23 (works for BOTH nt==1 and nt>=2, with strict alias safety!)
                        if (can_skip_producer(n3) && ne_f19 <= 2048) {
                            const int j4 = next_real_idx(i3);
                            const int j5 = (j4 >= 0) ? next_real_idx(j4) : -1;
                            const int j6 = (j5 >= 0) ? next_real_idx(j5) : -1;
                            const int j7 = (j6 >= 0) ? next_real_idx(j6) : -1;
                            const int j8 = (j7 >= 0) ? next_real_idx(j7) : -1;
                            if (j8 >= 0) {
                                ggml_tensor* m4 = cgraph->nodes[j4];
                                ggml_tensor* m5 = cgraph->nodes[j5];
                                ggml_tensor* m6 = cgraph->nodes[j6];
                                ggml_tensor* m7 = cgraph->nodes[j7];
                                ggml_tensor* m8 = cgraph->nodes[j8];
                                if (m4->op == GGML_OP_UNARY && op_i32(m4, 0) == GGML_UNARY_OP_SIGMOID &&
                                    m4->src[0] && m4->src[0]->type == GGML_TYPE_F32 &&
                                    can_skip_producer(m4) &&
                                    m5->op == GGML_OP_SCALE && m5->src[0] == m4 && can_skip_producer(m5) &&
                                    m6->op == GGML_OP_DSV4_HC_POST && m6->src[0] == n3 && m6->src[2] == m5 && m6->src[3] == nullptr &&
                                    m6->src[1] && m6->src[1]->type == GGML_TYPE_F32 && m6->type == GGML_TYPE_F32 &&
                                    m6->ne[0] == ne_f19 && m6->ne[1] == 4 && m6->ne[2] == nt_f19 && m6->ne[3] == 1 &&
                                    m6->src[1]->nb[0] == 4u && m6->nb[0] == 4u &&
                                    aligned16(m6->src[1]->data) && aligned16(m6->data) &&
                                    ((m6->src[1]->nb[1] | m6->src[1]->nb[2] | m6->nb[1] | m6->nb[2]) & 15u) == 0 &&
                                    m7->op == GGML_OP_RMS_NORM && m7->src[0] && m7->src[0]->data == m6->data &&
                                    m7->type == GGML_TYPE_F32 && m7->ne[0] == ne_f19 && m7->ne[1] == 4 &&
                                    m7->ne[2] == nt_f19 && m7->ne[3] == 1 && can_skip_producer(m7) &&
                                    m8->op == GGML_OP_MUL && (m8->src[0] == m7 || m8->src[1] == m7)) {
                                    const ggml_tensor* rw = (m8->src[0] == m7) ? m8->src[1] : m8->src[0];
                                    if (rw && rw->type == GGML_TYPE_F32 && m8->type == GGML_TYPE_F32 &&
                                        rw->ne[0] == ne_f19 && rw->ne[1] == 4 && rw->ne[2] == 1 && rw->ne[3] == 1 &&
                                        m8->ne[0] == ne_f19 && m8->ne[1] == 4 && m8->ne[2] == nt_f19 && m8->ne[3] == 1 &&
                                        rw->nb[0] == 4u && m8->nb[0] == 4u &&
                                        ((rw->nb[1] | m8->nb[1] | m8->nb[2]) & 15u) == 0 &&
                                        aligned16(rw->data) && aligned16(m8->data)) {
                                        const MemRange r23_h  = tensor_range(m6);
                                        const MemRange r23_n  = tensor_range(m8);
                                        const MemRange r23_r  = tensor_range(m6->src[1]);
                                        const MemRange r23_p  = tensor_range(m4->src[0]);
                                        const MemRange r23_rw = tensor_range(rw);
                                        const bool f23_hr_ok = !ranges_overlap(r23_h, r23_r) ||
                                            (m6->data == m6->src[1]->data && m6->nb[1] == m6->src[1]->nb[1] && m6->nb[2] == m6->src[1]->nb[2]);
                                        const bool f23_nr_ok = !ranges_overlap(r23_n, r23_r) ||
                                            (m8->data == m6->src[1]->data && m8->nb[1] == m6->src[1]->nb[1] && m8->nb[2] == m6->src[1]->nb[2]);
                                        const bool f23_alias_ok = f23_hr_ok && f23_nr_ok &&
                                            !ranges_overlap(r23_h, r23_n) &&
                                            !ranges_overlap(r23_h, r19_gw) && !ranges_overlap(r23_h, r19_gx) &&
                                            !ranges_overlap(r23_h, r19_sh) && !ranges_overlap(r23_h, r19_mo) &&
                                            !ranges_overlap(r23_h, r23_p)  && !ranges_overlap(r23_h, r23_rw) &&
                                            !ranges_overlap(r23_n, r19_gw) && !ranges_overlap(r23_n, r19_gx) &&
                                            !ranges_overlap(r23_n, r19_sh) && !ranges_overlap(r23_n, r19_mo) &&
                                            !ranges_overlap(r23_n, r23_p)  && !ranges_overlap(r23_n, r23_rw);
                                        if (f23_alias_ok) {
                                            fuse_kind = 23;
                                            fuse_end_idx = j8;
                                            fuse_out = m8;     // norm_dst!
                                            fuse_out2 = m6;    // h_dst!
                                            fuse_f0 = op_f32(m5, 0);
                                            fuse_f1 = op_f32(m5, 1);
                                            std::memcpy(&fuse_umode, m7->op_params, 4);
                                            extra_srcs[0] = sh;
                                            extra_srcs[1] = mo;
                                            extra_srcs[2] = m6->src[1]; // residual
                                            extra_srcs[3] = m4->src[0]; // post_in
                                            extra_srcs[4] = rw;         // rms_w
                                            extra_cnt = 5;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fusion 25/26/27: GDN small MV(a/b or beta_alpha) + gate(ADD+SOFTPLUS+MUL) / SIGMOID!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 ||
             (node->src[0]->type == GGML_TYPE_Q8_0 &&
              node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 && (node->src[1]->nb[1] & 15u) == 0)) &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->src[1]->nb[0] == 4u && aligned16(node->src[1]->data) &&
            node->src[0]->ne[1] <= 256) {
            const ggml_tensor* a_ = node->src[0];
            if (a_->type == GGML_TYPE_F16 && node->src[1]->ne[1] == 1 && aligned16(a_->data) && (a_->nb[1] & 15u) == 0) {
                // f25: F16 MV + ADD(dt_bias) + SOFTPLUS + MUL(A_log)
                if (false && next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1] &&
                    ((same_or_view_of(next_node->src[0], node) && next_node->src[0]->data == node->data) ||
                     (same_or_view_of(next_node->src[1], node) && next_node->src[1]->data == node->data))) {
                    const int i2_ = next_real_idx(i1);
                    const int i3_ = (i2_ >= 0) ? next_real_idx(i2_) : -1;
                    if (i3_ >= 0) {
                        ggml_tensor* n2 = cgraph->nodes[i2_];
                        ggml_tensor* n3 = cgraph->nodes[i3_];
                        const ggml_tensor* dt_b = (same_or_view_of(next_node->src[0], node) && next_node->src[0]->data == node->data)
                                                    ? next_node->src[1] : next_node->src[0];
                        if (n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SOFTPLUS &&
                            n2->src[0] == next_node && can_skip_producer(next_node) && can_skip_producer(n2) &&
                            n3->op == GGML_OP_MUL && (n3->src[0] == n2 || n3->src[1] == n2)) {
                            const ggml_tensor* alog = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                            if (dt_b && alog && dt_b->type == GGML_TYPE_F32 && alog->type == GGML_TYPE_F32 &&
                                n3->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(dt_b) && ggml_is_contiguous(alog) && ggml_is_contiguous(n3) &&
                                ggml_nelements(n3) == a_->ne[1] &&
                                dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                                alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                                (a_->ne[1] % dt_b->ne[0]) == 0 && (a_->ne[1] % alog->ne[0]) == 0 &&
                                is_dead_outside(node, i + 1, i3_)) {
                                fuse_kind = 25;
                                fuse_end_idx = i3_;
                                fuse_out = n3;
                                extra_srcs[0] = dt_b;
                                extra_srcs[1] = alog;
                                extra_cnt = 2;
                                // Upgrade f25 + f26 -> f33: fused a_proj(gate) + b_proj(sigmoid) sharing input x!
                                const int i4_ = next_real_idx(i3_);
                                const int i5_ = (i4_ >= 0) ? next_real_idx(i4_) : -1;
                                if (i5_ >= 0) {
                                    ggml_tensor* n4 = cgraph->nodes[i4_];
                                    ggml_tensor* n5 = cgraph->nodes[i5_];
                                    if (n4 && n5 && n4->op == GGML_OP_MUL_MAT && !n4->src[2] && !n4->src[3] &&
                                        n4->src[0] && n4->src[1] &&
                                        n4->src[0]->type == GGML_TYPE_F16 &&
                                        aligned16(n4->src[0]->data) && (n4->src[0]->nb[1] & 15u) == 0 &&
                                        n4->src[0]->ne[0] == a_->ne[0] && n4->src[0]->ne[1] <= 256 &&
                                        n4->src[0]->ne[2] == 1 && n4->src[0]->ne[3] == 1 &&
                                        n4->src[1]->type == GGML_TYPE_F32 &&
                                        n4->src[1]->data == node->src[1]->data &&
                                        n4->src[1]->ne[1] == 1 && n4->src[1]->ne[2] == 1 && n4->src[1]->ne[3] == 1 &&
                                        n4->type == GGML_TYPE_F32 &&
                                        n5->op == GGML_OP_UNARY && op_i32(n5, 0) == GGML_UNARY_OP_SIGMOID &&
                                        n5->src[0] && same_or_view_of(n5->src[0], n4) &&
                                        n5->src[0]->data == n4->data &&
                                        n5->type == GGML_TYPE_F32 && ggml_is_contiguous(n5) &&
                                        ggml_nelements(n5) == n4->src[0]->ne[1] &&
                                        is_dead_outside(n4, i4_ + 1, i5_) &&
                                        !ranges_overlap(tensor_range(n5), tensor_range(n3)) &&
                                        !ranges_overlap(tensor_range(n4->src[0]), tensor_range(n3)) &&
                                        !ranges_overlap(tensor_range(n5), tensor_range(node->src[1])) &&
                                        !ranges_overlap(tensor_range(n3), tensor_range(node->src[1]))) {
                                        fuse_kind = 33;
                                        fuse_end_idx = i5_;
                                        fuse_out = n3;   // gate_dst
                                        fuse_out2 = n5;  // beta_dst
                                        extra_srcs[2] = n4->src[0]; // a_b
                                        extra_cnt = 3;
                                    }
                                }
                            }
                        }
                    }
                }
                // f26: F16 MV + UNARY(SIGMOID) disabled (k_mv_gdn_f16 consolidated)
                if (false && fuse_kind == 0 && next_node->op == GGML_OP_UNARY &&
                    op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID &&
                    next_node->src[0] && same_or_view_of(next_node->src[0], node) &&
                    next_node->src[0]->data == node->data &&
                    next_node->type == GGML_TYPE_F32 && ggml_is_contiguous(next_node) &&
                    ggml_nelements(next_node) == a_->ne[1] &&
                    is_dead_outside(node, i + 1, i1)) {
                    fuse_kind = 26;
                    fuse_end_idx = i1;
                    fuse_out = next_node;
                }
            } else if (a_->type == GGML_TYPE_Q8_0 && (a_->ne[0] & 31) == 0 && (a_->ne[1] & 1) == 0 &&
                       ((reinterpret_cast<uintptr_t>(a_->data) | a_->nb[1]) & 1u) == 0) {
                // f27: Q8_0 MV(beta_alpha [k, 2*H]) + ADD/SOFTPLUS/MUL(alpha->gate) + SIGMOID(beta)
                const uint32_t nh = static_cast<uint32_t>(a_->ne[1] >> 1);
                const uintptr_t base_p = reinterpret_cast<uintptr_t>(node->data);
                const size_t half_bytes = static_cast<size_t>(nh) * 4u;
                if (next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1]) {
                    const ggml_tensor* a_view = same_or_view_of(next_node->src[0], node) ? next_node->src[0]
                                              : (same_or_view_of(next_node->src[1], node) ? next_node->src[1] : nullptr);
                    const ggml_tensor* dt_b = (a_view == next_node->src[0]) ? next_node->src[1] : next_node->src[0];
                    const int i2_ = next_real_idx(i1);
                    const int i3_ = (i2_ >= 0) ? next_real_idx(i2_) : -1;
                    const int i4_ = (i3_ >= 0) ? next_real_idx(i3_) : -1;
                    if (a_view && dt_b && i4_ >= 0) {
                        ggml_tensor* n2 = cgraph->nodes[i2_];
                        ggml_tensor* n3 = cgraph->nodes[i3_];
                        ggml_tensor* n4 = cgraph->nodes[i4_];
                        if (n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SOFTPLUS &&
                            n2->src[0] == next_node && can_skip_producer(next_node) && can_skip_producer(n2) &&
                            n3->op == GGML_OP_MUL && (n3->src[0] == n2 || n3->src[1] == n2) &&
                            n4->op == GGML_OP_UNARY && op_i32(n4, 0) == GGML_UNARY_OP_SIGMOID &&
                            n4->src[0] && same_or_view_of(n4->src[0], node)) {
                            const ggml_tensor* alog = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                            const uintptr_t ap = reinterpret_cast<uintptr_t>(a_view->data);
                            const uintptr_t bp = reinterpret_cast<uintptr_t>(n4->src[0]->data);
                            const bool halves_ok = (bp == base_p && ap == base_p + half_bytes) ||
                                                   (ap == base_p && bp == base_p + half_bytes);
                            const uint32_t m_ba = static_cast<uint32_t>(node->src[1]->ne[1]);
                            if (halves_ok && alog && dt_b->type == GGML_TYPE_F32 && alog->type == GGML_TYPE_F32 &&
                                n3->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                                a_view->nb[0] == 4u && (m_ba == 1u || a_view->nb[1] == node->nb[1]) &&
                                a_view->ne[0] == nh && a_view->ne[1] == m_ba &&
                                n4->src[0]->nb[0] == 4u && (m_ba == 1u || n4->src[0]->nb[1] == node->nb[1]) &&
                                n4->src[0]->ne[0] == nh && n4->src[0]->ne[1] == m_ba &&
                                ggml_is_contiguous(dt_b) && ggml_is_contiguous(alog) &&
                                ggml_is_contiguous(n3) && ggml_is_contiguous(n4) &&
                                ggml_nelements(n3) == static_cast<int64_t>(nh) * m_ba &&
                                ggml_nelements(n4) == static_cast<int64_t>(nh) * m_ba &&
                                dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                                alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                                (nh % dt_b->ne[0]) == 0 && (nh % alog->ne[0]) == 0 &&
                                is_dead_outside(node, i + 1, i4_) &&
                                !ranges_overlap(tensor_range(n3), tensor_range(n4)) &&
                                !ranges_overlap(tensor_range(n3), tensor_range(node->src[1])) &&
                                !ranges_overlap(tensor_range(n4), tensor_range(node->src[1])) &&
                                !ranges_overlap(tensor_range(n3), tensor_range(dt_b)) &&
                                !ranges_overlap(tensor_range(n4), tensor_range(dt_b)) &&
                                !ranges_overlap(tensor_range(n3), tensor_range(alog)) &&
                                !ranges_overlap(tensor_range(n4), tensor_range(alog))) {
                                fuse_kind = 27;
                                f27_beta_first = (bp == base_p) ? 1u : 0u;
                                fuse_end_idx = i4_;
                                fuse_out = n4;   // beta_dst
                                fuse_out2 = n3;  // gate_dst
                                extra_srcs[0] = dt_b;
                                extra_srcs[1] = alog;
                                extra_cnt = 2;
                            }
                        }
                    }
                }
            }
        }
        // Fusion 40 (Wave-12): GDN beta_alpha 4-in-1 post-act: ADD(alpha_view, dt_bias) + SOFTPLUS + MUL(a_log) + SIGMOID(beta_view)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_ADD && next_node &&
            node->src[0] && node->src[1] && node->type == GGML_TYPE_F32 &&
            node->ne[2] == 1 && node->ne[3] == 1 && node->ne[1] >= 2 && can_skip_producer(node)) {
            const ggml_tensor* a_view = node->src[0]->view_src ? node->src[0] : (node->src[1]->view_src ? node->src[1] : nullptr);
            const ggml_tensor* dt_b   = (a_view == node->src[0]) ? node->src[1] : node->src[0];
            const ggml_tensor* ba_src = a_view ? a_view->view_src : nullptr;
            const int i2_ = next_real_idx(i1);
            const int i3_ = (i2_ >= 0) ? next_real_idx(i2_) : -1;
            if (a_view && dt_b && ba_src && i3_ >= 0 && ba_src->type == GGML_TYPE_F32 &&
                ba_src->ne[0] == a_view->ne[0] * 2 && ba_src->ne[1] == a_view->ne[1] &&
                ba_src->ne[2] == 1 && ba_src->ne[3] == 1 && ba_src->nb[0] == 4u) {
                ggml_tensor* n2 = cgraph->nodes[i2_];
                ggml_tensor* n3 = cgraph->nodes[i3_];
                if (next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SOFTPLUS &&
                    next_node->src[0] == node && can_skip_producer(next_node) &&
                    n2->op == GGML_OP_MUL && (n2->src[0] == next_node || n2->src[1] == next_node) &&
                    n3->op == GGML_OP_UNARY && op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID &&
                    n3->src[0] && same_or_view_of(n3->src[0], ba_src)) {
                    const ggml_tensor* alog = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                    const uint32_t nh = static_cast<uint32_t>(a_view->ne[0]);
                    const uint32_t m_ba = static_cast<uint32_t>(a_view->ne[1]);
                    const uintptr_t base_p = reinterpret_cast<uintptr_t>(ba_src->data);
                    const uintptr_t ap = reinterpret_cast<uintptr_t>(a_view->data);
                    const uintptr_t bp = reinterpret_cast<uintptr_t>(n3->src[0]->data);
                    const size_t half_b = static_cast<size_t>(nh) * 4u;
                    const bool halves_ok = (bp == base_p && ap == base_p + half_b) || (ap == base_p && bp == base_p + half_b);
                    if (halves_ok && alog && dt_b->type == GGML_TYPE_F32 && alog->type == GGML_TYPE_F32 &&
                        n2->type == GGML_TYPE_F32 && n3->type == GGML_TYPE_F32 &&
                        a_view->nb[0] == 4u && a_view->nb[1] == ba_src->nb[1] &&
                        n3->src[0]->nb[0] == 4u && n3->src[0]->nb[1] == ba_src->nb[1] &&
                        n3->src[0]->ne[0] == nh && n3->src[0]->ne[1] == m_ba &&
                        ggml_is_contiguous(dt_b) && ggml_is_contiguous(alog) &&
                        ggml_is_contiguous(n2) && ggml_is_contiguous(n3) &&
                        ggml_nelements(n2) == static_cast<int64_t>(nh) * m_ba &&
                        ggml_nelements(n3) == static_cast<int64_t>(nh) * m_ba &&
                        dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                        alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                        (nh % dt_b->ne[0]) == 0 && (nh % alog->ne[0]) == 0 &&
                        !ranges_overlap(tensor_range(n2), tensor_range(ba_src)) &&
                        !ranges_overlap(tensor_range(n3), tensor_range(ba_src)) &&
                        !ranges_overlap(tensor_range(n2), tensor_range(n3)) &&
                        !ranges_overlap(tensor_range(n2), tensor_range(dt_b)) &&
                        !ranges_overlap(tensor_range(n3), tensor_range(dt_b)) &&
                        !ranges_overlap(tensor_range(n2), tensor_range(alog)) &&
                        !ranges_overlap(tensor_range(n3), tensor_range(alog))) {
                        fuse_kind = 40;
                        f27_beta_first = (bp == base_p) ? 1u : 0u;
                        fuse_end_idx = i3_;
                        fuse_out = n3;   // beta_dst
                        fuse_out2 = n2;  // gate_dst
                        extra_srcs[0] = ba_src;
                        extra_srcs[1] = dt_b;
                        extra_srcs[2] = alog;
                        extra_cnt = 3;
                    }
                }
            }
        }

        // Fusion 43 (Wave-13F): Universal ADD(a, b) + RMS_NORM(eps) + MUL(w) (dual output if ADD is alive!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_ADD &&
            next_node && next_node->op == GGML_OP_RMS_NORM && next_node->src[0] == node &&
            can_skip_producer(next_node) && node->src[0] && node->src[1]) {
            const int i2_ = next_real_idx(i1);
            ggml_tensor* n2 = (i2_ >= 0) ? cgraph->nodes[i2_] : nullptr;
            if (n2 && n2->op == GGML_OP_MUL && n2->src[0] && n2->src[1] &&
                (n2->src[0] == next_node || n2->src[1] == next_node)) {
                const int i3_ = next_real_idx(i2_);
                const ggml_tensor* n3 = (i3_ >= 0) ? cgraph->nodes[i3_] : nullptr;
                const bool defer_to_next = n3 && (n3->op == GGML_OP_ROPE ||
                    (n3->op == GGML_OP_UNARY && (op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n3, 0) == GGML_UNARY_OP_SILU)));
                const ggml_tensor* a = node->src[0];
                const ggml_tensor* b = node->src[1];
                const ggml_tensor* w = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                if (!defer_to_next && a && b && w &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                    node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a, node) && ggml_are_same_shape(node, next_node) && ggml_are_same_shape(next_node, n2) &&
                    b->ne[0] == node->ne[0] &&
                    (b->ne[1] == 1 || b->ne[1] == node->ne[1]) &&
                    (b->ne[2] == 1 || b->ne[2] == node->ne[2]) &&
                    (b->ne[3] == 1 || b->ne[3] == node->ne[3]) &&
                    w->ne[0] == node->ne[0] &&
                    (w->ne[1] == 1 || w->ne[1] == node->ne[1]) &&
                    (w->ne[2] == 1 || w->ne[2] == node->ne[2]) &&
                    (w->ne[3] == 1 || w->ne[3] == node->ne[3]) &&
                    (node->ne[0] & 3u) == 0 &&
                    a->nb[0] == 4u && b->nb[0] == 4u && w->nb[0] == 4u && node->nb[0] == 4u && n2->nb[0] == 4u &&
                    aligned16(a->data) && aligned16(b->data) && aligned16(w->data) &&
                    aligned16(node->data) && aligned16(n2->data) &&
                    ((a->nb[1] | a->nb[2] | a->nb[3] | b->nb[1] | b->nb[2] | b->nb[3] |
                      w->nb[1] | w->nb[2] | w->nb[3] | node->nb[1] | node->nb[2] | node->nb[3] |
                      n2->nb[1] | n2->nb[2] | n2->nb[3]) & 15u) == 0u) {
                    const bool write_h = !can_skip_producer(node);
                    const bool b_bcast = (b->ne[1] != node->ne[1] || b->ne[2] != node->ne[2] || b->ne[3] != node->ne[3]);
                    const MemRange r_a = tensor_range(a), r_b = tensor_range(b), r_w = tensor_range(w);
                    const MemRange r_h = tensor_range(node), r_n = tensor_range(n2);
                    const bool ha_ok = !write_h || !ranges_overlap(r_h, r_a) ||
                        (node->data == a->data && node->nb[1] == a->nb[1] && node->nb[2] == a->nb[2] && node->nb[3] == a->nb[3]);
                    const bool hb_ok = !write_h || !ranges_overlap(r_h, r_b) ||
                        (!b_bcast && node->data == b->data && node->nb[1] == b->nb[1] && node->nb[2] == b->nb[2] && node->nb[3] == b->nb[3]);
                    const bool h_ok  = !write_h || (ha_ok && hb_ok && !ranges_overlap(r_h, r_n) && !ranges_overlap(r_h, r_w));
                    const bool na_ok = !ranges_overlap(r_n, r_a) ||
                        ((write_h || node->ne[0] <= 4096) && n2->data == a->data &&
                         n2->nb[1] == a->nb[1] && n2->nb[2] == a->nb[2] && n2->nb[3] == a->nb[3]);
                    const bool nb_ok = !ranges_overlap(r_n, r_b) ||
                        (!b_bcast && (write_h || node->ne[0] <= 4096) && n2->data == b->data &&
                         n2->nb[1] == b->nb[1] && n2->nb[2] == b->nb[2] && n2->nb[3] == b->nb[3]);
                    const bool n_ok  = na_ok && nb_ok && !ranges_overlap(r_n, r_w);
                    if (h_ok && n_ok) {
                        fuse_kind = 50;
                        fuse_end_idx = i2_;
                        fuse_out = n2;
                        fuse_out2 = write_h ? node : nullptr;
                        extra_srcs[0] = w;
                        extra_cnt = 1;
                        fuse_f0 = op_f32(next_node, 0); // rms_norm eps
                    }
                }
            }
        }

        // Wave-14A Fusion 54: Universal ADD(x, bias1d) + UNARY(GELU/GELU_QUICK/SILU/RELU) OR ADD(x, bias1d) + ADD(res)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_ADD &&
            next_node && can_skip_producer(node) && node->src[0] && node->src[1] &&
            node->type == GGML_TYPE_F32 && (node->ne[0] & 3u) == 0u && node->nb[0] == 4u) {
            const ggml_tensor* s0 = node->src[0];
            const ggml_tensor* s1 = node->src[1];
            const bool s1_is_b1d = s1->ne[0] == node->ne[0] && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
                                   ggml_are_same_shape(s0, node);
            const bool s0_is_b1d = !s1_is_b1d && s0->ne[0] == node->ne[0] && s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1 &&
                                   ggml_are_same_shape(s1, node);
            if (s1_is_b1d || s0_is_b1d) {
                const ggml_tensor* x    = s1_is_b1d ? s0 : s1;
                const ggml_tensor* bias = s1_is_b1d ? s1 : s0;
                const uint64_t rows54 = static_cast<uint64_t>(node->ne[1]) * node->ne[2] * node->ne[3];
                if (rows54 > 0ULL && rows54 <= 0xffffffffULL &&
                    x->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
                    x->nb[0] == 4u && ggml_is_contiguous(bias) &&
                    aligned16(x->data) && aligned16(bias->data) &&
                    ((x->nb[1] | x->nb[2] | x->nb[3]) & 15u) == 0u) {
                    const MemRange r_x = tensor_range(x), r_b = tensor_range(bias);
                    if (next_node->op == GGML_OP_UNARY && next_node->src[0] == node &&
                        next_node->type == GGML_TYPE_F32 && ggml_are_same_shape(node, next_node) &&
                        next_node->nb[0] == 4u && aligned16(next_node->data) &&
                        ((next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0u) {
                        const int32_t uop = op_i32(next_node, 0);
                        int ac54 = 0;
                        if (uop == GGML_UNARY_OP_GELU) ac54 = 1;
                        else if (uop == GGML_UNARY_OP_GELU_QUICK) ac54 = 2;
                        else if (uop == GGML_UNARY_OP_SILU) ac54 = 3;
                        else if (uop == GGML_UNARY_OP_RELU) ac54 = 4;
                        const MemRange r_d = tensor_range(next_node);
                        const bool dx_ok = !ranges_overlap(r_d, r_x) ||
                            (next_node->data == x->data && next_node->nb[1] == x->nb[1] &&
                             next_node->nb[2] == x->nb[2] && next_node->nb[3] == x->nb[3]);
                        if (ac54 > 0 && dx_ok && !ranges_overlap(r_d, r_b)) {
                            fuse_kind = 54;
                            fuse_umode = ac54;
                            fuse_end_idx = i1;
                            fuse_out = next_node;
                            extra_srcs[0] = x;
                            extra_srcs[1] = bias;
                            extra_cnt = 2;
                        }
                    } else if (next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1] &&
                               (next_node->src[0] == node || next_node->src[1] == node)) {
                        const ggml_tensor* res = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                        if (res && res->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                            ggml_are_same_shape(res, node) && ggml_are_same_shape(next_node, node) &&
                            res->nb[0] == 4u && next_node->nb[0] == 4u &&
                            aligned16(res->data) && aligned16(next_node->data) &&
                            ((res->nb[1] | res->nb[2] | res->nb[3] |
                              next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0u) {
                            const MemRange r_d = tensor_range(next_node), r_r = tensor_range(res);
                            const bool dx_ok = !ranges_overlap(r_d, r_x) ||
                                (next_node->data == x->data && next_node->nb[1] == x->nb[1] &&
                                 next_node->nb[2] == x->nb[2] && next_node->nb[3] == x->nb[3]);
                            const bool dr_ok = !ranges_overlap(r_d, r_r) ||
                                (next_node->data == res->data && next_node->nb[1] == res->nb[1] &&
                                 next_node->nb[2] == res->nb[2] && next_node->nb[3] == res->nb[3]);
                            if (dx_ok && dr_ok && !ranges_overlap(r_d, r_b)) {
                                fuse_kind = 54;
                                fuse_umode = 0;
                                fuse_end_idx = i1;
                                fuse_out = next_node;
                                extra_srcs[0] = x;
                                extra_srcs[1] = bias;
                                extra_srcs[2] = res;
                                extra_cnt = 3;
                            }
                        }
                    }
                }
            }
        }

        // Fusion 30: ggml_conv_2d composite graph (IM2COL + RESHAPE + MUL_MAT + RESHAPE + PERMUTE + CONT) -> Direct Implicit-GEMM WMMA!
        static const bool no_wmma_conv_f = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
        if (fuse_kind == 0 && !no_fuse && !no_wmma_conv_f && node->op == GGML_OP_IM2COL &&
            op_i32(node, 6) == 1 && next_node && next_node->op == GGML_OP_MUL_MAT &&
            !next_node->src[2] && !next_node->src[3] && op_i32(next_node, 1) == 0 &&
            node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* cont = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            const ggml_tensor* r1 = next_node->src[0];
            const ggml_tensor* r2 = next_node->src[1];
            const ggml_tensor* ker = node->src[0];
            const ggml_tensor* inp = node->src[1];
            if (cont && cont->op == GGML_OP_CONT && cont->src[0] &&
                cont->src[0]->op == GGML_OP_PERMUTE && cont->src[0]->src[0] &&
                cont->src[0]->src[0]->op == GGML_OP_RESHAPE &&
                r1->op == GGML_OP_RESHAPE && r1->view_src == node && r1->src[0] == node &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                get_use_cnt(node) == 3u && get_use_cnt(r1) == 1u &&
                r2->data == ker->data && ggml_is_contiguous(ker) && ggml_is_contiguous(r2) && r2->type == ker->type &&
                r2->ne[0] == node->ne[0] && r2->ne[1] == ker->ne[3] && r2->ne[2] == 1 && r2->ne[3] == 1) {
                const ggml_tensor* p = cont->src[0];
                const ggml_tensor* r3 = p->src[0];
                const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
                const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
                const uint32_t cin = static_cast<uint32_t>(ker->ne[2]);
                const uint32_t cout = static_cast<uint32_t>(ker->ne[3]);
                const uint32_t ow = static_cast<uint32_t>(node->ne[1]);
                const uint32_t oh = static_cast<uint32_t>(node->ne[2]);
                const uint32_t nb = static_cast<uint32_t>(node->ne[3]);
                const uint64_t w_bytes_30 = static_cast<uint64_t>(kh) * kw * cout * ((cin + 15u) & ~15u) * 2u;
                if (r3->src[0] == next_node && r3->view_src == next_node && p->view_src == next_node &&
                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r3->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(p->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    get_use_cnt(next_node) == 5u && get_use_cnt(r3) == 1u && get_use_cnt(p) == 1u &&
                    cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
                    cont->ne[0] == ow && cont->ne[1] == oh && cont->ne[2] == cout && cont->ne[3] == nb &&
                    p->nb[0] == 4u && p->nb[1] == static_cast<size_t>(ow) * 4u &&
                    p->nb[2] == static_cast<size_t>(ow) * oh * nb * 4u &&
                    p->nb[3] == static_cast<size_t>(ow) * oh * 4u &&
                    kw <= 3u && kh <= 3u && op_i32(node, 0) == 1 && op_i32(node, 1) == 1 &&
                    op_i32(node, 4) == 1 && op_i32(node, 5) == 1 &&
                    (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32) &&
                    inp->type == GGML_TYPE_F32 && inp->nb[0] == 4u &&
                    cin >= 16u && cout >= 32u && ow * oh >= 64u && w_bytes_30 <= (64ULL << 20) &&
                    !ranges_overlap(tensor_range(cont), tensor_range(ker)) &&
                    !ranges_overlap(tensor_range(cont), tensor_range(inp))) {
                    fuse_kind = 30;
                    fuse_end_idx = i2;
                    fuse_out = cont;
                }
            }
        }
        // Fusion 31: ggml_conv_3d composite graph (IM2COL_3D + RESHAPE + MUL_MAT + RESHAPE + PERMUTE + CONT) -> Direct Implicit-GEMM WMMA!
        if (fuse_kind == 0 && !no_fuse && !no_wmma_conv_f && node->op == GGML_OP_IM2COL_3D &&
            next_node && next_node->op == GGML_OP_MUL_MAT &&
            !next_node->src[2] && !next_node->src[3] && op_i32(next_node, 1) == 0 &&
            node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* cont = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            const ggml_tensor* r1 = next_node->src[0];
            const ggml_tensor* r2 = next_node->src[1];
            const ggml_tensor* ker = node->src[0];
            const ggml_tensor* inp = node->src[1];
            if (cont && cont->op == GGML_OP_CONT && cont->src[0] &&
                cont->src[0]->op == GGML_OP_PERMUTE && cont->src[0]->src[0] &&
                cont->src[0]->src[0]->op == GGML_OP_RESHAPE &&
                r1->op == GGML_OP_RESHAPE && r1->view_src == node && r1->src[0] == node &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                get_use_cnt(node) == 3u && get_use_cnt(r1) == 1u &&
                r2->data == ker->data && ggml_is_contiguous(ker) && ggml_is_contiguous(r2) && r2->type == ker->type) {
                const ggml_tensor* p = cont->src[0];
                const ggml_tensor* r3 = p->src[0];
                const int32_t ic_i = op_i32(node, 9);
                const uint32_t IC = (ic_i > 0) ? static_cast<uint32_t>(ic_i) : 0u;
                const bool exact_ic = (ic_i > 0) && (ker->ne[3] % ic_i == 0) && (inp->ne[3] % ic_i == 0);
                const uint32_t OC = exact_ic ? static_cast<uint32_t>(ker->ne[3] / ic_i) : 0u;
                const uint32_t N  = exact_ic ? static_cast<uint32_t>(inp->ne[3] / ic_i) : 0u;
                const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
                const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
                const uint32_t kd = static_cast<uint32_t>(ker->ne[2]);
                const uint32_t ow = static_cast<uint32_t>(node->ne[1]);
                const uint32_t oh = static_cast<uint32_t>(node->ne[2]);
                const uint32_t od = (N > 0u && (node->ne[3] % N) == 0) ? static_cast<uint32_t>(node->ne[3] / N) : 0u;
                const uint64_t w_bytes_31 = static_cast<uint64_t>(kd) * kh * kw * OC * ((IC + 15u) & ~15u) * 2u;
                if (IC >= 16u && OC >= 32u && N > 0u && od > 0u && w_bytes_31 <= (64ULL << 20) &&
                    r2->ne[0] == node->ne[0] && r2->ne[1] == OC && r2->ne[2] == 1 && r2->ne[3] == 1 &&
                    r3->src[0] == next_node && r3->view_src == next_node && p->view_src == next_node &&
                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r3->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(p->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    get_use_cnt(next_node) == 5u && get_use_cnt(r3) == 1u && get_use_cnt(p) == 1u &&
                    cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
                    cont->ne[0] == static_cast<int64_t>(ow) * oh && cont->ne[1] == od &&
                    cont->ne[2] == OC && cont->ne[3] == N &&
                    p->nb[0] == 4u && p->nb[1] == static_cast<size_t>(ow) * oh * 4u &&
                    p->nb[2] == static_cast<size_t>(ow) * oh * od * N * 4u &&
                    p->nb[3] == static_cast<size_t>(ow) * oh * od * 4u &&
                    kw <= 3u && kh <= 3u && kd <= 3u &&
                    op_i32(node, 0) == 1 && op_i32(node, 1) == 1 && op_i32(node, 2) == 1 &&
                    op_i32(node, 6) == 1 && op_i32(node, 7) == 1 && op_i32(node, 8) == 1 &&
                    (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32) &&
                    inp->type == GGML_TYPE_F32 && inp->nb[0] == 4u &&
                    ow * oh * od >= 64u &&
                    !ranges_overlap(tensor_range(cont), tensor_range(ker)) &&
                    !ranges_overlap(tensor_range(cont), tensor_range(inp))) {
                    fuse_kind = 31;
                    fuse_end_idx = i2;
                    fuse_out = cont;
                }
            }
        }
        // Fusion 32: FLASH_ATTN_EXT + UNARY(SIGMOID/SILU, gate) + MUL -> fused k_fa_reduce_gate!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_FLASH_ATTN_EXT && next_node &&
            next_node->op == GGML_OP_UNARY &&
            (op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID || op_i32(next_node, 0) == GGML_UNARY_OP_SILU) &&
            next_node->src[0] && can_skip_producer(next_node) &&
            node->type == GGML_TYPE_F32 && node->src[0] && node->src[2]) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_MUL && n2->src[0] && n2->src[1] &&
                (n2->src[0] == next_node || n2->src[1] == next_node)) {
                const ggml_tensor* other_fa = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                const ggml_tensor* gate = next_node->src[0];
                const int64_t dv_f = node->ne[0];
                const int64_t nh_f = node->ne[1];
                const int64_t nq_f = node->ne[2];
                const int64_t nb_f = node->ne[3];
                uint64_t fg_gnb1 = 0, fg_gnb2 = 0, fg_gnb3 = 0;
                uint64_t fg_dnb1 = 0, fg_dnb2 = 0, fg_dnb3 = 0;
                bool f32_shape_ok = false;
                if (other_fa->ne[0] == dv_f && other_fa->ne[1] == nh_f && other_fa->ne[2] == nq_f && other_fa->ne[3] == nb_f &&
                    gate->ne[0] == dv_f && gate->ne[1] == nh_f && gate->ne[2] == nq_f && gate->ne[3] == nb_f &&
                    n2->ne[0] == dv_f && n2->ne[1] == nh_f && n2->ne[2] == nq_f && n2->ne[3] == nb_f) {
                    fg_gnb1 = gate->nb[1]; fg_gnb2 = gate->nb[2]; fg_gnb3 = gate->nb[3];
                    fg_dnb1 = n2->nb[1];   fg_dnb2 = n2->nb[2];   fg_dnb3 = n2->nb[3];
                    f32_shape_ok = true;
                } else if (other_fa->ne[0] == dv_f && other_fa->ne[1] == nh_f * nq_f && other_fa->ne[2] == nb_f && other_fa->ne[3] == 1 &&
                           gate->ne[0] == dv_f && gate->ne[1] == nh_f * nq_f && gate->ne[2] == nb_f && gate->ne[3] == 1 &&
                           n2->ne[0] == dv_f && n2->ne[1] == nh_f * nq_f && n2->ne[2] == nb_f && n2->ne[3] == 1) {
                    fg_gnb1 = gate->nb[1]; fg_gnb2 = gate->nb[1] * static_cast<uint64_t>(nh_f); fg_gnb3 = gate->nb[2];
                    fg_dnb1 = n2->nb[1];   fg_dnb2 = n2->nb[1] * static_cast<uint64_t>(nh_f);   fg_dnb3 = n2->nb[2];
                    f32_shape_ok = true;
                } else if (other_fa->ne[0] == dv_f * nh_f && other_fa->ne[1] == nq_f && other_fa->ne[2] == nb_f && other_fa->ne[3] == 1 &&
                           gate->ne[0] == dv_f * nh_f && gate->ne[1] == nq_f && gate->ne[2] == nb_f && gate->ne[3] == 1 &&
                           n2->ne[0] == dv_f * nh_f && n2->ne[1] == nq_f && n2->ne[2] == nb_f && n2->ne[3] == 1) {
                    fg_gnb1 = static_cast<uint64_t>(dv_f) * 4u; fg_gnb2 = gate->nb[1]; fg_gnb3 = gate->nb[2];
                    fg_dnb1 = static_cast<uint64_t>(dv_f) * 4u; fg_dnb2 = n2->nb[1];   fg_dnb3 = n2->nb[2];
                    f32_shape_ok = true;
                }
                bool f32_no_src_ov = true;
                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                    if (node->src[s_] && ranges_overlap(tensor_range(n2), tensor_range(node->src[s_]))) {
                        f32_no_src_ov = false; break;
                    }
                }
                if (f32_shape_ok && f32_no_src_ov && ggml_is_contiguous(node) &&
                    same_or_view_of(other_fa, node) && other_fa->data == node->data &&
                    ggml_is_contiguous(other_fa) &&
                    node->src[2]->ne[0] == dv_f && node->src[0]->ne[2] == nh_f &&
                    node->src[0]->ne[1] == nq_f && node->src[0]->ne[3] == nb_f &&
                    gate->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                    gate->nb[0] == 4u && n2->nb[0] == 4u && ggml_is_contiguous(n2) &&
                    (dv_f & 3) == 0 && aligned16(gate->data) && aligned16(node->data) && aligned16(n2->data) &&
                    ((gate->nb[1] | gate->nb[2] | gate->nb[3] | fg_gnb1 | fg_gnb2 | fg_gnb3) & 15u) == 0 &&
                    !ranges_overlap(tensor_range(gate), tensor_range(node)) &&
                    !ranges_overlap(tensor_range(gate), tensor_range(n2)) &&
                    is_dead_outside(node, i + 1, i2)) {
                    fuse_kind = 32;
                    fuse_umode = (op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                    fuse_end_idx = i2;
                    fuse_out = n2;
                    extra_srcs[0] = gate;
                    extra_cnt = 1;
                    f32_gnb1_ = fg_gnb1; f32_gnb2_ = fg_gnb2; f32_gnb3_ = fg_gnb3;
                    f32_dnb1_ = fg_dnb1; f32_dnb2_ = fg_dnb2; f32_dnb3_ = fg_dnb3;
                }
            }
        }
        // Record OpUnit(s) in Phase 1
        if (hoisted_pre_idx >= 0) {
            append_simple_unit(hoisted_pre_idx);
        }
        {
            OpUnit u{};
            u.node_idx = i;
            u.fuse_kind = fuse_kind;
            u.fuse_end_idx = fuse_end_idx;
            u.fuse_out = fuse_out;
            u.fuse_out2 = fuse_out2;
            u.fuse_out3 = fuse_out3;
            for (uint32_t e_ = 0; e_ < extra_cnt; ++e_) u.extra_srcs[e_] = extra_srcs[e_];
            u.extra_cnt = extra_cnt;
            u.fuse_umode = fuse_umode;
            u.sw_ag = sw_ag;
            u.sw_au = sw_au;
            u.f24_rope = f24_rope;
            u.f24_set_rows = f24_set_rows;
            u.f27_beta_first = f27_beta_first;
            u.fuse_f0 = fuse_f0;
            u.fuse_f1 = fuse_f1;
            u.fuse_f2 = fuse_f2;
            u.fuse_f3 = fuse_f3;
            u.f32_g_nb1 = f32_gnb1_; u.f32_g_nb2 = f32_gnb2_; u.f32_g_nb3 = f32_gnb3_;
            u.f32_d_nb1 = f32_dnb1_; u.f32_d_nb2 = f32_dnb2_; u.f32_d_nb3 = f32_dnb3_;
            u.moe_bg = moe_bg_; u.moe_bu = moe_bu_; u.moe_bd = moe_bd_;
            u.moe_ag_off = moe_ag_off_; u.moe_au_off = moe_au_off_;
            u.moe_bg_off = moe_bg_off_; u.moe_bu_off = moe_bu_off_;
            u.moe_glu_op = moe_glu_op_;
            u.moe_use_wmma = moe_use_wmma_;
            u.f41_ops = f41_ops_; u.f41_n = f41_n_;
            for (uint32_t k_ = 0u; k_ < 6u; ++k_) { u.f41_p0[k_] = f41_p0_[k_]; u.f41_p1[k_] = f41_p1_[k_]; }
            u.moe_ids_valid = ((node->op == GGML_OP_MUL_MAT_ID || fuse_kind == 10 || fuse_kind == 29 || fuse_kind == FK_MOE_GLU || fuse_kind == FK_MOE_DOWN || fuse_kind == 46) && node->src[0] && node->src[2])
                ? is_valid_moe_ids(node->src[2], static_cast<uint32_t>(node->src[0]->ne[2]), i) : false;
            u.gdn_l2_idx = (fuse_kind == 0 || fuse_kind == 11) ? gdn_l2_map[i] : -1;
            u.conv_pf_idx = (fuse_kind == 37) ? conv_pf_map[i] : -1;
            u.w14a_conv_idx = (fuse_kind == 55) ? w14a_conv_map[i] : -1;
            if (fuse_kind == 9) u.moe_slot_idx = cur_moe_swiglu_idx++;
            else if (fuse_kind == 15) u.moe_slot_idx = cur_moe_down_idx++;
            else if (fuse_kind == 34) u.moe_slot_idx = cur_mega_router_idx++;
            const uint64_t w8b_b23 = (node->op == GGML_OP_MUL_MAT && node->src[1])
                ? (static_cast<uint64_t>(node->src[1]->ne[2]) * static_cast<uint64_t>(node->src[1]->ne[3])) : 0ULL;
            const bool w8b_gdn_scratch = node->op == GGML_OP_MUL_MAT &&
                node->src[0] && node->src[1] && w8b_b23 <= 0xffffffffULL &&
                w8b_wmma_sk64_factor(node->src[0], static_cast<uint32_t>(node->src[0]->ne[1]),
                    static_cast<uint32_t>(node->src[1]->ne[1]), static_cast<uint32_t>(node->src[0]->ne[0]),
                    static_cast<uint32_t>(w8b_b23)) > 1u;
            const bool f37_scr = (fuse_kind == 37 && conv_pf_infos[u.conv_pf_idx].mid_gr != nullptr);
            const bool f21_scr = (fuse_kind == 21 && node->src[1] &&
                                  node->src[1]->ne[1] >= 24 && node->src[1]->ne[1] < 1024);
            const bool gdn_wmma_scr = (node->op == GGML_OP_GATED_DELTA_NET && (fuse_kind == 0 || fuse_kind == 11) &&
                                       node->src[2] && node->src[3] && node->src[2]->ne[0] == 128 &&
                                       node->src[3]->ne[0] != 128 && node->src[2]->ne[2] >= 128);
            u.uses_scratch = uses_scratch || gdn_wmma_scr || node->op == GGML_OP_FLASH_ATTN_BACK || w8b_gdn_scratch || f37_scr || f21_scr ||
                             fuse_kind == 30 || fuse_kind == 31 || fuse_kind == 32;
            u.uses_moe_buf = uses_moe_buf_base || fuse_kind == 29 || fuse_kind == 46 ||
                             ((fuse_kind == FK_MOE_GLU || fuse_kind == FK_MOE_DOWN) && moe_use_wmma_) ||
                             (fuse_kind == 34 && node->src[1] && node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8);
            u.mutates_opt_srcs = mutates_opt_srcs;
            u.is_anchor = mutates_opt_srcs || node->op == GGML_OP_FLASH_ATTN_BACK;
            u.read_off = static_cast<uint32_t>(unit_reads.size());
            u.write_off = static_cast<uint32_t>(unit_writes.size());
            u.r_min = UINTPTR_MAX; u.r_max = 0; u.w_min = UINTPTR_MAX; u.w_max = 0;
            auto push_w = [&](const ggml_tensor* t) {
                const MemRange r = tensor_range(t);
                if (r.lo < r.hi) {
                    unit_writes.push_back(r);
                    if (r.lo < u.w_min) u.w_min = r.lo;
                    if (r.hi > u.w_max) u.w_max = r.hi;
                }
            };
            auto push_r = [&](const ggml_tensor* t) {
                const MemRange r = tensor_range(t);
                if (r.lo < r.hi) {
                    unit_reads.push_back(r);
                    if (r.lo < u.r_min) u.r_min = r.lo;
                    if (r.hi > u.r_max) u.r_max = r.hi;
                }
            };
            if (fuse_kind == 0) {
                push_w(node);
                if (node->op == GGML_OP_SET_ROWS && node->src[2]) push_w(node->src[2]);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor* st = node->src[s];
                    if (!st) continue;
                    if (u.gdn_l2_idx >= 0) {
                        const GdnL2Info& gi = gdn_l2_infos[u.gdn_l2_idx];
                        if (s == 0 && gi.q_raw) st = gi.q_raw;
                        if (s == 1 && gi.k_raw) st = gi.k_raw;
                        if (s == 2 && gi.v_raw) st = gi.v_raw;
                    }
                    push_r(st);
                    if (mutates_opt_srcs && (s == 0 || (node->op == GGML_OP_OPT_STEP_ADAMW && (s == 2 || s == 3)))) {
                        push_w(st);
                    }
                }
            } else {
                push_w(fuse_out);
                if (fuse_out2) push_w(fuse_out2);
                if (fuse_out3) push_w(fuse_out3);
                if (fuse_kind == 11 || fuse_kind == 32 || fuse_kind == 34 || fuse_kind == FK_SSM_SCAN_CPY) push_w(node);
                if (fuse_kind == 24 && f24_set_rows && f24_set_rows->src[2]) push_w(f24_set_rows->src[2]);
                if (fuse_kind == 37) {
                    const ConvPrefillFuseInfo& ci = conv_pf_infos[u.conv_pf_idx];
                    push_r(ci.cat_node->src[0]);
                    push_r(ci.cat_node->src[1]);
                    push_r(ci.coef_node);
                    if (ci.mid_gr) {
                        push_r(ci.mid_gr->src[0]);
                        push_r(ci.mid_gr->src[1]);
                        push_w(ci.mid_cpy);
                    }
                }
                if (fuse_kind == 55) {
                    const W14aConvFuseInfo& ci = w14a_conv_infos[u.w14a_conv_idx];
                    push_r(ci.cat_node->src[0]);
                    push_r(ci.cat_node->src[1]);
                    push_r(ci.coef_node);
                    if (ci.bias_node) push_r(ci.bias_node);
                }
                if (fuse_kind != 7 && fuse_kind != 8 && fuse_kind != 9 && fuse_kind != 10 && fuse_kind != 14 && fuse_kind != 37 && fuse_kind != 40 && fuse_kind != FK_MOE_GLU && fuse_kind != 54 && fuse_kind != 55) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor* st = node->src[s];
                        if (!st) continue;
                        if (fuse_kind == 11 && u.gdn_l2_idx >= 0) {
                            const GdnL2Info& gi = gdn_l2_infos[u.gdn_l2_idx];
                            if (s == 0 && gi.q_raw) st = gi.q_raw;
                            if (s == 1 && gi.k_raw) st = gi.k_raw;
                            if (s == 2 && gi.v_raw) st = gi.v_raw;
                        }
                        push_r(st);
                    }
                }
                for (uint32_t e_ = 0; e_ < extra_cnt; ++e_) {
                    if (extra_srcs[e_]) push_r(extra_srcs[e_]);
                }
            }
            u.read_cnt = static_cast<uint32_t>(unit_reads.size()) - u.read_off;
            u.write_cnt = static_cast<uint32_t>(unit_writes.size()) - u.write_off;
            op_units.push_back(u);
        }
        if (fuse_kind != 0) {
            while (ri + 1 < real_nodes.size() && real_nodes[ri + 1] <= fuse_end_idx) ++ri;
        }
    }

    // Phase 1.5: Wave-6A Intra-WG Zero-Barrier Mega-GDN Fusion (f20 CONV_STATE_SSM_SILU + f11 GDN_S128_L2 [+ f28 RMS_NORM_MUL_GATE] -> f34)
    static const bool no_mega = (std::getenv("GGML_KFD_NO_MEGA") != nullptr);
    if (!no_mega && !no_fuse && !is_prefill_graph && op_units.size() >= 2u) {
        auto unit_ranges_overlap = [](uint32_t a_off, uint32_t a_cnt, uintptr_t a_min, uintptr_t a_max,
                                      const std::vector<MemRange>& av,
                                      uint32_t b_off, uint32_t b_cnt, uintptr_t b_min, uintptr_t b_max,
                                      const std::vector<MemRange>& bv) -> bool {
            if (!a_cnt || !b_cnt || a_max <= b_min || b_max <= a_min) return false;
            for (uint32_t i_ = 0u; i_ < a_cnt; ++i_) {
                const MemRange& ra = av[a_off + i_];
                if (ra.hi <= b_min || ra.lo >= b_max) continue;
                for (uint32_t j_ = 0u; j_ < b_cnt; ++j_) {
                    const MemRange& rb = bv[b_off + j_];
                    if (ra.lo < rb.hi && rb.lo < ra.hi) return true;
                }
            }
            return false;
        };
        auto unit_touches_range = [&](const OpUnit& u, const MemRange& r, bool chk_r, bool chk_w) -> bool {
            if (chk_r && u.read_cnt && u.r_min < r.hi && r.lo < u.r_max) {
                for (uint32_t k_ = 0u; k_ < u.read_cnt; ++k_) {
                    const MemRange& ur = unit_reads[u.read_off + k_];
                    if (ur.lo < r.hi && r.lo < ur.hi) return true;
                }
            }
            if (chk_w && u.write_cnt && u.w_min < r.hi && r.lo < u.w_max) {
                for (uint32_t k_ = 0u; k_ < u.write_cnt; ++k_) {
                    const MemRange& uw = unit_writes[u.write_off + k_];
                    if (uw.lo < r.hi && r.lo < uw.hi) return true;
                }
            }
            return false;
        };
        auto units_conflict = [&](const OpUnit& a, const OpUnit& b) -> bool {
            return unit_ranges_overlap(a.write_off, a.write_cnt, a.w_min, a.w_max, unit_writes,
                                       b.read_off,  b.read_cnt,  b.r_min, b.r_max, unit_reads) ||
                   unit_ranges_overlap(a.read_off,  a.read_cnt,  a.r_min, a.r_max, unit_reads,
                                       b.write_off, b.write_cnt, b.w_min, b.w_max, unit_writes) ||
                   unit_ranges_overlap(a.write_off, a.write_cnt, a.w_min, a.w_max, unit_writes,
                                       b.write_off, b.write_cnt, b.w_min, b.w_max, unit_writes);
        };
        auto is_range_dead_after = [&](size_t start_u, const MemRange& r, int skip_u) -> bool {
            for (size_t k_ = start_u; k_ < op_units.size(); ++k_) {
                if (static_cast<int>(k_) == skip_u || op_units[k_].mega_dead) continue;
                const OpUnit& uk = op_units[k_];
                if (unit_touches_range(uk, r, true, false)) return false;
                if (unit_touches_range(uk, r, false, true)) {
                    for (uint32_t w_ = 0u; w_ < uk.write_cnt; ++w_) {
                        const MemRange& uw = unit_writes[uk.write_off + w_];
                        if (uw.lo <= r.lo && uw.hi >= r.hi) return true;
                    }
                }
            }
            return true;
        };

        uint32_t next_mega_slot = 0u;
        bool any_merged = false;
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& uc = op_units[ui];
            if (uc.mega_dead || uc.fuse_kind != 20) continue;
            const ggml_tensor* cnode = cgraph->nodes[uc.node_idx];
            const uint32_t nr = static_cast<uint32_t>(cnode->ne[1]);
            const uint32_t ns_c = static_cast<uint32_t>(cnode->ne[2]);
            if (ns_c != 1u || !uc.fuse_out || !uc.fuse_out2 || (uc.fuse_out->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            const MemRange conv_out_r = tensor_range(uc.fuse_out);
            int gi_idx = -1;
            const size_t lim = std::min(op_units.size(), ui + 12u);
            for (size_t uj = ui + 1u; uj < lim; ++uj) {
                if (op_units[uj].mega_dead) continue;
                if (op_units[uj].fuse_kind == 11) {
                    const ggml_tensor* gn = cgraph->nodes[op_units[uj].node_idx];
                    const GdnL2Info* l2 = (op_units[uj].gdn_l2_idx >= 0) ? &gdn_l2_infos[op_units[uj].gdn_l2_idx] : nullptr;
                    const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : gn->src[0];
                    const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : gn->src[1];
                    const ggml_tensor* v = gn->src[2];
                    const uintptr_t qp = reinterpret_cast<uintptr_t>(q->data);
                    const uintptr_t kp = reinterpret_cast<uintptr_t>(k->data);
                    const uintptr_t vp = reinterpret_cast<uintptr_t>(v->data);
                    if (qp >= conv_out_r.lo && qp < conv_out_r.hi &&
                        kp >= conv_out_r.lo && kp < conv_out_r.hi &&
                        vp >= conv_out_r.lo && vp < conv_out_r.hi) {
                        gi_idx = static_cast<int>(uj);
                        break;
                    }
                }
                if (units_conflict(uc, op_units[uj])) break;
            }
            if (gi_idx < 0) continue;
            OpUnit& ug = op_units[gi_idx];
            const ggml_tensor* gn = cgraph->nodes[ug.node_idx];
            const GdnL2Info* l2 = (ug.gdn_l2_idx >= 0) ? &gdn_l2_infos[ug.gdn_l2_idx] : nullptr;
            if (l2 && (l2->v_raw || l2->q_pad_r >= 2u || l2->q_use_nb || l2->k_use_nb)) continue;
            const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : gn->src[0];
            const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : gn->src[1];
            const ggml_tensor* v = gn->src[2];
            const uint32_t S = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const bool kda = (gn->src[3]->ne[0] == v->ne[0]);
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            if (S != 128u || kda || nt != 1u || ns != 1u || H == 0u || H > 64u ||
                neq1 == 0u || neq1 > 64u || nek1 == 0u || nek1 > 64u ||
                (H % neq1) != 0u || (H % nek1) != 0u) continue;
            if (q->nb[0] != 4u || k->nb[0] != 4u || v->nb[0] != 4u ||
                q->nb[1] != 512u || k->nb[1] != 512u || v->nb[1] != 512u) continue;
            const uintptr_t base_p = conv_out_r.lo;
            const uint64_t q_off = reinterpret_cast<uintptr_t>(q->data) - base_p;
            const uint64_t k_off = reinterpret_cast<uintptr_t>(k->data) - base_p;
            const uint64_t v_off = reinterpret_cast<uintptr_t>(v->data) - base_p;
            if ((q_off & 3u) != 0u || (k_off & 3u) != 0u || (v_off & 3u) != 0u) continue;
            const uint32_t q_ch = static_cast<uint32_t>(q_off >> 2);
            const uint32_t k_ch = static_cast<uint32_t>(k_off >> 2);
            const uint32_t v_ch = static_cast<uint32_t>(v_off >> 2);
            if (q_ch + neq1 * 128u > nr || k_ch + nek1 * 128u > nr || v_ch + H * 128u > nr ||
                (neq1 + nek1 + H) * 128u != nr) continue;
            auto dis = [](uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) { return a1 <= b0 || b1 <= a0; };
            if (!dis(q_ch, q_ch + neq1 * 128u, k_ch, k_ch + nek1 * 128u) ||
                !dis(q_ch, q_ch + neq1 * 128u, v_ch, v_ch + H * 128u) ||
                !dis(k_ch, k_ch + nek1 * 128u, v_ch, v_ch + H * 128u)) continue;
            if (!is_dead_outside(uc.fuse_out, uc.fuse_end_idx + 1, ug.fuse_end_idx)) continue;
            bool can_move_c = true;
            for (size_t uk = ui + 1u; uk < static_cast<size_t>(gi_idx); ++uk) {
                if (op_units[uk].mega_dead) continue;
                if (units_conflict(uc, op_units[uk])) { can_move_c = false; break; }
            }
            if (!can_move_c) continue;

            // Optional 3rd stage: absorb f28 (RMS_NORM_MUL_GATE) if it directly consumes ug's output
            int ng_idx = -1;
            const MemRange gdn_out_r = { reinterpret_cast<uintptr_t>(gn->data),
                                         reinterpret_cast<uintptr_t>(gn->data) + static_cast<size_t>(H) * 128u * 4u };
            if (!(gn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const size_t lim2 = std::min(op_units.size(), static_cast<size_t>(gi_idx) + 6u);
                for (size_t uk = static_cast<size_t>(gi_idx) + 1u; uk < lim2; ++uk) {
                    if (op_units[uk].mega_dead) continue;
                    if (op_units[uk].fuse_kind == 28) {
                        const ggml_tensor* nn = cgraph->nodes[op_units[uk].node_idx];
                        const ggml_tensor* nx = nn->src[0];
                        const ggml_tensor* nw = op_units[uk].extra_srcs[0];
                        const ggml_tensor* nz = op_units[uk].extra_srcs[1];
                        const ggml_tensor* nd = op_units[uk].fuse_out;
                        if (nx->data == gn->data && nd->ne[0] == 128 &&
                            static_cast<uint64_t>(nd->ne[1]) * nd->ne[2] * nd->ne[3] == H &&
                            nx->nb[1] == 512u && nd->nb[1] == 512u &&
                            nw->ne[2] == 1 && nw->ne[3] == 1 &&
                            nz->ne[2] == 1 && nz->ne[3] == 1 &&
                            nd->ne[2] == 1 && nd->ne[3] == 1 &&
                            aligned16(nw->data) && aligned16(nz->data) && aligned16(nd->data) &&
                            ((nw->nb[1] | nz->nb[1] | nd->nb[1]) & 15u) == 0u) {
                            bool can_pull_ng = true;
                            for (size_t um = static_cast<size_t>(gi_idx) + 1u; um < uk; ++um) {
                                if (op_units[um].mega_dead) continue;
                                if (units_conflict(op_units[um], op_units[uk]) ||
                                    unit_touches_range(op_units[um], gdn_out_r, true, true)) {
                                    can_pull_ng = false; break;
                                }
                            }
                            const bool gdn_out_dead = (nd->data == gn->data)
                                ? true
                                : is_range_dead_after(static_cast<size_t>(gi_idx) + 1u, gdn_out_r, static_cast<int>(uk));
                            if (can_pull_ng && gdn_out_dead) {
                                ng_idx = static_cast<int>(uk);
                            }
                        }
                        break;
                    }
                }
            }

            // Optional 4th stage (Wave 16): absorb preceding SIGMOID(beta) into k_mega_gdn_s128_w4* (umode |= 2u)
            int beta_sig_idx = -1;
            const ggml_tensor* beta_raw_t = nullptr;
            if (gn->src[4] && gn->src[4]->type == GGML_TYPE_F32 && !(gn->src[4]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const size_t lo_b = (static_cast<size_t>(gi_idx) > 8u) ? (static_cast<size_t>(gi_idx) - 8u) : 0u;
                for (int uk = gi_idx - 1; uk >= static_cast<int>(lo_b); --uk) {
                    if (op_units[uk].mega_dead || uk == static_cast<int>(ui)) continue;
                    const OpUnit& ub = op_units[uk];
                    if (ub.fuse_kind != 0) continue;
                    const ggml_tensor* bn = cgraph->nodes[ub.node_idx];
                    if (!bn || bn->op != GGML_OP_UNARY || op_i32(bn, 0) != GGML_UNARY_OP_SIGMOID) continue;
                    if (bn->data != gn->src[4]->data || bn->type != GGML_TYPE_F32) continue;
                    const ggml_tensor* braw = bn->src[0];
                    if (!braw || braw->type != GGML_TYPE_F32 || braw->nb[0] != 4u || !ggml_is_contiguous(braw) ||
                        braw->ne[0] != gn->src[4]->ne[0] || braw->ne[1] != gn->src[4]->ne[1] ||
                        braw->nb[1] != gn->src[4]->nb[1] || ggml_nbytes(bn) != ggml_nbytes(gn->src[4])) continue;
                    if ((bn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                        !is_dead_outside(bn, ub.fuse_end_idx + 1, ug.fuse_end_idx)) continue;
                    bool can_move_b = true;
                    for (size_t um = static_cast<size_t>(uk) + 1u; um < static_cast<size_t>(gi_idx); ++um) {
                        if (op_units[um].mega_dead || um == ui) continue;
                        if (units_conflict(ub, op_units[um])) { can_move_b = false; break; }
                    }
                    const MemRange braw_r = tensor_range(braw);
                    if (can_move_b &&
                        !ranges_overlap(braw_r, tensor_range(uc.fuse_out2)) &&
                        !ranges_overlap(braw_r, tensor_range(gn)) &&
                        !ranges_overlap(braw_r, tensor_range(ug.fuse_out)) &&
                        (ng_idx < 0 || !ranges_overlap(braw_r, tensor_range(op_units[ng_idx].fuse_out)))) {
                        beta_sig_idx = uk;
                        beta_raw_t = braw;
                    }
                    break;
                }
            }

            ug.fuse_kind = 36;
            ug.mega_aux_idx = uc.node_idx;
            ug.mega_t0 = uc.extra_srcs[0];
            ug.mega_t1 = uc.fuse_out2;
            ug.mega_u0 = q_ch;
            ug.mega_u1 = k_ch;
            ug.mega_u2 = v_ch;
            ug.mega_slot_idx = next_mega_slot++;
            ug.mega_has_ng = (ng_idx >= 0);
            ug.mega_beta_raw = beta_raw_t;
            if (beta_sig_idx >= 0) {
                op_units[beta_sig_idx].mega_dead = true;
            }
            if (ng_idx >= 0) {
                const OpUnit& ung = op_units[ng_idx];
                const ggml_tensor* nn = cgraph->nodes[ung.node_idx];
                ug.mega_t2 = ung.extra_srcs[0];
                ug.mega_t3 = ung.extra_srcs[1];
                ug.mega_t4 = ung.fuse_out;
                ug.mega_f0 = op_f32(nn, 0);
                ug.fuse_umode = ung.fuse_umode;
                op_units[ng_idx].mega_dead = true;
            }
            uc.mega_dead = true;

            ug.read_off = static_cast<uint32_t>(unit_reads.size());
            ug.write_off = static_cast<uint32_t>(unit_writes.size());
            ug.r_min = UINTPTR_MAX; ug.r_max = 0; ug.w_min = UINTPTR_MAX; ug.w_max = 0;
            auto mr_r = [&](const ggml_tensor* t) {
                const MemRange r = tensor_range(t);
                if (r.lo < r.hi) { unit_reads.push_back(r); if (r.lo < ug.r_min) ug.r_min = r.lo; if (r.hi > ug.r_max) ug.r_max = r.hi; }
            };
            auto mr_w = [&](const ggml_tensor* t) {
                const MemRange r = tensor_range(t);
                if (r.lo < r.hi) { unit_writes.push_back(r); if (r.lo < ug.w_min) ug.w_min = r.lo; if (r.hi > ug.w_max) ug.w_max = r.hi; }
            };
            mr_r(cnode->src[0]); mr_r(cnode->src[1]); mr_r(ug.mega_t0);
            mr_r(gn->src[3]); mr_r(ug.mega_beta_raw ? ug.mega_beta_raw : gn->src[4]); mr_r(gn->src[5]);
            mr_w(ug.mega_t1); mr_w(gn); mr_w(ug.fuse_out);
            if (ug.mega_has_ng) {
                mr_r(ug.mega_t2); mr_r(ug.mega_t3); mr_w(ug.mega_t4);
            }
            ug.read_cnt = static_cast<uint32_t>(unit_reads.size()) - ug.read_off;
            ug.write_cnt = static_cast<uint32_t>(unit_writes.size()) - ug.write_off;
            any_merged = true;
        }
        if (any_merged) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.6A (Wave-12 #24 / Wave-16): Decode Megafusions F39 (f23+mm+f59) & F41 (f22+mm+f59)
    if (!no_fuse && !is_prefill_graph && op_units.size() >= 3u) {
        bool any_m16 = false;
        for (size_t ui = 0; ui + 2u < op_units.size(); ++ui) {
            OpUnit& u1 = op_units[ui];
            OpUnit& u2 = op_units[ui + 1u];
            OpUnit& u3 = op_units[ui + 2u];
            if (u1.fuse_kind != 22 && u1.fuse_kind != 23) continue;
            if (u2.fuse_kind != 0 || u3.fuse_kind != 59) continue;
            const ggml_tensor* h_dst    = u1.fuse_out2; // [n_embd, 4, 1, 1]
            const ggml_tensor* norm_dst = u1.fuse_out;  // [n_embd, 4, 1, 1]
            const ggml_tensor* mm21     = cgraph->nodes[u2.node_idx];
            const ggml_tensor* sc21     = cgraph->nodes[u3.node_idx];
            if (!h_dst || !norm_dst || !mm21 || !sc21 || mm21->op != GGML_OP_MUL_MAT) continue;
            if (!mm21->src[0] || !mm21->src[1] || mm21->src[2] || mm21->src[3]) continue;
            if (mm21->src[0]->type != GGML_TYPE_Q8_0 || mm21->src[1]->type != GGML_TYPE_F32 ||
                mm21->type != GGML_TYPE_F32 || sc21->src[0] != mm21 || !can_skip_producer(mm21)) continue;
            if (h_dst->ne[2] != 1 || h_dst->ne[1] != 4 || h_dst->ne[0] > 2048 || (h_dst->ne[0] & 31) != 0) continue;
            if (mm21->src[1]->ne[1] != 1 || mm21->src[1]->ne[2] != 1 || mm21->src[1]->ne[3] != 1 ||
                mm21->src[1]->data != norm_dst->data || mm21->src[0]->ne[0] != h_dst->ne[0] * 4 ||
                mm21->src[0]->ne[1] <= 0 || mm21->src[0]->ne[1] > 512 ||
                mm21->src[0]->ne[2] != 1 || mm21->src[0]->ne[3] != 1 ||
                ((reinterpret_cast<uintptr_t>(mm21->src[0]->data) | mm21->src[0]->nb[1]) & 1u) != 0) continue;
            const MemRange hr  = tensor_range(h_dst);
            const MemRange sr  = tensor_range(u3.fuse_out2); // scale_dst
            const MemRange lr  = tensor_range(u3.fuse_out);  // silu_dst
            const MemRange wdr = tensor_range(mm21->src[0]);
            bool alias_in = false;
            for (uint32_t r_ = 0; r_ < u1.read_cnt; ++r_) {
                const MemRange& ur = unit_reads[u1.read_off + r_];
                if (ranges_overlap(hr, ur) || ranges_overlap(sr, ur) || ranges_overlap(lr, ur)) {
                    alias_in = true; break;
                }
            }
            if (alias_in || ranges_overlap(hr, wdr) || ranges_overlap(sr, wdr) || ranges_overlap(lr, wdr) ||
                ranges_overlap(hr, sr) || ranges_overlap(hr, lr) || ranges_overlap(sr, lr)) continue;
            const bool norm_dead = !(norm_dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                   is_dead_outside(norm_dst, u1.fuse_end_idx + 1, u3.fuse_end_idx);
            if (!norm_dead) {
                const MemRange nr = tensor_range(norm_dst);
                for (uint32_t r_ = 0; r_ < u1.read_cnt; ++r_) {
                    if (ranges_overlap(nr, unit_reads[u1.read_off + r_])) { alias_in = true; break; }
                }
                if (alias_in || ranges_overlap(nr, hr) || ranges_overlap(nr, sr) ||
                    ranges_overlap(nr, lr) || ranges_overlap(nr, wdr)) continue;
            }
            u1.fuse_kind    = (u1.fuse_kind == 23) ? 39 : 41;
            u1.mega_aux_idx = u2.node_idx;
            u1.mega_t0      = norm_dead ? nullptr : norm_dst;
            u1.mega_t4      = u3.fuse_out2;
            u1.fuse_out     = u3.fuse_out;
            u1.mega_f0      = u3.fuse_f0;
            std::memcpy(&u1.mega_u0, &u3.fuse_f1, 4);
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            for (uint32_t r_ = 0; r_ < u1.read_cnt; ++r_) unit_reads.push_back(unit_reads[u1.read_off + r_]);
            unit_reads.push_back(wdr);
            u1.read_off = new_ro; u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
            if (wdr.lo < u1.r_min) u1.r_min = wdr.lo;
            if (wdr.hi > u1.r_max) u1.r_max = wdr.hi;

            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
            unit_writes.push_back(hr);
            if (!norm_dead) unit_writes.push_back(tensor_range(norm_dst));
            unit_writes.push_back(lr);
            unit_writes.push_back(sr);
            u1.write_off = new_wo; u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
            u1.w_min = UINTPTR_MAX; u1.w_max = 0;
            for (uint32_t w_ = 0; w_ < u1.write_cnt; ++w_) {
                if (unit_writes[new_wo + w_].lo < u1.w_min) u1.w_min = unit_writes[new_wo + w_].lo;
                if (unit_writes[new_wo + w_].hi > u1.w_max) u1.w_max = unit_writes[new_wo + w_].hi;
            }
            u2.mega_dead = true;
            u3.mega_dead = true;
            any_m16 = true;
            ui += 2u;
        }
        if (any_m16) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.6C (Wave-13A): Universal Non-Adjacent Dual-MatMul-Add Fusion (fuse_kind 47 -> 48)
    // Merges earlier dead MUL_MAT(A1,B1) into later MUL_MAT(A2,B2)+ADD(mm1) when A1/B1 are unmodified in between.
    if (!no_fuse && op_units.size() >= 2u) {
        auto unit_writes_overlap = [&](const OpUnit& u, const MemRange& r) -> bool {
            if (u.write_cnt == 0u || u.w_min >= r.hi || r.lo >= u.w_max) return false;
            for (uint32_t k_ = 0u; k_ < u.write_cnt; ++k_) {
                const MemRange& uw = unit_writes[u.write_off + k_];
                if (uw.lo < r.hi && r.lo < uw.hi) return true;
            }
            return false;
        };
        auto unit_reads_overlap = [&](const OpUnit& u, const MemRange& r) -> bool {
            if (u.read_cnt == 0u || u.r_min >= r.hi || r.lo >= u.r_max) return false;
            for (uint32_t k_ = 0u; k_ < u.read_cnt; ++k_) {
                const MemRange& ur = unit_reads[u.read_off + k_];
                if (ur.lo < r.hi && r.lo < ur.hi) return true;
            }
            return false;
        };
        auto same_exact_lay13 = [](const ggml_tensor* dst, const ggml_tensor* src) -> bool {
            return dst->data == src->data && ggml_are_same_shape(dst, src) &&
                   dst->nb[0] == src->nb[0] && dst->nb[1] == src->nb[1] &&
                   dst->nb[2] == src->nb[2] && dst->nb[3] == src->nb[3] &&
                   dst->nb[1] >= static_cast<size_t>(dst->ne[0]) * sizeof(float);
        };
        bool any_w13_m = false;
        for (size_t ui = 1u; ui < op_units.size(); ++ui) {
            OpUnit& u_add = op_units[ui];
            if (u_add.mega_dead || u_add.fuse_kind != 47 || u_add.extra_cnt != 1u) continue;
            const ggml_tensor* mm2 = cgraph->nodes[u_add.node_idx];
            const ggml_tensor* other = u_add.extra_srcs[0];
            const ggml_tensor* out_t = u_add.fuse_out;
            if (!mm2 || !other || !out_t || !mm2->src[0] || !mm2->src[1]) continue;
            if (mm2->src[0]->ne[0] > 4 || mm2->src[0]->ne[1] > 4) continue;
            if (!can_skip_producer(other)) continue;

            // Search backwards for standalone MUL_MAT producer of `other`
            const size_t lo_u = (ui > 256u) ? (ui - 256u) : 0u;
            size_t found_uj = op_units.size();
            for (size_t uj = ui; uj-- > lo_u; ) {
                const OpUnit& cand = op_units[uj];
                if (cand.mega_dead) continue;
                if (cand.fuse_kind == 0 && cgraph->nodes[cand.node_idx] == other) {
                    found_uj = uj;
                    break;
                }
            }
            if (found_uj >= ui) continue;
            OpUnit& u_m1 = op_units[found_uj];
            const ggml_tensor* mm1 = cgraph->nodes[u_m1.node_idx];
            if (mm1->op != GGML_OP_MUL_MAT || op_i32(mm1, 1) != 0 || mm1->src[2] || mm1->src[3] ||
                !mm1->src[0] || !mm1->src[1]) continue;
            const ggml_tensor* a1 = mm1->src[0];
            const ggml_tensor* b1 = mm1->src[1];
            const ggml_tensor* a2 = mm2->src[0];
            const ggml_tensor* b2 = mm2->src[1];
            if (a1->type != GGML_TYPE_F32 || b1->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32 ||
                a1->nb[0] != sizeof(float) || b1->nb[0] != sizeof(float) ||
                !ggml_are_same_shape(mm1, mm2) ||
                a1->ne[0] < 1 || a1->ne[0] > 4 || a1->ne[1] < 1 || a1->ne[1] > 4 ||
                a1->ne[2] <= 0 || a1->ne[3] <= 0 ||
                (b1->ne[2] % a1->ne[2]) != 0 || (b1->ne[3] % a1->ne[3]) != 0) continue;

            const MemRange r_m1  = tensor_range(mm1);
            const MemRange r_a1  = tensor_range(a1);
            const MemRange r_b1  = tensor_range(b1);
            const MemRange r_a2  = tensor_range(a2);
            const MemRange r_b2  = tensor_range(b2);
            const MemRange r_out = tensor_range(out_t);
            if (ranges_overlap(r_m1, r_a2) || ranges_overlap(r_m1, r_b2)) continue;
            if (ranges_overlap(r_out, r_a1) || ranges_overlap(r_out, r_a2)) continue;
            const bool b1_safe = !ranges_overlap(r_out, r_b1) ||
                                 (same_exact_lay13(out_t, b1) && !ranges_overlap(r_b1, r_b2) &&
                                  !ranges_overlap(r_b1, r_a1) && !ranges_overlap(r_b1, r_a2));
            const bool b2_safe = !ranges_overlap(r_out, r_b2) ||
                                 (same_exact_lay13(out_t, b2) && !ranges_overlap(r_b2, r_b1) &&
                                  !ranges_overlap(r_b2, r_a1) && !ranges_overlap(r_b2, r_a2));
            if (!b1_safe || !b2_safe) continue;

            // Verify NO intervening unit writes to A1/B1 or reads/writes mm1's buffer
            bool intervening_ok = true;
            for (size_t uk = found_uj + 1u; uk < ui; ++uk) {
                const OpUnit& mid = op_units[uk];
                if (mid.mega_dead) continue;
                if (mid.is_anchor || unit_writes_overlap(mid, r_a1) || unit_writes_overlap(mid, r_b1) ||
                    unit_writes_overlap(mid, r_m1) || unit_reads_overlap(mid, r_m1)) {
                    intervening_ok = false;
                    break;
                }
            }
            if (!intervening_ok) continue;

            // Safe! Eliminate mm1 and upgrade u_add (mm2+ADD) -> fuse_kind = 48 disabled (k_mm2_add_f32_kn4 consolidated)
            continue;
            u_m1.mega_dead = true;
            u_add.fuse_kind = 48;
            u_add.extra_srcs[0] = a1;
            u_add.extra_srcs[1] = b1;
            u_add.extra_cnt = 2;
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            u_add.r_min = UINTPTR_MAX; u_add.r_max = 0;
            auto add_r13 = [&](const MemRange& r) {
                if (r.lo < r.hi) {
                    unit_reads.push_back(r);
                    if (r.lo < u_add.r_min) u_add.r_min = r.lo;
                    if (r.hi > u_add.r_max) u_add.r_max = r.hi;
                }
            };
            add_r13(r_a2); add_r13(r_b2); add_r13(r_a1); add_r13(r_b1);
            u_add.read_off = new_ro;
            u_add.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
            any_w13_m = true;
        }
        if (any_w13_m) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5D: 100%-Generic TOP_K_MASK -> FLASH_ATTN_EXT Sparse-Gather Fusion (prefill + decode)
    static const bool no_sparse_fa = (std::getenv("GGML_KFD_NO_SPARSE_FA") != nullptr);
    if (!no_fuse && !no_sparse_fa && op_units.size() >= 2u) {
        bool any_tkm_elided = false;
        auto unit_writes_overlap = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi = 0u; wi < uu.write_cnt; ++wi) {
                const MemRange& wr = unit_writes[uu.write_off + wi];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& fu = op_units[ui];
            if (fu.mega_dead || (fu.fuse_kind != 0 && fu.fuse_kind != 32)) continue;
            ggml_tensor* fa = cgraph->nodes[fu.node_idx];
            if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT ||
                !fa->src[0] || !fa->src[1] || !fa->src[2] || !fa->src[3] ||
                fa->src[5] || fa->src[6]) continue;
            const ggml_tensor* tkm = fa->src[3];
            if (tkm->op != GGML_OP_TOP_K_MASK ||
                !tkm->src[0] || !tkm->src[1] || tkm->src[2] || tkm->src[3] || tkm->src[4]) continue;
            const ggml_tensor* q = fa->src[0];
            const ggml_tensor* k = fa->src[1];
            const ggml_tensor* v = fa->src[2];
            const ggml_tensor* base_mask = tkm->src[0];
            const ggml_tensor* top_k = tkm->src[1];
            if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) continue;
            if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || q->ne[1] < 1) continue;
            if (q->ne[0] > 512 || v->ne[0] > 512) continue;
            if (q->ne[0] <= 256 && v->ne[0] <= 256 && (q->ne[2] / k->ne[2]) < 4) continue;
            if (op_f32(fa, 1) != 0.0f || op_f32(fa, 2) != 0.0f) continue;
            if (static_cast<uint64_t>(k->ne[1]) * k->nb[1] > 0x70000000ULL ||
                static_cast<uint64_t>(v->ne[1]) * v->nb[1] > 0x70000000ULL) continue;
            if (base_mask->type != GGML_TYPE_F16 && base_mask->type != GGML_TYPE_F32) continue;
            if (base_mask->ne[0] != k->ne[1] || base_mask->ne[1] != q->ne[1] ||
                base_mask->ne[2] != 1 || base_mask->ne[3] != 1) continue;
            if (top_k->type != GGML_TYPE_I32 || top_k->nb[0] != 4u ||
                top_k->ne[0] <= 0 || top_k->ne[1] != q->ne[1] ||
                top_k->ne[2] != 1 || top_k->ne[3] != 1) continue;
            if (k->ne[1] < 8 * top_k->ne[0]) continue;
            // Strip RESHAPE/VIEW to confirm top_k originates from TOP_K/ARGSORT (distinct indices guaranteed)
            const ggml_tensor* tk_root = top_k;
            for (int depth = 0; depth < 4 && tk_root; ++depth) {
                if (tk_root->op == GGML_OP_RESHAPE || tk_root->op == GGML_OP_VIEW) {
                    tk_root = tk_root->view_src ? tk_root->view_src : tk_root->src[0];
                } else {
                    break;
                }
            }
            if (!tk_root || (tk_root->op != GGML_OP_TOP_K && tk_root->op != GGML_OP_ARGSORT)) continue;
            // Locate tkm unit prior to fa unit
            int tkm_ui = -1;
            for (int pj = static_cast<int>(ui) - 1; pj >= 0; --pj) {
                if (op_units[pj].mega_dead) continue;
                if (cgraph->nodes[op_units[pj].node_idx] == tkm) { tkm_ui = pj; break; }
            }
            if (tkm_ui < 0) continue;
            // Verify neither base_mask nor top_k is overwritten between tkm_ui and ui
            const MemRange r_bm = tensor_range(base_mask);
            const MemRange r_tk = tensor_range(top_k);
            const MemRange r_fa = tensor_range(fa);
            const MemRange r_fo = (fu.fuse_kind == 32 && fu.fuse_out) ? tensor_range(fu.fuse_out) : MemRange{0, 0};
            if (ranges_overlap(r_fa, r_bm) || (r_fo.lo < r_fo.hi && ranges_overlap(r_fo, r_bm))) continue;
            const bool tk_aliases_dst = ranges_overlap(r_fa, r_tk) || (r_fo.lo < r_fo.hi && ranges_overlap(r_fo, r_tk));
            if (tk_aliases_dst && !ggml_is_contiguous(top_k)) continue;
            bool clobbered = false;
            for (size_t mid = static_cast<size_t>(tkm_ui) + 1; mid < ui; ++mid) {
                if (op_units[mid].mega_dead) continue;
                if (unit_writes_overlap(op_units[mid], r_bm) || unit_writes_overlap(op_units[mid], r_tk)) {
                    clobbered = true;
                    break;
                }
            }
            if (clobbered) continue;
            if (tk_aliases_dst) fu.uses_scratch = true;
            const int tkm_node_idx = op_units[tkm_ui].node_idx;
            fu.fa_sparse_top_k = top_k;
            fu.fa_sparse_base_mask = base_mask;
            fu.fa_sparse_tkm_idx = tkm_node_idx;
            // Rebuild fu's read ranges to include base_mask and top_k (preserving RAW hazard on top_k)
            const uint32_t old_ro = fu.read_off;
            const uint32_t old_rc = fu.read_cnt;
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            const MemRange r_tkm = tensor_range(tkm);
            auto push_sp_r = [&](const MemRange& mr) {
                if (mr.lo < mr.hi) {
                    unit_reads.push_back(mr);
                    if (mr.lo < fu.r_min) fu.r_min = mr.lo;
                    if (mr.hi > fu.r_max) fu.r_max = mr.hi;
                }
            };
            fu.r_min = UINTPTR_MAX;
            fu.r_max = 0;
            for (uint32_t ri_ = 0u; ri_ < old_rc; ++ri_) {
                const MemRange mr = unit_reads[old_ro + ri_];
                if (mr.lo == r_tkm.lo && mr.hi == r_tkm.hi) continue;
                push_sp_r(mr);
            }
            push_sp_r(r_bm);
            push_sp_r(r_tk);
            fu.read_off = new_ro;
            fu.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
            // Elide tkm if it is not an OUTPUT and has no other consumer in cgraph besides fa
            if (!(tkm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                bool other_use = false;
                for (int ci_ = tkm_node_idx + 1; ci_ < n_nodes_g && !other_use; ++ci_) {
                    if (ci_ == fu.node_idx) continue;
                    const ggml_tensor* ct = cgraph->nodes[ci_];
                    if (!ct) continue;
                    if (ct->view_src == tkm) { other_use = true; break; }
                    for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                        if (ct->src[s_] == tkm) { other_use = true; break; }
                    }
                }
                if (!other_use) {
                    op_units[tkm_ui].mega_dead = true;
                    any_tkm_elided = true;
                }
            }
        }
        if (any_tkm_elided) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5E: 100%-Generic Prefill CONCAT(conv_state, x) + [CPY(state_out)] + SSM_CONV(nc=4) + [SiLU] -> k_mall_ssm_conv_f32_64x64
    static const bool no_ssm_conv_fuse = (std::getenv("GGML_KFD_NO_SSM_CONV_FUSE") != nullptr);
    if (!no_fuse && !no_ssm_conv_fuse && op_units.size() >= 2u) {
        bool any_mc_elided = false;
        auto unit_ov_r = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
            for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                const MemRange& rr = unit_reads[uu.read_off + ri_];
                if (rr.lo < target.hi && target.lo < rr.hi) return true;
            }
            return false;
        };
        auto unit_ov_w = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                const MemRange& wr = unit_writes[uu.write_off + wi_];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& cu = op_units[ui];
            if (cu.mega_dead || cu.fuse_kind != 0) continue;
            ggml_tensor* conv = cgraph->nodes[cu.node_idx];
            if (!conv || conv->op != GGML_OP_SSM_CONV || !conv->src[0] || !conv->src[1]) continue;
            const ggml_tensor* c_src = conv->src[0];
            const ggml_tensor* coef  = conv->src[1];
            if (c_src->type != GGML_TYPE_F32 || coef->type != GGML_TYPE_F32 || conv->type != GGML_TYPE_F32) continue;
            if (coef->ne[0] != 4 || coef->nb[0] != 4u || conv->nb[0] != 4u) continue;
            const uint32_t nr = static_cast<uint32_t>(coef->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(conv->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(conv->ne[2]);
            if (nr < 64u || nt < 32u || ns < 1u) continue;
            if (!aligned16(conv->data) || (conv->nb[1] & 15u) != 0u || (conv->nb[2] & 15u) != 0u) continue;
            if (ggml_nbytes(conv) > 0x7fffffffULL) continue;

            // 1. Optional CONCAT(state_in[3], x[nt], dim=0) + optional CPY(state_out[3]) producer match
            bool fused_concat = false;
            bool place_at_cat = false;
            bool x_time_contig = false;
            int cat_ui = -1;
            int cpy_ui = -1;
            const ggml_tensor* st_in = nullptr;
            const ggml_tensor* x_in  = nullptr;
            ggml_tensor* st_out      = nullptr;
            uint64_t so_nb1 = 0u, so_nb2 = 0u;
            bool st_inplace = false;
            if (c_src->op == GGML_OP_CONCAT && op_i32(c_src, 0) == 0 &&
                c_src->src[0] && c_src->src[1] && !(c_src->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                c_src->src[0]->type == GGML_TYPE_F32 && c_src->src[1]->type == GGML_TYPE_F32 &&
                c_src->src[0]->ne[0] == 3 && c_src->src[1]->ne[0] == static_cast<int64_t>(nt) &&
                c_src->ne[0] == static_cast<int64_t>(nt + 3u) &&
                c_src->ne[1] == static_cast<int64_t>(nr) &&
                c_src->ne[2] == static_cast<int64_t>(ns) && c_src->ne[3] == 1 &&
                c_src->src[0]->nb[0] == 4u &&
                ((c_src->src[0]->nb[1] | c_src->src[0]->nb[2]) & 3u) == 0u &&
                ggml_nbytes(c_src->src[1]) <= 0x7fffffffULL) {
                const ggml_tensor* xi = c_src->src[1];
                const bool x_trans = (xi->nb[1] == 4u && ((xi->nb[0] | xi->nb[2]) & 3u) == 0u);
                const bool x_cont  = (!x_trans && xi->nb[0] == 4u && ((xi->nb[1] | xi->nb[2]) & 3u) == 0u);
                if (x_trans || x_cont) {
                    for (int pj = static_cast<int>(ui) - 1; pj >= 0; --pj) {
                        if (op_units[pj].mega_dead) continue;
                        if (cgraph->nodes[op_units[pj].node_idx] == c_src && op_units[pj].fuse_kind == 0) {
                            cat_ui = pj; break;
                        }
                    }
                    if (cat_ui >= 0) {
                        const int cat_nidx = op_units[cat_ui].node_idx;
                        const ggml_tensor* cand_st_in = c_src->src[0];
                        ggml_tensor* cand_cpy = nullptr;
                        bool cat_ok = true;
                        for (int ci_ = cat_nidx + 1; ci_ < n_nodes_g && cat_ok; ++ci_) {
                            if (ci_ == cu.node_idx) continue;
                            ggml_tensor* ct = cgraph->nodes[ci_];
                            if (!ct) continue;
                            if (ct->op == GGML_OP_VIEW || ct->op == GGML_OP_RESHAPE ||
                                ct->op == GGML_OP_PERMUTE || ct->op == GGML_OP_TRANSPOSE) continue;
                            if (ct->op == GGML_OP_CPY && ggml_nelements(ct) == 0) continue;
                            bool reads_cat = false;
                            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                                const ggml_tensor* st = ct->src[s_];
                                int hops = 0;
                                while (st && st != c_src && st->view_src && hops < 4) { st = st->view_src; ++hops; }
                                if (st == c_src) { reads_cat = true; break; }
                            }
                            if (!reads_cat) continue;
                            if (!cand_cpy && ct->op == GGML_OP_CPY && ct->type == GGML_TYPE_F32 &&
                                ct->src[0] && ct->src[0]->type == GGML_TYPE_F32 &&
                                reinterpret_cast<uintptr_t>(ct->src[0]->data) ==
                                    reinterpret_cast<uintptr_t>(c_src->data) + static_cast<uintptr_t>(nt) * 4u &&
                                ct->src[0]->ne[0] == 3 &&
                                ct->src[0]->ne[1] == static_cast<int64_t>(nr) &&
                                ct->src[0]->ne[2] == static_cast<int64_t>(ns) &&
                                ct->src[0]->nb[0] == 4u && ct->src[0]->nb[1] == c_src->nb[1] &&
                                ggml_is_contiguous(ct) &&
                                ggml_nelements(ct) == static_cast<int64_t>(3u) * nr * ns) {
                                uint64_t cand_so_nb2 = static_cast<uint64_t>(nr) * 12u;
                                bool shape_ok = true;
                                if (ns > 1u) {
                                    if (ct->ne[0] == static_cast<int64_t>(3u * nr) && ct->ne[1] == static_cast<int64_t>(ns)) {
                                        cand_so_nb2 = ct->nb[1];
                                    } else if (ct->ne[0] == 3 && ct->ne[1] == static_cast<int64_t>(nr) && ct->ne[2] == static_cast<int64_t>(ns)) {
                                        cand_so_nb2 = ct->nb[2];
                                    } else {
                                        shape_ok = false;
                                    }
                                }
                                if (shape_ok) {
                                    cand_cpy = ct;
                                    so_nb1 = 12u;
                                    so_nb2 = cand_so_nb2;
                                    continue;
                                }
                            }
                            cat_ok = false;
                        }
                        if (cat_ok && cand_cpy) {
                            for (size_t kj = 0; kj < op_units.size(); ++kj) {
                                if (!op_units[kj].mega_dead && op_units[kj].fuse_kind == 0 &&
                                    cgraph->nodes[op_units[kj].node_idx] == cand_cpy) {
                                    cpy_ui = static_cast<int>(kj); break;
                                }
                            }
                            if (cpy_ui < 0) cat_ok = false;
                        }
                        if (cat_ok) {
                            const MemRange r_st = tensor_range(cand_st_in);
                            const MemRange r_xi = tensor_range(xi);
                            const MemRange r_cf = tensor_range(coef);
                            if (cand_cpy) {
                                const MemRange r_so = tensor_range(cand_cpy);
                                if (ranges_overlap(r_so, r_xi) || ranges_overlap(r_so, r_cf)) cat_ok = false;
                                st_inplace = ranges_overlap(r_so, r_st);
                                if (st_inplace && !ggml_is_contiguous(cand_st_in)) cat_ok = false;
                            }
                            if (cat_ok) {
                                // Check Placement B (at ui): st_in & x_in unclobbered in (cat_ui, ui), state_out untouched between cpy_ui & ui
                                bool ok_at_ui = true;
                                for (size_t mid = static_cast<size_t>(cat_ui) + 1u; mid < ui && ok_at_ui; ++mid) {
                                    if (op_units[mid].mega_dead || static_cast<int>(mid) == cpy_ui) continue;
                                    if (unit_ov_w(op_units[mid], r_st) || unit_ov_w(op_units[mid], r_xi)) ok_at_ui = false;
                                }
                                if (ok_at_ui && cand_cpy) {
                                    const MemRange r_so = tensor_range(cand_cpy);
                                    const size_t lo_c = std::min(static_cast<size_t>(cpy_ui), ui);
                                    const size_t hi_c = std::max(static_cast<size_t>(cpy_ui), ui);
                                    for (size_t mid = lo_c + 1u; mid < hi_c && ok_at_ui; ++mid) {
                                        if (op_units[mid].mega_dead || static_cast<int>(mid) == cat_ui) continue;
                                        if (unit_ov_w(op_units[mid], r_so) || unit_ov_r(op_units[mid], r_so)) ok_at_ui = false;
                                    }
                                }
                                // Check Placement A (at cat_ui): coef not written in [cat_ui, ui), state_out untouched in (cat_ui, cpy_ui)
                                bool ok_at_cat = false;
                                if (!ok_at_ui) {
                                    ok_at_cat = true;
                                    for (size_t mid = static_cast<size_t>(cat_ui); mid < ui && ok_at_cat; ++mid) {
                                        if (op_units[mid].mega_dead || static_cast<int>(mid) == cpy_ui) continue;
                                        if (unit_ov_w(op_units[mid], r_cf)) ok_at_cat = false;
                                    }
                                    if (ok_at_cat && cand_cpy && cpy_ui > cat_ui) {
                                        const MemRange r_so = tensor_range(cand_cpy);
                                        for (size_t mid = static_cast<size_t>(cat_ui) + 1u; mid < static_cast<size_t>(cpy_ui) && ok_at_cat; ++mid) {
                                            if (op_units[mid].mega_dead || mid == ui) continue;
                                            if (unit_ov_w(op_units[mid], r_so) || unit_ov_r(op_units[mid], r_so)) ok_at_cat = false;
                                        }
                                    }
                                }
                                if (ok_at_ui || ok_at_cat) {
                                    fused_concat = true;
                                    place_at_cat = !ok_at_ui;
                                    x_time_contig = x_cont;
                                    st_in = cand_st_in;
                                    x_in  = xi;
                                    st_out = cand_cpy;
                                }
                            }
                        }
                    }
                }
            }
            // If not fused_concat, standalone k_mall_ssm_conv_f32_64x64 requires c_src layout constraints
            if (!fused_concat) {
                if (c_src->nb[0] != 4u || (c_src->nb[1] & 3u) != 0u || (c_src->nb[2] & 3u) != 0u ||
                    (static_cast<uint64_t>(nr - 1u) * c_src->nb[1] + static_cast<uint64_t>(nt + 3u) * 4u) > 0x7fffffffULL) {
                    continue;
                }
            }

            // 2. Optional SiLU consumer match (with in-place seq-time flags&8u OR c_src bounce when dst aliases x_in!)
            static const bool no_ssm_conv_bounce = (std::getenv("GGML_KFD_NO_SSM_CONV_BOUNCE") != nullptr);
            auto inplace_x_ok = [&](const ggml_tensor* d_cand) -> bool {
                if (!x_in || x_time_contig) return false;
                if (((nr + 63u) / 64u) * ns < 40u) return false;
                return d_cand->data == x_in->data &&
                       d_cand->nb[1] == x_in->nb[0] &&
                       (ns == 1u || d_cand->nb[2] == x_in->nb[2]);
            };
            auto bounce_csrc_ok = [&](const ggml_tensor* d_cand) -> bool {
                if (no_ssm_conv_bounce || !x_in) return false;
                if (!ggml_is_contiguous(c_src) || !aligned16(c_src->data) || !ggml_is_contiguous(d_cand)) return false;
                if (ggml_nbytes(c_src) < ggml_nbytes(d_cand)) return false;
                const MemRange r_cs = tensor_range(c_src);
                if (ranges_overlap(r_cs, tensor_range(x_in)) || ranges_overlap(r_cs, tensor_range(coef))) return false;
                if (ranges_overlap(r_cs, tensor_range(st_in)) && !ggml_is_contiguous(st_in)) return false;
                if (st_out && ranges_overlap(r_cs, tensor_range(st_out))) return false;
                return true;
            };
            bool do_silu = false;
            int silu_ui = -1;
            ggml_tensor* dst = conv;
            auto try_match_silu = [&](bool use_fc, bool use_pac) -> bool {
                do_silu = false; silu_ui = -1; dst = conv;
                if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || get_use_cnt(conv) != 1u) return false;
                const MemRange r_conv = tensor_range(conv);
                for (size_t sj = ui + 1u; sj < op_units.size(); ++sj) {
                    const OpUnit& su = op_units[sj];
                    if (su.mega_dead || (use_fc && static_cast<int>(sj) == cpy_ui)) continue;
                    ggml_tensor* sn = cgraph->nodes[su.node_idx];
                    if (su.fuse_kind == 0 && sn && sn->op == GGML_OP_UNARY &&
                        op_i32(sn, 0) == GGML_UNARY_OP_SILU && sn->src[0] == conv) {
                        if (sn->type == GGML_TYPE_F32 && sn->nb[0] == 4u &&
                            aligned16(sn->data) && (sn->nb[1] & 15u) == 0u && (sn->nb[2] & 15u) == 0u &&
                            sn->ne[0] == conv->ne[0] && sn->ne[1] == conv->ne[1] && sn->ne[2] == conv->ne[2] &&
                            ggml_nelements(sn) == ggml_nelements(conv) && ggml_nbytes(sn) <= 0x7fffffffULL) {
                            const MemRange r_sn = tensor_range(sn);
                            bool s_ok = !ranges_overlap(r_sn, tensor_range(coef));
                            if (use_fc) {
                                if (ranges_overlap(r_sn, tensor_range(x_in)) && !inplace_x_ok(sn) && !bounce_csrc_ok(sn)) s_ok = false;
                                if (ranges_overlap(r_sn, tensor_range(st_in)) && !ggml_is_contiguous(st_in)) s_ok = false;
                                if (st_out && ranges_overlap(r_sn, tensor_range(st_out))) s_ok = false;
                            } else {
                                if (ranges_overlap(r_sn, tensor_range(c_src))) s_ok = false;
                            }
                            const size_t start_chk = (use_fc && use_pac) ? (static_cast<size_t>(cat_ui) + 1u) : (ui + 1u);
                            for (size_t mid = start_chk; mid < sj && s_ok; ++mid) {
                                if (op_units[mid].mega_dead || mid == ui || (use_fc && static_cast<int>(mid) == cpy_ui)) continue;
                                if (unit_ov_w(op_units[mid], r_sn) || unit_ov_r(op_units[mid], r_sn)) s_ok = false;
                            }
                            if (s_ok) {
                                do_silu = true;
                                silu_ui = static_cast<int>(sj);
                                dst = sn;
                                return true;
                            }
                        }
                        break;
                    }
                    if (unit_ov_w(su, r_conv) || unit_ov_r(su, r_conv)) break;
                }
                return false;
            };
            try_match_silu(fused_concat, place_at_cat);
            bool use_seq_inplace = false;
            void* bounce_ptr = nullptr;
            // If fused_concat dst aliases x_in without exact in-place layout, try c_src bounce or fall back to standalone SSM_CONV -> SiLU
            if (fused_concat) {
                const MemRange r_dst0 = tensor_range(dst);
                const bool ov_x = ranges_overlap(r_dst0, tensor_range(x_in));
                const bool seq_ip = ov_x && inplace_x_ok(dst);
                const bool use_bnc = ov_x && !seq_ip && bounce_csrc_ok(dst) &&
                                     !ranges_overlap(r_dst0, tensor_range(c_src));
                bool fc_dst_ok = !ranges_overlap(r_dst0, tensor_range(coef)) &&
                                 (!ov_x || seq_ip || use_bnc) &&
                                 (!ranges_overlap(r_dst0, tensor_range(st_in)) || ggml_is_contiguous(st_in)) &&
                                 (!st_out || !ranges_overlap(r_dst0, tensor_range(st_out)));
                if (fc_dst_ok && place_at_cat && !do_silu) {
                    for (size_t mid = static_cast<size_t>(cat_ui) + 1u; mid < ui && fc_dst_ok; ++mid) {
                        if (op_units[mid].mega_dead || static_cast<int>(mid) == cpy_ui) continue;
                        if (unit_ov_w(op_units[mid], r_dst0) || unit_ov_r(op_units[mid], r_dst0)) fc_dst_ok = false;
                    }
                }
                if (fc_dst_ok) {
                    use_seq_inplace = seq_ip;
                    bounce_ptr = use_bnc ? c_src->data : nullptr;
                } else {
                    fused_concat = false;
                    place_at_cat = false;
                    st_inplace = false;
                    st_in = nullptr; x_in = nullptr; st_out = nullptr;
                    if (c_src->nb[0] != 4u || (c_src->nb[1] & 3u) != 0u || (c_src->nb[2] & 3u) != 0u ||
                        (static_cast<uint64_t>(nr - 1u) * c_src->nb[1] + static_cast<uint64_t>(nt + 3u) * 4u) > 0x7fffffffULL) {
                        continue;
                    }
                    try_match_silu(false, false);
                }
            }
            if (!fused_concat && !do_silu) continue;
            const MemRange r_dst = tensor_range(dst);
            if (ranges_overlap(r_dst, tensor_range(coef))) continue;
            bool st_needs_scratch = st_inplace;
            if (fused_concat && (ranges_overlap(r_dst, tensor_range(st_in)) ||
                                 (bounce_ptr && ranges_overlap(tensor_range(c_src), tensor_range(st_in))))) {
                st_needs_scratch = true;
            }

            // Apply fusion (fuse_kind = 57) at cat_ui (Placement A) or ui (Placement B)
            OpUnit& tu = (fused_concat && place_at_cat) ? op_units[cat_ui] : cu;
            tu.node_idx = cu.node_idx;
            tu.fuse_kind = 57;
            tu.fuse_out = dst;
            tu.mc_x = fused_concat ? x_in : nullptr;
            tu.mc_state_in = fused_concat ? st_in : nullptr;
            tu.mc_state_out = fused_concat ? st_out : nullptr;
            tu.mc_so_nb1 = so_nb1;
            tu.mc_so_nb2 = so_nb2;
            tu.mc_flags = (do_silu ? 1u : 0u) | (fused_concat ? 2u : 0u) | (x_time_contig ? 4u : 0u) | (use_seq_inplace ? 8u : 0u);
            tu.mc_bounce_ptr = bounce_ptr;
            if (st_needs_scratch) tu.uses_scratch = true;
            if (fused_concat && place_at_cat) {
                cu.mega_dead = true; any_mc_elided = true;
            } else if (fused_concat && cat_ui >= 0) {
                op_units[cat_ui].mega_dead = true; any_mc_elided = true;
            }
            if (fused_concat && cpy_ui >= 0) { op_units[cpy_ui].mega_dead = true; any_mc_elided = true; }
            if (do_silu && silu_ui >= 0)     { op_units[silu_ui].mega_dead = true; any_mc_elided = true; }

            // Rebuild tu's read & write ranges for barrier/scheduler tracking
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            tu.r_min = UINTPTR_MAX; tu.r_max = 0;
            auto push_mc_r = [&](const ggml_tensor* t) {
                const MemRange mr = tensor_range(t);
                if (mr.lo < mr.hi) {
                    unit_reads.push_back(mr);
                    if (mr.lo < tu.r_min) tu.r_min = mr.lo;
                    if (mr.hi > tu.r_max) tu.r_max = mr.hi;
                }
            };
            push_mc_r(coef);
            if (fused_concat) { push_mc_r(st_in); push_mc_r(x_in); }
            else              { push_mc_r(c_src); }
            tu.read_off = new_ro;
            tu.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;

            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
            tu.w_min = UINTPTR_MAX; tu.w_max = 0;
            auto push_mc_w = [&](const ggml_tensor* t) {
                const MemRange mr = tensor_range(t);
                if (mr.lo < mr.hi) {
                    unit_writes.push_back(mr);
                    if (mr.lo < tu.w_min) tu.w_min = mr.lo;
                    if (mr.hi > tu.w_max) tu.w_max = mr.hi;
                }
            };
            push_mc_w(dst);
            if (bounce_ptr) push_mc_w(c_src);
            if (fused_concat && st_out) push_mc_w(st_out);
            tu.write_off = new_wo;
            tu.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
        }
        if (any_mc_elided) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5F: 100%-Generic Small-K F32 MUL_MAT + [ADD] + [Dual-Output Sharing b] -> k_mm_smallk_f32 (fuse_kind=58)
    static const bool no_smallk_fuse = (std::getenv("GGML_KFD_NO_SMALLK_FUSE") != nullptr);
    if (!no_fuse && !no_smallk_fuse && op_units.size() >= 2u) {
        auto is_smallk_mm = [](const ggml_tensor* mm) -> bool {
            if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] || mm->src[2] || mm->src[3]) return false;
            const ggml_tensor* a = mm->src[0];
            const ggml_tensor* b = mm->src[1];
            if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) return false;
            if (a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || mm->nb[0] != sizeof(float)) return false;
            if (a->ne[0] < 1 || a->ne[0] > 16 || a->ne[1] < 1 || a->ne[1] > 16 || b->ne[1] < 65536) return false;
            if (a->ne[2] <= 0 || a->ne[3] <= 0 || (b->ne[2] % a->ne[2]) != 0 || (b->ne[3] % a->ne[3]) != 0) return false;
            const uint64_t gy = static_cast<uint64_t>(b->ne[2]) * static_cast<uint64_t>(b->ne[3]);
            return gy > 0u && gy <= 0xffffffffULL;
        };
        auto unit_ov_r2 = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
            for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                const MemRange& rr = unit_reads[uu.read_off + ri_];
                if (rr.lo < target.hi && target.lo < rr.hi) return true;
            }
            return false;
        };
        auto unit_ov_w2 = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                const MemRange& wr = unit_writes[uu.write_off + wi_];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        bool any_sk_elided = false;
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& u1 = op_units[ui];
            if (u1.mega_dead || u1.fuse_kind != 0) continue;
            ggml_tensor* mm1 = cgraph->nodes[u1.node_idx];
            if (!is_smallk_mm(mm1)) continue;
            const ggml_tensor* a1 = mm1->src[0];
            const ggml_tensor* b1 = mm1->src[1];
            const MemRange r_a1 = tensor_range(a1);
            const MemRange r_b1 = tensor_range(b1);
            const MemRange r_mm1 = tensor_range(mm1);
            ggml_tensor* dst1 = mm1;
            const ggml_tensor* sk_add = nullptr;
            int add_ui = -1;
            // 1. Optional epilogue ADD(mm1, other)
            if (!(mm1->flags & GGML_TENSOR_FLAG_OUTPUT) && get_use_cnt(mm1) == 1u) {
                for (size_t aj = ui + 1u; aj < op_units.size() && aj <= ui + 16u; ++aj) {
                    const OpUnit& ua = op_units[aj];
                    if (ua.mega_dead) continue;
                    ggml_tensor* an = cgraph->nodes[ua.node_idx];
                    if (ua.fuse_kind == 0 && an && an->op == GGML_OP_ADD &&
                        an->src[0] && an->src[1] && (an->src[0] == mm1 || an->src[1] == mm1)) {
                        const ggml_tensor* other = (an->src[0] == mm1) ? an->src[1] : an->src[0];
                        if (other->type == GGML_TYPE_F32 && other->nb[0] == 4u &&
                            an->type == GGML_TYPE_F32 && an->nb[0] == 4u &&
                            ggml_are_same_shape(other, mm1) && ggml_are_same_shape(an, mm1)) {
                            const MemRange r_oth = tensor_range(other);
                            const MemRange r_an  = tensor_range(an);
                            const bool oth_inplace_ok = !ranges_overlap(r_an, r_oth) ||
                                (an->data == other->data && an->nb[1] == other->nb[1] &&
                                 an->nb[2] == other->nb[2] && an->nb[3] == other->nb[3]);
                            bool a_ok = oth_inplace_ok &&
                                        !ranges_overlap(r_an, r_a1) && !ranges_overlap(r_an, r_b1);
                            for (size_t mid = ui + 1u; mid < aj && a_ok; ++mid) {
                                if (op_units[mid].mega_dead) continue;
                                if (unit_ov_w2(op_units[mid], r_oth) || unit_ov_w2(op_units[mid], r_a1) ||
                                    unit_ov_w2(op_units[mid], r_b1) ||
                                    unit_ov_w2(op_units[mid], r_an) || unit_ov_r2(op_units[mid], r_an)) a_ok = false;
                            }
                            if (a_ok) {
                                dst1 = an;
                                sk_add = other;
                                add_ui = static_cast<int>(aj);
                            }
                        }
                        break;
                    }
                    if (unit_ov_w2(ua, r_mm1) || unit_ov_r2(ua, r_mm1)) break;
                }
            }
            // 2. Optional dual-output MUL_MAT(a2, b1) sharing exact same b1
            const ggml_tensor* sk_a2 = nullptr;
            ggml_tensor* sk_dst2 = nullptr;
            int u2_idx = -1;
            const MemRange r_dst1 = tensor_range(dst1);
            const MemRange r_add  = sk_add ? tensor_range(sk_add) : MemRange{0, 0};
            for (size_t j2 = ui + 1u; j2 < op_units.size() && j2 <= ui + 16u; ++j2) {
                if (static_cast<int>(j2) == add_ui) continue;
                const OpUnit& u2 = op_units[j2];
                if (u2.mega_dead) continue;
                ggml_tensor* mm2 = cgraph->nodes[u2.node_idx];
                if (u2.fuse_kind == 0 && is_smallk_mm(mm2) &&
                    mm2->src[1]->data == b1->data &&
                    ggml_are_same_shape(mm2->src[1], b1) &&
                    mm2->src[1]->nb[1] == b1->nb[1] && mm2->src[1]->nb[2] == b1->nb[2] && mm2->src[1]->nb[3] == b1->nb[3] &&
                    mm2->src[0]->ne[0] == a1->ne[0] &&
                    mm2->src[0]->ne[2] == a1->ne[2] && mm2->src[0]->ne[3] == a1->ne[3]) {
                    const ggml_tensor* a2 = mm2->src[0];
                    const MemRange r_a2   = tensor_range(a2);
                    const MemRange r_dst2 = tensor_range(mm2);
                    bool ok2 = !ranges_overlap(r_dst2, r_a1) && !ranges_overlap(r_dst2, r_b1) &&
                               !ranges_overlap(r_dst2, r_a2) && !ranges_overlap(r_dst2, r_dst1) &&
                               !ranges_overlap(r_dst1, r_a2) &&
                               (!sk_add || !ranges_overlap(r_dst2, r_add));
                    for (size_t mid = ui + 1u; mid < j2 && ok2; ++mid) {
                        if (op_units[mid].mega_dead || static_cast<int>(mid) == add_ui) continue;
                        if (unit_ov_w2(op_units[mid], r_a2) || unit_ov_w2(op_units[mid], r_b1) ||
                            unit_ov_w2(op_units[mid], r_dst2) || unit_ov_r2(op_units[mid], r_dst2)) ok2 = false;
                    }
                    if (ok2) {
                        sk_a2 = a2;
                        sk_dst2 = mm2;
                        u2_idx = static_cast<int>(j2);
                        break;
                    }
                }
                if (unit_ov_w2(u2, r_b1)) break;
            }
            if (!sk_add && !sk_dst2) continue;
            u1.fuse_kind = 58;
            u1.fuse_out = dst1;
            u1.sk_add = sk_add;
            u1.sk_a2 = sk_a2;
            u1.sk_dst2 = sk_dst2;
            if (add_ui >= 0) { op_units[add_ui].mega_dead = true; any_sk_elided = true; }
            if (u2_idx >= 0) { op_units[u2_idx].mega_dead = true; any_sk_elided = true; }
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            u1.r_min = UINTPTR_MAX; u1.r_max = 0;
            auto push_sk_r = [&](const ggml_tensor* t) {
                const MemRange mr = tensor_range(t);
                if (mr.lo < mr.hi) {
                    unit_reads.push_back(mr);
                    if (mr.lo < u1.r_min) u1.r_min = mr.lo;
                    if (mr.hi > u1.r_max) u1.r_max = mr.hi;
                }
            };
            push_sk_r(a1); push_sk_r(b1);
            if (sk_add) push_sk_r(sk_add);
            if (sk_a2)  push_sk_r(sk_a2);
            u1.read_off = new_ro;
            u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;

            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
            u1.w_min = UINTPTR_MAX; u1.w_max = 0;
            auto push_sk_w = [&](const ggml_tensor* t) {
                const MemRange mr = tensor_range(t);
                if (mr.lo < mr.hi) {
                    unit_writes.push_back(mr);
                    if (mr.lo < u1.w_min) u1.w_min = mr.lo;
                    if (mr.hi > u1.w_max) u1.w_max = mr.hi;
                }
            };
            push_sk_w(dst1);
            if (sk_dst2) push_sk_w(sk_dst2);
            u1.write_off = new_wo;
            u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
        }
        if (any_sk_elided) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5G: 100%-Generic MUL_MAT + MUL_MAT -> CONCAT(dim=0) Direct Strided Output Elision (prefill m >= 16)
    static const bool no_mm_concat_fuse = (std::getenv("GGML_KFD_NO_MM_CONCAT_FUSE") != nullptr);
    if (!no_fuse && !no_mm_concat_fuse && op_units.size() >= 3u) {
        auto unit_ov_r3 = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
            for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                const MemRange& rr = unit_reads[uu.read_off + ri_];
                if (rr.lo < target.hi && target.lo < rr.hi) return true;
            }
            return false;
        };
        auto unit_ov_w3 = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                const MemRange& wr = unit_writes[uu.write_off + wi_];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        bool any_cat_elided = false;
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& cu = op_units[ui];
            if (cu.mega_dead || cu.fuse_kind != 0) continue;
            const ggml_tensor* cat = cgraph->nodes[cu.node_idx];
            if (!cat || cat->op != GGML_OP_CONCAT || op_i32(cat, 0) != 0) continue;
            if (cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat)) continue;
            if (cat->ne[1] < 16 || cat->ne[2] != 1 || cat->ne[3] != 1) continue;
            if (!aligned16(cat->data) || (cat->nb[1] & 15u) != 0u) continue;
            // Defer to outermost CONCAT(dim=0) if this CONCAT is solely consumed by another CONCAT(dim=0)
            if (!(cat->flags & GGML_TENSOR_FLAG_OUTPUT) && get_use_cnt(cat) == 1u) {
                bool fed_to_cat = false;
                for (size_t sj = ui + 1u; sj < op_units.size() && sj <= ui + 8u; ++sj) {
                    if (op_units[sj].mega_dead || op_units[sj].fuse_kind != 0) continue;
                    const ggml_tensor* sn = cgraph->nodes[op_units[sj].node_idx];
                    if (sn && sn->op == GGML_OP_CONCAT && op_i32(sn, 0) == 0 &&
                        (sn->src[0] == cat || sn->src[1] == cat)) {
                        fed_to_cat = true;
                        break;
                    }
                }
                if (fed_to_cat) continue;
            }
            // Collect leaf MUL_MATs & intermediate CONCATs recursively (up to 8 leaves)
            struct CatLeaf { size_t ui; uint64_t col_off_b; };
            CatLeaf leaves[8];
            size_t mid_cats[8];
            int n_leaves = 0, n_mid_cats = 0;
            bool tree_ok = true;
            auto find_unit_before = [&](const ggml_tensor* target, size_t limit) -> int {
                for (int pj = static_cast<int>(limit) - 1; pj >= 0; --pj) {
                    if (op_units[pj].mega_dead) continue;
                    if (cgraph->nodes[op_units[pj].node_idx] == target && op_units[pj].fuse_kind == 0) return pj;
                }
                return -1;
            };
            auto collect_tree = [&](auto&& self, const ggml_tensor* t, size_t cur_ui, uint64_t off_b, bool is_root) -> void {
                if (!tree_ok || !t) { tree_ok = false; return; }
                if (t->op == GGML_OP_CONCAT && op_i32(t, 0) == 0 && t->src[0] && t->src[1] &&
                    t->type == GGML_TYPE_F32 && t->ne[1] == cat->ne[1] && t->ne[2] == 1 && t->ne[3] == 1) {
                    if (!is_root) {
                        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || t->view_src || get_use_cnt(t) != 1u) { tree_ok = false; return; }
                        if (n_mid_cats >= 8) { tree_ok = false; return; }
                        mid_cats[n_mid_cats++] = cur_ui;
                    }
                    const int u0 = find_unit_before(t->src[0], cur_ui);
                    const int u1 = find_unit_before(t->src[1], cur_ui);
                    if (u0 < 0 || u1 < 0) { tree_ok = false; return; }
                    self(self, t->src[0], static_cast<size_t>(u0), off_b, false);
                    self(self, t->src[1], static_cast<size_t>(u1), off_b + static_cast<uint64_t>(t->src[0]->ne[0]) * 4u, false);
                    return;
                }
                if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                    t->type == GGML_TYPE_F32 && t->nb[0] == 4u &&
                    t->ne[1] == cat->ne[1] && t->ne[2] == 1 && t->ne[3] == 1 &&
                    (t->ne[0] & 3) == 0 && (off_b & 15u) == 0u &&
                    !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && !t->view_src && get_use_cnt(t) == 1u &&
                    !op_units[cur_ui].mm_dst_ptr && n_leaves < 8) {
                    leaves[n_leaves++] = {cur_ui, off_b};
                    return;
                }
                tree_ok = false;
            };
            collect_tree(collect_tree, cat, ui, 0u, true);
            if (!tree_ok || n_leaves < 2) continue;

            // Verify alias & liveness safety across [min_ui .. ui]
            const MemRange r_cat = tensor_range(cat);
            size_t min_ui = ui;
            bool safe_ok = true;
            for (int li = 0; li < n_leaves && safe_ok; ++li) {
                if (leaves[li].ui < min_ui) min_ui = leaves[li].ui;
                const ggml_tensor* mm = cgraph->nodes[op_units[leaves[li].ui].node_idx];
                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                    if (mm->src[s_] && ranges_overlap(r_cat, tensor_range(mm->src[s_]))) { safe_ok = false; break; }
                }
            }
            if (!safe_ok) continue;
            auto is_in_tree = [&](size_t idx_c) -> bool {
                for (int li = 0; li < n_leaves; ++li) if (leaves[li].ui == idx_c) return true;
                for (int mi = 0; mi < n_mid_cats; ++mi) if (mid_cats[mi] == idx_c) return true;
                return false;
            };
            for (size_t mid = min_ui; mid < ui && safe_ok; ++mid) {
                if (op_units[mid].mega_dead || is_in_tree(mid)) continue;
                if (unit_ov_w3(op_units[mid], r_cat) || unit_ov_r3(op_units[mid], r_cat)) safe_ok = false;
            }
            if (!safe_ok) continue;

            // Redirect every leaf MUL_MAT directly into its strided slice of cat->data and elide all CONCATs!
            for (int li = 0; li < n_leaves; ++li) {
                OpUnit& lu = op_units[leaves[li].ui];
                lu.mm_dst_ptr = static_cast<uint8_t*>(cat->data) + leaves[li].col_off_b;
                lu.mm_dst_nb1 = cat->nb[1];
                const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                unit_writes.push_back(r_cat);
                lu.write_off = new_wo;
                lu.write_cnt = 1u;
                lu.w_min = r_cat.lo;
                lu.w_max = r_cat.hi;
            }
            for (int mi = 0; mi < n_mid_cats; ++mi) op_units[mid_cats[mi]].mega_dead = true;
            cu.mega_dead = true;
            any_cat_elided = true;
        }
        if (any_cat_elided) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.6B (Wave-12 #24 + Wave-14A + Cycle 2.5 MoE): Universal Producer-to-Packed-B Zero-Copy Planner (for prefill nt >= 24!)
    if (!no_fuse && is_prefill_graph) {
        static thread_local std::vector<int> unit_idx_by_node;
        unit_idx_by_node.assign(static_cast<size_t>(n_nodes_g), -1);
        for (size_t ui_ = 0; ui_ < op_units.size(); ++ui_) {
            const auto& uu_ = op_units[ui_];
            if (!uu_.mega_dead && uu_.node_idx >= 0 && uu_.node_idx < n_nodes_g) {
                unit_idx_by_node[uu_.node_idx] = static_cast<int>(ui_);
            }
        }
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& u = op_units[ui];
            ggml_tensor* prod_t = nullptr;
            bool allow_bf16 = false, allow_f16 = false;
            int64_t exp_ne0 = 0, exp_ne1 = 0;
            bool req_exact_nb1 = false;
            ggml_tensor* un = cgraph->nodes[u.node_idx];
            if ((u.fuse_kind == 22 || u.fuse_kind == 23) && u.fuse_out && u.fuse_out->ne[1] == 4 &&
                u.fuse_out->ne[0] <= 2048 && u.fuse_out->ne[2] >= 24 && ggml_is_contiguous(u.fuse_out)) {
                prod_t = u.fuse_out; allow_f16 = true;
                exp_ne0 = prod_t->ne[0] * 4; exp_ne1 = prod_t->ne[2];
            } else if (u.fuse_kind == 28 && u.fuse_out && u.fuse_out->ne[2] >= 24 &&
                       u.fuse_out->ne[3] == 1 && ggml_is_contiguous(u.fuse_out)) {
                prod_t = u.fuse_out; allow_bf16 = true;
                exp_ne0 = prod_t->ne[0] * prod_t->ne[1]; exp_ne1 = prod_t->ne[2];
            } else if (u.fuse_kind == 0 && un->op == GGML_OP_GLU &&
                       op_i32(un, 0) >= 0 && op_i32(un, 0) < GGML_GLU_OP_COUNT &&
                       un->src[0] && un->src[1] && un->src[0]->type == GGML_TYPE_F32 &&
                       un->ne[1] >= 24 && un->ne[2] == 1 && un->ne[3] == 1 && (un->ne[0] & 3) == 0 &&
                       ggml_is_contiguous(un->src[0]) && ggml_is_contiguous(un->src[1]) && ggml_is_contiguous(un) &&
                       aligned16(un->src[0]->data) && aligned16(un->src[1]->data) && aligned16(un->data)) {
                prod_t = un; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0]; exp_ne1 = prod_t->ne[1]; req_exact_nb1 = true;
            } else if (u.fuse_kind == 17 && un->src[0]->type == GGML_TYPE_BF16 &&
                       u.fuse_out && u.fuse_out->ne[1] >= 24 && (u.fuse_out->ne[0] & 63) == 0 &&
                       ggml_is_contiguous(u.fuse_out)) {
                prod_t = u.fuse_out; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0]; exp_ne1 = prod_t->ne[1]; req_exact_nb1 = true;
            } else if ((u.fuse_kind == 1 || u.fuse_kind == 50 || u.fuse_kind == 52 ||
                        (u.fuse_kind == 54 && u.fuse_umode >= 1)) &&
                       u.fuse_out && u.fuse_out->ne[1] >= 24 && u.fuse_out->ne[2] == 1 && u.fuse_out->ne[3] == 1 &&
                       (u.fuse_out->ne[0] & 3) == 0 && ggml_is_contiguous(u.fuse_out)) {
                prod_t = u.fuse_out; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0]; exp_ne1 = prod_t->ne[1]; req_exact_nb1 = true;
            }
            if (!prod_t || prod_t->type != GGML_TYPE_F32) continue;

            const MemRange pr = tensor_range(prod_t);
            const ggml_tensor* bf16_b = nullptr;
            const ggml_tensor* f16_b  = nullptr;
            uint32_t bf16_cnt = 0u, f16_cnt = 0u;
            bool has_non_pack_reader = (prod_t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
            int active_moe_end = -1;
            const ggml_tensor* active_moe_au = nullptr;
            const ggml_tensor* active_moe_ids = nullptr;
            for (int j = u.fuse_end_idx + 1; j < n_nodes_g; ++j) {
                const ggml_tensor* cj = cgraph->nodes[j];
                if (!cj || (cj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                if (cj->op == GGML_OP_NONE || cj->op == GGML_OP_VIEW ||
                    cj->op == GGML_OP_RESHAPE || cj->op == GGML_OP_PERMUTE || cj->op == GGML_OP_TRANSPOSE) {
                    if ((cj->flags & GGML_TENSOR_FLAG_OUTPUT) && ranges_overlap(tensor_range(cj), pr)) {
                        has_non_pack_reader = true;
                    }
                    continue;
                }
                bool reads_p = false;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (cj->src[s] && ranges_overlap(tensor_range(cj->src[s]), pr)) { reads_p = true; break; }
                }
                if (reads_p) {
                    const int j_ui = unit_idx_by_node[j];
                    const int j_fk = (j_ui >= 0) ? op_units[j_ui].fuse_kind : -1;
                    bool need_bf16 = false;
                    const bool is_wmma_b = (j_fk == 0 &&
                                            cj->op == GGML_OP_MUL_MAT && cj->src[1] &&
                                            cj->src[1]->data == prod_t->data &&
                                            ggml_is_contiguous(cj->src[1]) &&
                                            ggml_nbytes(cj->src[1]) == ggml_nbytes(prod_t) &&
                                            cj->src[1]->ne[0] == exp_ne0 && cj->src[1]->ne[1] == exp_ne1 &&
                                            cj->src[1]->ne[2] == 1 && cj->src[1]->ne[3] == 1 &&
                                            (!req_exact_nb1 || cj->src[1]->nb[1] == prod_t->nb[1]) &&
                                            (!cj->src[0] || !ranges_overlap(tensor_range(cj->src[0]), pr)) &&
                                            kfd_will_use_wmma_pack_b(cj, &need_bf16));
                    bool is_moe_pack_b = false;
                    bool is_moe_absorbed_up = false;
                    if (!is_wmma_b && allow_f16 && req_exact_nb1 && j_ui >= 0) {
                        const OpUnit& uj = op_units[j_ui];
                        const bool moe_glu_ok = (uj.fuse_kind == FK_MOE_GLU && uj.moe_use_wmma);
                        bool moe_f10_ok = false;
                        if (uj.fuse_kind == 10 && uj.sw_ag && cj->src[2] && kfd_moe_wmma_kquant(uj.sw_ag->type)) {
                            const uint32_t ne_10 = static_cast<uint32_t>(uj.sw_ag->ne[2]);
                            const uint32_t pt_10 = static_cast<uint32_t>(cj->src[2]->ne[0] * cj->src[2]->ne[1]);
                            if (ne_10 > 0u && ((pt_10 + ne_10 - 1u) / ne_10) > 64u) moe_f10_ok = true;
                        }
                        if ((moe_glu_ok || moe_f10_ok) && cj->src[1] && cj->src[2] && uj.sw_ag) {
                            const ggml_tensor* mb = cj->src[1];
                            const ggml_tensor* mids = cj->src[2];
                            const uint32_t mk = static_cast<uint32_t>(uj.sw_ag->ne[0]);
                            const uint32_t mm = static_cast<uint32_t>(mids->ne[1]);
                            const PackBLayout mlay = kfd_compute_pack_b_layout(mm, mk, 1u, 1u);
                            if (mb->type == GGML_TYPE_F32 && mb->nb[0] == 4u &&
                                mb->data == prod_t->data &&
                                mb->ne[0] == exp_ne0 && mb->ne[1] == 1 && mb->ne[2] == exp_ne1 && mb->ne[3] == 1 &&
                                mb->nb[2] == prod_t->nb[1] &&
                                mm == static_cast<uint32_t>(exp_ne1) && mk == static_cast<uint32_t>(exp_ne0) &&
                                ((reinterpret_cast<uintptr_t>(mb->data) | mb->nb[2]) & 15u) == 0u &&
                                mlay.pbytes <= (512ULL << 20) &&
                                !ranges_overlap(tensor_range(uj.sw_ag), pr) &&
                                (!uj.sw_au || !ranges_overlap(tensor_range(uj.sw_au), pr)) &&
                                !ranges_overlap(tensor_range(mids), pr) &&
                                (!uj.moe_bg || !ranges_overlap(tensor_range(uj.moe_bg), pr)) &&
                                (!uj.moe_bu || !ranges_overlap(tensor_range(uj.moe_bu), pr))) {
                                is_moe_pack_b = true;
                                active_moe_end = uj.fuse_end_idx;
                                active_moe_au  = uj.sw_au;
                                active_moe_ids = mids;
                            }
                        }
                    } else if (!is_wmma_b && j_ui == -1 && j <= active_moe_end &&
                               cj->op == GGML_OP_MUL_MAT_ID &&
                               cj->src[0] == active_moe_au && cj->src[2] == active_moe_ids &&
                               cj->src[1] && cj->src[1]->data == prod_t->data &&
                               cj->src[1]->ne[0] == exp_ne0 && cj->src[1]->ne[1] == 1 &&
                               cj->src[1]->ne[2] == exp_ne1 && cj->src[1]->nb[2] == prod_t->nb[1]) {
                        is_moe_absorbed_up = true;
                    }
                    if (is_wmma_b && ((need_bf16 && allow_bf16) || (!need_bf16 && allow_f16))) {
                        const ggml_tensor* bc = cj->src[1];
                        if (need_bf16) {
                            if (!bf16_b) bf16_b = bc;
                            else if (bf16_b->ne[0] != bc->ne[0] || bf16_b->ne[1] != bc->ne[1] || bf16_b->nb[1] != bc->nb[1]) {
                                has_non_pack_reader = true; continue;
                            }
                            ++bf16_cnt;
                        } else {
                            if (!f16_b) f16_b = bc;
                            else if (f16_b->ne[0] != bc->ne[0] || f16_b->ne[1] != bc->ne[1] || f16_b->nb[1] != bc->nb[1]) {
                                has_non_pack_reader = true; continue;
                            }
                            ++f16_cnt;
                        }
                    } else if (is_moe_pack_b) {
                        const ggml_tensor* bc = prod_t;
                        if (!f16_b) f16_b = bc;
                        else if (f16_b->ne[0] != bc->ne[0] || f16_b->ne[1] != bc->ne[1] || f16_b->nb[1] != bc->nb[1]) {
                            has_non_pack_reader = true; continue;
                        }
                        ++f16_cnt;
                    } else if (!is_moe_absorbed_up) {
                        has_non_pack_reader = true;
                    }
                }
                const MemRange cjr = tensor_range(cj);
                if (ranges_overlap(cjr, pr)) {
                    if (cjr.lo <= pr.lo && cjr.hi >= pr.hi) break;
                    has_non_pack_reader = true;
                }
                if (cj->op == GGML_OP_SET_ROWS && cj->src[2] && ranges_overlap(tensor_range(cj->src[2]), pr)) {
                    has_non_pack_reader = true;
                    break;
                }
                if (cj->op == GGML_OP_OPT_STEP_ADAMW || cj->op == GGML_OP_OPT_STEP_SGD) {
                    has_non_pack_reader = true;
                    break;
                }
            }
            if (bf16_cnt > 0u || f16_cnt > 0u) {
                u.pack_bf16_b    = bf16_b;
                u.pack_f16_b     = f16_b;
                u.pack_bf16_uses = bf16_cnt;
                u.pack_f16_uses  = f16_cnt;
                u.pack_elide_f32 = !has_non_pack_reader;
            }
        }
        // Sorted-Order Direct F16 Bridge: FK_MOE_GLU(WMMA) -> FK_MOE_DOWN(WMMA) / MXFP4 f29(BN=64)
        // Eliminates F32 scatter in GLU + 16-23x random F32 gather & F32->F16 conversion in Down+WSum!
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& ug = op_units[ui];
            if (ug.mega_dead || ug.fuse_kind != FK_MOE_GLU || !ug.moe_use_wmma || !ug.fuse_out) continue;
            const ggml_tensor* glu_out = ug.fuse_out;
            const ggml_tensor* gnode = cgraph->nodes[ug.node_idx];
            const ggml_tensor* g_ids = gnode ? gnode->src[2] : nullptr;
            if (!g_ids || !ug.sw_ag) continue;
            const uint32_t g_nt = static_cast<uint32_t>(g_ids->ne[1]);
            const uint32_t g_ns = static_cast<uint32_t>(g_ids->ne[0]);
            const uint32_t g_ne = static_cast<uint32_t>(ug.sw_ag->ne[2]);
            const uint32_t g_n  = static_cast<uint32_t>(glu_out->ne[0]);
            if (g_nt < 8u || glu_out->type != GGML_TYPE_F32 || glu_out->nb[0] != 4u ||
                (g_n & 31u) != 0u || !aligned16(glu_out->data) ||
                (glu_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                glu_out->view_src != nullptr || get_use_cnt(glu_out) != 1u) continue;
            const MemRange gr = tensor_range(glu_out);
            for (size_t uj_i = ui + 1u; uj_i < op_units.size(); ++uj_i) {
                OpUnit& ud = op_units[uj_i];
                if (ud.mega_dead) continue;
                const ggml_tensor* dnode = cgraph->nodes[ud.node_idx];
                if (!dnode) continue;
                const bool is_dn45 = (ud.fuse_kind == FK_MOE_DOWN && ud.moe_use_wmma && ud.fuse_out != nullptr);
                const bool is_dn29_mx4 = (ud.fuse_kind == 29 && ud.fuse_out != nullptr &&
                                          dnode->src[0] && dnode->src[0]->type == GGML_TYPE_MXFP4);
                if ((is_dn45 || is_dn29_mx4) && dnode->src[1] == glu_out &&
                    dnode->src[2] == g_ids && dnode->src[0] &&
                    static_cast<uint32_t>(dnode->src[0]->ne[0]) == g_n &&
                    static_cast<uint32_t>(dnode->src[0]->ne[2]) == g_ne) {
                    const ggml_tensor* d_as = dnode->src[0];
                    const ggml_tensor* d_probs = ud.extra_srcs[0];
                    const ggml_tensor* d_out = ud.fuse_out;
                    if (is_dn29_mx4) {
                        const uint32_t P_t = g_ns * g_nt;
                        const uint32_t avg_t = (P_t + g_ne - 1u) / g_ne;
                        const ggml_tensor* bias29 = (ud.extra_cnt >= 2u) ? ud.extra_srcs[1] : nullptr;
                        if (kfd_w13c_tile_bn(avg_t, static_cast<uint32_t>(d_as->ne[1])) != 64u ||
                            (bias29 && bias29->nb[0] != 4u)) break;
                    }
                    if (!d_probs || !d_out) break;
                    const MemRange dor = tensor_range(d_out);
                    if (ranges_overlap(gr, dor) || ranges_overlap(gr, tensor_range(d_as)) ||
                        ranges_overlap(gr, tensor_range(g_ids)) || ranges_overlap(gr, tensor_range(d_probs)) ||
                        ranges_overlap(tensor_range(d_probs), dor) || ranges_overlap(tensor_range(g_ids), dor)) break;
                    ug.moe_f16_bridge = true;
                    ud.moe_f16_bridge = true;
                    break;
                }
                if (ud.uses_moe_buf || ud.fuse_kind == FK_MOE_GLU || ud.fuse_kind == FK_MOE_DOWN ||
                    ud.fuse_kind == 29 || ud.fuse_kind == 10 || dnode->op == GGML_OP_MUL_MAT_ID) break;
                if (ud.w_min < gr.hi && gr.lo < ud.w_max) break;
                if (ud.r_min < gr.hi && gr.lo < ud.r_max) break;
            }
        }
        // Sorted-Order Direct F16 Bridge for Non-Gated MoE: MUL_MAT_ID(up) -> act (ReLU²/SiLU/GELU/ReLU) -> FK_MOE_DOWN(WMMA)
        // Fuses activation into up_proj epilogue (flags & 64u + act_op), elides standalone activation kernel, and passes sorted F16 to down_proj!
        static const bool no_moe_up_fuse = (std::getenv("GGML_KFD_NO_MOE_UP_FUSE") != nullptr);
        if (!no_moe_up_fuse) {
            bool any_act_elided = false;
            for (size_t ui = 0; ui < op_units.size(); ++ui) {
                OpUnit& uu = op_units[ui];
                if (uu.mega_dead || uu.fuse_kind != 0 || uu.moe_f16_bridge) continue;
                ggml_tensor* unode = cgraph->nodes[uu.node_idx];
                if (!unode || unode->op != GGML_OP_MUL_MAT_ID ||
                    !unode->src[0] || !unode->src[1] || !unode->src[2] || unode->src[3]) continue;
                const ggml_tensor* u_as = unode->src[0];
                const ggml_tensor* u_b  = unode->src[1];
                const ggml_tensor* u_ids = unode->src[2];
                const uint32_t u_k  = static_cast<uint32_t>(u_as->ne[0]);
                const uint32_t u_n  = static_cast<uint32_t>(unode->ne[0]);
                const uint32_t u_ne = static_cast<uint32_t>(u_as->ne[2]);
                const uint32_t u_ns = static_cast<uint32_t>(u_ids->ne[0]);
                const uint32_t u_nt = static_cast<uint32_t>(u_ids->ne[1]);
                if (!moe_std_m1_ok(u_as->type, u_k) || u_nt < 8u || u_nt >= 65536u || u_ns >= 65536u ||
                    u_ne == 0u || u_ne > 512u || u_n < 16u || (u_n & 31u) != 0u || u_k < 32u ||
                    u_b->type != GGML_TYPE_F32 || u_b->nb[0] != 4u ||
                    unode->type != GGML_TYPE_F32 || unode->nb[0] != 4u ||
                    (unode->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    unode->view_src != nullptr || get_use_cnt(unode) != 1u) continue;
                const MemRange ur = tensor_range(unode);
                // 1. Find activation unit consuming unode
                size_t ui_a = op_units.size();
                uint32_t act_op = 0u;
                ggml_tensor* act_out = nullptr;
                for (size_t ja = ui + 1u; ja < op_units.size(); ++ja) {
                    const OpUnit& ua = op_units[ja];
                    if (ua.mega_dead) continue;
                    ggml_tensor* anode = cgraph->nodes[ua.node_idx];
                    if (!anode) continue;
                    if (ua.fuse_kind == 51 && anode->src[0] == unode && ua.fuse_out) {
                        if (ua.f41_n == 2u && ua.f41_ops == 0x0305ULL) {
                            ui_a = ja; act_op = 1u; act_out = ua.fuse_out; break;
                        }
                        if (ua.f41_n == 5u &&
                            ((ua.f41_ops == 0x0305010801ULL &&
                              ua.f41_p0[0] == 0.0625f && ua.f41_p1[0] == 0.0f &&
                              ua.f41_p0[2] == 16.0f && ua.f41_p1[2] == 0.0f) ||
                             (ua.f41_ops == 0x0301080105ULL &&
                              ua.f41_p0[1] == 0.0625f && ua.f41_p1[1] == 0.0f &&
                              ua.f41_p0[3] == 16.0f && ua.f41_p1[3] == 0.0f))) {
                            ui_a = ja; act_op = 5u; act_out = ua.fuse_out; break;
                        }
                    }
                    if (ua.fuse_kind == 0 && anode->op == GGML_OP_UNARY && anode->src[0] == unode) {
                        const int uop = op_i32(anode, 0);
                        if (uop == GGML_UNARY_OP_SILU)      { ui_a = ja; act_op = 2u; act_out = anode; break; }
                        else if (uop == GGML_UNARY_OP_GELU) { ui_a = ja; act_op = 3u; act_out = anode; break; }
                        else if (uop == GGML_UNARY_OP_RELU) { ui_a = ja; act_op = 4u; act_out = anode; break; }
                    }
                    if (ua.uses_moe_buf || ua.fuse_kind == FK_MOE_GLU || ua.fuse_kind == FK_MOE_DOWN ||
                        ua.fuse_kind == 29 || ua.fuse_kind == 10 || anode->op == GGML_OP_MUL_MAT_ID) break;
                    if (ua.w_min < ur.hi && ur.lo < ua.w_max) break;
                    if (ua.r_min < ur.hi && ur.lo < ua.r_max) break;
                }
                if (ui_a >= op_units.size() || !act_out || act_op == 0u) continue;
                if (act_out->type != GGML_TYPE_F32 || act_out->nb[0] != 4u ||
                    !ggml_is_contiguous(act_out) || !aligned16(act_out->data) ||
                    (act_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    act_out->view_src != nullptr || get_use_cnt(act_out) != 1u ||
                    ggml_nelements(act_out) != ggml_nelements(unode)) continue;
                const MemRange ar = tensor_range(act_out);
                // Ensure act_out doesn't alias up_proj's inputs or any unit between ui and ui_a
                if (ranges_overlap(ar, tensor_range(u_as)) ||
                    ranges_overlap(ar, tensor_range(u_b)) ||
                    ranges_overlap(ar, tensor_range(u_ids))) continue;
                bool mid_a_bad = false;
                for (size_t m_ = ui + 1u; m_ < ui_a; ++m_) {
                    const OpUnit& um = op_units[m_];
                    if (um.mega_dead) continue;
                    if ((um.w_min < ar.hi && ar.lo < um.w_max) || (um.r_min < ar.hi && ar.lo < um.r_max)) {
                        mid_a_bad = true; break;
                    }
                }
                if (mid_a_bad) continue;
                // 2. Find FK_MOE_DOWN consuming act_out with same ids
                for (size_t jd = ui_a + 1u; jd < op_units.size(); ++jd) {
                    OpUnit& ud = op_units[jd];
                    if (ud.mega_dead) continue;
                    const ggml_tensor* dnode = cgraph->nodes[ud.node_idx];
                    if (!dnode) continue;
                    if (ud.fuse_kind == FK_MOE_DOWN && ud.moe_use_wmma && ud.fuse_out &&
                        dnode->src[1] == act_out && dnode->src[2] == u_ids && dnode->src[0] &&
                        static_cast<uint32_t>(dnode->src[0]->ne[0]) == u_n &&
                        static_cast<uint32_t>(dnode->src[0]->ne[2]) == u_ne) {
                        const ggml_tensor* d_as = dnode->src[0];
                        const ggml_tensor* d_probs = ud.extra_srcs[0];
                        const ggml_tensor* d_out = ud.fuse_out;
                        if (!d_probs || !d_out) break;
                        const MemRange dor = tensor_range(d_out);
                        if (ranges_overlap(ar, dor) || ranges_overlap(ar, tensor_range(d_as)) ||
                            ranges_overlap(ar, tensor_range(d_probs)) ||
                            ranges_overlap(tensor_range(d_probs), dor) ||
                            ranges_overlap(tensor_range(u_ids), dor)) break;
                        // Fuse: up_proj writes act_op(up) as sorted F16 into act_out; elide ua; down_proj reads sorted F16!
                        uu.moe_up_act_op = act_op;
                        uu.moe_up_out = act_out;
                        uu.moe_f16_bridge = true;
                        ud.moe_f16_bridge = true;
                        op_units[ui_a].mega_dead = true;
                        any_act_elided = true;
                        // Redirect uu's write range from unode -> act_out for barrier/scheduler tracking
                        const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                        unit_writes.push_back(ar);
                        uu.write_off = new_wo;
                        uu.write_cnt = 1u;
                        uu.w_min = ar.lo;
                        uu.w_max = ar.hi;
                        break;
                    }
                    if (ud.uses_moe_buf || ud.fuse_kind == FK_MOE_GLU || ud.fuse_kind == FK_MOE_DOWN ||
                        ud.fuse_kind == 29 || ud.fuse_kind == 10 || dnode->op == GGML_OP_MUL_MAT_ID) break;
                    if (ud.w_min < ar.hi && ar.lo < ud.w_max) break;
                    if (ud.r_min < ar.hi && ar.lo < ud.r_max) break;
                }
            }
            if (any_act_elided) {
                op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                              [](const OpUnit& u_) { return u_.mega_dead; }),
                               op_units.end());
            }
        }
    }

    // Phase 2: Universal Dependency-Preserving Wave-Level Local List Scheduler (DAG Barrier Coalescing!)
    const size_t n_units = op_units.size();
    static thread_local std::vector<uint32_t> sched_order;
    sched_order.clear();
    sched_order.reserve(n_units);
    if (no_sched || strict_barrier || n_units < 2u) {
        for (uint32_t u = 0u; u < n_units; ++u) sched_order.push_back(u);
    } else {
        constexpr uint32_t kWin = 64u;
        static thread_local std::vector<uint32_t> in_deg;
        static thread_local std::vector<uint32_t> min_wave;
        static thread_local std::vector<uint32_t> raw_wave;
        static thread_local std::vector<uint8_t>  scheduled;
        static thread_local std::vector<uint32_t> adj_off;
        static thread_local std::vector<uint32_t> adj_dst;
        static thread_local std::vector<uint8_t>  adj_raw;
        in_deg.assign(n_units, 0u);
        min_wave.assign(n_units, 0u);
        raw_wave.assign(n_units, 0u);
        scheduled.assign(n_units, 0u);
        adj_off.resize(n_units + 1u);
        adj_dst.clear();
        adj_raw.clear();
        if (adj_dst.capacity() < n_units * 8u) adj_dst.reserve(n_units * 8u);
        if (adj_raw.capacity() < n_units * 8u) adj_raw.reserve(n_units * 8u);

        auto slices_overlap = [&](uint32_t a_off, uint32_t a_cnt, uintptr_t a_min, uintptr_t a_max,
                                  const std::vector<MemRange>& a_vec,
                                  uint32_t b_off, uint32_t b_cnt, uintptr_t b_min, uintptr_t b_max,
                                  const std::vector<MemRange>& b_vec) -> bool {
            if (a_cnt == 0u || b_cnt == 0u || a_min >= b_max || b_min >= a_max) return false;
            for (uint32_t ai = 0u; ai < a_cnt; ++ai) {
                const MemRange& ra = a_vec[a_off + ai];
                for (uint32_t bi = 0u; bi < b_cnt; ++bi) {
                    const MemRange& rb = b_vec[b_off + bi];
                    if (ra.lo < rb.hi && rb.lo < ra.hi) return true;
                }
            }
            return false;
        };

        for (uint32_t u = 0u; u < n_units; ++u) {
            adj_off[u] = static_cast<uint32_t>(adj_dst.size());
            const OpUnit& uu = op_units[u];
            const uint32_t v_end = std::min<uint32_t>(static_cast<uint32_t>(n_units), u + kWin);
            for (uint32_t v = u + 1u; v < v_end; ++v) {
                const OpUnit& vv = op_units[v];
                bool is_raw = uu.is_anchor || vv.is_anchor ||
                              (uu.uses_scratch && vv.uses_scratch) || (uu.uses_moe_buf && vv.uses_moe_buf) ||
                              slices_overlap(uu.write_off, uu.write_cnt, uu.w_min, uu.w_max, unit_writes,
                                             vv.read_off,  vv.read_cnt,  vv.r_min, vv.r_max, unit_reads);
                bool dep = is_raw;
                if (!dep) {
                    dep = slices_overlap(uu.read_off,  uu.read_cnt,  uu.r_min, uu.r_max, unit_reads,
                                         vv.write_off, vv.write_cnt, vv.w_min, vv.w_max, unit_writes) ||
                          slices_overlap(uu.write_off, uu.write_cnt, uu.w_min, uu.w_max, unit_writes,
                                         vv.write_off, vv.write_cnt, vv.w_min, vv.w_max, unit_writes);
                }
                if (dep) {
                    adj_dst.push_back(v);
                    adj_raw.push_back(is_raw ? 1u : 0u);
                    ++in_deg[v];
                }
            }
        }
        adj_off[n_units] = static_cast<uint32_t>(adj_dst.size());

        static thread_local std::vector<uint32_t> wave_buf;
        static thread_local std::vector<uint32_t> wave_scr;
        uint32_t min_unsched = 0u;
        uint32_t cur_wave = 0u;
        while (sched_order.size() < n_units) {
            wave_buf.clear();
            wave_scr.clear();
            while (min_unsched < n_units && scheduled[min_unsched]) ++min_unsched;
            const uint32_t hi = std::min<uint32_t>(static_cast<uint32_t>(n_units), min_unsched + kWin);
            for (uint32_t v = min_unsched; v < hi; ++v) {
                if (!scheduled[v] && in_deg[v] == 0u && min_wave[v] <= cur_wave) {
                    scheduled[v] = 1u;
                    if (op_units[v].uses_scratch) wave_scr.push_back(v);
                    else wave_buf.push_back(v);
                }
            }
            if (wave_buf.empty() && wave_scr.empty()) {
                // Fallback safety (should never happen for a DAG)
                while (min_unsched < n_units && scheduled[min_unsched]) ++min_unsched;
                if (min_unsched < n_units) {
                    scheduled[min_unsched] = 1u;
                    wave_buf.push_back(min_unsched);
                }
            }
            auto emit_wave_u = [&](uint32_t u) {
                sched_order.push_back(u);
                const uint32_t e0 = adj_off[u], e1 = adj_off[u + 1u];
                for (uint32_t e = e0; e < e1; ++e) {
                    const uint32_t v = adj_dst[e];
                    if (in_deg[v] > 0u) --in_deg[v];
                    if (min_wave[v] < cur_wave + 1u) min_wave[v] = cur_wave + 1u;
                    if (adj_raw[e] && raw_wave[v] < cur_wave + 1u) raw_wave[v] = cur_wave + 1u;
                }
            };
            // Prioritize WMMA MoE / uses_moe_buf units first within each RAW/non-RAW bucket so
            // k_moe_group + its internal barrier() run before Shared-Expert ops in the same wave,
            // allowing k_moe_wmma_64_glu to overlap barrier-free with Shared-Expert.
            if (wave_buf.size() > 1u) {
                std::stable_partition(wave_buf.begin(), wave_buf.end(), [&](uint32_t u) {
                    const OpUnit& uu = op_units[u];
                    return uu.uses_moe_buf || uu.fuse_kind == FK_MOE_GLU || uu.fuse_kind == FK_MOE_DOWN ||
                           uu.fuse_kind == 9 || uu.fuse_kind == 15 || uu.fuse_kind == 34;
                });
            }
            // Emit RAW-triggered ops FIRST in the wave so 1 full barrier() clears both dirty_writes & dirty_reads
            // instead of emitting barrier_flush_only() followed immediately by barrier()!
            for (uint32_t u : wave_buf) if (raw_wave[u] == cur_wave) emit_wave_u(u);
            for (uint32_t u : wave_buf) if (raw_wave[u] != cur_wave) emit_wave_u(u);
            for (uint32_t u : wave_scr) emit_wave_u(u);
            ++cur_wave;
        }
    }

    // Phase 3: Hazard-tracked PM4 dispatch over scheduled OpUnit order
    struct PackPinGuard {
        KfdRegistry* r;
        explicit PackPinGuard(KfdRegistry* reg) : r(reg) { if (r) r->clear_pack_pins(); }
        ~PackPinGuard() { if (r) r->clear_pack_pins(); }
    } pack_pin_guard(ctx->registry);
    static thread_local std::vector<MemRange> dirty_writes;
    static thread_local std::vector<MemRange> dirty_reads;
    dirty_writes.clear();
    dirty_reads.clear();
    if (dirty_writes.capacity() < 32) dirty_writes.reserve(32);
    if (dirty_reads.capacity() < 64) dirty_reads.reserve(64);
    uintptr_t dw_min = UINTPTR_MAX, dw_max = 0;
    uintptr_t dr_min = UINTPTR_MAX, dr_max = 0;
    bool scratch_dirty = false;
    auto copy_moe_m1_alias = [&](const ggml_tensor* dst_t, const ggml_tensor* b_t,
                                 const ggml_tensor* ids_t, const ggml_tensor* probs_t,
                                 uint32_t ns_a, const void*& b_p, uint64_t& b_s1,
                                 const void*& ids_p, uint64_t& ids_s0, const void*& probs_p,
                                 bool& used_mb) -> bool {
        used_mb = false;
        const MemRange rdst = tensor_range(dst_t);
        const bool b_al   = b_t && ranges_overlap(rdst, tensor_range(b_t));
        const bool ids_al = ids_t && ranges_overlap(rdst, tensor_range(ids_t));
        const bool pr_al  = probs_t && ranges_overlap(rdst, tensor_range(probs_t));
        if (!b_al && !ids_al && !pr_al) return true;
        if ((ids_al || pr_al) && ns_a > 16u) return false;
        uint32_t b_elems = 0u;
        size_t need_bytes = 256u;
        if (b_al) {
            const int64_t b_ne = ggml_nelements(b_t);
            if (b_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(b_t) ||
                b_t->ne[2] != 1 || b_t->ne[3] != 1 || b_ne <= 0 || b_ne > 65536) return false;
            b_elems = static_cast<uint32_t>(b_ne);
            need_bytes += static_cast<size_t>(b_elems) * 4u;
        }
        void* mb_base = ctx->registry->ensure_moe_buf(need_bytes);
        if (!mb_base) return false;
        if (ctx->registry->moe_buf_in_use) {
            if (!runtime.barrier()) return false;
            ctx->registry->clear_in_use();
            dirty_writes.clear(); dirty_reads.clear();
            dw_min = UINTPTR_MAX; dw_max = 0; dr_min = UINTPTR_MAX; dr_max = 0;
            scratch_dirty = false;
        }
        ctx->registry->moe_cache.valid = false;
        ctx->registry->w9a_moe_cache.valid = false;
        uint8_t* slot_p = static_cast<uint8_t*>(mb_base);
        if (ids_al) {
            if (!launch_copy(runtime, ids_t->data, slot_p, ns_a)) return false;
            ids_p = slot_p;
            ids_s0 = 4u;
        }
        if (pr_al) {
            if (!launch_copy(runtime, probs_t->data, slot_p + 128u, ns_a)) return false;
            probs_p = slot_p + 128u;
        }
        if (b_al) {
            uint8_t* b_dst = slot_p + 256u;
            if (!launch_copy(runtime, b_t->data, b_dst, b_elems)) return false;
            b_p = b_dst;
            b_s1 = static_cast<uint64_t>(b_t->ne[0]) * 4u;
        }
        if (!runtime.barrier()) return false;
        ctx->registry->clear_in_use();
        dirty_writes.clear(); dirty_reads.clear();
        dw_min = UINTPTR_MAX; dw_max = 0; dr_min = UINTPTR_MAX; dr_max = 0;
        scratch_dirty = false;
        used_mb = true;
        return true;
    };
    auto push_dw = [&](const MemRange& r) {
        if (r.lo < r.hi) {
            dirty_writes.push_back(r);
            if (r.lo < dw_min) dw_min = r.lo;
            if (r.hi > dw_max) dw_max = r.hi;
        }
    };
    auto push_dr = [&](const MemRange& r) {
        if (r.lo < r.hi) {
            dirty_reads.push_back(r);
            if (r.lo < dr_min) dr_min = r.lo;
            if (r.hi > dr_max) dr_max = r.hi;
        }
    };
    auto overlaps_dw = [&](const MemRange& r) -> bool {
        if (r.lo >= r.hi || r.lo >= dw_max || dw_min >= r.hi) return false;
        for (const auto& w : dirty_writes) {
            if (r.lo < w.hi && w.lo < r.hi) return true;
        }
        return false;
    };
    auto overlaps_dr = [&](const MemRange& r) -> bool {
        if (r.lo >= r.hi || r.lo >= dr_max || dr_min >= r.hi) return false;
        for (const auto& rd : dirty_reads) {
            if (r.lo < rd.hi && rd.lo < r.hi) return true;
        }
        return false;
    };
    uint32_t real_launches = 0u;
    static thread_local std::vector<PatchableUnit> cap_units;
    static thread_local std::vector<MemRange> cap_reads;
    static thread_local std::vector<MemRange> cap_writes;
    static thread_local std::vector<int32_t> cap_node_to_unit;
    uint32_t cur_inv_epoch = 0u;
    if (do_capture) {
        cap_units.clear();
        cap_units.reserve(sched_order.size());
        cap_reads.clear();
        cap_writes.clear();
        cap_node_to_unit.assign(static_cast<size_t>(n_nodes_g), -1);
    }

    for (size_t ui = 0; ui < sched_order.size(); ++ui) {
        const OpUnit& unit = op_units[sched_order[ui]];
        int i = unit.node_idx;
        ggml_tensor* node = cgraph->nodes[i];
        const int fuse_kind = unit.fuse_kind;
        ggml_tensor* fuse_out = unit.fuse_out;
        ggml_tensor* fuse_out2 = unit.fuse_out2;
        ggml_tensor* fuse_out3 = unit.fuse_out3;
        const ggml_tensor* const* extra_srcs = unit.extra_srcs;
        const uint32_t extra_cnt = unit.extra_cnt;
        const int fuse_umode = unit.fuse_umode;
        const ggml_tensor* sw_ag = unit.sw_ag;
        const ggml_tensor* sw_au = unit.sw_au;
        const ggml_tensor* f24_rope = unit.f24_rope;
        const ggml_tensor* f24_set_rows = unit.f24_set_rows;
        const uint32_t f27_beta_first = unit.f27_beta_first;
        const float fuse_f0 = unit.fuse_f0, fuse_f1 = unit.fuse_f1;
        const float fuse_f2 = unit.fuse_f2, fuse_f3 = unit.fuse_f3;
        const int gdn_l2_idx = unit.gdn_l2_idx;
        const bool uses_scratch = unit.uses_scratch;
        const MemRange* op_reads = unit_reads.data() + unit.read_off;
        const uint32_t n_op_reads = unit.read_cnt;
        const MemRange* op_writes = unit_writes.data() + unit.write_off;
        const uint32_t n_op_writes = unit.write_cnt;
        if (__builtin_expect(kfd_trace, 0)) {
            std::fprintf(stderr, "[kfd] node %d op=%s f=%d data=%p src0=%p src1=%p\n", i,
                         ggml_op_name(node->op), fuse_kind, node->data,
                         node->src[0] ? node->src[0]->data : nullptr,
                         node->src[1] ? node->src[1]->data : nullptr);
        }

        // Split RAW (requires cache invalidate) vs WAR/WAW-only (requires wave flush only, preserves GL1/GLV/GLK)
        bool need_inv_barrier = strict_barrier && (!dirty_writes.empty() || !dirty_reads.empty());
        bool need_flush_barrier = false;
        if (!need_inv_barrier && (!dirty_writes.empty() || !dirty_reads.empty())) {
            const bool uses_scratch_eff = uses_scratch;
            if (uses_scratch_eff && scratch_dirty) {
                need_flush_barrier = true;
            }
            for (uint32_t r_ = 0; !need_inv_barrier && r_ < n_op_reads; ++r_) {
                if (overlaps_dw(op_reads[r_])) { need_inv_barrier = true; break; }
            }
            if (!need_inv_barrier && !need_flush_barrier) {
                for (uint32_t w_ = 0; !need_flush_barrier && w_ < n_op_writes; ++w_) {
                    if (overlaps_dr(op_writes[w_]) || overlaps_dw(op_writes[w_])) {
                        need_flush_barrier = true; break;
                    }
                }
            }
        }

        // Pre-zero fuse_out BEFORE Phase 3 RAW/flush barrier for WMMA MoE Down+WSum so fill overlaps with prior wave!
        bool moe_pre_zeroed = false;
        if ((need_inv_barrier || need_flush_barrier) && fuse_out && fuse_out->type == GGML_TYPE_F32 &&
            ((fuse_kind == FK_MOE_DOWN && unit.moe_use_wmma) || fuse_kind == 29) &&
            ggml_is_contiguous(fuse_out)) {
            const uint64_t ne_pz = static_cast<uint64_t>(fuse_out->ne[0]) * static_cast<uint64_t>(fuse_out->ne[1]);
            const MemRange fr = tensor_range(fuse_out);
            if (ne_pz > 0 && ne_pz <= 0xffffffffULL && fr.lo < fr.hi &&
                !overlaps_dw(fr) && !overlaps_dr(fr)) {
                bool ov_in = false;
                for (uint32_t r_ = 0; r_ < n_op_reads; ++r_) {
                    if (ranges_overlap(fr, op_reads[r_])) { ov_in = true; break; }
                }
                if (!ov_in && launch_fill_f32(runtime, fuse_out->data, 0.0f, static_cast<uint32_t>(ne_pz))) {
                    moe_pre_zeroed = true;
                }
            }
        }

        if (need_inv_barrier) {
            ++stat_barriers;
            if (!runtime.barrier()) {
                if (do_capture) runtime.abort_capture();
            std::fprintf(stderr, "ggml-kfd: barrier failed: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            ++cur_inv_epoch;
            dirty_writes.clear();
            dirty_reads.clear();
            dw_min = UINTPTR_MAX; dw_max = 0;
            dr_min = UINTPTR_MAX; dr_max = 0;
            scratch_dirty = false;
            ctx->registry->clear_in_use();
        } else if (need_flush_barrier) {
            ++stat_flush_barriers;
            if (!runtime.barrier_flush_only()) {
                if (do_capture) runtime.abort_capture();
            std::fprintf(stderr, "ggml-kfd: barrier_flush_only failed: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            dirty_reads.clear();
            dr_min = UINTPTR_MAX; dr_max = 0;
            scratch_dirty = false;
            ctx->registry->clear_in_use();
        }

        const uint32_t cap_ev_begin = do_capture ? static_cast<uint32_t>(runtime.capture_event_count()) : 0u;
        const uint32_t cap_ep_start = cur_inv_epoch;
        const uint64_t b_before = runtime.barrier_count();
        int prepacked_slots[2] = {-1, -1};
        bool fused_ok = false;
        bool f34_populated_tasks = false;
        void* f34_tasks_buf = nullptr;
        if (fuse_kind == 1) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (ne2_ == 1u && ne3_ == 1u &&
                    ((unit.pack_bf16_b != nullptr) != (unit.pack_f16_b != nullptr))) {
                    const bool is_bf = (unit.pack_bf16_b != nullptr);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          unit.pack_elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        prepacked_slots[0] = sp;
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = w->data;
                        o.d[0] = unit.pack_elide_f32 ? nullptr : fuse_out->data; o.d[1] = p_pad;
                        o.op = 10u;
                        o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = lay_p.k_pad; o.u[3] = is_bf ? 2u : 1u;
                        o.f[0] = op_f32(node, 0); o.f[1] = 1.0f / static_cast<float>(ne0_);
                        o.s[0] = x->nb[1]; o.s[1] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                        o.s[2] = fuse_out->nb[1]; o.s[3] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, ne1_, 1, 1, 256u, o);
                    }
                }
                if (!fused_ok) {
                const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                const bool use_nt = use256 && ((rows * ne0_ * 4ULL) >= (24ULL << 20));
                RmsNormMulArgs r;
                r.src = x->data; r.w = w->data; r.dst = fuse_out->data;
                r.ne0 = ne0_; r.ne1 = ne1_; r.ne2 = ne2_; r.ne3 = ne3_;
                r.nb1 = x->nb[1]; r.nb2 = x->nb[2]; r.nb3 = x->nb[3];
                r.w_nb1 = (w->ne[1] > 1 ? w->nb[1] : 0u);
                r.w_nb2 = (w->ne[2] > 1 ? w->nb[2] : 0u);
                r.w_nb3 = (w->ne[3] > 1 ? w->nb[3] : 0u);
                r.d_nb1 = fuse_out->nb[1]; r.d_nb2 = fuse_out->nb[2]; r.d_nb3 = fuse_out->nb[3];
                r.eps = op_f32(node, 0); r.inv_ne0 = 1.0f / static_cast<float>(ne0_);
                r.m_ne1 = fd_ne1.mul; r.sh_ne1 = fd_ne1.sh; r.m_ne2 = fd_ne2.mul; r.sh_ne2 = fd_ne2.sh;
                r.mode = use256 ? 0u : 1u;
                r.kfd_slc = use_nt ? 1u : 0u;
                fused_ok = launch_rms_norm_mul_v4(runtime, use256 ? static_cast<uint32_t>(rows) : grid_for(rows, 8), r, true);
                }
            }
        } else if (fuse_kind == 24) {
            const ggml_tensor* w = (extra_cnt > 0) ? extra_srcs[0] : nullptr;
            fused_ok = dispatch_f24_unit(node, w, f24_rope, f24_set_rows, fuse_out);
        } else if (fuse_kind == 2 || fuse_kind == 4) {
            const ggml_tensor* ux = node->src[0];
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            if (ggml_is_contiguous(ux)) {
                DecodeFusedOpArgs o;
                o.p[0] = ux->data; o.p[1] = extra_srcs[0]->data; o.d[0] = fuse_out->data;
                o.op = 0u; o.u[0] = n; o.u[1] = (fuse_kind == 2 ? 1u : 0u);
                fused_ok = launch_decode_fused_op(runtime, grid_for(n / 4u, 256), 1, 1, 256, o);
            } else if (n > 0u && ux->ne[0] >= 4) {
                const uint32_t u_ne0 = static_cast<uint32_t>(ux->ne[0]);
                const uint32_t u_ne1 = static_cast<uint32_t>(ux->ne[1]);
                const uint32_t u_ne2 = static_cast<uint32_t>(ux->ne[2]);
                const uint32_t u_ne3 = static_cast<uint32_t>(ux->ne[3]);
                const uint32_t total4 = n >> 2;
                const KfdFastDiv32 fd_n4  = kfd_make_fast_div32(u_ne0 >> 2);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(u_ne1);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(u_ne2);
                const bool use_nt = (static_cast<uint64_t>(n) * 4ULL) >= (24ULL << 20);
                ArgBuf args;
                args.ptr(ux->data); args.ptr(extra_srcs[0]->data); args.ptr(fuse_out->data);
                args.u32(u_ne0); args.u32(u_ne1); args.u32(u_ne2); args.u32(u_ne3);
                args.u64(ux->nb[1]); args.u64(ux->nb[2]); args.u64(ux->nb[3]);
                args.u32(fd_n4.mul); args.u32(fd_n4.sh);
                args.u32(fd_ne1.mul); args.u32(fd_ne1.sh); args.u32(fd_ne2.mul); args.u32(fd_ne2.sh);
                args.u32(total4); args.u32(fuse_kind == 2 ? 1u : 0u); args.u32(use_nt ? 1u : 0u);
                fused_ok = launch_args_static(runtime, "k_act_strided_mul_f32_v4", grid_for(total4, 1024u), 1, 1, 256, 1, 1, args);
            }
        } else if (fuse_kind == 3) {
            bool f3_handled = false;
            fused_ok = dispatch_fast_mv_mm(runtime, ctx->registry, node, fuse_out, extra_srcs[0],
                                           !is_tensor_written(node->src[0]), &f3_handled) && f3_handled;
        } else if (fuse_kind == 7) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            DecodeFusedOpArgs o;
            for (uint32_t a_ = 0; a_ < 8u; ++a_) o.p[a_] = (a_ < extra_cnt) ? extra_srcs[a_]->data : extra_srcs[0]->data;
            o.d[0] = fuse_out->data; o.op = 3u; o.u[0] = n; o.u[1] = extra_cnt;
            fused_ok = launch_decode_fused_op(runtime, grid_for(n / 4u, 256), 1, 1, 256, o);
        } else if (fuse_kind == 8) {
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t m8 = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            if (m8 >= 2u && m8 <= 8u) {
                const uint32_t gy8 = (m8 + 3u) / 4u;
                std::optional<KfdRegistry::ZipEntry> zg8, zu8;
                if (sw_ag->type == GGML_TYPE_BF16 && n <= 8192u && k >= 256u &&
                    !kfd_zip_disabled() && !is_tensor_written(sw_ag) && !is_tensor_written(sw_au)) {
                    zg8 = ctx->registry->find_zip(sw_ag);
                    zu8 = ctx->registry->find_zip(sw_au);
                }
                if (zg8 && zu8 && zg8->fmt == 3 && zu8->fmt == 3) {
                    ArgBuf za;
                    za.ptr(zg8->ptr); za.ptr(zu8->ptr); za.ptr(node->src[1]->data); za.ptr(fuse_out->data);
                    za.u32(n); za.u32(m8); za.u32(k);
                    za.u64(zg8->esc_off_byte); za.u32(static_cast<uint32_t>(zg8->esc_dat_byte));
                    za.u64(zu8->esc_off_byte); za.u32(static_cast<uint32_t>(zu8->esc_dat_byte));
                    za.u64(node->src[1]->nb[1]); za.u64(fuse_out->nb[0]); za.u64(fuse_out->nb[1]);
                    fused_ok = launch_args(runtime, "k_sp_swiglu_sk_zip3c_bf16_m4_slc", n, gy8, 1, 128, 1, 1, za);
                } else {
                    kfd_ensure_aos(ctx->registry, sw_ag, false);
                    kfd_ensure_aos(ctx->registry, sw_au, false);
                    ArgBuf fa;
                    fa.ptr(sw_ag->data); fa.ptr(sw_au->data); fa.ptr(node->src[1]->data); fa.ptr(fuse_out->data);
                    fa.u32(n); fa.u32(m8); fa.u32(k);
                    fa.u64(sw_ag->nb[1]); fa.u64(sw_au->nb[1]);
                    fa.u64(node->src[1]->nb[1]); fa.u64(fuse_out->nb[0]); fa.u64(fuse_out->nb[1]);
                    fused_ok = launch_args(runtime, "k_sp_swiglu_sk_q8_0_m4_slc", n, gy8, 1, 128, 1, 1, fa);
                }
            } else {
            std::optional<KfdRegistry::ZipEntry> zg, zu;
            if (sw_ag->type == GGML_TYPE_BF16 && !kfd_zip_disabled() &&
                !is_tensor_written(sw_ag) && !is_tensor_written(sw_au)) {
                zg = ctx->registry->find_zip(sw_ag);
                zu = ctx->registry->find_zip(sw_au);
            }
            if (zg && zu && zg->fmt == 3 && zu->fmt == 3 && (k & 255u) == 0u) {
                const bool use_zsw_slc = kfd_use_nt_for(zg->zip_bytes, sw_ag->data) ||
                                         kfd_use_nt_for(zu->zip_bytes, sw_au->data);
                ArgBuf zc;
                zc.ptr(zg->ptr); zc.ptr(zu->ptr); zc.ptr(node->src[1]->data); zc.ptr(fuse_out->data);
                zc.u32(n); zc.u32(k);
                zc.u64(zg->esc_off_byte); zc.u32(static_cast<uint32_t>(zg->esc_dat_byte));
                zc.u64(zu->esc_off_byte); zc.u32(static_cast<uint32_t>(zu->esc_dat_byte));
                zc.u64(fuse_out->nb[0]);
                zc.u32(use_zsw_slc ? 1u : 0u);
                if (k >= 1024u && n <= 4096u) {
                    zc.u32(4u);
                    fused_ok = launch_args_static(runtime, "k_mv_sk_swiglu_zip3c_bf16_slc", n, 1, 1, 128, 1, 1, zc);
                } else if (k >= 1024u && n <= 16384u) {
                    zc.u32(2u);
                    fused_ok = launch_args_static(runtime, "k_mv_sk_swiglu_zip3c_bf16_slc", n, 1, 1, 64, 1, 1, zc);
                } else {
                    zc.u32(1u);
                    fused_ok = launch_args_static(runtime, "k_mv_sk_swiglu_zip3c_bf16_slc", (n + 3u) / 4u, 1, 1, 128, 1, 1, zc);
                }
            }
            if (!fused_ok) {
            if (w14d_type_ok(sw_ag->type, k, true, true)) {
                const bool use_w14_slc = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                         kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                args.u32(use_w14_slc ? 1u : 0u);
                fused_ok = launch_args_static(runtime, "k_mv_swiglu_tq2_0", (n + 3u) / 4u, 1, 1, 128, 1, 1, args);
            } else if (w12_mvq_type_ok(sw_ag->type, k, n, true)) {
                const bool use_w12_sk = w12_mvq_use_sk(sw_ag->type, n, k);
                const bool use_w12_slc = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                         kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                const char* w12_kn = w12_mvq_swiglu_kernel_name(sw_ag->type, use_w12_sk);
                bool ag_soa = ctx->registry->find_soa_exact(sw_ag, n, k);
                bool au_soa = ctx->registry->find_soa_exact(sw_au, n, k);
                if (!(ag_soa && au_soa)) {
                    kfd_ensure_aos(ctx->registry, sw_ag, false);
                    kfd_ensure_aos(ctx->registry, sw_au, false);
                    ag_soa = au_soa = false;
                }
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                args.u32((use_w12_slc ? 1u : 0u) | ((ag_soa && au_soa) ? 2u : 0u));
                fused_ok = launch_args_static(runtime, w12_kn, n, 1, 1, 128, 1, 1, args);
            } else {
                const bool nt8 = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                 kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                bool ag_soa = (sw_ag->type == GGML_TYPE_Q8_0) && ctx->registry->find_soa_exact(sw_ag, n, k);
                bool au_soa = (sw_au->type == GGML_TYPE_Q8_0) && ctx->registry->find_soa_exact(sw_au, n, k);
                if (!(ag_soa && au_soa)) {
                    kfd_ensure_aos(ctx->registry, sw_ag, false);
                    kfd_ensure_aos(ctx->registry, sw_au, false);
                    ag_soa = au_soa = false;
                }
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                args.u32((nt8 ? 1u : 0u) | ((ag_soa && au_soa) ? 2u : 0u));
                fused_ok = launch_args_static(runtime, "k_mv_sk_swiglu_q8_0", n, 1, 1, 128, 1, 1, args);
            }
            }
            }
        } else if (fuse_kind == 9) {
            const ggml_tensor* b = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            if (false) {
            } else if (n_tokens >= 2u && n_tokens <= 8u && n_slots >= 1u && n_slots <= 16u &&
                (sw_ag->type == GGML_TYPE_BF16 || sw_ag->type == GGML_TYPE_F16)) {
                void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                if (tbuf) {
                    ArgBuf ma;
                    ma.ptr(sw_ag->data); ma.ptr(sw_au->data); ma.ptr(b->data); ma.ptr(fuse_out->data); ma.ptr(tbuf);
                    ma.u32(n); ma.u32(k); ma.u32(static_cast<uint32_t>(b->ne[1]));
                    ma.u64(sw_ag->nb[1]); ma.u64(sw_ag->nb[2]);
                    ma.u64(sw_au->nb[1]); ma.u64(sw_au->nb[2]);
                    ma.u64(b->nb[1]); ma.u64(b->nb[2]);
                    ma.u64(fuse_out->nb[0]); ma.u64(fuse_out->nb[1]); ma.u64(fuse_out->nb[2]);
                    char kname9[64];
                    std::snprintf(kname9, sizeof(kname9), "k_moe_swiglu_%s_slc", type_suffix(sw_ag->type));
                    fused_ok = launch_args(runtime, kname9, grid_for(n, 4), n_slots * n_tokens, 1, 128, 1, 1, ma);
                    if (fused_ok) ctx->registry->moe_buf_in_use = true;
                }
            }
        } else if (fuse_kind == FK_SSM_SCAN_CPY) {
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
            static const bool no_wmma_ssm = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const bool use_chunk_w14b = !no_wmma_ssm && A->ne[0] == 1 && nr >= 8u && ctx->registry &&
                ((nc > 128u && nt >= 16u) || (nc <= 128u && nt >= 64u));
            bool chunk_done = false;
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
                    void* scr_base = ctx->registry->ensure_scratch(static_cast<size_t>(tot_scr));
                    if (scr_base) {
                        uint8_t* sb   = static_cast<uint8_t*>(scr_base);
                        void* scr_H32 = sb;
                        void* scr_H16 = sb + h16_off;
                        void* scr_G   = sb + g_off;
                        void* scr_sc  = sb + sc_off;
                        void* scr_CB  = sb + cb_off;
                        fused_ok = true;
                        for (uint32_t c_start = 0u; c_start < M_tot && fused_ok; c_start += M_seg) {
                            const uint32_t cur_M   = std::min(M_seg, M_tot - c_start);
                            const uint32_t seg_t0  = c_start * 64u;
                            const uint32_t use_ids = (c_start == 0u) ? 1u : 0u;
                            if (c_start > 0u) fused_ok = runtime.barrier();
                            if (!fused_ok) break;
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
                            fused_ok = launch_args(runtime, "k_ssm_chunk_prep_f32", 10u, ng * ns, cur_M, 128, 1, 1, s0_args);
                            if (!fused_ok) break;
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
                            fused_ok = launch_args(runtime, "k_ssm_chunk_prep_f32", r_blks * c_tiles, nh * ns, cur_M, 128, 1, 1, s1_args) &&
                                       runtime.barrier();
                            if (!fused_ok) break;
                            ArgBuf s2_args;
                            s2_args.ptr(s_in->data); s2_args.ptr(ids->data); s2_args.ptr(A->data); s2_args.ptr(C->data);
                            s2_args.ptr(scr_H32); s2_args.ptr(scr_H16); s2_args.ptr(scr_G); s2_args.ptr(scr_sc);
                            s2_args.ptr(node->data); s2_args.ptr(state_dst);
                            s2_args.u32(nc); s2_args.u32(nc_pad); s2_args.u32(nr); s2_args.u32(nh);
                            s2_args.u32(ng); s2_args.u32(nt); s2_args.u32(ns);
                            s2_args.u32(cur_M); s2_args.u32(seg_t0); s2_args.u32(r_tiles); s2_args.u32(c_tiles);
                            s2_args.u32(use_ids);
                            s2_args.u64(s_off); s2_args.u64(s_in->nb[2]); s2_args.u64(s_in->nb[3]);
                            s2_args.u64(0u); s2_args.u64(0u); s2_args.u64(0u);
                            s2_args.u32(0u);
                            fused_ok = launch_args(runtime, "k_ssm_chunk_post_f32", r_tiles, c_tiles, nh * ns, 256, 1, 1, s2_args) &&
                                       runtime.barrier();
                            if (!fused_ok) break;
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
                            fused_ok = launch_args(runtime, "k_ssm_chunk_post_f32", r_blks, nh * ns, cur_M, 128, 1, 1, s3_args);
                        }
                        chunk_done = true;
                    }
                }
            }
            if (!chunk_done) {
                if (!no_wmma_ssm && A->ne[0] == 1 && nt >= 16u && nr >= 8u && nc <= 128u) {
                    ArgBuf cargs;
                    cargs.ptr(s_in->data); cargs.ptr(x->data); cargs.ptr(dt->data);
                    cargs.ptr(A->data); cargs.ptr(B->data); cargs.ptr(C->data);
                    cargs.ptr(ids->data); cargs.ptr(node->data); cargs.ptr(state_dst);
                    cargs.u32(nc); cargs.u32(nr); cargs.u32(nh); cargs.u32(ng); cargs.u32(nt); cargs.u32(ns);
                    cargs.u64(s_off);
                    cargs.u64(s_in->nb[2]); cargs.u64(s_in->nb[3]);
                    cargs.u64(x->nb[2]); cargs.u64(x->nb[3]);
                    cargs.u64(dt->nb[1]); cargs.u64(dt->nb[2]);
                    cargs.u64(B->nb[2]); cargs.u64(B->nb[3]);
                    cargs.u64(C->nb[2]); cargs.u64(C->nb[3]);
                    fused_ok = launch_args(runtime, "k_ssm_scan_wmma_f32", grid_for(nr, 16), nh, ns, 128, 1, 1, cargs);
                } else {
                    fused_ok = dispatch_f56_dec_unit(node, fuse_out);
                }
            }
        } else if (fuse_kind == 11) {
            const GdnL2Info* l2 = (gdn_l2_idx >= 0) ? &gdn_l2_infos[gdn_l2_idx] : nullptr;
            ggml_tensor q_tmp_{}, k_tmp_{}, v_tmp_{};
            const ggml_tensor* q = node->src[0];
            if (l2 && l2->q_raw) {
                if (l2->q_use_nb) {
                    q_tmp_ = *node->src[0]; q_tmp_.data = l2->q_raw->data;
                    q_tmp_.nb[0] = l2->q_nb[0]; q_tmp_.nb[1] = l2->q_nb[1];
                    q_tmp_.nb[2] = l2->q_nb[2]; q_tmp_.nb[3] = l2->q_nb[3];
                    q = &q_tmp_;
                } else {
                    q = l2->q_raw;
                }
            }
            const ggml_tensor* k = node->src[1];
            if (l2 && l2->k_raw) {
                if (l2->k_use_nb) {
                    k_tmp_ = *node->src[1]; k_tmp_.data = l2->k_raw->data;
                    k_tmp_.nb[0] = l2->k_nb[0]; k_tmp_.nb[1] = l2->k_nb[1];
                    k_tmp_.nb[2] = l2->k_nb[2]; k_tmp_.nb[3] = l2->k_nb[3];
                    k = &k_tmp_;
                } else {
                    k = l2->k_raw;
                }
            }
            const ggml_tensor* v = node->src[2];
            if (l2 && l2->v_raw) {
                if (l2->v_use_nb) {
                    v_tmp_ = *node->src[2]; v_tmp_.data = l2->v_raw->data;
                    v_tmp_.nb[0] = l2->v_nb[0]; v_tmp_.nb[1] = l2->v_nb[1];
                    v_tmp_.nb[2] = l2->v_nb[2]; v_tmp_.nb[3] = l2->v_nb[3];
                    v = &v_tmp_;
                } else {
                    v = l2->v_raw;
                }
            }
            const ggml_tensor* state = node->src[5];
            const uint32_t S = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t kda = (node->src[3]->ne[0] == v->ne[0]) ? 1u : 0u;
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            const uint32_t wgs_per_head = (S == 128u) ? 8u : 4u;
            {
                const bool use_gdn_nt = (S == 128u) && !kda && kfd_gdn_use_nt(state->data);
                const uint32_t fmode = (S == 128u)
                    ? (kda ? 3u : (4u | (l2 ? l2->extra_fast_mode() : 0u)))
                    : (kda ? 2u : 1u);
                const float q_ep = (l2 && S == 128u && !kda) ? l2->q_eps : 0.0f;
                const float q_sc = (l2 && S == 128u && !kda) ? l2->q_sc  : 0.0f;
                const float k_ep = (l2 && S == 128u && !kda) ? l2->k_eps : 0.0f;
                const float k_sc = (l2 && S == 128u && !kda) ? l2->k_sc  : 0.0f;
                if (S == 128u && !kda && nt >= 16u && nek1 > 0u && (H % nek1) == 0u) {
                    fused_ok = launch_gdn_wmma_c64(runtime, ctx->registry, q, k, v, node->src[3], node->src[4], state,
                        node->data, fuse_out->data, H, nt, ns, neq1, nek1, rq3, rk3,
                        q_ep, q_sc, k_ep, k_sc, use_gdn_nt ? 1u : 0u, fmode);
                }
                if (!fused_ok) {
                    fused_ok = launch_gdn_unified(runtime, ns * H * wgs_per_head, 128,
                        q, k, v, node->src[3], node->src[4], state, nullptr, nullptr, nullptr, nullptr,
                        node->data, fuse_out->data, 0u, S, H, nt, ns, 1u, kda, neq1, nek1, rq3, rk3,
                        0, 0u, 0u, q_ep, q_sc, k_ep, k_sc, use_gdn_nt ? 1u : 0u, fmode);
                }
            }
        } else if (fuse_kind == 12) {
            const uint32_t nc = static_cast<uint32_t>(node->src[1]->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(node->src[0]->ne[2]);
            fused_ok = launch_ssm_conv_op(runtime, grid_for(nr, 256), ns, 1, 256,
                                          node->src[0]->data, node->src[1]->data, fuse_out->data,
                                          0u, nc, nr, 1u, ns,
                                          node->src[0]->nb[0], node->src[0]->nb[1], node->src[0]->nb[2],
                                          node->src[1]->nb[0], node->src[1]->nb[1],
                                          fuse_out->nb[0], fuse_out->nb[1], fuse_out->nb[2], 2u);
        } else if (fuse_kind == 13) {
            const ggml_tensor* x = node->src[0];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                const bool use_r4 = (ne0_ <= 128u) && (rows >= 256ULL);
                const bool use_nt = (rows * ne0_ * 4ULL) >= (24ULL << 20);
                RmsNormMulArgs r;
                r.src = x->data; r.dst = fuse_out->data;
                r.ne0 = ne0_; r.ne1 = ne1_; r.ne2 = ne2_; r.ne3 = ne3_;
                r.nb1 = x->nb[1]; r.nb2 = x->nb[2]; r.nb3 = x->nb[3];
                r.d_nb1 = fuse_out->nb[1]; r.d_nb2 = fuse_out->nb[2]; r.d_nb3 = fuse_out->nb[3];
                r.eps = op_f32(node, 0); r.inv_ne0 = 1.0f / static_cast<float>(ne0_);
                r.scale_mult = op_f32(fuse_out, 0); r.bias = op_f32(fuse_out, 1);
                r.m_ne1 = fd_ne1.mul; r.sh_ne1 = fd_ne1.sh; r.m_ne2 = fd_ne2.mul; r.sh_ne2 = fd_ne2.sh;
                r.mode = use_r4 ? 8u : 9u;
                r.kfd_slc = use_nt ? 1u : 0u;
                fused_ok = launch_rms_norm_mul_v4(runtime, grid_for(rows, use_r4 ? 32u : 8u), r);
            }
        } else if (fuse_kind == 14) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            DecodeFusedOpArgs o;
            o.p[0] = extra_srcs[0]->data; o.p[1] = extra_srcs[1]->data; o.p[2] = extra_srcs[2]->data;
            o.d[0] = fuse_out->data; o.op = 2u;
            o.u[0] = n;
            o.u[1] = static_cast<uint32_t>(extra_srcs[1]->ne[0]);
            o.u[2] = static_cast<uint32_t>(extra_srcs[2]->ne[0]);
            fused_ok = launch_decode_fused_op(runtime, grid_for(n, 256), 1, 1, 256, o);
        } else if (fuse_kind == 16) {
            const bool is_post_sm = (fuse_f0 < 0.0f);
            const ggml_tensor* logits_t = is_post_sm ? extra_srcs[0] : node->src[0];
            const ggml_tensor* bias_t   = (is_post_sm && extra_cnt > 1u) ? extra_srcs[1] : nullptr;
            const uint32_t n_exp = static_cast<uint32_t>(logits_t->ne[0]);
            const uint32_t n_rows = static_cast<uint32_t>(logits_t->ne[1]);
            const uint32_t k_top = static_cast<uint32_t>(fuse_out->ne[0]);
            float sm_sc_ = 1.0f;
            if (is_post_sm) std::memcpy(&sm_sc_, &fuse_umode, 4);
            else sm_sc_ = op_f32(node, 0);
            ArgBuf fa;
            fa.ptr(logits_t->data); fa.ptr(bias_t ? bias_t->data : nullptr);
            fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
            fa.u32(n_exp); fa.u32(k_top); fa.u32(n_rows);
            fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
            fa.u64(logits_t->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
            if (n_rows >= 8u && n_exp <= 256u) {
                fused_ok = launch_args(runtime, "k_moe_router_topk_batch_f32", grid_for(n_rows, 8u), 1, 1, 256, 1, 1, fa);
            } else {
                fused_ok = launch_args(runtime, "k_moe_router_topk_f32", n_rows, 1, 1, 32, 1, 1, fa);
            }
            if (static const char* zfp = std::getenv("GGML_KFD_ZIPF_DUMP"); zfp && fused_ok && n_rows == 1u) {
                runtime.finish();
                static std::mutex zf_mu;
                std::lock_guard<std::mutex> zf_lock(zf_mu);
                static FILE* zf = std::fopen(zfp, "w");
                if (zf) {
                    const int32_t* ip = static_cast<const int32_t*>(fuse_out2->data);
                    std::fprintf(zf, "%p", (const void*)logits_t->data);
                    for (uint32_t kk = 0; kk < k_top; ++kk) std::fprintf(zf, " %d", ip[kk]);
                    std::fprintf(zf, "\n");
                    std::fflush(zf);
                }
            }
        } else if (fuse_kind == 34) {
            const uint32_t n_exp = static_cast<uint32_t>(node->ne[0]);
            const uint32_t m_rt  = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_in  = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t k_top = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t num_wgs = n_exp;
            const void* bias_p34 = (extra_cnt > 0u && extra_srcs[0]) ? extra_srcs[0]->data : nullptr;
            void* sync_ptr = ctx->registry->ensure_mega_moe_sync_slot(unit.moe_slot_idx);
            if (sync_ptr) {
                float sm_sc_ = 1.0f;
                std::memcpy(&sm_sc_, &fuse_umode, 4);
                KfdRegistry::ZipEntry rze_val{};
                bool has_rze = false;
                if (!kfd_zip_disabled() && !is_tensor_written(node->src[0])) {
                    if (auto z_opt = ctx->registry->find_f32_router_zip(node->src[0])) {
                        rze_val = *z_opt;
                        has_rze = true;
                    }
                }
                const KfdRegistry::ZipEntry* rze = has_rze ? &rze_val : nullptr;
                if (m_rt >= 2u && m_rt <= 8u) {
                    const bool can_f34_grp = k_top >= 1u && k_top <= 16u &&
                                             (m_rt * k_top <= 128u) && fuse_out2->nb[0] == sizeof(int32_t);
                    void* tasks_buf = can_f34_grp ? ctx->registry->ensure_moe_buf(8192u) : nullptr;
                    if (tasks_buf) {
                        if (ctx->registry->moe_buf_in_use) {
                            if (!runtime.barrier_flush_only()) {
                                tasks_buf = nullptr;
                            } else {
                                ctx->registry->clear_in_use();
                            }
                        }
                        if (tasks_buf) ctx->registry->moe_cache.valid = false;
                    }
                    if (rze && rze->fmt == 2) {
                        ArgBuf fa;
                        fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                        fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                        fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(rze->row_stride); fa.u64(rze->esc_off_byte); fa.u64(rze->esc_dat_byte);
                        fa.u64(node->src[1]->nb[1]); fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                        fa.ptr(tasks_buf);
                        fused_ok = launch_args(runtime, "k_sp_mega_router_zip3_m8_slc", num_wgs, 1, 1, 128, 1, 1, fa);
                    }
                    if (fused_ok && tasks_buf) {
                        f34_populated_tasks = true;
                        f34_tasks_buf = tasks_buf;
                    }
                } else if (rze && rze->fmt == 2) {
                    const bool use_nt34 = kfd_use_nt_for(rze->zip_bytes, node->src[0]->data);
                    const bool can_w12_rt = use_nt34 && !bias_p34 && (fuse_f0 >= 0.0f) &&
                                            n_exp >= 8u && n_exp <= 256u && k_in == 2048u &&
                                            k_top >= 1u && k_top <= 16u && k_top <= n_exp;
                    if (can_w12_rt) {
                        const uint32_t rt_wgs = (n_exp <= 40u) ? n_exp : 40u;
                        ArgBuf fa;
                        fa.ptr(rze->ptr); fa.ptr(node->src[1]->data);
                        fa.ptr(node->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                        fa.u32(n_exp); fa.u32(k_in); fa.u32(k_top); fa.u32(rt_wgs);
                        fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(rze->row_stride); fa.u64(rze->esc_off_byte); fa.u64(rze->esc_dat_byte);
                        fused_ok = launch_args(runtime, "k_mega_moe_router_zip3_40cu_k2048_slc", rt_wgs, 1, 1, 512u, 1, 1, fa);
                    }
                }
            }
        } else if (fuse_kind == 17) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t nt_hc = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_in = static_cast<uint32_t>(node->src[0]->ne[0]);
            if (nt_hc >= 2u && nt_hc <= 8u) {
                std::optional<KfdRegistry::HcPackEntry> hp;
                if (k_in == 256u && !is_tensor_written(node->src[0])) {
                    hp = ctx->registry->find_hc_pack(node->src[0]);
                }
                if (hp && hp->fmt == 2) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(0u); fa.u64(node->src[1]->nb[1]); fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    fa.u32(1u);
                    fused_ok = launch_args_static(runtime, "k_hc_pre_q8_0_m2_8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (hp && hp->fmt == 1) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(hp->esc_off_byte); fa.u64(hp->esc_dat_byte);
                    fa.u64(node->src[1]->nb[1]); fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    fused_ok = launch_args_static(runtime, "k_sp_hc_pre_packed_zip_bf16_m8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (node->src[0]->type == GGML_TYPE_Q8_0) {
                    kfd_ensure_aos(ctx->registry, node->src[0], true);
                    ArgBuf fa;
                    fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                    fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    fa.u32(0u);
                    fused_ok = launch_args_static(runtime, "k_hc_pre_q8_0_m2_8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (node->src[0]->type == GGML_TYPE_BF16) {
                    ArgBuf fa;
                    fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                    fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.ptr(nullptr); fa.ptr(nullptr);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                    fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]);
                    fa.u64(fuse_out->nb[1]); fa.u64(0u); fa.u64(0u);
                    const uint32_t mt_hc = (n_embd + 63u) / 64u;
                    const uint32_t nt_t  = (nt_hc + 31u) / 32u;
                    fused_ok = launch_args(runtime, "k_wmma_hc_pre_bf16_pack",
                                           mt_hc * nt_t, 1, 1, 256, 1, 1, fa);
                }
            } else if (nt_hc >= 2u) {
                if (nt_hc >= 24u && node->src[0]->type == GGML_TYPE_BF16 &&
                    (unit.pack_bf16_b || unit.pack_f16_b)) {
                    PackBLayout lb_lay{}, lf_lay{};
                    void* p_bf16 = nullptr; void* p_f16 = nullptr;
                    int s_bf16 = -1, s_f16 = -1;
                    if (unit.pack_bf16_b) {
                        s_bf16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_bf16_b, true,  -1,     unit.pack_elide_f32 ? unit.pack_bf16_uses : 0u, &lb_lay, &p_bf16);
                        if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].in_use = true;
                    }
                    if (unit.pack_f16_b)  s_f16  = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_f16_b,  false, s_bf16, unit.pack_elide_f32 ? unit.pack_f16_uses  : 0u, &lf_lay, &p_f16);
                    const bool elide_17 = unit.pack_elide_f32 && (!unit.pack_bf16_b || s_bf16 >= 0) && (!unit.pack_f16_b || s_f16 >= 0);
                    if (s_bf16 >= 0 || s_f16 >= 0) {
                        if (!elide_17) {
                            if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].pin_uses = 0;
                            if (s_f16  >= 0) ctx->registry->pack_slots[s_f16 ].pin_uses = 0;
                        }
                        prepacked_slots[0] = s_bf16; prepacked_slots[1] = s_f16;
                        ArgBuf fa;
                        fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data);
                        fa.ptr(elide_17 ? nullptr : fuse_out->data); fa.ptr(p_bf16); fa.ptr(p_f16);
                        fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                        fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                        fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]);
                        fa.u64(fuse_out->nb[1]); fa.u64(p_bf16 ? lb_lay.d_nb1 : 0u); fa.u64(p_f16 ? lf_lay.d_nb1 : 0u);
                        fused_ok = launch_args(runtime, "k_wmma_hc_pre_bf16_pack",
                                               ((n_embd + 63u) / 64u) * ((nt_hc + 31u) / 32u), 1, 1, 256, 1, 1, fa);
                    }
                }
                if (!fused_ok) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                fa.ptr(nullptr); fa.ptr(nullptr);
                fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]);
                fa.u64(fuse_out->nb[1]); fa.u64(0u); fa.u64(0u);
                const uint32_t mt_hc = (n_embd + 63u) / 64u;
                const uint32_t nt_t = (nt_hc + 31u) / 32u;
                fused_ok = launch_args(runtime, "k_wmma_hc_pre_bf16_pack",
                                       mt_hc * nt_t, 1, 1, 256, 1, 1, fa);
                }
            } else {
            const void* h_ptr17 = node->src[1]->data;
            bool h17_ok = true;
            bool used_mb17 = false;
            if (ranges_overlap(tensor_range(fuse_out), tensor_range(node->src[1]))) {
                void* mb17 = ctx->registry->ensure_moe_buf(1024u);
                if (!mb17) {
                    h17_ok = false;
                } else {
                    if (ctx->registry->moe_buf_in_use) {
                        h17_ok = runtime.barrier_flush_only();
                        if (h17_ok) {
                            ctx->registry->clear_in_use();
                            dirty_reads.clear();
                            dr_min = UINTPTR_MAX; dr_max = 0;
                            scratch_dirty = false;
                        }
                    }
                    if (h17_ok) {
                        ctx->registry->moe_cache.valid = false;
                        ctx->registry->w9a_moe_cache.valid = false;
                        h17_ok = launch_copy(runtime, node->src[1]->data, mb17, 256u) &&
                                 runtime.barrier();
                        if (h17_ok) {
                            ctx->registry->clear_in_use();
                            dirty_writes.clear(); dirty_reads.clear();
                            dw_min = UINTPTR_MAX; dw_max = 0; dr_min = UINTPTR_MAX; dr_max = 0;
                            scratch_dirty = false;
                            h_ptr17 = mb17;
                            used_mb17 = true;
                        }
                    }
                }
            }
            std::optional<KfdRegistry::HcPackEntry> hp;
            if (h17_ok && k_in == 256u && !is_tensor_written(node->src[0])) {
                hp = ctx->registry->find_hc_pack(node->src[0]);
            }
            if (h17_ok && hp) {
                const bool use_nt_h = kfd_use_nt_for(hp->pack_bytes, node->src[0]->data);
                if (hp->fmt == 1) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(h_ptr17); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(hp->esc_off_byte); fa.u64(hp->esc_dat_byte); fa.u64(extra_srcs[0]->nb[1]);
                    fa.u32(use_nt_h ? 1u : 0u);
                    fused_ok = launch_args_static(runtime, "k_mv_hc_pre_packed_zip_bf16", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (hp->fmt == 2) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(h_ptr17); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(extra_srcs[0]->nb[1]);
                    fa.u32(use_nt_h ? 1u : 0u);
                    fused_ok = launch_args_static(runtime, "k_mv_hc_pre_packed_q8_0", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                }
            } else if (h17_ok) {
            {
                kfd_ensure_aos(ctx->registry, node->src[0], true);
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(h_ptr17); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.u32(1u); fa.f32(op_f32(fuse_out, 0));
                fa.u64(node->src[0]->nb[1]); fa.u64(0u);
                fa.u64(extra_srcs[0]->nb[1]); fa.u64(0u); fa.u64(0u);
                if (node->src[0]->type == GGML_TYPE_Q8_0) {
                    fa.u32(0u);
                    fused_ok = launch_args_static(runtime, "k_hc_pre_q8_0_m2_8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else {
                    ArgBuf fb;
                    fb.ptr(node->src[0]->data); fb.ptr(h_ptr17); fb.ptr(extra_srcs[0]->data); fb.ptr(fuse_out->data);
                    fb.ptr(nullptr); fb.ptr(nullptr);
                    fb.u32(n_embd); fb.u32(1u); fb.f32(op_f32(fuse_out, 0));
                    fb.u64(node->src[0]->nb[1]); fb.u64(0u);
                    fb.u64(extra_srcs[0]->nb[1]); fb.u64(0u); fb.u64(0u); fb.u64(0u); fb.u64(0u);
                    fused_ok = launch_args(runtime, "k_wmma_hc_pre_bf16_pack", (n_embd + 63u) / 64u, 1, 1, 256, 1, 1, fb);
                }
            }
            }
            if (fused_ok && used_mb17) ctx->registry->moe_buf_in_use = true;
            }
        } else if (fuse_kind == 22) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out2->ne[1]);
            const uint32_t nt_p = static_cast<uint32_t>(fuse_out2->ne[2]);
            const ggml_tensor* x = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* rw = extra_srcs[2];
            const ggml_tensor* pin = node->src[0];
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            if (nt_p >= 24u && hc == 4u && unit.pack_f16_b) {
                PackBLayout lf_lay{};
                void* p_f16 = nullptr;
                const int s_f16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_f16_b, false, -1,
                                                         unit.pack_elide_f32 ? unit.pack_f16_uses : 0u, &lf_lay, &p_f16);
                if (s_f16 >= 0) {
                    const bool elide_22 = unit.pack_elide_f32;
                    prepacked_slots[0] = s_f16;
                    HcPostOpArgs h;
                    h.x = x->data; h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                    h.h_dst = fuse_out2->data; h.norm_dst = elide_22 ? nullptr : fuse_out->data; h.aux_dst = p_f16;
                    h.mode = 3u; h.n_embd = n_embd; h.nt = nt_p; h.n_out = lf_lay.k_pad;
                    h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
                    h.x_nb1 = x->nb[1]; h.r_nb1 = res->nb[1]; h.r_nb2 = res->nb[2];
                    h.p_nb0 = pin->nb[0]; h.p_nb1 = pin->nb[1];
                    h.d_nb1 = fuse_out2->nb[1]; h.d_nb2 = fuse_out2->nb[2];
                    h.w_nb1 = rw->nb[1]; h.n_nb1 = fuse_out->nb[1]; h.n_nb2 = fuse_out->nb[2];
                    h.aux_nb1 = lf_lay.d_nb1;
                    fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false);
                }
            }
            if (!fused_ok) {
                HcPostOpArgs h;
                h.x = x->data; h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                h.h_dst = fuse_out2->data; h.norm_dst = fuse_out->data;
                h.mode = 0u; h.n_embd = n_embd; h.nt = nt_p;
                h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
                h.x_nb1 = x->nb[1]; h.r_nb1 = res->nb[1]; h.r_nb2 = res->nb[2];
                h.p_nb0 = pin->nb[0]; h.p_nb1 = pin->nb[1];
                h.d_nb1 = fuse_out2->nb[1]; h.d_nb2 = fuse_out2->nb[2];
                h.w_nb1 = rw->nb[1]; h.n_nb1 = fuse_out->nb[1]; h.n_nb2 = fuse_out->nb[2];
                fused_ok = launch_hc_post_op(runtime, hc, nt_p, 256, h, true);
            }
        } else if (fuse_kind == 38) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t nt_p   = static_cast<uint32_t>(fuse_out2->ne[2]);
            const ggml_tensor* x   = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* rw  = extra_srcs[2];
            const ggml_tensor* wd  = extra_srcs[3];
            const ggml_tensor* pin = node->src[0];
            const ggml_tensor* s_dst = fuse_out;
            const ggml_tensor* l_dst = fuse_out3;
            const uint32_t n_out  = static_cast<uint32_t>(wd->ne[1]);
            const uint32_t silu_n = l_dst ? static_cast<uint32_t>(l_dst->ne[0]) : 0u;
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            kfd_ensure_aos(ctx->registry, wd, true);
            if (nt_p == 1u) {
                HcPostOpArgs h;
                h.x = x->data; h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                h.w_down = wd->data; h.h_dst = fuse_out2->data; h.aux_dst = s_dst->data;
                h.silu_dst = l_dst ? l_dst->data : nullptr;
                h.mode = 7u; h.n_embd = n_embd; h.nt = 1u; h.n_out = n_out; h.silu_n = silu_n;
                h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_; h.d_sc = fuse_f2; h.d_bias = fuse_f3;
                h.r_nb1 = res->nb[1]; h.p_nb0 = pin->nb[0]; h.d_nb1 = fuse_out2->nb[1];
                h.w_nb1 = rw->nb[1]; h.wd_nb1 = wd->nb[1];
                fused_ok = launch_hc_post_op(runtime, grid_for(n_out, 4u), 1, 256, h, false);
            } else {
                const bool is_bf = (wd->type == GGML_TYPE_BF16);
                const bool use_bn32 = (nt_p >= 1024u);
                const bool use_nt = use_bn32 && (static_cast<uint64_t>(n_embd) * 4u * nt_p * 4u >= (28ULL << 20));
                const uint32_t bn = use_bn32 ? 32u : 16u;
                HcPostOpArgs h;
                h.x = x->data; h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                h.w_down = wd->data; h.h_dst = fuse_out2->data; h.aux_dst = s_dst->data;
                h.silu_dst = l_dst ? l_dst->data : nullptr;
                h.mode = is_bf ? (use_bn32 ? 13u : 12u) : (use_bn32 ? 11u : 10u);
                h.n_embd = n_embd; h.nt = nt_p; h.n_out = n_out; h.silu_n = silu_n;
                h.kfd_slc = (use_bn32 && use_nt) ? 1u : 0u;
                h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_; h.d_sc = fuse_f2; h.d_bias = fuse_f3;
                h.x_nb1 = x->nb[1]; h.r_nb1 = res->nb[1]; h.r_nb2 = res->nb[2];
                h.p_nb0 = pin->nb[0]; h.p_nb1 = pin->nb[1];
                h.d_nb1 = fuse_out2->nb[1]; h.d_nb2 = fuse_out2->nb[2];
                h.w_nb1 = rw->nb[1]; h.wd_nb1 = wd->nb[1];
                h.aux_nb1 = s_dst->nb[1]; h.silu_nb1 = l_dst ? l_dst->nb[1] : 0u;
                fused_ok = launch_hc_post_op(runtime, grid_for(nt_p, bn), 1, 256, h, false);
            }
        } else if (fuse_kind == 18) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(fuse_out->ne[2]);
            const ggml_tensor* x = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* pin = node->src[0];
            Dsv4HcOpArgs h;
            h.p0 = x->data; h.p1 = res->data; h.p2 = pin->data; h.dst = fuse_out->data;
            h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.f0 = fuse_f0; h.f1 = fuse_f1;
            h.nb[0] = x->nb[1]; h.nb[1] = res->nb[1]; h.nb[2] = res->nb[2];
            h.nb[3] = pin->nb[0]; h.nb[4] = pin->nb[1];
            h.nb[5] = fuse_out->nb[1]; h.nb[6] = fuse_out->nb[2];
            h.op = 5u;
            fused_ok = launch_dsv4_hc_op(runtime, grid_for(n_embd >> 2, 256), nt, 1, 256, h);
        } else if (fuse_kind == 23) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out2->ne[1]);
            const uint32_t nt_p = static_cast<uint32_t>(fuse_out2->ne[2]);
            const ggml_tensor* sh = extra_srcs[0];
            const ggml_tensor* mo = extra_srcs[1];
            const ggml_tensor* res = extra_srcs[2];
            const ggml_tensor* pin = extra_srcs[3];
            const ggml_tensor* rw = extra_srcs[4];
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            if (nt_p >= 2u) {
                PackBLayout lf_lay{};
                void* p_f16 = nullptr;
                int s_f16 = -1;
                if (unit.pack_f16_b) {
                    s_f16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_f16_b, false, -1,
                                                   unit.pack_elide_f32 ? unit.pack_f16_uses : 0u, &lf_lay, &p_f16);
                }
                if (s_f16 >= 0) {
                    const bool elide_23 = unit.pack_elide_f32;
                    prepacked_slots[0] = s_f16;
                    HcPostOpArgs h;
                    h.x = node->src[0]->data; h.gx = node->src[1]->data;
                    h.shexp = sh->data; h.moe = mo->data;
                    h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                    h.h_dst = fuse_out2->data; h.norm_dst = elide_23 ? nullptr : fuse_out->data; h.aux_dst = p_f16;
                    h.mode = 6u; h.n_embd = n_embd; h.nt = nt_p; h.n_out = lf_lay.k_pad;
                    h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
                    h.x_nb1 = node->src[1]->nb[1]; h.sh_nb1 = sh->nb[1]; h.mo_nb1 = mo->nb[1];
                    h.r_nb1 = res->nb[1]; h.r_nb2 = res->nb[2]; h.p_nb0 = pin->nb[0]; h.p_nb1 = pin->nb[1];
                    h.d_nb1 = fuse_out2->nb[1]; h.d_nb2 = fuse_out2->nb[2];
                    h.w_nb1 = rw->nb[1]; h.n_nb1 = fuse_out->nb[1]; h.n_nb2 = fuse_out->nb[2];
                    h.aux_nb1 = lf_lay.d_nb1;
                    fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false);
                } else {
                    HcPostOpArgs h;
                    h.x = node->src[0]->data; h.gx = node->src[1]->data;
                    h.shexp = sh->data; h.moe = mo->data;
                    h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                    h.h_dst = fuse_out2->data; h.norm_dst = fuse_out->data;
                    h.mode = 6u; h.n_embd = n_embd; h.nt = nt_p;
                    h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
                    h.x_nb1 = node->src[1]->nb[1]; h.sh_nb1 = sh->nb[1]; h.mo_nb1 = mo->nb[1];
                    h.r_nb1 = res->nb[1]; h.r_nb2 = res->nb[2]; h.p_nb0 = pin->nb[0]; h.p_nb1 = pin->nb[1];
                    h.d_nb1 = fuse_out2->nb[1]; h.d_nb2 = fuse_out2->nb[2];
                    h.w_nb1 = rw->nb[1]; h.n_nb1 = fuse_out->nb[1]; h.n_nb2 = fuse_out->nb[2];
                    fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false);
                }
            } else {
                HcPostOpArgs h;
                h.x = node->src[0]->data; h.gx = node->src[1]->data;
                h.shexp = sh->data; h.moe = mo->data;
                h.residual = res->data; h.post_in = pin->data; h.rms_w = rw->data;
                h.h_dst = fuse_out2->data; h.norm_dst = fuse_out->data;
                h.mode = 5u; h.n_embd = n_embd; h.nt = 1u;
                h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
                h.r_nb1 = res->nb[1]; h.p_nb0 = pin->nb[0]; h.d_nb1 = fuse_out2->nb[1];
                h.w_nb1 = rw->nb[1]; h.n_nb1 = fuse_out->nb[1];
                fused_ok = launch_hc_post_op(runtime, hc, 1, 256, h, false);
            }
        } else if (fuse_kind == 39 || fuse_kind == 41) {
            const ggml_tensor* h_dst    = fuse_out2;
            const ggml_tensor* norm_dst = unit.mega_t0;
            const ggml_tensor* mm21     = cgraph->nodes[unit.mega_aux_idx];
            const ggml_tensor* sc_dst   = unit.mega_t4;
            kfd_ensure_aos(ctx->registry, mm21->src[0], true);
            const uint32_t n_embd = static_cast<uint32_t>(h_dst->ne[0]);
            const uint32_t n_down = static_cast<uint32_t>(mm21->src[0]->ne[1]);
            const uint32_t silu_n = static_cast<uint32_t>(fuse_out->ne[0]);
            float eps_ = 1e-6f, d_bias_ = 0.0f;
            std::memcpy(&eps_, &fuse_umode, 4);
            std::memcpy(&d_bias_, &unit.mega_u0, 4);
            const ggml_tensor* res_t = (fuse_kind == 39) ? extra_srcs[2] : extra_srcs[1];
            const ggml_tensor* pin_t = (fuse_kind == 39) ? extra_srcs[3] : node->src[0];
            const ggml_tensor* rw_t  = (fuse_kind == 39) ? extra_srcs[4] : extra_srcs[2];
            HcPostOpArgs h;
            if (fuse_kind == 39) {
                h.x = node->src[0]->data; h.gx = node->src[1]->data;
                h.shexp = extra_srcs[0]->data; h.moe = extra_srcs[1]->data;
                h.mode = 9u;
            } else {
                h.x = extra_srcs[0]->data;
                h.mode = 8u;
            }
            h.residual = res_t->data; h.post_in = pin_t->data; h.rms_w = rw_t->data;
            h.w_down = mm21->src[0]->data;
            h.h_dst = h_dst->data; h.norm_dst = norm_dst ? norm_dst->data : nullptr;
            h.aux_dst = sc_dst->data; h.silu_dst = fuse_out->data;
            h.n_embd = n_embd; h.nt = 1u; h.n_out = n_down; h.silu_n = silu_n;
            h.p_sc = fuse_f0; h.p_bias = fuse_f1; h.eps = eps_;
            h.d_sc = unit.mega_f0; h.d_bias = d_bias_;
            h.r_nb1 = res_t->nb[1]; h.p_nb0 = pin_t->nb[0]; h.d_nb1 = h_dst->nb[1];
            h.w_nb1 = rw_t->nb[1]; h.n_nb1 = norm_dst ? norm_dst->nb[1] : 0u;
            h.wd_nb1 = mm21->src[0]->nb[1];
            fused_ok = launch_hc_post_op(runtime, (n_down + 3u) / 4u, 1, 128, h, false);
        } else if (fuse_kind == 19) {
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t nt_p = static_cast<uint32_t>(node->src[1]->ne[1]);
            HcPostOpArgs h;
            h.x = node->src[0]->data; h.gx = node->src[1]->data;
            h.shexp = extra_srcs[0]->data; h.moe = extra_srcs[1]->data;
            h.h_dst = fuse_out->data;
            h.mode = 4u; h.n_embd = n_; h.nt = nt_p;
            h.x_nb1 = node->src[1]->nb[1]; h.sh_nb1 = extra_srcs[0]->nb[1];
            h.mo_nb1 = extra_srcs[1]->nb[1]; h.d_nb1 = fuse_out->nb[1];
            fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false);
        } else if (fuse_kind == 37) {
            const ConvPrefillFuseInfo& ci = conv_pf_infos[unit.conv_pf_idx];
            const ggml_tensor* si = ci.cat_node->src[0];
            const ggml_tensor* qv = ci.cat_node->src[1];
            const ggml_tensor* cf = ci.coef_node;
            const uint32_t nr   = static_cast<uint32_t>(ci.cat_node->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(qv->ne[0]);
            const uint32_t ns   = static_cast<uint32_t>(ci.cat_node->ne[2]);
            const uint64_t sd_nb2 = ci.sd_nb2;
            DecodeFusedOpArgs o;
            o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data; o.p[3] = nullptr;
            o.d[0] = ci.cpy_node->data; o.d[1] = ci.silu_node->data;
            o.op = ci.inplace_s1_dst ? 16u : 17u;
            o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = 1u;
            o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
            o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
            o.s[4] = cf->nb[1]; o.s[5] = sd_nb2;
            o.s[6] = ci.silu_node->nb[1]; o.s[7] = ci.silu_node->nb[2];
            if (ci.inplace_s1_dst) {
                fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
            } else {
                fused_ok = launch_decode_fused_op(runtime, grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, o);
            }
            if (fused_ok && ci.mid_gr) {
                // Execute redirected GET_ROWS -> scratch -> CPY (disjoint from s1/silu_dst!)
                const ggml_tensor* gr = ci.mid_gr;
                const ggml_tensor* mc = ci.mid_cpy;
                const size_t gr_bytes = ggml_nbytes(gr);
                void* tmp_gr = ctx->registry->ensure_scratch(gr_bytes);
                if (!tmp_gr) {
                    fused_ok = false;
                } else {
                    const uint32_t g_nc = static_cast<uint32_t>(gr->src[0]->ne[0]);
                    const uint32_t g_ne10 = static_cast<uint32_t>(gr->src[1]->ne[0]);
                    const uint32_t g_ne11 = static_cast<uint32_t>(gr->src[1]->ne[1]);
                    const uint64_t g_nr64 = static_cast<uint64_t>(gr->src[1]->ne[0]) *
                                            static_cast<uint64_t>(gr->src[1]->ne[1]) *
                                            static_cast<uint64_t>(gr->src[1]->ne[2]);
                    if (g_nr64 > 0xffffffffULL) {
                        fused_ok = false;
                    } else {
                    const uint32_t g_nr = static_cast<uint32_t>(g_nr64);
                    const bool g_v4 = ((g_nc & 3u) == 0 && aligned16(gr->src[0]->data) && aligned16(tmp_gr) &&
                                       ((gr->src[0]->nb[1] | gr->src[0]->nb[2] | gr->src[0]->nb[3] |
                                         gr->nb[1] | gr->nb[2] | gr->nb[3]) & 15u) == 0);
                    const uint32_t col_tiles = g_v4 ? (((g_nc >> 2) + 255u) / 256u) : ((g_nc + 255u) / 256u);
                    ArgBuf ga;
                    ga.ptr(gr->src[0]->data); ga.ptr(gr->src[1]->data); ga.ptr(tmp_gr);
                    ga.u32(g_nc); ga.u32(g_nr); ga.u32(g_ne10); ga.u32(g_ne11); ga.u32(col_tiles);
                    ga.u64(gr->src[1]->nb[0]); ga.u64(gr->src[1]->nb[1]); ga.u64(gr->src[1]->nb[2]);
                    ga.u64(gr->src[0]->nb[1]); ga.u64(gr->src[0]->nb[2]); ga.u64(gr->src[0]->nb[3]);
                    ga.u64(gr->nb[1]); ga.u64(gr->nb[2]); ga.u64(gr->nb[3]);
                    if (!g_v4) ga.u32(static_cast<uint32_t>(kv_type_id(gr->src[0]->type)));
                    fused_ok = launch_args(runtime, g_v4 ? "k_get_rows_f32_v4" : "k_get_rows_generic",
                                           col_tiles * g_nr, 1, 1, 256, 1, 1, ga);
                    if (fused_ok) fused_ok = runtime.barrier();
                    if (fused_ok) {
                        const uint32_t ne_c = static_cast<uint32_t>(ggml_nelements(mc));
                        fused_ok = launch_copy(runtime, tmp_gr, mc->data, ne_c);
                    }
                    }
                }
            }
        } else if (fuse_kind == 20) {
            const ggml_tensor* si = node->src[0];
            const ggml_tensor* qv = node->src[1];
            const ggml_tensor* cf = extra_srcs[0];
            const uint32_t nr = static_cast<uint32_t>(node->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(qv->ne[0]);
            const uint32_t ns = static_cast<uint32_t>(node->ne[2]);
            const uint64_t sd_nb2_20 = (ns == 1u)
                ? (static_cast<uint64_t>(nr) * 12u)
                : ((fuse_out2->ne[0] == static_cast<int64_t>(3u) * nr && fuse_out2->ne[1] == ns) ? fuse_out2->nb[1] : fuse_out2->nb[2]);
            if (nt_c == 1u) {
                DecodeFusedOpArgs o;
                o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data; o.p[3] = nullptr;
                o.d[0] = fuse_out2->data; o.d[1] = fuse_out->data;
                o.op = 15u; o.u[0] = nr; o.u[1] = ns; o.u[2] = 1u;
                o.s[0] = si->nb[0]; o.s[1] = si->nb[1]; o.s[2] = si->nb[2];
                o.s[3] = qv->nb[1]; o.s[4] = qv->nb[2];
                o.s[5] = cf->nb[1];
                o.s[6] = 4u; o.s[7] = 12u; o.s[8] = sd_nb2_20;
                o.s[9] = fuse_out->nb[2];
                fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
            } else {
                DecodeFusedOpArgs o;
                o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data; o.p[3] = nullptr;
                o.d[0] = fuse_out2->data; o.d[1] = fuse_out->data;
                o.op = (fuse_umode != 0) ? 16u : 17u;
                o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = 1u;
                o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
                o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
                o.s[4] = cf->nb[1]; o.s[5] = sd_nb2_20;
                o.s[6] = fuse_out->nb[1]; o.s[7] = fuse_out->nb[2];
                if (fuse_umode != 0) {
                    fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
                } else {
                    fused_ok = launch_decode_fused_op(runtime, grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, o);
                }
            }
        } else if (fuse_kind == 21) {
            kfd_ensure_aos(ctx->registry, node->src[0], true);
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t m_ = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t sn_ = static_cast<uint32_t>(fuse_out->ne[0]);
            if (m_ >= 24u) {
                const ggml_tensor* b21 = node->src[1];
                const PackBLayout lay21 = kfd_compute_pack_b_layout(m_, k_, 1u, 1u);
                int hit_s = -1;
                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                    const auto& pc = ctx->registry->pack_slots[s].cache;
                    if (pc.valid && !pc.is_bf16 && pc.src_ptr == b21->data &&
                        pc.m == m_ && pc.k == k_ && pc.k_pad == lay21.k_pad &&
                        pc.batch2 == 1u && pc.batch3 == 1u &&
                        pc.s_nb1 == b21->nb[1] && pc.s_nb2 == b21->nb[2] && pc.s_nb3 == b21->nb[3]) {
                        hit_s = s; break;
                    }
                }
                void* b_pad_p = nullptr;
                uint64_t b_nb1_eff = lay21.d_nb1;
                int used_s = -1;
                bool ok_b = true;
                if (hit_s >= 0) {
                    auto& sl = ctx->registry->pack_slots[hit_s];
                    sl.cache.lru = ++ctx->registry->pack_lru_clock;
                    if (sl.pin_uses > 0u) --sl.pin_uses;
                    b_pad_p = sl.cache.dst_ptr;
                    b_nb1_eff = sl.cache.d_nb1;
                    used_s = hit_s;
                } else {
                    const int vic = kfd_pick_pack_victim(ctx->registry, -1);
                    const uint64_t pack_b_cap = 512ULL << 20;
                    void* bp = (vic >= 0 && lay21.pbytes <= pack_b_cap)
                        ? ctx->registry->ensure_pack_slot(vic, static_cast<size_t>(lay21.pbytes)) : nullptr;
                    if (!bp) {
                        ok_b = false;
                    } else {
                        if (ctx->registry->pack_slots[vic].in_use) {
                            ok_b = runtime.barrier_flush_only();
                            if (ok_b) ctx->registry->clear_in_use();
                        }
                        if (ok_b) {
                            ok_b = launch_w12_pack_b_pad(
                                       runtime, b21->data, b21->type, bp, false,
                                       m_, k_, lay21.k_pad, 1u, 1u,
                                       b21->nb[1], b21->nb[2], b21->nb[3],
                                       lay21.d_nb1, lay21.d_nb2, lay21.d_nb3, lay21.pbytes)
                                   && runtime.barrier();
                            if (ok_b) {
                                ctx->registry->clear_in_use();
                                const uintptr_t blo = reinterpret_cast<uintptr_t>(b21->data);
                                ctx->registry->pack_slots[vic].cache = {
                                    true, false, b21->data, blo, blo + ggml_nbytes(b21),
                                    m_, k_, lay21.k_pad, 1u, 1u,
                                    b21->nb[1], b21->nb[2], b21->nb[3],
                                    lay21.d_nb1, lay21.d_nb2, lay21.d_nb3,
                                    bp, ++ctx->registry->pack_lru_clock, static_cast<int>(b21->type), false};
                                b_pad_p = bp;
                                used_s = vic;
                            }
                        }
                    }
                }
                if (ok_b && b_pad_p) {
                    if (m_ >= 1024u) {
                        const uint32_t mt = (n_ + 63u) / 64u;
                        const uint32_t nt = (m_ + 127u) / 128u;
                        ArgBuf fa;
                        fa.ptr(node->src[0]->data); fa.ptr(b_pad_p);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                        fa.u32(n_); fa.u32(m_); fa.u32(k_); fa.u32(sn_); fa.u32(nt);
                        fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(node->src[0]->nb[1]); fa.u64(b_nb1_eff);
                        fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                        fused_ok = launch_args(runtime, "k_wmma_64x128_db_hc_down_q8_0", mt * nt, 1, 1, 256, 1, 1, fa);
                    } else {
                        const uint32_t mt64 = (n_ + 63u) / 64u;
                        const uint32_t nt64 = (m_ + 63u) / 64u;
                        uint32_t sk = (mt64 * nt64 <= 12u) ? 8u : 4u;
                        while (sk > 1u && (k_ / sk < 512u || static_cast<uint64_t>(n_) * m_ * sk * 4u > (16ULL << 20))) sk >>= 1;
                        void* scr = ctx->registry->ensure_scratch(static_cast<size_t>(n_) * m_ * sk * 4u);
                        if (scr) {
                            ArgBuf sk_a;
                            sk_a.ptr(node->src[0]->data); sk_a.ptr(b_pad_p); sk_a.ptr(scr);
                            sk_a.u32(n_); sk_a.u32(m_); sk_a.u32(k_); sk_a.u32(nt64); sk_a.u32(sk); sk_a.u32(1u);
                            sk_a.u32(1u); sk_a.u32(1u); sk_a.u32(1u);
                            sk_a.u64(node->src[0]->nb[1]); sk_a.u64(node->src[0]->nb[2]); sk_a.u64(node->src[0]->nb[3]);
                            sk_a.u64(b_nb1_eff); sk_a.u64(lay21.d_nb2); sk_a.u64(lay21.d_nb3);
                            bool ok_sk = launch_args(runtime, "k_wmma_64_sk_q8_0", mt64 * nt64, sk, 1, 128, 1, 1, sk_a)
                                         && runtime.barrier();
                            if (ok_sk) {
                                DecodeFusedOpArgs o;
                                o.p[0] = scr; o.d[0] = fuse_out2->data; o.d[1] = fuse_out->data;
                                o.op = 5u; o.u[0] = n_; o.u[1] = m_; o.u[2] = sn_; o.u[3] = sk;
                                o.f[0] = fuse_f0; o.f[1] = fuse_f1;
                                o.s[0] = fuse_out2->nb[1]; o.s[1] = fuse_out->nb[1];
                                fused_ok = launch_decode_fused_op(runtime, grid_for(static_cast<uint64_t>(n_) * m_, 256u), 1, 1, 256, o);
                            }
                        }
                    }
                    if (fused_ok && used_s >= 0) ctx->registry->pack_slots[used_s].in_use = true;
                }
            } else if (m_ >= 2u && m_ <= 8u) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_); fa.u32(m_); fa.u32(k_); fa.u32(sn_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                fused_ok = launch_args(runtime, "k_sp_hc_down_q8_0_m4_slc",
                                       n_, (m_ + 3u) / 4u, 1, 64, 1, 1, fa);
            } else {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_); fa.u32(k_); fa.u32(sn_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                fa.u64(node->src[0]->nb[1]);
                fused_ok = launch_args(runtime, "k_mv_sk4_p_hc_down_q8_0_slc", n_, 1, 1, 128, 1, 1, fa);
            }
        } else if (fuse_kind == 27) {
            kfd_ensure_aos(ctx->registry, node->src[0], true);
            const uint32_t nh_ = static_cast<uint32_t>(node->src[0]->ne[1] >> 1);
            const uint32_t m_  = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_  = static_cast<uint32_t>(node->src[0]->ne[0]);
            if (m_ >= 2u && m_ <= 8u) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data);
                fa.ptr(fuse_out->data); fa.ptr(fuse_out2->data);
                fa.u32(nh_); fa.u32(m_); fa.u32(k_);
                fa.u32(static_cast<uint32_t>(extra_srcs[0]->ne[0]));
                fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
                fa.u32(f27_beta_first);
                fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                fa.u64(fuse_out->nb[1]); fa.u64(fuse_out2->nb[1]);
                fused_ok = launch_args_static(runtime, "k_mm_gdn_beta_alpha_q8_0_m4_slc",
                                              nh_ * 2u, (m_ + 3u) / 4u, 1, 128, 1, 1, fa);
            } else {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data);
                fa.ptr(fuse_out->data); fa.ptr(fuse_out2->data);
                fa.u32(nh_); fa.u32(k_);
                fa.u32(static_cast<uint32_t>(extra_srcs[0]->ne[0]));
                fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
                fa.u32(f27_beta_first);
                fa.u64(node->src[0]->nb[1]);
                fused_ok = launch_args(runtime, "k_mv_gdn_beta_alpha_q8_0", nh_ * 2u, 1, 1, 128, 1, 1, fa);
            }
        } else if (fuse_kind == 40) {
            const ggml_tensor* ba_in = extra_srcs[0];
            const uint32_t nh_ = static_cast<uint32_t>(ba_in->ne[0] >> 1);
            const uint32_t m_  = static_cast<uint32_t>(ba_in->ne[1]);
            DecodeFusedOpArgs o;
            o.p[0] = ba_in->data; o.p[1] = extra_srcs[1]->data; o.p[2] = extra_srcs[2]->data;
            o.d[0] = fuse_out->data; o.d[1] = fuse_out2->data;
            o.op = 6u; o.u[0] = nh_; o.u[1] = m_;
            o.u[2] = static_cast<uint32_t>(extra_srcs[1]->ne[0]);
            o.u[3] = static_cast<uint32_t>(extra_srcs[2]->ne[0]);
            o.u[4] = f27_beta_first;
            o.s[0] = ba_in->nb[1]; o.s[1] = fuse_out->nb[1]; o.s[2] = fuse_out2->nb[1];
            fused_ok = launch_decode_fused_op(runtime, grid_for(static_cast<uint64_t>(nh_) * m_, 256u), 1, 1, 256, o);
        } else if (fuse_kind == 28) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const ggml_tensor* z = extra_srcs[1];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (unit.pack_bf16_b && ne3_ == 1u) {
                    PackBLayout lb_lay{};
                    void* p_bf16 = nullptr;
                    const int s_bf16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_bf16_b, true, -1,
                                                              unit.pack_elide_f32 ? unit.pack_bf16_uses : 0u, &lb_lay, &p_bf16);
                    if (s_bf16 >= 0) {
                        const bool elide_28 = unit.pack_elide_f32;
                        prepacked_slots[0] = s_bf16;
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = w->data; o.p[2] = z->data;
                        o.d[0] = elide_28 ? nullptr : fuse_out->data; o.d[1] = p_bf16;
                        o.op = 4u;
                        o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = ne2_; o.u[3] = ne3_;
                        o.u[4] = lb_lay.k_pad; o.u[5] = static_cast<uint32_t>(fuse_umode);
                        o.f[0] = op_f32(node, 0);
                        o.s[0] = x->nb[1]; o.s[1] = x->nb[2]; o.s[2] = x->nb[3];
                        o.s[3] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                        o.s[4] = (w->ne[2] > 1 ? w->nb[2] : 0u);
                        o.s[5] = (w->ne[3] > 1 ? w->nb[3] : 0u);
                        o.s[6] = z->nb[1]; o.s[7] = z->nb[2]; o.s[8] = z->nb[3];
                        o.s[9] = fuse_out->nb[1]; o.s[10] = fuse_out->nb[2]; o.s[11] = fuse_out->nb[3];
                        o.s[12] = lb_lay.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, grid_for(rows, 8), 1, 1, 256, o);
                    }
                }
                if (!fused_ok) {
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                    const bool use_r4 = (ne0_ <= 128u) && (rows >= 256ULL);
                    const bool use_nt = (rows * ne0_ * 4ULL) >= (24ULL << 20);
                    RmsNormMulArgs r;
                    r.src = x->data; r.w = w->data; r.aux = z->data; r.dst = fuse_out->data;
                    r.ne0 = ne0_; r.ne1 = ne1_; r.ne2 = ne2_; r.ne3 = ne3_;
                    r.nb1 = x->nb[1]; r.nb2 = x->nb[2]; r.nb3 = x->nb[3];
                    r.w_nb1 = (w->ne[1] > 1 ? w->nb[1] : 0u);
                    r.w_nb2 = (w->ne[2] > 1 ? w->nb[2] : 0u);
                    r.w_nb3 = (w->ne[3] > 1 ? w->nb[3] : 0u);
                    r.a_nb1 = z->nb[1]; r.a_nb2 = z->nb[2]; r.a_nb3 = z->nb[3];
                    r.d_nb1 = fuse_out->nb[1]; r.d_nb2 = fuse_out->nb[2]; r.d_nb3 = fuse_out->nb[3];
                    r.eps = op_f32(node, 0); r.inv_ne0 = 1.0f / static_cast<float>(ne0_);
                    r.m_ne1 = fd_ne1.mul; r.sh_ne1 = fd_ne1.sh; r.m_ne2 = fd_ne2.mul; r.sh_ne2 = fd_ne2.sh;
                    r.flags = static_cast<uint32_t>(fuse_umode);
                    r.mode = use_r4 ? 6u : 7u;
                    r.kfd_slc = use_nt ? 1u : 0u;
                    fused_ok = launch_rms_norm_mul_v4(runtime, grid_for(rows, use_r4 ? 32u : 8u), r);
                }
            }
        } else if (fuse_kind == 0 && node->op == GGML_OP_GLU &&
                   op_i32(node, 0) >= 0 && op_i32(node, 0) < GGML_GLU_OP_COUNT &&
                   ((unit.pack_bf16_b != nullptr) != (unit.pack_f16_b != nullptr))) {
            const bool is_bf = (unit.pack_bf16_b != nullptr);
            const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
            const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
            PackBLayout lay_g{};
            void* p_pad = nullptr;
            const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                  unit.pack_elide_f32 ? p_uses : 0u, &lay_g, &p_pad);
            if (sp >= 0) {
                const bool elide_g = unit.pack_elide_f32;
                prepacked_slots[0] = sp;
                const ggml_tensor* ga = node->src[0];
                const ggml_tensor* gb = node->src[1];
                const uint32_t nc_g = static_cast<uint32_t>(node->ne[0]);
                const uint32_t m_g  = static_cast<uint32_t>(node->ne[1]);
                ArgBuf fa;
                fa.ptr(ga->data); fa.ptr(gb->data); fa.ptr(elide_g ? nullptr : node->data); fa.ptr(p_pad);
                fa.u32(nc_g); fa.u32(lay_g.k_pad); fa.u32(m_g);
                fa.u32(static_cast<uint32_t>(op_i32(node, 0)));
                fa.f32(op_f32(node, 2)); fa.f32(op_f32(node, 3));
                fa.u64(ga->nb[1]); fa.u64(gb->nb[1]); fa.u64(node->nb[1]); fa.u64(lay_g.d_nb1);
                fa.u32(is_bf ? 1u : 0u);
                fused_ok = launch_args(runtime, "k_glu_swiglu_pack",
                                       grid_for(lay_g.k_pad >> 2, 64), grid_for(m_g, 4), 1, 256, 1, 1, fa);
            }
        } else if (fuse_kind == 30) {
            fused_ok = dispatch_conv2d_wmma_direct(runtime, ctx->registry,
                                                   node->src[0], node->src[1], fuse_out,
                                                   op_i32(node, 2), op_i32(node, 3));
        } else if (fuse_kind == 31) {
            const uint32_t IC_ = static_cast<uint32_t>(op_i32(node, 9));
            const uint32_t OC_ = static_cast<uint32_t>(node->src[0]->ne[3] / IC_);
            const uint32_t N_  = static_cast<uint32_t>(node->src[1]->ne[3] / IC_);
            const uint32_t OW_ = static_cast<uint32_t>(node->ne[1]);
            const uint32_t OH_ = static_cast<uint32_t>(node->ne[2]);
            const uint32_t OD_ = static_cast<uint32_t>(node->ne[3] / N_);
            fused_ok = dispatch_conv3d_wmma_direct(runtime, ctx->registry,
                                                   node->src[0], node->src[1], fuse_out,
                                                   IC_, OC_, OW_, OH_, OD_, N_,
                                                   op_i32(node, 3), op_i32(node, 4), op_i32(node, 5));
        } else if (fuse_kind == 57) {
            const ggml_tensor* coef = node->src[1];
            const bool fused_cat = (unit.mc_flags & 2u) != 0u;
            const bool x_tc      = (unit.mc_flags & 4u) != 0u;
            const ggml_tensor* src_t = fused_cat ? unit.mc_x : node->src[0];
            const ggml_tensor* st_in = unit.mc_state_in;
            ggml_tensor* st_out      = unit.mc_state_out;
            const uint32_t nr = static_cast<uint32_t>(coef->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(node->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(node->ne[2]);
            const void* st_in_ptr = st_in ? st_in->data : nullptr;
            bool ok_mc = true;
            if (st_in && ((st_out && ranges_overlap(tensor_range(st_in), tensor_range(st_out))) ||
                          ranges_overlap(tensor_range(st_in), tensor_range(fuse_out)) ||
                          (unit.mc_bounce_ptr && ranges_overlap(tensor_range(st_in), tensor_range(node->src[0]))))) {
                void* st_tmp = ctx->registry->ensure_scratch(ggml_nbytes(st_in));
                if (!st_tmp) {
                    ok_mc = false;
                } else {
                    ok_mc = launch_copy(runtime, st_in->data, st_tmp, static_cast<uint32_t>(ggml_nelements(st_in))) &&
                            runtime.barrier();
                    st_in_ptr = st_tmp;
                }
            }
            if (ok_mc) {
                const uint64_t s_nb1 = fused_cat ? (x_tc ? src_t->nb[1] : src_t->nb[0]) : src_t->nb[1];
                const uint64_t s_nb2 = src_t->nb[2];
                void* conv_dst_ptr = unit.mc_bounce_ptr ? unit.mc_bounce_ptr : fuse_out->data;
                ArgBuf fargs;
                fargs.ptr(src_t->data); fargs.ptr(coef->data); fargs.ptr(conv_dst_ptr);
                fargs.u32(4u); fargs.u32(nr); fargs.u32(nt); fargs.u32(ns);
                fargs.u64(s_nb1); fargs.u64(s_nb2); fargs.u64(coef->nb[1]);
                fargs.u64(fuse_out->nb[1]); fargs.u64(fuse_out->nb[2]);
                fargs.u32(unit.mc_flags);
                fargs.ptr(st_in_ptr);
                fargs.u64(st_in ? st_in->nb[1] : 0u);
                fargs.u64(st_in ? st_in->nb[2] : 0u);
                fargs.ptr(st_out ? st_out->data : nullptr);
                fargs.u64(st_out ? unit.mc_so_nb1 : 0u);
                fargs.u64(st_out ? unit.mc_so_nb2 : 0u);
                const uint32_t gy_mc = (unit.mc_flags & 8u) ? 1u : ((nt + 63u) / 64u);
                fused_ok = launch_args(runtime, "k_mall_ssm_conv_f32_64x64",
                                       (nr + 63u) / 64u, gy_mc, ns, 256, 1, 1, fargs);
                if (fused_ok && unit.mc_bounce_ptr) {
                    fused_ok = runtime.barrier() &&
                               launch_copy(runtime, unit.mc_bounce_ptr, fuse_out->data,
                                           static_cast<uint32_t>(ggml_nelements(fuse_out)));
                }
            }
        } else if (fuse_kind == 58) {
            const ggml_tensor* a1 = node->src[0];
            const ggml_tensor* b1 = node->src[1];
            const ggml_tensor* add_t = unit.sk_add;
            const ggml_tensor* a2 = unit.sk_a2;
            ggml_tensor* dst2 = unit.sk_dst2;
            const uint32_t k_s = static_cast<uint32_t>(a1->ne[0]);
            const uint32_t n_s = static_cast<uint32_t>(a1->ne[1]);
            const uint32_t m_s = static_cast<uint32_t>(b1->ne[1]);
            const uint32_t b2  = static_cast<uint32_t>(b1->ne[2]);
            const uint32_t b3  = static_cast<uint32_t>(b1->ne[3]);
            const uint32_t r2  = b2 / static_cast<uint32_t>(a1->ne[2]);
            const uint32_t r3  = b3 / static_cast<uint32_t>(a1->ne[3]);
            const uint32_t n2  = a2 ? static_cast<uint32_t>(a2->ne[1]) : 0u;
            ArgBuf skargs;
            skargs.ptr(a1->data); skargs.ptr(b1->data); skargs.ptr(fuse_out->data);
            skargs.u32(n_s); skargs.u32(m_s); skargs.u32(k_s);
            skargs.u32(b2); skargs.u32(r2); skargs.u32(r3);
            skargs.u64(a1->nb[1]); skargs.u64(a1->nb[2]); skargs.u64(a1->nb[3]);
            skargs.u64(b1->nb[1]); skargs.u64(b1->nb[2]); skargs.u64(b1->nb[3]);
            skargs.u64(fuse_out->nb[1]); skargs.u64(fuse_out->nb[2]); skargs.u64(fuse_out->nb[3]);
            skargs.ptr(add_t ? add_t->data : nullptr);
            skargs.u64(add_t ? add_t->nb[1] : 0u); skargs.u64(add_t ? add_t->nb[2] : 0u); skargs.u64(add_t ? add_t->nb[3] : 0u);
            skargs.ptr(a2 ? a2->data : nullptr);
            skargs.ptr(dst2 ? dst2->data : nullptr);
            skargs.u32(n2);
            skargs.u64(a2 ? a2->nb[1] : 0u); skargs.u64(a2 ? a2->nb[2] : 0u); skargs.u64(a2 ? a2->nb[3] : 0u);
            skargs.u64(dst2 ? dst2->nb[1] : 0u); skargs.u64(dst2 ? dst2->nb[2] : 0u); skargs.u64(dst2 ? dst2->nb[3] : 0u);
            fused_ok = launch_args_static(runtime, "k_mm_smallk_f32",
                                          grid_for(m_s, 256u), b2 * b3, 1, 256, 1, 1, skargs);
        } else if (fuse_kind == 32) {
            FaSparseOpt fa_sp{unit.fa_sparse_top_k, unit.fa_sparse_base_mask};
            const FaSparseOpt* fa_sp_ptr = (fa_sp.top_k && fa_sp.base_mask) ? &fa_sp : nullptr;
            fused_ok = dispatch_f32_unit(node, extra_srcs[0], fuse_out, fuse_umode,
                                         unit.f32_g_nb1, unit.f32_g_nb2, unit.f32_g_nb3,
                                         unit.f32_d_nb1, unit.f32_d_nb2, unit.f32_d_nb3, fa_sp_ptr);
        } else if (fuse_kind == 10) {
            if (ctx->registry->has_soa_overlap(sw_ag)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_ag->data);
                ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_ag), false);
            }
            if (sw_au != sw_ag && ctx->registry->has_soa_overlap(sw_au)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_au->data);
                ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_au), false);
            }
            const ggml_tensor* b = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(sw_ag->ne[2]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            const uint32_t P_tot = n_slots * n_tokens;
            const uint32_t avg_t_10 = (P_tot + n_experts - 1u) / n_experts;
            const uint32_t b_ne1_10 = static_cast<uint32_t>(b->ne[1]);
            if (kfd_moe_wmma_kquant(sw_ag->type)) {
                // Empirical Strix Halo winners for K-quants (Q4_K, Q5_K, Q6_K):
                //   W12 #04 (unique-B) for avg_t > 32 (Q6_K: avg_t > 64), W12 #03 (direct-gather) otherwise/fallback.
                const bool prefer_04 = (avg_t_10 > 64u);
                const uint32_t tile_bn_04 = 128u;
                if (prefer_04 && b_ne1_10 == 1u) {
                    int hit_slot = -1;
                    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                        const auto& pc = ctx->registry->pack_slots[s].cache;
                        if (pc.valid && !pc.is_bf16 && pc.src_type == static_cast<int>(b->type) &&
                            pc.src_ptr == b->data && pc.m == n_tokens && pc.k == k &&
                            pc.k_pad >= k && (pc.k_pad & 31u) == 0u &&
                            pc.batch2 == 1u && pc.batch3 == 1u &&
                            pc.s_nb1 == b->nb[2] && (pc.d_nb1 & 15u) == 0u) {
                            hit_slot = s;
                            break;
                        }
                    }
                    const void* b_unique_ptr = nullptr;
                    uint64_t b_unique_nb1 = 0u;
                    int used_pack_slot = -1;
                    bool need_pack_b = false;
                    uint32_t pack_k_pad = (k + 63u) & ~63u;
                    uint32_t pack_k_stride = (pack_k_pad + 127u) & ~127u;
                    if ((pack_k_stride & 128u) == 0u) pack_k_stride += 128u;
                    uint64_t pack_d_nb1 = static_cast<uint64_t>(pack_k_stride) * 2u;
                    uint64_t pack_bytes = pack_d_nb1 * n_tokens;
                    bool w12_ready = true;
                    if (hit_slot >= 0) {
                        auto& sl = ctx->registry->pack_slots[hit_slot];
                        sl.cache.lru = ++ctx->registry->pack_lru_clock;
                        if (sl.pin_uses > 0u) --sl.pin_uses;
                        b_unique_ptr = sl.cache.dst_ptr;
                        b_unique_nb1 = sl.cache.d_nb1;
                        used_pack_slot = hit_slot;
                    } else if (((reinterpret_cast<uintptr_t>(b->data) | b->nb[2]) & 15u) == 0u &&
                               pack_bytes <= (512ULL << 20)) {
                        const int victim = kfd_pick_pack_victim(ctx->registry, -1);
                        void* dst_p = (victim >= 0) ? ctx->registry->ensure_pack_slot(victim, static_cast<size_t>(pack_bytes)) : nullptr;
                        if (dst_p) {
                            b_unique_ptr = dst_p;
                            b_unique_nb1 = pack_d_nb1;
                            used_pack_slot = victim;
                            need_pack_b = true;
                        } else {
                            w12_ready = false;
                        }
                    } else {
                        w12_ready = false;
                    }
                    if (w12_ready) {
                        const uint32_t T_max_w12 = (P_tot / tile_bn_04) + std::min(P_tot, n_experts + 1u);
                        const uint32_t n_groups  = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                        const uint64_t meta_sz_w   = 256ULL;
                        const uint64_t pairs_sz_w  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                        const uint64_t desc_sz_w   = (static_cast<uint64_t>(T_max_w12) * 12u + 255ULL) & ~255ULL;
                        const uint64_t hist_sz_w   = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                        const uint64_t meta_tot    = meta_sz_w + pairs_sz_w + desc_sz_w + hist_sz_w;
                        auto& mc = ctx->registry->moe_cache;
                        const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                             mc.ids_ptr == ids->data &&
                                             mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                             mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_04 &&
                                             mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                             meta_tot <= ctx->registry->moe_buf_bytes;
                        void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                            : ctx->registry->ensure_moe_buf(static_cast<size_t>(meta_tot));
                        if (buf) {
                            uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                            uint8_t* p_pairs = p_meta + meta_sz_w;
                            uint8_t* p_desc  = p_pairs + pairs_sz_w;
                            uint8_t* p_hist  = p_desc + desc_sz_w;
                            bool ok_p = true;
                            const bool need_pre_bar = (!ids_hit && ctx->registry->moe_buf_in_use) ||
                                                      (need_pack_b && ctx->registry->pack_slots[used_pack_slot].in_use);
                            if (need_pre_bar) {
                                ok_p = runtime.barrier();
                                if (ok_p) ctx->registry->clear_in_use();
                            }
                            if (ok_p && need_pack_b) {
                                const uint64_t s_nb1_b = b->nb[2];
                                const uint64_t s_nb2_b = s_nb1_b * n_tokens;
                                ok_p = launch_w12_pack_b_pad(
                                    runtime, b->data, b->type, const_cast<void*>(b_unique_ptr), false,
                                    n_tokens, k, pack_k_pad, 1u, 1u,
                                    s_nb1_b, s_nb2_b, s_nb2_b, pack_d_nb1, pack_bytes, pack_bytes, pack_bytes);
                                if (ok_p) {
                                    const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                                    const size_t b_span = std::max<size_t>(ggml_nbytes(b), static_cast<size_t>(n_tokens) * s_nb1_b);
                                    ctx->registry->pack_slots[used_pack_slot].cache = {
                                        true, false, b->data, blo, blo + b_span, n_tokens, k, pack_k_pad, 1u, 1u,
                                        s_nb1_b, s_nb2_b, s_nb2_b, pack_d_nb1, pack_bytes, pack_bytes,
                                        const_cast<void*>(b_unique_ptr), ++ctx->registry->pack_lru_clock,
                                        static_cast<int>(b->type), false};
                                }
                            }
                            if (ok_p && !ids_hit) {
                                ctx->registry->w9a_moe_cache.valid = false;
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
                                        sargs.u32(tile_bn_04); sargs.u32(n_groups);
                                        sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                        ok_p = launch_args(runtime, "k_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                                    }
                                } else {
                                    ArgBuf gargs;
                                    gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                                    gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_04);
                                    gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                                    ok_p = launch_args(runtime, "k_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                                }
                                if (ok_p) {
                                    const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                    mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                          nullptr, 0u, 0u, 0,
                                          n_experts, n_slots, n_tokens, tile_bn_04, k, b_ne1_10,
                                          ids->nb[0], ids->nb[1], 0u, 0u,
                                          p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                                }
                            }
                            if (ok_p && (!ids_hit || need_pack_b)) {
                                ok_p = runtime.barrier();
                                if (ok_p) ctx->registry->clear_in_use();
                            }
                            if (ok_p) {
                                const uint32_t m_tiles = (n + 63u) / 64u;
                                const uint64_t exp_bytes_sw = static_cast<uint64_t>(n) * (sw_ag->nb[1] + sw_au->nb[1]);
                                const uint64_t wbytes_sw = static_cast<uint64_t>(n_experts) * exp_bytes_sw;
                                const bool multi_tile_sw = ((avg_t_10 * 4u >= tile_bn_04 * 3u) && (exp_bytes_sw <= (12ULL << 20))) ||
                                                           ((avg_t_10 >= 24u) && (exp_bytes_sw <= (4ULL << 20)));
                                uint32_t sw_flags = 0u;
                                if (kfd_nt_enabled() && !multi_tile_sw && wbytes_sw > (16ULL << 20) &&
                                    !kfd_is_mall_pinned(sw_ag->data) && !kfd_is_mall_pinned(sw_au->data)) {
                                    sw_flags |= 1u;
                                }
                                ArgBuf wargs;
                                wargs.ptr(sw_ag->data); wargs.ptr(sw_au->data);
                                wargs.ptr(b_unique_ptr); wargs.ptr(fuse_out->data);
                                wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                                wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sw_flags);
                                wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                                wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                                wargs.u64(b_unique_nb1);
                                wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                                char swname[56];
                                std::snprintf(swname, sizeof(swname), "k_moe_swiglu_%u_%s", tile_bn_04, type_suffix(sw_ag->type));
                                fused_ok = launch_args(runtime, swname, m_tiles * T_max_w12, 1, 1, 256, 1, 1, wargs);
                                if (fused_ok) {
                                    ctx->registry->moe_buf_in_use = true;
                                    ctx->registry->pack_slots[used_pack_slot].in_use = true;
                                }
                            }
                        }
                    }
                }
            } else {
            // Empirical Strix Halo winner for Q8_0, BF16, F16, Q4_0: W11 Shared-LDS BK=64 (BN=64 for avg_t<=64, BN=128 for avg_t>64)
            const uint32_t tile_bn = (avg_t_10 > 64u) ? 128u : 64u;
            const uint32_t k_pad = (k + 63u) & ~63u;
            const uint32_t k_stride = k_pad + 64u;
            const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
            const uint32_t T_max = (P_tot / tile_bn) + std::min(P_tot, n_experts);
            const uint64_t meta_sz   = 256ULL;
            const uint64_t pairs_sz  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
            const uint64_t tokpos_sz = pairs_sz;
            const uint64_t desc_sz   = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
            const uint64_t bpad_sz   = static_cast<uint64_t>(P_tot) * d_nb1;
            const uint64_t total_moe_sz = meta_sz + pairs_sz + tokpos_sz + desc_sz + bpad_sz;
            const uint64_t f10_sz_cap = 1024ULL << 20;
            if (total_moe_sz <= f10_sz_cap) {
                const bool moe_bf16 = (sw_ag->type == GGML_TYPE_BF16);
                auto& mc = ctx->registry->moe_cache;
                const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
                const bool ids_hit = mc.valid &&
                                     ((tokpos_sz != 0u) == (mc.p_tokpos != nullptr)) &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz <= ctx->registry->moe_buf_bytes;
                const bool mhit = ids_hit && mc.is_bf16 == moe_bf16 &&
                                  mc.b_ptr == b->data &&
                                  mc.b_type == static_cast<int>(b->type) &&
                                  mc.k == k && mc.b_ne1 == b_ne1_u &&
                                  mc.b_nb1 == b->nb[1] && mc.b_nb2 == b->nb[2];
                void* buf = (mhit || ids_hit) ? static_cast<void*>(mc.p_meta)
                                              : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz));
                if (buf) {
                    uint8_t* p_meta   = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs  = p_meta + meta_sz;
                    uint8_t* p_tokpos = tokpos_sz ? (p_pairs + pairs_sz) : nullptr;
                    uint8_t* p_desc   = p_pairs + pairs_sz + tokpos_sz;
                    uint8_t* p_bpad   = p_desc + desc_sz;
                    bool ok_p = true;
                    if (!mhit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier_flush_only();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = w12_launch_moe_group(runtime, ids, p_meta, p_pairs, p_tokpos, p_desc,
                                                        n_experts, n_slots, n_tokens, tile_bn) && runtime.barrier();
                        }
                        if (ok_p) {
                            ok_p = w12_launch_moe_pack_b(runtime, ctx->registry, b, p_pairs, p_tokpos, p_meta, p_bpad,
                                                         n_tokens, n_slots, k, k_pad, d_nb1, bpad_sz, moe_bf16);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                            mc = {true, moe_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  b->data, blo, blo + ggml_nbytes(b), static_cast<int>(b->type),
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], b->nb[1], b->nb[2],
                                  p_meta, p_pairs, p_desc, p_bpad, p_tokpos, false};
                        }
                    }
                    if (ok_p && !unit.moe_ids_valid) {
                        ArgBuf zargs;
                        zargs.ptr(ids->data); zargs.ptr(p_meta); zargs.ptr(fuse_out->data);
                        zargs.u32(n); zargs.u32(n_slots); zargs.u32(n_tokens); zargs.u32(n_experts);
                        zargs.u64(ids->nb[0]); zargs.u64(ids->nb[1]);
                        zargs.u64(fuse_out->nb[0]); zargs.u64(fuse_out->nb[1]); zargs.u64(fuse_out->nb[2]);
                        ok_p = launch_args(runtime, "k_moe_zero_neg", std::min(P_tot, 80u), 1, 1, 256, 1, 1, zargs);
                    }
                    if (ok_p && !mhit) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 63u) / 64u;
                        const uint64_t exp_bytes_sw = static_cast<uint64_t>(n) * (sw_ag->nb[1] + sw_au->nb[1]);
                        const uint64_t wbytes_sw = static_cast<uint64_t>(n_experts) * exp_bytes_sw;
                        const bool multi_tile_sw = ((avg_t_10 * 4u >= tile_bn * 3u) && (exp_bytes_sw <= (12ULL << 20))) ||
                                                   ((avg_t_10 >= 24u) && (exp_bytes_sw <= (4ULL << 20)));
                        const uint32_t sw_flags = (kfd_nt_enabled() && !multi_tile_sw && wbytes_sw > (16ULL << 20) &&
                                                   !kfd_is_mall_pinned(sw_ag->data) && !kfd_is_mall_pinned(sw_au->data)) ? 1u : 0u;
                        ArgBuf wargs;
                        wargs.ptr(sw_ag->data); wargs.ptr(sw_au->data); wargs.ptr(p_bpad); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sw_flags);
                        wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                        wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                        wargs.u64(d_nb1);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                        char swname[56];
                        std::snprintf(swname, sizeof(swname), "k_wmma_moe_swiglu_%u_%s", tile_bn, type_suffix(sw_ag->type));
                        fused_ok = launch_args(runtime, swname, m_tiles * T_max, 1, 1, 256, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            }
        } else if (fuse_kind == 59) {
            const uint32_t n_  = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t m_  = static_cast<uint32_t>(fuse_out2->ne[1]);
            const uint32_t sn_ = static_cast<uint32_t>(fuse_out->ne[0]);
            DecodeFusedOpArgs o;
            o.p[0] = node->src[0]->data; o.d[0] = fuse_out2->data; o.d[1] = fuse_out->data;
            o.op = 5u; o.u[0] = n_; o.u[1] = m_; o.u[2] = sn_; o.u[3] = 1u;
            o.f[0] = fuse_f0; o.f[1] = fuse_f1;
            o.s[0] = fuse_out2->nb[1]; o.s[1] = fuse_out->nb[1];
            fused_ok = launch_decode_fused_op(runtime, grid_for(static_cast<uint64_t>(n_) * m_, 256u), 1, 1, 256, o);
        } else if (fuse_kind == 36) {
            // Wave-6A Intra-WG Mega-GDN: CONV_STATE_SSM_SILU + L2_NORM(Q,K) + GDN_S128 + STATE_CPY [+ RMS_NORM_MUL_GATE] [+ SIGMOID(beta)]
            const ggml_tensor* cnode = cgraph->nodes[unit.mega_aux_idx];
            const ggml_tensor* conv_si = cnode->src[0];
            const ggml_tensor* qkv_in  = cnode->src[1];
            const ggml_tensor* conv_cf = unit.mega_t0;
            const ggml_tensor* conv_sd = unit.mega_t1;
            const GdnL2Info* l2 = (unit.gdn_l2_idx >= 0) ? &gdn_l2_infos[unit.gdn_l2_idx] : nullptr;
            const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : node->src[0];
            const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : node->src[1];
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* beta_t = unit.mega_beta_raw ? unit.mega_beta_raw : node->src[4];
            const ggml_tensor* state = node->src[5];
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            void* sync_p = ctx->registry->ensure_mega_sync_slot(unit.mega_slot_idx);
            if (sync_p) {
                const uint32_t gdn_umode = (unit.mega_has_ng ? static_cast<uint32_t>(unit.fuse_umode) : 0u) |
                                           (unit.mega_beta_raw ? 2u : 0u);
                ArgBuf fa;
                fa.ptr(conv_si->data); fa.ptr(qkv_in->data); fa.ptr(conv_cf->data); fa.ptr(conv_sd->data);
                fa.ptr(node->src[3]->data); fa.ptr(beta_t->data);
                fa.ptr(state->data); fa.ptr(node->data); fa.ptr(fuse_out->data);
                fa.ptr(sync_p);
                fa.u32(H); fa.u32(neq1); fa.u32(nek1);
                fa.u32(unit.mega_u0); fa.u32(unit.mega_u1); fa.u32(unit.mega_u2);
                fa.u64(conv_si->nb[0]); fa.u64(conv_si->nb[1]); fa.u64(qkv_in->nb[1]); fa.u64(conv_cf->nb[1]);
                fa.u64(node->src[3]->nb[1]); fa.u64(beta_t->nb[1]);
                fa.f32(l2 ? l2->q_eps : 0.0f); fa.f32(l2 ? l2->q_sc : 0.0f);
                fa.f32(l2 ? l2->k_eps : 0.0f); fa.f32(l2 ? l2->k_sc : 0.0f);
                if (unit.mega_has_ng) {
                    const ggml_tensor* nw = unit.mega_t2;
                    const ggml_tensor* nz = unit.mega_t3;
                    const ggml_tensor* nd = unit.mega_t4;
                    fa.ptr(nw->data); fa.ptr(nz->data); fa.ptr(nd->data);
                    fa.u64(nw->ne[1] > 1 ? nw->nb[1] : 0u);
                    fa.u64(nz->nb[1]);
                    fa.u64(nd->nb[1]);
                    fa.f32(unit.mega_f0);
                    fa.u32(gdn_umode);
                } else {
                    fa.ptr(nullptr); fa.ptr(nullptr); fa.ptr(nullptr);
                    fa.u64(0u); fa.u64(0u); fa.u64(0u);
                    fa.f32(0.0f); fa.u32(gdn_umode);
                }
                const bool use_gdn_nt = kfd_gdn_use_nt(state->data);
                const char* gname = use_gdn_nt ? "k_mega_gdn_s128_w4_ovl_nt" : "k_mega_gdn_s128_w4";
                fused_ok = launch_args_static(runtime, gname, H * 4u, 1, 1, 256, 1, 1, fa);
            }
        } else if (fuse_kind == 29) {
            const ggml_tensor* as    = node->src[0];
            const bool f29_mx4_soa = (as->type == GGML_TYPE_MXFP4) &&
                ctx->registry->find_soa_exact(as, static_cast<uint32_t>(as->ne[1]), static_cast<uint32_t>(as->ne[0]));
            if (!f29_mx4_soa && ctx->registry->has_soa_overlap(as)) {
                const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
            }
            const ggml_tensor* b     = node->src[1];
            const ggml_tensor* ids   = node->src[2];
            const ggml_tensor* probs = extra_srcs[0];
            const uint32_t n = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k = static_cast<uint32_t>(as->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(as->ne[2]);
            const uint32_t n_slots   = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
            const uint32_t P_tot = n_slots * n_tokens;
            const bool f29_w10b_q51 = (as->type == GGML_TYPE_Q5_1);
            const uint32_t avg_t_29 = (P_tot + n_experts - 1u) / n_experts;
            const uint32_t tile_bn = f29_w10b_q51 ? 64u : ((avg_t_29 > 64u) ? 128u : 64u);
            const uint32_t k_pad = (k + 63u) & ~63u;
            const uint32_t k_stride = k_pad + 64u;
            const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
            const uint32_t T_max = (P_tot / tile_bn) + std::min(P_tot, n_experts);
            const uint64_t meta_sz   = 256ULL;
            const uint64_t pairs_sz  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
            const uint64_t tokpos_sz = pairs_sz;
            const uint64_t desc_sz   = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
            const uintptr_t out_lo = reinterpret_cast<uintptr_t>(fuse_out->data);
            const uintptr_t out_hi = out_lo + ggml_nbytes(fuse_out);
            auto overlaps_out = [&](const ggml_tensor* t) -> bool {
                if (!t || !t->data) return false;
                const uintptr_t t_lo = reinterpret_cast<uintptr_t>(t->data);
                const uintptr_t t_hi = t_lo + ggml_nbytes(t);
                return t_lo < out_hi && out_lo < t_hi;
            };
            const bool probs_alias = overlaps_out(probs);
            const bool b_alias     = overlaps_out(b);
            const bool ids_alias   = overlaps_out(ids);
            const bool input_alias = probs_alias || b_alias || ids_alias;
            const bool weight_alias = overlaps_out(as) || overlaps_out(node->src[3]);
            const uint32_t b_ne1_29 = static_cast<uint32_t>(b->ne[1]);
            // WAVE-13C: Direct-Reg-A DB WMMA MXFP4 Down+WSum (+ optional ADD_ID bias!)
            if (as->type == GGML_TYPE_MXFP4) {
                const ggml_tensor* bias29 = (extra_cnt >= 2u) ? extra_srcs[1] : nullptr;
                const uint32_t tile_bn_13c = kfd_w13c_tile_bn(avg_t_29, n);
                const uint32_t T_max_13c   = (P_tot / tile_bn_13c) + std::min(P_tot, n_experts + 1u);
                const uint32_t n_groups_13c = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                const uint64_t desc_sz_13c  = (static_cast<uint64_t>(T_max_13c) * 12u + 255ULL) & ~255ULL;
                const uint64_t hist_sz_13c  = (n_groups_13c > 1u) ? ((static_cast<uint64_t>(n_groups_13c) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t probs_sz_13c = probs_alias ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t tot_13c      = meta_sz + pairs_sz + desc_sz_13c + hist_sz_13c + probs_sz_13c;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_13c &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     tot_13c <= ctx->registry->moe_buf_bytes;
                void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                    : ctx->registry->ensure_moe_buf(static_cast<size_t>(tot_13c));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz;
                    uint8_t* p_desc  = p_pairs + pairs_sz;
                    uint8_t* p_hist  = p_desc + desc_sz_13c;
                    uint8_t* p_probs = p_hist + hist_sz_13c;
                    const void* probs_ptr = probs->data;
                    bool ok_p = true;
                    if ((!ids_hit || probs_alias) && ctx->registry->moe_buf_in_use) {
                        ok_p = runtime.barrier_flush_only();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && !ids_hit) {
                        ctx->registry->w9a_moe_cache.valid = false;
                        if (n_groups_13c > 1u) {
                            ArgBuf hargs;
                            hargs.ptr(ids->data); hargs.ptr(p_hist);
                            hargs.u32(n_experts); hargs.u32(n_slots); hargs.u32(n_tokens); hargs.u32(n_groups_13c);
                            hargs.u64(ids->nb[0]); hargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_moe_group_hist", n_groups_13c, 1, 1, 256, 1, 1, hargs) &&
                                   runtime.barrier();
                            if (ok_p) {
                                ArgBuf sargs;
                                sargs.ptr(ids->data); sargs.ptr(p_hist);
                                sargs.ptr(p_meta); sargs.ptr(p_pairs); sargs.ptr(p_desc);
                                sargs.u32(n_experts); sargs.u32(n_slots); sargs.u32(n_tokens);
                                sargs.u32(tile_bn_13c); sargs.u32(n_groups_13c);
                                sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_moe_group_scatter", n_groups_13c, 1, 1, 256, 1, 1, sargs);
                            }
                        } else {
                            ArgBuf gargs;
                            gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                            gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_13c);
                            gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  nullptr, 0u, 0u, -1,
                                  n_experts, n_slots, n_tokens, tile_bn_13c, 0u, 0u,
                                  ids->nb[0], ids->nb[1], 0u, 0u,
                                  p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                        }
                    }
                    if (ok_p && probs_alias) {
                        ok_p = launch_copy(runtime, probs->data, p_probs, P_tot);
                        probs_ptr = p_probs;
                        mc.b_ptr = nullptr; mc.p_bpad = nullptr;
                        if (ok_p) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                    }
                    if (ok_p && !moe_pre_zeroed) {
                        const uint64_t n_elems64 = static_cast<uint64_t>(n) * n_tokens;
                        ok_p = (n_elems64 <= 0xffffffffULL) &&
                               launch_fill_f32(runtime, fuse_out->data, 0.0f, static_cast<uint32_t>(n_elems64));
                    }
                    if (ok_p && (!moe_pre_zeroed || !ids_hit || probs_alias)) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 127u) / 128u;
                        const uint64_t exp_bytes_dn = static_cast<uint64_t>(n) * as->nb[1];
                        const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * exp_bytes_dn;
                        const bool multi_tile_dn = ((avg_t_29 * 4u >= tile_bn_13c * 3u) && (exp_bytes_dn <= (12ULL << 20))) ||
                                                   ((avg_t_29 >= 24u) && (exp_bytes_dn <= (4ULL << 20)));
                        const bool use_lds_mx4 = (tile_bn_13c == 64u) && (b->type == GGML_TYPE_F32) &&
                                                 ((k & 31u) == 0u) && (!bias29 || bias29->nb[0] == 4u) &&
                                                 aligned16(b->data) && ((b->nb[1] | b->nb[2]) & 15u) == 0u;
                        const bool use_nt_dn = kfd_nt_enabled() && !multi_tile_dn && wbytes_dn > (16ULL << 20) && !kfd_is_mall_pinned(as->data);
                        if (use_lds_mx4) {
                            const uint32_t fl = (use_nt_dn ? 1u : 0u) | (f29_mx4_soa ? 16u : 0u)
                                              | ((unit.moe_f16_bridge && ids_hit) ? 32u : 0u);
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.ptr(bias29 ? bias29->data : nullptr); wargs.ptr(nullptr);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(b_ne1_29);
                            wargs.u32(fl); wargs.u32(0u);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                            wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            wargs.u64(bias29 ? bias29->nb[1] : 0u); wargs.u64(0u); wargs.u64(0u);
                            fused_ok = launch_args(runtime, "k_moe_wmma_64_down_wsum_mxfp4", m_tiles * T_max_13c, 1, 1, 256, 1, 1, wargs);
                        } else {
                            const uint32_t dn_flags = (use_nt_dn ? 1u : 0u) | (f29_mx4_soa ? 2u : 0u);
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.ptr(bias29 ? bias29->data : nullptr);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles);
                            wargs.u32(b_ne1_29); wargs.u32(static_cast<uint32_t>(type_code(b->type))); wargs.u32(dn_flags);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                            wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            wargs.u64(bias29 ? bias29->nb[0] : 0u); wargs.u64(bias29 ? bias29->nb[1] : 0u);
                            char f29_name[56];
                            std::snprintf(f29_name, sizeof(f29_name), "k_wmma_moe_%u_down_wsum_mxfp4", tile_bn_13c);
                            fused_ok = launch_args(runtime, f29_name, m_tiles * T_max_13c, 1, 1, 256, 1, 1, wargs);
                        }
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            // Empirical Strix Halo winners for K-quants (Q4_K, Q5_K, Q6_K):
            //   W12 #04 for avg_t > 32 (Q6_K: avg_t > 64) when b is F32, W12 #03 otherwise/fallback.
            if (!fused_ok && !f29_w10b_q51 && !node->src[3] &&
                kfd_moe_wmma_kquant(as->type) && !input_alias && !weight_alias) {
                const bool prefer_04 = (avg_t_29 > 64u);
                const uint32_t tile_bn_04 = 128u;
                if (prefer_04 && b->type == GGML_TYPE_F32) {
                    const uint32_t T_max_w12 = (P_tot / tile_bn_04) + std::min(P_tot, n_experts + 1u);
                    const uint32_t n_groups  = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                    const uint64_t desc_sz_w = (static_cast<uint64_t>(T_max_w12) * 12u + 255ULL) & ~255ULL;
                    const uint64_t hist_sz_w = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                    const uint64_t tot_w12   = meta_sz + pairs_sz + desc_sz_w + hist_sz_w;
                    auto& mc = ctx->registry->moe_cache;
                    const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                         mc.ids_ptr == ids->data &&
                                         mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                         mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_04 &&
                                         mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                         tot_w12 <= ctx->registry->moe_buf_bytes;
                    void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                        : ctx->registry->ensure_moe_buf(static_cast<size_t>(tot_w12));
                    if (buf) {
                        uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                        uint8_t* p_pairs = p_meta + meta_sz;
                        uint8_t* p_desc  = p_pairs + pairs_sz;
                        uint8_t* p_hist  = p_desc + desc_sz_w;
                        bool ok_p = true;
                        if (!ids_hit && ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier_flush_only();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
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
                                    sargs.u32(tile_bn_04); sargs.u32(n_groups);
                                    sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                    ok_p = launch_args(runtime, "k_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                                }
                            } else {
                                ArgBuf gargs;
                                gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                                gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_04);
                                gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                            }
                            if (ok_p) {
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                      nullptr, 0u, 0u, 0,
                                      n_experts, n_slots, n_tokens, tile_bn_04, k, b_ne1_29,
                                      ids->nb[0], ids->nb[1], 0u, 0u,
                                      p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                            }
                        }
                        if (ok_p && !moe_pre_zeroed) {
                            const uint64_t n_elems64 = static_cast<uint64_t>(n) * n_tokens;
                            ok_p = (n_elems64 <= 0xffffffffULL) &&
                                   launch_fill_f32(runtime, fuse_out->data, 0.0f, static_cast<uint32_t>(n_elems64));
                        }
                        if (ok_p && (!moe_pre_zeroed || !ids_hit)) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            const uint32_t m_tiles = (n + 127u) / 128u;
                            const uint64_t exp_bytes_dn = static_cast<uint64_t>(n) * as->nb[1];
                            const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * exp_bytes_dn;
                            const bool multi_tile_dn = ((avg_t_29 * 4u >= tile_bn_04 * 3u) && (exp_bytes_dn <= (12ULL << 20))) ||
                                                       ((avg_t_29 >= 24u) && (exp_bytes_dn <= (4ULL << 20)));
                            const uint32_t dn_flags =
                                (kfd_nt_enabled() && !multi_tile_dn && wbytes_dn > (16ULL << 20) && !kfd_is_mall_pinned(as->data)) ? 1u : 0u;
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs->data); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(b_ne1_29); wargs.u32(dn_flags);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                            wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            char f29_name[56];
                            std::snprintf(f29_name, sizeof(f29_name), "k_moe_down_wsum_%u_%s", tile_bn_04, type_suffix(as->type));
                            fused_ok = launch_args(runtime, f29_name, m_tiles * T_max_w12, 1, 1, 256, 1, 1, wargs);
                            if (fused_ok) ctx->registry->moe_buf_in_use = true;
                        }
                    }
                }
            }
            const uint64_t bpad_sz  = (static_cast<uint64_t>(P_tot) * d_nb1 + 255ULL) & ~255ULL;
            const uint64_t probs_sz = probs_alias ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
            const uint64_t total_moe_sz = meta_sz + pairs_sz + tokpos_sz + desc_sz + bpad_sz + probs_sz;
            const uint64_t f29_sz_cap = 1024ULL << 20;
            if (!fused_ok && !weight_alias && !kfd_moe_wmma_kquant(as->type) && total_moe_sz <= f29_sz_cap) {
                const bool moe_bf16 = (as->type == GGML_TYPE_BF16);
                auto& mc = ctx->registry->moe_cache;
                const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
                const bool ids_hit = mc.valid &&
                                     ((tokpos_sz != 0u) == (mc.p_tokpos != nullptr)) &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz <= ctx->registry->moe_buf_bytes;
                const bool mhit = ids_hit && mc.is_bf16 == moe_bf16 &&
                                  mc.b_ptr == b->data &&
                                  mc.b_type == static_cast<int>(b->type) &&
                                  mc.k == k && mc.b_ne1 == b_ne1_u &&
                                  mc.b_nb1 == b->nb[1] && mc.b_nb2 == b->nb[2];
                void* buf = (mhit || ids_hit) ? static_cast<void*>(mc.p_meta)
                                              : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz));
                if (buf) {
                    uint8_t* p_meta   = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs  = p_meta + meta_sz;
                    uint8_t* p_tokpos = tokpos_sz ? (p_pairs + pairs_sz) : nullptr;
                    uint8_t* p_desc   = p_pairs + pairs_sz + tokpos_sz;
                    uint8_t* p_bpad   = p_desc + desc_sz;
                    bool ok_p = true;
                    if (!mhit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier_flush_only();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = w12_launch_moe_group(runtime, ids, p_meta, p_pairs, p_tokpos, p_desc,
                                                        n_experts, n_slots, n_tokens, tile_bn) && runtime.barrier();
                        }
                        if (ok_p) {
                            ok_p = w12_launch_moe_pack_b(runtime, ctx->registry, b, p_pairs, p_tokpos, p_meta, p_bpad,
                                                         n_tokens, n_slots, k, k_pad, d_nb1, bpad_sz, moe_bf16);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                            mc = {true, moe_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  b->data, blo, blo + ggml_nbytes(b), static_cast<int>(b->type),
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], b->nb[1], b->nb[2],
                                  p_meta, p_pairs, p_desc, p_bpad, p_tokpos, false};
                        }
                    }
                    uint8_t* p_probs = p_bpad + bpad_sz;
                    const void* probs_ptr = probs->data;
                    if (ok_p && probs_alias) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier_flush_only();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            ok_p = launch_copy(runtime, probs->data, p_probs, P_tot);
                            probs_ptr = p_probs;
                        }
                    }
                    if (ok_p && input_alias) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && !moe_pre_zeroed) {
                        const uint64_t n_elems64 = static_cast<uint64_t>(n) * n_tokens;
                        ok_p = (n_elems64 <= 0xffffffffULL) &&
                               launch_fill_f32(runtime, fuse_out->data, 0.0f, static_cast<uint32_t>(n_elems64));
                    }
                    if (ok_p && (!moe_pre_zeroed || !mhit || probs_alias)) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        (void)f29_w10b_q51;
                        const uint32_t m_tiles = (tile_bn >= 64u) ? ((n + 127u) / 128u) : ((n + 63u) / 64u);
                        const uint64_t exp_bytes_dn = static_cast<uint64_t>(n) * as->nb[1];
                        const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * exp_bytes_dn;
                        const bool multi_tile_dn = ((avg_t_29 * 4u >= tile_bn * 3u) && (exp_bytes_dn <= (12ULL << 20))) ||
                                                   ((avg_t_29 >= 24u) && (exp_bytes_dn <= (4ULL << 20)));
                        const uint32_t dn_flags = (kfd_nt_enabled() && !multi_tile_dn && wbytes_dn > (16ULL << 20) &&
                                                   !kfd_is_mall_pinned(as->data)) ? 1u : 0u;
                        {
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(p_bpad); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(dn_flags);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]); wargs.u64(d_nb1);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            char f29_name[56];
                            std::snprintf(f29_name, sizeof(f29_name), "k_wmma_moe_%u_down_wsum_%s", tile_bn, type_suffix(as->type));
                            fused_ok = launch_args(runtime, f29_name, m_tiles * T_max, 1, 1, 256, 1, 1, wargs);
                        }
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
        } else if (fuse_kind == FK_MOE_GLU) {
            // Unified Universal MoE Gate+Up+(Bias)+ALL-7 GLU (ALL 20 quants: M=1, M=2..8 dedup, M>=8 WMMA)
            const ggml_tensor* b   = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const ggml_tensor* bg  = unit.moe_bg;
            const ggml_tensor* bu  = unit.moe_bu;
            const uint32_t n         = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t k         = static_cast<uint32_t>(sw_ag->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(sw_ag->ne[2]);
            const uint32_t n_slots   = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
            const void* ag_ptr = static_cast<const uint8_t*>(sw_ag->data) + unit.moe_ag_off;
            const void* au_ptr = static_cast<const uint8_t*>(sw_au->data) + unit.moe_au_off;
            const void* bg_ptr = bg ? (static_cast<const uint8_t*>(bg->data) + unit.moe_bg_off) : nullptr;
            const void* bu_ptr = bu ? (static_cast<const uint8_t*>(bu->data) + unit.moe_bu_off) : nullptr;
            const bool is_ext15 = moe_is_ext15_type(sw_ag->type);
            if (!unit.moe_use_wmma) {
                const bool glu_ded_m1 = moe_has_ded_glu_m1_wmma(sw_ag->type);
                const bool glu_ded_m4 = moe_has_ded_glu_m4(sw_ag->type);
                const bool moe_m14_soa_tp = glu_ded_m1 && KfdRegistry::soa_type_ok(sw_ag->type);
                const uint32_t p_rows_g = KfdRegistry::soa_panel_rows(sw_ag->type);
                const bool ag_off_ok = (sw_ag->nb[1] > 0u) && ((unit.moe_ag_off % (p_rows_g * sw_ag->nb[1])) == 0u);
                const bool au_off_ok = (sw_au->nb[1] > 0u) && ((unit.moe_au_off % (p_rows_g * sw_au->nb[1])) == 0u);
                const bool glu_soa = moe_m14_soa_tp && (n & (p_rows_g - 1u)) == 0u && ag_off_ok && au_off_ok &&
                                     ctx->registry->find_soa_exact(sw_ag, static_cast<uint32_t>(sw_ag->ne[1]), k) &&
                                     ctx->registry->find_soa_exact(sw_au, static_cast<uint32_t>(sw_au->ne[1]), k);
                if (!glu_soa) {
                    if (ctx->registry->has_soa_overlap(sw_ag)) {
                        const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_ag->data);
                        ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_ag), false);
                    }
                    if (sw_au != sw_ag && ctx->registry->has_soa_overlap(sw_au)) {
                        const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_au->data);
                        ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_au), false);
                    }
                }
                const size_t wbytes = static_cast<size_t>(n) * n_slots * (sw_ag->nb[1] + sw_au->nb[1]);
                const uint32_t gy_g = (n_tokens + 3u) / 4u;
                const bool slc = (n_tokens == 1u)
                    ? kfd_use_nt_for(wbytes, sw_ag->data)
                    : (!(gy_g > 1u && wbytes * n_tokens <= (24ULL << 20)) &&
                       kfd_nt_enabled() && (kfd_use_slc_m4(wbytes * n_tokens, sw_ag->data) ||
                                            ((ggml_nbytes(sw_ag) + (sw_au != sw_ag ? ggml_nbytes(sw_au) : 0u)) > (32ULL << 20) &&
                                             !kfd_is_mall_pinned(sw_ag->data))));
                const uint32_t kfd_slc_val = (slc ? 1u : 0u) | (glu_soa ? 2u : 0u);
                char kn[64];
                if (n_tokens == 1u) {
                    if (glu_ded_m1) std::snprintf(kn, sizeof(kn), "k_moe_glu_m1_%s", type_suffix(sw_ag->type));
                    else std::snprintf(kn, sizeof(kn), "k_moe_glu_m1_rare");
                    ArgBuf a;
                    a.ptr(ag_ptr); a.ptr(au_ptr); a.ptr(b->data); a.ptr(fuse_out->data);
                    a.ptr(ids->data); a.ptr(bg_ptr); a.ptr(bu_ptr);
                    a.u32(n); a.u32(k); a.u32(n_slots); a.u32(static_cast<uint32_t>(b->ne[1]));
                    a.u32(unit.moe_glu_op); a.f32(fuse_f0); a.f32(fuse_f1);
                    a.u64(ids->nb[0]);
                    a.u64(sw_ag->nb[1]); a.u64(sw_ag->nb[2]);
                    a.u64(sw_au->nb[1]); a.u64(sw_au->nb[2]);
                    a.u64(b->nb[1]); a.u64(fuse_out->nb[0]); a.u64(fuse_out->nb[1]);
                    a.u64(bg ? bg->nb[1] : 0u); a.u64(bu ? bu->nb[1] : 0u);
                    a.u32(kfd_slc_val);
                    if (!glu_ded_m1) a.u32(static_cast<uint32_t>(kv_type_id(sw_ag->type)));
                    if (!glu_ded_m1 || is_ext15) {
                        fused_ok = launch_args(runtime, kn, grid_for(n, 4u), n_slots, 1, 64, 1, 1, a);
                    } else {
                        const uint32_t r_groups = (sw_ag->type == GGML_TYPE_Q8_0) ? ((n + 3u) >> 2) : ((n + 1u) >> 1);
                        const uint64_t waves = static_cast<uint64_t>(r_groups) * n_slots;
                        fused_ok = launch_args(runtime, kn, grid_for(waves, 2u), 1, 1, 64, 1, 1, a);
                    }
                } else if (glu_ded_m4) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    if (tbuf) {
                        const bool use_u32 = is_ext15 || (sw_ag->type == GGML_TYPE_Q4_0);
                        std::snprintf(kn, sizeof(kn), "k_moe_glu_m4_%s", type_suffix(sw_ag->type));
                        ArgBuf a;
                        a.ptr(ag_ptr); a.ptr(au_ptr); a.ptr(b->data); a.ptr(fuse_out->data);
                        a.ptr(tbuf); a.ptr(bg_ptr); a.ptr(bu_ptr);
                        a.u32(n); a.u32(k); a.u32(static_cast<uint32_t>(b->ne[1]));
                        a.u32(unit.moe_glu_op); a.f32(fuse_f0); a.f32(fuse_f1);
                        if (use_u32) {
                            a.u32(static_cast<uint32_t>(sw_ag->nb[1])); a.u64(sw_ag->nb[2]);
                            a.u32(static_cast<uint32_t>(sw_au->nb[1])); a.u64(sw_au->nb[2]);
                            a.u32(static_cast<uint32_t>(b->nb[1])); a.u32(static_cast<uint32_t>(b->nb[2]));
                            a.u32(static_cast<uint32_t>(fuse_out->nb[1])); a.u32(static_cast<uint32_t>(fuse_out->nb[2]));
                            a.u32(bg ? static_cast<uint32_t>(bg->nb[1]) : 0u); a.u32(bu ? static_cast<uint32_t>(bu->nb[1]) : 0u);
                        } else {
                            a.u64(sw_ag->nb[1]); a.u64(sw_ag->nb[2]);
                            a.u64(sw_au->nb[1]); a.u64(sw_au->nb[2]);
                            a.u64(b->nb[1]); a.u64(b->nb[2]);
                            a.u64(fuse_out->nb[0]); a.u64(fuse_out->nb[1]); a.u64(fuse_out->nb[2]);
                            a.u64(bg ? bg->nb[1] : 0u); a.u64(bu ? bu->nb[1] : 0u);
                        }
                        a.u32(kfd_slc_val);
                        fused_ok = launch_args(runtime, kn, grid_for(n, 4u), n_slots * n_tokens, 1,
                                               use_u32 ? 64 : 128, 1, 1, a);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                } else if ((sw_ag->type == GGML_TYPE_Q5_K || sw_ag->type == GGML_TYPE_Q6_K) &&
                           n_tokens >= 2u && n_tokens <= 16u && n_slots * n_tokens <= 256u &&
                           fuse_out->nb[0] == 4u) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    if (tbuf) {
                        std::snprintf(kn, sizeof(kn), "k_moe_glu_m1_%s", type_suffix(sw_ag->type));
                        ArgBuf a;
                        a.ptr(ag_ptr); a.ptr(au_ptr);
                        a.ptr(b->data); a.ptr(fuse_out->data); a.ptr(tbuf);
                        a.ptr(bg_ptr); a.ptr(bu_ptr);
                        a.u32(n); a.u32(k); a.u32(n_slots); a.u32(static_cast<uint32_t>(b->ne[1]));
                        a.u32(unit.moe_glu_op); a.f32(fuse_f0); a.f32(fuse_f1);
                        a.u64(b->nb[2]);
                        a.u64(sw_ag->nb[1]); a.u64(sw_ag->nb[2]);
                        a.u64(sw_au->nb[1]); a.u64(sw_au->nb[2]);
                        a.u64(b->nb[1]); a.u64(fuse_out->nb[2]); a.u64(fuse_out->nb[1]);
                        a.u64(bg ? bg->nb[1] : 0u); a.u64(bu ? bu->nb[1] : 0u);
                        a.u32(kfd_slc_val | 4u);
                        fused_ok = launch_args(runtime, kn, grid_for(n, 4u), n_slots * n_tokens, 1, 64, 1, 1, a);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                } else {
                    if (glu_ded_m1) std::snprintf(kn, sizeof(kn), "k_moe_glu_m1_%s", type_suffix(sw_ag->type));
                    else std::snprintf(kn, sizeof(kn), "k_moe_glu_m1_rare");
                    fused_ok = true;
                    for (uint32_t tok = 0u; tok < n_tokens; ++tok) {
                        ArgBuf a;
                        a.ptr(ag_ptr); a.ptr(au_ptr);
                        a.ptr(static_cast<const uint8_t*>(b->data) + static_cast<size_t>(tok) * b->nb[2]);
                        a.ptr(static_cast<uint8_t*>(fuse_out->data) + static_cast<size_t>(tok) * fuse_out->nb[2]);
                        a.ptr(static_cast<const uint8_t*>(ids->data) + static_cast<size_t>(tok) * ids->nb[1]);
                        a.ptr(bg_ptr); a.ptr(bu_ptr);
                        a.u32(n); a.u32(k); a.u32(n_slots); a.u32(static_cast<uint32_t>(b->ne[1]));
                        a.u32(unit.moe_glu_op); a.f32(fuse_f0); a.f32(fuse_f1);
                        a.u64(ids->nb[0]);
                        a.u64(sw_ag->nb[1]); a.u64(sw_ag->nb[2]);
                        a.u64(sw_au->nb[1]); a.u64(sw_au->nb[2]);
                        a.u64(b->nb[1]); a.u64(fuse_out->nb[0]); a.u64(fuse_out->nb[1]);
                        a.u64(bg ? bg->nb[1] : 0u); a.u64(bu ? bu->nb[1] : 0u);
                        a.u32(kfd_slc_val);
                        if (!glu_ded_m1) a.u32(static_cast<uint32_t>(kv_type_id(sw_ag->type)));
                        if (!glu_ded_m1 || is_ext15) {
                            if (!launch_args(runtime, kn, grid_for(n, 4u), n_slots, 1, 64, 1, 1, a)) { fused_ok = false; break; }
                        } else {
                            const uint32_t r_groups = (sw_ag->type == GGML_TYPE_Q8_0) ? ((n + 3u) >> 2) : ((n + 1u) >> 1);
                            const uint64_t waves = static_cast<uint64_t>(r_groups) * n_slots;
                            if (!launch_args(runtime, kn, grid_for(waves, 2u), 1, 1, 64, 1, 1, a)) { fused_ok = false; break; }
                        }
                    }
                }
            } else {
                const uint32_t P_tot     = n_slots * n_tokens;
                const uint32_t tile_bn   = 64u;
                const uint32_t b_ne1_u   = static_cast<uint32_t>(b->ne[1]);
                const uint32_t pack_k_pad = (k + 63u) & ~63u;
                uint32_t pack_k_stride = (pack_k_pad + 127u) & ~127u;
                if ((pack_k_stride & 128u) == 0u) pack_k_stride += 128u;
                const uint64_t pack_d_nb1 = static_cast<uint64_t>(pack_k_stride) * 2u;
                const uint64_t pack_bytes = pack_d_nb1 * n_tokens;
                const void* b_f16_ptr = nullptr;
                uint64_t b_f16_nb1 = 0u;
                int used_pack_slot = -1;
                bool need_pack_uniq = false, b_is_unique = false;
                if (b_ne1_u == 1u) {
                    int hit_slot = -1;
                    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                        const auto& pc = ctx->registry->pack_slots[s].cache;
                        if (pc.valid && !pc.is_bf16 && pc.src_type == static_cast<int>(b->type) &&
                            pc.src_ptr == b->data && pc.m == n_tokens && pc.k == k &&
                            pc.k_pad >= k && (pc.k_pad & 31u) == 0u &&
                            pc.batch2 == 1u && pc.batch3 == 1u &&
                            pc.s_nb1 == b->nb[2] && (pc.d_nb1 & 15u) == 0u) {
                            hit_slot = s; break;
                        }
                    }
                    if (hit_slot >= 0) {
                        auto& sl = ctx->registry->pack_slots[hit_slot];
                        sl.cache.lru = ++ctx->registry->pack_lru_clock;
                        if (sl.pin_uses > 0u) --sl.pin_uses;
                        b_f16_ptr = sl.cache.dst_ptr; b_f16_nb1 = sl.cache.d_nb1;
                        used_pack_slot = hit_slot; b_is_unique = true;
                    } else if (((reinterpret_cast<uintptr_t>(b->data) | b->nb[2]) & 15u) == 0u &&
                               pack_bytes <= (512ULL << 20)) {
                        const int victim = kfd_pick_pack_victim(ctx->registry, -1);
                        void* dst_p = (victim >= 0) ? ctx->registry->ensure_pack_slot(victim, static_cast<size_t>(pack_bytes)) : nullptr;
                        if (dst_p) {
                            b_f16_ptr = dst_p; b_f16_nb1 = pack_d_nb1;
                            used_pack_slot = victim; need_pack_uniq = true; b_is_unique = true;
                        }
                    }
                }
                const uint32_t T_max    = (P_tot / tile_bn) + std::min(P_tot, n_experts + 1u);
                const uint32_t n_groups = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                const uint64_t meta_sz  = 256ULL;
                const uint64_t pairs_sz = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                const uint64_t desc_sz  = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
                const uint64_t hist_sz  = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint32_t bpad_stride = pack_k_pad + 64u;
                const uint64_t bpad_nb1 = static_cast<uint64_t>(bpad_stride) * 2u;
                const uint64_t bpad_sz  = b_is_unique ? 0ULL : (static_cast<uint64_t>(P_tot) * bpad_nb1);
                const uint64_t tot_sz   = meta_sz + pairs_sz + desc_sz + hist_sz + bpad_sz;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     tot_sz <= ctx->registry->moe_buf_bytes;
                void* buf = (ids_hit && b_is_unique) ? static_cast<void*>(mc.p_meta)
                                                     : ctx->registry->ensure_moe_buf(static_cast<size_t>(tot_sz));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz;
                    uint8_t* p_desc  = p_pairs + pairs_sz;
                    uint8_t* p_hist  = p_desc + desc_sz;
                    uint8_t* p_bpad  = p_hist + hist_sz;
                    bool ok_p = true;
                    const bool need_pre_bar = ((!ids_hit || !b_is_unique) && ctx->registry->moe_buf_in_use) ||
                                              (need_pack_uniq && ctx->registry->pack_slots[used_pack_slot].in_use);
                    if (need_pre_bar) {
                        ok_p = runtime.barrier_flush_only();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && need_pack_uniq) {
                        const uint64_t s_nb1_b = b->nb[2], s_nb2_b = s_nb1_b * n_tokens;
                        ok_p = launch_w12_pack_b_pad(
                            runtime, b->data, b->type, const_cast<void*>(b_f16_ptr), false,
                            n_tokens, k, pack_k_pad, 1u, 1u,
                            s_nb1_b, s_nb2_b, s_nb2_b, pack_d_nb1, pack_bytes, pack_bytes, pack_bytes);
                        if (ok_p) {
                            const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                            const size_t b_span = std::max<size_t>(ggml_nbytes(b), static_cast<size_t>(n_tokens) * s_nb1_b);
                            ctx->registry->pack_slots[used_pack_slot].cache = {
                                true, false, b->data, blo, blo + b_span, n_tokens, k, pack_k_pad, 1u, 1u,
                                s_nb1_b, s_nb2_b, s_nb2_b, pack_d_nb1, pack_bytes, pack_bytes,
                                const_cast<void*>(b_f16_ptr), ++ctx->registry->pack_lru_clock,
                                static_cast<int>(b->type), false};
                        }
                    }
                    if (ok_p && (!ids_hit || !b_is_unique)) {
                        ctx->registry->w9a_moe_cache.valid = false;
                        if (!ids_hit) {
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
                        }
                        if (ok_p && !b_is_unique) {
                            ok_p = runtime.barrier();
                            if (ok_p) {
                                ok_p = w12_launch_moe_pack_b(runtime, ctx->registry, b, p_pairs, nullptr, p_meta, p_bpad,
                                                             n_tokens, n_slots, k, pack_k_pad, bpad_nb1, bpad_sz, false);
                                b_f16_ptr = p_bpad; b_f16_nb1 = bpad_nb1;
                            }
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  nullptr, 0u, 0u, 0,
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], 0u, 0u,
                                  p_meta, p_pairs, p_desc, b_is_unique ? nullptr : p_bpad, nullptr, true};
                        }
                    }
                    if (ok_p && (!ids_hit || need_pack_uniq || !b_is_unique)) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 63u) / 64u;
                        const uint64_t exp_bytes_sw = static_cast<uint64_t>(n) * (sw_ag->nb[1] + sw_au->nb[1]);
                        const uint64_t wbytes_sw = static_cast<uint64_t>(n_experts) * exp_bytes_sw;
                        const uint32_t avg_t_glu = (n_experts > 0u) ? ((P_tot + n_experts - 1u) / n_experts) : 0u;
                        const bool multi_tile_sw = ((avg_t_glu * 4u >= tile_bn * 3u) && (exp_bytes_sw <= (12ULL << 20))) ||
                                                   ((avg_t_glu >= 24u) && (exp_bytes_sw <= (4ULL << 20)));
                        uint32_t fl = (b_is_unique ? 4u : 0u) | (unit.moe_f16_bridge ? 32u : 0u);
                        if (kfd_nt_enabled() && !multi_tile_sw && wbytes_sw > (16ULL << 20) &&
                            !kfd_is_mall_pinned(sw_ag->data) && !kfd_is_mall_pinned(sw_au->data)) fl |= 1u;
                        const uint32_t p_rows_w = KfdRegistry::soa_panel_rows(sw_ag->type);
                        const bool ag_off_ok = (sw_ag->nb[1] > 0u) && ((unit.moe_ag_off % (p_rows_w * sw_ag->nb[1])) == 0u);
                        const bool au_off_ok = (sw_au->nb[1] > 0u) && ((unit.moe_au_off % (p_rows_w * sw_au->nb[1])) == 0u);
                        const bool glu_wmma_ded = moe_has_ded_glu_m1_wmma(sw_ag->type);
                        bool ag_soa = glu_wmma_ded && ((n & (p_rows_w - 1u)) == 0u) && ag_off_ok &&
                                      KfdRegistry::soa_type_ok(sw_ag->type) &&
                                      ctx->registry->find_soa_exact(sw_ag, static_cast<uint32_t>(sw_ag->ne[1]), k);
                        bool au_soa = glu_wmma_ded && ((n & (p_rows_w - 1u)) == 0u) && au_off_ok &&
                                      KfdRegistry::soa_type_ok(sw_au->type) &&
                                      ctx->registry->find_soa_exact(sw_au, static_cast<uint32_t>(sw_au->ne[1]), k);
                        if (ag_soa && au_soa) {
                            fl |= 16u;
                        } else {
                            if (ctx->registry->has_soa_overlap(sw_ag)) {
                                const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_ag->data);
                                ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_ag), false);
                            }
                            if (ctx->registry->has_soa_overlap(sw_au)) {
                                const uintptr_t alo = reinterpret_cast<uintptr_t>(sw_au->data);
                                ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(sw_au), false);
                            }
                        }
                        ArgBuf wargs;
                        wargs.ptr(ag_ptr); wargs.ptr(au_ptr); wargs.ptr(b_f16_ptr); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.ptr(bg_ptr); wargs.ptr(bu_ptr);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(fl);
                        wargs.u32(unit.moe_glu_op); wargs.f32(fuse_f0); wargs.f32(fuse_f1);
                        wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                        wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                        wargs.u64(b_f16_nb1);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                        wargs.u64(bg ? bg->nb[1] : 0u); wargs.u64(bu ? bu->nb[1] : 0u);
                        char kn[64];
                        if (glu_wmma_ded) {
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_glu_%s", type_suffix(sw_ag->type));
                        } else {
                            wargs.u32(static_cast<uint32_t>(kv_type_id(sw_ag->type)));
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_glu_rare");
                        }
                        const uint32_t bx = 256u;
                        fused_ok = launch_args(runtime, kn, m_tiles * T_max, 1, 1, bx, 1, 1, wargs);
                        if (fused_ok) {
                            ctx->registry->moe_buf_in_use = true;
                            if (used_pack_slot >= 0) ctx->registry->pack_slots[used_pack_slot].in_use = true;
                        }
                    }
                }
            }
        } else if (fuse_kind == FK_MOE_DOWN) {
            // Unified Universal MoE Down+(Bias)+(Scale)+Probs+WSum (ALL 20 quants: M=1, M=2..8 dedup, M>=8 WMMA)
            const ggml_tensor* as    = node->src[0];
            const ggml_tensor* b     = node->src[1];
            const ggml_tensor* ids   = node->src[2];
            const ggml_tensor* sa    = node->src[3];
            const ggml_tensor* probs = extra_srcs[0];
            const ggml_tensor* bd    = unit.moe_bd;
            const uint32_t n         = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k         = static_cast<uint32_t>(as->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(as->ne[2]);
            const uint32_t ns        = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t nt        = static_cast<uint32_t>(ids->ne[1]);
            uint32_t sa_m = 0u;
            if (sa) {
                const bool pce = sa->ne[0] == as->ne[1] && sa->ne[1] == as->ne[2] &&
                                 sa->ne[2] == 1 && sa->ne[3] == 1;
                if (pce) sa_m = 3u;
                else if (ggml_nelements(sa) == as->ne[2]) sa_m = 2u;
                else sa_m = 1u;
            }
            if (!unit.moe_use_wmma) {
                const bool dn_ded_m1 = moe_has_ded_dn_m1_wmma(as->type);
                const bool dn_ded_m4 = moe_has_ded_dn_m4(as->type);
                const bool moe_m14_soa_tp = dn_ded_m1 && KfdRegistry::soa_type_ok(as->type);
                const bool down_soa = moe_m14_soa_tp && ctx->registry->find_soa_exact(as, n, k);
                if (!down_soa && ctx->registry->has_soa_overlap(as)) {
                    const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                    ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
                }
                const size_t wbytes = static_cast<size_t>(n) * ns * as->nb[1];
                const uint32_t gy_d = (nt + 3u) / 4u;
                const bool slc = (nt == 1u)
                    ? kfd_use_nt_for(wbytes, as->data)
                    : (!(gy_d > 1u && wbytes * nt <= (24ULL << 20)) &&
                       kfd_nt_enabled() && (kfd_use_slc_m4(wbytes * nt, as->data) ||
                                            (ggml_nbytes(as) > (32ULL << 20) && !kfd_is_mall_pinned(as->data))));
                const uint32_t kfd_slc_val = (slc ? 1u : 0u) | (down_soa ? 2u : 0u);
                char kn[64];
                if (nt == 1u) {
                    const void* b_ptr     = b->data;
                    uint64_t b_nb1        = b->nb[1];
                    const void* ids_ptr   = ids->data;
                    const void* probs_ptr = probs->data;
                    uint64_t ids_nb0      = ids->nb[0];
                    bool used_mb44        = false;
                    if (copy_moe_m1_alias(fuse_out, b, ids, probs, ns, b_ptr, b_nb1, ids_ptr, ids_nb0, probs_ptr, used_mb44)) {
                        if (dn_ded_m1) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
                        else std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_rare");
                        ArgBuf a;
                        a.ptr(as->data); a.ptr(b_ptr); a.ptr(probs_ptr); a.ptr(fuse_out->data);
                        a.ptr(ids_ptr); a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                        a.u32(n); a.u32(k); a.u32(ns); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                        a.u64(ids_nb0); a.u64(as->nb[1]); a.u64(as->nb[2]);
                        a.u64(b_nb1); a.u64(fuse_out->nb[0]);
                        a.u64(bd ? bd->nb[1] : 0u);
                        a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                        a.u32(kfd_slc_val);
                        if (!dn_ded_m1) a.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                        fused_ok = launch_args(runtime, kn, grid_for(n, 8u), 1, 1, 64, 1, 1, a);
                        if (fused_ok && used_mb44) ctx->registry->moe_buf_in_use = true;
                    }
                } else if (dn_ded_m4) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    if (tbuf) {
                        const bool probs_alias = ranges_overlap(tensor_range(fuse_out), tensor_range(probs));
                        const void* probs_ptr = probs->data;
                        uint64_t probs_nb2 = probs->nb[2];
                        bool ok_m4 = true;
                        if (probs_alias) {
                            const uint32_t P = ns * nt;
                            if (P > 256u || probs->nb[1] != 4u || probs->nb[2] != static_cast<size_t>(ns) * 4u) {
                                ok_m4 = false;
                            } else if (ctx->registry->moe_buf_in_use) {
                                ok_m4 = runtime.barrier_flush_only();
                                if (ok_m4) ctx->registry->clear_in_use();
                            }
                            if (ok_m4) {
                                void* p_probs = static_cast<uint8_t*>(tbuf) + 6400u;
                                ok_m4 = launch_copy(runtime, probs->data, p_probs, P) && runtime.barrier();
                                if (ok_m4) {
                                    ctx->registry->clear_in_use();
                                    probs_ptr = p_probs;
                                    probs_nb2 = static_cast<uint64_t>(ns) * sizeof(float);
                                }
                            }
                        }
                        if (ok_m4) {
                            const bool use_u32 = moe_is_ext15_type(as->type) || (as->type == GGML_TYPE_Q4_0);
                            std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m4_%s", type_suffix(as->type));
                            ArgBuf a;
                            a.ptr(as->data); a.ptr(b->data); a.ptr(probs_ptr); a.ptr(fuse_out->data);
                            a.ptr(tbuf); a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                            if (use_u32) {
                                const uint32_t packed_m = (nt & 31u) | ((sa_m & 3u) << 5) | (static_cast<uint32_t>(b->ne[1]) << 7);
                                a.u32(n); a.u32(k); a.u32(packed_m);
                                a.u32(static_cast<uint32_t>(as->nb[1])); a.u64(as->nb[2]);
                                a.u32(static_cast<uint32_t>(b->nb[1])); a.u32(static_cast<uint32_t>(b->nb[2]));
                                a.u32(static_cast<uint32_t>(probs->nb[1])); a.u32(static_cast<uint32_t>(probs_nb2));
                                a.u32(static_cast<uint32_t>(fuse_out->nb[1]));
                                a.u32(bd ? static_cast<uint32_t>(bd->nb[1]) : 0u);
                                a.u32(sa ? static_cast<uint32_t>(sa->nb[0]) : 0u); a.u32(sa ? static_cast<uint32_t>(sa->nb[1]) : 0u);
                            } else {
                                a.u32(n); a.u32(nt); a.u32(k); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                                a.u64(as->nb[1]); a.u64(as->nb[2]);
                                a.u64(b->nb[1]); a.u64(b->nb[2]);
                                a.u64(probs->nb[1]); a.u64(probs_nb2);
                                a.u64(fuse_out->nb[0]); a.u64(fuse_out->nb[1]);
                                a.u64(bd ? bd->nb[1] : 0u);
                                a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                            }
                            a.u32(kfd_slc_val);
                            fused_ok = launch_args(runtime, kn, grid_for(n, 4u),
                                                   use_u32 ? ((nt + 3u) / 4u) : ((nt + 7u) / 8u), 1, 64, 1, 1, a);
                            if (fused_ok) ctx->registry->moe_buf_in_use = true;
                        }
                    }
                } else if ((as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K) &&
                           nt >= 2u && nt <= 16u && ns * nt <= 256u &&
                           fuse_out->nb[0] == 4u && probs->nb[1] == 4u &&
                           (probs->nb[2] & 3u) == 0u && probs->nb[2] < (65536u << 2)) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    if (tbuf) {
                        const bool probs_alias = ranges_overlap(tensor_range(fuse_out), tensor_range(probs));
                        const void* probs_ptr = probs->data;
                        uint64_t probs_nb2 = probs->nb[2];
                        bool ok_m4 = true;
                        if (probs_alias) {
                            const uint32_t P = ns * nt;
                            if (probs->nb[1] != 4u || probs->nb[2] != static_cast<size_t>(ns) * 4u) {
                                ok_m4 = false;
                            } else if (ctx->registry->moe_buf_in_use) {
                                ok_m4 = runtime.barrier_flush_only();
                                if (ok_m4) ctx->registry->clear_in_use();
                            }
                            if (ok_m4) {
                                void* p_probs = static_cast<uint8_t*>(tbuf) + 6400u;
                                ok_m4 = launch_copy(runtime, probs->data, p_probs, P) && runtime.barrier();
                                if (ok_m4) {
                                    ctx->registry->clear_in_use();
                                    probs_ptr = p_probs;
                                    probs_nb2 = static_cast<uint64_t>(ns) * sizeof(float);
                                }
                            }
                        }
                        if (ok_m4) {
                            std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
                            ArgBuf a;
                            a.ptr(as->data); a.ptr(b->data); a.ptr(probs_ptr); a.ptr(fuse_out->data);
                            a.ptr(tbuf); a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                            a.u32(n); a.u32(k); a.u32(nt); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                            a.u64(b->nb[2]); a.u64(as->nb[1]); a.u64(as->nb[2]);
                            a.u64(b->nb[1]); a.u64(fuse_out->nb[1]);
                            a.u64(bd ? bd->nb[1] : 0u);
                            a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                            a.u32(kfd_slc_val | 4u | (static_cast<uint32_t>(probs_nb2 >> 2) << 16u));
                            fused_ok = launch_args(runtime, kn, grid_for(n, 8u), (nt + 7u) / 8u, 1, 64, 1, 1, a);
                            if (fused_ok) ctx->registry->moe_buf_in_use = true;
                        }
                    }
                } else {
                    const bool probs_alias = ranges_overlap(tensor_range(fuse_out), tensor_range(probs));
                    const bool ids_alias   = ranges_overlap(tensor_range(fuse_out), tensor_range(ids));
                    const void* probs_ptr  = probs->data;
                    uint64_t probs_nb2     = probs->nb[2];
                    const void* ids_ptr    = ids->data;
                    uint64_t ids_nb0       = ids->nb[0];
                    uint64_t ids_nb1       = ids->nb[1];
                    bool ok_fb = true;
                    if (probs_alias || ids_alias) {
                        const uint32_t P = ns * nt;
                        void* cbuf = (P <= 128u) ? ctx->registry->ensure_moe_buf(2048u) : nullptr;
                        if (!cbuf) {
                            ok_fb = false;
                        } else if (ctx->registry->moe_buf_in_use) {
                            ok_fb = runtime.barrier_flush_only();
                            if (ok_fb) ctx->registry->clear_in_use();
                        }
                        if (ok_fb) {
                            ctx->registry->moe_cache.valid = false;
                            ctx->registry->w9a_moe_cache.valid = false;
                            if (probs_alias) {
                                void* p_probs = cbuf;
                                ok_fb = (probs->nb[1] == 4u && probs->nb[2] == static_cast<size_t>(ns) * 4u) &&
                                        launch_copy(runtime, probs->data, p_probs, P);
                                probs_ptr = p_probs;
                                probs_nb2 = static_cast<uint64_t>(ns) * sizeof(float);
                            }
                            if (ok_fb && ids_alias) {
                                void* p_ids = static_cast<uint8_t*>(cbuf) + 1024u;
                                ok_fb = (ids->nb[0] == 4u && ids->nb[1] == static_cast<size_t>(ns) * 4u) &&
                                        launch_copy(runtime, ids->data, p_ids, P);
                                ids_ptr = p_ids;
                                ids_nb0 = 4u;
                                ids_nb1 = static_cast<uint64_t>(ns) * 4u;
                            }
                            if (ok_fb) {
                                ok_fb = runtime.barrier();
                                if (ok_fb) ctx->registry->clear_in_use();
                            }
                        }
                    }
                    if (ok_fb) {
                        if (dn_ded_m1) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
                        else std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_rare");
                        fused_ok = true;
                        for (uint32_t tok = 0u; tok < nt; ++tok) {
                            ArgBuf a;
                            a.ptr(as->data);
                            a.ptr(static_cast<const uint8_t*>(b->data) + static_cast<size_t>(tok) * b->nb[2]);
                            a.ptr(static_cast<const uint8_t*>(probs_ptr) + static_cast<size_t>(tok) * probs_nb2);
                            a.ptr(static_cast<uint8_t*>(fuse_out->data) + static_cast<size_t>(tok) * fuse_out->nb[1]);
                            a.ptr(static_cast<const uint8_t*>(ids_ptr) + static_cast<size_t>(tok) * ids_nb1);
                            a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                            a.u32(n); a.u32(k); a.u32(ns); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                            a.u64(ids_nb0); a.u64(as->nb[1]); a.u64(as->nb[2]);
                            a.u64(b->nb[1]); a.u64(fuse_out->nb[0]);
                            a.u64(bd ? bd->nb[1] : 0u);
                            a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                            a.u32(kfd_slc_val);
                            if (!dn_ded_m1) a.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                            if (!launch_args(runtime, kn, grid_for(n, 8u), 1, 1, 64, 1, 1, a)) { fused_ok = false; break; }
                        }
                        if (fused_ok && (probs_alias || ids_alias)) ctx->registry->moe_buf_in_use = true;
                    }
                }
            } else {
                const uint32_t P_tot    = ns * nt;
                const uint32_t avg_t_dn = (n_experts > 0u) ? ((P_tot + n_experts - 1u) / n_experts) : 0u;
                const bool dn_wmma_ded  = moe_has_ded_dn_m1_wmma(as->type);
                const uint32_t tile_bn  = 64u;
                const uint32_t b_ne1_u  = static_cast<uint32_t>(b->ne[1]);
                const bool probs_alias  = ranges_overlap(tensor_range(fuse_out), tensor_range(probs));
                const bool ids_alias    = ranges_overlap(tensor_range(fuse_out), tensor_range(ids));
                const uint32_t T_max    = (P_tot / tile_bn) + std::min(P_tot, n_experts + 1u);
                const uint32_t n_groups = (P_tot >= 1024u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                const uint64_t meta_sz  = 256ULL;
                const uint64_t pairs_sz = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                const uint64_t desc_sz  = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
                const uint64_t hist_sz  = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t probs_sz = probs_alias ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t tot_sz   = meta_sz + pairs_sz + desc_sz + hist_sz + probs_sz;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == ns &&
                                     mc.n_tokens == nt && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     tot_sz <= ctx->registry->moe_buf_bytes;
                void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                    : ctx->registry->ensure_moe_buf(static_cast<size_t>(tot_sz));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz;
                    uint8_t* p_desc  = p_pairs + pairs_sz;
                    uint8_t* p_hist  = p_desc + desc_sz;
                    uint8_t* p_probs = p_hist + hist_sz;
                    const void* probs_ptr = probs->data;
                    bool ok_p = true;
                    if ((!ids_hit || probs_alias) && ctx->registry->moe_buf_in_use) {
                        ok_p = runtime.barrier_flush_only();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && !ids_hit) {
                        ctx->registry->w9a_moe_cache.valid = false;
                        if (n_groups > 1u) {
                            ArgBuf hargs;
                            hargs.ptr(ids->data); hargs.ptr(p_hist);
                            hargs.u32(n_experts); hargs.u32(ns); hargs.u32(nt); hargs.u32(n_groups);
                            hargs.u64(ids->nb[0]); hargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_moe_group_hist", n_groups, 1, 1, 256, 1, 1, hargs) &&
                                   runtime.barrier();
                            if (ok_p) {
                                ArgBuf sargs;
                                sargs.ptr(ids->data); sargs.ptr(p_hist);
                                sargs.ptr(p_meta); sargs.ptr(p_pairs); sargs.ptr(p_desc);
                                sargs.u32(n_experts); sargs.u32(ns); sargs.u32(nt);
                                sargs.u32(tile_bn); sargs.u32(n_groups);
                                sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                            }
                        } else {
                            ArgBuf gargs;
                            gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                            gargs.u32(n_experts); gargs.u32(ns); gargs.u32(nt); gargs.u32(tile_bn);
                            gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            mc = {true, false, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  nullptr, 0u, 0u, 0,
                                  n_experts, ns, nt, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], 0u, 0u,
                                  p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                        }
                    }
                    if (ok_p && probs_alias) {
                        ok_p = launch_copy(runtime, probs->data, p_probs, P_tot);
                        probs_ptr = p_probs;
                        mc.b_ptr = nullptr; mc.p_bpad = nullptr;
                    }
                    if (ok_p && (probs_alias || (ids_alias && !ids_hit))) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && !moe_pre_zeroed) {
                        const uint64_t n_elems64 = static_cast<uint64_t>(n) * nt;
                        ok_p = (n_elems64 <= 0xffffffffULL) &&
                               launch_fill_f32(runtime, fuse_out->data, 0.0f, static_cast<uint32_t>(n_elems64));
                    }
                    if (ok_p && (!moe_pre_zeroed || !ids_hit || probs_alias)) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t bm = 128u;
                        const uint32_t bx = 256u;
                        const uint32_t m_tiles = (n + bm - 1u) / bm;
                        const uint64_t exp_bytes_dn = static_cast<uint64_t>(n) * as->nb[1];
                        const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * exp_bytes_dn;
                        const bool multi_tile_dn = ((avg_t_dn * 4u >= tile_bn * 3u) && (exp_bytes_dn <= (12ULL << 20))) ||
                                                   ((avg_t_dn >= 24u) && (exp_bytes_dn <= (4ULL << 20)));
                        const bool as_soa = dn_wmma_ded && KfdRegistry::soa_type_ok(as->type) && ctx->registry->find_soa_exact(as, n, k);
                        if (!as_soa && ctx->registry->has_soa_overlap(as)) {
                            const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                            ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
                        }
                        const uint32_t fl =
                            ((kfd_nt_enabled() && !multi_tile_dn && wbytes_dn > (16ULL << 20) && !kfd_is_mall_pinned(as->data)) ? 1u : 0u)
                            | (as_soa ? 16u : 0u)
                            | ((unit.moe_f16_bridge && ids_hit) ? 32u : 0u);
                        ArgBuf wargs;
                        wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.ptr(bd ? bd->data : nullptr); wargs.ptr(sa ? sa->data : nullptr);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(b_ne1_u);
                        wargs.u32(fl); wargs.u32(sa_m);
                        wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                        wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                        wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                        wargs.u64(bd ? bd->nb[1] : 0u);
                        wargs.u64(sa ? sa->nb[0] : 0u); wargs.u64(sa ? sa->nb[1] : 0u);
                        char kn[64];
                        if (dn_wmma_ded) {
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_down_wsum_%s", type_suffix(as->type));
                        } else {
                            wargs.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_down_wsum_rare");
                        }
                        fused_ok = launch_args(runtime, kn, m_tiles * T_max, 1, 1, bx, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
        } else if (fuse_kind == 51) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            const uint32_t n4 = n >> 2;
            const bool use_nt = (static_cast<uint64_t>(n) * 4ULL) >= (24ULL << 20);
            ArgBuf args;
            args.ptr(node->src[0]->data); args.ptr(fuse_out->data);
            args.u64(unit.f41_ops); args.u32(n4); args.u32(unit.f41_n);
            for (uint32_t k_ = 0u; k_ < 6u; ++k_) { args.f32(unit.f41_p0[k_]); args.f32(unit.f41_p1[k_]); }
            if (n4 < 20480u) {
                args.u32(1u); args.u32(0u);
                fused_ok = launch_args_static(runtime, "k_elem_chain_f32_v4",
                                              grid_for(n4, 64u), 1, 1, 64, 1, 1, args);
            } else {
                args.u32(0u); args.u32(use_nt ? 1u : 0u);
                fused_ok = launch_args_static(runtime, "k_elem_chain_f32_v4",
                                              grid_for(n4, 512u), 1, 1, 256, 1, 1, args);
            }
        } else if (fuse_kind == 49) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const ggml_tensor* res = (extra_cnt >= 2u) ? extra_srcs[1] : nullptr;
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                const bool use_nt = use256 && ((rows * ne0_ * 4ULL) >= (24ULL << 20));
                RmsNormMulArgs r;
                r.src = x->data; r.w = w->data; r.aux = res ? res->data : nullptr; r.dst = fuse_out->data;
                r.ne0 = ne0_; r.ne1 = ne1_; r.ne2 = ne2_; r.ne3 = ne3_;
                r.nb1 = x->nb[1]; r.nb2 = x->nb[2]; r.nb3 = x->nb[3];
                r.w_nb1 = (w->ne[1] > 1 ? w->nb[1] : 0u);
                r.w_nb2 = (w->ne[2] > 1 ? w->nb[2] : 0u);
                r.w_nb3 = (w->ne[3] > 1 ? w->nb[3] : 0u);
                r.a_nb1 = (res && res->ne[1] > 1 ? res->nb[1] : 0u);
                r.a_nb2 = (res && res->ne[2] > 1 ? res->nb[2] : 0u);
                r.a_nb3 = (res && res->ne[3] > 1 ? res->nb[3] : 0u);
                r.d_nb1 = fuse_out->nb[1]; r.d_nb2 = fuse_out->nb[2]; r.d_nb3 = fuse_out->nb[3];
                r.eps = op_f32(node, 0); r.inv_ne0 = 1.0f / static_cast<float>(ne0_); r.scale_mult = fuse_f0;
                r.m_ne1 = fd_ne1.mul; r.sh_ne1 = fd_ne1.sh; r.m_ne2 = fd_ne2.mul; r.sh_ne2 = fd_ne2.sh;
                r.mode = use256 ? 2u : 3u;
                r.kfd_slc = use_nt ? 1u : 0u;
                const uint32_t gx_rn = use256 ? static_cast<uint32_t>(rows) : grid_for(rows, 8u);
                fused_ok = launch_rms_norm_mul_v4(runtime, gx_rn, r);
            }
        } else if (fuse_kind == 50) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = node->src[1];
            const ggml_tensor* w = extra_srcs[0];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (ne2_ == 1u && ne3_ == 1u &&
                    ((unit.pack_bf16_b != nullptr) != (unit.pack_f16_b != nullptr))) {
                    const bool is_bf = (unit.pack_bf16_b != nullptr);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          unit.pack_elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        prepacked_slots[0] = sp;
                        DecodeFusedOpArgs o;
                        o.p[0] = a->data; o.p[1] = b->data; o.p[2] = w->data;
                        o.d[0] = fuse_out2 ? fuse_out2->data : nullptr;
                        o.d[1] = unit.pack_elide_f32 ? nullptr : fuse_out->data;
                        o.d[2] = p_pad;
                        o.op = 11u;
                        o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = lay_p.k_pad; o.u[3] = is_bf ? 2u : 1u;
                        o.f[0] = fuse_f0; o.f[1] = 1.0f / static_cast<float>(ne0_);
                        o.s[0] = a->nb[1]; o.s[1] = (b->ne[1] > 1 ? b->nb[1] : 0u);
                        o.s[2] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                        o.s[3] = (fuse_out2 ? fuse_out2->nb[1] : 0u);
                        o.s[4] = fuse_out->nb[1]; o.s[5] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, ne1_, 1, 1, 256u, o);
                    }
                }
                if (!fused_ok) {
                const bool n_alias_in = (fuse_out->data == a->data || fuse_out->data == b->data);
                const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u) || (n_alias_in && ne0_ > 256u);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                const bool use_nt = use256 && ((rows * ne0_ * 4ULL) >= (24ULL << 20));
                RmsNormMulArgs r;
                r.src = a->data; r.w = w->data; r.aux = b->data;
                r.aux_dst = fuse_out2 ? fuse_out2->data : nullptr; r.dst = fuse_out->data;
                r.ne0 = ne0_; r.ne1 = ne1_; r.ne2 = ne2_; r.ne3 = ne3_;
                r.nb1 = a->nb[1]; r.nb2 = a->nb[2]; r.nb3 = a->nb[3];
                r.w_nb1 = (w->ne[1] > 1 ? w->nb[1] : 0u);
                r.w_nb2 = (w->ne[2] > 1 ? w->nb[2] : 0u);
                r.w_nb3 = (w->ne[3] > 1 ? w->nb[3] : 0u);
                r.a_nb1 = (b->ne[1] > 1 ? b->nb[1] : 0u);
                r.a_nb2 = (b->ne[2] > 1 ? b->nb[2] : 0u);
                r.a_nb3 = (b->ne[3] > 1 ? b->nb[3] : 0u);
                r.h_nb1 = (fuse_out2 ? fuse_out2->nb[1] : 0u);
                r.h_nb2 = (fuse_out2 ? fuse_out2->nb[2] : 0u);
                r.h_nb3 = (fuse_out2 ? fuse_out2->nb[3] : 0u);
                r.d_nb1 = fuse_out->nb[1]; r.d_nb2 = fuse_out->nb[2]; r.d_nb3 = fuse_out->nb[3];
                r.eps = fuse_f0; r.inv_ne0 = 1.0f / static_cast<float>(ne0_);
                r.m_ne1 = fd_ne1.mul; r.sh_ne1 = fd_ne1.sh; r.m_ne2 = fd_ne2.mul; r.sh_ne2 = fd_ne2.sh;
                r.mode = use256 ? 4u : 5u;
                r.kfd_slc = use_nt ? 1u : 0u;
                const uint32_t gx_rn = use256 ? static_cast<uint32_t>(rows) : grid_for(rows, 8u);
                fused_ok = launch_rms_norm_mul_v4(runtime, gx_rn, r);
                }
            }
        } else if (fuse_kind == 52) {
            // Wave-14A: Fused LayerNorm NORM(x) + MUL(w) [+ ADD(b)] (+ optional prefill direct B-pack!)
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const ggml_tensor* b = (extra_cnt >= 2u) ? extra_srcs[1] : nullptr;
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (ne2_ == 1u && ne3_ == 1u &&
                    ((unit.pack_bf16_b != nullptr) != (unit.pack_f16_b != nullptr))) {
                    const bool is_bf = (unit.pack_bf16_b != nullptr);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          unit.pack_elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        prepacked_slots[0] = sp;
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = w->data; o.p[2] = b ? b->data : nullptr;
                        o.d[0] = unit.pack_elide_f32 ? nullptr : fuse_out->data; o.d[1] = p_pad;
                        o.op = 9u;
                        o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = lay_p.k_pad; o.u[3] = is_bf ? 2u : 1u;
                        o.f[0] = op_f32(node, 0); o.f[1] = 1.0f / static_cast<float>(ne0_);
                        o.s[0] = x->nb[1]; o.s[1] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                        o.s[2] = (b && b->ne[1] > 1 ? b->nb[1] : 0u);
                        o.s[3] = fuse_out->nb[1]; o.s[4] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, ne1_, 1, 1, 256u, o);
                    }
                }
                if (!fused_ok) {
                    const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u);
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                    const bool use_nt = use256 && ((rows * ne0_ * 4ULL) >= (24ULL << 20));
                    DecodeFusedOpArgs o;
                    o.p[0] = x->data; o.p[1] = w->data; o.p[2] = b ? b->data : nullptr;
                    o.d[0] = fuse_out->data;
                    o.op = use256 ? 7u : 8u;
                    o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = ne2_; o.u[3] = ne3_;
                    o.u[4] = fd_ne1.mul; o.u[5] = fd_ne1.sh; o.u[6] = fd_ne2.mul; o.u[7] = fd_ne2.sh;
                    o.u[8] = (use256 && use_nt) ? 1u : 0u;
                    o.f[0] = op_f32(node, 0); o.f[1] = 1.0f / static_cast<float>(ne0_);
                    o.s[0] = x->nb[1]; o.s[1] = x->nb[2]; o.s[2] = x->nb[3];
                    o.s[3] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                    o.s[4] = (w->ne[2] > 1 ? w->nb[2] : 0u);
                    o.s[5] = (w->ne[3] > 1 ? w->nb[3] : 0u);
                    o.s[6] = (b && b->ne[1] > 1 ? b->nb[1] : 0u);
                    o.s[7] = (b && b->ne[2] > 1 ? b->nb[2] : 0u);
                    o.s[8] = (b && b->ne[3] > 1 ? b->nb[3] : 0u);
                    o.s[9] = fuse_out->nb[1]; o.s[10] = fuse_out->nb[2]; o.s[11] = fuse_out->nb[3];
                    const uint32_t gx_ln = use256 ? static_cast<uint32_t>(rows) : grid_for(rows, 8u);
                    fused_ok = launch_decode_fused_op(runtime, gx_ln, 1, 1, 256u, o);
                }
            }
        } else if (fuse_kind == 54) {
            // Wave-14A: Fused ADD(x, bias1d) + UNARY(act) [+ Direct B-Pack] OR ADD(x, bias1d) + ADD(res)
            const ggml_tensor* x    = extra_srcs[0];
            const ggml_tensor* bias = extra_srcs[1];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (fuse_umode >= 1) {
                if (ne2_ == 1u && ne3_ == 1u &&
                    ((unit.pack_bf16_b != nullptr) != (unit.pack_f16_b != nullptr))) {
                    const bool is_bf = (unit.pack_bf16_b != nullptr);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          unit.pack_elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        prepacked_slots[0] = sp;
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = bias->data;
                        o.d[0] = unit.pack_elide_f32 ? nullptr : fuse_out->data; o.d[1] = p_pad;
                        o.op = 13u;
                        o.u[0] = ne0_; o.u[1] = lay_p.k_pad; o.u[2] = ne1_;
                        o.u[3] = static_cast<uint32_t>(fuse_umode); o.u[4] = is_bf ? 2u : 1u;
                        o.s[0] = x->nb[1]; o.s[1] = fuse_out->nb[1]; o.s[2] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, grid_for(lay_p.k_pad >> 2, 128u), grid_for(ne1_, 4u), 1, 128, o);
                    }
                }
                if (!fused_ok) {
                    DecodeFusedOpArgs o;
                    o.p[0] = x->data; o.p[1] = bias->data; o.d[0] = fuse_out->data;
                    o.op = 12u;
                    o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = ne2_; o.u[3] = ne3_;
                    o.u[4] = static_cast<uint32_t>(fuse_umode);
                    o.s[0] = x->nb[1]; o.s[1] = x->nb[2]; o.s[2] = x->nb[3];
                    o.s[3] = fuse_out->nb[1]; o.s[4] = fuse_out->nb[2]; o.s[5] = fuse_out->nb[3];
                    fused_ok = launch_decode_fused_op(runtime, grid_for(ne0_ >> 2, 128u), grid_for(rows, 4u), 1, 128, o);
                }
            } else {
                const ggml_tensor* res = extra_srcs[2];
                DecodeFusedOpArgs o;
                o.p[0] = x->data; o.p[1] = bias->data; o.p[2] = res->data; o.d[0] = fuse_out->data;
                o.op = 14u;
                o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = ne2_; o.u[3] = ne3_;
                o.s[0] = x->nb[1]; o.s[1] = x->nb[2]; o.s[2] = x->nb[3];
                o.s[3] = res->nb[1]; o.s[4] = res->nb[2]; o.s[5] = res->nb[3];
                o.s[6] = fuse_out->nb[1]; o.s[7] = fuse_out->nb[2]; o.s[8] = fuse_out->nb[3];
                fused_ok = launch_decode_fused_op(runtime, grid_for(ne0_ >> 2, 128u), grid_for(rows, 4u), 1, 128, o);
            }
        } else if (fuse_kind == 55) {
            // Wave-14A: Universal CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) [+ ADD(bias1d)] [+ SILU]
            const W14aConvFuseInfo& ci = w14a_conv_infos[unit.w14a_conv_idx];
            const ggml_tensor* si = ci.cat_node->src[0];
            const ggml_tensor* qv = ci.cat_node->src[1];
            const ggml_tensor* cf = ci.coef_node;
            const uint32_t nr   = static_cast<uint32_t>(ci.cat_node->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(qv->ne[0]);
            const uint32_t ns   = static_cast<uint32_t>(ci.cat_node->ne[2]);
            if (nt_c == 1u) {
                DecodeFusedOpArgs o;
                o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data;
                o.p[3] = ci.bias_node ? ci.bias_node->data : nullptr;
                o.d[0] = ci.cpy_node->data; o.d[1] = ci.out_node->data;
                o.op = 15u; o.u[0] = nr; o.u[1] = ns; o.u[2] = ci.apply_silu ? 1u : 0u;
                o.s[0] = si->nb[0]; o.s[1] = si->nb[1]; o.s[2] = si->nb[2];
                o.s[3] = qv->nb[1]; o.s[4] = qv->nb[2];
                o.s[5] = cf->nb[1];
                o.s[6] = 4u; o.s[7] = 12u; o.s[8] = ci.sd_nb2;
                o.s[9] = ci.out_node->nb[2];
                fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
            } else {
                DecodeFusedOpArgs o;
                o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data;
                o.p[3] = ci.bias_node ? ci.bias_node->data : nullptr;
                o.d[0] = ci.cpy_node->data; o.d[1] = ci.out_node->data;
                o.op = ci.use_inplace ? 16u : 17u;
                o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = ci.apply_silu ? 1u : 0u;
                o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
                o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
                o.s[4] = cf->nb[1]; o.s[5] = ci.sd_nb2;
                o.s[6] = ci.out_node->nb[1]; o.s[7] = ci.out_node->nb[2];
                if (ci.use_inplace) {
                    fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
                } else {
                    fused_ok = launch_decode_fused_op(runtime, grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, o);
                }
            }
        }

        if (fuse_kind == 0 && gdn_l2_idx >= 0) {
            const GdnL2Info& l2 = gdn_l2_infos[gdn_l2_idx];
            ggml_tensor q_tmp_{}, k_tmp_{}, v_tmp_{};
            const ggml_tensor* q = node->src[0];
            if (l2.q_raw) {
                if (l2.q_use_nb) {
                    q_tmp_ = *node->src[0]; q_tmp_.data = l2.q_raw->data;
                    q_tmp_.nb[0] = l2.q_nb[0]; q_tmp_.nb[1] = l2.q_nb[1];
                    q_tmp_.nb[2] = l2.q_nb[2]; q_tmp_.nb[3] = l2.q_nb[3];
                    q = &q_tmp_;
                } else {
                    q = l2.q_raw;
                }
            }
            const ggml_tensor* k = node->src[1];
            if (l2.k_raw) {
                if (l2.k_use_nb) {
                    k_tmp_ = *node->src[1]; k_tmp_.data = l2.k_raw->data;
                    k_tmp_.nb[0] = l2.k_nb[0]; k_tmp_.nb[1] = l2.k_nb[1];
                    k_tmp_.nb[2] = l2.k_nb[2]; k_tmp_.nb[3] = l2.k_nb[3];
                    k = &k_tmp_;
                } else {
                    k = l2.k_raw;
                }
            }
            const ggml_tensor* v = node->src[2];
            if (l2.v_raw) {
                if (l2.v_use_nb) {
                    v_tmp_ = *node->src[2]; v_tmp_.data = l2.v_raw->data;
                    v_tmp_.nb[0] = l2.v_nb[0]; v_tmp_.nb[1] = l2.v_nb[1];
                    v_tmp_.nb[2] = l2.v_nb[2]; v_tmp_.nb[3] = l2.v_nb[3];
                    v = &v_tmp_;
                } else {
                    v = l2.v_raw;
                }
            }
            const ggml_tensor* state = node->src[5];
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            {
                const uint32_t slc_u = kfd_gdn_use_nt(state->data) ? 1u : 0u;
                const uint32_t fmode = 4u | l2.extra_fast_mode();
                if (nt >= 16u && nek1 > 0u && (H % nek1) == 0u) {
                    fused_ok = launch_gdn_wmma_c64(runtime, ctx->registry, q, k, v, node->src[3], node->src[4], state,
                        node->data, nullptr, H, nt, ns, neq1, nek1, rq3, rk3,
                        l2.q_eps, l2.q_sc, l2.k_eps, l2.k_sc, slc_u, fmode);
                }
                if (!fused_ok) {
                    fused_ok = launch_gdn_unified(runtime, ns * H * 8u, 128,
                        q, k, v, node->src[3], node->src[4], state, nullptr, nullptr, nullptr, nullptr,
                        node->data, nullptr, 0u, 128u, H, nt, ns, 1u, 0u, neq1, nek1, rq3, rk3,
                        0, 0u, 0u, l2.q_eps, l2.q_sc, l2.k_eps, l2.k_sc, slc_u, fmode);
                }
            }
            if (!fused_ok) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: launch failed for gdn_l2: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
        }
        if (fused_ok) {
            if (kfd_timing && fuse_kind > 0 && fuse_kind < 64) ++stat_fuse[fuse_kind];
            if (kfd_timing && fuse_kind == 0 && static_cast<int>(node->op) < 128) ++stat_op[static_cast<int>(node->op)];
        } else {
            if (fuse_kind != 0) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: fused launch f%d failed: %s\n", fuse_kind, runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            if (kfd_timing && static_cast<int>(node->op) < 128) ++stat_op[static_cast<int>(node->op)];
            const bool src0_ro = ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && !is_tensor_written(node->src[0]));
            bool dual_pack_b = false;
            if (node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                node->src[1]->type == GGML_TYPE_F32 && node->src[1]->ne[1] >= 24 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1) {
                const ggml_tensor* b0 = node->src[1];
                const bool bf0 = (node->src[0]->type == GGML_TYPE_BF16);
                const MemRange br0 = tensor_range(b0);
                const size_t look_end = std::min(sched_order.size(), ui + 32u);
                for (size_t uj = ui + 1u; uj < look_end; ++uj) {
                    const OpUnit& uu = op_units[sched_order[uj]];
                    const ggml_tensor* nj = cgraph->nodes[uu.node_idx];
                    bool overwrites = false;
                    if (uu.write_cnt > 0u && br0.lo < uu.w_max && uu.w_min < br0.hi) {
                        for (uint32_t w_ = 0u; w_ < uu.write_cnt; ++w_) {
                            if (ranges_overlap(br0, unit_writes[uu.write_off + w_])) {
                                overwrites = true;
                                break;
                            }
                        }
                    }
                    if (overwrites) break;
                    if (uu.fuse_kind == 0 && nj->op == GGML_OP_MUL_MAT && nj->src[0] && nj->src[1] &&
                        nj->src[1]->data == b0->data && nj->src[1]->type == GGML_TYPE_F32 &&
                        nj->src[1]->ne[0] == b0->ne[0] && nj->src[1]->ne[1] == b0->ne[1] &&
                        nj->src[1]->ne[2] == 1 && nj->src[1]->ne[3] == 1 &&
                        nj->src[1]->nb[1] == b0->nb[1] &&
                        !(nj->src[0]->type == GGML_TYPE_F32 && op_i32(nj, 0) == GGML_PREC_F32) &&
                        (nj->src[0]->type == GGML_TYPE_BF16) != bf0) {
                        dual_pack_b = true;
                        break;
                    }
                    if (((uu.fuse_kind == 0 && nj->op == GGML_OP_MUL_MAT_ID) || uu.fuse_kind == 10 || (uu.fuse_kind == FK_MOE_GLU && uu.moe_use_wmma)) &&
                        nj->src[1] && nj->src[1]->data == b0->data && nj->src[1]->type == GGML_TYPE_F32 &&
                        nj->src[1]->ne[0] == b0->ne[0] && nj->src[1]->ne[1] == 1 &&
                        nj->src[1]->ne[2] == b0->ne[1] && nj->src[1]->nb[2] == b0->nb[1]) {
                        const ggml_tensor* aj = (uu.fuse_kind == 10 || uu.fuse_kind == FK_MOE_GLU) ? uu.sw_ag : nj->src[0];
                        if (aj && (aj->type == GGML_TYPE_BF16) != bf0) {
                            dual_pack_b = true;
                            break;
                        }
                    }
                }
            }
            bool op_ok = false;
            if (node->op == GGML_OP_MUL_MAT_ID && unit.moe_f16_bridge && unit.moe_up_out) {
                bool handled = false;
                op_ok = moe_dispatch_mul_mat_id(runtime, ctx->registry, node->src[0], node->src[1], node->src[2],
                                                nullptr, unit.moe_up_out, 0u, true, &handled,
                                                unit.moe_up_act_op, true) && handled;
            } else {
                FaSparseOpt fa_sp{unit.fa_sparse_top_k, unit.fa_sparse_base_mask};
                const FaSparseOpt* fa_sp_ptr = (fa_sp.top_k && fa_sp.base_mask) ? &fa_sp : nullptr;
                MmDstOpt mm_d{unit.mm_dst_ptr, unit.mm_dst_nb1};
                const MmDstOpt* mm_d_ptr = unit.mm_dst_ptr ? &mm_d : nullptr;
                op_ok = dispatch_op(runtime, ctx->registry, node, src0_ro, nullptr, dual_pack_b, unit.moe_ids_valid, fa_sp_ptr, mm_d_ptr);
            }
            if (!op_ok) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: launch failed for op %d (%s): %s\n",
                             static_cast<int>(node->op), ggml_op_name(node->op),
                             runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
        }

        if (runtime.barrier_count() != b_before) {
            ++cur_inv_epoch;
            dirty_writes.clear();
            dirty_reads.clear();
            dw_min = UINTPTR_MAX; dw_max = 0;
            dr_min = UINTPTR_MAX; dr_max = 0;
            scratch_dirty = false;
        }
        if (do_capture) {
            const uint32_t cap_ev_end = static_cast<uint32_t>(runtime.capture_event_count());
            const uint32_t cap_ui = static_cast<uint32_t>(cap_units.size());
            PatchableUnit pu{};
            pu.node_idx = i;
            pu.fuse_kind = fuse_kind;
            pu.fuse_umode = fuse_umode;
            pu.ev_begin = cap_ev_begin;
            pu.ev_end = cap_ev_end;
            pu.ep_start = cap_ep_start;
            pu.ep_end = cur_inv_epoch;
            pu.read_off = static_cast<uint32_t>(cap_reads.size());
            pu.read_cnt = n_op_reads;
            for (uint32_t r_ = 0u; r_ < n_op_reads; ++r_) cap_reads.push_back(op_reads[r_]);
            pu.write_off = static_cast<uint32_t>(cap_writes.size());
            pu.write_cnt = n_op_writes;
            for (uint32_t w_ = 0u; w_ < n_op_writes; ++w_) cap_writes.push_back(op_writes[w_]);
            pu.moe_ids_valid = unit.moe_ids_valid;
            pu.fa_sparse_tkm_idx = unit.fa_sparse_tkm_idx;
            pu.src0_ro = ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && !is_tensor_written(node->src[0]));
            if (fuse_kind == 0 && gdn_l2_idx < 0 && !unit.pack_bf16_b && !unit.pack_f16_b && !unit.mm_dst_ptr) {
                const ggml_op op0 = node->op;
                if (op0 == GGML_OP_FLASH_ATTN_EXT || op0 == GGML_OP_CPY || op0 == GGML_OP_CONT || op0 == GGML_OP_DUP ||
                    op0 == GGML_OP_SET_ROWS || op0 == GGML_OP_GET_ROWS || op0 == GGML_OP_ROPE ||
                    op0 == GGML_OP_SOFT_MAX || op0 == GGML_OP_ADD || op0 == GGML_OP_SUB ||
                    op0 == GGML_OP_MUL || op0 == GGML_OP_DIV || op0 == GGML_OP_SCALE ||
                    op0 == GGML_OP_UNARY || op0 == GGML_OP_RMS_NORM || op0 == GGML_OP_CONCAT ||
                    op0 == GGML_OP_SSM_SCAN || op0 == GGML_OP_SSM_CONV || op0 == GGML_OP_GATED_DELTA_NET ||
                    op0 == GGML_OP_MUL_MAT) {
                    pu.can_patch = true;
                }
                if (i >= 0 && i < n_nodes_g) cap_node_to_unit[static_cast<size_t>(i)] = static_cast<int32_t>(cap_ui);
                if (pu.can_patch && unit.fa_sparse_tkm_idx >= 0 && unit.fa_sparse_tkm_idx < n_nodes_g) {
                    cap_node_to_unit[static_cast<size_t>(unit.fa_sparse_tkm_idx)] = static_cast<int32_t>(cap_ui);
                }
            } else if (fuse_kind == 32 || fuse_kind == 24 || fuse_kind == FK_SSM_SCAN_CPY ||
                       (fuse_kind == 11 && gdn_l2_idx < 0) || fuse_kind == 20) {
                auto find_in_span = [&](const ggml_tensor* target) -> int32_t {
                    if (!target) return -1;
                    const int lo_s = std::max(0, i);
                    const int hi_s = std::min(n_nodes_g - 1, unit.fuse_end_idx);
                    for (int k_ = lo_s; k_ <= hi_s; ++k_) {
                        if (cgraph->nodes[k_] == target) return k_;
                    }
                    return -1;
                };
                pu.fuse_out_idx = find_in_span(fuse_out);
                if (fuse_kind == 32) {
                    pu.f32_g_nb1 = unit.f32_g_nb1; pu.f32_g_nb2 = unit.f32_g_nb2; pu.f32_g_nb3 = unit.f32_g_nb3;
                    pu.f32_d_nb1 = unit.f32_d_nb1; pu.f32_d_nb2 = unit.f32_d_nb2; pu.f32_d_nb3 = unit.f32_d_nb3;
                    const int u_idx = next_real_arr[i];
                    if (u_idx >= 0 && u_idx <= unit.fuse_end_idx &&
                        cgraph->nodes[u_idx] && cgraph->nodes[u_idx]->op == GGML_OP_UNARY &&
                        cgraph->nodes[u_idx]->src[0] == extra_srcs[0] && pu.fuse_out_idx >= 0) {
                        pu.f32_unary_idx = u_idx;
                        pu.can_patch = true;
                    }
                } else if (fuse_kind == 24) {
                    pu.f24_rope_idx = find_in_span(f24_rope);
                    pu.f24_set_rows_idx = find_in_span(f24_set_rows);
                    if (node->op == GGML_OP_RMS_NORM && extra_cnt > 0u && extra_srcs[0] != nullptr) {
                        const int m_idx = next_real_arr[i];
                        if (m_idx >= 0 && m_idx <= unit.fuse_end_idx &&
                            cgraph->nodes[m_idx] && cgraph->nodes[m_idx]->op == GGML_OP_MUL) {
                            pu.f24_mul_idx = m_idx;
                            if (cgraph->nodes[m_idx]->src[0] == extra_srcs[0]) pu.f24_w_slot = 0;
                            else if (cgraph->nodes[m_idx]->src[1] == extra_srcs[0]) pu.f24_w_slot = 1;
                        }
                        if (pu.fuse_out_idx >= 0 && pu.f24_mul_idx >= 0 && pu.f24_w_slot >= 0) pu.can_patch = true;
                    } else if (pu.fuse_out_idx >= 0) {
                        pu.can_patch = true;
                    }
                } else if (fuse_kind == FK_SSM_SCAN_CPY) {
                    if (pu.fuse_out_idx >= 0 && node->src[1] && node->src[1]->ne[2] < 16) pu.can_patch = true;
                } else if (fuse_kind == 11) {
                    if (pu.fuse_out_idx >= 0 && node->src[2] && node->src[2]->ne[2] < 16) pu.can_patch = true;
                } else if (fuse_kind == 20) {
                    pu.fuse_out2_idx = find_in_span(fuse_out2);
                    const int lo_s = std::max(0, i);
                    const int hi_s = std::min(n_nodes_g - 1, unit.fuse_end_idx);
                    for (int k_ = lo_s; k_ <= hi_s; ++k_) {
                        if (cgraph->nodes[k_] && cgraph->nodes[k_]->op == GGML_OP_SSM_CONV) {
                            pu.f20_conv_idx = k_; break;
                        }
                    }
                    if (pu.fuse_out_idx >= 0 && pu.fuse_out2_idx >= 0 && pu.f20_conv_idx >= 0) pu.can_patch = true;
                }
                if (pu.can_patch) {
                    if (unit.fa_sparse_tkm_idx >= 0 && unit.fa_sparse_tkm_idx < n_nodes_g) {
                        cap_node_to_unit[static_cast<size_t>(unit.fa_sparse_tkm_idx)] = static_cast<int32_t>(cap_ui);
                    }
                    const int hi_s = std::min(n_nodes_g - 1, unit.fuse_end_idx);
                    for (int k_ = i; k_ <= hi_s; ++k_) {
                        const ggml_tensor* tk = cgraph->nodes[k_];
                        if (!tk || node_absorbed[k_] || (tk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                        const ggml_op opk = tk->op;
                        if (opk == GGML_OP_NONE || opk == GGML_OP_RESHAPE || opk == GGML_OP_VIEW ||
                            opk == GGML_OP_PERMUTE || opk == GGML_OP_TRANSPOSE) continue;
                        cap_node_to_unit[static_cast<size_t>(k_)] = static_cast<int32_t>(cap_ui);
                    }
                }
            }
            cap_units.push_back(pu);
        }
        for (uint32_t w_ = 0; w_ < n_op_writes; ++w_) {
            const MemRange& wr = op_writes[w_];
            push_dw(wr);
            for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                if (s == prepacked_slots[0] || s == prepacked_slots[1]) continue;
                auto& pc = ctx->registry->pack_slots[s].cache;
                if (pc.valid && ranges_overlap(wr, {pc.src_lo, pc.src_hi})) {
                    pc.valid = false;
                    ctx->registry->pack_slots[s].pin_uses = 0;
                }
            }
            auto& mc = ctx->registry->moe_cache;
            if (mc.valid && (ranges_overlap(wr, {mc.ids_lo, mc.ids_hi}) || ranges_overlap(wr, {mc.b_lo, mc.b_hi}))) mc.valid = false;
            auto& w9mc = ctx->registry->w9a_moe_cache;
            if (w9mc.valid && ranges_overlap(wr, {w9mc.ids_lo, w9mc.ids_hi})) w9mc.valid = false;
            if (wr.lo < wr.hi) ctx->registry->invalidate_zip_range(wr.lo, wr.hi);
        }
        if (f34_populated_tasks && f34_tasks_buf) {
            const uint32_t k_top34 = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t m_rt34  = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uintptr_t ilo34  = reinterpret_cast<uintptr_t>(fuse_out2->data);
            ctx->registry->w9a_moe_cache = {
                true, fuse_out2->data, ilo34, ilo34 + ggml_nbytes(fuse_out2),
                k_top34, m_rt34, fuse_out2->nb[0], fuse_out2->nb[1], f34_tasks_buf
            };
            ctx->registry->moe_buf_in_use = true;
        }
        for (uint32_t r_ = 0; r_ < n_op_reads; ++r_) {
            push_dr(op_reads[r_]);
        }
        if (uses_scratch) scratch_dirty = true;
        ++real_launches;
        if (real_launches == 1u || (real_launches & 63u) == 0u) runtime.flush();
    }
    if (do_capture) {
        runtime.flush(); // Kick GPU immediately so snapshot & karg backup overlap with GPU execution!
        if (!ctx->registry->retired_scratch.empty()) {
            runtime.abort_capture();
        } else {
        int slot = 0;
        for (int s_ = 0; s_ < n_replay_slots; ++s_) {
            if (!replay_cache[s_].valid) { slot = s_; break; }
            if (replay_cache[s_].lru < replay_cache[slot].lru) slot = s_;
        }
        CachedGraph& cg = replay_cache[slot];
        std::vector<uint32_t> pm4_tmp;
        std::vector<uint8_t> karg_tmp;
        std::vector<KfdCaptureEvent> ev_tmp;
        uint64_t kg_tmp = 0;
        if (runtime.end_capture(pm4_tmp, karg_tmp, kg_tmp, &ev_tmp)) {
            cg.valid = true;
            cg.reg_ptr = ctx->registry;
            cg.n_nodes = cgraph->n_nodes;
            cg.first_data = cg_first_data;
            cg.last_data = cg_last_data;
            cg.lru = ++replay_lru;
            cg.struct_hash = 0ULL;
            cg.scratch_va = ctx->registry->scratch.va;
            cg.moe_va = ctx->registry->moe_buf.va;
            cg.lmhead_cand_va = ctx->registry->lmhead_cand_buf.va;
            cg.lmhead_topk_ws_va = ctx->registry->lmhead_topk_ws.va;
            cg.mega_sync_va = ctx->registry->mega_sync_buf.va;
            cg.mega_moe_sync_va = ctx->registry->mega_moe_sync_buf.va;
            for (int s = 0; s < KfdRegistry::kPackSlots; ++s) cg.pack_va[s] = ctx->registry->pack_slots[s].buf.va;
            cg.zip_epoch = ctx->registry->zip_epoch.load(std::memory_order_acquire);
            cg.karg_gen = kg_tmp;
            cg.stat_bars = stat_barriers;
            cg.stat_fbars = stat_flush_barriers;
            cg.mall_nt_graph_large = g_nt_graph_large;
            cg.mall_nt_m8_graph_large = g_nt_m8_graph_large;
            cg.mall_nt_gdn_large = g_nt_gdn_large;
            cg.mall_nt_ssm_large = g_nt_ssm_large;
            cg.mall_kv_all_fit = g_kv_all_fit;
            cg.mall_kv_active_bytes = g_kv_active_bytes;
            cg.mall_kv_budget = cur_mall_kv_budget;
            cg.mall_base_gdn_ws = cur_mall_base_gdn_ws;
            cg.mall_tier3_pinned_bytes = cur_mall_tier3_pinned_bytes;
            cg.mall_pinned_ptrs = g_mall_pinned_ptrs;
            cg.pm4 = std::move(pm4_tmp);
            cg.karg = std::move(karg_tmp);
            cg.events = std::move(ev_tmp);
            cg.units = cap_units;
            cg.node_to_unit = cap_node_to_unit;
            cg.fa_node_indices = cur_fa_node_indices;
            cg.unit_reads_cap = cap_reads;
            cg.unit_writes_cap = cap_writes;
            const uint32_t n_ep = cur_inv_epoch + 1u;
            cg.ep_unit_off.assign(static_cast<size_t>(n_ep) + 1u, 0u);
            for (const auto& pu_e : cg.units) {
                for (uint32_t ep = pu_e.ep_start; ep <= pu_e.ep_end && ep < n_ep; ++ep) {
                    ++cg.ep_unit_off[static_cast<size_t>(ep) + 1u];
                }
            }
            for (uint32_t ep = 0u; ep < n_ep; ++ep) {
                cg.ep_unit_off[static_cast<size_t>(ep) + 1u] += cg.ep_unit_off[ep];
            }
            cg.ep_unit_idx.resize(cg.ep_unit_off[n_ep]);
            std::vector<uint32_t> ep_cur = cg.ep_unit_off;
            for (uint32_t ui_e = 0u; ui_e < static_cast<uint32_t>(cg.units.size()); ++ui_e) {
                const auto& pu_e = cg.units[ui_e];
                for (uint32_t ep = pu_e.ep_start; ep <= pu_e.ep_end && ep < n_ep; ++ep) {
                    cg.ep_unit_idx[ep_cur[ep]++] = ui_e;
                }
            }
            cg.meta.resize(static_cast<size_t>(cgraph->n_nodes));
            cg.comp.clear(); cg.comp.reserve(static_cast<size_t>(cgraph->n_nodes / 2 + 16));
            cg.srcs.clear(); cg.srcs.reserve(static_cast<size_t>(cgraph->n_nodes));
            std::unordered_map<const ggml_tensor*, int32_t> ptr_to_node;
            ptr_to_node.reserve(static_cast<size_t>(cgraph->n_nodes) * 2u);
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* t = cgraph->nodes[j];
                MetaSnap& m = cg.meta[static_cast<size_t>(j)];
                if (!t) {
                    m = {0xff, 0, 0, 0, 1, 0, -1, 0, nullptr, nullptr, nullptr};
                    continue;
                }
                const bool is_non_comp = ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                                          t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                                          t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                                          t->op == GGML_OP_TRANSPOSE);
                m.op = static_cast<uint8_t>(t->op);
                m.type = static_cast<uint8_t>(t->type);
                m.flags = static_cast<uint16_t>(t->flags & 0xffff);
                m.src_mask = 0u;
                m.is_non_comp = is_non_comp ? 1u : 0u;
                m._pad = 0u;
                m.view_src_node = -1;
                if (t->view_src) {
                    auto it_vs = ptr_to_node.find(t->view_src);
                    if (it_vs != ptr_to_node.end()) m.view_src_node = it_vs->second;
                }
                m._pad2 = 0;
                m.data = t->data;
                m.view_src_data = t->view_src ? t->view_src->data : nullptr;
                const ggml_tensor* rt_j = root_tensor_of(t);
                m.root_data = rt_j ? rt_j->data : nullptr;
                ptr_to_node.emplace(t, j);
                if (is_non_comp) continue;
                ComputeSnap c{};
                c.node_idx = j;
                std::memcpy(c.ne, t->ne, sizeof(c.ne));
                std::memcpy(c.nb, t->nb, sizeof(c.nb));
                std::memcpy(c.op_params, t->op_params, sizeof(c.op_params));
                cg.comp.push_back(c);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor* st = t->src[s];
                    if (!st) continue;
                    m.src_mask |= static_cast<uint16_t>(1u << s);
                    SrcSnap sc{};
                    sc.data = st->data;
                    sc.tensor_ptr = st;
                    sc.src_node_idx = -1;
                    auto it_st = ptr_to_node.find(st);
                    if (it_st != ptr_to_node.end() && it_st->second < j &&
                        !cg.meta[static_cast<size_t>(it_st->second)].is_non_comp) {
                        sc.src_node_idx = it_st->second;
                    }
                    sc.type = static_cast<uint8_t>(st->type);
                    sc.slot = static_cast<uint8_t>(s);
                    sc.is_static_weight = (sc.src_node_idx < 0 &&
                                           st->op == GGML_OP_NONE && st->view_src == nullptr &&
                                           st->buffer != nullptr &&
                                           ggml_backend_buffer_get_usage(st->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                                           (st->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT |
                                                         GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_COMPUTE)) == 0) ? 1u : 0u;
                    sc._pad = 0u;
                    const ggml_tensor* srt = root_tensor_of(st);
                    sc.root_data = srt ? srt->data : nullptr;
                    std::memcpy(sc.ne, st->ne, sizeof(sc.ne));
                    std::memcpy(sc.nb, st->nb, sizeof(sc.nb));
                    cg.srcs.push_back(sc);
                }
            }
        }
        }
    }
    const auto t_before_fin = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!runtime.finish()) {
        std::fprintf(stderr, "ggml-kfd: finish failed: %s\n", runtime.last_error().c_str());
        return GGML_STATUS_FAILED;
    }
    if (!ctx->registry->retired_scratch.empty()) {
        ctx->registry->drain_retired_scratch();
    }
    if (do_ts) {
        g_ts_recs = nullptr; g_ts_va = 0;
        const auto t_ts_end = std::chrono::steady_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t_ts_end - t_enter).count();
        const uint64_t* ts_p = static_cast<const uint64_t*>(runtime.address(ctx->registry->hw_ts_buf));
        std::unordered_map<std::string, double> by_k;
        std::unordered_map<std::string, int> cnt_k;
        double sum_ms = 0.0, wall_ms = 0.0, freq_mhz = 100.0;
        if (g_ts_idx >= 2u && ts_p[g_ts_idx - 1u] > ts_p[0]) {
            const uint64_t total_ticks = ts_p[g_ts_idx - 1u] - ts_p[0];
            freq_mhz = static_cast<double>(total_ticks) / (cpu_ms * 1000.0);
            const double scale_ms = 1e-5; // 100 MHz GPU timestamp counter -> ms
            wall_ms = static_cast<double>(total_ticks) * scale_ms;
            for (size_t k_ = 0; k_ < ts_recs.size(); ++k_) {
                uint64_t dt = ts_p[k_*2 + 1] - ts_p[k_*2];
                double ms = static_cast<double>(dt) * scale_ms;
                char key[96];
                std::snprintf(key, sizeof(key), "%s [gx=%u]", ts_recs[k_].name.c_str(), ts_recs[k_].gx);
                by_k[key] += ms;
                cnt_k[key] += 1;
                sum_ms += ms;
            }
        }
        std::vector<std::pair<double, std::string>> rows;
        for (auto& kv : by_k) rows.push_back({kv.second, kv.first});
        std::sort(rows.begin(), rows.end(), [](const std::pair<double, std::string>& a, const std::pair<double, std::string>& b){ return a.first > b.first; });
        std::fprintf(stderr, "=== [kfd-hw-ts] kernels=%zu cpu=%.3fms gpu_wall=%.3fms (est=%.1fMHz) ksum=%.3fms gap=%.3fms ===\n",
                     ts_recs.size(), cpu_ms, wall_ms, freq_mhz, sum_ms, wall_ms - sum_ms);
        for (size_t r_ = 0; r_ < std::min<size_t>(38, rows.size()); ++r_) {
            const auto& nm = rows[r_].second;
            double ms = rows[r_].first;
            int cnt = cnt_k[nm];
            std::fprintf(stderr, "  %6.3f ms (%4.1f%%)  %4d calls  %6.2f us/call  %s\n",
                         ms, 100.0 * ms / (wall_ms > 0 ? wall_ms : 1.0), cnt, ms * 1000.0 / cnt, nm.c_str());
        }
    }
    if (kfd_timing) {
        const auto t_exit = std::chrono::steady_clock::now();
        double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
        double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin - t_enter).count();
        double gpu_ms = std::chrono::duration<double, std::milli>(t_exit - t_before_fin).count();
        t_last_exit = t_exit;
        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms gpu=%.3fms tot=%.3fms\n",
                     cgraph->n_nodes, stat_barriers, stat_flush_barriers, out_ms, enc_ms, gpu_ms, out_ms + enc_ms + gpu_ms);
        static std::atomic<int> printed_once{0};
        if (printed_once.fetch_add(1, std::memory_order_relaxed) == 3) {
            std::fprintf(stderr, "[kfd-fuse]");
            for (int fk = 1; fk < 64; ++fk) if (stat_fuse[fk]) std::fprintf(stderr, " f%d=%u", fk, stat_fuse[fk]);
            std::fprintf(stderr, "\n[kfd-ops]");
            for (int ok = 0; ok < 128; ++ok) if (stat_op[ok]) std::fprintf(stderr, " %s=%u", ggml_op_name(static_cast<ggml_op>(ok)), stat_op[ok]);
            std::fprintf(stderr, "\n");
        }
    }
    return GGML_STATUS_SUCCESS;
}

} // namespace kfd_backend
