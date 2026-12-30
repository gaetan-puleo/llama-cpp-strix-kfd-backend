#include "kfd_graph_internal.h"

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
    kfd_v2::bridge_autotune_begin_graph(&runtime, cgraph);
    struct V2AtGuard { bool ok = false; ~V2AtGuard() { kfd_v2::bridge_autotune_end_graph(ok); } } v2_at_guard;
    int64_t whole_tok_est = 0;
    int64_t whole_kv_est = 0;
    uint64_t whole_model_fp = 0u;
    if (__builtin_expect(kfd_autotune_whole(), 0)) {
        int64_t max_mm_w = 0, max_gr_w = 0;
        uint64_t fp = 14695981039346656037ULL;
        auto mix_fp = [&](uint64_t v) { fp ^= v; fp *= 1099511628211ULL; };
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (!t) continue;
            if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1 &&
                t->src[0]->ne[0] >= 64 && t->src[0]->ne[1] >= 64) {
                if (t->src[1]->ne[1] > max_mm_w) max_mm_w = t->src[1]->ne[1];
                mix_fp(static_cast<uint64_t>(t->src[0]->type));
                mix_fp(static_cast<uint64_t>(t->src[0]->ne[0]));
                mix_fp(static_cast<uint64_t>(t->src[0]->ne[1]));
            } else if (t->op == GGML_OP_MUL_MAT_ID && t->src[0]) {
                mix_fp(static_cast<uint64_t>(t->src[0]->type) | (1ULL << 32));
                mix_fp(static_cast<uint64_t>(t->src[0]->ne[0]));
                mix_fp(static_cast<uint64_t>(t->src[0]->ne[1]));
            } else if (t->op == GGML_OP_GET_ROWS && t->ne[2] == 1 && t->ne[3] == 1) {
                if (t->ne[1] > max_gr_w) max_gr_w = t->ne[1];
            } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
                const ggml_tensor* q_t = t->src[0];
                const ggml_tensor* k_t = t->src[1];
                const ggml_tensor* v_t = t->src[2];
                const ggml_tensor* mask_t = t->src[3];
                const ggml_tensor* kv_rows = t->src[5];
                // Mix static FA shape/KV-quant metadata into model_fp (never dynamic KV length).
                mix_fp(2ULL << 32);
                if (q_t) mix_fp(static_cast<uint64_t>(q_t->ne[0]));
                if (k_t) {
                    mix_fp(static_cast<uint64_t>(k_t->type));
                    mix_fp(static_cast<uint64_t>(k_t->ne[2]));
                }
                if (v_t) {
                    mix_fp(static_cast<uint64_t>(v_t->type));
                    mix_fp(static_cast<uint64_t>(v_t->ne[0]));
                }
                const int64_t n_cols_fa = kv_rows ? kv_rows->ne[0] : (k_t ? k_t->ne[1] : 0);
                const int64_t kv_cur = (mask_t && mask_t->ne[0] > 0 && mask_t->ne[0] < n_cols_fa)
                    ? mask_t->ne[0] : n_cols_fa;
                if (kv_cur > whole_kv_est) whole_kv_est = kv_cur;
            }
        }
        whole_tok_est = (max_mm_w > 0) ? max_mm_w : max_gr_w;
        whole_model_fp = fp;
    }
    KfdWholeGraphTuner::instance().begin_graph(cgraph->n_nodes, whole_tok_est, whole_model_fp, whole_kv_est);
    struct WholeAtGuard {
        KfdRuntime& rt;
        bool ok = false;
        ~WholeAtGuard() { KfdWholeGraphTuner::instance().end_graph(rt, ok); }
    } whole_at_guard{runtime};

    static thread_local graph_impl::KfdGraphState st;
    const KfdConfig& cfg = kfd_config();
    st.ctx = ctx;
    st.runtime = &runtime;
    st.cgraph = cgraph;
    st.n_nodes_g = cgraph->n_nodes;
    st.do_ts = (cfg.ts_target >= 0) && st.ts_graph_num >= cfg.ts_target && st.ts_graph_num <= cfg.ts_last;
    ++st.ts_graph_num;
    struct TsScopeGuard {
        bool active;
        ~TsScopeGuard() {
            if (active) { g_ts_recs = nullptr; g_ts_va = 0; }
        }
    } ts_scope_guard{st.do_ts};
    if (st.do_ts) {
        if (!ctx->registry->hw_ts_buf.va) ctx->registry->hw_ts_buf = runtime.alloc(8192u * 8u, true);
        st.ts_recs.clear();
        st.ts_recs.reserve(4096);
        g_ts_recs = &st.ts_recs;
        g_ts_va = ctx->registry->hw_ts_buf.va;
        g_ts_idx = 0u;
    }
    st.t_enter = (cfg.timing || st.do_ts) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    st.t_tag[0] = '\0';
    if (cfg.timing || st.do_ts) {
        long long n_in = 0;
        for (int j = 0; j < cgraph->n_nodes && n_in == 0; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && t->op == GGML_OP_GET_ROWS) n_in = t->ne[1];
        }
        const ggml_tensor* tl = cgraph->n_nodes > 0 ? cgraph->nodes[cgraph->n_nodes - 1] : nullptr;
        std::snprintf(st.t_tag, sizeof(st.t_tag), " g=%d in=%lld out=%lld last=%.32s", st.ts_graph_num - 1, n_in,
                      tl ? static_cast<long long>(tl->ne[1]) : 0LL, tl ? tl->name : "-");
    }
    st.stat_barriers = 0u;
    st.stat_flush_barriers = 0u;
    std::memset(st.stat_fuse, 0, sizeof(st.stat_fuse));
    std::memset(st.stat_op, 0, sizeof(st.stat_op));
    st.do_capture = false;

    if (!runtime.mark_host_written()) {
        std::fprintf(stderr, "ggml-kfd: cache invalidation failed: %s\n", runtime.last_error().c_str());
        return GGML_STATUS_FAILED;
    }
    if (__builtin_expect(cfg.trace, 0)) std::fprintf(stderr, "[kfd] graph nodes=%d\n", cgraph->n_nodes);
    ctx->registry->invalidate_caches();

    ggml_status early_ret = GGML_STATUS_SUCCESS;
    if (graph_impl::kfd_graph_prep(st, early_ret)) {
        whole_at_guard.ok = (early_ret == GGML_STATUS_SUCCESS);
        v2_at_guard.ok = whole_at_guard.ok;
        return early_ret;
    }
    if (!graph_impl::kfd_graph_fuse_core(st)) return GGML_STATUS_FAILED;
    graph_impl::kfd_graph_fuse_passes(st);
    graph_impl::kfd_graph_sched(st);
    const ggml_status disp_ret = graph_impl::kfd_graph_dispatch(st);
    whole_at_guard.ok = (disp_ret == GGML_STATUS_SUCCESS);
    v2_at_guard.ok = whole_at_guard.ok;
    return disp_ret;
}

} // namespace kfd_backend
