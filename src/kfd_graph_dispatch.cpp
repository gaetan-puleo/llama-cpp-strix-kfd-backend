#include "kfd_graph_internal.h"
#include "kfd_kernel_abi.h"

namespace kfd_backend {
namespace graph_impl {

ggml_status kfd_graph_dispatch(KfdGraphState& st) {
    KfdBackend* ctx = st.ctx;
    KfdRuntime& runtime = *st.runtime;
    ggml_cgraph* cgraph = st.cgraph;
    const bool kfd_timing = kfd_config().timing;
    const bool strict_barrier = kfd_config().strict_barrier;
    const bool kfd_trace = kfd_config().trace;
    const bool no_fuse = kfd_config().no_fuse;
    const bool do_ts = st.do_ts;
    const auto& t_enter = st.t_enter;
    auto& t_last_exit = st.t_last_exit;
    const char* t_tag = st.t_tag;
    auto& ts_recs = st.ts_recs;
    auto& stat_barriers = st.stat_barriers;
    auto& stat_flush_barriers = st.stat_flush_barriers;
    auto& stat_fuse = st.stat_fuse;
    auto& stat_op = st.stat_op;
    const bool is_prefill_graph = st.is_prefill_graph;
    const bool do_capture = st.do_capture;
    const void* cg_first_data = st.cg_first_data;
    const void* cg_last_data = st.cg_last_data;
    const int n_nodes_g = st.n_nodes_g;
    const int n_replay_slots = kfd_config().replay_slots;
    auto& replay_cache = st.replay_cache;
    auto& replay_lru = st.replay_lru;
    auto& next_real_arr = st.next_real_arr;
    auto& node_absorbed = st.node_absorbed;
    auto& gdn_l2_infos = st.gdn_l2_infos;
    auto& conv_pf_infos = st.conv_pf_infos;
    auto& w14a_conv_infos = st.w14a_conv_infos;
    auto& cur_fa_node_indices = st.cur_fa_node_indices;
    auto& op_units = st.op_units;
    auto& unit_reads = st.unit_reads;
    auto& unit_writes = st.unit_writes;
    auto& sched_order = st.sched_order;
    const size_t cur_mall_kv_budget = st.cur_mall_kv_budget;
    const size_t cur_mall_base_gdn_ws = st.cur_mall_base_gdn_ws;
    const size_t cur_mall_tier3_pinned_bytes = st.cur_mall_tier3_pinned_bytes;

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

    const bool kfd_li_filter_opt = kfd_config().li_filter;
    size_t skip_li_tk_ui = SIZE_MAX;
    // Opt-in GGML_KFD_SIDE_PREFETCH=1 (MIT gufo protocol: monotonic 64-bit signals,
    // single end-of-pass join_side, replay-mirrored via KfdSideCapture).
    uint32_t pf_tok_m = 1u;
    bool pf_enabled = false;
    if (kfd_config().side_prefetch && !is_prefill_graph && !no_fuse && cgraph->n_nodes >= 16) {
        bool pf_ok_decode = true;
        for (size_t ui_p = 0u; ui_p < sched_order.size(); ++ui_p) {
            const ggml_tensor* np = cgraph->nodes[op_units[sched_order[ui_p]].node_idx];
            if (np && np->op == GGML_OP_MUL_MAT && np->ne[1] > 0) {
                if (np->ne[1] > 8) { pf_ok_decode = false; break; }
                pf_tok_m = std::max<uint32_t>(pf_tok_m, static_cast<uint32_t>(np->ne[1]));
            }
        }
        pf_enabled = pf_ok_decode && runtime.has_side_queue();
    }
    uint64_t pf_last_tok = 0u;
    uint32_t pf_count = 0u;
    const void* pf_seen[64] = {};
    struct SidePrefetchJoinGuard {
        KfdRuntime* rt = nullptr;
        uint64_t* tok = nullptr;
        void join() {
            if (rt && tok && *tok != 0u) {
                rt->join_side(*tok, true);
                *tok = 0u;
            }
        }
        ~SidePrefetchJoinGuard() { join(); }
    } pf_guard{pf_enabled ? &runtime : nullptr, &pf_last_tok};

    auto try_side_prefetch = [&](size_t cur_ui, int cur_fk, const ggml_tensor* cur_node) {
        if (!pf_enabled || pf_count >= kfd_config().side_pf_limit) return;
        const bool trig = (cur_fk == FK_MOE_GLU || cur_fk == FK_MOE_DOWN ||
                           cur_fk == 17 || cur_fk == 22 || cur_fk == 23 ||
                           cur_fk == 11 || cur_fk == 24 || cur_fk == 32 ||
                           (cur_fk == 0 && cur_node && cur_node->op == GGML_OP_MUL_MAT));
        if (!trig) return;
        const size_t hi_p = std::min(sched_order.size(), cur_ui + 12u);
        for (size_t uk = cur_ui + 1u; uk < hi_p; ++uk) {
            const OpUnit& u_n = op_units[sched_order[uk]];
            const ggml_tensor* nn = cgraph->nodes[u_n.node_idx];
            if (!nn || !nn->src[0] || st.is_tensor_written(nn->src[0])) continue;
            if (nn->op != GGML_OP_MUL_MAT && u_n.fuse_kind != 17 && u_n.fuse_kind != 22 &&
                u_n.fuse_kind != 23 && u_n.fuse_kind != 11 && u_n.fuse_kind != 24) continue;
            const ggml_tensor* w = nn->src[0];
            const void* pf_ptr = nullptr;
            size_t pf_bytes = 0u;
            bool is_c11 = false;
            int pf_kind = 0;
            const unsigned pf_mask = kfd_config().side_pf_mask;
            if ((pf_mask & 1u) != 0u) {
                if (auto c11 = ctx->registry->find_c11(w)) {
                    pf_ptr = c11->data_ptr;
                    pf_bytes = std::min<size_t>(c11->alloc.size, 16ULL << 20);
                    is_c11 = true;
                    pf_kind = 1;
                }
            }
            if (!pf_ptr && (pf_mask & 2u) != 0u) {
                if (auto hp = ctx->registry->find_hc_pack(w)) {
                    pf_ptr = hp->ptr;
                    pf_bytes = std::min<size_t>(hp->pack_bytes, 16ULL << 20);
                    pf_kind = 2;
                }
            }
            if (!pf_ptr && (pf_mask & 4u) != 0u && nn->op == GGML_OP_MUL_MAT && ggml_is_contiguous(w)) {
                const size_t wb = ggml_nbytes(w);
                if (wb >= (4ULL << 20) && wb <= (24ULL << 20)) {
                    pf_ptr = w->data;
                    pf_bytes = std::min<size_t>(wb, 16ULL << 20);
                    pf_kind = 3;
                }
            }
            if (!pf_ptr || pf_bytes < 64u) continue;
            const uint32_t n_lines = static_cast<uint32_t>(pf_bytes >> 6);
            if (n_lines == 0u) continue;
            if (!runtime.is_gpu_mapped(pf_ptr, static_cast<size_t>(n_lines) * 64u)) {
                static std::atomic<uint32_t> dbg_pf_um{0u};
                if (dbg_pf_um.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                    std::fprintf(stderr, "[side-pf-unmapped] kind=%d op=%s ptr=%p bytes=%zu\n",
                                 pf_kind, ggml_op_name(nn->op), pf_ptr, static_cast<size_t>(n_lines) * 64u);
                }
                continue;
            }
            bool dup = false;
            for (uint32_t si = 0u; si < pf_count; ++si) {
                if (pf_seen[si] == pf_ptr) { dup = true; break; }
            }
            if (dup) continue;
            const uint32_t n_wg = (pf_tok_m == 1u && (is_c11 || w->type == GGML_TYPE_BF16) && pf_bytes >= (8ULL << 20)) ? 9u : 6u;
            if (n_wg == 0u) continue;
            ArgBuf pfa;
            pfa.ptr(pf_ptr);
            pfa.u32(n_lines);
            pfa.u32(n_wg);
            if (pfa.size != kfd_abi::k_prefetch_64b_bytes) return;
            static_assert(kfd_abi::k_prefetch_64b_bytes == 16u);
            const int ss_mode = kfd_config().side_sync;
            if (ss_mode == 2) {
                runtime.flush();
                runtime.finish();
                runtime.dump_gpu_ptr_info(pf_ptr, static_cast<size_t>(n_lines) * 64u, "q0 BEFORE");
                std::fprintf(stderr, "[side-sync] q0 LAUNCH #%u kind=%d op=%s ptr=%p lines=%u wg=%u\n",
                             pf_count + 1u, pf_kind, ggml_op_name(nn->op), pf_ptr, n_lines, n_wg);
                std::fflush(stderr);
                if (runtime.launch_on(0, "k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa.data, pfa.size)) {
                    pf_seen[pf_count++] = pf_ptr;
                    runtime.flush();
                    runtime.finish();
                }
                std::fprintf(stderr, "[side-sync] q0 AFTER ptr=%p\n", pf_ptr);
                std::fflush(stderr);
                break;
            }
            if (ss_mode == 3) {
                const uint32_t nl3 = std::min<uint32_t>(n_lines, 16u);
                const uint32_t nw3 = 1u;
                ArgBuf pfa3;
                pfa3.ptr(pf_ptr); pfa3.u32(nl3); pfa3.u32(nw3);
                uint64_t tok = 0u;
                runtime.flush();
                runtime.finish();
                runtime.dump_gpu_ptr_info(pf_ptr, static_cast<size_t>(nl3) * 64u, "s1_tiny BEFORE");
                if (runtime.fork_side(&tok, true)) {
                    if (runtime.launch_on(1, "k_prefetch_64b", nw3, 1, 1, 256, 1, 1, pfa3.data, pfa3.size)) {
                        runtime.kick_side();
                        pf_seen[pf_count++] = pf_ptr;
                        std::fprintf(stderr, "[side-pf-go] s1_tiny #%u kind=%d ptr=%p lines=%u wg=%u\n",
                                     pf_count, pf_kind, pf_ptr, nl3, nw3);
                        runtime.join_side(tok, true);
                        runtime.flush();
                        runtime.finish();
                    } else {
                        runtime.join_side(tok, true);
                    }
                }
                std::fprintf(stderr, "[side-sync] s1_tiny AFTER ptr=%p\n", pf_ptr);
                std::fflush(stderr);
                break;
            }
            uint64_t tok = 0u;
            if (runtime.fork_side(&tok, true)) {
                if (runtime.launch_on(1, "k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa.data, pfa.size)) {
                    runtime.kick_side();
                    pf_last_tok = tok;
                    pf_seen[pf_count++] = pf_ptr;
                    if (__builtin_expect(kfd_config().side_pf_limit <= 4u, 0)) {
                        std::fprintf(stderr, "[side-pf-go] #%u kind=%d op=%s ptr=%p lines=%u wg=%u\n",
                                     pf_count, pf_kind, ggml_op_name(nn->op), pf_ptr, n_lines, n_wg);
                    }
                    if (__builtin_expect(ss_mode == 1, 0)) {
                        runtime.join_side(tok, true);
                        pf_last_tok = 0u;
                        runtime.flush();
                        runtime.finish();
                    }
                } else {
                    runtime.join_side(tok, true);
                }
            }
            break;
        }
    };

    if (ctx->registry && ctx->registry->has_soa_overlap(0, UINTPTR_MAX)) {
        std::vector<std::pair<uintptr_t, uintptr_t>> mfq8_aos_reqs;
        for (size_t u_i = 0; u_i < sched_order.size(); ++u_i) {
            const OpUnit& uu = op_units[sched_order[u_i]];
            if (uu.fuse_kind == FK_MOE_GLU && uu.moe_fused_q8 && uu.moe_fd_as && uu.sw_ag && uu.sw_au) {
                auto push_t = [&](const ggml_tensor* t) {
                    if (t && t->data && ctx->registry->has_soa_overlap(t)) {
                        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
                        mfq8_aos_reqs.emplace_back(lo, lo + ggml_nbytes(t));
                    }
                };
                push_t(uu.sw_ag); push_t(uu.sw_au); push_t(uu.moe_fd_as);
            }
        }
        if (!mfq8_aos_reqs.empty()) ctx->registry->restore_aos_batch(mfq8_aos_reqs, true, true);
    }

    for (size_t ui = 0; ui < sched_order.size(); ++ui) {
        if (ui == skip_li_tk_ui) {
            skip_li_tk_ui = SIZE_MAX;
            continue;
        }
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
            (fuse_kind == FK_MOE_DOWN && unit.moe_use_wmma) &&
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
        const OpUnit* fused_tk_unit = nullptr;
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
                    (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
                    const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                    const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                       (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    const bool elide_f32 = unit.pack_elide_f32 && !has_both;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        ArgBuf rpa;
                        rpa.ptr(unit.sk_hmid_ptr ? unit.sk_hmid_ptr : x->data); rpa.ptr(w->data);
                        rpa.ptr(elide_f32 ? nullptr : fuse_out->data); rpa.ptr(p_pad);
                        rpa.u32(ne0_); rpa.u32(ne1_); rpa.u32(lay_p.k_pad); rpa.u32(is_bf ? 2u : 1u);
                        rpa.f32(op_f32(node, 0)); rpa.f32(1.0f / static_cast<float>(ne0_));
                        rpa.u64(x->nb[1]); rpa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                        rpa.u64(fuse_out->nb[1]); rpa.u64(lay_p.d_nb1);
                        fused_ok = launch_args_static(runtime, "k_rms_norm_mul_pack_f32_v4_256", ne1_, 1, 1, 256u, 1, 1, rpa);
                        if (fused_ok) {
                            prepacked_slots[0] = sp;
                        } else {
                            ctx->registry->pack_slots[sp].cache.valid = false;
                            ctx->registry->pack_slots[sp].pin_uses = 0u;
                        }
                    }
                }
                if (!fused_ok) {
                const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                const bool use_nt = use256 && ((rows * ne0_ * 4ULL) >= (24ULL << 20));
                RmsNormMulArgs r;
                r.src = unit.sk_hmid_ptr ? unit.sk_hmid_ptr : x->data; r.w = w->data; r.dst = fuse_out->data;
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
            fused_ok = dispatch_f24_unit(st, node, w, f24_rope, f24_set_rows, fuse_out);
        } else if (fuse_kind == 2 || fuse_kind == 4) {
            if (fuse_kind == 2 && fuse_out->ne[2] == 1 && fuse_out->ne[3] == 1 &&
                (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
                const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                   (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                const bool elide_2 = unit.pack_elide_f32 && !has_both;
                PackBLayout lay_g{};
                void* p_pad = nullptr;
                const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                      elide_2 ? p_uses : 0u, &lay_g, &p_pad);
                if (sp >= 0) {
                    const ggml_tensor* ga = node->src[0];
                    const ggml_tensor* gb = extra_srcs[0];
                    const uint32_t nc_g = static_cast<uint32_t>(fuse_out->ne[0]);
                    const uint32_t m_g  = static_cast<uint32_t>(fuse_out->ne[1]);
                    ArgBuf fa;
                    fa.ptr(ga->data); fa.ptr(gb->data); fa.ptr(elide_2 ? nullptr : fuse_out->data); fa.ptr(p_pad);
                    fa.u32(nc_g); fa.u32(lay_g.k_pad); fa.u32(m_g);
                    fa.u32(static_cast<uint32_t>(GGML_GLU_OP_SWIGLU));
                    fa.f32(0.0f); fa.f32(0.0f);
                    fa.u64(ga->nb[1]); fa.u64(gb->nb[1]); fa.u64(fuse_out->nb[1]); fa.u64(lay_g.d_nb1);
                    fa.u32(is_bf ? 1u : 0u);
                    fused_ok = launch_args_static(runtime, "k_glu_swiglu_pack",
                                                  grid_for(lay_g.k_pad >> 2, 64u), grid_for(m_g, 4u), 1, 256, 1, 1, fa);
                    if (fused_ok) {
                        prepacked_slots[0] = sp;
                    } else {
                        ctx->registry->pack_slots[sp].cache.valid = false;
                        ctx->registry->pack_slots[sp].pin_uses = 0u;
                    }
                }
            }
            if (!fused_ok) {
            const ggml_tensor* ux = node->src[0];
            const ggml_tensor* uy = extra_srcs[0];
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            if (fuse_kind == 2 && !ggml_is_contiguous(uy) && n > 0u && ux->ne[0] >= 4 &&
                uy->ne[1] * uy->ne[2] * uy->ne[3] <= 65535LL &&
                ((uy->nb[1] | uy->nb[2] | uy->nb[3] | ux->nb[1] | ux->nb[2] | ux->nb[3] |
                  fuse_out->nb[1] | fuse_out->nb[2] | fuse_out->nb[3]) & 15u) == 0u) {
                static_assert(kfd_abi::k_glu_f32_v4_flat_bytes == 160u);
                const uint32_t n4_g = static_cast<uint32_t>(fuse_out->ne[0]) >> 2;
                const uint32_t ne1_g = static_cast<uint32_t>(fuse_out->ne[1]);
                const uint32_t ne2_g = static_cast<uint32_t>(fuse_out->ne[2]);
                const uint32_t ne3_g = static_cast<uint32_t>(fuse_out->ne[3]);
                const uint32_t rows_g = ne1_g * ne2_g * ne3_g;
                const bool use_nt_g = (static_cast<uint64_t>(n) * 4ULL) >= (24ULL << 20);
                const KfdFastDiv32 fd_ne1_g = kfd_make_fast_div32(ne1_g);
                const KfdFastDiv32 fd_ne2_g = kfd_make_fast_div32(ne2_g);
                ArgBuf fa;
                fa.ptr(ux->data); fa.ptr(uy->data); fa.ptr(fuse_out->data);
                fa.u64(static_cast<uint64_t>(n4_g));
                fa.u32(static_cast<uint32_t>(GGML_GLU_OP_SWIGLU)); fa.u32(0u); fa.u32(1u);
                fa.f32(0.0f); fa.f32(0.0f);
                fa.u32(ne1_g); fa.u32(ne2_g); fa.u32(ne3_g);
                fa.u32(fd_ne1_g.mul); fa.u32(fd_ne1_g.sh); fa.u32(fd_ne2_g.mul); fa.u32(fd_ne2_g.sh);
                fa.u64(ux->nb[1]); fa.u64(ux->nb[2]); fa.u64(ux->nb[3]);
                fa.u64(uy->nb[1]); fa.u64(uy->nb[2]); fa.u64(uy->nb[3]);
                fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]); fa.u64(fuse_out->nb[3]);
                fa.u32(1u); fa.u32(use_nt_g ? 1u : 0u);
                fused_ok = launch_args_static(runtime, "k_glu_f32_v4_flat",
                                              grid_for(n4_g, 256u), rows_g, 1, 256, 1, 1, fa);
            } else if (ggml_is_contiguous(ux)) {
                DecodeFusedOpArgs o;
                o.p[0] = ux->data; o.p[1] = uy->data; o.d[0] = fuse_out->data;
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
                args.ptr(ux->data); args.ptr(uy->data); args.ptr(fuse_out->data);
                args.u32(u_ne0); args.u32(u_ne1); args.u32(u_ne2); args.u32(u_ne3);
                args.u64(ux->nb[1]); args.u64(ux->nb[2]); args.u64(ux->nb[3]);
                args.u32(fd_n4.mul); args.u32(fd_n4.sh);
                args.u32(fd_ne1.mul); args.u32(fd_ne1.sh); args.u32(fd_ne2.mul); args.u32(fd_ne2.sh);
                args.u32(total4); args.u32(fuse_kind == 2 ? 1u : 0u); args.u32(use_nt ? 1u : 0u);
                fused_ok = launch_args_static(runtime, "k_act_strided_mul_f32_v4", grid_for(total4, 1024u), 1, 1, 256, 1, 1, args);
            }
            }
        } else if (fuse_kind == 3) {
            bool f3_handled = false;
            fused_ok = dispatch_fast_mv_mm(runtime, ctx->registry, node, fuse_out, extra_srcs[0],
                                           !st.is_tensor_written(node->src[0]), &f3_handled) && f3_handled;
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
                    !kfd_zip_disabled() && !st.is_tensor_written(sw_ag) && !st.is_tensor_written(sw_au)) {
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
                !st.is_tensor_written(sw_ag) && !st.is_tensor_written(sw_au)) {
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
            if (!fused_ok && (!ctx->registry || (!ctx->registry->has_soa_overlap(sw_ag) && !ctx->registry->has_soa_overlap(sw_au)))) {
                fused_ok = kfd_v2::bridge_try_dispatch_swiglu(&runtime, sw_ag, sw_au, node->src[1], fuse_out);
            }
            if (!fused_ok) {
            if (w14d_type_ok(sw_ag->type, k, true, true)) {
                #define KFD_ASSERT_MV9(sym) static_assert(kfd_abi::sym##_nargs == 9u && kfd_abi::sym##_bytes == 60u)
                #define KFD_ASSERT_SW10(sym) static_assert(kfd_abi::sym##_nargs == 10u && kfd_abi::sym##_bytes == 68u)
                KFD_ASSERT_MV9(k_mv1_r1_iq2_xxs); KFD_ASSERT_MV9(k_mv1_r1_iq3_xxs);
                KFD_ASSERT_MV9(k_mv1_r2_iq1_m);   KFD_ASSERT_MV9(k_mv1_r2_iq1_s);
                KFD_ASSERT_MV9(k_mv1_r2_iq2_s);   KFD_ASSERT_MV9(k_mv1_r2_iq2_xs);
                KFD_ASSERT_MV9(k_mv1_r2_iq4_nl);  KFD_ASSERT_MV9(k_mv1_r2_ptq1_0);
                KFD_ASSERT_MV9(k_mv1_r2_q1_0);    KFD_ASSERT_MV9(k_mv1_r2_q2_0);
                KFD_ASSERT_MV9(k_mv1_r2_q2_k);    KFD_ASSERT_MV9(k_mv1_r2_q3_k);
                KFD_ASSERT_MV9(k_mv1_r2_q4_1);    KFD_ASSERT_MV9(k_mv1_r2_q5_0);
                KFD_ASSERT_MV9(k_mv1_r2_tq1_0);   KFD_ASSERT_MV9(k_mv1_r4_iq4_xs);
                KFD_ASSERT_MV9(k_mv_sk_iq1_m);    KFD_ASSERT_MV9(k_mv_sk_iq1_s);
                KFD_ASSERT_MV9(k_mv_sk_iq2_s);    KFD_ASSERT_MV9(k_mv_sk_iq2_xs);
                KFD_ASSERT_MV9(k_mv_sk_iq2_xxs);  KFD_ASSERT_MV9(k_mv_sk_iq3_xxs);
                KFD_ASSERT_MV9(k_mv_sk_iq4_nl);   KFD_ASSERT_MV9(k_mv_sk_iq4_xs);
                KFD_ASSERT_MV9(k_mv_sk_ptq1_0);   KFD_ASSERT_MV9(k_mv_sk_q1_0);
                KFD_ASSERT_MV9(k_mv_sk_q2_0);     KFD_ASSERT_MV9(k_mv_sk_q2_k);
                KFD_ASSERT_MV9(k_mv_sk_q3_k);     KFD_ASSERT_MV9(k_mv_sk_q4_1);
                KFD_ASSERT_MV9(k_mv_sk_q5_0);     KFD_ASSERT_MV9(k_mv_sk_tq1_0);
                KFD_ASSERT_SW10(k_mv_swiglu_iq2_xs);  KFD_ASSERT_SW10(k_mv_swiglu_iq3_s);
                KFD_ASSERT_SW10(k_mv_swiglu_iq3_xxs); KFD_ASSERT_SW10(k_mv_swiglu_iq4_nl);
                KFD_ASSERT_SW10(k_mv_swiglu_iq4_xs);  KFD_ASSERT_SW10(k_mv_swiglu_ptq1_0);
                KFD_ASSERT_SW10(k_mv_swiglu_q1_0);    KFD_ASSERT_SW10(k_mv_swiglu_q2_0);
                KFD_ASSERT_SW10(k_mv_swiglu_q2_k);    KFD_ASSERT_SW10(k_mv_swiglu_q3_k);
                KFD_ASSERT_SW10(k_mv_swiglu_q4_1);    KFD_ASSERT_SW10(k_mv_swiglu_q5_0);
                KFD_ASSERT_SW10(k_mv_swiglu_tq1_0);
                #undef KFD_ASSERT_MV9
                #undef KFD_ASSERT_SW10
                const W14dTypeInfo ti = w14d_type_info(sw_ag->type);
                const bool use_w14_slc = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                         kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                args.u32(use_w14_slc ? 1u : 0u);
                char sw_kn[64];
                std::snprintf(sw_kn, sizeof(sw_kn), "k_mv_swiglu_%s", ti.sfx);
                fused_ok = launch_args(runtime, sw_kn, (n + 3u) / 4u, 1, 1, 128, 1, 1, args);
            } else if (sw_ag->type == GGML_TYPE_Q4_0 || sw_ag->type == GGML_TYPE_Q5_1) {
                const bool nt_q = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                  kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                bool ag_soa = ctx->registry && ctx->registry->find_soa_exact(sw_ag, n, k);
                bool au_soa = ctx->registry && ctx->registry->find_soa_exact(sw_au, n, k);
                if (!(ag_soa && au_soa)) {
                    kfd_ensure_aos(ctx->registry, sw_ag, false);
                    kfd_ensure_aos(ctx->registry, sw_au, false);
                    ag_soa = au_soa = false;
                }
                static_assert(kfd_abi::k_mv_sk_swiglu_q4_0_nargs == 10u &&
                              kfd_abi::k_mv_sk_swiglu_q4_0_bytes == 68u);
                static_assert(kfd_abi::k_mv_sk_swiglu_q5_1_nargs == 10u &&
                              kfd_abi::k_mv_sk_swiglu_q5_1_bytes == 68u);
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                args.u32((nt_q ? 1u : 0u) | ((ag_soa && au_soa) ? 2u : 0u));
                fused_ok = launch_args_static(runtime,
                                              sw_ag->type == GGML_TYPE_Q4_0 ? "k_mv_sk_swiglu_q4_0" : "k_mv_sk_swiglu_q5_1",
                                              n, 1, 1, 128, 1, 1, args);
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
            const bool no_wmma_ssm = kfd_config().no_wmma;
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
                    fused_ok = dispatch_f56_dec_unit(st, node, fuse_out);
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
                if (__builtin_expect(kfd_tree_state().active, 0) &&
                    S == 128u && !kda && nt == kfd_tree_state().B && ns == 1u) {
                    fused_ok = kfd_tree_dispatch_gdn_verify(runtime, ctx->registry,
                        q, k, v, node->src[3], node->src[4], state,
                        node->data, fuse_out->data, H, nt, ns, neq1, nek1, rq3, rk3,
                        q_ep, q_sc, k_ep, k_sc);
                } else {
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
            void* p1_ptr = extra_srcs[1] ? extra_srcs[1]->data : ctx->registry->ensure_zero_f32_buf();
            if (p1_ptr) {
                DecodeFusedOpArgs o;
                o.p[0] = extra_srcs[0]->data; o.p[1] = p1_ptr; o.p[2] = extra_srcs[2]->data;
                o.d[0] = fuse_out->data; o.op = 2u;
                o.u[0] = n;
                o.u[1] = extra_srcs[1] ? static_cast<uint32_t>(extra_srcs[1]->ne[0]) : 1u;
                o.u[2] = static_cast<uint32_t>(extra_srcs[2]->ne[0]);
                fused_ok = launch_decode_fused_op(runtime, grid_for(n, 256), 1, 1, 256, o);
            }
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
            if (const char* zfp = kfd_config().zipf_dump_path; zfp && fused_ok && n_rows == 1u) {
                runtime.finish();
                static std::mutex zf_mu;
                std::lock_guard<std::mutex> zf_lock(zf_mu);
                struct ZipfFileGuard {
                    FILE* f = nullptr;
                    explicit ZipfFileGuard(const char* p) : f(std::fopen(p, "w")) {}
                    ~ZipfFileGuard() { if (f) std::fclose(f); }
                };
                static ZipfFileGuard zfg(zfp);
                FILE* zf = zfg.f;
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
                if (!kfd_zip_disabled() && !st.is_tensor_written(node->src[0])) {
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
                if (k_in == 256u && !st.is_tensor_written(node->src[0])) {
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
                const bool hc17_is_q8 = (node->src[0]->type == GGML_TYPE_Q8_0);
                const bool hc17_is_q6 = (node->src[0]->type == GGML_TYPE_Q6_K);
                const bool hc17_q8_soa = hc17_is_q8 && ctx->registry &&
                    ((n_embd & 15u) == 0u) &&
                    ctx->registry->find_soa_exact(node->src[0], n_embd * 4u, 256u);
                const bool hc17_q6_soa = hc17_is_q6 && ctx->registry &&
                    ((n_embd & 3u) == 0u) &&
                    ctx->registry->find_soa_exact(node->src[0], n_embd * 4u, 256u);
                if ((hc17_is_q8 || hc17_is_q6) && !hc17_q8_soa && !hc17_q6_soa &&
                    ctx->registry && ctx->registry->has_soa_overlap(node->src[0])) {
                    kfd_ensure_aos(ctx->registry, node->src[0], true);
                }
                const uint64_t hc17_w_nb1 = (hc17_q8_soa || hc17_q6_soa) ? (node->src[0]->nb[1] | (1ULL << 63)) : node->src[0]->nb[1];
                const bool hc17_is_bf16 = (node->src[0]->type == GGML_TYPE_BF16);
                const bool hc17_has_tt2 = hc17_is_q8 || hc17_is_bf16;
                const char* hc17_q6_kn = hc17_q6_soa ? "k_wmma_hc_pre_q6_k_soa_pack_tt2" : "k_wmma_hc_pre_q6_k_pack_tt2";
                const char* hc17_kn_tt1 = hc17_is_q8 ? "k_wmma_hc_pre_q8_0_pack" : (hc17_is_q6 ? hc17_q6_kn : "k_wmma_hc_pre_bf16_pack");
                const char* hc17_kn_tt2 = hc17_is_q8 ? "k_wmma_hc_pre_q8_0_pack_tt2" : (hc17_is_q6 ? hc17_q6_kn : "k_wmma_hc_pre_bf16_pack_tt2");
                const KfdTuneKey hc17_tkey{TUNE_HC_PRE_TT, static_cast<uint32_t>(node->src[0]->type), nt_hc, n_embd, 4u};
                int hc17_tknob = 0;
                const bool hc17_whole = hc17_has_tt2 && kfd_autotune_whole() && nt_hc >= 32u && ctx->registry;
                if (hc17_whole) {
                    hc17_tknob = kfd_autotune_select(hc17_tkey, (nt_hc >= 64u) ? 1 : 0, 2);
                }
                const bool hc17_have_tknob = hc17_has_tt2 && (hc17_whole || KfdAutotuneCache::instance().lookup(hc17_tkey, hc17_tknob));
                const bool hc17_force_tt1 = kfd_config().hc_pre_tt1;
                const bool use_tt2 = hc17_is_q6 || (!hc17_force_tt1 && hc17_has_tt2 && (hc17_have_tknob ? (hc17_tknob == 1) : (nt_hc >= 64u)));
                const char* hc17_kn = use_tt2 ? hc17_kn_tt2 : hc17_kn_tt1;
                const uint32_t hc17_nt_t = use_tt2 ? ((nt_hc + 63u) / 64u) : ((nt_hc + 31u) / 32u);
                const uint32_t hc17_mt = (n_embd + 63u) / 64u;
                const bool no_hc_f16_elide_rt = kfd_config().no_hc_f16_elide;
                const void* hc17_x_ptr = extra_srcs[0]->data;
                uint64_t hc17_x_nb1 = extra_srcs[0]->nb[1];
                uint64_t hc17_x_nb2 = extra_srcs[0]->nb[2];
                bool hc17_x_is_f16 = false;
                int hc17_x_slot = -1;
                if (!no_hc_f16_elide_rt && (hc17_is_q8 || hc17_is_bf16 || hc17_is_q6) && nt_hc >= 24u && ctx->registry &&
                    extra_srcs[0]->type == GGML_TYPE_F32 && extra_srcs[0]->ne[1] == 4) {
                    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                        const auto& pc = ctx->registry->pack_slots[s].cache;
                        if (pc.valid && !pc.is_bf16 && pc.src_type == GGML_TYPE_F32 &&
                            pc.src_ptr == extra_srcs[0]->data &&
                            extra_srcs[0]->nb[0] == 4u &&
                            extra_srcs[0]->nb[1] == static_cast<size_t>(n_embd) * 4u &&
                            pc.s_nb1 == extra_srcs[0]->nb[2] &&
                            pc.m == nt_hc && pc.k == n_embd * 4u &&
                            pc.batch2 == 1u && pc.batch3 == 1u &&
                            pc.d_nb1 >= static_cast<uint64_t>(n_embd) * 8u &&
                            (pc.d_nb1 & 15u) == 0u) {
                            auto& sl = ctx->registry->pack_slots[s];
                            sl.cache.lru = ++ctx->registry->pack_lru_clock;
                            sl.in_use = true;
                            hc17_x_ptr = pc.dst_ptr;
                            hc17_x_nb1 = (static_cast<uint64_t>(n_embd) * 2ULL) | (1ULL << 63);
                            hc17_x_nb2 = pc.d_nb1;
                            hc17_x_is_f16 = true;
                            hc17_x_slot = s;
                            break;
                        }
                    }
                }
                auto run_hc17 = [&](const ArgBuf& fa, void* dst_p, void* pb_p, void* pf_p, uint64_t pb_nb1, uint64_t pf_nb1) -> bool {
                    if (!hc17_is_q6 && !hc17_x_is_f16 && kfd_v2::bridge_try_dispatch_hc_pre_pack(
                            &runtime, ctx->registry ? &ctx->registry->autotune_ts_buf : nullptr,
                            static_cast<int>(node->src[0]->type),
                            node->src[0]->data, node->src[1]->data, extra_srcs[0]->data,
                            dst_p, pb_p, pf_p,
                            n_embd, nt_hc, op_f32(fuse_out, 0),
                            hc17_w_nb1, node->src[1]->nb[1],
                            extra_srcs[0]->nb[1], extra_srcs[0]->nb[2],
                            fuse_out->nb[1], pb_nb1, pf_nb1)) {
                        return true;
                    }
                    return launch_args(runtime, hc17_kn, hc17_mt * hc17_nt_t, 1, 1, 256, 1, 1, fa);
                };
                if (nt_hc >= 24u && (hc17_is_bf16 || hc17_is_q8 || hc17_is_q6) &&
                    (unit.pack_bf16_b || unit.pack_f16_b)) {
                    PackBLayout lb_lay{}, lf_lay{};
                    void* p_bf16 = nullptr; void* p_f16 = nullptr;
                    int s_bf16 = -1, s_f16 = -1;
                    if (unit.pack_bf16_b) {
                        s_bf16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_bf16_b, true,  hc17_x_slot, unit.pack_elide_f32 ? unit.pack_bf16_uses : 0u, &lb_lay, &p_bf16);
                        if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].in_use = true;
                    }
                    if (unit.pack_f16_b)  s_f16  = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_f16_b,  false, s_bf16 >= 0 ? s_bf16 : hc17_x_slot, unit.pack_elide_f32 ? unit.pack_f16_uses  : 0u, &lf_lay, &p_f16, hc17_x_slot);
                    const bool elide_17 = unit.pack_elide_f32 && (!unit.pack_bf16_b || s_bf16 >= 0) && (!unit.pack_f16_b || s_f16 >= 0);
                    if (s_bf16 >= 0 || s_f16 >= 0) {
                        if (!elide_17) {
                            if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].pin_uses = 0;
                            if (s_f16  >= 0) ctx->registry->pack_slots[s_f16 ].pin_uses = 0;
                        }
                        prepacked_slots[0] = s_bf16; prepacked_slots[1] = s_f16;
                        ArgBuf fa;
                        fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(hc17_x_ptr);
                        fa.ptr(elide_17 ? nullptr : fuse_out->data); fa.ptr(p_bf16); fa.ptr(p_f16);
                        fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                        fa.u64(hc17_w_nb1); fa.u64(node->src[1]->nb[1]);
                        fa.u64(hc17_x_nb1); fa.u64(hc17_x_nb2);
                        fa.u64(fuse_out->nb[1]); fa.u64(p_bf16 ? lb_lay.d_nb1 : 0u); fa.u64(p_f16 ? lf_lay.d_nb1 : 0u);
                        fused_ok = run_hc17(fa, elide_17 ? nullptr : fuse_out->data, p_bf16, p_f16,
                                            p_bf16 ? lb_lay.d_nb1 : 0u, p_f16 ? lf_lay.d_nb1 : 0u);
                        if (!fused_ok) {
                            if (s_bf16 >= 0) {
                                ctx->registry->pack_slots[s_bf16].cache.valid = false;
                                ctx->registry->pack_slots[s_bf16].pin_uses = 0u;
                            }
                            if (s_f16 >= 0) {
                                ctx->registry->pack_slots[s_f16].cache.valid = false;
                                ctx->registry->pack_slots[s_f16].pin_uses = 0u;
                            }
                            prepacked_slots[0] = -1; prepacked_slots[1] = -1;
                        }
                    }
                }
                if (!fused_ok) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(hc17_x_ptr); fa.ptr(fuse_out->data);
                fa.ptr(nullptr); fa.ptr(nullptr);
                fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                fa.u64(hc17_w_nb1); fa.u64(node->src[1]->nb[1]);
                fa.u64(hc17_x_nb1); fa.u64(hc17_x_nb2);
                fa.u64(fuse_out->nb[1]); fa.u64(0u); fa.u64(0u);
                fused_ok = run_hc17(fa, fuse_out->data, nullptr, nullptr, 0u, 0u);
                }
                if (hc17_x_slot >= 0 && ctx->registry->pack_slots[hc17_x_slot].pin_uses > 0u) {
                    --ctx->registry->pack_slots[hc17_x_slot].pin_uses;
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
            if (h17_ok && k_in == 256u && !st.is_tensor_written(node->src[0])) {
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
                    {
                        const KfdTuneKey hkey{TUNE_HC_NT, 3u, nt_p, n_embd, 4u};
                        int hknob = 0;
                        if (kfd_autotune_whole()) {
                            h.kfd_slc = kfd_autotune_select(hkey, 0, 2) ? 1u : 2u;
                        } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                            h.kfd_slc = hknob ? 1u : 2u;
                        }
                    }
                    {
                        const KfdTuneKey kkey{TUNE_HC_POST_KERN, 3u, nt_p, n_embd, 4u};
                        int ksel = -1;
                        if (kfd_autotune_whole()) {
                            const int nc = (nt_p >= 64u && h.h_dst != h.residual && ctx->registry &&
                                            !kfd_config().v2_prefill_hsaco) ? 6 : 1;
                            ksel = kfd_autotune_select(kkey, 0, nc);
                        }
                        fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false, ksel,
                                                     ctx->registry ? &ctx->registry->autotune_ts_buf : nullptr);
                        if (!fused_ok) {
                            ctx->registry->pack_slots[s_f16].cache.valid = false;
                            ctx->registry->pack_slots[s_f16].pin_uses = 0u;
                            prepacked_slots[0] = -1;
                        }
                    }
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
                h.kfd_slc = (wd->type == GGML_TYPE_BF16) ? 1u : 0u;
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
            h.flag = 0u;
            const KfdTuneKey hkey{TUNE_HC_NT, 5u, nt, n_embd, hc};
            int hknob = 0;
            if (kfd_autotune_whole()) {
                const int hsel = kfd_autotune_select(hkey, 0, (nt >= 128u && fuse_out->data != res->data) ? 2 : 1);
                h.flag = hsel ? 2u : 4u;
            } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                h.flag = hknob ? 2u : 4u;
            }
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
                    {
                        const KfdTuneKey hkey{TUNE_HC_NT, 6u, nt_p, n_embd, 4u};
                        int hknob = 0;
                        if (kfd_autotune_whole()) {
                            h.kfd_slc = kfd_autotune_select(hkey, 0, 2) ? 1u : 2u;
                        } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                            h.kfd_slc = hknob ? 1u : 2u;
                        }
                    }
                    {
                        const KfdTuneKey kkey{TUNE_HC_POST_KERN, 6u, nt_p, n_embd, 4u};
                        int ksel = -1;
                        if (kfd_autotune_whole()) {
                            const int nc = (nt_p >= 64u && h.h_dst != h.residual && ctx->registry &&
                                            !kfd_config().v2_prefill_hsaco) ? 6 : 1;
                            ksel = kfd_autotune_select(kkey, 0, nc);
                        }
                        fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false, ksel,
                                                     ctx->registry ? &ctx->registry->autotune_ts_buf : nullptr);
                        if (!fused_ok) {
                            ctx->registry->pack_slots[s_f16].cache.valid = false;
                            ctx->registry->pack_slots[s_f16].pin_uses = 0u;
                            prepacked_slots[0] = -1;
                        }
                    }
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
                    {
                        const KfdTuneKey kkey{TUNE_HC_POST_KERN, 6u, nt_p, n_embd, 4u};
                        int ksel = -1;
                        if (kfd_autotune_whole()) {
                            const int nc = (nt_p >= 64u && h.h_dst != h.residual && ctx->registry &&
                                            !kfd_config().v2_prefill_hsaco) ? 6 : 1;
                            ksel = kfd_autotune_select(kkey, 0, nc);
                        }
                        fused_ok = launch_hc_post_op(runtime, nt_p, 1, 256, h, false, ksel,
                                                     ctx->registry ? &ctx->registry->autotune_ts_buf : nullptr);
                    }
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
            h.kfd_slc = (mm21->src[0]->type == GGML_TYPE_BF16) ? 1u : 0u;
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
            if (ci.inplace_s1_dst) {
                DecodeFusedOpArgs o;
                o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data; o.p[3] = nullptr;
                o.d[0] = ci.cpy_node->data; o.d[1] = ci.silu_node->data;
                o.op = 16u;
                o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = 1u;
                o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
                o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
                o.s[4] = cf->nb[1]; o.s[5] = sd_nb2;
                o.s[6] = ci.silu_node->nb[1]; o.s[7] = ci.silu_node->nb[2];
                fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
            } else {
                ArgBuf ca;
                ca.ptr(si->data); ca.ptr(qv->data); ca.ptr(cf->data); ca.ptr(nullptr);
                ca.ptr(ci.cpy_node->data); ca.ptr(ci.silu_node->data);
                ca.u32(nr); ca.u32(nt_c); ca.u32(ns); ca.u32(1u);
                ca.u64(si->nb[1]); ca.u64(si->nb[2]);
                ca.u64(qv->nb[0]); ca.u64(qv->nb[2]);
                ca.u64(cf->nb[1]); ca.u64(sd_nb2);
                ca.u64(ci.silu_node->nb[1]); ca.u64(ci.silu_node->nb[2]);
                fused_ok = launch_args_static(runtime, "k_concat_ssm_conv_bias_silu_f32",
                                              grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, 1, 1, ca);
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
                    const bool g_v4 = (gr->src[0]->type == GGML_TYPE_F32 && (g_nc & 3u) == 0 && aligned16(gr->src[0]->data) && aligned16(tmp_gr) &&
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
            if (__builtin_expect(kfd_tree_state().active, 0) && nt_c == kfd_tree_state().B && ns == 1u) {
                fused_ok = kfd_tree_dispatch_conv_verify(runtime, ctx->registry, si, qv, cf,
                                                         fuse_out2, fuse_out, nr, nt_c, ns, sd_nb2_20);
            } else if (nt_c == 1u) {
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
                if (fuse_umode != 0) {
                    const uintptr_t si_lo = reinterpret_cast<uintptr_t>(si->data);
                    const uintptr_t sd_lo = reinterpret_cast<uintptr_t>(fuse_out2->data);
                    const bool st_same_20 = (si_lo == sd_lo) || ranges_overlap(tensor_range(si), tensor_range(fuse_out2));
                    const bool can_mall16 = !st_same_20 && (nt_c >= 64u) && ((nr & 63u) == 0u) &&
                                            (qv->nb[1] == 4u) && (qv->nb[0] == fuse_out->nb[1]) &&
                                            aligned16(fuse_out->data) && ((fuse_out->nb[1] & 15u) == 0u) &&
                                            ((qv->nb[0] & 15u) == 0u) && (cf->nb[0] == 4u);
                    if (can_mall16) {
                        const uint32_t gx16 = (nr + 63u) / 64u;
                        const uint32_t flg16 = 3u | 8u; // fused_cat(2) | do_silu(1) | seq_inplace(8)
                        ArgBuf fa16;
                        fa16.ptr(qv->data); fa16.ptr(cf->data); fa16.ptr(fuse_out->data);
                        fa16.u32(4u); fa16.u32(nr); fa16.u32(nt_c); fa16.u32(ns);
                        fa16.u64(qv->nb[0]); fa16.u64(qv->nb[2]); fa16.u64(cf->nb[1]);
                        fa16.u64(fuse_out->nb[1]); fa16.u64(fuse_out->nb[2]);
                        fa16.u32(flg16);
                        fa16.ptr(si->data); fa16.u64(si->nb[1]); fa16.u64(si->nb[2]);
                        fa16.ptr(fuse_out2->data); fa16.u64(12u); fa16.u64(sd_nb2_20);
                        fused_ok = launch_args_static(runtime, "k_mall_ssm_conv_f32_64x64", gx16, 1u, ns, 256, 1, 1, fa16);
                    } else {
                        DecodeFusedOpArgs o;
                        o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data; o.p[3] = nullptr;
                        o.d[0] = fuse_out2->data; o.d[1] = fuse_out->data;
                        o.op = 16u;
                        o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = 1u;
                        o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
                        o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
                        o.s[4] = cf->nb[1]; o.s[5] = sd_nb2_20;
                        o.s[6] = fuse_out->nb[1]; o.s[7] = fuse_out->nb[2];
                        fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
                    }
                } else {
                    ArgBuf ca;
                    ca.ptr(si->data); ca.ptr(qv->data); ca.ptr(cf->data); ca.ptr(nullptr);
                    ca.ptr(fuse_out2->data); ca.ptr(fuse_out->data);
                    ca.u32(nr); ca.u32(nt_c); ca.u32(ns); ca.u32(1u);
                    ca.u64(si->nb[1]); ca.u64(si->nb[2]);
                    ca.u64(qv->nb[0]); ca.u64(qv->nb[2]);
                    ca.u64(cf->nb[1]); ca.u64(sd_nb2_20);
                    ca.u64(fuse_out->nb[1]); ca.u64(fuse_out->nb[2]);
                    fused_ok = launch_args_static(runtime, "k_concat_ssm_conv_bias_silu_f32",
                                                  grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, 1, 1, ca);
                }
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
                if ((unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr) && ne3_ == 1u) {
                    const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                    const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                       (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    const bool elide_28 = unit.pack_elide_f32 && !has_both;
                    PackBLayout lb_lay{};
                    void* p_pad = nullptr;
                    const int s_pad = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                             elide_28 ? p_uses : 0u, &lb_lay, &p_pad);
                    if (s_pad >= 0) {
                        ArgBuf ga;
                        ga.ptr(x->data); ga.ptr(w->data); ga.ptr(z->data);
                        ga.ptr(elide_28 ? nullptr : fuse_out->data); ga.ptr(p_pad);
                        ga.u32(ne0_); ga.u32(ne1_); ga.u32(ne2_); ga.u32(ne3_);
                        ga.u32(lb_lay.k_pad); ga.u32(static_cast<uint32_t>(fuse_umode) | (is_bf ? 0u : 2u));
                        ga.f32(op_f32(node, 0));
                        ga.u64(x->nb[1]); ga.u64(x->nb[2]); ga.u64(x->nb[3]);
                        ga.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                        ga.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                        ga.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                        ga.u64(z->nb[1]); ga.u64(z->nb[2]); ga.u64(z->nb[3]);
                        ga.u64(fuse_out->nb[1]); ga.u64(fuse_out->nb[2]); ga.u64(fuse_out->nb[3]);
                        ga.u64(lb_lay.d_nb1);
                        fused_ok = launch_args_static(runtime, "k_rms_norm_mul_gate_pack_bf16",
                                                      grid_for(rows, 8), 1, 1, 256, 1, 1, ga);
                        if (fused_ok) {
                            prepacked_slots[0] = s_pad;
                        } else {
                            ctx->registry->pack_slots[s_pad].cache.valid = false;
                            ctx->registry->pack_slots[s_pad].pin_uses = 0u;
                        }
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
        } else if (fuse_kind == 0 && node->op == GGML_OP_DSV4_HC_PRE &&
                   (unit.pack_bf16_b || unit.pack_f16_b)) {
            PackBLayout lb_lay{}, lf_lay{};
            void* p_bf16 = nullptr; void* p_f16 = nullptr;
            int s_bf16 = -1, s_f16 = -1;
            if (unit.pack_bf16_b) {
                s_bf16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_bf16_b, true, -1,
                                                unit.pack_elide_f32 ? unit.pack_bf16_uses : 0u, &lb_lay, &p_bf16);
                if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].in_use = true;
            }
            if (unit.pack_f16_b) {
                s_f16 = kfd_alloc_prepack_slot(runtime, ctx->registry, unit.pack_f16_b, false, s_bf16,
                                               unit.pack_elide_f32 ? unit.pack_f16_uses : 0u, &lf_lay, &p_f16);
            }
            const bool elide_hc = unit.pack_elide_f32 && (!unit.pack_bf16_b || s_bf16 >= 0) && (!unit.pack_f16_b || s_f16 >= 0);
            if (s_bf16 >= 0 || s_f16 >= 0) {
                if (!elide_hc) {
                    if (s_bf16 >= 0) ctx->registry->pack_slots[s_bf16].pin_uses = 0;
                    if (s_f16  >= 0) ctx->registry->pack_slots[s_f16 ].pin_uses = 0;
                }
                prepacked_slots[0] = s_bf16; prepacked_slots[1] = s_f16;
                const ggml_tensor* s0 = node->src[0];
                const ggml_tensor* s1 = node->src[1];
                const uint32_t n_embd = static_cast<uint32_t>(s0->ne[0]);
                const uint32_t hc     = static_cast<uint32_t>(s0->ne[1]);
                const uint32_t nt     = static_cast<uint32_t>(s0->ne[2]);
                const uint32_t gated  = op_i32(node, 1) != 0 ? 1u : 0u;
                Dsv4HcOpArgs h;
                h.p0 = s0->data; h.p1 = s1->data; h.p2 = p_bf16; h.p3 = p_f16;
                h.dst = elide_hc ? nullptr : node->data;
                h.n_embd = n_embd; h.hc = hc; h.n_tokens = nt; h.bx = 256u; h.flag = gated; h.f0 = op_f32(node, 0);
                h.nb[0] = s0->nb[1]; h.nb[1] = s0->nb[2];
                h.nb[2] = s1->nb[0]; h.nb[3] = s1->nb[1]; h.nb[4] = s1->nb[2]; h.nb[5] = node->nb[1];
                h.nb[6] = p_bf16 ? lb_lay.d_nb1 : 0u;
                h.nb[7] = p_f16  ? lf_lay.d_nb1 : 0u;
                h.op = 1u;
                const KfdTuneKey hkey{TUNE_HC_NT, 1u | (gated << 8), nt, n_embd, hc};
                int hknob = 0;
                if (kfd_autotune_whole()) {
                    const int hsel = kfd_autotune_select(hkey, 0, (nt >= 128u && ctx->registry) ? 2 : 1);
                    h.flag = gated | (hsel ? 2u : 4u);
                } else if (KfdAutotuneCache::instance().lookup(hkey, hknob)) {
                    h.flag = gated | (hknob ? 2u : 4u);
                }
                fused_ok = launch_dsv4_hc_op(runtime, grid_for(n_embd >> 2, 256u), nt, 1, 256u, h);
                if (!fused_ok) {
                    if (s_bf16 >= 0) {
                        ctx->registry->pack_slots[s_bf16].cache.valid = false;
                        ctx->registry->pack_slots[s_bf16].pin_uses = 0u;
                    }
                    if (s_f16 >= 0) {
                        ctx->registry->pack_slots[s_f16].cache.valid = false;
                        ctx->registry->pack_slots[s_f16].pin_uses = 0u;
                    }
                    prepacked_slots[0] = -1; prepacked_slots[1] = -1;
                }
            }
            if (!fused_ok) {
                fused_ok = dispatch_op(runtime, ctx->registry, node, false, nullptr, false, false, nullptr, nullptr);
            }
        } else if (fuse_kind == 0 && node->op == GGML_OP_GLU &&
                   op_i32(node, 0) >= 0 && op_i32(node, 0) < GGML_GLU_OP_COUNT &&
                   (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
            const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
            const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                               (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
            const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
            const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
            const bool elide_g = unit.pack_elide_f32 && !has_both;
            PackBLayout lay_g{};
            void* p_pad = nullptr;
            const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                  elide_g ? p_uses : 0u, &lay_g, &p_pad);
            if (sp >= 0) {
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
                if (fused_ok) {
                    prepacked_slots[0] = sp;
                } else {
                    ctx->registry->pack_slots[sp].cache.valid = false;
                    ctx->registry->pack_slots[sp].pin_uses = 0u;
                }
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
            if (__builtin_expect(kfd_tree_state().active, 0) && nt == kfd_tree_state().B && ns == 1u &&
                ((fused_cat && !x_tc && st_in) || (!fused_cat && node->src[0]->ne[0] == static_cast<int64_t>(3u + nt)))) {
                fused_ok = kfd_tree_dispatch_conv_verify(
                    runtime, ctx->registry,
                    fused_cat ? st_in : node->src[0],
                    fused_cat ? src_t : nullptr,
                    coef, st_out, fuse_out, nr, nt, ns, unit.mc_so_nb2,
                    (unit.mc_flags & 1u) != 0u, !fused_cat);
            } else if (ok_mc) {
                const uint64_t s_nb1 = fused_cat ? (x_tc ? src_t->nb[1] : src_t->nb[0]) : src_t->nb[1];
                const uint64_t s_nb2 = src_t->nb[2];
                const uintptr_t d_lo = reinterpret_cast<uintptr_t>(fuse_out->data);
                const uintptr_t x_lo = reinterpret_cast<uintptr_t>(src_t->data);
                const uint64_t n_tiles_t64 = (static_cast<uint64_t>(nt) + 63ULL) / 64ULL;
                const bool phased_ip = fused_cat && !x_tc && ns == 1u && !(unit.mc_flags & 8u) &&
                                       !unit.mc_bounce_ptr && !kfd_config().no_ssm_phased &&
                                       (d_lo < x_lo) &&
                                       ranges_overlap(tensor_range(fuse_out), tensor_range(src_t)) &&
                                       (fuse_out->nb[1] == src_t->nb[0]) && (src_t->nb[0] > 0u) &&
                                       ((x_lo - d_lo) >= 67ULL * src_t->nb[0]) &&
                                       (n_tiles_t64 > 0ULL && n_tiles_t64 <= 65535ULL);
                if (phased_ip) {
                    const uint64_t row_b      = src_t->nb[0];
                    const uint64_t gap_b      = static_cast<uint64_t>(x_lo - d_lo);
                    const uint64_t t_step64   = ((gap_b - 3ULL * row_b) / row_b) & ~63ULL;
                    const uint32_t n_tiles_t  = static_cast<uint32_t>(n_tiles_t64);
                    const uint32_t step_tiles = static_cast<uint32_t>(
                        std::min<uint64_t>(std::max<uint64_t>(t_step64 / 64ULL, 1ULL), n_tiles_t));
                    fused_ok = true;
                    for (uint32_t t_off = 0u; t_off < n_tiles_t && fused_ok; t_off += step_tiles) {
                        if (t_off > 0u) fused_ok = runtime.barrier();
                        if (!fused_ok) break;
                        const uint32_t gy_p = std::min(step_tiles, n_tiles_t - t_off);
                        const uint32_t flg_p = (unit.mc_flags & 0xffffu) | (t_off << 16);
                        ArgBuf fargs;
                        fargs.ptr(src_t->data); fargs.ptr(coef->data); fargs.ptr(fuse_out->data);
                        fargs.u32(4u); fargs.u32(nr); fargs.u32(nt); fargs.u32(ns);
                        fargs.u64(s_nb1); fargs.u64(s_nb2); fargs.u64(coef->nb[1]);
                        fargs.u64(fuse_out->nb[1]); fargs.u64(fuse_out->nb[2]);
                        fargs.u32(flg_p);
                        fargs.ptr(st_in_ptr);
                        fargs.u64(st_in ? st_in->nb[1] : 0u);
                        fargs.u64(st_in ? st_in->nb[2] : 0u);
                        fargs.ptr(st_out ? st_out->data : nullptr);
                        fargs.u64(st_out ? unit.mc_so_nb1 : 0u);
                        fargs.u64(st_out ? unit.mc_so_nb2 : 0u);
                        fused_ok = launch_args(runtime, "k_mall_ssm_conv_f32_64x64",
                                               (nr + 63u) / 64u, gy_p, ns, 256, 1, 1, fargs);
                    }
                } else {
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
            }
        } else if (fuse_kind == 61) {
            // MIT Gufo ConvEpilogue boundary fixer (replaces k_mall_ssm_conv_f32_64x64 / k_concat_ssm_conv_bias_silu_f32!)
            const ggml_tensor* coef  = (unit.conv_pf_idx >= 0) ? conv_pf_infos[unit.conv_pf_idx].coef_node
                                     : (unit.w14a_conv_idx >= 0) ? w14a_conv_infos[unit.w14a_conv_idx].coef_node
                                     : (unit.extra_srcs[0] ? unit.extra_srcs[0] : node->src[1]);
            const ggml_tensor* st_in = unit.mc_state_in;
            ggml_tensor* st_out      = unit.mc_state_out;
            const uint32_t nr = static_cast<uint32_t>(coef->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t n_tiles_t = (nt + 127u) >> 7;
            const uint64_t raw_nb1   = static_cast<uint64_t>(nr) * 4u;
            const void* st_in_ptr = st_in->data;
            bool ok_fx = true;
            bool used_st_tmp = false;
            if (st_out && ranges_overlap(tensor_range(st_in), tensor_range(st_out))) {
                void* st_tmp = ctx->registry->ensure_scratch(ggml_nbytes(st_in));
                if (!st_tmp) ok_fx = false;
                else {
                    ok_fx = launch_copy(runtime, st_in->data, st_tmp, static_cast<uint32_t>(ggml_nelements(st_in))) &&
                            runtime.barrier();
                    st_in_ptr = st_tmp;
                    used_st_tmp = true;
                }
            }
            if (ok_fx) {
                ArgBuf fa;
                fa.ptr(unit.mc_bounce_ptr); fa.ptr(coef->data); fa.ptr(st_in_ptr);
                fa.ptr(fuse_out->data); fa.ptr(st_out ? st_out->data : nullptr);
                fa.u32(nr); fa.u32(nt); fa.u32(n_tiles_t);
                fa.u64(raw_nb1); fa.u64(coef->nb[1]); fa.u64(st_in->nb[1]);
                fa.u64(fuse_out->nb[1]); fa.u64(st_out ? unit.mc_so_nb1 : 0u);
                fused_ok = launch_args_static(runtime, "k_gdp_conv_fix",
                                              (nr + 127u) >> 7, n_tiles_t, 1, 128, 1, 1, fa);
            }
            if (fused_ok && unit.conv_pf_idx >= 0 && conv_pf_infos[unit.conv_pf_idx].mid_gr) {
                if (used_st_tmp) fused_ok = runtime.barrier();
                if (fused_ok) {
                    const ConvPrefillFuseInfo& ci = conv_pf_infos[unit.conv_pf_idx];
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
                            const bool g_v4 = (gr->src[0]->type == GGML_TYPE_F32 && (g_nc & 3u) == 0 && aligned16(gr->src[0]->data) && aligned16(tmp_gr) &&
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
            skargs.ptr(unit.sk_hmid_ptr ? unit.sk_hmid_ptr : (add_t ? add_t->data : nullptr));
            skargs.u64(add_t ? add_t->nb[1] : 0u); skargs.u64(add_t ? add_t->nb[2] : 0u); skargs.u64(add_t ? add_t->nb[3] : 0u);
            skargs.ptr(a2 ? a2->data : nullptr);
            skargs.ptr(dst2 ? dst2->data : nullptr);
            skargs.u32(n2);
            skargs.u64(a2 ? a2->nb[1] : 0u); skargs.u64(a2 ? a2->nb[2] : 0u); skargs.u64(a2 ? a2->nb[3] : 0u);
            skargs.u64(dst2 ? dst2->nb[1] : 0u); skargs.u64(dst2 ? dst2->nb[2] : 0u); skargs.u64(dst2 ? dst2->nb[3] : 0u);
            fused_ok = launch_args_static(runtime, "k_mm_smallk_f32",
                                          grid_for(m_s, 256u), b2 * b3, 1, 256, 1, 1, skargs);
        } else if (fuse_kind == 60) {
            const ggml_tensor* a1 = node->src[0];
            const ggml_tensor* b1 = node->src[1];
            const ggml_tensor* m2 = unit.sk_add;
            const ggml_tensor* v2 = unit.sk_a2;
            ggml_tensor* h_mid = fuse_out;
            ggml_tensor* h_out = unit.sk_dst2;
            ggml_tensor* y_out = fuse_out2;
            const uint32_t m_s = static_cast<uint32_t>(b1->ne[1]);
            ArgBuf pa;
            pa.ptr(a1->data); pa.ptr(b1->data); pa.ptr(unit.sk_hmid_ptr ? unit.sk_hmid_ptr : h_mid->data);
            pa.ptr(m2->data); pa.ptr(unit.sk_hout_ptr ? unit.sk_hout_ptr : h_out->data); pa.ptr(v2->data); pa.ptr(y_out->data);
            pa.u32(m_s); pa.u32(unit.mc_flags & 1u);
            pa.u64(a1->nb[1]); pa.u64(m2->nb[1]); pa.u64(v2->nb[1]);
            pa.u64(b1->nb[1]); pa.u64(h_mid->nb[1]); pa.u64(h_out->nb[1]); pa.u64(y_out->nb[1]);
            fused_ok = launch_args_static(runtime, "k_mm_smallk_hc_pair_f32",
                                          grid_for(m_s, 256u), 1, 1, 256, 1, 1, pa);
        } else if (fuse_kind == 73) {
            const ggml_tensor* a1 = node->src[0];
            const ggml_tensor* b1 = node->src[1];
            const ggml_tensor* m2 = unit.sk_add;
            const ggml_tensor* v2 = unit.sk_a2;
            const ggml_tensor* rn_w = extra_srcs[0];
            ggml_tensor* h_mid = fuse_out;
            ggml_tensor* h_out = unit.sk_dst2;
            ggml_tensor* rn_out = fuse_out3;
            const uint32_t ne0_ = static_cast<uint32_t>(rn_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(rn_out->ne[1]);
            PackBLayout lay_p{};
            void* p_pad = nullptr;
            bool is_bf = false;
            bool elide_f32 = false;
            if (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr) {
                is_bf = (unit.pack_bf16_b != nullptr);
                const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                elide_f32 = unit.pack_elide_f32;
                const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                      elide_f32 ? p_uses : 0u, &lay_p, &p_pad);
                if (sp >= 0) {
                    prepacked_slots[0] = sp;
                } else {
                    p_pad = nullptr;
                    elide_f32 = false;
                }
            }
            ArgBuf rna;
            rna.ptr(a1->data); rna.ptr(b1->data);
            rna.ptr(unit.sk_hmid_ptr ? unit.sk_hmid_ptr : h_mid->data);
            rna.ptr(m2->data);
            rna.ptr(unit.sk_hout_ptr ? unit.sk_hout_ptr : h_out->data);
            rna.ptr(v2->data);
            rna.ptr(rn_w->data);
            rna.ptr(elide_f32 ? nullptr : rn_out->data);
            rna.ptr(p_pad);
            rna.u32(ne0_); rna.u32(ne1_);
            rna.u32(p_pad ? lay_p.k_pad : 0u);
            rna.u32(p_pad ? (is_bf ? 2u : 1u) : 0u);
            rna.u32(unit.mc_flags & 1u);
            rna.f32(fuse_f0); rna.f32(1.0f / static_cast<float>(ne0_));
            rna.u64(a1->nb[1]); rna.u64(m2->nb[1]); rna.u64(v2->nb[1]);
            rna.u64(rn_out->nb[1]); rna.u64(p_pad ? lay_p.d_nb1 : 0u);
            fused_ok = launch_args_static(runtime, "k_mm_smallk_hc_pair_rn_f32",
                                          ne1_, 1, 1, 256u, 1, 1, rna);
            if (!fused_ok && prepacked_slots[0] >= 0) {
                ctx->registry->pack_slots[prepacked_slots[0]].cache.valid = false;
                ctx->registry->pack_slots[prepacked_slots[0]].pin_uses = 0u;
                prepacked_slots[0] = -1;
            }
        } else if (fuse_kind == 62) {
            const ggml_tensor* a1 = node->src[0];
            const ggml_tensor* b1 = node->src[1];
            const ggml_tensor* m2 = unit.sk_add;
            const ggml_tensor* v2 = unit.sk_a2;
            const ggml_tensor* v3 = unit.sk_v3;
            ggml_tensor* h_mid = fuse_out;
            ggml_tensor* h_out = unit.sk_dst2;
            ggml_tensor* y1_out = fuse_out2;
            ggml_tensor* y2_out = unit.sk_y2_out;
            const uint32_t m_s = static_cast<uint32_t>(b1->ne[1]);
            ArgBuf qa;
            qa.ptr(a1->data); qa.ptr(b1->data); qa.ptr(unit.sk_hmid_ptr ? unit.sk_hmid_ptr : h_mid->data);
            qa.ptr(m2->data); qa.ptr(unit.sk_hout_ptr ? unit.sk_hout_ptr : h_out->data);
            qa.ptr(v2->data); qa.ptr(y1_out->data);
            qa.ptr(v3->data); qa.ptr(unit.sk_y2_ptr ? unit.sk_y2_ptr : y2_out->data);
            qa.u32(m_s); qa.u32(unit.mc_flags & 1u);
            qa.u64(a1->nb[1]); qa.u64(m2->nb[1]); qa.u64(v2->nb[1]); qa.u64(v3->nb[1]);
            qa.u64(b1->nb[1]); qa.u64(h_mid->nb[1]); qa.u64(h_out->nb[1]); qa.u64(y1_out->nb[1]); qa.u64(y2_out->nb[1]);
            fused_ok = launch_args_static(runtime, "k_mm_smallk_hc_quad_f32",
                                          grid_for(m_s, 256u), 1, 1, 256, 1, 1, qa);
        } else if (fuse_kind == 32) {
            FaSparseOpt fa_sp{unit.fa_sparse_top_k, unit.fa_sparse_base_mask};
            const FaSparseOpt* fa_sp_ptr = (fa_sp.top_k && fa_sp.base_mask) ? &fa_sp : nullptr;
            fused_ok = dispatch_f32_unit(st, node, extra_srcs[0], fuse_out, fuse_umode,
                                         unit.f32_g_nb1, unit.f32_g_nb2, unit.f32_g_nb3,
                                         unit.f32_d_nb1, unit.f32_d_nb2, unit.f32_d_nb3, fa_sp_ptr);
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
            const ggml_tensor* cnode = (unit.mega_aux_idx >= 0) ? cgraph->nodes[unit.mega_aux_idx] : nullptr;
            const ggml_tensor* conv_si = cnode ? cnode->src[0] : nullptr;
            const ggml_tensor* qkv_in  = cnode ? cnode->src[1] : nullptr;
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
            void* sync_p = (conv_si && qkv_in && conv_cf && conv_sd) ? ctx->registry->ensure_mega_sync_slot(unit.mega_slot_idx) : nullptr;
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
        } else if (fuse_kind == FK_MOE_GLU) {
            if (unit.moe_fused_q8 && unit.moe_fd_as && unit.moe_fd_probs && unit.moe_fd_out) {
                const ggml_tensor* b_mf   = node->src[1];
                const ggml_tensor* ids_mf = node->src[2];
                kfd_ensure_aos(ctx->registry, sw_ag, true);
                kfd_ensure_aos(ctx->registry, sw_au, true);
                kfd_ensure_aos(ctx->registry, unit.moe_fd_as, true);
                void* ws_mf = ctx->registry->ensure_moe_fused_q8_buf();
                if (ws_mf) {
                    ArgBuf mf;
                    mf.ptr(static_cast<const uint8_t*>(sw_ag->data) + unit.moe_ag_off);
                    mf.ptr(static_cast<const uint8_t*>(sw_au->data) + unit.moe_au_off);
                    mf.ptr(unit.moe_fd_as->data);
                    mf.ptr(b_mf->data);
                    mf.ptr(ids_mf->data);
                    mf.ptr(unit.moe_fd_probs->data);
                    mf.ptr(unit.moe_fd_out->data);
                    mf.ptr(ws_mf);
                    const uint32_t m_mf = static_cast<uint32_t>(ids_mf->ne[1]);
                    if (m_mf == 1u) {
                        fused_ok = launch_args_static(runtime, "k_moe_fused_q8_m1", 16, 1, 1, 256, 1, 1, mf);
                    } else if (m_mf >= 2u && m_mf <= 16u) {
                        const bool mfq8_dbg = kfd_config().mfq8_dbg;
                        const uint32_t gx_mf = 40u;
                        const bool is_m16 = (m_mf >= 9u);
                        mf.u64(b_mf->nb[2]);
                        mf.u64(ids_mf->nb[1]);
                        mf.u64(unit.moe_fd_probs->nb[2]);
                        mf.u64(unit.moe_fd_out->nb[1]);
                        char mf_kn[32];
                        if (is_m16) {
                            static_assert(kfd_abi::k_moe_fused_q8_m16_nargs == 13u &&
                                          kfd_abi::k_moe_fused_q8_m16_bytes == 100u);
                            mf.u32(m_mf);
                            std::snprintf(mf_kn, sizeof(mf_kn), "k_moe_fused_q8_m16");
                        } else {
                            std::snprintf(mf_kn, sizeof(mf_kn), "k_moe_fused_q8_m%u", m_mf);
                        }
                        if (__builtin_expect(mfq8_dbg, 0)) {
                            std::fprintf(stderr,
                                "[mfq8] kn=%s m=%u gx=%u b_nb2=%llu ids_nb1=%llu probs_nb2=%llu out_nb1=%llu ws=%p\n",
                                mf_kn, m_mf, gx_mf,
                                (unsigned long long)b_mf->nb[2], (unsigned long long)ids_mf->nb[1],
                                (unsigned long long)unit.moe_fd_probs->nb[2],
                                (unsigned long long)unit.moe_fd_out->nb[1], ws_mf);
                            std::fflush(stderr);
                        }
                        fused_ok = launch_args(runtime, mf_kn, gx_mf, 1, 1, 256, 1, 1, mf);
                        if (__builtin_expect(mfq8_dbg && fused_ok, 0) && runtime.barrier() && runtime.finish()) {
                            const size_t dbg_off = is_m16 ? 1123328u : 585728u;
                            uint32_t* dbg_u = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ws_mf) + dbg_off);
                            if (dbg_u[768] != 0u) {
                                std::fprintf(stderr, "[mfq8-timeout] kn=%s flag=0x%x", mf_kn, dbg_u[768]);
                                int printed = 0;
                                for (int di = 0; di < 768 && printed < 4; ++di) {
                                    if (dbg_u[di] != 0u) {
                                        std::fprintf(stderr, " [%d]=0x%x", di, dbg_u[di]);
                                        ++printed;
                                    }
                                }
                                std::fprintf(stderr, "\n");
                                std::fflush(stderr);
                                dbg_u[768] = 0u;
                                runtime.mark_host_written();
                            }
                        }
                    }
                }
            } else {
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
                const bool glu_ded_m1 = moe_has_ded_glu_m1_wmma(sw_ag->type) ||
                                        (sw_ag->type == GGML_TYPE_IQ4_XS && kfd_iq4_glu_m1());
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
                    if (!glu_soa && sw_ag->type == sw_au->type && sw_ag->nb[1] == sw_au->nb[1]) {
                        fused_ok = kfd_v2::bridge_try_dispatch_moe_glu_m1(
                            &runtime, ag_ptr, au_ptr, b->data, fuse_out->data, ids->data, bg_ptr, bu_ptr,
                            static_cast<int>(sw_ag->type), n, k, n_slots, static_cast<uint32_t>(b->ne[1]),
                            unit.moe_glu_op, fuse_f0, fuse_f1,
                            ids->nb[0], sw_ag->nb[1], sw_ag->nb[2], sw_au->nb[2],
                            b->nb[1], fuse_out->nb[0], fuse_out->nb[1],
                            bg ? bg->nb[1] : 0u, bu ? bu->nb[1] : 0u);
                    }
                    if (!fused_ok) {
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
                } else if ((sw_ag->type == GGML_TYPE_Q5_K || sw_ag->type == GGML_TYPE_Q6_K ||
                            (sw_ag->type == GGML_TYPE_IQ4_XS && kfd_iq4_glu_dedup())) &&
                           n_tokens >= 2u && n_tokens <= 16u && n_slots * n_tokens <= 256u &&
                           fuse_out->nb[0] == 4u) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    if (tbuf) {
                        const bool dedup = sw_ag->type == GGML_TYPE_IQ4_XS || kfd_moe_dedup_burst();
                        std::snprintf(kn, sizeof(kn), dedup ? "k_moe_glu_dedup_%s" : "k_moe_glu_m1_%s", type_suffix(sw_ag->type));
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
                const uint32_t avg_t_glu0 = (n_experts > 0u) ? ((P_tot + n_experts - 1u) / n_experts) : 0u;
                const bool glu_wmma_ded0 = moe_has_ded_glu_m1_wmma(sw_ag->type) ||
                    (sw_ag->type == GGML_TYPE_IQ4_XS && kfd_iq4_glu_wmma());
                const bool can_bn128_glu = glu_wmma_ded0 &&
                    (sw_ag->type == GGML_TYPE_Q4_K || sw_ag->type == GGML_TYPE_Q5_K ||
                     sw_ag->type == GGML_TYPE_Q6_K || sw_ag->type == GGML_TYPE_IQ4_XS ||
                     sw_ag->type == GGML_TYPE_Q8_0 || sw_ag->type == GGML_TYPE_MXFP4 ||
                     sw_ag->type == GGML_TYPE_Q5_1);
                const bool force_moe_bn128 = kfd_config().moe_bn128;
                const bool env_no_moe_bn128 = kfd_config().no_moe_bn128;
                uint32_t tile_bn   = 64u;
                const KfdTuneKey mbn_key{TUNE_MOE_BN, 0u, n_tokens, n_experts, n_slots};
                if (can_bn128_glu && avg_t_glu0 >= 40u) {
                    const int def_mbn = (avg_t_glu0 >= 56u) ? 1 : 0;
                    int mbn_knob = def_mbn;
                    if (env_no_moe_bn128) {
                        tile_bn = 64u;
                    } else if (force_moe_bn128) {
                        tile_bn = 128u;
                    } else if (kfd_autotune_whole()) {
                        tile_bn = (kfd_autotune_select(mbn_key, def_mbn, 2) == 1) ? 128u : 64u;
                    } else if (KfdAutotuneCache::instance().lookup(mbn_key, mbn_knob)) {
                        tile_bn = (mbn_knob == 1) ? 128u : 64u;
                    } else {
                        tile_bn = (def_mbn == 1) ? 128u : 64u;
                    }
                }
                const uint32_t b_ne1_u   = static_cast<uint32_t>(b->ne[1]);
                const PackBLayout pb_lay = kfd_compute_pack_b_layout(n_tokens, k, 1u, 1u);
                const uint32_t pack_k_pad = pb_lay.k_pad;
                const uint64_t pack_d_nb1 = pb_lay.d_nb1;
                const uint64_t pack_bytes = pb_lay.pbytes;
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
                const uint64_t probs_sz = (unit.moe_f16_bridge && b_is_unique)
                    ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t tot_sz   = meta_sz + pairs_sz + desc_sz + hist_sz + bpad_sz + probs_sz;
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
                        const bool glu_wmma_ded = moe_has_ded_glu_m1_wmma(sw_ag->type) ||
                                                  (sw_ag->type == GGML_TYPE_IQ4_XS && kfd_iq4_glu_wmma());
                        const bool use_splitgu = kfd_config().moe_splitgu;
                        const bool no_moe_panel64 = kfd_config().no_moe_panel64;
                        const bool has_splitgu64 =
                            sw_ag->type == GGML_TYPE_Q8_0 || sw_ag->type == GGML_TYPE_Q4_K ||
                            sw_ag->type == GGML_TYPE_Q5_K || sw_ag->type == GGML_TYPE_Q6_K ||
                            sw_ag->type == GGML_TYPE_IQ4_XS;
                        const bool splitgu_bn_ok = (tile_bn == 128u) || (tile_bn == 64u && has_splitgu64);
                        const bool use_panel64 = !no_moe_panel64 && unit.moe_f16_bridge &&
                                                 splitgu_bn_ok && use_splitgu && glu_wmma_ded &&
                                                 ((n & 63u) == 0u) && sw_ag->type != GGML_TYPE_MXFP4;
                        mc.panel64 = use_panel64;
                        uint32_t fl = (b_is_unique ? 4u : 0u) |
                                      (unit.moe_f16_bridge ? (use_panel64 ? 128u : 32u) : 0u);
                        if (kfd_nt_enabled() && !multi_tile_sw && wbytes_sw > (16ULL << 20) &&
                            !kfd_is_mall_pinned(sw_ag->data) && !kfd_is_mall_pinned(sw_au->data)) fl |= 1u;
                        const uint32_t p_rows_w = KfdRegistry::soa_panel_rows(sw_ag->type);
                        const bool ag_off_ok = (sw_ag->nb[1] > 0u) && ((unit.moe_ag_off % (p_rows_w * sw_ag->nb[1])) == 0u);
                        const bool au_off_ok = (sw_au->nb[1] > 0u) && ((unit.moe_au_off % (p_rows_w * sw_au->nb[1])) == 0u);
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
                            if (splitgu_bn_ok && use_splitgu) {
                                std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_glu_splitgu_%s", tile_bn, type_suffix(sw_ag->type));
                            } else {
                                std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_glu_%s", tile_bn, type_suffix(sw_ag->type));
                            }
                        } else {
                            wargs.u32(static_cast<uint32_t>(kv_type_id(sw_ag->type)));
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_glu_rare");
                        }
                        const uint32_t bx = 256u;
                        fused_ok = glu_wmma_ded && ((fl & 128u) == 0u) && kfd_v2::bridge_try_dispatch_moe_glu_db64(
                            &runtime, ctx->registry ? &ctx->registry->autotune_ts_buf : nullptr,
                            static_cast<int>(sw_ag->type), wargs.data, wargs.size,
                            m_tiles * T_max, n, k, tile_bn, kn);
                        if (!fused_ok) {
                            fused_ok = launch_args(runtime, kn, m_tiles * T_max, 1, 1, bx, 1, 1, wargs);
                        }
                        if (fused_ok) {
                            ctx->registry->moe_buf_in_use = true;
                            if (used_pack_slot >= 0) ctx->registry->pack_slots[used_pack_slot].in_use = true;
                        }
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
                const bool dn_q4_dedup = as->type == GGML_TYPE_Q4_K && kfd_q4k_down_dedup() &&
                                         fuse_out->nb[0] == 4u && probs->nb[1] == 4u &&
                                         (probs->nb[2] & 3u) == 0u && probs->nb[2] < (65536u << 2);
                const bool moe_m14_soa_tp = dn_ded_m1 && KfdRegistry::soa_type_ok(as->type);
                uint8_t dn_cm_em = 0u;
                bool down_k2 = (as->type == GGML_TYPE_MXFP4) && (n > 0u) && ((n & 255u) == 0u) && ((k & 63u) == 0u) &&
                               (nt >= 1u && nt <= 16u && ns * nt <= 256u) && KfdRegistry::mxfp4_k2_enabled() &&
                               ctx->registry->find_k2_exact(as, n, k, &dn_cm_em) &&
                               (dn_cm_em == 0u || dn_cm_em == 2u || dn_cm_em == 3u || dn_cm_em == 4u || dn_cm_em == 5u);
                if (!down_k2 && nt >= 1u && nt <= 16u && ns * nt <= 256u && as->type == GGML_TYPE_MXFP4 && n >= 256u && ((n & 255u) == 0u) && ((k & 63u) == 0u) &&
                    KfdRegistry::mxfp4_k2_enabled() && !ctx->registry->has_soa_overlap(as)) {
                    auto is_relu_op_d = [](auto&& self, const ggml_tensor* u, int dep) -> bool {
                        if (!u || dep > 4) return false;
                        if (u->op == GGML_OP_UNARY && ggml_get_unary_op(u) == GGML_UNARY_OP_RELU) return true;
                        if ((u->op == GGML_OP_VIEW || u->op == GGML_OP_CONT) && u->src[0]) return self(self, u->src[0], dep + 1);
                        return false;
                    };
                    auto is_relu2_d = [&](auto&& self, const ggml_tensor* t, int dep) -> bool {
                        if (!t || dep > 4) return false;
                        if (is_relu_op_d(is_relu_op_d, t, dep)) return true;
                        if (t->op == GGML_OP_SQR && is_relu_op_d(is_relu_op_d, t->src[0], dep + 1)) return true;
                        if (t->op == GGML_OP_MUL && t->src[0] && t->src[1] && t->src[0] == t->src[1] &&
                            is_relu_op_d(is_relu_op_d, t->src[0], dep + 1)) return true;
                        if ((t->op == GGML_OP_VIEW || t->op == GGML_OP_CONT) && t->src[0]) return self(self, t->src[0], dep + 1);
                        return false;
                    };
                    if (is_relu2_d(is_relu2_d, b, 0) && ctx->registry->ensure_soa_tensor(as, true, true, true)) {
                        down_k2 = ctx->registry->find_k2_exact(as, n, k, &dn_cm_em) &&
                                  (dn_cm_em == 0u || dn_cm_em == 2u || dn_cm_em == 3u || dn_cm_em == 4u || dn_cm_em == 5u);
                    }
                }
                const bool down_cm64 = !down_k2 && (as->type == GGML_TYPE_MXFP4) && (n > 0u) && ((k & 63u) == 0u) &&
                                       ((nt == 1u) || (nt >= 2u && nt <= 8u && dn_ded_m4 && !dn_q4_dedup &&
                                                       (fuse_out->nb[0] & 3u) == 0u && (fuse_out->nb[1] & 3u) == 0u)) &&
                                       ctx->registry->find_cm64_exact(as, n, k, &dn_cm_em) &&
                                       (dn_cm_em == 0u || dn_cm_em == 2u || dn_cm_em == 3u || dn_cm_em == 4u || dn_cm_em == 5u);
                const bool down_soa = !down_k2 && !down_cm64 && moe_m14_soa_tp && ctx->registry->find_soa_exact(as, n, k);
                if (!down_k2 && !down_cm64 && !down_soa && ctx->registry->has_soa_overlap(as)) {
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
                const uint32_t kfd_slc_val = (slc ? 1u : 0u) | ((down_cm64 || down_k2) ? (static_cast<uint32_t>(dn_cm_em) << 1) : (down_soa ? 2u : 0u));
                char kn[64];
                if (nt == 1u) {
                    const void* b_ptr     = b->data;
                    uint64_t b_nb1        = b->nb[1];
                    const void* ids_ptr   = ids->data;
                    const void* probs_ptr = probs->data;
                    uint64_t ids_nb0      = ids->nb[0];
                    bool used_mb44        = false;
                    if (copy_moe_m1_alias(fuse_out, b, ids, probs, ns, b_ptr, b_nb1, ids_ptr, ids_nb0, probs_ptr, used_mb44)) {
                        if (down_k2 && probs_ptr != nullptr) {
                            void* pbuf = ctx->registry->ensure_scratch(static_cast<size_t>(ns) * n * sizeof(float));
                            if (pbuf) {
                                ArgBuf a;
                                a.ptr(as->data); a.ptr(b_ptr); a.ptr(probs_ptr); a.ptr(pbuf);
                                a.ptr(ids_ptr); a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                                a.u32(n); a.u32(k); a.u32(ns); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                                a.u64(ids_nb0); a.u64(as->nb[1]); a.u64(as->nb[2]);
                                a.u64(b_nb1); a.u64(4u);
                                a.u64(bd ? bd->nb[1] : 0u);
                                a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                                a.u32(kfd_slc_val);
                                fused_ok = launch_args(runtime, "k_moe_down_wsum_m1_k2_mxfp4", grid_for(n, 64u), ns, 1, 256, 1, 1, a) &&
                                           runtime.barrier();
                                if (fused_ok) {
                                    ArgBuf r;
                                    r.ptr(pbuf); r.ptr(fuse_out->data);
                                    r.u32(n); r.u32(ns); r.u64(fuse_out->nb[0]);
                                    fused_ok = launch_args(runtime, "k_moe_down_wsum_m1_k2_red", grid_for(n, 256u), 1, 1, 256, 1, 1, r);
                                }
                            }
                        } else {
                        if (!down_soa && !down_cm64) {
                            fused_ok = kfd_v2::bridge_try_dispatch_moe_down_m1(
                                &runtime, as->data, b_ptr, probs_ptr, fuse_out->data,
                                ids_ptr, bd ? bd->data : nullptr, sa ? sa->data : nullptr,
                                static_cast<int>(as->type), n, k, ns,
                                static_cast<uint32_t>(b->ne[1]), sa_m,
                                ids_nb0, as->nb[1], as->nb[2], b_nb1, fuse_out->nb[0],
                                bd ? bd->nb[1] : 0u, sa ? sa->nb[0] : 0u, sa ? sa->nb[1] : 0u);
                        }
                        if (!fused_ok) {
                        if (down_cm64) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_cm_mxfp4");
                        else if (dn_ded_m1) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m1_%s", type_suffix(as->type));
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
                        if (!dn_ded_m1 && !down_cm64) a.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                        fused_ok = launch_args(runtime, kn, grid_for(n, 8u), 1, 1, 64, 1, 1, a);
                        }
                        }
                        if (fused_ok && used_mb44) ctx->registry->moe_buf_in_use = true;
                    }
                } else if (down_k2 && nt >= 2u && nt <= 16u && ns * nt <= 256u && probs != nullptr) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                    void* pbuf = tbuf ? ctx->registry->ensure_scratch(static_cast<size_t>(nt) * ns * n * sizeof(float)) : nullptr;
                    if (tbuf && pbuf) {
                        const bool probs_alias = ranges_overlap(tensor_range(fuse_out), tensor_range(probs));
                        const void* probs_ptr = probs->data;
                        uint64_t probs_nb2 = probs->nb[2];
                        bool ok_u4 = true;
                        if (probs_alias) {
                            const uint32_t P = ns * nt;
                            if (P > 256u || probs->nb[1] != 4u || probs->nb[2] != static_cast<size_t>(ns) * 4u) {
                                ok_u4 = false;
                            } else if (ctx->registry->moe_buf_in_use) {
                                ok_u4 = runtime.barrier_flush_only();
                                if (ok_u4) ctx->registry->clear_in_use();
                            }
                            if (ok_u4) {
                                void* p_probs = static_cast<uint8_t*>(tbuf) + 6400u;
                                ok_u4 = launch_copy(runtime, probs->data, p_probs, P) && runtime.barrier();
                                if (ok_u4) {
                                    ctx->registry->clear_in_use();
                                    probs_ptr = p_probs;
                                    probs_nb2 = static_cast<uint64_t>(ns) * sizeof(float);
                                }
                            }
                        }
                        if (ok_u4) {
                            ArgBuf a;
                            a.ptr(as->data); a.ptr(b->data); a.ptr(probs_ptr); a.ptr(pbuf);
                            a.ptr(tbuf); a.ptr(bd ? bd->data : nullptr); a.ptr(sa ? sa->data : nullptr);
                            a.u32(n); a.u32(k); a.u32(ns); a.u32(static_cast<uint32_t>(b->ne[1])); a.u32(sa_m);
                            a.u64(as->nb[2]); a.u64(b->nb[1]); a.u64(b->nb[2]);
                            a.u64(probs->nb[1]); a.u64(probs_nb2);
                            a.u64(bd ? bd->nb[1] : 0u);
                            a.u64(sa ? sa->nb[0] : 0u); a.u64(sa ? sa->nb[1] : 0u);
                            a.u32(kfd_slc_val);
                            fused_ok = launch_args(runtime, "k_moe_down_wsum_u4_k2_mxfp4",
                                                   grid_for(n, 64u), ns * nt, 1, 256, 1, 1, a) &&
                                       runtime.barrier();
                            if (fused_ok) {
                                ctx->registry->moe_buf_in_use = true;
                                ArgBuf r;
                                r.ptr(pbuf); r.ptr(fuse_out->data);
                                r.u32(n); r.u32(ns); r.u64(fuse_out->nb[0]); r.u64(fuse_out->nb[1]);
                                fused_ok = launch_args(runtime, "k_moe_down_wsum_u4_k2_red",
                                                       grid_for(n, 256u), nt, 1, 256, 1, 1, r);
                            }
                        }
                    }
                } else if (dn_ded_m4 && !dn_q4_dedup) {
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
                            const bool use_u32 = !down_cm64 && (moe_is_ext15_type(as->type) || (as->type == GGML_TYPE_Q4_0));
                            if (down_cm64) std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m4_cm_mxfp4");
                            else std::snprintf(kn, sizeof(kn), "k_moe_down_wsum_m4_%s", type_suffix(as->type));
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
                            fused_ok = launch_args(runtime, kn, grid_for(n, down_cm64 ? 8u : 4u),
                                                   use_u32 ? ((nt + 3u) / 4u) : ((nt + 7u) / 8u), 1, 64, 1, 1, a);
                            if (fused_ok) ctx->registry->moe_buf_in_use = true;
                        }
                    }
                } else if ((as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K || dn_q4_dedup) &&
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
                            const bool dedup = dn_q4_dedup || kfd_moe_dedup_burst();
                            std::snprintf(kn, sizeof(kn), dedup ? "k_moe_down_dedup_%s" : "k_moe_down_wsum_m1_%s", type_suffix(as->type));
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
                        const size_t half_b = (static_cast<size_t>(P) * sizeof(float) + 255u) & ~size_t(255u);
                        void* cbuf = (P <= 256u) ? ctx->registry->ensure_moe_buf(half_b * 2u) : nullptr;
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
                                void* p_ids = static_cast<uint8_t*>(cbuf) + half_b;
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
                const bool can_bn128_dn = dn_wmma_ded && !unit.moe_grp4 &&
                    (as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K ||
                     as->type == GGML_TYPE_Q6_K || as->type == GGML_TYPE_IQ4_XS ||
                     as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_MXFP4 ||
                     as->type == GGML_TYPE_Q5_1);
                const bool force_moe_bn128_dn = kfd_config().moe_bn128;
                uint32_t tile_bn  = 64u;
                if (unit.moe_f16_bridge && ctx->registry->moe_cache.valid &&
                    ctx->registry->moe_cache.ids_ptr == ids->data &&
                    ctx->registry->moe_cache.n_tokens == nt &&
                    ctx->registry->moe_cache.n_experts == n_experts &&
                    ctx->registry->moe_cache.n_slots == ns) {
                    // MUST match producer GLU's tile_bn when consuming sorted-F16 bridge!
                    tile_bn = (ctx->registry->moe_cache.tile_bn == 128u && can_bn128_dn) ? 128u : 64u;
                } else if (can_bn128_dn && avg_t_dn >= 40u) {
                    const bool env_no_moe_bn128_dn = kfd_config().no_moe_bn128;
                    const KfdTuneKey mbn_key{TUNE_MOE_BN, 0u, nt, n_experts, ns};
                    const int def_mbn_dn = (avg_t_dn >= 56u) ? 1 : 0;
                    if (!env_no_moe_bn128_dn &&
                        (force_moe_bn128_dn ||
                         (kfd_autotune_select(mbn_key, def_mbn_dn, 2) == 1))) {
                        tile_bn = 128u;
                    }
                }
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
                    const bool env_no_moe_regw = kfd_config().no_moe_regw;
                    const bool use_moe_regw = !env_no_moe_regw && dn_wmma_ded &&
                        (tile_bn == 64u || tile_bn == 128u) &&
                        as->type == GGML_TYPE_MXFP4 &&
                        ((k & 63u) == 0u) && (k >= 64u) &&
                        ((unit.moe_f16_bridge && ids_hit) ||
                         (((reinterpret_cast<uintptr_t>(b->data) | b->nb[1] | b->nb[2]) & 15u) == 0u)) &&
                        (static_cast<uint64_t>(as->nb[1]) * n <= 0xffffffffULL) &&
                        ((static_cast<uint64_t>(as->nb[1]) * 4ULL) * ((n + 3u) >> 2) <= 0xffffffffULL);
                    if (unit.moe_f16_bridge && !unit.moe_grp4 && !ids_hit) {
                        std::fprintf(stderr, "[kfd] error: moe_f16_bridge lost ids_hit (nt=%u ne=%u ns=%u bn=%u mc_v=%d mc_nt=%u mc_bn=%u tot=%llu mb=%zu)\n",
                                     nt, n_experts, ns, tile_bn, int(mc.valid), mc.n_tokens, mc.tile_bn,
                                     static_cast<unsigned long long>(tot_sz), ctx->registry->moe_buf_bytes);
                        if (do_capture) runtime.abort_capture();
                        return GGML_STATUS_FAILED;
                    }
                    const bool dn_panel64 = unit.moe_f16_bridge && ids_hit && mc.panel64 &&
                                            (tile_bn == 128u || tile_bn == 64u) && !use_moe_regw && dn_wmma_ded && ((k & 63u) == 0u);
                    if (unit.moe_f16_bridge && !unit.moe_grp4 && ids_hit && mc.panel64 != dn_panel64) {
                        std::fprintf(stderr, "[kfd] error: moe_f16_bridge panel64 mismatch (prod=%d cons=%d type=%d bn=%u k=%u)\n",
                                     int(mc.panel64), int(dn_panel64), int(as->type), tile_bn, k);
                        if (do_capture) runtime.abort_capture();
                        return GGML_STATUS_FAILED;
                    }
                    const uint32_t fl_pre =
                        ((unit.moe_f16_bridge && ids_hit) ? (dn_panel64 ? 128u : 32u) : 0u);
                    const bool no_dn_regw = kfd_config().no_moe_dn_regw;
                    const bool dn_regw_type_ok =
                        (as->type == GGML_TYPE_Q8_0 && (k & 63u) == 0u) ||
                        ((as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K ||
                          as->type == GGML_TYPE_Q6_K || as->type == GGML_TYPE_IQ4_XS) && (k & 255u) == 0u);
                    const bool dn_regw_b_al = (dn_panel64 || ((fl_pre & 32u) != 0u))
                        ? (((reinterpret_cast<uintptr_t>(b->data) | (static_cast<uint64_t>(k) * 2u)) & 15u) == 0u)
                        : (((reinterpret_cast<uintptr_t>(b->data) | b->nb[1] | b->nb[2]) & 15u) == 0u);
                    const bool use_dn_regw = !no_dn_regw && !use_moe_regw && dn_wmma_ded &&
                                             (tile_bn == 128u || tile_bn == 64u) &&
                                             dn_regw_type_ok && dn_regw_b_al;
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
                        const uint32_t bm = use_moe_regw ? 256u : 128u;
                        const uint32_t bx = 256u;
                        const uint32_t m_tiles = (n + bm - 1u) / bm;
                        const uint64_t exp_bytes_dn = static_cast<uint64_t>(n) * as->nb[1];
                        const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * exp_bytes_dn;
                        const bool multi_tile_dn = ((avg_t_dn * 4u >= tile_bn * 3u) && (exp_bytes_dn <= (12ULL << 20))) ||
                                                   ((avg_t_dn >= 24u) && (exp_bytes_dn <= (4ULL << 20)));
                        uint8_t as_em = 0u;
                        bool as_k2   = use_moe_regw && ctx->registry->find_k2_exact(as, n, k, &as_em);
                        bool as_cm64 = !as_k2 && use_moe_regw && ctx->registry->find_cm64_exact(as, n, k, &as_em);
                        if ((!unit.moe_grp4 || tile_bn != 64u) &&
                            (as_k2 || (as_cm64 && (as_em == 4u || as_em == 5u)))) {
                            const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                            ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
                            as_k2 = false; as_cm64 = false; as_em = 0u;
                        }
                        const bool as_soa  = !as_k2 && !as_cm64 && dn_wmma_ded && KfdRegistry::soa_type_ok(as->type) && ctx->registry->find_soa_exact(as, n, k);
                        if (!as_k2 && !as_cm64 && !as_soa && ctx->registry->has_soa_overlap(as)) {
                            const uintptr_t alo = reinterpret_cast<uintptr_t>(as->data);
                            ctx->registry->restore_aos_range(alo, alo + ggml_nbytes(as), false);
                        }
                        const uint32_t fl =
                            ((kfd_nt_enabled() && !multi_tile_dn && wbytes_dn > (16ULL << 20) && !kfd_is_mall_pinned(as->data)) ? 1u : 0u)
                            | (as_soa ? 16u : 0u)
                            | fl_pre;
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
                        if (use_moe_regw) {
                            const char* fmt_r = (as_em == 2u) ? "k_moe_regw_%u_cm_e2_mxfp4"
                                : ((as_em == 3u) ? "k_moe_regw_%u_cm_e3_mxfp4"
                                : ((as_cm64 && as_em == 0u) ? "k_moe_regw_%u_cm_mxfp4"
                                           : "k_moe_regw_%u_down_wsum_mxfp4"));
                            std::snprintf(kn, sizeof(kn), fmt_r, tile_bn);
                        } else if (use_dn_regw) {
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_down_regw_%s", tile_bn, type_suffix(as->type));
                        } else if (dn_wmma_ded) {
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_%u_down_wsum_%s", tile_bn, type_suffix(as->type));
                        } else {
                            wargs.u32(static_cast<uint32_t>(kv_type_id(as->type)));
                            std::snprintf(kn, sizeof(kn), "k_moe_wmma_64_down_wsum_rare");
                        }
                        if (unit.moe_grp4 && unit.moe_up_node && use_moe_regw && tile_bn == 64u) {
                            const ggml_tensor* un  = unit.moe_up_node;
                            const ggml_tensor* uas = un->src[0];
                            const ggml_tensor* ub  = un->src[1];
                            const uint32_t un_n = static_cast<uint32_t>(uas->ne[1]);
                            const uint32_t un_k = static_cast<uint32_t>(uas->ne[0]);
                            uint8_t uas_em = 0u, das_em = as_em;
                            const bool uas_cm = ctx->registry->find_cm64_exact(uas, un_n, un_k, &uas_em);
                            const uint32_t env_grp_n = kfd_config().moe_grp_n;
                            const uint32_t n_grps = std::max<uint32_t>(1u, std::min<uint32_t>(env_grp_n, T_max));
                            const uint32_t n_wgs  = n_grps * 4u;
                            const size_t g_bytes  = 4096ULL + static_cast<size_t>(n_grps) * static_cast<size_t>(un_n) * 128ULL;
                            const bool grp_ok_fmt = uas_cm &&
                                (as_k2 ? (uas_em == 2u && (das_em == 2u || das_em == 3u || das_em == 4u || das_em == 5u))
                                       : (as_cm64 && ((uas_em == 2u && (das_em == 0u || das_em == 2u || das_em == 3u || das_em == 4u || das_em == 5u))
                                                      || (uas_em == 0u && das_em == 0u))));
                            void* g_p = grp_ok_fmt ? ctx->registry->ensure_moe_grp(g_bytes) : nullptr;
                            void* gp_slot = g_p ? ctx->registry->next_moe_grp_params_slot() : nullptr;
                            if (g_p && gp_slot) {
                                struct alignas(16) MoeGrp4Params {
                                    uint64_t up_nb2;   // 0   (gp_[0])
                                    uint64_t dn_nb2;   // 8   (gp_[1])
                                    uint64_t b_nb1;    // 16  (gp_[2])
                                    uint64_t b_nb2;    // 24  (gp_[3])
                                    uint64_t p_nb1;    // 32  (gp_[4])
                                    uint64_t p_nb2;    // 40  (gp_[5])
                                    uint64_t c_nb0;    // 48  (gp_[6])
                                    uint64_t c_nb1;    // 56  (gp_[7])
                                    uint64_t bd_nb1;   // 64  (gp_[8])
                                    uint64_t sa_nb0;   // 72  (gp_[9])
                                    uint64_t sa_nb1;   // 80  (gp_[10])
                                    uint32_t n_up;     // 88  (gpu_[22])
                                    uint32_t k_up;     // 92  (gpu_[23])
                                    uint32_t n_dn;     // 96  (gpu_[24])
                                    uint32_t b_ne1;    // 100 (gpu_[25])
                                    uint32_t n_wgs;    // 104 (gpu_[26])
                                    uint32_t flags;    // 108 (gpu_[27])
                                    uint32_t sa_mode;  // 112 (gpu_[28])
                                    uint32_t _pad[3];  // 116..127 (0u)
                                };
                                static_assert(sizeof(MoeGrp4Params) == KfdRegistry::kMoeGrpParamsStride);
                                static_assert(offsetof(MoeGrp4Params, up_nb2) == 0u);
                                static_assert(offsetof(MoeGrp4Params, sa_nb1) == 80u);
                                static_assert(offsetof(MoeGrp4Params, n_up) == 88u);
                                static_assert(offsetof(MoeGrp4Params, sa_mode) == 112u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_e2_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_e2e3_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_e2e3s_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_e2er4_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_e2u_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_k2_e2_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_k2_e2e3_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_k2_e2e3s_cm_mxfp4_bytes == 96u);
                                static_assert(kfd_abi::k_moe_regw_64_grp4_k2_e2er4_cm_mxfp4_bytes == 96u);
                                const uint32_t fl_g = ((unit.moe_grp_act_op & 7u) << 8u);
                                MoeGrp4Params gp{};
                                gp.up_nb2  = uas->nb[2];
                                gp.dn_nb2  = as->nb[2];
                                gp.b_nb1   = ub->nb[1];
                                gp.b_nb2   = ub->nb[2];
                                gp.p_nb1   = probs->nb[1];
                                gp.p_nb2   = probs->nb[2];
                                gp.c_nb0   = fuse_out->nb[0];
                                gp.c_nb1   = fuse_out->nb[1];
                                gp.bd_nb1  = bd ? bd->nb[1] : 0u;
                                gp.sa_nb0  = sa ? sa->nb[0] : 0u;
                                gp.sa_nb1  = sa ? sa->nb[1] : 0u;
                                gp.n_up    = un_n;
                                gp.k_up    = un_k;
                                gp.n_dn    = n;
                                gp.b_ne1   = static_cast<uint32_t>(ub->ne[1]);
                                gp.n_wgs   = n_wgs;
                                gp.flags   = fl_g;
                                gp.sa_mode = sa_m;
                                std::memcpy(gp_slot, &gp, sizeof(gp));
                                std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__)
                                __asm__ volatile("sfence" ::: "memory");
#endif
                                if (do_capture) runtime.abort_capture();
                                const char* gkn = as_k2
                                    ? ((das_em == 2u) ? "k_moe_regw_64_grp4_k2_e2_cm_mxfp4"
                                     : ((das_em == 3u) ? "k_moe_regw_64_grp4_k2_e2e3_cm_mxfp4"
                                     : ((das_em == 4u) ? "k_moe_regw_64_grp4_k2_e2e3s_cm_mxfp4"
                                                       : "k_moe_regw_64_grp4_k2_e2er4_cm_mxfp4")))
                                    : ((uas_em == 2u && das_em == 2u) ? "k_moe_regw_64_grp4_e2_cm_mxfp4"
                                     : ((uas_em == 2u && das_em == 3u) ? "k_moe_regw_64_grp4_e2e3_cm_mxfp4"
                                     : ((uas_em == 2u && das_em == 4u) ? "k_moe_regw_64_grp4_e2e3s_cm_mxfp4"
                                     : ((uas_em == 2u && das_em == 5u) ? "k_moe_regw_64_grp4_e2er4_cm_mxfp4"
                                     : ((uas_em == 2u) ? "k_moe_regw_64_grp4_e2u_cm_mxfp4"
                                                       : "k_moe_regw_64_grp4_cm_mxfp4")))));
                                ArgBuf ga;
                                ga.ptr(uas->data); ga.ptr(as->data); ga.ptr(ub->data);
                                ga.ptr(probs_ptr); ga.ptr(fuse_out->data); ga.ptr(g_p);
                                ga.ptr(p_meta); ga.ptr(p_pairs); ga.ptr(p_desc);
                                ga.ptr(bd ? bd->data : nullptr); ga.ptr(sa ? sa->data : nullptr);
                                ga.ptr(gp_slot);
                                if (ga.size == kfd_abi::k_moe_regw_64_grp4_cm_mxfp4_bytes) {
                                    fused_ok = launch_args(runtime, gkn, n_wgs, 1, 1, bx, 1, 1, ga);
                                } else {
                                    fused_ok = false;
                                }
                            } else {
                                fused_ok = false;
                            }
                        } else {
                            fused_ok = !use_moe_regw && !use_dn_regw && dn_wmma_ded &&
                                ((fl & 128u) == 0u) && (sa_m == 0u) &&
                                kfd_v2::bridge_try_dispatch_moe_down_db64(
                                &runtime, static_cast<int>(as->type), wargs.data, wargs.size,
                                m_tiles * T_max, n, k, tile_bn);
                            if (!fused_ok) {
                                fused_ok = launch_args(runtime, kn, m_tiles * T_max, 1, 1, bx, 1, 1, wargs);
                            }
                        }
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
            const bool elem_dbg_ch = kfd_config().elem_dbg;
            if (__builtin_expect(elem_dbg_ch, 0)) {
                static std::atomic<uint32_t> dbg_ch{0u};
                if (dbg_ch.fetch_add(1u, std::memory_order_relaxed) < 32u) {
                    std::fprintf(stderr, "[elem-ch] n4=%u ops=0x%llx n=%u is64=%u gx=%u\n",
                                 n4, (unsigned long long)unit.f41_ops, unit.f41_n,
                                 (n4 < 20480u) ? 1u : 0u, grid_for(n4, (n4 < 20480u) ? 64u : 512u));
                    std::fflush(stderr);
                }
            }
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
        } else if (fuse_kind == 70) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w1 = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* w2 = extra_srcs[2];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            ArgBuf a70;
            a70.ptr(x->data); a70.ptr(w1->data); a70.ptr(res->data); a70.ptr(w2->data);
            a70.ptr(fuse_out2 ? fuse_out2->data : nullptr); a70.ptr(fuse_out->data);
            a70.u32(ne0_); a70.u32(ne1_);
            a70.u64(x->nb[1]); a70.u64(res->nb[1]);
            a70.u64(fuse_out2 ? fuse_out2->nb[1] : 0u); a70.u64(fuse_out->nb[1]);
            a70.f32(op_f32(node, 0)); a70.f32(fuse_f1);
            a70.f32(1.0f / static_cast<float>(ne0_)); a70.f32(fuse_f0); a70.f32(fuse_f2);
            if (ne0_ <= 3072u) {
                fused_ok = launch_args_static(runtime, "k_rms_norm_post_add_pre_norm_f32_bx768", ne1_, 1, 1, 768u, 1, 1, a70);
            } else {
                fused_ok = launch_args_static(runtime, "k_rms_norm_post_add_pre_norm_f32", ne1_, 1, 1, 256u, 1, 1, a70);
            }
        } else if (fuse_kind == 71) {
            const ggml_tensor* x1 = node->src[0];
            const ggml_tensor* w1 = extra_srcs[0];
            const ggml_tensor* res1 = extra_srcs[1];
            const ggml_tensor* x2 = extra_srcs[2];
            const ggml_tensor* w2 = extra_srcs[3];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            ArgBuf a71;
            a71.ptr(x1->data); a71.ptr(w1->data); a71.ptr(res1->data);
            a71.ptr(x2->data); a71.ptr(w2->data);
            a71.ptr(fuse_out2 ? fuse_out2->data : nullptr); a71.ptr(fuse_out->data);
            a71.u32(ne0_); a71.u32(ne1_);
            a71.u64(x1->nb[1]); a71.u64(res1->nb[1]); a71.u64(x2->nb[1]);
            a71.u64(fuse_out2 ? fuse_out2->nb[1] : 0u); a71.u64(fuse_out->nb[1]);
            a71.f32(op_f32(node, 0)); a71.f32(fuse_f1);
            a71.f32(1.0f / static_cast<float>(ne0_)); a71.f32(fuse_f0); a71.f32(fuse_f2);
            fused_ok = launch_args_static(runtime, "k_rms_norm_post_add_post_add_f32", ne1_, 1, 1, 256u, 1, 1, a71);
        } else if (fuse_kind == 72) {
            const ggml_tensor* s0 = extra_srcs[0];
            const ggml_tensor* s1 = extra_srcs[1];
            const ggml_tensor* s2 = extra_srcs[2];
            const uint32_t n4_0 = static_cast<uint32_t>(s0->ne[0] >> 2);
            const uint32_t n4_1 = n4_0 + static_cast<uint32_t>(s1->ne[0] >> 2);
            const uint32_t n4_tot = n4_1 + static_cast<uint32_t>(s2->ne[0] >> 2);
            ArgBuf a72;
            a72.ptr(s0->data); a72.ptr(s1->data); a72.ptr(s2->data); a72.ptr(fuse_out->data);
            a72.u32(n4_0); a72.u32(n4_1); a72.u32(n4_tot);
            fused_ok = launch_args_static(runtime, "k_concat3_row1_u32x4", grid_for(n4_tot, 256u), 1, 1, 256u, 1, 1, a72);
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
                    (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
                    const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                    const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                       (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    const bool elide_50 = unit.pack_elide_f32 && !has_both;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          elide_50 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        ArgBuf apa;
                        apa.ptr(a->data); apa.ptr(b->data); apa.ptr(w->data);
                        apa.ptr(fuse_out2 ? fuse_out2->data : nullptr);
                        apa.ptr(elide_50 ? nullptr : fuse_out->data);
                        apa.ptr(p_pad);
                        apa.u32(ne0_); apa.u32(ne1_); apa.u32(lay_p.k_pad); apa.u32(is_bf ? 2u : 1u);
                        apa.f32(fuse_f0); apa.f32(1.0f / static_cast<float>(ne0_));
                        apa.u64(a->nb[1]); apa.u64(b->ne[1] > 1 ? b->nb[1] : 0u);
                        apa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                        apa.u64(fuse_out2 ? fuse_out2->nb[1] : 0u);
                        apa.u64(fuse_out->nb[1]); apa.u64(lay_p.d_nb1);
                        fused_ok = launch_args_static(runtime, "k_add_rms_norm_mul_pack_f32_v4_256",
                                                      ne1_, 1, 1, 256u, 1, 1, apa);
                        if (fused_ok) {
                            prepacked_slots[0] = sp;
                        } else {
                            ctx->registry->pack_slots[sp].cache.valid = false;
                            ctx->registry->pack_slots[sp].pin_uses = 0u;
                        }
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
                    (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
                    const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                    const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                       (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    const bool elide_52 = unit.pack_elide_f32 && !has_both;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          elide_52 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = w->data; o.p[2] = b ? b->data : nullptr;
                        o.d[0] = elide_52 ? nullptr : fuse_out->data; o.d[1] = p_pad;
                        o.op = 9u;
                        o.u[0] = ne0_; o.u[1] = ne1_; o.u[2] = lay_p.k_pad; o.u[3] = is_bf ? 2u : 1u;
                        o.f[0] = op_f32(node, 0); o.f[1] = 1.0f / static_cast<float>(ne0_);
                        o.s[0] = x->nb[1]; o.s[1] = (w->ne[1] > 1 ? w->nb[1] : 0u);
                        o.s[2] = (b && b->ne[1] > 1 ? b->nb[1] : 0u);
                        o.s[3] = fuse_out->nb[1]; o.s[4] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, ne1_, 1, 1, 256u, o);
                        if (fused_ok) {
                            prepacked_slots[0] = sp;
                        } else {
                            ctx->registry->pack_slots[sp].cache.valid = false;
                            ctx->registry->pack_slots[sp].pin_uses = 0u;
                        }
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
                    (unit.pack_bf16_b != nullptr || unit.pack_f16_b != nullptr)) {
                    const bool has_both = (unit.pack_bf16_b != nullptr && unit.pack_f16_b != nullptr);
                    const bool is_bf = (unit.pack_bf16_b != nullptr) &&
                                       (!unit.pack_f16_b || unit.pack_bf16_uses > unit.pack_f16_uses);
                    const ggml_tensor* b_cons = is_bf ? unit.pack_bf16_b : unit.pack_f16_b;
                    const uint32_t p_uses = is_bf ? unit.pack_bf16_uses : unit.pack_f16_uses;
                    const bool elide_54 = unit.pack_elide_f32 && !has_both;
                    PackBLayout lay_p{};
                    void* p_pad = nullptr;
                    const int sp = kfd_alloc_prepack_slot(runtime, ctx->registry, b_cons, is_bf, -1,
                                                          elide_54 ? p_uses : 0u, &lay_p, &p_pad);
                    if (sp >= 0) {
                        DecodeFusedOpArgs o;
                        o.p[0] = x->data; o.p[1] = bias->data;
                        o.d[0] = elide_54 ? nullptr : fuse_out->data; o.d[1] = p_pad;
                        o.op = 13u;
                        o.u[0] = ne0_; o.u[1] = lay_p.k_pad; o.u[2] = ne1_;
                        o.u[3] = static_cast<uint32_t>(fuse_umode); o.u[4] = is_bf ? 2u : 1u;
                        o.s[0] = x->nb[1]; o.s[1] = fuse_out->nb[1]; o.s[2] = lay_p.d_nb1;
                        fused_ok = launch_decode_fused_op(runtime, grid_for(lay_p.k_pad >> 2, 128u), grid_for(ne1_, 4u), 1, 128, o);
                        if (fused_ok) {
                            prepacked_slots[0] = sp;
                        } else {
                            ctx->registry->pack_slots[sp].cache.valid = false;
                            ctx->registry->pack_slots[sp].pin_uses = 0u;
                        }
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
                    fused_ok = (rows <= 65535ULL * 4ULL) &&
                               launch_decode_fused_op(runtime, grid_for(ne0_ >> 2, 128u), static_cast<uint32_t>((rows + 3ULL) / 4ULL), 1, 128, o);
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
                fused_ok = (rows <= 65535ULL * 4ULL) &&
                           launch_decode_fused_op(runtime, grid_for(ne0_ >> 2, 128u), static_cast<uint32_t>((rows + 3ULL) / 4ULL), 1, 128, o);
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
            if (__builtin_expect(kfd_tree_state().active, 0) && nt_c == kfd_tree_state().B && ns == 1u &&
                !ci.bias_node && ci.apply_silu) {
                fused_ok = kfd_tree_dispatch_conv_verify(runtime, ctx->registry, si, qv, cf,
                                                         ci.cpy_node, ci.out_node, nr, nt_c, ns, ci.sd_nb2);
            } else if (nt_c == 1u) {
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
                if (ci.use_inplace) {
                    DecodeFusedOpArgs o;
                    o.p[0] = si->data; o.p[1] = qv->data; o.p[2] = cf->data;
                    o.p[3] = ci.bias_node ? ci.bias_node->data : nullptr;
                    o.d[0] = ci.cpy_node->data; o.d[1] = ci.out_node->data;
                    o.op = 16u;
                    o.u[0] = nr; o.u[1] = nt_c; o.u[2] = ns; o.u[3] = ci.apply_silu ? 1u : 0u;
                    o.s[0] = si->nb[1]; o.s[1] = si->nb[2];
                    o.s[2] = qv->nb[0]; o.s[3] = qv->nb[2];
                    o.s[4] = cf->nb[1]; o.s[5] = ci.sd_nb2;
                    o.s[6] = ci.out_node->nb[1]; o.s[7] = ci.out_node->nb[2];
                    fused_ok = launch_decode_fused_op(runtime, grid_for(nr, 64u), ns, 1, 64, o);
                } else {
                    ArgBuf ca;
                    ca.ptr(si->data); ca.ptr(qv->data); ca.ptr(cf->data);
                    ca.ptr(ci.bias_node ? ci.bias_node->data : nullptr);
                    ca.ptr(ci.cpy_node->data); ca.ptr(ci.out_node->data);
                    ca.u32(nr); ca.u32(nt_c); ca.u32(ns); ca.u32(ci.apply_silu ? 1u : 0u);
                    ca.u64(si->nb[1]); ca.u64(si->nb[2]);
                    ca.u64(qv->nb[0]); ca.u64(qv->nb[2]);
                    ca.u64(cf->nb[1]); ca.u64(ci.sd_nb2);
                    ca.u64(ci.out_node->nb[1]); ca.u64(ci.out_node->nb[2]);
                    fused_ok = launch_args_static(runtime, "k_concat_ssm_conv_bias_silu_f32",
                                                  grid_for(nr >> 2, 64u), grid_for(nt_c, 32u), ns, 64, 1, 1, ca);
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
            const bool src0_ro = ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && !st.is_tensor_written(node->src[0]));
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
                    if (((uu.fuse_kind == 0 && nj->op == GGML_OP_MUL_MAT_ID) || (uu.fuse_kind == FK_MOE_GLU && uu.moe_use_wmma)) &&
                        nj->src[1] && nj->src[1]->data == b0->data && nj->src[1]->type == GGML_TYPE_F32 &&
                        nj->src[1]->ne[0] == b0->ne[0] && nj->src[1]->ne[1] == 1 &&
                        nj->src[1]->ne[2] == b0->ne[1] && nj->src[1]->nb[2] == b0->nb[1]) {
                        const ggml_tensor* aj = (uu.fuse_kind == FK_MOE_GLU) ? uu.sw_ag : nj->src[0];
                        if (aj && (aj->type == GGML_TYPE_BF16) != bf0) {
                            dual_pack_b = true;
                            break;
                        }
                    }
                }
            }
            bool op_ok = false;
            if (kfd_li_filter_opt && node->op == GGML_OP_LIGHTNING_INDEXER && fuse_kind == 0 &&
                st.get_use_cnt(node) == 1u && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                size_t uj = ui + 1u;
                while (uj < sched_order.size() && op_units[sched_order[uj]].mega_dead) {
                    ++uj;
                }
                if (uj < sched_order.size()) {
                    const OpUnit& tk_u = op_units[sched_order[uj]];
                    const ggml_tensor* tk_n = cgraph->nodes[tk_u.node_idx];
                    if (tk_u.fuse_kind == 0 && tk_n && tk_n->op == GGML_OP_TOP_K && tk_n->src[0] == node) {
                        bool need_tk_flush = false;
                        if (runtime.barrier_count() == b_before) {
                            if (scratch_dirty) {
                                need_tk_flush = true;
                            } else {
                                const MemRange* tk_w = unit_writes.data() + tk_u.write_off;
                                for (uint32_t w_ = 0u; w_ < tk_u.write_cnt; ++w_) {
                                    if (overlaps_dr(tk_w[w_]) || overlaps_dw(tk_w[w_])) {
                                        need_tk_flush = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (need_tk_flush) {
                            ++stat_flush_barriers;
                            if (!runtime.barrier_flush_only()) {
                                if (do_capture) runtime.abort_capture();
                                std::fprintf(stderr, "ggml-kfd: barrier_flush_only failed: %s\n",
                                             runtime.last_error().c_str());
                                return GGML_STATUS_FAILED;
                            }
                            dirty_reads.clear();
                            dr_min = UINTPTR_MAX; dr_max = 0;
                            scratch_dirty = false;
                            ctx->registry->clear_in_use();
                        }
                        if (kfd_li_topk_filtered(runtime, ctx->registry, node, tk_n)) {
                            op_ok = true;
                            fused_tk_unit = &tk_u;
                            skip_li_tk_ui = uj;
                            if (kfd_timing && static_cast<int>(tk_n->op) < 128) {
                                ++stat_op[static_cast<int>(tk_n->op)];
                            }
                        }
                    }
                }
            }
            if (op_ok) {
                // Handled by fused kfd_li_topk_filtered; next non-dead TOP_K unit is skipped.
            } else if (node->op == GGML_OP_MUL_MAT_ID && unit.moe_f16_bridge && unit.moe_up_out) {
                bool handled = false;
                op_ok = moe_dispatch_mul_mat_id(runtime, ctx->registry, node->src[0], node->src[1], node->src[2],
                                                nullptr, unit.moe_up_out, 0u, true, &handled,
                                                unit.moe_up_act_op, true) && handled;
            } else {
                FaSparseOpt fa_sp{unit.fa_sparse_top_k, unit.fa_sparse_base_mask};
                const FaSparseOpt* fa_sp_ptr = (fa_sp.top_k && fa_sp.base_mask) ? &fa_sp : nullptr;
                MmDstOpt mm_d{unit.mm_dst_ptr, unit.mm_dst_nb1, unit.mm_act_op,
                              unit.mm_conv_coef ? unit.mm_conv_coef->data : nullptr,
                              unit.mm_conv_raw,
                              unit.mm_conv_coef ? unit.mm_conv_coef->nb[1] : 0u,
                              unit.mm_conv_raw_nb1,
                              unit.mm_conv_c_off,
                              unit.mm_conv_nr,
                              unit.mm_conv_orig_dst,
                              unit.mm_conv_orig_nb1};
                const MmDstOpt* mm_d_ptr = (unit.mm_dst_ptr || unit.mm_act_op || unit.mm_conv_raw) ? &mm_d : nullptr;
                // Join in-flight side prefetch before lm_head (try_lmhead_rabitq calls runtime.finish() mid-graph!).
                if (pf_enabled && pf_last_tok != 0u && node->op == GGML_OP_MUL_MAT &&
                    node->src[0] && node->src[0]->ne[1] >= 65536) {
                    pf_guard.join();
                }
                if (unit.gr_redir_dst && node->op == GGML_OP_GET_ROWS) {
                    ggml_tensor gr_tmp = *node;
                    gr_tmp.data = unit.gr_redir_dst;
                    op_ok = dispatch_op(runtime, ctx->registry, &gr_tmp, src0_ro, nullptr, dual_pack_b, unit.moe_ids_valid, fa_sp_ptr, mm_d_ptr);
                } else if (unit.gr_redir_src && node->op == GGML_OP_CPY && node->src[0]) {
                    ggml_tensor cp_tmp = *node;
                    ggml_tensor s0_tmp = *node->src[0];
                    s0_tmp.data = unit.gr_redir_src;
                    cp_tmp.src[0] = &s0_tmp;
                    op_ok = dispatch_op(runtime, ctx->registry, &cp_tmp, src0_ro, nullptr, dual_pack_b, unit.moe_ids_valid, fa_sp_ptr, mm_d_ptr);
                } else {
                    op_ok = dispatch_op(runtime, ctx->registry, node, src0_ro, nullptr, dual_pack_b, unit.moe_ids_valid, fa_sp_ptr, mm_d_ptr);
                }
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
        const MemRange* eff_writes = fused_tk_unit ? (unit_writes.data() + fused_tk_unit->write_off) : op_writes;
        const uint32_t n_eff_writes = fused_tk_unit ? fused_tk_unit->write_cnt : n_op_writes;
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
            pu.write_cnt = n_eff_writes;
            for (uint32_t w_ = 0u; w_ < n_eff_writes; ++w_) cap_writes.push_back(eff_writes[w_]);
            pu.moe_ids_valid = unit.moe_ids_valid;
            pu.fa_sparse_tkm_idx = unit.fa_sparse_tkm_idx;
            pu.src0_ro = ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && !st.is_tensor_written(node->src[0]));
            if (fuse_kind == 0 && gdn_l2_idx < 0 && !unit.pack_bf16_b && !unit.pack_f16_b && !unit.mm_dst_ptr &&
                !unit.gr_redir_dst && !unit.gr_redir_src) {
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
        for (uint32_t w_ = 0; w_ < n_eff_writes; ++w_) {
            const MemRange& wr = eff_writes[w_];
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
        if (uses_scratch || fused_tk_unit != nullptr) scratch_dirty = true;
        if (pf_enabled) try_side_prefetch(ui, fuse_kind, node);
        ++real_launches;
        if (real_launches == 1u || (real_launches & 63u) == 0u) runtime.flush();
    }
    pf_guard.join();
    if (do_capture) {
        runtime.flush(); // Kick GPU immediately so snapshot & karg backup overlap with GPU execution!
        const uint64_t cap_zip_epoch0 = st.cur_zip_epoch;
        if (!ctx->registry->retired_scratch.empty() ||
            ctx->registry->zip_epoch.load(std::memory_order_acquire) != cap_zip_epoch0) {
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
        KfdSideCapture side_tmp;
        uint64_t kg_tmp = 0;
        if (runtime.end_capture(pm4_tmp, karg_tmp, kg_tmp, &ev_tmp, &side_tmp) &&
            ctx->registry->zip_epoch.load(std::memory_order_acquire) == cap_zip_epoch0) {
            cg.side_cap = std::move(side_tmp);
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
            cg.zip_epoch = cap_zip_epoch0;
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
        std::fprintf(stderr, "=== [kfd-hw-ts] kernels=%zu cpu=%.3fms gpu_wall=%.3fms (est=%.1fMHz) ksum=%.3fms gap=%.3fms%s ===\n",
                     ts_recs.size(), cpu_ms, wall_ms, freq_mhz, sum_ms, wall_ms - sum_ms, t_tag);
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
        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms gpu=%.3fms tot=%.3fms%s [ENCODE]\n",
                     cgraph->n_nodes, stat_barriers, stat_flush_barriers, out_ms, enc_ms, gpu_ms, out_ms + enc_ms + gpu_ms, t_tag);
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

} // namespace graph_impl
} // namespace kfd_backend
