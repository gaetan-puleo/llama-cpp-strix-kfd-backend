#pragma once

#include "kfd_internal.h"
#include "kfd_v2_bridge.h"

namespace kfd_backend {

bool kfd_li_topk_filtered(KfdRuntime& runtime, KfdRegistry* registry,
                          const ggml_tensor* li_node, const ggml_tensor* tk_node);

namespace graph_impl {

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

inline const TypeMetaCache& graph_tmeta() {
    static const TypeMetaCache tmeta;
    return tmeta;
}

struct MemRange { uintptr_t lo; uintptr_t hi; };

inline MemRange tensor_range(const ggml_tensor* t) {
    if (!t || !t->data) return {0, 0};
    const TypeMetaCache& tmeta = graph_tmeta();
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
}

inline bool ranges_overlap(const MemRange& a, const MemRange& b) {
    return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
}

inline const ggml_tensor* root_tensor_of(const ggml_tensor* t) {
    for (int d_ = 0; d_ < 8 && t && t->view_src; ++d_) t = t->view_src;
    return t;
}

inline bool same_or_view_of(const ggml_tensor* t, const ggml_tensor* base) {
    for (int d_ = 0; d_ < 4 && t; ++d_) {
        if (t == base) return true;
        t = t->view_src;
    }
    return false;
}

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
        KfdSideCapture side_cap;
        std::vector<KfdCaptureEvent> events;
        std::vector<PatchableUnit> units;
        std::vector<int32_t> node_to_unit;
        std::vector<int32_t> fa_node_indices;
        std::vector<MemRange> unit_reads_cap;
        std::vector<MemRange> unit_writes_cap;
        std::vector<uint32_t> ep_unit_off;
        std::vector<uint32_t> ep_unit_idx;
    };

    struct ChangedNodeRec {
        int32_t node_idx;
        uint32_t comp_idx;
        uint32_t src_begin;
        uint32_t src_cnt;
    };

struct UseSlot { const ggml_tensor* key; uint32_t gen; uint32_t cnt; };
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
        bool moe_fused_q8 = false;
        const ggml_tensor* moe_fd_as = nullptr;
        const ggml_tensor* moe_fd_probs = nullptr;
        ggml_tensor* moe_fd_out = nullptr;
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
        void* sk_hmid_ptr         = nullptr;
        void* sk_hout_ptr         = nullptr;
        const ggml_tensor* sk_v3  = nullptr;
        ggml_tensor* sk_y2_out    = nullptr;
        void* sk_y2_ptr           = nullptr;
        void* gr_redir_dst        = nullptr;
        void* gr_redir_src        = nullptr;
        ggml_tensor* moe_up_node  = nullptr;
        uint32_t moe_grp_act_op   = 0u;
        bool moe_grp4             = false;
        // Direct strided MUL_MAT -> CONCAT(dim=0) output redirection
        void* mm_dst_ptr = nullptr;
        uint64_t mm_dst_nb1 = 0u;
        uint32_t mm_act_op = 0u;
        const ggml_tensor* mm_conv_coef = nullptr;
        void* mm_conv_raw = nullptr;
        uint64_t mm_conv_raw_nb1 = 0u;
        uint32_t mm_conv_c_off = 0u;
        uint32_t mm_conv_nr = 0u;
        void* mm_conv_orig_dst = nullptr;
        uint64_t mm_conv_orig_nb1 = 0u;
    };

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


struct KfdGraphState {
    static constexpr int kReplayMaxSlots = 256;

    // Persistent thread-local buffers & caches (preserved across calls to avoid heap churn)
    CachedGraph replay_cache[kReplayMaxSlots];
    uint64_t replay_lru = 0;
    uint64_t last_v2_at_gen = 0;
    int ts_graph_num = 0;
    std::vector<TsRec> ts_recs;
    std::chrono::steady_clock::time_point t_last_exit = std::chrono::steady_clock::now();

    std::vector<UseSlot> use_tbl;
    uint32_t use_gen = 0;
    std::vector<int> next_real_arr;
    std::vector<int> real_nodes;
    std::vector<int32_t> cur_fa_node_indices;
    std::vector<MemRange> graph_written_ranges;
    std::vector<uint8_t> node_absorbed;
    std::vector<int> gdn_l2_map;
    std::vector<GdnL2Info> gdn_l2_infos;
    std::vector<ConvPrefillFuseInfo> conv_pf_infos;
    std::vector<int> conv_pf_map;
    std::vector<W14aConvFuseInfo> w14a_conv_infos;
    std::vector<int> w14a_conv_map;
    std::vector<OpUnit> op_units;
    std::vector<MemRange> unit_reads;
    std::vector<MemRange> unit_writes;
    std::vector<uint32_t> sched_order;

    // Per-call context
    KfdBackend* ctx = nullptr;
    KfdRuntime* runtime = nullptr;
    ggml_cgraph* cgraph = nullptr;
    int n_nodes_g = 0;

    bool do_ts = false;
    std::chrono::steady_clock::time_point t_enter{};
    char t_tag[96] = "";
    uint32_t stat_barriers = 0u;
    uint32_t stat_flush_barriers = 0u;
    uint32_t stat_fuse[64] = {};
    uint32_t stat_op[128] = {};

    bool allow_replay = false;
    bool allow_param_replay = false;
    bool is_prefill_graph = false;
    bool do_capture = false;
    const void* cg_first_data = nullptr;
    const void* cg_last_data = nullptr;
    uint64_t cur_zip_epoch = 0;
    uint32_t use_mask = 0;
    size_t cur_mall_kv_budget = (24ULL << 20);
    size_t cur_mall_base_gdn_ws = 0;
    size_t cur_mall_tier3_pinned_bytes = 0;

    bool is_tensor_written(const ggml_tensor* a) const {
        if (!a || !a->data) return true;
        if (a->op != GGML_OP_NONE) return true;
        const MemRange ar = tensor_range(a);
        if (ar.lo >= ar.hi) return true;
        auto it = std::upper_bound(graph_written_ranges.begin(), graph_written_ranges.end(), ar.lo,
                                   [](uintptr_t lo, const MemRange& wr) { return lo < wr.hi; });
        return it != graph_written_ranges.end() && it->lo < ar.hi;
    }

    uint32_t get_use_cnt(const ggml_tensor* prod) const {
        if (!prod || use_mask == 0u) return 0u;
        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(prod) >> 5) * 2654435761u) & use_mask;
        while (use_tbl[h].gen == use_gen && use_tbl[h].key != prod) h = (h + 1u) & use_mask;
        return (use_tbl[h].gen == use_gen) ? use_tbl[h].cnt : 0u;
    }

    bool can_skip_producer(const ggml_tensor* prod) const {
        if (kfd_config().no_fuse || !prod || use_mask == 0u) return false;
        if (prod->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
        if (prod->view_src != nullptr) return false;
        return get_use_cnt(prod) == 1u;
    }

    bool is_dead_outside(const ggml_tensor* prod, int from_idx, int to_idx) const {
        if (kfd_config().no_fuse || !prod || use_mask == 0u || (prod->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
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
    }

    int next_real_idx(int from) const {
        int cur = (from >= 0 && from < n_nodes_g) ? next_real_arr[from] : -1;
        while (cur >= 0 && node_absorbed[cur]) cur = next_real_arr[cur];
        return cur;
    }
};

bool dispatch_f24_unit(KfdGraphState& st, const ggml_tensor* node, const ggml_tensor* w,
                       const ggml_tensor* rn, const ggml_tensor* sr,
                       const ggml_tensor* fuse_out);
bool dispatch_f32_unit(KfdGraphState& st, ggml_tensor* node, const ggml_tensor* gate,
                       ggml_tensor* fuse_out, int fuse_umode,
                       uint64_t g_nb1, uint64_t g_nb2, uint64_t g_nb3,
                       uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3,
                       const FaSparseOpt* fa_sparse = nullptr);
bool dispatch_f56_dec_unit(KfdGraphState& st, const ggml_tensor* node, const ggml_tensor* fuse_out);

bool kfd_graph_prep(KfdGraphState& st, ggml_status& early_ret);
bool kfd_graph_fuse_core(KfdGraphState& st);
void kfd_graph_fuse_passes(KfdGraphState& st);
void kfd_graph_sched(KfdGraphState& st);
ggml_status kfd_graph_dispatch(KfdGraphState& st);

} // namespace graph_impl
} // namespace kfd_backend
