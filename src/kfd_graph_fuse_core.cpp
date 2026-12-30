#include "kfd_graph_internal.h"

namespace kfd_backend {
namespace graph_impl {

bool kfd_graph_fuse_core(KfdGraphState& st) {
    KfdRuntime& runtime = *st.runtime;
    const bool do_capture = st.do_capture;
    auto& use_tbl = st.use_tbl;
    const uint32_t use_gen = st.use_gen;
    const uint32_t use_mask = st.use_mask;
    KfdBackend* ctx = st.ctx;
    ggml_cgraph* cgraph = st.cgraph;
    const bool no_fuse = kfd_config().no_fuse;
    const bool no_wmma_f29 = kfd_config().no_wmma;
    const bool kfd_deterministic = kfd_config().deterministic;
    const int n_nodes_g = st.n_nodes_g;
    auto& real_nodes = st.real_nodes;
    auto& node_absorbed = st.node_absorbed;
    auto& gdn_l2_map = st.gdn_l2_map;
    auto& gdn_l2_infos = st.gdn_l2_infos;
    auto& conv_pf_infos = st.conv_pf_infos;
    auto& conv_pf_map = st.conv_pf_map;
    auto& w14a_conv_infos = st.w14a_conv_infos;
    auto& w14a_conv_map = st.w14a_conv_map;
    auto& op_units = st.op_units;
    auto& unit_reads = st.unit_reads;
    auto& unit_writes = st.unit_writes;
    (void)ctx;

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
            if (!st.can_skip_producer(conv)) continue;
            if (silu->op != GGML_OP_UNARY || op_i32(silu, 0) != GGML_UNARY_OP_SILU || silu->src[0] != conv) continue;
            if (silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu)) continue;
            if (!aligned16(silu->data) || ((silu->nb[1] | silu->nb[2]) & 15u) != 0) continue;
            if (!st.is_dead_outside(cat, i_cat + 1, i_conv)) continue;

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
                if (mn->op == GGML_OP_OPT_STEP_ADAMW || mn->op == GGML_OP_OPT_STEP_SGD) { ok_mid = false; break; }
                bool touches = ranges_ov(mn, cat->src[0]) || ranges_ov(mn, cat->src[1]) ||
                               ranges_ov(mn, cpy) || ranges_ov(mn, conv->src[1]) || ranges_ov(mn, silu);
                if (mn->op == GGML_OP_SET_ROWS && mn->src[2]) {
                    touches = touches || ranges_ov(mn->src[2], cat->src[0]) || ranges_ov(mn->src[2], cat->src[1]) ||
                              ranges_ov(mn->src[2], cpy) || ranges_ov(mn->src[2], conv->src[1]) || ranges_ov(mn->src[2], silu);
                }
                for (int ms = 0; ms < GGML_MAX_SRC && !touches; ++ms) {
                    if (!mn->src[ms]) continue;
                    if (ranges_ov(mn->src[ms], cpy) || ranges_ov(mn->src[ms], silu) || ranges_ov(mn->src[ms], cat)) touches = true;
                }
                if (touches) {
                    if (!need_mid_redirect && rk + 1 == r_conv - 1 &&
                        mn->op == GGML_OP_GET_ROWS && mn->type == GGML_TYPE_F32 &&
                        mn->src[0] && mn->src[1] &&
                        kv_type_id(mn->src[0]->type) >= 0 && mn->src[1]->type == GGML_TYPE_I32 &&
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
                            st.is_dead_outside(mn, real_nodes[rk] + 1, i_conv - 1) &&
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
            if (!st.is_dead_outside(cat, i_cat + 1, i_conv)) continue;

            // Optional ADD(bias1d) and optional SILU immediately after SSM_CONV
            size_t r_tail = r_conv;
            ggml_tensor* tail = conv;
            ggml_tensor* add_n = nullptr;
            const ggml_tensor* bias_n = nullptr;
            ggml_tensor* silu_n = nullptr;
            if (r_tail + 1 < real_nodes.size() && st.can_skip_producer(tail)) {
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
            if (r_tail + 1 < real_nodes.size() && st.can_skip_producer(tail)) {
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

    op_units.clear();
    unit_reads.clear();
    unit_writes.clear();
    if (op_units.capacity() < real_nodes.size()) op_units.reserve(real_nodes.size());
    if (unit_reads.capacity() < real_nodes.size() * 4u) unit_reads.reserve(real_nodes.size() * 4u);
    if (unit_writes.capacity() < real_nodes.size() * 2u) unit_writes.reserve(real_nodes.size() * 2u);

    uint32_t cur_mega_router_idx = 0;
    const bool no_mega_moe = kfd_config().no_mega_moe;
    const bool no_mega_moe_router = kfd_config().no_mega_moe_router;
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
    auto lmhead_2stage_scr = [](const ggml_tensor* t) -> bool {
        if (!t || t->op != GGML_OP_MUL_MAT || !kfd_lmhead_2stage_enabled()) return false;
        const ggml_tensor* a = t->src[0];
        const ggml_tensor* b = t->src[1];
        if (!a || !b || t->src[2] || t->src[3]) return false;
        if (b->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32) return false;
        if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
        if (a->ne[1] < 65536 || (a->ne[0] & 63) != 0 || t->nb[0] != sizeof(float)) return false;
        if (b->ne[1] < 1 || b->ne[1] > 16) return false;
        if (b->ne[1] > 1 && ((b->nb[1] & 15u) != 0u || (t->nb[1] & 3u) != 0u)) return false;
        return a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_BF16 ||
               ((a->type == GGML_TYPE_Q6_K || a->type == GGML_TYPE_Q4_K) && (a->ne[0] & 255) == 0);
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
        u.uses_scratch = (w8b_gdn_scr_s || gdn_wmma_scr_s || lmhead_2stage_scr(un) ||
                          un->op == GGML_OP_FLASH_ATTN_EXT || un->op == GGML_OP_FLASH_ATTN_BACK ||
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
            return false;
        }
        int hoisted_pre_idx = -1;

        const bool ssm_scr_n = (node->op == GGML_OP_SSM_SCAN && node->src[0] && node->src[1] && node->src[3])
            ? (node->src[3]->ne[0] == 1 && node->src[1]->ne[0] >= 8 &&
               ((node->src[0]->ne[0] > 128 && node->src[1]->ne[2] >= 16) ||
                (node->src[0]->ne[0] <= 128 && node->src[1]->ne[2] >= 64)))
            : (node->op == GGML_OP_SSM_SCAN);
        const bool uses_scratch = (lmhead_2stage_scr(node) ||
                                   node->op == GGML_OP_FLASH_ATTN_EXT ||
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

        const int i1 = st.next_real_idx(i);
        ggml_tensor* next_node = (i1 >= 0) ? cgraph->nodes[i1] : nullptr;
        if (fuse_kind == 0 && next_node && st.can_skip_producer(node)) {
            // 3-op FFN Gate + Up + SwiGLU fusion (dense m=1 and MoE m=1..4)
            const int i2 = st.next_real_idx(i1);
            ggml_tensor* third_node = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (third_node && st.can_skip_producer(next_node) &&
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
                                               !st.is_tensor_written(g_mm->src[0]) && !st.is_tensor_written(u_mm->src[0]) &&
                                               ctx->registry->find_zip(g_mm->src[0]).has_value() &&
                                               ctx->registry->find_zip(u_mm->src[0]).has_value());
                    const bool ok_t = no_ovl8 && ((node->src[1]->ne[1] == 1)
                        ? ((bf16_zip_ok8 && (kk & 255u) == 0 && (aal & 15u) == 0) ||
                           ((at == GGML_TYPE_Q8_0 || at == GGML_TYPE_Q4_0 || at == GGML_TYPE_Q5_1) &&
                            (kk & 31u) == 0 && (aal & 1u) == 0) ||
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
                }
            }

            // 4-op FFN Gate + Up + UNARY(SILU) + MUL fusion (dense m=1, both graph orders!)
            if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT && !node->src[2] && !node->src[3] &&
                node->src[0] && node->src[1] && node->src[1]->ne[1] == 1 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                node->src[1]->type == GGML_TYPE_F32 && node->src[1]->nb[0] == 4u &&
                (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0) {
                const int i3 = (i2 >= 0) ? st.next_real_idx(i2) : -1;
                ggml_tensor* n3 = (i3 >= 0) ? cgraph->nodes[i3] : nullptr;
                if (third_node && n3 && st.can_skip_producer(next_node) && st.can_skip_producer(third_node) &&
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
                                                   !st.is_tensor_written(g_mm->src[0]) && !st.is_tensor_written(u_mm->src[0]) &&
                                                   ctx->registry->find_zip(g_mm->src[0]).has_value() &&
                                                   ctx->registry->find_zip(u_mm->src[0]).has_value());
                        const bool ok_t = no_ovl8 && (ok_w12_q || bf16_zip_ok4 || w14d_type_ok(at, kk, true, true) ||
                                          ((nn <= 4096u) &&
                                           ((at == GGML_TYPE_Q8_0 || at == GGML_TYPE_Q4_0 || at == GGML_TYPE_Q5_1) &&
                                            (kk & 31u) == 0 && (aal & 1u) == 0)));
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
                        if (!st.can_skip_producer(cur)) break;
                        int ni = st.next_real_idx(cur_idx);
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
                        const MemRange r7_d = tensor_range(cur);
                        bool f7_alias_ok = true;
                        for (uint32_t a_ = 0; a_ < acnt; ++a_) {
                            if (ranges_overlap(r7_d, tensor_range(add_ins[a_])) && cur->data != add_ins[a_]->data) {
                                f7_alias_ok = false; break;
                            }
                        }
                        if (f7_alias_ok) {
                            fuse_kind = 7;
                            fuse_end_idx = cur_idx;
                            fuse_out = cur;
                            for (uint32_t a_ = 0; a_ < acnt; ++a_) extra_srcs[a_] = add_ins[a_];
                            extra_cnt = acnt;
                        }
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
                    const int i2_r = st.next_real_idx(i1);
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
                            st.is_dead_outside(next_node, i1 + 1, i2_r)) {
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
                            const int i3_sr = st.next_real_idx(i2_r);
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
                                    st.is_dead_outside(n2, i2_r + 1, i3_sr)) {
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
                                   st.is_dead_outside(next_node, i1 + 1, i2_r)) {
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
                                   n2->src[0] && st.can_skip_producer(n2)) {
                            // Upgrade f1 -> f28: RMS_NORM + MUL(w) + UNARY(SIGMOID/SILU, z) + MUL (GDN output norm+gate!)
                            const int i3_m = st.next_real_idx(i2_r);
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
                                    st.is_dead_outside(next_node, i1 + 1, i3_m)) {
                                    const MemRange r28_d = tensor_range(n3);
                                    const MemRange r28_x = tensor_range(x);
                                    const MemRange r28_w = tensor_range(w);
                                    const MemRange r28_z = tensor_range(z);
                                    const bool d28_x_ok = !ranges_overlap(r28_d, r28_x) ||
                                        (n3->data == x->data && n3->nb[1] == x->nb[1] && n3->nb[2] == x->nb[2] && n3->nb[3] == x->nb[3]);
                                    const bool d28_z_ok = !ranges_overlap(r28_d, r28_z) ||
                                        (n3->data == z->data && n3->nb[1] == z->nb[1] && n3->nb[2] == z->nb[2] && n3->nb[3] == z->nb[3]);
                                    if (d28_x_ok && d28_z_ok && !ranges_overlap(r28_d, r28_w)) {
                                        fuse_kind = 28;
                                        fuse_umode = (op_i32(n2, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                                        fuse_end_idx = i3_m;
                                        fuse_out = n3;
                                        extra_srcs[1] = z;
                                        extra_cnt = 2;
                                    }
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
                            const int i3_u = st.next_real_idx(i2_r);
                            const int i4_m = (i3_u >= 0) ? st.next_real_idx(i3_u) : -1;
                            if (i4_m >= 0) {
                                ggml_tensor* n3 = cgraph->nodes[i3_u];
                                ggml_tensor* n4 = cgraph->nodes[i4_m];
                                if (n3 && n4 && n3->op == GGML_OP_UNARY &&
                                    (op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n3, 0) == GGML_UNARY_OP_SILU) &&
                                    n3->src[0] && st.can_skip_producer(n3) &&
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
                                        st.is_dead_outside(next_node, i1 + 1, i4_m)) {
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
                                            const MemRange r28_d = tensor_range(n4);
                                            const MemRange r28_z = tensor_range(z);
                                            const bool d28_x_ok = !ranges_overlap(r28_d, rn_r0) ||
                                                (n4->data == x->data && n4->nb[1] == x->nb[1] && n4->nb[2] == x->nb[2] && n4->nb[3] == x->nb[3]);
                                            const bool d28_z_ok = !ranges_overlap(r28_d, r28_z) ||
                                                (n4->data == z->data && n4->nb[1] == z->nb[1] && n4->nb[2] == z->nb[2] && n4->nb[3] == z->nb[3]);
                                            if (d28_x_ok && d28_z_ok && !ranges_overlap(r28_d, rn_rw)) {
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
                    }
                    // Wave-13F: Upgrade f1 -> f42: RMS_NORM(x) + MUL(w) + ADD(res) (Post-Norm + Residual Add!)
                    if (fuse_kind == 1 && i2_r >= 0 && st.can_skip_producer(next_node)) {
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
                    const int i2_ln = st.next_real_idx(i1);
                    if (i2_ln >= 0 && st.can_skip_producer(next_node)) {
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
            } else if (fuse_kind == 0 && node->op == GGML_OP_UNARY && next_node->op == GGML_OP_MUL) {
                auto is_unary_src = [&](const ggml_tensor* s) -> bool {
                    if (!s) return false;
                    if (s == node) return true;
                    if (!same_or_view_of(s, node) || s->data != node->data ||
                        ggml_nelements(s) != ggml_nelements(node)) return false;
                    if (ggml_is_contiguous(s) && ggml_is_contiguous(node)) return true;
                    return ggml_are_same_shape(s, node) &&
                           s->nb[0] == node->nb[0] && s->nb[1] == node->nb[1] &&
                           s->nb[2] == node->nb[2] && s->nb[3] == node->nb[3];
                };
                const bool s0_is_u = is_unary_src(next_node->src[0]);
                const bool s1_is_u = !s0_is_u && is_unary_src(next_node->src[1]);
                const int uop = op_i32(node, 0);
                if (s0_is_u || s1_is_u) {
                    const ggml_tensor* u_view = s0_is_u ? next_node->src[0] : next_node->src[1];
                    const ggml_tensor* y = s0_is_u ? next_node->src[1] : next_node->src[0];
                    const ggml_tensor* x = node->src[0];
                    const bool reshaped = (u_view != node) && !ggml_are_same_shape(u_view, node);
                    const uint64_t tot = static_cast<uint64_t>(ggml_nelements(next_node));
                    const bool x_ok_contig = x && ggml_is_contiguous(x);
                    const bool x_ok_strided = !reshaped && x && !x_ok_contig && x->nb[0] == 4u && (x->ne[0] & 3u) == 0 &&
                                              ((x->nb[1] | x->nb[2] | x->nb[3]) & 15u) == 0;
                    const bool y_ok_contig = y && ggml_is_contiguous(y);
                    const bool y_ok_strided_silu = !reshaped && (uop == GGML_UNARY_OP_SILU) && y && !y_ok_contig &&
                                                   y->nb[0] == 4u && (y->ne[0] & 3u) == 0 &&
                                                   ((y->nb[1] | y->nb[2] | y->nb[3]) & 15u) == 0 &&
                                                   y->ne[1] > 0 && y->ne[2] > 0 && y->ne[3] > 0 &&
                                                   static_cast<uint64_t>(y->ne[1]) <= 65535ULL &&
                                                   static_cast<uint64_t>(y->ne[2]) <= 65535ULL / static_cast<uint64_t>(y->ne[1]) &&
                                                   static_cast<uint64_t>(y->ne[3]) <= 65535ULL / (static_cast<uint64_t>(y->ne[1]) * static_cast<uint64_t>(y->ne[2]));
                    const bool shape_ok = reshaped
                        ? (ggml_are_same_shape(u_view, y) && ggml_are_same_shape(u_view, next_node) &&
                           static_cast<uint64_t>(ggml_nelements(x)) == tot)
                        : (ggml_are_same_shape(x, y) && ggml_are_same_shape(x, next_node));
                    if ((uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) &&
                        x && y && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                        next_node->type == GGML_TYPE_F32 && shape_ok &&
                        (x_ok_contig || x_ok_strided) && (y_ok_contig || y_ok_strided_silu) &&
                        ggml_is_contiguous(next_node) &&
                        (tot & 3u) == 0 && tot <= 0xffffffffULL &&
                        aligned16(x->data) && aligned16(y->data) && aligned16(next_node->data)) {
                        const MemRange r2_d = tensor_range(next_node);
                        const MemRange r2_x = tensor_range(x);
                        const MemRange r2_y = tensor_range(y);
                        const bool d2_x_ok = !ranges_overlap(r2_d, r2_x) || (x_ok_contig && next_node->data == x->data);
                        const bool d2_y_ok = !ranges_overlap(r2_d, r2_y) || (y_ok_contig && next_node->data == y->data);
                        if (d2_x_ok && d2_y_ok) {
                            fuse_kind = (uop == GGML_UNARY_OP_SILU) ? 2 : 4;
                            fuse_end_idx = i1; fuse_out = next_node;
                            extra_srcs[0] = y; extra_cnt = 1;
                        }
                    } else if (uop == GGML_UNARY_OP_SOFTPLUS && !reshaped &&
                               x && y && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                               next_node->type == GGML_TYPE_F32 &&
                               ggml_are_same_shape(x, y) && ggml_are_same_shape(x, next_node) &&
                               x_ok_contig && y_ok_contig && ggml_is_contiguous(next_node) &&
                               tot > 0ULL && tot <= 0xffffffffULL) {
                        const MemRange r2_d = tensor_range(next_node);
                        const MemRange r2_x = tensor_range(x);
                        const MemRange r2_y = tensor_range(y);
                        const bool d2_x_ok = !ranges_overlap(r2_d, r2_x) || (next_node->data == x->data);
                        const bool d2_y_ok = !ranges_overlap(r2_d, r2_y) || (next_node->data == y->data);
                        if (d2_x_ok && d2_y_ok) {
                            fuse_kind = 14;
                            fuse_end_idx = i1; fuse_out = next_node;
                            extra_srcs[0] = x; extra_srcs[1] = nullptr; extra_srcs[2] = y; extra_cnt = 3;
                        }
                    } else if (__builtin_expect(kfd_config().elem_dbg, 0)) {
                        static std::atomic<uint32_t> dbg_um{0u};
                        if (dbg_um.fetch_add(1u, std::memory_order_relaxed) < 32u) {
                            std::fprintf(stderr, "[elem-um-miss] uop=%d rs=%d x=(%d,%d,%d,%d;c=%d) y=(%d,%d,%d,%d;c=%d) d=(%d,%d,%d,%d;c=%d)\n",
                                         uop, reshaped ? 1 : 0,
                                         x ? (int)x->ne[0] : -1, x ? (int)x->ne[1] : -1, x ? (int)x->ne[2] : -1, x ? (int)x->ne[3] : -1,
                                         x ? (int)ggml_is_contiguous(x) : -1,
                                         y ? (int)y->ne[0] : -1, y ? (int)y->ne[1] : -1, y ? (int)y->ne[2] : -1, y ? (int)y->ne[3] : -1,
                                         y ? (int)ggml_is_contiguous(y) : -1,
                                         (int)next_node->ne[0], (int)next_node->ne[1], (int)next_node->ne[2], (int)next_node->ne[3],
                                         (int)ggml_is_contiguous(next_node));
                        }
                    }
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
                    while (clen < 6u && st.can_skip_producer(cur)) {
                        const int ni = st.next_real_idx(cur_idx);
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
                                               st.next_real_idx(cur_idx) >= 0 &&
                                               cgraph->nodes[st.next_real_idx(cur_idx)]->op == GGML_OP_DSV4_HC_POST);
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
                if (op_f32(next_node, 1) == 0.0f && st.can_skip_producer(next_node)) {
                    const int i2_m = st.next_real_idx(i1);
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
                       st.can_skip_producer(next_node)) {
                const int i2_s = st.next_real_idx(i1);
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
                        add_b->ne[0] > 0 && add_b->ne[1] == 1 && add_b->ne[2] == 1 && add_b->ne[3] == 1 &&
                        mul_c->ne[0] > 0 && mul_c->ne[1] == 1 && mul_c->ne[2] == 1 && mul_c->ne[3] == 1 &&
                        static_cast<uint64_t>(ggml_nelements(n2)) <= 0xffffffffULL &&
                        (ggml_nelements(n2) % add_b->ne[0]) == 0 && (ggml_nelements(n2) % mul_c->ne[0]) == 0) {
                        const MemRange r14_d = tensor_range(n2);
                        const MemRange r14_a = tensor_range(add_a);
                        const MemRange r14_b = tensor_range(add_b);
                        const MemRange r14_c = tensor_range(mul_c);
                        const bool d14_a_ok = !ranges_overlap(r14_d, r14_a) || (n2->data == add_a->data);
                        if (d14_a_ok && !ranges_overlap(r14_d, r14_b) && !ranges_overlap(r14_d, r14_c)) {
                            fuse_kind = 14; fuse_end_idx = i2_s; fuse_out = n2;
                            extra_srcs[0] = add_a; extra_srcs[1] = add_b; extra_srcs[2] = mul_c;
                            extra_cnt = 3;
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
                const int inext = st.next_real_idx(prod_idx);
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
                if (st.can_skip_producer(node)) {
                    const ggml_tensor* res0 = nullptr; const ggml_tensor* bias0 = nullptr; int cur0 = i;
                    const bool has_b0 = match_add_id_on(node, i, node->src[2], node->src[0]->ne[1], node->src[0]->ne[2],
                                                        res0, bias0, cur0);
                    if (!has_b0 || st.can_skip_producer(res0)) {
                        const int i_mm1 = st.next_real_idx(cur0);
                        ggml_tensor* mm1 = (i_mm1 >= 0) ? cgraph->nodes[i_mm1] : nullptr;
                        if (mm1 && mm1->op == GGML_OP_MUL_MAT_ID && st.can_skip_producer(mm1) &&
                            mm1->src[0] && mm1->src[1] == node->src[1] && mm1->src[2] == node->src[2] &&
                            !mm1->src[3] && !mm1->src[4] &&
                            mm1->src[0]->type == node->src[0]->type &&
                            mm1->src[0]->ne[0] == node->src[0]->ne[0] &&
                            mm1->src[0]->ne[1] == node->src[0]->ne[1] &&
                            mm1->src[0]->ne[2] == node->src[0]->ne[2]) {
                            const ggml_tensor* res1 = nullptr; const ggml_tensor* bias1 = nullptr; int cur1 = i_mm1;
                            const bool has_b1 = match_add_id_on(mm1, i_mm1, node->src[2], mm1->src[0]->ne[1], mm1->src[0]->ne[2],
                                                                res1, bias1, cur1);
                            if (!has_b1 || st.can_skip_producer(res1)) {
                                const int ig = st.next_real_idx(cur1);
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
                            if (st.can_skip_producer(node)) { gu_res = r_; gu_bias = b_; gu_idx = idx_; }
                            else gu_ok = false;
                        }
                    }
                    if (gu_ok) {
                        const int ig = st.next_real_idx(gu_idx);
                        ggml_tensor* gn = (ig >= 0) ? cgraph->nodes[ig] : nullptr;
                        const int32_t gop = gn ? op_i32(gn, 0) : -1;
                        if (gn && gn->op == GGML_OP_GLU && gop >= 0 && gop < GGML_GLU_OP_COUNT &&
                            gn->type == GGML_TYPE_F32 &&
                            gn->ne[0] == n_ff64 && gn->ne[1] == node->ne[1] &&
                            gn->ne[2] == node->ne[2] && gn->ne[3] == 1 &&
                            st.is_dead_outside(gu_res, gu_idx + 1, ig)) {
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
                            if (kfd_autotune_select(mkey, 0, 2) == 1) {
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
            if (fuse_kind == 0 && st.can_skip_producer(node) &&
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
                    if (!has_bd || st.can_skip_producer(dn_res)) {
                        const int i_mul = st.next_real_idx(dn_idx);
                        ggml_tensor* mul_n = (i_mul >= 0) ? cgraph->nodes[i_mul] : nullptr;
                        if (mul_n && mul_n->op == GGML_OP_MUL && mul_n->type == GGML_TYPE_F32 &&
                            (mul_n->src[0] == dn_res || mul_n->src[1] == dn_res) &&
                            ggml_is_contiguous(mul_n) && !(mul_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            const ggml_tensor* probs_t = (mul_n->src[0] == dn_res) ? mul_n->src[1] : mul_n->src[0];
                            if (probs_t && probs_t->type == GGML_TYPE_F32 &&
                                probs_t->ne[0] == 1 && probs_t->ne[1] == ns_ && probs_t->ne[2] == nt_ && probs_t->ne[3] == 1 &&
                                ggml_is_contiguous(probs_t) && st.get_use_cnt(mul_n) == 3u * ns_) {
                                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(mul_n->data);
                                const size_t slice_stride = mul_n->nb[1];
                                const size_t tok_stride = mul_n->nb[2];
                                uint32_t seen_mask = 0u;
                                int cur_i = i_mul;
                                ggml_tensor* cur_sum = nullptr;
                                bool ok_chain = true;
                                for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                                    int ni = st.next_real_idx(cur_i);
                                    if (ni < 0) { ok_chain = false; break; }
                                    ggml_tensor* an = cgraph->nodes[ni];
                                    if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                        !ggml_is_contiguous(an) || an->ne[0] != n_out_ ||
                                        (nt_ == 1u ? (ggml_nelements(an) != n_out_)
                                                   : (an->ne[1] != nt_ || ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_))) {
                                        ok_chain = false; break;
                                    }
                                    if (step > 0u && !st.can_skip_producer(cur_sum)) { ok_chain = false; break; }
                                    auto match_slice = [&](const ggml_tensor* s) -> int {
                                        if (!s || s->op != GGML_OP_VIEW || s->view_src != mul_n ||
                                            s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->nb[0] != 4u ||
                                            (s->flags & GGML_TENSOR_FLAG_OUTPUT) || st.get_use_cnt(s) != 1u) return -1;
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
                                        if (kfd_autotune_select(mkey, 0, 2) == 1) {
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
            !ranges_overlap(tensor_range(next_node->src[2]), tensor_range(next_node->src[1])) &&
            (node->op != GGML_OP_ROPE ||
             (!ranges_overlap(tensor_range(next_node->src[2]), tensor_range(node->src[1])) &&
              (!node->src[2] || !ranges_overlap(tensor_range(next_node->src[2]), tensor_range(node->src[2]))))) &&
            st.is_dead_outside(node, i + 1, i1)) {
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
            const int i_as = st.next_real_idx(i1);
            const int i_gr = (i_as >= 0) ? st.next_real_idx(i_as) : -1;
            const int i_sr = (i_gr >= 0) ? st.next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? st.next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? st.next_real_idx(i_cl) : -1;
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
                    ggml_is_contiguous(n_dv) && st.can_skip_producer(n_sr) && st.can_skip_producer(n_cl)) {
                    auto ovl34 = [&](const ggml_tensor* a_, const ggml_tensor* b_) -> bool {
                        const MemRange ra = tensor_range(a_), rb = tensor_range(b_);
                        return ra.lo < rb.hi && rb.lo < ra.hi;
                    };
                    bool f34_safe = st.is_dead_outside(node, i + 1, i_dv) &&
                                    st.is_dead_outside(next_node, i1 + 1, i_dv) &&
                                    st.is_dead_outside(n_gr, i_gr + 1, i_dv) &&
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
                    if (f34_safe && !kfd_zip_disabled() && !st.is_tensor_written(node->src[0]) &&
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
        // Fusion 16: MoE Router SOFT_MAX(n<=512) + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV -> 1 WG!
        const bool no_router_512 = kfd_config().no_router_512;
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
            const int i_gr = st.next_real_idx(i1);
            const int i_sr = (i_gr >= 0) ? st.next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? st.next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? st.next_real_idx(i_cl) : -1;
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
                    ggml_is_contiguous(n_dv) && st.can_skip_producer(n_sr) && st.can_skip_producer(n_cl)) {
                    // Verify node (SOFT_MAX) and n_gr (GET_ROWS) are dead outside F16, and ARGSORT consumers only read top-k!
                    bool f16_safe = st.is_dead_outside(node, i + 1, i_dv) &&
                                    st.is_dead_outside(n_gr, i_gr + 1, i_dv) &&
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
                const int i_gr = st.next_real_idx(i_as);
                const int i_sm = (i_gr >= 0) ? st.next_real_idx(i_gr) : -1;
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
                        bool ok16b = (node->op != GGML_OP_ADD || st.is_dead_outside(node, i + 1, i_sm)) &&
                                     st.is_dead_outside(n_gr, i_gr + 1, i_sm) &&
                                     !(n_as->flags & GGML_TENSOR_FLAG_OUTPUT);
                        if (ok16b && n_gr->ne[1] < n_as->ne[0]) {
                            const int64_t k_written = n_gr->ne[1];
                            for (int c_ = i_as + 1; c_ < n_nodes_g && ok16b; ++c_) {
                                if (c_ == i_gr) continue;
                                const ggml_tensor* ct = cgraph->nodes[c_];
                                if (!ct) continue;
                                if (ct->view_src == n_as) {
                                    if (ct->data != n_as->data || ct->type != n_as->type ||
                                        ct->nb[0] != n_as->nb[0] || ct->ne[0] > k_written ||
                                        ct->ne[1] > n_as->ne[1] || ct->ne[2] != 1 || ct->ne[3] != 1 ||
                                        ct->nb[1] != n_as->nb[1]) {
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
            !(next_node->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            st.get_use_cnt(next_node->src[0]) <= 1u &&
            next_node->src[0]->ne[0] == 3 && next_node->src[0]->ne[1] == node->ne[1] && next_node->src[0]->ne[2] == node->ne[2] &&
            next_node->src[0]->nb[0] == 4u && next_node->src[0]->nb[1] == node->nb[1] &&
            reinterpret_cast<uintptr_t>(next_node->src[0]->data) == reinterpret_cast<uintptr_t>(node->data) + static_cast<uintptr_t>(node->src[1]->ne[0]) * 4u &&
            ggml_is_contiguous(next_node) && ggml_nelements(next_node) == 3 * node->ne[1] * node->ne[2] &&
            (node->ne[2] == 1 ||
             (next_node->ne[0] == 3 * node->ne[1] && next_node->ne[1] == node->ne[2]) ||
             (next_node->ne[0] == 3 && next_node->ne[1] == node->ne[1] && next_node->ne[2] == node->ne[2])) &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i2 = st.next_real_idx(i1);
            const int i3 = (i2 >= 0) ? st.next_real_idx(i2) : -1;
            if (i3 >= 0) {
                ggml_tensor* n2 = cgraph->nodes[i2];
                ggml_tensor* n3 = cgraph->nodes[i3];
                if (n2->op == GGML_OP_SSM_CONV && n2->src[0] == node && n2->src[1] &&
                    n2->src[1]->type == GGML_TYPE_F32 && n2->src[1]->ne[0] == 4 &&
                    n2->src[1]->nb[0] == 4u && n2->type == GGML_TYPE_F32 && n2->ne[1] == node->src[1]->ne[0] &&
                    n2->ne[0] == node->ne[1] && n2->ne[2] == node->ne[2] &&
                    (n2->ne[1] == 1 || (aligned16(n2->src[1]->data) && (n2->src[1]->nb[1] & 15u) == 0)) &&
                    st.can_skip_producer(n2) &&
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
                                st_root && st.is_dead_outside(st_root, i + 1, i1);
                if (f11_safe) {
                    const MemRange r11_dst = tensor_range(next_node);
                    const MemRange r11_attn = {reinterpret_cast<uintptr_t>(node->data),
                                               reinterpret_cast<uintptr_t>(node->data) + static_cast<uintptr_t>(attn_bytes)};
                    if (ranges_overlap(r11_dst, r11_attn) ||
                        ranges_overlap(r11_dst, tensor_range(node->src[0])) ||
                        ranges_overlap(r11_dst, tensor_range(node->src[1])) ||
                        ranges_overlap(r11_dst, tensor_range(node->src[2])) ||
                        ranges_overlap(r11_dst, tensor_range(node->src[3])) ||
                        ranges_overlap(r11_dst, tensor_range(node->src[4]))) {
                        f11_safe = false;
                    }
                }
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
                                st_root && st.is_dead_outside(st_root, i + 1, i1);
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
        // Fusion 17: MUL_MAT(hc_up BF16/Q8_0/Q6_K [k=256, n_embd*4]) + DSV4_HC_PRE(gated, hc=4) -> 1 kernel!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && op_i32(node, 1) == 0 && next_node &&
            next_node->op == GGML_OP_DSV4_HC_PRE && op_i32(next_node, 1) != 0 &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_Q8_0 ||
             node->src[0]->type == GGML_TYPE_Q6_K) &&
            node->src[1]->type == GGML_TYPE_F32 &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            ((node->src[1]->ne[1] == 1 && node->src[0]->type != GGML_TYPE_Q6_K) ||
             (node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              node->src[1]->nb[0] == 4u && (node->src[1]->nb[1] & 15u) == 0 &&
              (node->src[0]->type == GGML_TYPE_Q8_0 ||
               (node->src[0]->type == GGML_TYPE_BF16 &&
                !no_wmma_f29 && op_i32(node, 0) != GGML_PREC_F32 &&
                aligned16(next_node->src[0]->data) && aligned16(next_node->data) &&
                ((next_node->src[0]->nb[1] | next_node->src[0]->nb[2] | next_node->nb[1]) & 15u) == 0))) ||
             (!no_wmma_f29 && node->src[1]->ne[1] >= 2 &&
              (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_Q8_0 ||
               (node->src[0]->type == GGML_TYPE_Q6_K && node->src[1]->ne[1] >= 16)) &&
              op_i32(node, 0) != GGML_PREC_F32 &&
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
                           st.is_dead_outside(node, i + 1, i1);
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
            st.can_skip_producer(node) && st.can_skip_producer(next_node)) {
            const int i2 = st.next_real_idx(i1);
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
                    const int i3 = st.next_real_idx(i2);
                    const int i4 = (i3 >= 0) ? st.next_real_idx(i3) : -1;
                    if (i4 >= 0) {
                        ggml_tensor* n3 = cgraph->nodes[i3];
                        ggml_tensor* n4 = cgraph->nodes[i4];
                        if (n3->op == GGML_OP_RMS_NORM && n3->src[0] && n3->src[0]->data == n2->data &&
                            n3->type == GGML_TYPE_F32 && n3->ne[0] == n2->ne[0] &&
                            n3->ne[1] == n2->ne[1] && n3->ne[2] == n2->ne[2] && n3->ne[3] == 1 &&
                            st.can_skip_producer(n3) &&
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
                                    const int i5 = st.next_real_idx(i4);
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
                                        st.is_dead_outside(n4, i4 + 1, i5)) {
                                        const ggml_tensor* wd = n5->src[0];
                                        const uint32_t n_out38 = static_cast<uint32_t>(wd->ne[1]);
                                        const bool wd_q8_ok = (wd->type == GGML_TYPE_Q8_0) &&
                                            (((reinterpret_cast<uintptr_t>(wd->data) | wd->nb[1]) & 1u) == 0u);
                                        const bool wd_bf_ok = (wd->type == GGML_TYPE_BF16) &&
                                            aligned16(wd->data) && ((wd->nb[1] & 15u) == 0u);
                                        const bool shape_ok =
                                            (nt38 == 1u && (wd_q8_ok || wd_bf_ok) && ne38 <= 2048u && (ne38 & 31u) == 0u && n_out38 <= 512u) ||
                                            (nt38 >= 64u && nt38 < 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 384u) ||
                                            (nt38 >= 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 320u);
                                        if (shape_ok) {
                                            ggml_tensor* s_dst = n5;
                                            ggml_tensor* l_dst = nullptr;
                                            int end38 = i5;
                                            float dsc38 = 1.0f, dbias38 = 0.0f;
                                            const int i6 = st.next_real_idx(i5);
                                            const int i7 = (i6 >= 0) ? st.next_real_idx(i6) : -1;
                                            if (i6 >= 0 && i7 >= 0 && st.can_skip_producer(n5)) {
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
            st.can_skip_producer(node) &&
            next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID &&
            next_node->src[0] == node && st.can_skip_producer(next_node)) {
            const int64_t ne_f19 = node->src[0]->ne[0];
            const int64_t nt_f19 = node->src[1]->ne[1];
            const int i2 = st.next_real_idx(i1);
            const int i3 = (i2 >= 0) ? st.next_real_idx(i2) : -1;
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
                    st.can_skip_producer(n2) &&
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
                        if (st.can_skip_producer(n3) && ne_f19 <= 2048) {
                            const int j4 = st.next_real_idx(i3);
                            const int j5 = (j4 >= 0) ? st.next_real_idx(j4) : -1;
                            const int j6 = (j5 >= 0) ? st.next_real_idx(j5) : -1;
                            const int j7 = (j6 >= 0) ? st.next_real_idx(j6) : -1;
                            const int j8 = (j7 >= 0) ? st.next_real_idx(j7) : -1;
                            if (j8 >= 0) {
                                ggml_tensor* m4 = cgraph->nodes[j4];
                                ggml_tensor* m5 = cgraph->nodes[j5];
                                ggml_tensor* m6 = cgraph->nodes[j6];
                                ggml_tensor* m7 = cgraph->nodes[j7];
                                ggml_tensor* m8 = cgraph->nodes[j8];
                                if (m4->op == GGML_OP_UNARY && op_i32(m4, 0) == GGML_UNARY_OP_SIGMOID &&
                                    m4->src[0] && m4->src[0]->type == GGML_TYPE_F32 &&
                                    st.can_skip_producer(m4) &&
                                    m5->op == GGML_OP_SCALE && m5->src[0] == m4 && st.can_skip_producer(m5) &&
                                    m6->op == GGML_OP_DSV4_HC_POST && m6->src[0] == n3 && m6->src[2] == m5 && m6->src[3] == nullptr &&
                                    m6->src[1] && m6->src[1]->type == GGML_TYPE_F32 && m6->type == GGML_TYPE_F32 &&
                                    m6->ne[0] == ne_f19 && m6->ne[1] == 4 && m6->ne[2] == nt_f19 && m6->ne[3] == 1 &&
                                    m6->src[1]->nb[0] == 4u && m6->nb[0] == 4u &&
                                    aligned16(m6->src[1]->data) && aligned16(m6->data) &&
                                    ((m6->src[1]->nb[1] | m6->src[1]->nb[2] | m6->nb[1] | m6->nb[2]) & 15u) == 0 &&
                                    m7->op == GGML_OP_RMS_NORM && m7->src[0] && m7->src[0]->data == m6->data &&
                                    m7->type == GGML_TYPE_F32 && m7->ne[0] == ne_f19 && m7->ne[1] == 4 &&
                                    m7->ne[2] == nt_f19 && m7->ne[3] == 1 && st.can_skip_producer(m7) &&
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
            if (a_->type == GGML_TYPE_Q8_0 && (a_->ne[0] & 31) == 0 && (a_->ne[1] & 1) == 0 &&
                       ((reinterpret_cast<uintptr_t>(a_->data) | a_->nb[1]) & 1u) == 0) {
                // f27: Q8_0 MV(beta_alpha [k, 2*H]) + ADD/SOFTPLUS/MUL(alpha->gate) + SIGMOID(beta)
                const uint32_t nh = static_cast<uint32_t>(a_->ne[1] >> 1);
                const uintptr_t base_p = reinterpret_cast<uintptr_t>(node->data);
                const size_t half_bytes = static_cast<size_t>(nh) * 4u;
                if (next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1]) {
                    const ggml_tensor* a_view = same_or_view_of(next_node->src[0], node) ? next_node->src[0]
                                              : (same_or_view_of(next_node->src[1], node) ? next_node->src[1] : nullptr);
                    const ggml_tensor* dt_b = (a_view == next_node->src[0]) ? next_node->src[1] : next_node->src[0];
                    const int i2_ = st.next_real_idx(i1);
                    const int i3_ = (i2_ >= 0) ? st.next_real_idx(i2_) : -1;
                    const int i4_ = (i3_ >= 0) ? st.next_real_idx(i3_) : -1;
                    if (a_view && dt_b && i4_ >= 0) {
                        ggml_tensor* n2 = cgraph->nodes[i2_];
                        ggml_tensor* n3 = cgraph->nodes[i3_];
                        ggml_tensor* n4 = cgraph->nodes[i4_];
                        if (n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SOFTPLUS &&
                            n2->src[0] == next_node && st.can_skip_producer(next_node) && st.can_skip_producer(n2) &&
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
                                dt_b->ne[0] > 0 && dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                                alog->ne[0] > 0 && alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                                (nh % dt_b->ne[0]) == 0 && (nh % alog->ne[0]) == 0 &&
                                st.is_dead_outside(node, i + 1, i4_) &&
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
            node->ne[2] == 1 && node->ne[3] == 1 && node->ne[1] >= 2 && st.can_skip_producer(node)) {
            const ggml_tensor* a_view = node->src[0]->view_src ? node->src[0] : (node->src[1]->view_src ? node->src[1] : nullptr);
            const ggml_tensor* dt_b   = (a_view == node->src[0]) ? node->src[1] : node->src[0];
            const ggml_tensor* ba_src = a_view ? a_view->view_src : nullptr;
            const int i2_ = st.next_real_idx(i1);
            const int i3_ = (i2_ >= 0) ? st.next_real_idx(i2_) : -1;
            if (a_view && dt_b && ba_src && i3_ >= 0 && ba_src->type == GGML_TYPE_F32 &&
                ba_src->ne[0] == a_view->ne[0] * 2 && ba_src->ne[1] == a_view->ne[1] &&
                ba_src->ne[2] == 1 && ba_src->ne[3] == 1 && ba_src->nb[0] == 4u) {
                ggml_tensor* n2 = cgraph->nodes[i2_];
                ggml_tensor* n3 = cgraph->nodes[i3_];
                if (next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SOFTPLUS &&
                    next_node->src[0] == node && st.can_skip_producer(next_node) &&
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
                        dt_b->ne[0] > 0 && dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                        alog->ne[0] > 0 && alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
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
            st.can_skip_producer(next_node) && node->src[0] && node->src[1]) {
            const int i2_ = st.next_real_idx(i1);
            ggml_tensor* n2 = (i2_ >= 0) ? cgraph->nodes[i2_] : nullptr;
            if (n2 && n2->op == GGML_OP_MUL && n2->src[0] && n2->src[1] &&
                (n2->src[0] == next_node || n2->src[1] == next_node)) {
                const int i3_ = st.next_real_idx(i2_);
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
                    const bool write_h = !st.can_skip_producer(node);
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
            next_node && st.can_skip_producer(node) && node->src[0] && node->src[1] &&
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
                if (rows54 > 0ULL && rows54 <= 65535ULL * 4ULL &&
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
        const bool no_wmma_conv_f = kfd_config().no_wmma;
        if (fuse_kind == 0 && !no_fuse && !no_wmma_conv_f && node->op == GGML_OP_IM2COL &&
            op_i32(node, 6) == 1 && next_node && next_node->op == GGML_OP_MUL_MAT &&
            !next_node->src[2] && !next_node->src[3] && op_i32(next_node, 1) == 0 &&
            node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
            const int i2 = st.next_real_idx(i1);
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
                st.get_use_cnt(node) == 3u && st.get_use_cnt(r1) == 1u &&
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
                    st.get_use_cnt(next_node) == 5u && st.get_use_cnt(r3) == 1u && st.get_use_cnt(p) == 1u &&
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
            const int i2 = st.next_real_idx(i1);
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
                st.get_use_cnt(node) == 3u && st.get_use_cnt(r1) == 1u &&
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
                    st.get_use_cnt(next_node) == 5u && st.get_use_cnt(r3) == 1u && st.get_use_cnt(p) == 1u &&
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
            next_node->src[0] && st.can_skip_producer(next_node) &&
            node->type == GGML_TYPE_F32 && node->src[0] && node->src[2]) {
            const int i2 = st.next_real_idx(i1);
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
                    st.is_dead_outside(node, i + 1, i2)) {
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
            u.moe_ids_valid = ((node->op == GGML_OP_MUL_MAT_ID || fuse_kind == FK_MOE_GLU || fuse_kind == FK_MOE_DOWN) && node->src[0] && node->src[2])
                ? is_valid_moe_ids(node->src[2], static_cast<uint32_t>(node->src[0]->ne[2]), i) : false;
            u.gdn_l2_idx = (fuse_kind == 0 || fuse_kind == 11) ? gdn_l2_map[i] : -1;
            u.conv_pf_idx = (fuse_kind == 37) ? conv_pf_map[i] : -1;
            u.w14a_conv_idx = (fuse_kind == 55) ? w14a_conv_map[i] : -1;
            if (fuse_kind == 34) u.moe_slot_idx = cur_mega_router_idx++;
            const uint64_t w8b_b23 = (node->op == GGML_OP_MUL_MAT && node->src[1])
                ? (static_cast<uint64_t>(node->src[1]->ne[2]) * static_cast<uint64_t>(node->src[1]->ne[3])) : 0ULL;
            const bool w8b_gdn_scratch = node->op == GGML_OP_MUL_MAT &&
                node->src[0] && node->src[1] && w8b_b23 <= 0xffffffffULL &&
                w8b_wmma_sk64_factor(node->src[0], static_cast<uint32_t>(node->src[0]->ne[1]),
                    static_cast<uint32_t>(node->src[1]->ne[1]), static_cast<uint32_t>(node->src[0]->ne[0]),
                    static_cast<uint32_t>(w8b_b23)) > 1u;
            const bool f37_scr = (fuse_kind == 37 && conv_pf_infos[u.conv_pf_idx].mid_gr != nullptr);
            const bool gdn_wmma_scr = (node->op == GGML_OP_GATED_DELTA_NET && (fuse_kind == 0 || fuse_kind == 11) &&
                                       node->src[2] && node->src[3] && node->src[2]->ne[0] == 128 &&
                                       node->src[3]->ne[0] != 128 && node->src[2]->ne[2] >= 128);
            const bool down_k2_scr = (fuse_kind == FK_MOE_DOWN && node->src[0] && node->src[2] &&
                                      node->src[0]->type == GGML_TYPE_MXFP4 && KfdRegistry::mxfp4_k2_enabled() &&
                                      node->src[0]->ne[1] >= 256 && (node->src[0]->ne[1] & 255) == 0 &&
                                      (node->src[0]->ne[0] & 63) == 0 &&
                                      node->src[2]->ne[1] >= 1 && node->src[2]->ne[1] <= 16 &&
                                      node->src[2]->ne[0] * node->src[2]->ne[1] <= 256);
            u.uses_scratch = uses_scratch || gdn_wmma_scr || down_k2_scr || node->op == GGML_OP_FLASH_ATTN_BACK || w8b_gdn_scratch || f37_scr ||
                             fuse_kind == 30 || fuse_kind == 31 || fuse_kind == 32;
            u.uses_moe_buf = uses_moe_buf_base ||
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


    return true;
}

} // namespace graph_impl
} // namespace kfd_backend
