#include "kfd_graph_internal.h"

namespace kfd_backend {
namespace graph_impl {

void kfd_graph_fuse_passes(KfdGraphState& st) {
    KfdBackend* ctx = st.ctx;
    ggml_cgraph* cgraph = st.cgraph;
    const bool no_fuse = kfd_config().no_fuse;
    const bool is_prefill_graph = st.is_prefill_graph;
    const int n_nodes_g = st.n_nodes_g;
    auto& next_real_arr = st.next_real_arr;
    auto& node_absorbed = st.node_absorbed;
    auto& gdn_l2_infos = st.gdn_l2_infos;
    auto& conv_pf_infos = st.conv_pf_infos;
    auto& w14a_conv_infos = st.w14a_conv_infos;
    auto& op_units = st.op_units;
    auto& unit_reads = st.unit_reads;
    auto& unit_writes = st.unit_writes;
    (void)ctx; (void)next_real_arr; (void)node_absorbed;

    // Phase 1.49: Fused sandwich norms (moved off colliding id 62 -> 70 & 71):
    //   f70: f49(aux=1) + (f1 | f49(aux=0))   [keeps h in registers across both reductions]
    //   f71: f49(aux=1) + f49(aux=1, res2==h) [1 single barrier, keeps h in registers!]
    const bool no_f62 = kfd_config().no_f62;
    const bool no_f71 = kfd_config().no_f71;
    const bool f62_dbg = kfd_config().f62_dbg;
    if (!no_f62 && !no_fuse && op_units.size() >= 2u) {
        static std::atomic<uint32_t> f62_dbg_cnt{0u}, f62_hit_cnt{0u};
        for (size_t ui1 = 0u; ui1 + 1u < op_units.size(); ++ui1) {
            OpUnit& u1 = op_units[ui1];
            if (u1.mega_dead || u1.fuse_kind != 49 || u1.extra_cnt < 2u || !u1.extra_srcs[0] || !u1.extra_srcs[1] || !u1.fuse_out) continue;
            size_t ui2 = ui1 + 1u;
            while (ui2 < op_units.size() && op_units[ui2].mega_dead) ++ui2;
            if (ui2 >= op_units.size()) break;
            OpUnit& u2 = op_units[ui2];
            const ggml_tensor* n1 = cgraph->nodes[u1.node_idx];
            const ggml_tensor* n2 = cgraph->nodes[u2.node_idx];
            ggml_tensor* h = u1.fuse_out;
            ggml_tensor* y = u2.fuse_out;
            const bool is_f70_cand = ((u2.fuse_kind == 1 && u2.extra_cnt >= 1u) ||
                                      (u2.fuse_kind == 49 && u2.extra_cnt == 1u)) &&
                                     !u2.pack_bf16_b && !u2.pack_f16_b && !u2.sk_hmid_ptr &&
                                     u2.extra_srcs[0] && y && n2 && n2->src[0] == h;
            const bool is_f71_cand = !no_f71 && u2.fuse_kind == 49 && u2.extra_cnt >= 2u &&
                                     !u2.pack_bf16_b && !u2.pack_f16_b && !u2.sk_hmid_ptr &&
                                     u2.extra_srcs[0] && u2.extra_srcs[1] == h && y && n2 &&
                                     n2->src[0] && n2->src[0] != h;
            if (__builtin_expect(f62_dbg, 0) && f62_dbg_cnt < 32u) {
                ++f62_dbg_cnt;
                std::fprintf(stderr, "[f70-dbg] u1=%zu(k=%d,ec=%u,ne0=%lld) -> u2=%zu(op=%d,k=%d,ec=%u) src0_eq_h=%d res2_eq_h=%d c70=%d c71=%d\n",
                             ui1, u1.fuse_kind, u1.extra_cnt, (long long)h->ne[0],
                             ui2, n2 ? (int)n2->op : -1, u2.fuse_kind, u2.extra_cnt,
                             (n2 && n2->src[0] == h) ? 1 : 0,
                             (u2.extra_cnt >= 2u && u2.extra_srcs[1] == h) ? 1 : 0,
                             is_f70_cand ? 1 : 0, is_f71_cand ? 1 : 0);
                std::fflush(stderr);
            }
            if (!is_f70_cand && !is_f71_cand) continue;
            const ggml_tensor* x = n1 ? n1->src[0] : nullptr;
            const ggml_tensor* x2 = n2 ? n2->src[0] : nullptr;
            const ggml_tensor* w1 = u1.extra_srcs[0];
            const ggml_tensor* res = u1.extra_srcs[1];
            const ggml_tensor* w2 = u2.extra_srcs[0];
            if (!n1 || !n2 || !x || !x2) continue;
            if (x->type != GGML_TYPE_F32 || x2->type != GGML_TYPE_F32 || w1->type != GGML_TYPE_F32 ||
                res->type != GGML_TYPE_F32 || w2->type != GGML_TYPE_F32 || h->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32) continue;
            if (x->nb[0] != 4 || x2->nb[0] != 4 || w1->nb[0] != 4 ||
                res->nb[0] != 4 || w2->nb[0] != 4 || h->nb[0] != 4 || y->nb[0] != 4) continue;
            if (h->ne[0] <= 0 || h->ne[0] > 4096 || (h->ne[0] & 3) != 0 || h->ne[1] <= 0 || h->ne[1] > 8 || h->ne[2] != 1 || h->ne[3] != 1) continue;
            if (y->ne[0] != h->ne[0] || y->ne[1] != h->ne[1] || y->ne[2] != 1 || y->ne[3] != 1) continue;
            if (x2->ne[0] != h->ne[0] || x2->ne[1] != h->ne[1] || x2->ne[2] != 1 || x2->ne[3] != 1) continue;
            if (res->ne[0] != h->ne[0] || res->ne[1] != h->ne[1] || res->ne[2] != 1 || res->ne[3] != 1) continue;
            if (w1->ne[1] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 || w2->ne[1] != 1 || w2->ne[2] != 1 || w2->ne[3] != 1) continue;
            if (!aligned16(x->data) || !aligned16(x2->data) || !aligned16(w1->data) || !aligned16(res->data) ||
                !aligned16(w2->data) || !aligned16(h->data) || !aligned16(y->data)) continue;
            if (((x->nb[1] | x2->nb[1] | res->nb[1] | h->nb[1] | y->nb[1]) & 15u) != 0u) continue;
            const MemRange r_x = tensor_range(x), r_x2 = tensor_range(x2), r_w1 = tensor_range(w1), r_r = tensor_range(res);
            const MemRange r_w2 = tensor_range(w2), r_h = tensor_range(h), r_y = tensor_range(y);
            bool h_alive = ((h->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
            for (size_t uk = ui2 + 1u; uk < op_units.size() && !h_alive; ++uk) {
                const OpUnit& uo = op_units[uk];
                if (uo.mega_dead) continue;
                if (uo.read_cnt && uo.r_min < r_h.hi && r_h.lo < uo.r_max) {
                    for (uint32_t ri_ = 0u; ri_ < uo.read_cnt; ++ri_) {
                        const MemRange& ur = unit_reads[uo.read_off + ri_];
                        if (ur.lo < r_h.hi && r_h.lo < ur.hi) { h_alive = true; break; }
                    }
                }
            }
            if (ranges_overlap(r_y, r_w1) || ranges_overlap(r_y, r_w2) || ranges_overlap(r_y, r_r)) continue;
            if (is_f70_cand) {
                if (ranges_overlap(r_y, r_x) && !(y->data == x->data && y->nb[1] == x->nb[1])) continue;
                if (h_alive && (ranges_overlap(r_h, r_y) || ranges_overlap(r_h, r_w1) || ranges_overlap(r_h, r_w2) ||
                                (ranges_overlap(r_h, r_r) && !(h->data == res->data && h->nb[1] == res->nb[1])) ||
                                (ranges_overlap(r_h, r_x) && !(h->data == x->data && h->nb[1] == x->nb[1])))) continue;
                u1.fuse_kind = 70;
                u1.extra_srcs[2] = w2;
                u1.extra_cnt = 3u;
                u1.fuse_f1 = op_f32(n2, 0); // eps2
                u1.fuse_f2 = (u2.fuse_kind == 49) ? u2.fuse_f0 : 1.0f; // scale2
            } else {
                if (ranges_overlap(r_y, r_x) && !(y->data == x->data && y->nb[1] == x->nb[1])) continue;
                if (ranges_overlap(r_y, r_x2) && !(y->data == x2->data && y->nb[1] == x2->nb[1])) continue;
                if (ranges_overlap(r_h, r_x2)) continue;
                if (h_alive && (ranges_overlap(r_h, r_y) || ranges_overlap(r_h, r_w1) || ranges_overlap(r_h, r_w2) ||
                                (ranges_overlap(r_h, r_r) && !(h->data == res->data && h->nb[1] == res->nb[1])) ||
                                (ranges_overlap(r_h, r_x) && !(h->data == x->data && h->nb[1] == x->nb[1])))) continue;
                u1.fuse_kind = 71;
                u1.extra_srcs[2] = x2;
                u1.extra_srcs[3] = w2;
                u1.extra_cnt = 4u;
                u1.fuse_f1 = op_f32(n2, 0); // eps2
                u1.fuse_f2 = u2.fuse_f0;      // scale2
            }
            if (__builtin_expect(f62_dbg, 0) && f62_hit_cnt < 16u) {
                ++f62_hit_cnt;
                std::fprintf(stderr, "[f70-hit] kind=%d h_alive=%d ne=(%lld,%lld) s1=%.4g s2=%.4g\n",
                             u1.fuse_kind, h_alive ? 1 : 0, (long long)h->ne[0], (long long)h->ne[1],
                             u1.fuse_f0, u1.fuse_f2);
                std::fflush(stderr);
            }
            u1.fuse_end_idx = u2.fuse_end_idx;
            u1.fuse_out = y;
            u1.fuse_out2 = h_alive ? h : nullptr;
            {
                const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                for (uint32_t i_ = 0u; i_ < u1.read_cnt; ++i_) unit_reads.push_back(unit_reads[u1.read_off + i_]);
                for (uint32_t i_ = 0u; i_ < u2.read_cnt; ++i_) unit_reads.push_back(unit_reads[u2.read_off + i_]);
                u1.read_off = new_ro;
                u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                if (h_alive) {
                    for (uint32_t i_ = 0u; i_ < u1.write_cnt; ++i_) unit_writes.push_back(unit_writes[u1.write_off + i_]);
                }
                for (uint32_t i_ = 0u; i_ < u2.write_cnt; ++i_) unit_writes.push_back(unit_writes[u2.write_off + i_]);
                u1.write_off = new_wo;
                u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
                u1.w_min = UINTPTR_MAX; u1.w_max = 0;
                for (uint32_t i_ = 0u; i_ < u1.write_cnt; ++i_) {
                    const MemRange& wr = unit_writes[u1.write_off + i_];
                    if (wr.lo < u1.w_min) u1.w_min = wr.lo;
                    if (wr.hi > u1.w_max) u1.w_max = wr.hi;
                }
            }
            u1.r_min = std::min(u1.r_min, u2.r_min);
            u1.r_max = std::max(u1.r_max, u2.r_max);
            u2.mega_dead = true;
            ui1 = ui2;
        }
    }

    // Phase 1.5: Wave-6A Intra-WG Zero-Barrier Mega-GDN Fusion (f20 CONV_STATE_SSM_SILU + f11 GDN_S128_L2 [+ f28 RMS_NORM_MUL_GATE] -> f34)
    const bool no_mega = kfd_config().no_mega;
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
            const ggml_tensor* c_si = cnode->src[0];
            const ggml_tensor* c_qv = cnode->src[1];
            const ggml_tensor* c_cf = uc.extra_srcs[0];
            ggml_tensor* c_sd = uc.fuse_out2;
            ggml_tensor* c_out = uc.fuse_out;
            const uint32_t nr = static_cast<uint32_t>(cnode->ne[1]);
            const uint32_t ns_c = static_cast<uint32_t>(cnode->ne[2]);
            if (ns_c != 1u || !c_out || !c_sd || !c_cf || !c_si || !c_qv ||
                (c_out->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            const MemRange conv_out_r = tensor_range(c_out);
            int gi_idx = -1;
            const size_t lim = std::min(op_units.size(), ui + 16u);
            for (size_t uj = ui + 1u; uj < lim; ++uj) {
                if (op_units[uj].mega_dead) continue;
                const OpUnit& u_j = op_units[uj];
                if (u_j.fuse_kind == 11) {
                    const ggml_tensor* gn = cgraph->nodes[u_j.node_idx];
                    const GdnL2Info* l2 = (u_j.gdn_l2_idx >= 0) ? &gdn_l2_infos[u_j.gdn_l2_idx] : nullptr;
                    const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : gn->src[0];
                    const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : gn->src[1];
                    const ggml_tensor* v = (l2 && l2->v_raw) ? l2->v_raw : gn->src[2];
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
            if (!st.is_dead_outside(uc.fuse_out, uc.fuse_end_idx + 1, ug.fuse_end_idx)) continue;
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
                            const MemRange nd_r = tensor_range(nd);
                            const MemRange nw_r = tensor_range(nw);
                            const MemRange nz_r = tensor_range(nz);
                            const MemRange c_sd_r = tensor_range(c_sd);
                            const bool has_ug_out = (ug.fuse_out != nullptr);
                            const MemRange ug_out_r = has_ug_out ? tensor_range(ug.fuse_out) : MemRange{0, 0};
                            const bool nd_disjoint =
                                !ranges_overlap(nd_r, tensor_range(c_si)) &&
                                !ranges_overlap(nd_r, tensor_range(c_qv)) &&
                                !ranges_overlap(nd_r, tensor_range(c_cf)) &&
                                !ranges_overlap(nd_r, c_sd_r) &&
                                (!gn->src[3] || !ranges_overlap(nd_r, tensor_range(gn->src[3]))) &&
                                (!gn->src[4] || !ranges_overlap(nd_r, tensor_range(gn->src[4]))) &&
                                (!gn->src[5] || !ranges_overlap(nd_r, tensor_range(gn->src[5]))) &&
                                (!has_ug_out || !ranges_overlap(nd_r, ug_out_r)) &&
                                (nd->data == gn->data || !ranges_overlap(nd_r, gdn_out_r));
                            const bool nw_nz_disjoint =
                                !ranges_overlap(nw_r, c_sd_r) && !ranges_overlap(nz_r, c_sd_r) &&
                                (!has_ug_out || (!ranges_overlap(nw_r, ug_out_r) && !ranges_overlap(nz_r, ug_out_r)));
                            bool can_pull_ng = nd_disjoint && nw_nz_disjoint;
                            for (size_t um = static_cast<size_t>(gi_idx) + 1u; um < uk && can_pull_ng; ++um) {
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
                        !st.is_dead_outside(bn, ub.fuse_end_idx + 1, ug.fuse_end_idx)) continue;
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
            const bool wd_q8_ok = (mm21->src[0]->type == GGML_TYPE_Q8_0) &&
                (((reinterpret_cast<uintptr_t>(mm21->src[0]->data) | mm21->src[0]->nb[1]) & 1u) == 0u);
            const bool wd_bf_ok = (mm21->src[0]->type == GGML_TYPE_BF16) &&
                aligned16(mm21->src[0]->data) && ((mm21->src[0]->nb[1] & 15u) == 0u);
            if ((!wd_q8_ok && !wd_bf_ok) || mm21->src[1]->type != GGML_TYPE_F32 ||
                mm21->type != GGML_TYPE_F32 || sc21->src[0] != mm21 || !st.can_skip_producer(mm21)) continue;
            if (h_dst->ne[2] != 1 || h_dst->ne[1] != 4 || h_dst->ne[0] > 2048 || (h_dst->ne[0] & 31) != 0) continue;
            if (mm21->src[1]->ne[1] != 1 || mm21->src[1]->ne[2] != 1 || mm21->src[1]->ne[3] != 1 ||
                mm21->src[1]->data != norm_dst->data || mm21->src[0]->ne[0] != h_dst->ne[0] * 4 ||
                mm21->src[0]->ne[1] <= 0 || mm21->src[0]->ne[1] > 512 ||
                mm21->src[0]->ne[2] != 1 || mm21->src[0]->ne[3] != 1) continue;
            const MemRange hr  = tensor_range(h_dst);
            const MemRange sr  = tensor_range(u3.fuse_out2); // scale_dst
            const MemRange lr  = tensor_range(u3.fuse_out);  // silu_dst
            const MemRange wdr = tensor_range(mm21->src[0]);
            bool hr_alias_in = false;
            bool sr_lr_alias_in = false;
            for (uint32_t r_ = 0; r_ < u1.read_cnt; ++r_) {
                const MemRange& ur = unit_reads[u1.read_off + r_];
                if (ranges_overlap(hr, ur)) { hr_alias_in = true; break; }
                if (ranges_overlap(sr, ur) || ranges_overlap(lr, ur)) { sr_lr_alias_in = true; }
            }
            if (sr_lr_alias_in || hr_alias_in || ranges_overlap(hr, wdr) || ranges_overlap(sr, wdr) || ranges_overlap(lr, wdr) ||
                ranges_overlap(hr, sr) || ranges_overlap(hr, lr) || ranges_overlap(sr, lr)) continue;
            const bool norm_dead = !(norm_dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                   st.is_dead_outside(norm_dst, u1.fuse_end_idx + 1, u3.fuse_end_idx);
            if (!norm_dead) {
                const MemRange nr = tensor_range(norm_dst);
                bool nr_alias = false;
                for (uint32_t r_ = 0; r_ < u1.read_cnt; ++r_) {
                    if (ranges_overlap(nr, unit_reads[u1.read_off + r_])) { nr_alias = true; break; }
                }
                if (nr_alias || ranges_overlap(nr, hr) || ranges_overlap(nr, sr) ||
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


    // Phase 1.5D: 100%-Generic TOP_K_MASK -> FLASH_ATTN_EXT Sparse-Gather Fusion (prefill + decode)
    const bool no_sparse_fa = kfd_config().no_sparse_fa;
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
            if (q->type != GGML_TYPE_F32 || k->type != v->type ||
                !((k->type == GGML_TYPE_F16 && (q->ne[0] & 7) == 0 && (v->ne[0] & 7) == 0) ||
                  ((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                   (q->ne[0] & 31) == 0 && (v->ne[0] & 31) == 0))) continue;
            if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || q->ne[1] < 1) continue;
            if (q->ne[0] > 512 || v->ne[0] > 512) continue;
            if (k->ne[2] <= 0 || (q->ne[0] <= 256 && v->ne[0] <= 256 && (q->ne[2] / k->ne[2]) < 4)) continue;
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
    const bool no_ssm_conv_fuse = kfd_config().no_ssm_conv_fuse;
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
            const bool no_ssm_conv_bounce = kfd_config().no_ssm_conv_bounce;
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
                if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || st.get_use_cnt(conv) != 1u) return false;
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
                const bool can_phased_inplace = ov_x && !seq_ip && fused_concat && !x_time_contig && ns == 1u &&
                    (reinterpret_cast<uintptr_t>(dst->data) < reinterpret_cast<uintptr_t>(x_in->data)) &&
                    (dst->nb[1] == x_in->nb[0]) && (x_in->nb[0] > 0u) &&
                    ((reinterpret_cast<uintptr_t>(x_in->data) - reinterpret_cast<uintptr_t>(dst->data)) >= 67ULL * x_in->nb[0]) &&
                    !kfd_config().no_ssm_phased;
                const bool use_bnc = ov_x && !seq_ip && !can_phased_inplace && bounce_csrc_ok(dst) &&
                                     !ranges_overlap(r_dst0, tensor_range(c_src));
                bool fc_dst_ok = !ranges_overlap(r_dst0, tensor_range(coef)) &&
                                 (!ov_x || seq_ip || can_phased_inplace || use_bnc) &&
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

    // Phase 1.5H: Fuse Q8_0 dense MUL_MAT + ReLU^2/softcap-16 ReLU^2 (fuse_kind=51) into k_wmma_regw_q8_0_act
    const bool no_mm_act_fuse = kfd_config().no_mm_act_fuse;
    const bool no_wmma_15h = kfd_config().no_wmma;
    const bool no_regw_q8_15h = kfd_config().no_regw_q8;
    static const bool no_256_15h = std::getenv("GGML_KFD_NO_256") != nullptr;
    if (!no_fuse && !no_mm_act_fuse && !no_wmma_15h && !no_regw_q8_15h && !no_256_15h && op_units.size() >= 2u) {
        bool any_act_fused = false;
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& u1 = op_units[ui];
            if (u1.mega_dead || u1.fuse_kind != 0 || u1.mm_dst_ptr || u1.mm_act_op || u1.pack_bf16_b || u1.pack_f16_b) continue;
            ggml_tensor* mm1 = cgraph->nodes[u1.node_idx];
            if (!mm1 || mm1->op != GGML_OP_MUL_MAT || !mm1->src[0] || !mm1->src[1] || mm1->src[2] || mm1->src[3]) continue;
            const ggml_tensor* a1 = mm1->src[0];
            const ggml_tensor* b1 = mm1->src[1];
            if (a1->type != GGML_TYPE_Q8_0 || mm1->type != GGML_TYPE_F32 || mm1->nb[0] != 4u) continue;
            if ((mm1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || st.get_use_cnt(mm1) != 1u) continue;
            const enum ggml_prec p0_1 = ggml_prec_get_src(mm1, 0);
            const enum ggml_prec p1_1 = ggml_prec_get_src(mm1, 1);
            if (!((p0_1 == GGML_PREC_UNDEFINED || p0_1 >= GGML_PREC_F16) &&
                  (p1_1 == GGML_PREC_UNDEFINED || p1_1 >= GGML_PREC_F16))) continue;
            const uint32_t k1 = static_cast<uint32_t>(a1->ne[0]);
            const uint32_t n1 = static_cast<uint32_t>(mm1->ne[0]);
            const uint32_t m1 = static_cast<uint32_t>(mm1->ne[1]);
            const uint32_t b2_1 = static_cast<uint32_t>(mm1->ne[2]);
            const uint32_t b3_1 = static_cast<uint32_t>(mm1->ne[3]);
            if (m1 < 256u || n1 < 128u || k1 < 128u || (k1 & 63u) != 0u ||
                b2_1 != 1u || b3_1 != 1u ||
                a1->ne[2] != 1 || a1->ne[3] != 1 || b1->ne[2] != 1 || b1->ne[3] != 1) continue;
            const uint64_t wgs_256_1 = static_cast<uint64_t>((m1 + 255u) / 256u) * ((n1 + 127u) / 128u);
            if (!(wgs_256_1 >= 20u || (wgs_256_1 >= 16u && k1 >= 1024u))) continue;
            const uint64_t a1_al = reinterpret_cast<uintptr_t>(a1->data) | a1->nb[1] | a1->nb[2] | a1->nb[3];
            if ((a1_al & 1u) != 0u) continue;
            if ((static_cast<uint64_t>(a1->nb[1]) * n1 > 0xffffffffULL) ||
                ((static_cast<uint64_t>(k1 >> 6) * 1088ULL) * ((n1 + 15u) >> 4) > 0xffffffffULL)) continue;
            if (b1->type != GGML_TYPE_F16 && b1->type != GGML_TYPE_BF16 && b1->type != GGML_TYPE_F32) continue;
            if (b1->nb[0] != ggml_type_size(b1->type) || b1->nb[1] == 0u) continue;
            if (b1->type == GGML_TYPE_F32 &&
                (((reinterpret_cast<uintptr_t>(b1->data) | b1->nb[1] | b1->nb[2] | b1->nb[3]) & 15u) != 0u)) continue;
            if (kfd_compute_pack_b_layout(m1, k1, 1u, 1u).pbytes > (512ULL << 20)) continue;
            if (ctx && ctx->registry && !ctx->registry->has_soa_overlap(a1)) {
                const KfdTuneKey wk1{TUNE_WMMA_TILE, static_cast<uint32_t>(a1->type), m1, n1, k1};
                int wknob1 = 0;
                if (KfdAutotuneCache::instance().lookup(wk1, wknob1) && wknob1 != 0) continue;
            }
            const MemRange r_mm1 = tensor_range(mm1);
            for (size_t aj = ui + 1u; aj < op_units.size() && aj <= ui + 8u; ++aj) {
                OpUnit& ua = op_units[aj];
                if (ua.mega_dead) continue;
                ggml_tensor* an = cgraph->nodes[ua.node_idx];
                if (ua.fuse_kind == 51 && an && an->src[0] == mm1 && ua.fuse_out &&
                    ua.fuse_out->type == GGML_TYPE_F32 && ua.fuse_out->nb[0] == 4u &&
                    ggml_is_contiguous(ua.fuse_out) && ggml_is_contiguous(mm1) &&
                    ggml_nelements(ua.fuse_out) == ggml_nelements(mm1)) {
                    uint32_t aop = 0u;
                    if (ua.f41_n == 2u && ua.f41_ops == 0x0305ULL) aop = 1u;
                    else if (ua.f41_n == 5u &&
                             ((ua.f41_ops == 0x0305010801ULL && ua.f41_p0[0] == 0.0625f && ua.f41_p1[0] == 0.0f && ua.f41_p0[2] == 16.0f && ua.f41_p1[2] == 0.0f) ||
                              (ua.f41_ops == 0x0301080105ULL && ua.f41_p0[1] == 0.0625f && ua.f41_p1[1] == 0.0f && ua.f41_p0[3] == 16.0f && ua.f41_p1[3] == 0.0f))) {
                        aop = 5u;
                    }
                    if (aop != 0u) {
                        const MemRange r_ao = tensor_range(ua.fuse_out);
                        bool ok_ao = !ranges_overlap(r_ao, tensor_range(mm1->src[0])) &&
                                     !ranges_overlap(r_ao, tensor_range(mm1->src[1]));
                        for (size_t mid = ui + 1u; mid < aj && ok_ao; ++mid) {
                            const OpUnit& um = op_units[mid];
                            if (um.mega_dead) continue;
                            if ((um.w_min < r_ao.hi && r_ao.lo < um.w_max) || (um.r_min < r_ao.hi && r_ao.lo < um.r_max)) ok_ao = false;
                        }
                        if (ok_ao) {
                            u1.mm_dst_ptr = ua.fuse_out->data;
                            u1.mm_dst_nb1 = ua.fuse_out->nb[1];
                            u1.mm_act_op  = aop;
                            ua.mega_dead  = true;
                            any_act_fused = true;
                            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                            unit_writes.push_back(r_ao);
                            u1.write_off = new_wo; u1.write_cnt = 1u;
                            u1.w_min = r_ao.lo; u1.w_max = r_ao.hi;
                        }
                    }
                    break;
                }
                if ((ua.w_min < r_mm1.hi && r_mm1.lo < ua.w_max) || (ua.r_min < r_mm1.hi && r_mm1.lo < ua.r_max)) break;
            }
        }
        if (any_act_fused) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5F: 100%-Generic Small-K F32 MUL_MAT + [ADD] + [Dual-Output Sharing b] -> k_mm_smallk_f32 (fuse_kind=58)
    const bool no_smallk_fuse = kfd_config().no_smallk_fuse;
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
            if (!(mm1->flags & GGML_TENSOR_FLAG_OUTPUT) && st.get_use_cnt(mm1) == 1u) {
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
            for (size_t j2 = ui + 1u; j2 < op_units.size() && j2 <= ui + 96u; ++j2) {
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
        // Phase 1.5F2: Fuse consecutive HC residual update (k=1,n=3,inplace add -> h_mid) + mix+read (k=3,n=3,b1=h_mid,n2=1)
        // Eliminates the 72 MiB DRAM re-read of h_mid per pair (100% FP32, 100% bit-exact!).
        bool any_sk_pair = false;
        auto unit_ov_r2f = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
            for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                const MemRange& rr = unit_reads[uu.read_off + ri_];
                if (rr.lo < target.hi && target.lo < rr.hi) return true;
            }
            return false;
        };
        auto unit_ov_w2f = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                const MemRange& wr = unit_writes[uu.write_off + wi_];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        auto calc_hmid_live = [&](size_t start_lk, const MemRange& r_init, bool is_out) -> bool {
            if (is_out) return true;
            MemRange live[16];
            int n_live = 1;
            live[0] = r_init;
            for (size_t lk = start_lk; lk < op_units.size() && n_live > 0; ++lk) {
                const OpUnit& ul = op_units[lk];
                if (ul.mega_dead) continue;
                if (ul.read_cnt && ul.r_max > r_init.lo && r_init.hi > ul.r_min) {
                    for (uint32_t ri_ = 0u; ri_ < ul.read_cnt; ++ri_) {
                        const MemRange& rr = unit_reads[ul.read_off + ri_];
                        for (int li = 0; li < n_live; ++li) {
                            if (rr.lo < live[li].hi && live[li].lo < rr.hi) return true;
                        }
                    }
                }
                if (ul.write_cnt && ul.w_max > r_init.lo && r_init.hi > ul.w_min) {
                    for (uint32_t wi_ = 0u; wi_ < ul.write_cnt; ++wi_) {
                        const MemRange& wr = unit_writes[ul.write_off + wi_];
                        for (int li = 0; li < n_live; ) {
                            if (wr.lo >= live[li].hi || live[li].lo >= wr.hi) { ++li; continue; }
                            if (wr.lo <= live[li].lo && wr.hi >= live[li].hi) {
                                live[li] = live[--n_live];
                            } else if (wr.lo <= live[li].lo) {
                                live[li].lo = wr.hi; ++li;
                            } else if (wr.hi >= live[li].hi) {
                                live[li].hi = wr.lo; ++li;
                            } else {
                                if (n_live >= 16) return true;
                                live[n_live++] = MemRange{wr.hi, live[li].hi};
                                live[li].hi = wr.lo;
                                ++li;
                            }
                        }
                    }
                }
            }
            return n_live > 0;
        };
        const bool no_hc_triple = kfd_config().no_hc_triple;
        size_t hc_tmp_end[2] = {0u, 0u};
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& u1 = op_units[ui];
            if (u1.mega_dead || u1.fuse_kind != 58) continue;
            ggml_tensor* mm1 = cgraph->nodes[u1.node_idx];
            if (!mm1 || !u1.sk_add || u1.sk_a2) continue;
            const ggml_tensor* a1 = mm1->src[0];
            const ggml_tensor* b1 = mm1->src[1];
            ggml_tensor* h_mid = u1.fuse_out;
            if (a1->ne[0] != 1 || a1->ne[1] != 3 || b1->ne[2] != 1 || b1->ne[3] != 1) continue;
            if (a1->ne[2] != 1 || a1->ne[3] != 1 || u1.sk_add->data != h_mid->data || u1.sk_add->nb[1] != h_mid->nb[1]) continue;
            const MemRange r_hmid = tensor_range(h_mid);
            const MemRange r_b1   = tensor_range(b1);
            if (ranges_overlap(r_b1, r_hmid)) continue;
            bool paired_u1 = false;
            for (size_t j2 = ui + 1u; j2 < op_units.size() && j2 <= ui + 96u; ++j2) {
                OpUnit& u2 = op_units[j2];
                if (u2.mega_dead) continue;
                if (u2.fuse_kind == 58) {
                    ggml_tensor* mm2 = cgraph->nodes[u2.node_idx];
                    if (mm2 && !u2.sk_add && u2.sk_a2 && u2.sk_dst2) {
                        const ggml_tensor* b2t = mm2->src[1];
                        const bool ord_3_1 = (mm2->src[0]->ne[0] == 3 && mm2->src[0]->ne[1] == 3 &&
                                              u2.sk_a2->ne[0] == 3 && u2.sk_a2->ne[1] == 1);
                        const bool ord_1_3 = (mm2->src[0]->ne[0] == 3 && mm2->src[0]->ne[1] == 1 &&
                                              u2.sk_a2->ne[0] == 3 && u2.sk_a2->ne[1] == 3);
                        if ((ord_3_1 || ord_1_3) &&
                            b2t->ne[2] == 1 && b2t->ne[3] == 1 && b1->ne[1] == b2t->ne[1] &&
                            mm2->src[0]->ne[2] == 1 && mm2->src[0]->ne[3] == 1 &&
                            u2.sk_a2->ne[2] == 1 && u2.sk_a2->ne[3] == 1 &&
                            b2t->data == h_mid->data && b2t->nb[1] == h_mid->nb[1]) {
                            const ggml_tensor* m2 = ord_3_1 ? mm2->src[0] : u2.sk_a2;
                            const ggml_tensor* v2 = ord_3_1 ? u2.sk_a2 : mm2->src[0];
                            ggml_tensor* h_out    = ord_3_1 ? u2.fuse_out : u2.sk_dst2;
                            ggml_tensor* y_out    = ord_3_1 ? u2.sk_dst2 : u2.fuse_out;
                            const MemRange r_hout = tensor_range(h_out);
                            const MemRange r_y    = tensor_range(y_out);
                            const bool disj_ok = !ranges_overlap(r_hout, r_hmid) && !ranges_overlap(r_hout, r_b1) &&
                                !ranges_overlap(r_hout, r_y) && !ranges_overlap(r_y, r_hmid) &&
                                (!ranges_overlap(r_y, r_b1) || (y_out->data == b1->data && y_out->nb[1] == b1->nb[1]));
                            if (disj_ok) {
                                bool mid_ok = true;
                                for (size_t mid = ui + 1u; mid < j2 && mid_ok; ++mid) {
                                    if (op_units[mid].mega_dead) continue;
                                    if (unit_ov_w2f(op_units[mid], r_hout) || unit_ov_r2f(op_units[mid], r_hout) ||
                                        unit_ov_w2f(op_units[mid], r_y)    || unit_ov_r2f(op_units[mid], r_y) ||
                                        unit_ov_w2f(op_units[mid], tensor_range(m2)) ||
                                        unit_ov_w2f(op_units[mid], tensor_range(v2))) mid_ok = false;
                                }
                                if (mid_ok) {
                                    const bool hmid_live = calc_hmid_live(j2 + 1u, r_hmid, (h_mid->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
                                    if (u1.sk_hmid_ptr && hmid_live) {
                                        continue;
                                    }
                                    u1.fuse_kind = 60;
                                    u1.fuse_out  = h_mid;
                                    u1.fuse_out2 = y_out;
                                    u1.sk_add    = m2;
                                    u1.sk_a2     = v2;
                                    u1.sk_dst2   = h_out;
                                    u1.mc_flags  = hmid_live ? 1u : 0u;
                                    u2.mega_dead = true;
                                    any_sk_pair  = true;
                                    paired_u1    = true;
                                    const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                                    u1.r_min = UINTPTR_MAX; u1.r_max = 0;
                                    auto pr = [&](const ggml_tensor* t) {
                                        const MemRange mr = tensor_range(t);
                                        if (mr.lo < mr.hi) { unit_reads.push_back(mr); u1.r_min = std::min(u1.r_min, mr.lo); u1.r_max = std::max(u1.r_max, mr.hi); }
                                    };
                                    pr(a1); pr(b1); if (!u1.sk_hmid_ptr) pr(h_mid); pr(m2); pr(v2);
                                    u1.read_off = new_ro; u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                                    const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                                    u1.w_min = UINTPTR_MAX; u1.w_max = 0;
                                    auto pw = [&](const ggml_tensor* t) {
                                        const MemRange mr = tensor_range(t);
                                        if (mr.lo < mr.hi) { unit_writes.push_back(mr); u1.w_min = std::min(u1.w_min, mr.lo); u1.w_max = std::max(u1.w_max, mr.hi); }
                                    };
                                    if (hmid_live) pw(h_mid);
                                    pw(h_out); pw(y_out);
                                    u1.write_off = new_wo; u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (unit_ov_w2f(u2, r_hmid) || unit_ov_r2f(u2, r_hmid) || unit_ov_w2f(u2, r_b1)) break;
            }
            // Cross-layer HC triple fusion (write + read + displaced mix across QKV/GDN/gate):
            // Routes mix output h_out through one reusable hc_tmp slot to its sole inplace writer uw,
            // eliminating both the 72 MiB h_mid re-read and the 72 MiB mix DRAM write+read (100% FP32 bit-exact!).
            int hc_src_slot = -1;
            int hc_dst_slot = -1;
            if (ctx && ctx->registry) {
                if (u1.sk_hmid_ptr) {
                    if (u1.sk_hmid_ptr == ctx->registry->hc_tmp_ptr(0u)) hc_src_slot = 0;
                    else if (u1.sk_hmid_ptr == ctx->registry->hc_tmp_ptr(1u)) hc_src_slot = 1;
                }
                for (int sl = 0; sl < 2; ++sl) {
                    if (sl != hc_src_slot && ui >= hc_tmp_end[sl]) { hc_dst_slot = sl; break; }
                }
            }
            const bool hc_chain_ok = !u1.sk_hmid_ptr || hc_src_slot >= 0;
            if (!paired_u1 && !no_hc_triple && hc_chain_ok && hc_dst_slot >= 0 && ctx && ctx->registry) {
                size_t jr = op_units.size(), jr2 = op_units.size(), jm = op_units.size(), jw = op_units.size();
                for (size_t j = ui + 1u; j < op_units.size() && j <= ui + 160u; ++j) {
                    const OpUnit& uj = op_units[j];
                    if (uj.mega_dead) continue;
                    ggml_tensor* nj = cgraph->nodes[uj.node_idx];
                    if (uj.fuse_kind == 0 && is_smallk_mm(nj) &&
                        nj->src[1]->ne[2] == 1 && nj->src[1]->ne[3] == 1 &&
                        nj->src[1]->ne[1] == b1->ne[1] &&
                        nj->src[0]->ne[0] == 3 && nj->src[0]->ne[2] == 1 && nj->src[0]->ne[3] == 1 &&
                        nj->src[1]->data == h_mid->data && nj->src[1]->nb[1] == h_mid->nb[1]) {
                        if (nj->src[0]->ne[1] == 1 && jm == op_units.size()) {
                            if (jr == op_units.size()) { jr = j; continue; }
                            if (jr2 == op_units.size()) { jr2 = j; continue; }
                        }
                        if (nj->src[0]->ne[1] == 3 && jr != op_units.size() && jm == op_units.size()) {
                            jm = j;
                            break;
                        }
                    }
                    if (unit_ov_w2f(uj, r_hmid) || unit_ov_r2f(uj, r_hmid)) {
                        break;
                    }
                    if (jr == op_units.size() && unit_ov_w2f(uj, r_b1)) break;
                }
                if (jr != op_units.size() && jm != op_units.size()) {
                    ggml_tensor* ur_n = cgraph->nodes[op_units[jr].node_idx];
                    ggml_tensor* um_n = cgraph->nodes[op_units[jm].node_idx];
                    const ggml_tensor* v2 = ur_n->src[0];
                    const ggml_tensor* m2 = um_n->src[0];
                    ggml_tensor* y_out = ur_n;
                    ggml_tensor* h_out = um_n;
                    const MemRange r_y    = tensor_range(y_out);
                    const MemRange r_hout = tensor_range(h_out);
                    const MemRange r_v2   = tensor_range(v2);
                    const MemRange r_m2   = tensor_range(m2);
                    bool ok_tr = h_out->ne[0] == 3 && h_out->ne[1] == h_mid->ne[1] &&
                                 h_out->nb[1] == 12u && h_mid->nb[1] == 12u &&
                                 !ranges_overlap(r_y, r_hmid) && !ranges_overlap(r_hout, r_hmid) &&
                                 !ranges_overlap(r_hout, r_y) &&
                                 (!ranges_overlap(r_y, r_b1) || (y_out->data == b1->data && y_out->nb[1] == b1->nb[1]));
                    for (size_t mid = ui + 1u; mid < jr && ok_tr; ++mid) {
                        if (op_units[mid].mega_dead) continue;
                        if (unit_ov_w2f(op_units[mid], r_y) || unit_ov_r2f(op_units[mid], r_y) ||
                            unit_ov_w2f(op_units[mid], r_v2)) ok_tr = false;
                    }
                    for (size_t mid = ui + 1u; mid < jm && ok_tr; ++mid) {
                        if (op_units[mid].mega_dead || mid == jr || mid == jr2) continue;
                        if (unit_ov_w2f(op_units[mid], r_m2)) ok_tr = false;
                    }
                    // Optional second 3x1 read (jr2, e.g. MoE/DSA boundary ffn_read) -> k_mm_smallk_hc_quad_f32!
                    size_t jy2 = op_units.size();
                    bool y2_need_tmp = false;
                    const ggml_tensor* v3 = nullptr;
                    ggml_tensor* y2_out = nullptr;
                    if (ok_tr && jr2 != op_units.size()) {
                        ggml_tensor* ur2_n = cgraph->nodes[op_units[jr2].node_idx];
                        v3 = ur2_n->src[0];
                        y2_out = ur2_n;
                        const MemRange r_y2 = tensor_range(y2_out);
                        const MemRange r_v3 = tensor_range(v3);
                        bool ok_y2 = !ranges_overlap(r_y2, r_hmid) && !ranges_overlap(r_y2, r_y) &&
                                     (!ranges_overlap(r_y2, r_b1) || (y2_out->data == b1->data && y2_out->nb[1] == b1->nb[1]));
                        for (size_t mid = ui + 1u; mid < jr2 && ok_y2; ++mid) {
                            if (op_units[mid].mega_dead || mid == jr) continue;
                            if (unit_ov_w2f(op_units[mid], r_v3)) ok_y2 = false;
                            if (unit_ov_w2f(op_units[mid], r_y2) || unit_ov_r2f(op_units[mid], r_y2)) y2_need_tmp = true;
                        }
                        if (ok_y2 && y2_need_tmp) {
                            if ((y2_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                                ok_y2 = false;
                            } else {
                                // Redirect y2 via hc_tmp tail slot to its sole fuse_kind==1 (RMS_NORM) consumer!
                                for (size_t k = jr2 + 1u; k < op_units.size() && k <= jr2 + 8u; ++k) {
                                    const OpUnit& uk = op_units[k];
                                    if (uk.mega_dead) continue;
                                    const ggml_tensor* kn = cgraph->nodes[uk.node_idx];
                                    if (uk.fuse_kind == 1 && !uk.sk_hmid_ptr) {
                                        if (kn && kn->src[0] && kn->src[0]->data == y2_out->data &&
                                            kn->src[0]->nb[0] == sizeof(float) && y2_out->nb[0] == sizeof(float) &&
                                            kn->src[0]->nb[1] == static_cast<size_t>(kn->src[0]->ne[0]) * sizeof(float) &&
                                            y2_out->nb[1] == static_cast<size_t>(y2_out->ne[0]) * sizeof(float) &&
                                            static_cast<uint64_t>(kn->src[0]->ne[0]) * static_cast<uint64_t>(kn->src[0]->ne[1]) ==
                                            static_cast<uint64_t>(y2_out->ne[0]) * static_cast<uint64_t>(y2_out->ne[1]) &&
                                            kn->src[0]->ne[2] == 1 && kn->src[0]->ne[3] == 1 &&
                                            y2_out->ne[2] == 1 && y2_out->ne[3] == 1) {
                                            jy2 = k;
                                            break;
                                        }
                                    }
                                    if (unit_ov_w2f(uk, r_y2) || unit_ov_r2f(uk, r_y2)) break;
                                }
                                if (jy2 == op_units.size()) {
                                    ok_y2 = false;
                                } else {
                                    for (size_t k = jy2 + 1u; k < op_units.size(); ++k) {
                                        const OpUnit& uk = op_units[k];
                                        if (uk.mega_dead) continue;
                                        if (unit_ov_r2f(uk, r_y2)) { ok_y2 = false; break; }
                                        if (unit_ov_w2f(uk, r_y2)) {
                                            bool full_cov = false;
                                            for (uint32_t w_ = 0u; w_ < uk.write_cnt; ++w_) {
                                                const MemRange& uw = unit_writes[uk.write_off + w_];
                                                if (uw.lo <= r_y2.lo && uw.hi >= r_y2.hi) { full_cov = true; break; }
                                            }
                                            if (full_cov) break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!ok_y2) ok_tr = false;
                    }
                    if (ok_tr) {
                        for (size_t j = jm + 1u; j < op_units.size() && j <= jm + 48u; ++j) {
                            const OpUnit& uj = op_units[j];
                            if (uj.mega_dead) continue;
                            if (uj.fuse_kind == 58 && !uj.sk_a2 && uj.sk_add && !uj.sk_hmid_ptr &&
                                uj.sk_add->data == h_out->data && uj.fuse_out->data == h_out->data &&
                                uj.sk_add->nb[1] == h_out->nb[1]) {
                                const ggml_tensor* wn = cgraph->nodes[uj.node_idx];
                                if (wn && wn->src[0]->ne[0] == 1 && wn->src[0]->ne[1] == 3 &&
                                    !ranges_overlap(tensor_range(wn->src[0]), r_hout) &&
                                    !ranges_overlap(tensor_range(wn->src[1]), r_hout)) {
                                    jw = j;
                                }
                                break;
                            }
                            if (unit_ov_w2f(uj, r_hout) || unit_ov_r2f(uj, r_hout)) break;
                        }
                    }
                    if (ok_tr && jw != op_units.size()) {
                        const bool hmid_live = calc_hmid_live(jm + 1u, r_hmid, (h_mid->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
                        if (u1.sk_hmid_ptr && hmid_live) {
                            ok_tr = false;
                        }
                    }
                    if (ok_tr && jw != op_units.size()) {
                        const bool hmid_live = calc_hmid_live(jm + 1u, r_hmid, (h_mid->flags & GGML_TENSOR_FLAG_OUTPUT) != 0);
                        const size_t h_tmp_b = static_cast<size_t>(h_out->ne[1]) * static_cast<size_t>(h_out->nb[1]);
                        const size_t h_tmp_al = (h_tmp_b + 4095u) & ~size_t(4095u);
                        const size_t y2_tmp_b = y2_need_tmp ? static_cast<size_t>(y2_out->ne[1]) * static_cast<size_t>(y2_out->nb[1]) : 0u;
                        void* hc_tmp = ctx->registry->ensure_hc_tmp(h_tmp_al + y2_tmp_b, static_cast<size_t>(hc_dst_slot));
                        if (hc_tmp) {
                            void* y2_tmp_p = y2_need_tmp ? (static_cast<uint8_t*>(hc_tmp) + h_tmp_al) : nullptr;
                            u1.fuse_kind   = (jr2 != op_units.size()) ? 62 : 60;
                            u1.fuse_out    = h_mid;
                            u1.fuse_out2   = y_out;
                            u1.sk_add      = m2;
                            u1.sk_a2       = v2;
                            u1.sk_dst2     = h_out;
                            u1.sk_hout_ptr = hc_tmp;
                            u1.sk_v3       = v3;
                            u1.sk_y2_out   = y2_out;
                            u1.sk_y2_ptr   = y2_tmp_p;
                            u1.mc_flags    = hmid_live ? 1u : 0u;
                            op_units[jr].mega_dead = true;
                            if (jr2 != op_units.size()) op_units[jr2].mega_dead = true;
                            op_units[jm].mega_dead = true;
                            op_units[jw].sk_hmid_ptr = hc_tmp;
                            size_t span_end = jw;
                            if (y2_need_tmp && jy2 != op_units.size()) {
                                op_units[jy2].sk_hmid_ptr = y2_tmp_p;
                                if (jy2 > span_end) span_end = jy2;
                            }
                            hc_tmp_end[hc_dst_slot] = span_end;
                            any_sk_pair = true;
                            const MemRange r_hc_tmp{reinterpret_cast<uintptr_t>(hc_tmp),
                                                    reinterpret_cast<uintptr_t>(hc_tmp) + h_tmp_al};
                            const MemRange r_y2_tmp{reinterpret_cast<uintptr_t>(y2_tmp_p),
                                                    reinterpret_cast<uintptr_t>(y2_tmp_p) + y2_tmp_b};
                            auto append_read_u = [&](OpUnit& tgt, const MemRange& mr) {
                                if (mr.lo >= mr.hi) return;
                                const uint32_t ro_ = static_cast<uint32_t>(unit_reads.size());
                                for (uint32_t ri_ = 0u; ri_ < tgt.read_cnt; ++ri_) {
                                    const MemRange rr_ = unit_reads[tgt.read_off + ri_];
                                    unit_reads.push_back(rr_);
                                }
                                unit_reads.push_back(mr);
                                tgt.read_off = ro_;
                                tgt.read_cnt = static_cast<uint32_t>(unit_reads.size()) - ro_;
                                tgt.r_min = std::min(tgt.r_min, mr.lo);
                                tgt.r_max = std::max(tgt.r_max, mr.hi);
                            };
                            append_read_u(op_units[jw], r_hc_tmp);
                            if (y2_need_tmp && jy2 != op_units.size()) {
                                append_read_u(op_units[jy2], r_y2_tmp);
                            }
                            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                            u1.r_min = UINTPTR_MAX; u1.r_max = 0;
                            auto pr = [&](const ggml_tensor* t) {
                                const MemRange mr = tensor_range(t);
                                if (mr.lo < mr.hi) { unit_reads.push_back(mr); u1.r_min = std::min(u1.r_min, mr.lo); u1.r_max = std::max(u1.r_max, mr.hi); }
                            };
                            auto pr_mr = [&](const MemRange& mr) {
                                if (mr.lo < mr.hi) { unit_reads.push_back(mr); u1.r_min = std::min(u1.r_min, mr.lo); u1.r_max = std::max(u1.r_max, mr.hi); }
                            };
                            pr(a1); pr(b1);
                            if (u1.sk_hmid_ptr) {
                                const size_t hm_tmp_b = static_cast<size_t>(h_mid->ne[1]) * static_cast<size_t>(h_mid->nb[1]);
                                const size_t hm_tmp_al = (hm_tmp_b + 4095u) & ~size_t(4095u);
                                const uintptr_t hmp_ = reinterpret_cast<uintptr_t>(u1.sk_hmid_ptr);
                                pr_mr(MemRange{hmp_, hmp_ + hm_tmp_al});
                            } else {
                                pr(h_mid);
                            }
                            pr(m2); pr(v2);
                            if (v3) pr(v3);
                            u1.read_off = new_ro; u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                            u1.w_min = UINTPTR_MAX; u1.w_max = 0;
                            auto pw = [&](const ggml_tensor* t) {
                                const MemRange mr = tensor_range(t);
                                if (mr.lo < mr.hi) { unit_writes.push_back(mr); u1.w_min = std::min(u1.w_min, mr.lo); u1.w_max = std::max(u1.w_max, mr.hi); }
                            };
                            auto pw_mr = [&](const MemRange& mr) {
                                if (mr.lo < mr.hi) { unit_writes.push_back(mr); u1.w_min = std::min(u1.w_min, mr.lo); u1.w_max = std::max(u1.w_max, mr.hi); }
                            };
                            if (hmid_live) pw(h_mid);
                            pw(y_out);
                            pw_mr(r_hc_tmp);
                            if (y2_out) {
                                if (y2_need_tmp && jy2 != op_units.size()) pw_mr(r_y2_tmp);
                                else if (!y2_need_tmp) pw(y2_out);
                            }
                            u1.write_off = new_wo; u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
                        }
                    }
                }
            }
        }
        if (any_sk_pair) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
        // Phase 1.5F2: Fuse hc_pair (fuse_kind=60) + sole RMS_NORM+MUL consumer (fuse_kind=1)
        //              -> k_mm_smallk_hc_pair_rn_f32 (fuse_kind=73; eliminates 48 MiB/call y_out round-trip!)
        const bool no_hc_pair_rn = kfd_config().no_hc_pair_rn;
        if (!no_hc_pair_rn && !no_fuse && op_units.size() >= 2u) {
            bool any_hcrn = false;
            auto unit_ov_r2rn = [&](const OpUnit& uu, const MemRange& target) -> bool {
                if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
                for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                    const MemRange& rr = unit_reads[uu.read_off + ri_];
                    if (rr.lo < target.hi && target.lo < rr.hi) return true;
                }
                return false;
            };
            auto unit_ov_w2rn = [&](const OpUnit& uu, const MemRange& target) -> bool {
                if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
                for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                    const MemRange& wr = unit_writes[uu.write_off + wi_];
                    if (wr.lo < target.hi && target.lo < wr.hi) return true;
                }
                return false;
            };
            for (size_t ui = 0u; ui < op_units.size(); ++ui) {
                OpUnit& u1 = op_units[ui];
                if (u1.mega_dead || u1.fuse_kind != 60 || !u1.fuse_out || !u1.fuse_out2 ||
                    !u1.sk_add || !u1.sk_a2 || !u1.sk_dst2) continue;
                const ggml_tensor* n1 = cgraph->nodes[u1.node_idx];
                if (!n1 || !n1->src[0] || !n1->src[1]) continue;
                const ggml_tensor* a1 = n1->src[0];
                const ggml_tensor* b1 = n1->src[1];
                const ggml_tensor* m2 = u1.sk_add;
                const ggml_tensor* v2 = u1.sk_a2;
                ggml_tensor* h_mid = u1.fuse_out;
                ggml_tensor* y_out = u1.fuse_out2;
                ggml_tensor* h_out = u1.sk_dst2;
                if (h_mid->nb[1] != 12u || h_out->nb[1] != 12u || b1->nb[1] != 4u || y_out->nb[1] != 4u) continue;
                if (a1->nb[0] != 4u || m2->nb[0] != 4u || v2->nb[0] != 4u) continue;
                if (y_out->flags & GGML_TENSOR_FLAG_OUTPUT) continue;
                const void* hm_p = u1.sk_hmid_ptr ? u1.sk_hmid_ptr : h_mid->data;
                const void* ho_p = u1.sk_hout_ptr ? u1.sk_hout_ptr : h_out->data;
                if (!aligned16(a1->data) || !aligned16(b1->data) || !aligned16(hm_p) ||
                    !aligned16(m2->data) || !aligned16(ho_p) || !aligned16(v2->data)) continue;
                const MemRange r_y = tensor_range(y_out), r_hm = tensor_range(h_mid);
                const MemRange r_ho = tensor_range(h_out), r_b1 = tensor_range(b1);
                const MemRange r_a1 = tensor_range(a1), r_m2 = tensor_range(m2), r_v2 = tensor_range(v2);
                size_t j2 = op_units.size();
                for (size_t j = ui + 1u; j < op_units.size() && j <= ui + 64u; ++j) {
                    const OpUnit& uj = op_units[j];
                    if (uj.mega_dead) continue;
                    const ggml_tensor* nj = cgraph->nodes[uj.node_idx];
                    if (uj.fuse_kind == 1 && !uj.sk_hmid_ptr && uj.extra_cnt >= 1u && uj.extra_srcs[0] && uj.fuse_out &&
                        nj && nj->src[0] && nj->src[0]->data == y_out->data &&
                        nj->src[0]->ne[2] == 1 && nj->src[0]->ne[3] == 1) {
                        j2 = j;
                        break;
                    }
                    if (unit_ov_w2rn(uj, r_y) || unit_ov_r2rn(uj, r_y)) break;
                }
                if (j2 >= op_units.size()) continue;
                OpUnit& u2 = op_units[j2];
                const ggml_tensor* n2 = cgraph->nodes[u2.node_idx];
                const ggml_tensor* rn_w = u2.extra_srcs[0];
                ggml_tensor* rn_out = u2.fuse_out;
                if (u2.pack_bf16_b && u2.pack_f16_b) continue;
                if (!n2 || rn_w->type != GGML_TYPE_F32 || rn_out->type != GGML_TYPE_F32) continue;
                if (rn_w->nb[0] != 4u || rn_out->nb[0] != 4u) continue;
                if (rn_out->ne[0] <= 0 || rn_out->ne[0] > 4096 || (rn_out->ne[0] & 3) != 0) continue;
                if (rn_out->ne[1] <= 0 || rn_out->ne[2] != 1 || rn_out->ne[3] != 1) continue;
                if (static_cast<uint64_t>(rn_out->ne[0]) * static_cast<uint64_t>(rn_out->ne[1]) !=
                    static_cast<uint64_t>(b1->ne[1])) continue;
                if (rn_w->ne[0] != rn_out->ne[0] || rn_w->ne[1] != 1 || rn_w->ne[2] != 1 || rn_w->ne[3] != 1) continue;
                if (!aligned16(rn_w->data) || !aligned16(rn_out->data) || (rn_out->nb[1] & 15u) != 0u) continue;
                if (n2->src[0]->ne[0] != rn_out->ne[0] || n2->src[0]->ne[1] != rn_out->ne[1] ||
                    n2->src[0]->nb[1] != static_cast<uint64_t>(rn_out->ne[0]) * 4u) continue;
                const MemRange r_rn = tensor_range(rn_out), r_rw = tensor_range(rn_w);
                if (ranges_overlap(r_rn, r_hm) || ranges_overlap(r_rn, r_ho) ||
                    ranges_overlap(r_rn, r_m2) || ranges_overlap(r_rn, r_v2) ||
                    ranges_overlap(r_rn, r_a1) || ranges_overlap(r_rn, r_rw)) continue;
                if (ranges_overlap(r_rn, r_b1) &&
                    !(rn_out->data == b1->data && rn_out->nb[1] == static_cast<uint64_t>(rn_out->ne[0]) * 4u)) continue;
                bool safe_rn = true;
                for (size_t mid = ui + 1u; mid < j2 && safe_rn; ++mid) {
                    const OpUnit& um = op_units[mid];
                    if (um.mega_dead) continue;
                    if (u1.sk_hout_ptr && (um.sk_hmid_ptr == u1.sk_hout_ptr || um.sk_hout_ptr == u1.sk_hout_ptr)) safe_rn = false;
                    if (u1.sk_hmid_ptr && (um.sk_hmid_ptr == u1.sk_hmid_ptr || um.sk_hout_ptr == u1.sk_hmid_ptr)) safe_rn = false;
                    if (unit_ov_w2rn(um, r_hm) || unit_ov_r2rn(um, r_hm) ||
                        unit_ov_w2rn(um, r_ho) || unit_ov_r2rn(um, r_ho) ||
                        unit_ov_w2rn(um, r_rn) || unit_ov_r2rn(um, r_rn) ||
                        unit_ov_w2rn(um, r_rw) || unit_ov_w2rn(um, r_a1) ||
                        unit_ov_w2rn(um, r_b1) || unit_ov_w2rn(um, r_m2) ||
                        unit_ov_w2rn(um, r_v2)) safe_rn = false;
                }
                if (rn_out->data != y_out->data) {
                    for (size_t uk = j2 + 1u; uk < op_units.size() && safe_rn; ++uk) {
                        const OpUnit& uo = op_units[uk];
                        if (uo.mega_dead) continue;
                        if (unit_ov_r2rn(uo, r_y) || unit_ov_w2rn(uo, r_y)) safe_rn = false;
                    }
                }
                if (!safe_rn) continue;
                u1.fuse_kind = 73;
                u1.extra_srcs[0] = rn_w;
                u1.extra_cnt = 1u;
                u1.fuse_out3 = rn_out;
                u1.fuse_f0 = op_f32(n2, 0);
                u1.pack_bf16_b = u2.pack_bf16_b;
                u1.pack_f16_b = u2.pack_f16_b;
                u1.pack_bf16_uses = u2.pack_bf16_uses;
                u1.pack_f16_uses = u2.pack_f16_uses;
                u1.pack_elide_f32 = u2.pack_elide_f32;
                const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                for (uint32_t ri_ = 0u; ri_ < u1.read_cnt; ++ri_) unit_reads.push_back(unit_reads[u1.read_off + ri_]);
                unit_reads.push_back(r_rw);
                u1.read_off = new_ro;
                u1.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                u1.r_min = std::min(u1.r_min, r_rw.lo);
                u1.r_max = std::max(u1.r_max, r_rw.hi);
                const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                u1.w_min = UINTPTR_MAX; u1.w_max = 0;
                auto pw_rn = [&](const MemRange& mr) {
                    if (mr.lo < mr.hi) {
                        unit_writes.push_back(mr);
                        u1.w_min = std::min(u1.w_min, mr.lo);
                        u1.w_max = std::max(u1.w_max, mr.hi);
                    }
                };
                if ((u1.mc_flags & 1u) != 0u) pw_rn(r_hm);
                if (u1.sk_hout_ptr) {
                    const size_t h_tmp_b_ = static_cast<size_t>(h_out->ne[1]) * static_cast<size_t>(h_out->nb[1]);
                    const size_t h_tmp_al_ = (h_tmp_b_ + 4095u) & ~size_t(4095u);
                    const uintptr_t htp_ = reinterpret_cast<uintptr_t>(u1.sk_hout_ptr);
                    pw_rn(MemRange{htp_, htp_ + h_tmp_al_});
                } else {
                    pw_rn(r_ho);
                }
                pw_rn(r_rn);
                u1.write_off = new_wo;
                u1.write_cnt = static_cast<uint32_t>(unit_writes.size()) - new_wo;
                u2.mega_dead = true;
                any_hcrn = true;
            }
            if (any_hcrn) {
                op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                              [](const OpUnit& u_) { return u_.mega_dead; }),
                               op_units.end());
            }
        }
    }

    // Phase 1.5G: 100%-Generic MUL_MAT + MUL_MAT -> CONCAT(dim=0) Direct Strided Output Elision (prefill m>=16 & decode m==1)
    const bool no_mm_concat_fuse = kfd_config().no_mm_concat_fuse;
    static const bool no_mm_concat_m1   = kfd_config().no_mm_concat_m1;
    static const bool no_cat_m1_ser     = kfd_config().no_cat_m1_ser;
    const bool cat_m1_dbg = kfd_config().elem_dbg;
    if (!no_fuse && !no_mm_concat_fuse && op_units.size() >= 3u) {
        static std::atomic<uint32_t> cat_m1_dbg_cnt{0u};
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
            const bool is_m1_cat = (cat->ne[1] == 1);
            if ((cat->ne[1] < 16 && (no_mm_concat_m1 || !is_m1_cat)) || cat->ne[2] != 1 || cat->ne[3] != 1) continue;
            if (!aligned16(cat->data) || (cat->nb[1] & 15u) != 0u) continue;
            // Defer to outermost CONCAT(dim=0) if this CONCAT is solely consumed by another CONCAT(dim=0)
            if (!(cat->flags & GGML_TENSOR_FLAG_OUTPUT) && st.get_use_cnt(cat) == 1u) {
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
            const char* fail_why = "";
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
                        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || t->view_src || st.get_use_cnt(t) != 1u) { tree_ok = false; fail_why = "mid_cat_live"; return; }
                        if (n_mid_cats >= 8) { tree_ok = false; fail_why = "mid_cat_cap"; return; }
                        mid_cats[n_mid_cats++] = cur_ui;
                    }
                    const int u0 = find_unit_before(t->src[0], cur_ui);
                    const int u1 = find_unit_before(t->src[1], cur_ui);
                    if (u0 < 0 || u1 < 0) { tree_ok = false; fail_why = "missing_pred"; return; }
                    self(self, t->src[0], static_cast<size_t>(u0), off_b, false);
                    self(self, t->src[1], static_cast<size_t>(u1), off_b + static_cast<uint64_t>(t->src[0]->ne[0]) * 4u, false);
                    return;
                }
                if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                    t->type == GGML_TYPE_F32 && t->nb[0] == 4u &&
                    t->ne[1] == cat->ne[1] && t->ne[2] == 1 && t->ne[3] == 1 &&
                    (t->ne[0] & 3) == 0 && (off_b & 15u) == 0u &&
                    !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && !t->view_src && st.get_use_cnt(t) == 1u &&
                    !op_units[cur_ui].mm_dst_ptr && n_leaves < 8) {
                    leaves[n_leaves++] = {cur_ui, off_b};
                    return;
                }
                tree_ok = false;
                fail_why = "non_mm_leaf";
            };
            collect_tree(collect_tree, cat, ui, 0u, true);
            if (!tree_ok || n_leaves < 2) {
                if (__builtin_expect(cat_m1_dbg, 0) && is_m1_cat && cat_m1_dbg_cnt < 16u) {
                    ++cat_m1_dbg_cnt;
                    std::fprintf(stderr, "[cat-m1] skip d_ne0=%lld why=%s n_leaves=%d\n", (long long)cat->ne[0], fail_why, n_leaves);
                    std::fflush(stderr);
                }
                continue;
            }

            // Verify alias & liveness safety across [min_ui .. ui]
            const MemRange r_cat = tensor_range(cat);
            size_t min_ui = ui;
            bool safe_ok = true;
            for (int li = 0; li < n_leaves && safe_ok; ++li) {
                if (leaves[li].ui < min_ui) min_ui = leaves[li].ui;
                const ggml_tensor* mm = cgraph->nodes[op_units[leaves[li].ui].node_idx];
                for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                    if (mm->src[s_] && ranges_overlap(r_cat, tensor_range(mm->src[s_]))) { safe_ok = false; fail_why = "src_ov_cat"; break; }
                }
            }
            if (!safe_ok) {
                if (__builtin_expect(cat_m1_dbg, 0) && is_m1_cat && cat_m1_dbg_cnt < 16u) {
                    ++cat_m1_dbg_cnt;
                    std::fprintf(stderr, "[cat-m1] skip d_ne0=%lld why=%s\n", (long long)cat->ne[0], fail_why);
                    std::fflush(stderr);
                }
                continue;
            }
            auto is_in_tree = [&](size_t idx_c) -> bool {
                for (int li = 0; li < n_leaves; ++li) if (leaves[li].ui == idx_c) return true;
                for (int mi = 0; mi < n_mid_cats; ++mi) if (mid_cats[mi] == idx_c) return true;
                return false;
            };
            for (size_t mid = min_ui; mid < ui && safe_ok; ++mid) {
                if (op_units[mid].mega_dead || is_in_tree(mid)) continue;
                if (unit_ov_w3(op_units[mid], r_cat) || unit_ov_r3(op_units[mid], r_cat)) { safe_ok = false; fail_why = "mid_ov_cat"; }
            }
            if (!safe_ok) {
                if (__builtin_expect(cat_m1_dbg, 0) && is_m1_cat && cat_m1_dbg_cnt < 16u) {
                    ++cat_m1_dbg_cnt;
                    std::fprintf(stderr, "[cat-m1] skip d_ne0=%lld why=%s\n", (long long)cat->ne[0], fail_why);
                    std::fflush(stderr);
                }
                continue;
            }

            // Redirect every leaf MUL_MAT directly into its strided slice of cat->data and elide all CONCATs!
            for (int li = 0; li < n_leaves; ++li) {
                OpUnit& lu = op_units[leaves[li].ui];
                const ggml_tensor* lmm = cgraph->nodes[lu.node_idx];
                lu.mm_dst_ptr = static_cast<uint8_t*>(cat->data) + leaves[li].col_off_b;
                lu.mm_dst_nb1 = cat->nb[1];
                const uint64_t lbytes = static_cast<uint64_t>(lmm->ne[0]) * 4u;
                const MemRange r_wr = (no_cat_m1_ser && is_m1_cat && ((leaves[li].col_off_b | lbytes) & 255u) == 0u)
                    ? MemRange{r_cat.lo + leaves[li].col_off_b, r_cat.lo + leaves[li].col_off_b + lbytes}
                    : r_cat;
                const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                unit_writes.push_back(r_wr);
                lu.write_off = new_wo;
                lu.write_cnt = 1u;
                lu.w_min = r_wr.lo;
                lu.w_max = r_wr.hi;
            }
            for (int mi = 0; mi < n_mid_cats; ++mi) op_units[mid_cats[mi]].mega_dead = true;
            cu.mega_dead = true;
            any_cat_elided = true;
            if (__builtin_expect(cat_m1_dbg, 0) && is_m1_cat && cat_m1_dbg_cnt < 16u) {
                ++cat_m1_dbg_cnt;
                std::fprintf(stderr, "[cat-m1] ELIDED d_ne0=%lld n_leaves=%d n_mid=%d\n", (long long)cat->ne[0], n_leaves, n_mid_cats);
                std::fflush(stderr);
            }
        }
        if (any_cat_elided) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5G2: Fallback 3-way dim=0 rows=1 CONCAT fusion (concat(concat(A,B),C) -> k_concat3_row1_u32x4, fuse_kind=72)
    const bool no_concat3 = kfd_config().no_concat3;
    if (!no_fuse && !no_concat3 && op_units.size() >= 2u) {
        bool any_c3 = false;
        for (size_t ui2 = 1u; ui2 < op_units.size(); ++ui2) {
            OpUnit& u2 = op_units[ui2];
            if (u2.mega_dead || u2.fuse_kind != 0) continue;
            const ggml_tensor* c2 = cgraph->nodes[u2.node_idx];
            if (!c2 || c2->op != GGML_OP_CONCAT || op_i32(c2, 0) != 0 || !c2->src[0] || !c2->src[1]) continue;
            if (c2->type != GGML_TYPE_F32 || c2->nb[0] != 4u || c2->ne[1] != 1 || c2->ne[2] != 1 || c2->ne[3] != 1) continue;
            if (c2->src[0]->ne[1] != 1 || c2->src[1]->ne[1] != 1 || (c2->ne[0] & 3) != 0) continue;
            const bool left_inner = (c2->src[0]->op == GGML_OP_CONCAT && op_i32(c2->src[0], 0) == 0);
            const bool right_inner = (c2->src[1]->op == GGML_OP_CONCAT && op_i32(c2->src[1], 0) == 0);
            if (left_inner == right_inner) continue;
            const ggml_tensor* c1 = left_inner ? c2->src[0] : c2->src[1];
            if (!c1 || !c1->src[0] || !c1->src[1] || (c1->flags & GGML_TENSOR_FLAG_OUTPUT) || c1->view_src || st.get_use_cnt(c1) != 1u) continue;
            if (c1->type != GGML_TYPE_F32 || c1->nb[0] != 4u || c1->ne[1] != 1 || c1->ne[2] != 1 || c1->ne[3] != 1) continue;
            if (c1->src[0]->ne[1] != 1 || c1->src[1]->ne[1] != 1) continue;
            const ggml_tensor* s0 = left_inner ? c1->src[0] : c2->src[0];
            const ggml_tensor* s1 = left_inner ? c1->src[1] : c1->src[0];
            const ggml_tensor* s2 = left_inner ? c2->src[1] : c1->src[1];
            if (!s0 || !s1 || !s2 || s0->nb[0] != 4u || s1->nb[0] != 4u || s2->nb[0] != 4u) continue;
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || s2->type != GGML_TYPE_F32) continue;
            if (s0->ne[0] <= 0 || s1->ne[0] <= 0 || s2->ne[0] <= 0) continue;
            if (((s0->ne[0] | s1->ne[0] | s2->ne[0]) & 3) != 0) continue;
            if (s0->ne[0] + s1->ne[0] + s2->ne[0] != c2->ne[0] ||
                static_cast<uint64_t>(c2->ne[0] >> 2) > 0xffffffffULL) continue;
            if (((reinterpret_cast<uintptr_t>(s0->data) | reinterpret_cast<uintptr_t>(s1->data) |
                  reinterpret_cast<uintptr_t>(s2->data) | reinterpret_cast<uintptr_t>(c2->data)) & 3u) != 0u) continue;
            int ui1 = -1;
            for (int pj = static_cast<int>(ui2) - 1; pj >= 0; --pj) {
                if (!op_units[pj].mega_dead && cgraph->nodes[op_units[pj].node_idx] == c1 && op_units[pj].fuse_kind == 0) { ui1 = pj; break; }
            }
            if (ui1 < 0) continue;
            const MemRange r_c1 = tensor_range(c1), r_c2 = tensor_range(c2);
            const MemRange r_s0 = tensor_range(s0), r_s1 = tensor_range(s1), r_s2 = tensor_range(s2);
            if (ranges_overlap(r_c2, r_s0) || ranges_overlap(r_c2, r_s1) || ranges_overlap(r_c2, r_s2)) continue;
            bool ok_c3 = true;
            for (size_t mid = static_cast<size_t>(ui1) + 1u; mid < ui2 && ok_c3; ++mid) {
                const OpUnit& um = op_units[mid];
                if (um.mega_dead) continue;
                if (um.r_min < r_c1.hi && r_c1.lo < um.r_max) ok_c3 = false;
                if (um.w_min < r_c1.hi && r_c1.lo < um.w_max) ok_c3 = false;
                if (left_inner) {
                    if (um.w_min < r_s0.hi && r_s0.lo < um.w_max) ok_c3 = false;
                    if (um.w_min < r_s1.hi && r_s1.lo < um.w_max) ok_c3 = false;
                } else {
                    if (um.w_min < r_s1.hi && r_s1.lo < um.w_max) ok_c3 = false;
                    if (um.w_min < r_s2.hi && r_s2.lo < um.w_max) ok_c3 = false;
                }
            }
            if (!ok_c3) continue;
            u2.fuse_kind = 72;
            u2.fuse_out = const_cast<ggml_tensor*>(c2);
            u2.extra_srcs[0] = s0; u2.extra_srcs[1] = s1; u2.extra_srcs[2] = s2;
            u2.extra_cnt = 3u;
            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
            unit_reads.push_back(r_s0); unit_reads.push_back(r_s1); unit_reads.push_back(r_s2);
            u2.read_off = new_ro; u2.read_cnt = 3u;
            u2.r_min = std::min({r_s0.lo, r_s1.lo, r_s2.lo});
            u2.r_max = std::max({r_s0.hi, r_s1.hi, r_s2.hi});
            const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
            unit_writes.push_back(r_c2);
            u2.write_off = new_wo; u2.write_cnt = 1u;
            u2.w_min = r_c2.lo; u2.w_max = r_c2.hi;
            op_units[static_cast<size_t>(ui1)].mega_dead = true;
            any_c3 = true;
        }
        if (any_c3) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

    // Phase 1.5I: MIT Gufo ConvEpilogue — fuse Q8_0 projection slices directly with SSM_CONV(f=57)+SiLU!
    // Eliminates k_mall_ssm_conv_f32_64x64 (42.8 ms/pass on NemoChonk) & 95.3% of qkv DRAM writes (100% bit-exact!).
    const bool no_mm_conv_fuse = kfd_config().no_mm_conv_fuse;
    static const bool no_conv_f55     = kfd_config().no_conv_f55;
    static const bool conv_f55_dbg    = kfd_config().conv_f55_dbg;
    if (!no_fuse && !no_mm_conv_fuse && is_prefill_graph && op_units.size() >= 2u) {
        uint32_t f55_dbg_cnt = 0u;
        auto f55_log = [&](const char* tag_, const char* why, uint32_t nr_, uint32_t nt_, uint32_t ns_, uint32_t nsl_, uint32_t sumn_, int extra_ = 0) {
            if (conv_f55_dbg && f55_dbg_cnt < 16u) {
                ++f55_dbg_cnt;
                std::fprintf(stderr, "[conv-%s] %s nr=%u nt=%u ns=%u n_sl=%u sum_n=%u extra=%d\n",
                             tag_, why, nr_, nt_, ns_, nsl_, sumn_, extra_);
                std::fflush(stderr);
            }
        };
        auto unit_ov_rc = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.read_cnt || uu.r_max <= target.lo || target.hi <= uu.r_min) return false;
            for (uint32_t ri_ = 0u; ri_ < uu.read_cnt; ++ri_) {
                const MemRange& rr = unit_reads[uu.read_off + ri_];
                if (rr.lo < target.hi && target.lo < rr.hi) return true;
            }
            return false;
        };
        auto unit_ov_wc = [&](const OpUnit& uu, const MemRange& target) -> bool {
            if (!uu.write_cnt || uu.w_max <= target.lo || target.hi <= uu.w_min) return false;
            for (uint32_t wi_ = 0u; wi_ < uu.write_cnt; ++wi_) {
                const MemRange& wr = unit_writes[uu.write_off + wi_];
                if (wr.lo < target.hi && target.lo < wr.hi) return true;
            }
            return false;
        };
        std::vector<std::pair<size_t, size_t>> gr_tmp_spans;
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& cu = op_units[ui];
            if (cu.mega_dead) continue;
            const bool is_f55 = (!no_conv_f55 && cu.fuse_kind == 55 && cu.w14a_conv_idx >= 0);
            const bool is_f37 = (!no_conv_f55 && cu.fuse_kind == 37 && cu.conv_pf_idx >= 0);
            const bool is_f20 = (!no_conv_f55 && cu.fuse_kind == 20);
            const bool is_conv_ext = (is_f55 || is_f37 || is_f20);
            if (!is_conv_ext && cu.fuse_kind != 57) continue;
            const char* ctag = is_f55 ? "f55" : (is_f37 ? "f37" : "f20");
            const ggml_tensor* coef = nullptr;
            const ggml_tensor* mc_x = nullptr;
            const ggml_tensor* st_in_cu = nullptr;
            ggml_tensor* st_out_cu = nullptr;
            uint32_t nr = 0u, nt = 0u, ns = 0u;
            if (is_f55) {
                const W14aConvFuseInfo& ci = w14a_conv_infos[cu.w14a_conv_idx];
                if (!ci.apply_silu || ci.bias_node || ci.use_inplace || !ci.cat_node || !ci.cpy_node || !ci.coef_node || !cu.fuse_out) {
                    f55_log(ctag, "skip_ci", 0, 0, 0, 0, 0,
                            (ci.apply_silu ? 1 : 0) | (ci.bias_node ? 2 : 0) | (ci.use_inplace ? 4 : 0));
                    continue;
                }
                st_in_cu  = ci.cat_node->src[0];
                mc_x      = ci.cat_node->src[1];
                st_out_cu = ci.cpy_node;
                coef      = ci.coef_node;
                if (!st_in_cu || !mc_x || !st_out_cu || !coef) { f55_log(ctag, "skip_null", 0, 0, 0, 0, 0); continue; }
                if (st_in_cu->type != GGML_TYPE_F32 || mc_x->type != GGML_TYPE_F32 || st_out_cu->type != GGML_TYPE_F32) {
                    f55_log(ctag, "skip_type", 0, 0, 0, 0, 0); continue;
                }
                if (st_in_cu->nb[0] != 4u || st_in_cu->nb[1] < 12u || mc_x->nb[1] != 4u) {
                    f55_log(ctag, "skip_nb", (uint32_t)st_in_cu->nb[0], (uint32_t)st_in_cu->nb[1], (uint32_t)mc_x->nb[1], 0, 0); continue;
                }
                if (mc_x->flags & GGML_TENSOR_FLAG_OUTPUT) { f55_log(ctag, "skip_outflag", 0, 0, 0, 0, 0); continue; }
                nr = static_cast<uint32_t>(coef->ne[1]);
                nt = static_cast<uint32_t>(cu.fuse_out->ne[1]);
                ns = static_cast<uint32_t>(ci.cat_node->ne[2]);
            } else if (is_f37) {
                const ConvPrefillFuseInfo& ci = conv_pf_infos[cu.conv_pf_idx];
                if (!ci.cat_node || !ci.cpy_node || !ci.coef_node || !ci.silu_node || !cu.fuse_out) {
                    f55_log(ctag, "skip_ci", 0, 0, 0, 0, 0,
                            (ci.inplace_s1_dst ? 1 : 0) | (ci.mid_gr ? 2 : 0));
                    continue;
                }
                st_in_cu  = ci.cat_node->src[0];
                mc_x      = ci.cat_node->src[1];
                st_out_cu = ci.cpy_node;
                coef      = ci.coef_node;
                if (!st_in_cu || !mc_x || !st_out_cu || !coef) { f55_log(ctag, "skip_null", 0, 0, 0, 0, 0); continue; }
                if (st_in_cu->type != GGML_TYPE_F32 || mc_x->type != GGML_TYPE_F32 || st_out_cu->type != GGML_TYPE_F32) {
                    f55_log(ctag, "skip_type", 0, 0, 0, 0, 0); continue;
                }
                if (st_in_cu->nb[0] != 4u || st_in_cu->nb[1] < 12u || mc_x->nb[1] != 4u) {
                    f55_log(ctag, "skip_nb", (uint32_t)st_in_cu->nb[0], (uint32_t)st_in_cu->nb[1], (uint32_t)mc_x->nb[1], 0, 0); continue;
                }
                if (mc_x->flags & GGML_TENSOR_FLAG_OUTPUT) { f55_log(ctag, "skip_outflag", 0, 0, 0, 0, 0); continue; }
                nr = static_cast<uint32_t>(coef->ne[1]);
                nt = static_cast<uint32_t>(cu.fuse_out->ne[1]);
                ns = static_cast<uint32_t>(ci.cat_node->ne[2]);
            } else if (is_f20) {
                ggml_tensor* cnode = cgraph->nodes[cu.node_idx];
                if (!cnode || !cnode->src[0] || !cnode->src[1] || !cu.extra_srcs[0] || !cu.fuse_out2 || !cu.fuse_out) continue;
                st_in_cu  = cnode->src[0];
                mc_x      = cnode->src[1];
                st_out_cu = cu.fuse_out2;
                coef      = cu.extra_srcs[0];
                nt = static_cast<uint32_t>(mc_x->ne[0]);
                if (nt < 128u) continue;
                if (st_in_cu->type != GGML_TYPE_F32 || mc_x->type != GGML_TYPE_F32 || st_out_cu->type != GGML_TYPE_F32) {
                    f55_log(ctag, "skip_type", 0, nt, 0, 0, 0); continue;
                }
                if (st_in_cu->nb[0] != 4u || st_in_cu->nb[1] < 12u || mc_x->nb[1] != 4u) {
                    f55_log(ctag, "skip_nb", (uint32_t)st_in_cu->nb[0], (uint32_t)st_in_cu->nb[1], (uint32_t)mc_x->nb[1], 0, 0); continue;
                }
                if (mc_x->flags & GGML_TENSOR_FLAG_OUTPUT) { f55_log(ctag, "skip_outflag", 0, nt, 0, 0, 0); continue; }
                nr = static_cast<uint32_t>(cnode->ne[1]);
                ns = static_cast<uint32_t>(cnode->ne[2]);
                if (static_cast<uint32_t>(coef->ne[1]) != nr) { f55_log(ctag, "skip_coef_nr", nr, nt, ns, 0, 0); continue; }
            } else {
                if ((cu.mc_flags & 3u) != 3u || (cu.mc_flags & 4u) != 0u || (cu.mc_flags & 8u) != 0u) continue;
                ggml_tensor* cnode = cgraph->nodes[cu.node_idx];
                if (!cnode || !cu.mc_x || !cu.mc_state_in || !cu.fuse_out) continue;
                coef     = cnode->src[1];
                mc_x     = cu.mc_x;
                st_in_cu = cu.mc_state_in;
                st_out_cu = cu.mc_state_out;
                nr = coef ? static_cast<uint32_t>(coef->ne[1]) : 0u;
                nt = static_cast<uint32_t>(cnode->ne[1]);
                ns = static_cast<uint32_t>(cnode->ne[2]);
            }
            if (!coef || coef->type != GGML_TYPE_F32 || coef->ne[0] != 4 || coef->nb[0] != 4u) {
                if (is_conv_ext) f55_log(ctag, "skip_coef", nr, nt, ns, 0, 0);
                continue;
            }
            if (ns != 1u || nt < 256u || nr < 256u || (nr & 255u) != 0u) {
                if (is_conv_ext) f55_log(ctag, "skip_shape", nr, nt, ns, 0, 0);
                continue;
            }
            const ggml_tensor* cout = cu.fuse_out;
            if (cout->type != GGML_TYPE_F32 || cout->nb[0] != 4u || (cout->nb[1] & 15u) != 0u) {
                if (is_conv_ext) f55_log(ctag, "skip_cout", nr, nt, ns, 0, 0, (int)cout->nb[1]);
                continue;
            }
            const uint64_t nr_b = static_cast<uint64_t>(nr) * 4u;
            const uint64_t mcx_row_b = static_cast<uint64_t>(mc_x->nb[0]);
            if (mcx_row_b < nr_b || (mcx_row_b & 15u) != 0u) {
                if (is_conv_ext) f55_log(ctag, "skip_mcx_nb0", nr, nt, ns, 0, 0, (int)mcx_row_b);
                continue;
            }
            const MemRange r_cout = tensor_range(cout);
            const MemRange r_stin = tensor_range(st_in_cu);
            const MemRange r_coef = tensor_range(coef);
            const MemRange r_stout = st_out_cu ? tensor_range(st_out_cu) : MemRange{0, 0};
            if (ranges_overlap(r_cout, r_stin) || ranges_overlap(r_cout, r_coef)) {
                if (is_conv_ext) f55_log(ctag, "skip_ov_cout", nr, nt, ns, 0, 0);
                continue;
            }
            if (is_conv_ext && st_out_cu && ranges_overlap(r_cout, r_stout)) {
                f55_log(ctag, "skip_ov_stout", nr, nt, ns, 0, 0);
                continue;
            }
            const uintptr_t x_base = reinterpret_cast<uintptr_t>(mc_x->data);
            const uint64_t row_b   = mcx_row_b;
            struct ConvSlice { size_t ui; uint32_t c_off; uint32_t n; bool split_proj; void* orig_dst; uint64_t orig_nb1; };
            ConvSlice slices[8];
            int n_sl = 0;
            uint32_t sum_n = 0u;
            uint32_t dbg_sl_n = 0u, dbg_sl_nb1 = 0u;
            const bool no_wmma_15i = kfd_config().no_wmma;
            const bool no_regw_q8_15i = kfd_config().no_regw_q8;
            static const bool no_256_15i = std::getenv("GGML_KFD_NO_256") != nullptr;
            if (no_wmma_15i || no_256_15i) continue;
            for (int pj = static_cast<int>(ui) - 1; pj >= 0 && static_cast<int>(ui) - pj <= 64; --pj) {
                const OpUnit& lu = op_units[pj];
                if (lu.mega_dead || lu.fuse_kind != 0 || lu.mm_act_op || lu.mm_conv_raw) continue;
                ggml_tensor* ln = cgraph->nodes[lu.node_idx];
                if (!ln || ln->op != GGML_OP_MUL_MAT || !ln->src[0] || !ln->src[1] || ln->src[2] || ln->src[3]) continue;
                const ggml_tensor* a_sl = ln->src[0];
                const ggml_tensor* b_sl = ln->src[1];
                const ggml_type st0 = a_sl->type;
                const bool is_q8_sl = (st0 == GGML_TYPE_Q8_0);
                if (is_q8_sl && no_regw_q8_15i) continue;
                const bool is_fp_sl = (st0 == GGML_TYPE_BF16 || st0 == GGML_TYPE_F16);
                const bool is_kq_sl64 = (st0 == GGML_TYPE_Q4_0 || st0 == GGML_TYPE_Q4_1 ||
                                         st0 == GGML_TYPE_Q5_0 || st0 == GGML_TYPE_Q5_1 ||
                                         st0 == GGML_TYPE_IQ4_NL || st0 == GGML_TYPE_Q2_0);
                const bool is_kq_sl128 = (st0 == GGML_TYPE_Q1_0 || st0 == GGML_TYPE_PTQ1_0);
                const bool is_kq_sl256 = (st0 == GGML_TYPE_IQ4_XS || st0 == GGML_TYPE_Q4_K ||
                                          st0 == GGML_TYPE_Q5_K || st0 == GGML_TYPE_Q6_K ||
                                          st0 == GGML_TYPE_Q3_K || st0 == GGML_TYPE_TQ1_0);
                const bool is_kq_sl = is_kq_sl64 || is_kq_sl128 || is_kq_sl256;
                const bool need_kq_al2 = (st0 == GGML_TYPE_Q4_0 || st0 == GGML_TYPE_Q4_1 ||
                                          st0 == GGML_TYPE_Q5_0 || st0 == GGML_TYPE_Q5_1 ||
                                          st0 == GGML_TYPE_IQ4_NL || st0 == GGML_TYPE_IQ4_XS ||
                                          st0 == GGML_TYPE_Q4_K || st0 == GGML_TYPE_Q5_K ||
                                          st0 == GGML_TYPE_Q6_K);
                if ((!is_q8_sl && !is_fp_sl && !is_kq_sl) || ln->type != GGML_TYPE_F32 || ln->nb[0] != 4u) continue;
                if (static_cast<uint32_t>(ln->ne[1]) != nt || ln->ne[2] != 1 || ln->ne[3] != 1 ||
                    a_sl->ne[2] != 1 || a_sl->ne[3] != 1 || b_sl->ne[2] != 1 || b_sl->ne[3] != 1) continue;
                const enum ggml_prec p0_sl = ggml_prec_get_src(ln, 0);
                const enum ggml_prec p1_sl = ggml_prec_get_src(ln, 1);
                if (!((p0_sl == GGML_PREC_UNDEFINED || p0_sl >= GGML_PREC_F16) &&
                      (p1_sl == GGML_PREC_UNDEFINED || p1_sl >= GGML_PREC_F16))) continue;
                if (b_sl->type != GGML_TYPE_F16 && b_sl->type != GGML_TYPE_BF16 && b_sl->type != GGML_TYPE_F32) continue;
                if (b_sl->nb[0] != ggml_type_size(b_sl->type) || b_sl->nb[1] == 0u) continue;
                if (b_sl->type == GGML_TYPE_F32 &&
                    (((reinterpret_cast<uintptr_t>(b_sl->data) | b_sl->nb[1] | b_sl->nb[2] | b_sl->nb[3]) & 15u) != 0u)) continue;
                const uint32_t n_l = static_cast<uint32_t>(ln->ne[0]);
                const uint32_t k_l = static_cast<uint32_t>(a_sl->ne[0]);
                const uint32_t n_align_mask = is_q8_sl ? 255u : 127u;
                const uint32_t n_min_sl = is_q8_sl ? 256u : 128u;
                const uint32_t k_align_mask = is_kq_sl256 ? 255u : (is_kq_sl128 ? 127u : 63u);
                if (n_l < n_min_sl || (n_l & n_align_mask) != 0u || k_l < 128u || (k_l & k_align_mask) != 0u) continue;
                const uint64_t wgs_256_sl = static_cast<uint64_t>((nt + 255u) / 256u) * ((n_l + 127u) / 128u);
                if (!(wgs_256_sl >= 20u || (wgs_256_sl >= 16u && k_l >= 1024u))) continue;
                if (kfd_compute_pack_b_layout(nt, k_l, 1u, 1u).pbytes > (512ULL << 20)) continue;
                const uint64_t a_al_sl = reinterpret_cast<uintptr_t>(a_sl->data) | a_sl->nb[1] | a_sl->nb[2] | a_sl->nb[3];
                if (is_fp_sl && (a_al_sl & 15u) != 0u) continue;
                if ((is_q8_sl || need_kq_al2) && (a_al_sl & 1u) != 0u) continue;
                if (is_q8_sl) {
                    if (static_cast<uint64_t>(a_sl->nb[1]) * n_l > 0xffffffffULL) continue;
                    if ((static_cast<uint64_t>(k_l >> 6) * 1088ULL) * ((n_l + 15u) >> 4) > 0xffffffffULL) continue;
                }
                if (ctx && ctx->registry && !ctx->registry->has_soa_overlap(a_sl)) {
                    const KfdTuneKey wk_sl{TUNE_WMMA_TILE, static_cast<uint32_t>(st0), nt, n_l, k_l};
                    int wknob_sl = 0;
                    if (KfdAutotuneCache::instance().lookup(wk_sl, wknob_sl) && wknob_sl != 0) continue;
                }
                void* orig_dst_p = lu.mm_dst_ptr ? lu.mm_dst_ptr : ln->data;
                const uintptr_t d_ptr = reinterpret_cast<uintptr_t>(orig_dst_p);
                const uint64_t d_nb1  = lu.mm_dst_ptr ? lu.mm_dst_nb1 : ln->nb[1];
                if (!dbg_sl_n && d_ptr >= x_base && d_ptr < x_base + row_b) {
                    dbg_sl_n = n_l;
                    dbg_sl_nb1 = static_cast<uint32_t>(d_nb1);
                }
                if (d_nb1 == row_b && d_ptr == x_base && n_l > nr && n_sl == 0 &&
                    !(is_f37 && conv_pf_infos[cu.conv_pf_idx].inplace_s1_dst) &&
                    ((nr & n_align_mask) == 0u) && d_ptr + static_cast<uint64_t>(n_l) * 4u <= x_base + row_b) {
                    slices[n_sl++] = {static_cast<size_t>(pj), 0u, n_l, true, orig_dst_p, d_nb1};
                    sum_n = nr;
                    break;
                }
                if (d_nb1 != row_b || d_ptr < x_base || d_ptr + static_cast<uint64_t>(n_l) * 4u > x_base + nr_b) continue;
                if (((d_ptr - x_base) & 15u) != 0u) continue;
                const uint32_t c_off = static_cast<uint32_t>((d_ptr - x_base) >> 2);
                if (n_sl >= 8) { sum_n = 0u; break; }
                bool dup = false;
                for (int si = 0; si < n_sl; ++si) {
                    if (c_off < slices[si].c_off + slices[si].n && slices[si].c_off < c_off + n_l) dup = true;
                }
                if (dup) continue;
                slices[n_sl++] = {static_cast<size_t>(pj), c_off, n_l, false, nullptr, 0u};
                sum_n += n_l;
                if (sum_n == nr) break;
            }
            if (sum_n != nr || n_sl == 0) {
                if (is_conv_ext) {
                    if (conv_f55_dbg && n_sl == 0 && !dbg_sl_n) {
                        for (int pj = static_cast<int>(ui) - 1; pj >= 0 && static_cast<int>(ui) - pj <= 64; --pj) {
                            const OpUnit& lu = op_units[pj];
                            if (lu.mega_dead) continue;
                            ggml_tensor* ln = cgraph->nodes[lu.node_idx];
                            if (!ln) continue;
                            const uintptr_t dp = reinterpret_cast<uintptr_t>(lu.mm_dst_ptr ? lu.mm_dst_ptr : ln->data);
                            if (dp >= x_base && dp < x_base + row_b) {
                                f55_log(ctag, "miss_cand", static_cast<uint32_t>(ln->op),
                                        lu.fuse_kind, ln->src[0] ? static_cast<uint32_t>(ln->src[0]->type) : 99u,
                                        static_cast<uint32_t>(ln->ne[0]), static_cast<uint32_t>(ln->ne[1]),
                                        static_cast<int>(ui) - pj);
                                break;
                            }
                        }
                    }
                    f55_log(ctag, "skip_slices", nr, nt, ns, dbg_sl_n, sum_n, (int)dbg_sl_nb1);
                }
                continue;
            }
            // Verify zero conflict with cout, coef, or leaf inputs in [min_ui, ui).
            // If an independent GET_ROWS (op=39) aliases cout (llama.cpp scratch reuse before conv), hoist it before the first slice!
            size_t min_sl_ui = ui;
            for (int si = 0; si < n_sl; ++si) if (slices[si].ui < min_sl_ui) min_sl_ui = slices[si].ui;
            bool safe_15i = true;
            std::vector<size_t> hoist_mids;
            std::vector<std::pair<size_t, size_t>> redir_gr_cpy;
            for (int si = 0; si < n_sl && safe_15i; ++si) {
                const ggml_tensor* ln = cgraph->nodes[op_units[slices[si].ui].node_idx];
                if (ranges_overlap(r_cout, tensor_range(ln->src[0])) || ranges_overlap(r_cout, tensor_range(ln->src[1]))) safe_15i = false;
                if (is_conv_ext && (ln->flags & GGML_TENSOR_FLAG_OUTPUT)) safe_15i = false;
                if (is_conv_ext && st_out_cu && (ranges_overlap(r_stout, tensor_range(ln->src[0])) || ranges_overlap(r_stout, tensor_range(ln->src[1])))) safe_15i = false;
            }
            for (size_t mid = min_sl_ui + 1u; mid < ui && safe_15i; ++mid) {
                bool is_sl = false;
                for (int k_ = 0; k_ < n_sl; ++k_) if (slices[k_].ui == mid) is_sl = true;
                if (is_sl || op_units[mid].mega_dead) continue;
                bool is_redir_cpy = false;
                for (const auto& rc_p : redir_gr_cpy) if (rc_p.second == mid) is_redir_cpy = true;
                if (is_redir_cpy) continue;
                const bool wc  = unit_ov_wc(op_units[mid], r_cout);
                const bool rc  = unit_ov_rc(op_units[mid], r_cout);
                const bool wcf = unit_ov_wc(op_units[mid], r_coef);
                if (wcf) { safe_15i = false; break; }
                if (is_conv_ext && (unit_ov_wc(op_units[mid], r_stin) || (st_out_cu && (unit_ov_wc(op_units[mid], r_stout) || unit_ov_rc(op_units[mid], r_stout))))) {
                    safe_15i = false; break;
                }
                if (wc || rc) {
                    ggml_tensor* mn = cgraph->nodes[op_units[mid].node_idx];
                    bool can_hoist = (mn && mn->op == GGML_OP_GET_ROWS && op_units[mid].fuse_kind == 0 &&
                                      !op_units[mid].gr_redir_dst && !op_units[mid].gr_redir_src);
                    if (can_hoist) {
                        for (size_t pm = min_sl_ui; pm < mid && can_hoist; ++pm) {
                            if (op_units[pm].mega_dead) continue;
                            for (uint32_t ri_ = 0u; ri_ < op_units[mid].read_cnt && can_hoist; ++ri_) {
                                if (unit_ov_wc(op_units[pm], unit_reads[op_units[mid].read_off + ri_])) can_hoist = false;
                            }
                            for (uint32_t wi_ = 0u; wi_ < op_units[mid].write_cnt && can_hoist; ++wi_) {
                                const MemRange& wr = unit_writes[op_units[mid].write_off + wi_];
                                if (unit_ov_wc(op_units[pm], wr) || unit_ov_rc(op_units[pm], wr)) can_hoist = false;
                            }
                        }
                    }
                    if (can_hoist) {
                        hoist_mids.push_back(mid);
                    } else if (mn && mn->op == GGML_OP_GET_ROWS && op_units[mid].fuse_kind == 0 &&
                               !rc && !op_units[mid].gr_redir_dst && !op_units[mid].gr_redir_src &&
                               ggml_nbytes(mn) <= (4ULL << 20)) {
                        // Try redirecting GET_ROWS -> CPY pair off cout via tiny scratch gr_tmp!
                        const MemRange r_mn = tensor_range(mn);
                        size_t cp_ui = ui;
                        bool redir_ok = (mn->src[0] && !ranges_overlap(r_cout, tensor_range(mn->src[0]))) &&
                                        (!mn->src[1] || !ranges_overlap(r_cout, tensor_range(mn->src[1])));
                        for (size_t k_ = mid + 1u; k_ < ui && redir_ok; ++k_) {
                            const OpUnit& uk = op_units[k_];
                            if (uk.mega_dead) continue;
                            if (unit_ov_rc(uk, r_mn)) {
                                ggml_tensor* kn = cgraph->nodes[uk.node_idx];
                                if (cp_ui == ui && kn && kn->op == GGML_OP_CPY && uk.fuse_kind == 0 &&
                                    !uk.gr_redir_dst && !uk.gr_redir_src &&
                                    kn->src[0] && kn->src[0]->data == mn->data &&
                                    ggml_nbytes(kn) == ggml_nbytes(mn) &&
                                    !ranges_overlap(r_cout, tensor_range(kn))) {
                                    cp_ui = k_;
                                } else {
                                    redir_ok = false;
                                }
                            } else if (cp_ui == ui && unit_ov_wc(uk, r_mn)) {
                                redir_ok = false;
                            }
                        }
                        if (redir_ok && cp_ui < ui) {
                            for (const auto& sp : gr_tmp_spans) {
                                if (mid <= sp.second && sp.first <= cp_ui) { redir_ok = false; break; }
                            }
                            for (const auto& sp : redir_gr_cpy) {
                                if (mid <= sp.second && sp.first <= cp_ui) { redir_ok = false; break; }
                            }
                        } else {
                            redir_ok = false;
                        }
                        if (redir_ok) {
                            redir_gr_cpy.push_back({mid, cp_ui});
                        } else {
                            safe_15i = false;
                        }
                    } else {
                        safe_15i = false;
                    }
                }
            }
            if (!safe_15i) {
                if (is_conv_ext) f55_log(ctag, "skip_unsafe", nr, nt, ns, static_cast<uint32_t>(n_sl), sum_n);
                continue;
            }
            if (!redir_gr_cpy.empty()) {
                size_t max_gr_b = 0;
                for (const auto& rp : redir_gr_cpy) {
                    max_gr_b = std::max(max_gr_b, ggml_nbytes(cgraph->nodes[op_units[rp.first].node_idx]));
                }
                void* gr_p = ctx->registry->ensure_gr_tmp(max_gr_b);
                if (!gr_p) continue;
                const MemRange r_gr_tmp{reinterpret_cast<uintptr_t>(gr_p),
                                        reinterpret_cast<uintptr_t>(gr_p) + max_gr_b};
                for (const auto& rp : redir_gr_cpy) {
                    OpUnit& u_gr = op_units[rp.first];
                    OpUnit& u_cp = op_units[rp.second];
                    const MemRange r_mn = tensor_range(cgraph->nodes[u_gr.node_idx]);
                    u_gr.gr_redir_dst = gr_p;
                    u_cp.gr_redir_src = gr_p;
                    const uint32_t new_wo_gr = static_cast<uint32_t>(unit_writes.size());
                    unit_writes.push_back(r_gr_tmp);
                    u_gr.write_off = new_wo_gr; u_gr.write_cnt = 1u;
                    u_gr.w_min = r_gr_tmp.lo; u_gr.w_max = r_gr_tmp.hi;
                    const uint32_t new_ro_cp = static_cast<uint32_t>(unit_reads.size());
                    u_cp.r_min = UINTPTR_MAX; u_cp.r_max = 0;
                    for (uint32_t ri_ = 0u; ri_ < u_cp.read_cnt; ++ri_) {
                        const MemRange rr = unit_reads[u_cp.read_off + ri_];
                        if (rr.lo == r_mn.lo && rr.hi == r_mn.hi) continue;
                        unit_reads.push_back(rr);
                        u_cp.r_min = std::min(u_cp.r_min, rr.lo);
                        u_cp.r_max = std::max(u_cp.r_max, rr.hi);
                    }
                    unit_reads.push_back(r_gr_tmp);
                    u_cp.r_min = std::min(u_cp.r_min, r_gr_tmp.lo);
                    u_cp.r_max = std::max(u_cp.r_max, r_gr_tmp.hi);
                    u_cp.read_off = new_ro_cp;
                    u_cp.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro_cp;
                    gr_tmp_spans.push_back(rp);
                }
            }
            const uint32_t n_tiles_t = (nt + 127u) >> 7;
            const size_t raw_bytes = static_cast<size_t>(n_tiles_t) * 6u * static_cast<size_t>(nr) * 4u;
            void* raw_p = ctx->registry->ensure_conv_raw(raw_bytes);
            if (!raw_p) continue;
            const MemRange r_raw{reinterpret_cast<uintptr_t>(raw_p),
                                 reinterpret_cast<uintptr_t>(raw_p) + raw_bytes};
            for (int si = 0; si < n_sl; ++si) {
                OpUnit& lu = op_units[slices[si].ui];
                lu.mm_dst_ptr      = static_cast<uint8_t*>(cout->data) + static_cast<uint64_t>(slices[si].c_off) * 4u;
                lu.mm_dst_nb1      = cout->nb[1];
                lu.mm_conv_coef    = coef;
                lu.mm_conv_raw     = raw_p;
                lu.mm_conv_raw_nb1 = nr_b;
                lu.mm_conv_c_off   = slices[si].c_off;
                if (slices[si].split_proj) {
                    lu.mm_conv_nr       = nr;
                    lu.mm_conv_orig_dst = slices[si].orig_dst;
                    lu.mm_conv_orig_nb1 = slices[si].orig_nb1;
                    const MemRange r_orig = tensor_range(cgraph->nodes[lu.node_idx]);
                    const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                    unit_writes.push_back(r_cout);
                    unit_writes.push_back(r_orig);
                    lu.write_off = new_wo; lu.write_cnt = 2u;
                    lu.w_min = std::min(r_cout.lo, r_orig.lo);
                    lu.w_max = std::max(r_cout.hi, r_orig.hi);
                } else {
                    lu.mm_conv_nr       = 0u;
                    lu.mm_conv_orig_dst = nullptr;
                    lu.mm_conv_orig_nb1 = 0u;
                    const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                    unit_writes.push_back(r_cout);
                    lu.write_off = new_wo; lu.write_cnt = 1u;
                    lu.w_min = r_cout.lo; lu.w_max = r_cout.hi;
                }
                if (r_raw.lo < r_raw.hi) {
                    unit_writes.push_back(r_raw);
                    lu.write_cnt += 1u;
                    lu.w_min = std::min(lu.w_min, r_raw.lo);
                    lu.w_max = std::max(lu.w_max, r_raw.hi);
                }
            }
            if (is_conv_ext) {
                cu.mc_state_in  = st_in_cu;
                cu.mc_state_out = st_out_cu;
                cu.mc_so_nb1    = 12u;
                if (st_out_cu && ranges_overlap(r_stin, r_stout)) cu.uses_scratch = true;
                f55_log(ctag, "FIRED", nr, nt, ns, static_cast<uint32_t>(n_sl), sum_n,
                        (is_f37 && conv_pf_infos[cu.conv_pf_idx].mid_gr) ? 1 : 0);
            }
            if (r_raw.lo < r_raw.hi) {
                const uint32_t new_ro_cu = static_cast<uint32_t>(unit_reads.size());
                for (uint32_t ri_ = 0u; ri_ < cu.read_cnt; ++ri_) {
                    const MemRange rr = unit_reads[cu.read_off + ri_];
                    unit_reads.push_back(rr);
                }
                unit_reads.push_back(r_raw);
                cu.read_off = new_ro_cu;
                cu.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro_cu;
                cu.r_min = std::min(cu.r_min, r_raw.lo);
                cu.r_max = std::max(cu.r_max, r_raw.hi);
            }
            cu.fuse_kind   = 61;
            cu.mc_bounce_ptr = raw_p;
            // Physically move hoisted GET_ROWS units ahead of min_sl_ui (preserves exact order among hoisted ops).
            if (!hoist_mids.empty()) {
                std::vector<OpUnit> moved;
                moved.reserve(hoist_mids.size());
                for (size_t hm : hoist_mids) moved.push_back(op_units[hm]);
                for (size_t k_ = hoist_mids.size(); k_-- > 0;) {
                    op_units.erase(op_units.begin() + static_cast<ptrdiff_t>(hoist_mids[k_]));
                }
                op_units.insert(op_units.begin() + static_cast<ptrdiff_t>(min_sl_ui), moved.begin(), moved.end());
                auto remap_idx = [&](size_t idx) -> size_t {
                    if (idx < min_sl_ui) return idx;
                    size_t shift = 0u;
                    for (size_t i_ = 0u; i_ < hoist_mids.size(); ++i_) {
                        if (idx == hoist_mids[i_]) return min_sl_ui + i_;
                        if (idx < hoist_mids[i_]) ++shift;
                    }
                    return idx + shift;
                };
                for (auto& sp : gr_tmp_spans) {
                    const size_t a_ = remap_idx(sp.first);
                    const size_t b_ = remap_idx(sp.second);
                    sp.first = std::min(a_, b_);
                    sp.second = std::max(a_, b_);
                }
            }
        }
    }

    // Phase 1.6B (Wave-12 #24 + Wave-14A + Cycle 2.5 MoE): Universal Producer-to-Packed-B Zero-Copy Planner (for prefill nt >= 24!)
    if (!no_fuse && is_prefill_graph) {
        const bool no_hc_f16_elide = kfd_config().no_hc_f16_elide;
        static thread_local std::vector<int> unit_idx_by_node;
        static thread_local std::vector<int> unit_idx_by_hc17_end;
        unit_idx_by_node.assign(static_cast<size_t>(n_nodes_g), -1);
        unit_idx_by_hc17_end.assign(static_cast<size_t>(n_nodes_g), -1);
        for (size_t ui_ = 0; ui_ < op_units.size(); ++ui_) {
            const auto& uu_ = op_units[ui_];
            if (!uu_.mega_dead && uu_.node_idx >= 0 && uu_.node_idx < n_nodes_g) {
                unit_idx_by_node[uu_.node_idx] = static_cast<int>(ui_);
            }
            if (!uu_.mega_dead && uu_.fuse_kind == 17 && uu_.fuse_end_idx >= 0 && uu_.fuse_end_idx < n_nodes_g) {
                unit_idx_by_hc17_end[uu_.fuse_end_idx] = static_cast<int>(ui_);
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
                       u.fuse_out->ne[3] == 1 && ggml_is_contiguous(u.fuse_out) &&
                       ((u.fuse_out->ne[0] * u.fuse_out->ne[1]) & 63) == 0) {
                prod_t = u.fuse_out; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0] * prod_t->ne[1]; exp_ne1 = prod_t->ne[2];
            } else if (u.fuse_kind == 2 && u.fuse_out && u.extra_srcs[0] &&
                       un->src[0] && un->src[0]->type == GGML_TYPE_F32 &&
                       u.extra_srcs[0]->type == GGML_TYPE_F32 &&
                       u.fuse_out->ne[1] >= 24 && u.fuse_out->ne[2] == 1 && u.fuse_out->ne[3] == 1 &&
                       (u.fuse_out->ne[0] & 3) == 0 &&
                       ggml_is_contiguous(un->src[0]) && ggml_is_contiguous(u.extra_srcs[0]) &&
                       ggml_is_contiguous(u.fuse_out) &&
                       aligned16(un->src[0]->data) && aligned16(u.extra_srcs[0]->data) &&
                       aligned16(u.fuse_out->data)) {
                prod_t = u.fuse_out; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0]; exp_ne1 = prod_t->ne[1]; req_exact_nb1 = true;
            } else if (u.fuse_kind == 0 && un->op == GGML_OP_DSV4_HC_PRE &&
                       un->src[0] && un->src[1] && un->src[0]->type == GGML_TYPE_F32 &&
                       un->ne[1] >= 24 && un->ne[2] == 1 && un->ne[3] == 1 &&
                       (un->ne[0] & 63) == 0 &&
                       un->src[0]->nb[0] == 4u && un->nb[0] == 4u &&
                       aligned16(un->src[0]->data) && aligned16(un->data) &&
                       ((un->src[0]->nb[1] | un->src[0]->nb[2] | un->nb[1]) & 15u) == 0 &&
                       (op_i32(un, 1) == 0 || (un->src[1]->nb[0] == 4u && aligned16(un->src[1]->data) &&
                                               ((un->src[1]->nb[1] | un->src[1]->nb[2]) & 15u) == 0)) &&
                       ggml_is_contiguous(un)) {
                prod_t = un; allow_bf16 = true; allow_f16 = true;
                exp_ne0 = prod_t->ne[0]; exp_ne1 = prod_t->ne[1]; req_exact_nb1 = true;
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
                        const bool moe_glu_ok = (uj.fuse_kind == FK_MOE_GLU && uj.moe_use_wmma && !uj.moe_fused_q8);
                        if (moe_glu_ok && cj->src[1] && cj->src[2] && uj.sw_ag) {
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
                    } else if (!no_hc_f16_elide && allow_f16 &&
                               (u.fuse_kind == 22 || u.fuse_kind == 23) &&
                               unit_idx_by_hc17_end[j] >= 0 && f16_b != nullptr &&
                               f16_b->data == prod_t->data &&
                               f16_b->ne[0] == exp_ne0 && f16_b->ne[1] == exp_ne1) {
                        const OpUnit& uj17 = op_units[unit_idx_by_hc17_end[j]];
                        const ggml_tensor* mm17 = cgraph->nodes[uj17.node_idx];
                        const ggml_tensor* x17  = uj17.extra_srcs[0];
                        if (mm17 && mm17->src[0] &&
                            (mm17->src[0]->type == GGML_TYPE_Q8_0 || mm17->src[0]->type == GGML_TYPE_BF16 ||
                             mm17->src[0]->type == GGML_TYPE_Q6_K) &&
                            x17 && x17->type == GGML_TYPE_F32 && x17->data == prod_t->data &&
                            x17->ne[0] == prod_t->ne[0] && x17->ne[1] == 4 && x17->ne[2] == exp_ne1 &&
                            x17->nb[1] == prod_t->nb[1] && x17->nb[2] == prod_t->nb[2] &&
                            exp_ne1 >= 24 && (static_cast<uint32_t>(exp_ne0) & 63u) == 0u &&
                            !ranges_overlap(tensor_range(mm17->src[0]), pr) &&
                            (!mm17->src[1] || !ranges_overlap(tensor_range(mm17->src[1]), pr))) {
                            ++f16_cnt;
                        } else {
                            has_non_pack_reader = true;
                        }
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
            if (ug.mega_dead || ug.fuse_kind != FK_MOE_GLU || !ug.moe_use_wmma || !ug.fuse_out || ug.moe_fused_q8) continue;
            const ggml_tensor* glu_out = ug.fuse_out;
            const ggml_tensor* gnode = cgraph->nodes[ug.node_idx];
            const ggml_tensor* g_ids = gnode ? gnode->src[2] : nullptr;
            if (!g_ids || !ug.sw_ag) continue;
            const uint32_t g_nt = static_cast<uint32_t>(g_ids->ne[1]);
            const uint32_t g_ne = static_cast<uint32_t>(ug.sw_ag->ne[2]);
            const uint32_t g_n  = static_cast<uint32_t>(glu_out->ne[0]);
            if (g_nt < 8u || glu_out->type != GGML_TYPE_F32 || glu_out->nb[0] != 4u ||
                (g_n & 31u) != 0u || !aligned16(glu_out->data) ||
                (glu_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                glu_out->view_src != nullptr || st.get_use_cnt(glu_out) != 1u) continue;
            const MemRange gr = tensor_range(glu_out);
            for (size_t uj_i = ui + 1u; uj_i < op_units.size(); ++uj_i) {
                OpUnit& ud = op_units[uj_i];
                if (ud.mega_dead) continue;
                const ggml_tensor* dnode = cgraph->nodes[ud.node_idx];
                if (!dnode) continue;
                const bool is_dn45 = (ud.fuse_kind == FK_MOE_DOWN && ud.moe_use_wmma && ud.fuse_out != nullptr);
                if (is_dn45 && dnode->src[1] == glu_out &&
                    dnode->src[2] == g_ids && dnode->src[0] &&
                    static_cast<uint32_t>(dnode->src[0]->ne[0]) == g_n &&
                    static_cast<uint32_t>(dnode->src[0]->ne[2]) == g_ne) {
                    const ggml_tensor* d_as = dnode->src[0];
                    const ggml_tensor* d_probs = ud.extra_srcs[0];
                    const ggml_tensor* d_out = ud.fuse_out;
                    if (!d_probs || !d_out) break;
                    const ggml_type gu_t = ug.sw_ag->type;
                    const ggml_type dn_t = d_as->type;
                    const bool glu_wmma_ded_b = moe_has_ded_glu_m1_wmma(gu_t) ||
                        (gu_t == GGML_TYPE_IQ4_XS && kfd_iq4_glu_wmma());
                    const bool dn_wmma_ded_b = moe_has_ded_dn_m1_wmma(dn_t);
                    const bool can_bn128_gu = glu_wmma_ded_b &&
                        (gu_t == GGML_TYPE_Q4_K || gu_t == GGML_TYPE_Q5_K ||
                         gu_t == GGML_TYPE_Q6_K || gu_t == GGML_TYPE_IQ4_XS ||
                         gu_t == GGML_TYPE_Q8_0 || gu_t == GGML_TYPE_MXFP4 ||
                         gu_t == GGML_TYPE_Q5_1);
                    const bool can_bn128_dn = dn_wmma_ded_b &&
                        (dn_t == GGML_TYPE_Q4_K || dn_t == GGML_TYPE_Q5_K ||
                         dn_t == GGML_TYPE_Q6_K || dn_t == GGML_TYPE_IQ4_XS ||
                         dn_t == GGML_TYPE_Q8_0 || dn_t == GGML_TYPE_MXFP4 ||
                         dn_t == GGML_TYPE_Q5_1);
                    if (can_bn128_gu != can_bn128_dn) break;
                    const bool has_splitgu64_b =
                        gu_t == GGML_TYPE_Q8_0 || gu_t == GGML_TYPE_Q4_K ||
                        gu_t == GGML_TYPE_Q5_K || gu_t == GGML_TYPE_Q6_K ||
                        gu_t == GGML_TYPE_IQ4_XS;
                    const bool d_is_mxfp4_rw_b = !kfd_config().no_moe_regw && dn_wmma_ded_b &&
                        dn_t == GGML_TYPE_MXFP4 && ((g_n & 63u) == 0u) && (g_n >= 64u) &&
                        (static_cast<uint64_t>(d_as->nb[1]) * static_cast<uint64_t>(d_as->ne[1]) <= 0xffffffffULL) &&
                        ((static_cast<uint64_t>(d_as->nb[1]) * 4ULL) * ((static_cast<uint64_t>(d_as->ne[1]) + 3ULL) >> 2) <= 0xffffffffULL);
                    const bool prod_may_panel64 = !kfd_config().no_moe_panel64 && kfd_config().moe_splitgu &&
                        glu_wmma_ded_b && ((g_n & 63u) == 0u) && gu_t != GGML_TYPE_MXFP4 &&
                        (has_splitgu64_b || can_bn128_gu);
                    const bool cons_can_panel64 = !d_is_mxfp4_rw_b && dn_wmma_ded_b && ((g_n & 63u) == 0u);
                    if (prod_may_panel64 && !cons_can_panel64) break;
                    const MemRange dor = tensor_range(d_out);
                    if (ranges_overlap(gr, dor) || ranges_overlap(gr, tensor_range(d_as)) ||
                        ranges_overlap(gr, tensor_range(g_ids)) || ranges_overlap(gr, tensor_range(d_probs)) ||
                        (ranges_overlap(tensor_range(d_probs), dor) && !ggml_is_contiguous(d_probs)) ||
                        ranges_overlap(tensor_range(g_ids), dor)) break;
                    ug.moe_f16_bridge = true;
                    ud.moe_f16_bridge = true;
                    break;
                }
                if (ud.uses_moe_buf || ud.fuse_kind == FK_MOE_GLU || ud.fuse_kind == FK_MOE_DOWN ||
                    dnode->op == GGML_OP_MUL_MAT_ID) break;
                if (ud.w_min < gr.hi && gr.lo < ud.w_max) break;
                if (ud.r_min < gr.hi && gr.lo < ud.r_max) break;
            }
        }
        // Sorted-Order Direct F16 Bridge for Non-Gated MoE: MUL_MAT_ID(up) -> act (ReLU²/SiLU/GELU/ReLU) -> FK_MOE_DOWN(WMMA)
        // Fuses activation into up_proj epilogue (flags & 64u + act_op), elides standalone activation kernel, and passes sorted F16 to down_proj!
        const bool no_moe_up_fuse = kfd_config().no_moe_up_fuse;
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
                    op_i32(unode, 0) == GGML_PREC_F32 ||
                    u_b->type != GGML_TYPE_F32 || u_b->nb[0] != 4u ||
                    unode->type != GGML_TYPE_F32 || unode->nb[0] != 4u ||
                    (unode->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    unode->view_src != nullptr || st.get_use_cnt(unode) != 1u) continue;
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
                        anode->op == GGML_OP_MUL_MAT_ID) break;
                    if (ua.w_min < ur.hi && ur.lo < ua.w_max) break;
                    if (ua.r_min < ur.hi && ur.lo < ua.r_max) break;
                }
                if (ui_a >= op_units.size() || !act_out || act_op == 0u) continue;
                if (act_out->type != GGML_TYPE_F32 || act_out->nb[0] != 4u ||
                    !ggml_is_contiguous(act_out) || !aligned16(act_out->data) ||
                    (act_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    act_out->view_src != nullptr || st.get_use_cnt(act_out) != 1u ||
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
                        const bool d_probs_alias = ranges_overlap(tensor_range(d_probs), dor);
                        if (ranges_overlap(ar, dor) || ranges_overlap(ar, tensor_range(d_as)) ||
                            ranges_overlap(ar, tensor_range(d_probs)) ||
                            (d_probs_alias && !ggml_is_contiguous(d_probs)) ||
                            ranges_overlap(tensor_range(u_ids), dor)) break;
                        // Fuse: up_proj writes act_op(up) as sorted F16 into act_out; elide ua; down_proj reads sorted F16!
                        const bool env_no_moe_grp4 = kfd_config().no_moe_grp4;
                        auto can_grp4_as_ok = [](const ggml_tensor* t, uint32_t k_t, uint32_t n_t) -> bool {
                            const uint32_t n_sl_t = static_cast<uint32_t>(t->ne[2]);
                            if (k_t < 64u || (k_t & 63u) != 0u || n_t < 256u || (n_t & 31u) != 0u || n_sl_t <= 1u) return false;
                            const size_t rb = ggml_row_size(t->type, k_t);
                            if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] != rb) return false;
                            const size_t slice_bytes = static_cast<size_t>(n_t) * rb;
                            if (t->nb[2] != slice_bytes) return false;
                            return (reinterpret_cast<uintptr_t>(t->data) & 15u) == 0u && (slice_bytes & 15u) == 0u;
                        };
                        bool can_grp4 = !env_no_moe_grp4 && !kfd_config().no_moe_regw && KfdRegistry::mxfp4_cm64_enabled() &&
                            u_as->type == GGML_TYPE_MXFP4 && d_as->type == GGML_TYPE_MXFP4 &&
                            ((u_k & 63u) == 0u) && ((u_n & 63u) == 0u) && u_ne >= 64u &&
                            u_n >= 256u && d_as->ne[1] >= 256 && (d_as->ne[1] & 31) == 0 &&
                            (static_cast<uint64_t>(u_as->nb[1]) * u_n <= 0xffffffffULL) &&
                            (static_cast<uint64_t>(d_as->nb[1]) * static_cast<uint64_t>(d_as->ne[1]) <= 0xffffffffULL) &&
                            ((static_cast<uint64_t>(d_as->nb[1]) * 4ULL) * ((static_cast<uint64_t>(d_as->ne[1]) + 3ULL) >> 2) <= 0xffffffffULL) &&
                            (((reinterpret_cast<uintptr_t>(u_b->data) | u_b->nb[1] | u_b->nb[2]) & 15u) == 0u) &&
                            !ranges_overlap(dor, tensor_range(u_b)) &&
                            !ranges_overlap(dor, tensor_range(u_as)) &&
                            can_grp4_as_ok(u_as, u_k, u_n) &&
                            can_grp4_as_ok(d_as, u_n, static_cast<uint32_t>(d_as->ne[1]));
                        if (can_grp4) {
                            const MemRange r_uas = tensor_range(u_as);
                            const MemRange r_ub  = tensor_range(u_b);
                            const MemRange r_uid = tensor_range(u_ids);
                            for (size_t m_ = ui + 1u; m_ < jd && can_grp4; ++m_) {
                                if (m_ == ui_a || op_units[m_].mega_dead) continue;
                                const OpUnit& um = op_units[m_];
                                if (um.write_cnt != 0u && ((um.w_min < r_uas.hi && r_uas.lo < um.w_max) ||
                                                           (um.w_min < r_ub.hi  && r_ub.lo  < um.w_max) ||
                                                           (um.w_min < r_uid.hi && r_uid.lo < um.w_max))) {
                                    can_grp4 = false;
                                }
                            }
                        }
                        if (can_grp4) {
                            ud.moe_grp4       = true;
                            ud.moe_up_node    = unode;
                            ud.moe_grp_act_op = act_op;
                            ud.moe_up_out     = act_out;
                            ud.moe_f16_bridge = true;
                            uu.mega_dead      = true;
                            op_units[ui_a].mega_dead = true;
                            any_act_elided    = true;
                            const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                            for (uint32_t r_ = 0u; r_ < ud.read_cnt; ++r_) unit_reads.push_back(unit_reads[ud.read_off + r_]);
                            auto pr_u = [&](const ggml_tensor* t) {
                                const MemRange mr = tensor_range(t);
                                if (mr.lo < mr.hi) {
                                    unit_reads.push_back(mr);
                                    ud.r_min = std::min(ud.r_min, mr.lo);
                                    ud.r_max = std::max(ud.r_max, mr.hi);
                                }
                            };
                            pr_u(u_as); pr_u(u_b); pr_u(u_ids);
                            ud.read_off = new_ro;
                            ud.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                            break;
                        }
                        if (d_probs_alias) break;
                        const bool can_bn128_up = moe_has_ded_dn_m1_wmma(u_as->type) &&
                            (u_as->type == GGML_TYPE_MXFP4 || (u_as->type == GGML_TYPE_Q4_K && ((u_k & 255u) == 0u))) &&
                            ((u_k & 63u) == 0u) && (u_k >= 64u) &&
                            (static_cast<uint64_t>(u_as->nb[1]) * u_n <= 0xffffffffULL) &&
                            ((static_cast<uint64_t>(u_as->nb[1]) * 4ULL) * ((static_cast<uint64_t>(u_n) + 3ULL) >> 2) <= 0xffffffffULL);
                        const bool can_bn128_dn = moe_has_ded_dn_m1_wmma(d_as->type) &&
                            (d_as->type == GGML_TYPE_Q4_K || d_as->type == GGML_TYPE_Q5_K ||
                             d_as->type == GGML_TYPE_Q6_K || d_as->type == GGML_TYPE_IQ4_XS ||
                             d_as->type == GGML_TYPE_Q8_0 || d_as->type == GGML_TYPE_MXFP4 ||
                             d_as->type == GGML_TYPE_Q5_1);
                        if (can_bn128_up && !can_bn128_dn) break;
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
                        dnode->op == GGML_OP_MUL_MAT_ID) break;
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

    // Persistent 16/40-block Q8_0 Fused MoE (gate+up+SwiGLU+Q8_1+down+wsum in 1 launch!) for M=1..16 decode (K=2048, n_ff=512, ns=8).
    // Runs outside is_prefill_graph and accepts moe_use_wmma=true (m=9..16) as long as !moe_f16_bridge so k_moe_fused_q8_m16 fires!
    const bool no_moe_fused_q8 = kfd_config().no_moe_fused_q8;
    const bool use_mfq8_m = !kfd_config().no_mfq8_m;
    const bool mfq8_dbg_match = kfd_config().mfq8_dbg;
    static std::atomic<int> mfq8_dbg_prints{0};
    if (!no_fuse && !is_prefill_graph && !no_moe_fused_q8) {
        bool any_mfq8 = false;
        auto mfq8_log = [&](const char* reason, size_t ui_, size_t uj_, const OpUnit& ug_,
                            const ggml_tensor* gn_, const ggml_tensor* dn_) {
            if (__builtin_expect(!mfq8_dbg_match || mfq8_dbg_prints >= 32, 1)) return;
            ++mfq8_dbg_prints;
            const ggml_tensor* ag_ = ug_.sw_ag;
            const ggml_tensor* au_ = ug_.sw_au;
            const ggml_tensor* go_ = ug_.fuse_out;
            const ggml_tensor* gi_ = gn_ ? gn_->src[2] : nullptr;
            const ggml_tensor* gb_ = gn_ ? gn_->src[1] : nullptr;
            const ggml_tensor* da_ = dn_ ? dn_->src[0] : nullptr;
            std::fprintf(stderr,
                "[mfq8-miss] r=%s ui=%zu(n=%d) uj=%zu(n=%d,op=%s) wmma=%d "
                "ag=(t=%d,%lld,%lld,nb=%zu,%zu) au=(t=%d,nb=%zu,%zu) "
                "bg=%d bu=%d gop=%u glu=(t=%d,%lld,nb0=%zu,fl=%d,vs=%d,uc=%u) "
                "ids=(%lld,%lld,nb0=%zu) b=(t=%d,%lld,%lld,%lld,nb0=%zu) "
                "da=(t=%d,%lld,%lld,%lld,nb=%zu,%zu)\n",
                reason, ui_, ug_.node_idx, uj_, dn_ ? -1 : -2, dn_ ? ggml_op_name(dn_->op) : "none",
                ug_.moe_use_wmma ? 1 : 0,
                ag_ ? (int)ag_->type : -1, ag_ ? (long long)ag_->ne[0] : -1, ag_ ? (long long)ag_->ne[2] : -1,
                ag_ ? ag_->nb[1] : 0, ag_ ? ag_->nb[2] : 0,
                au_ ? (int)au_->type : -1, au_ ? au_->nb[1] : 0, au_ ? au_->nb[2] : 0,
                ug_.moe_bg ? 1 : 0, ug_.moe_bu ? 1 : 0, ug_.moe_glu_op,
                go_ ? (int)go_->type : -1, go_ ? (long long)go_->ne[0] : -1, go_ ? go_->nb[0] : 0,
                go_ ? (int)go_->flags : 0, (go_ && go_->view_src) ? 1 : 0, go_ ? st.get_use_cnt(go_) : 0u,
                gi_ ? (long long)gi_->ne[0] : -1, gi_ ? (long long)gi_->ne[1] : -1, gi_ ? gi_->nb[0] : 0,
                gb_ ? (int)gb_->type : -1, gb_ ? (long long)gb_->ne[0] : -1, gb_ ? (long long)gb_->ne[1] : -1,
                gb_ ? (long long)gb_->ne[2] : -1, gb_ ? gb_->nb[0] : 0,
                da_ ? (int)da_->type : -1, da_ ? (long long)da_->ne[0] : -1, da_ ? (long long)da_->ne[1] : -1,
                da_ ? (long long)da_->ne[2] : -1, da_ ? da_->nb[1] : 0, da_ ? da_->nb[2] : 0);
        };
        for (size_t ui = 0; ui < op_units.size(); ++ui) {
            OpUnit& ug = op_units[ui];
            if (ug.mega_dead || ug.fuse_kind != FK_MOE_GLU || !ug.fuse_out || ug.moe_f16_bridge) continue;
            const ggml_tensor* glu_out = ug.fuse_out;
            const ggml_tensor* gnode = cgraph->nodes[ug.node_idx];
            const ggml_tensor* g_ids = gnode ? gnode->src[2] : nullptr;
            const ggml_tensor* g_b   = gnode ? gnode->src[1] : nullptr;
            if (!g_ids || !g_b || !ug.sw_ag || !ug.sw_au) { mfq8_log("ug_null", ui, ui, ug, gnode, nullptr); continue; }
            if (ug.sw_ag->type != GGML_TYPE_Q8_0 || ug.sw_au->type != GGML_TYPE_Q8_0) { mfq8_log("ug_type", ui, ui, ug, gnode, nullptr); continue; }
            if (ug.moe_bg || ug.moe_bu || ug.moe_glu_op != static_cast<uint32_t>(GGML_GLU_OP_SWIGLU)) { mfq8_log("ug_bias_op", ui, ui, ug, gnode, nullptr); continue; }
            if (ug.sw_ag->ne[0] != 2048 || glu_out->ne[0] != 512 ||
                g_ids->ne[0] != 8 ||
                !(g_ids->ne[1] == 1 || (use_mfq8_m && g_ids->ne[1] >= 9 && g_ids->ne[1] <= 16)) ||
                g_b->ne[0] != 2048 || g_b->ne[1] != 1 || g_b->ne[2] != g_ids->ne[1] ||
                ug.sw_ag->ne[2] < 2 || ug.sw_ag->ne[2] > 256 ||
                ug.sw_ag->nb[1] != 2176u || ug.sw_au->nb[1] != 2176u ||
                ug.sw_ag->nb[2] != 512u * 2176u || ug.sw_au->nb[2] != 512u * 2176u ||
                g_ids->nb[0] != 4u || g_b->type != GGML_TYPE_F32 || g_b->nb[0] != 4u ||
                glu_out->type != GGML_TYPE_F32 || glu_out->nb[0] != 4u ||
                (glu_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                glu_out->view_src != nullptr || st.get_use_cnt(glu_out) != 1u) {
                mfq8_log("ug_shape_uc", ui, ui, ug, gnode, nullptr);
                continue;
            }
            const MemRange gr = tensor_range(glu_out);
            for (size_t uj_i = ui + 1u; uj_i < op_units.size(); ++uj_i) {
                OpUnit& ud = op_units[uj_i];
                if (ud.mega_dead) continue;
                const ggml_tensor* dnode = cgraph->nodes[ud.node_idx];
                if (!dnode) continue;
                if (ud.fuse_kind == FK_MOE_DOWN && !ud.moe_f16_bridge && ud.fuse_out != nullptr &&
                    dnode->src[1] == glu_out && dnode->src[2] == g_ids &&
                    dnode->src[0] && !dnode->src[3] && !ud.moe_bd &&
                    dnode->src[0]->type == GGML_TYPE_Q8_0 &&
                    dnode->src[0]->ne[0] == 512 && dnode->src[0]->ne[1] == 2048 &&
                    dnode->src[0]->ne[2] == ug.sw_ag->ne[2] &&
                    dnode->src[0]->nb[1] == 544u && dnode->src[0]->nb[2] == 2048u * 544u &&
                    ud.extra_srcs[0] && ud.extra_srcs[0]->type == GGML_TYPE_F32 &&
                    ud.extra_srcs[0]->ne[1] == 8 && ud.extra_srcs[0]->ne[2] == g_ids->ne[1] &&
                    ud.extra_srcs[0]->nb[1] == 4u &&
                    ud.fuse_out->type == GGML_TYPE_F32 && ud.fuse_out->nb[0] == 4u &&
                    ud.fuse_out->ne[0] == 2048 && ud.fuse_out->ne[1] == g_ids->ne[1]) {
                    const ggml_tensor* d_as = dnode->src[0];
                    const ggml_tensor* d_probs = ud.extra_srcs[0];
                    ggml_tensor* d_out = ud.fuse_out;
                    const MemRange dor = tensor_range(d_out);
                    const bool no_mfq8_alias = kfd_config().no_mfq8_alias;
                    // On M=1, k_moe_fused_q8_m1 reads x_f32 (g_b), ids (g_ids), and probs (d_probs) into
                    // block-local LDS/VGPR at kernel entry before Barrier 1; dst is written only after Barrier 1.
                    // Weights (d_as, sw_ag, sw_au) must never alias d_out.
                    const bool allow_act_alias = !no_mfq8_alias && (g_ids->ne[1] == 1);
                    if ((!allow_act_alias &&
                         (ranges_overlap(dor, tensor_range(g_b)) ||
                          ranges_overlap(dor, tensor_range(g_ids)) ||
                          ranges_overlap(dor, tensor_range(d_probs)))) ||
                        ranges_overlap(dor, tensor_range(d_as)) ||
                        ranges_overlap(dor, tensor_range(ug.sw_ag)) ||
                        ranges_overlap(dor, tensor_range(ug.sw_au))) {
                        mfq8_log("ud_alias", ui, uj_i, ug, gnode, dnode);
                        break;
                    }
                    bool safe = true;
                    const MemRange r_das = tensor_range(d_as);
                    const MemRange r_dpr = tensor_range(d_probs);
                    for (size_t m_ = ui + 1u; m_ < uj_i; ++m_) {
                        const OpUnit& um = op_units[m_];
                        if (um.mega_dead) continue;
                        if ((um.write_cnt != 0u &&
                             ((um.w_min < r_das.hi && r_das.lo < um.w_max) ||
                              (um.w_min < r_dpr.hi && r_dpr.lo < um.w_max) ||
                              (um.w_min < dor.hi && dor.lo < um.w_max))) ||
                            (um.read_cnt != 0u &&
                             (um.r_min < dor.hi && dor.lo < um.r_max))) { safe = false; break; }
                    }
                    if (!safe) {
                        mfq8_log("ud_mid_w", ui, uj_i, ug, gnode, dnode);
                        break;
                    }
                    ug.moe_fused_q8 = true;
                    ug.uses_scratch = true; // serialize shared moe_fused_q8_buf across m=1..16 (no moe_buf_in_use barrier)
                    ug.moe_fd_as = d_as;
                    ug.moe_fd_probs = d_probs;
                    ug.moe_fd_out = d_out;
                    ud.mega_dead = true;
                    any_mfq8 = true;
                    const uint32_t new_ro = static_cast<uint32_t>(unit_reads.size());
                    for (uint32_t r_ = 0u; r_ < ug.read_cnt; ++r_) unit_reads.push_back(unit_reads[ug.read_off + r_]);
                    auto pr_d = [&](const ggml_tensor* t) {
                        const MemRange mr = tensor_range(t);
                        if (mr.lo < mr.hi) {
                            unit_reads.push_back(mr);
                            ug.r_min = std::min(ug.r_min, mr.lo);
                            ug.r_max = std::max(ug.r_max, mr.hi);
                        }
                    };
                    pr_d(d_as); pr_d(d_probs);
                    ug.read_off = new_ro;
                    ug.read_cnt = static_cast<uint32_t>(unit_reads.size()) - new_ro;
                    const uint32_t new_wo = static_cast<uint32_t>(unit_writes.size());
                    unit_writes.push_back(dor);
                    ug.write_off = new_wo;
                    ug.write_cnt = 1u;
                    ug.w_min = dor.lo;
                    ug.w_max = dor.hi;
                    break;
                }
                if (ud.uses_moe_buf || ud.fuse_kind == FK_MOE_GLU || ud.fuse_kind == FK_MOE_DOWN ||
                    dnode->op == GGML_OP_MUL_MAT_ID) {
                    mfq8_log(ud.fuse_kind == FK_MOE_DOWN ? "ud_shape_mismatch" : "ud_blocked_op", ui, uj_i, ug, gnode, dnode);
                    break;
                }
                if (ud.w_min < gr.hi && gr.lo < ud.w_max) { mfq8_log("ud_w_gr", ui, uj_i, ug, gnode, dnode); break; }
                if (ud.r_min < gr.hi && gr.lo < ud.r_max) { mfq8_log("ud_r_gr", ui, uj_i, ug, gnode, dnode); break; }
            }
        }
        if (any_mfq8) {
            op_units.erase(std::remove_if(op_units.begin(), op_units.end(),
                                          [](const OpUnit& u_) { return u_.mega_dead; }),
                           op_units.end());
        }
    }

}

} // namespace graph_impl
} // namespace kfd_backend
