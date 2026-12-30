#include "kfd_graph_internal.h"

namespace kfd_backend {
namespace graph_impl {

void kfd_graph_sched(KfdGraphState& st) {
    const bool no_sched = kfd_config().no_sched;
    const bool strict_barrier = kfd_config().strict_barrier;
    auto& op_units = st.op_units;
    auto& unit_reads = st.unit_reads;
    auto& unit_writes = st.unit_writes;
    auto& sched_order = st.sched_order;

    // Phase 2: Universal Dependency-Preserving Wave-Level Local List Scheduler (DAG Barrier Coalescing!)
    const size_t n_units = op_units.size();
    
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
                           uu.fuse_kind == 34;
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


}

} // namespace graph_impl
} // namespace kfd_backend
