#include "kfd_planner.h"

#include <algorithm>
#include <numeric>

namespace kfd_v2 {

const char* mem_tier_name(MemTier t) noexcept {
    switch (t) {
        case MemTier::Normal:     return "NORMAL";
        case MemTier::MallPin:    return "MALL_PIN";
        case MemTier::StreamCold: return "STREAM_COLD";
        case MemTier::L0vRo:      return "L0V_RO";
        case MemTier::LdsCoop:    return "LDS_COOP";
    }
    return "UNKNOWN";
}

const char* stride_action_name(StrideAction a) noexcept {
    switch (a) {
        case StrideAction::Keep:      return "KEEP";
        case StrideAction::PadStride: return "PAD_STRIDE";
        case StrideAction::SingleRow: return "SINGLE_ROW";
    }
    return "UNKNOWN";
}

ResidencyPlanner::ResidencyPlanner(KfdHwProfile hw) : hw_(std::move(hw)) {}

GraphPlanSummary ResidencyPlanner::plan(const std::vector<TensorAccessDesc>& tensors) const {
    GraphPlanSummary out;
    out.plans.resize(tensors.size());

    // Priority order for MALL knapsack: higher (reuse * bw_gain) / bytes wins.
    struct Candidate {
        size_t idx = 0;
        double score = 0.0;
    };
    std::vector<Candidate> mall_candidates;
    const double bw_gain = std::max(1.0, hw_.mall_read_aux2_gbs - hw_.dram_read_gbs);

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        auto& p = out.plans[i];
        p.id = t.id;
        p.store_mode = StoreMode::Normal; // write_norm (223.1) > write_slc (218.5)
        p.safe_row_stride_bytes = t.row_stride_bytes;

        // 1. 4 KB / 8 KB LPDDR5X stride aliasing guard (multi-row same-column waves)
        if (t.multi_row_access && hw_.is_alias_hazard_stride(t.row_stride_bytes)) {
            if (t.is_weight) {
                p.stride_action = StrideAction::PadStride;
                p.safe_row_stride_bytes = hw_.safe_row_stride(t.row_stride_bytes, 128);
            } else {
                p.stride_action = StrideAction::SingleRow;
            }
            ++out.alias_hazards_fixed;
        }

        // 2. Per-CU tier selection: prefer L0V (14.74 TB/s) over LDS (7.65 TB/s) for read-only!
        if (t.needs_cross_thread) {
            if (t.per_cu_bytes <= hw_.lds_bytes_per_cu) {
                p.tier = MemTier::LdsCoop;
                p.load_aux = hw_.aux_normal;
                p.reason = "cross-thread share <= 64 KiB/CU";
                ++out.lds_coop_count;
                continue;
            }
            // Too large for LDS — fall through to MALL/DRAM planning.
        } else if (t.read_only_broadcast && t.per_cu_bytes > 0 && hw_.fits_l0v_per_cu(t.per_cu_bytes)) {
            p.tier = MemTier::L0vRo;
            p.load_aux = hw_.aux_normal;
            p.reason = "read-only broadcast <= 32 KiB/CU (1.93x faster than LDS)";
            ++out.l0v_ro_count;
            continue;
        }

        // 3. Cold/single-use or oversized tensors MUST bypass MALL to protect hot sets.
        const bool oversized = t.bytes > (t.is_kv_cache ? hw_.mall_kv_budget : hw_.mall_budget_bytes);
        const bool single_use = (t.read_count <= 1 && t.write_count <= 1);
        if (t.bytes == 0) {
            p.tier = MemTier::Normal;
            p.load_aux = hw_.aux_normal;
            p.reason = "empty";
            continue;
        }
        if (oversized || (single_use && t.bytes >= (1ULL << 20))) {
            p.tier = MemTier::StreamCold;
            p.load_aux = hw_.aux_stream; // aux=6 (slc dlc)
            p.reason = oversized ? "exceeds MALL budget -> bypass" : "single-use >= 1 MiB -> bypass";
            out.stream_bypass_bytes += t.bytes;
            continue;
        }

        // 4. Eligible for MALL pinning (aux=2, slc — NEVER aux=4/6!).
        const uint32_t reuse = std::max<uint32_t>(1u, t.read_count + t.write_count);
        const double bonus = t.is_kv_cache ? 1.5 : 1.0; // KV cache benefits across every layer/token
        mall_candidates.push_back({i, bonus * double(reuse) * bw_gain / std::max<double>(1.0, double(t.bytes))});
    }

    // Greedy value-density fill inside the measured 30 MiB MALL budget (and 24 MiB KV sub-budget).
    std::sort(mall_candidates.begin(), mall_candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

    uint64_t used_mall = 0;
    uint64_t used_kv = 0;
    for (const auto& c : mall_candidates) {
        const auto& t = tensors[c.idx];
        auto& p = out.plans[c.idx];
        const bool fits_total = (used_mall + t.bytes <= hw_.mall_budget_bytes);
        const bool fits_kv = !t.is_kv_cache || (used_kv + t.bytes <= hw_.mall_kv_budget);
        if (fits_total && fits_kv) {
            p.tier = MemTier::MallPin;
            p.load_aux = hw_.aux_mall; // Guaranteed aux=2 (slc), NEVER DLC!
            p.reason = "reused & fits MALL (aux=2, 1.14 TB/s)";
            used_mall += t.bytes;
            if (t.is_kv_cache) used_kv += t.bytes;
        } else {
            p.tier = MemTier::StreamCold;
            p.load_aux = hw_.aux_stream; // Avoid thrashing already-pinned higher-value tensors
            p.reason = "MALL budget full -> bypass to protect hot set";
            out.stream_bypass_bytes += t.bytes;
        }
    }
    out.mall_pinned_bytes = used_mall;
    return out;
}

} // namespace kfd_v2
