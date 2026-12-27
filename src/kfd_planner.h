#pragma once

#include "kfd_hw_profile.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kfd_v2 {

enum class MemTier : uint8_t {
    Normal     = 0, // aux=0 (ambiguous/small one-shot reads)
    MallPin    = 1, // aux=2 (slc) -> hits 32 MiB MALL at ~1.14 TB/s
    StreamCold = 2, // aux=6 (slc dlc) -> bypasses MALL for cold >> 32 MiB tensors
    L0vRo      = 3, // Read-only broadcast/reuse <= 32 KiB/CU (14.74 TB/s, skip LDS!)
    LdsCoop    = 4, // Cross-thread shared/written tile <= 64 KiB/CU (17.9 ns)
};

enum class StoreMode : uint8_t {
    Normal = 0, // 223.1 GB/s on DRAM (measured faster than write_slc!)
    Slc    = 1, // Reserved only when explicitly overriding for MALL-evict tests
};

enum class StrideAction : uint8_t {
    Keep       = 0,
    PadStride  = 1, // Pad row stride by +128/+256 B to break 4 KB/8 KB aliasing
    SingleRow  = 2, // Fallback if buffer cannot be repacked: sweep 1 row/wave
};

struct TensorAccessDesc {
    uint32_t id = 0;
    std::string name;
    uint64_t bytes = 0;
    uint64_t row_stride_bytes = 0;
    uint32_t read_count = 0;
    uint32_t write_count = 0;
    uint32_t first_use = 0;
    uint32_t last_use = 0;
    bool is_weight = false;          // Eligible for upload-time KFD_REPACK padding
    bool is_kv_cache = false;        // Respects mall_kv_budget
    bool read_only_broadcast = false;// Candidate for L0V_RO (<= 32 KiB/CU)
    bool needs_cross_thread = false; // Requires LDS_COOP (<= 64 KiB/CU)
    bool multi_row_access = false;   // Multi-row same-column wave pattern (4 KB alias sensitive!)
    uint32_t per_cu_bytes = 0;       // Working set per CU for L0V/LDS budget check
};

struct TensorPlan {
    uint32_t id = 0;
    MemTier tier = MemTier::Normal;
    uint32_t load_aux = 0;           // Guaranteed: 2 for MallPin, 6 for StreamCold, 0 otherwise
    StoreMode store_mode = StoreMode::Normal;
    StrideAction stride_action = StrideAction::Keep;
    uint64_t safe_row_stride_bytes = 0;
    std::string reason;
};

struct GraphPlanSummary {
    std::vector<TensorPlan> plans;
    uint64_t mall_pinned_bytes = 0;
    uint64_t stream_bypass_bytes = 0;
    uint32_t alias_hazards_fixed = 0;
    uint32_t l0v_ro_count = 0;
    uint32_t lds_coop_count = 0;
};

// Graph-level residency & stride planner.
// Runs ONCE per graph shape inside ggml_backend_graph_optimize() — zero runtime cost during PM4 replay.
class ResidencyPlanner {
public:
    explicit ResidencyPlanner(KfdHwProfile hw = KfdHwProfile::strix_halo_default());

    GraphPlanSummary plan(const std::vector<TensorAccessDesc>& tensors) const;
    const KfdHwProfile& hw() const noexcept { return hw_; }

private:
    KfdHwProfile hw_;
};

const char* mem_tier_name(MemTier t) noexcept;
const char* stride_action_name(StrideAction a) noexcept;

} // namespace kfd_v2
