#include "../src/kfd_hw_profile.h"
#include "../src/kfd_planner.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace kfd_v2;

int main() {
    const KfdHwProfile hw = KfdHwProfile::strix_halo_default();

    // 1. Fingerprint determinism & automatic invalidation
    const std::string fp0 = hw.fingerprint_hex();
    KfdHwProfile hw2 = hw;
    assert(hw2.fingerprint_hex() == fp0);
    hw2.mall_budget_bytes = 28ULL << 20;
    assert(hw2.fingerprint_hex() != fp0);
    hw2.mall_budget_bytes = hw.mall_budget_bytes;
    hw2.aux_mall = 0;
    assert(hw2.fingerprint_hex() != fp0);

    // 2. 4 KB / 8 KB LPDDR5X stride aliasing guard
    assert(!hw.is_alias_hazard_stride(2176));
    assert(!hw.is_alias_hazard_stride(3968));
    assert(hw.is_alias_hazard_stride(4096));
    assert(hw.is_alias_hazard_stride(4160)); // 4096 + 64
    assert(hw.is_alias_hazard_stride(4032)); // 4096 - 64
    assert(!hw.is_alias_hazard_stride(4224)); // 4096 + 128
    assert(!hw.is_alias_hazard_stride(4352)); // 4096 + 256
    assert(hw.is_alias_hazard_stride(8192));
    assert(!hw.is_alias_hazard_stride(8448)); // 8192 + 256

    const uint64_t safe4096 = hw.safe_row_stride(4096);
    assert(safe4096 >= 4224 && !hw.is_alias_hazard_stride(safe4096));
    const uint64_t safe4160 = hw.safe_row_stride(4160);
    assert(safe4160 >= 4224 && !hw.is_alias_hazard_stride(safe4160));
    assert(hw.safe_row_stride(2176) == 2176);

    // 3. ResidencyPlanner end-to-end graph decision checks
    ResidencyPlanner planner(hw);
    std::vector<TensorAccessDesc> graph = {
        // Reused KV cache fitting inside 24 MiB KV sub-budget -> MALL_PIN (aux=2!)
        {0, "kv_cache_small", 16ULL << 20, 2176, 32, 1, 0, 31, false, true, false, false, false, 0},
        // Reused MoE BF16 weight K=2048 (4096 B stride!) -> PAD_STRIDE + STREAM_COLD (too big)
        {1, "moe_bf16_w", 64ULL << 20, 4096, 1, 0, 4, 4, true, false, false, false, true, 0},
        // Non-weight aliased activation -> SINGLE_ROW fallback
        {2, "act_aliased", 8ULL << 20, 4096, 4, 1, 1, 5, false, false, false, false, true, 0},
        // Small read-only broadcast (<= 32 KiB/CU) -> L0V_RO (skip LDS!)
        {3, "x_vec_broadcast", 16ULL << 10, 0, 40, 0, 0, 10, false, false, true, false, false, 16ULL << 10},
        // Tile needing cross-thread sharing (<= 64 KiB/CU) -> LDS_COOP
        {4, "wmma_tile_a", 32ULL << 10, 0, 8, 1, 2, 2, false, false, false, true, false, 32ULL << 10},
        // Reused activation exceeding remaining MALL budget (30-16-8 = 6 MiB left) -> STREAM_COLD
        {5, "act_overflow", 10ULL << 20, 2048, 2, 1, 3, 6, false, false, false, false, false, 0},
        // Single-use large buffer -> STREAM_COLD (aux=6)
        {6, "logits_big", 4ULL << 20, 0, 1, 1, 31, 31, false, false, false, false, false, 0},
    };

    const GraphPlanSummary sum = planner.plan(graph);
    assert(sum.plans.size() == graph.size());

    // KV cache pinned to MALL with exact aux=2 (never 4 or 6!)
    assert(sum.plans[0].tier == MemTier::MallPin);
    assert(sum.plans[0].load_aux == 2u);
    assert(sum.plans[0].store_mode == StoreMode::Normal);

    // Aliased weight gets padded to safe stride and streams cold
    assert(sum.plans[1].stride_action == StrideAction::PadStride);
    assert(!hw.is_alias_hazard_stride(sum.plans[1].safe_row_stride_bytes));
    assert(sum.plans[1].tier == MemTier::StreamCold);
    assert(sum.plans[1].load_aux == 6u);

    // Aliased non-weight gets SINGLE_ROW fallback and fits remaining MALL budget (16 + 8 = 24 <= 30)
    assert(sum.plans[2].stride_action == StrideAction::SingleRow);
    assert(sum.plans[2].tier == MemTier::MallPin);
    assert(sum.plans[2].load_aux == 2u);

    // Read-only broadcast prefers L0V_RO over LDS_COOP
    assert(sum.plans[3].tier == MemTier::L0vRo);

    // Cross-thread share uses LDS_COOP
    assert(sum.plans[4].tier == MemTier::LdsCoop);

    // Overflow spills cleanly to STREAM_COLD without evicting KV/hot act
    assert(sum.plans[5].tier == MemTier::StreamCold);
    assert(sum.plans[5].load_aux == 6u);

    // Single-use >= 1 MiB bypasses MALL
    assert(sum.plans[6].tier == MemTier::StreamCold);
    assert(sum.plans[6].load_aux == 6u);

    // Global invariants across ALL plans
    for (const auto& p : sum.plans) {
        assert(p.load_aux != 4u); // bare DLC strictly banned
        if (p.tier == MemTier::MallPin) assert(p.load_aux == 2u);
        if (p.tier == MemTier::StreamCold) assert(p.load_aux == 6u);
    }
    assert(sum.mall_pinned_bytes <= hw.mall_budget_bytes);
    assert(sum.alias_hazards_fixed == 2u);
    assert(sum.l0v_ro_count == 1u);
    assert(sum.lds_coop_count == 1u);

    // 4. JSON export sanity
    const std::string j = hw.to_json();
    assert(j.find("gfx1151") != std::string::npos);
    assert(j.find(fp0) != std::string::npos);

    std::printf(
        "PASS test_v2_core: fp=%s mall_pinned=%llu MiB stream_bypass=%llu MiB alias_fixed=%u l0v=%u lds=%u\n",
        fp0.c_str(),
        static_cast<unsigned long long>(sum.mall_pinned_bytes >> 20),
        static_cast<unsigned long long>(sum.stream_bypass_bytes >> 20),
        sum.alias_hazards_fixed,
        sum.l0v_ro_count,
        sum.lds_coop_count);
    return 0;
}
