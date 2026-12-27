#pragma once

#include "kfd_hw_profile.h"
#include "kfd_planner.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kfd_v2 {

// Deduplicated compile-time specialization request discovered when a model loads.
// Every field becomes a compile-time constant inside that model's overlay .hsaco.
struct KfdKernelSpec {
    std::string op;             // "gemv", "moe_bf16", "fa", "elem_rmsnorm", "elem_copy"
    std::string quant_fmt;      // "f32", "f16", "bf16", "q8_0", "q4_0", "q4_k", "q6_k", "iq4_xs"
    std::string mem_role;       // "MALL_PIN", "STREAM_COLD", "NORMAL"
    uint32_t K = 0;             // Inner dim / head_dim / row_elems
    uint32_t N = 0;             // Output dim (0 = dynamic)
    uint32_t row_stride_b = 0;  // Actual padded row stride in bytes
    uint32_t n_experts = 0;     // MoE only
    uint32_t n_used = 0;        // MoE only
    uint32_t masked = 0;        // FA only (0 = unmasked, 1 = causal/mask)
    uint32_t tile = 0;          // Autotune candidate tile/wg size (0 = default)
    std::string stride_mode = "SINGLE_ROW"; // "MULTI_ROW" or "SINGLE_ROW"

    // Deterministic unique symbol name (zero collisions in KfdRuntime::load_hsaco!)
    std::string canonical_key() const;
};

class KfdModelSpec {
public:
    explicit KfdModelSpec(std::string model_name = "unnamed",
                          KfdHwProfile hw = KfdHwProfile::strix_halo_default());

    // Adds a spec (deduplicated automatically by canonical_key).
    void add_spec(const KfdKernelSpec& spec);

    // Adds both MALL_PIN (aux=2) and STREAM_COLD (aux=6) variants for a KV/dynamic tensor
    // so runtime switches instantly when KV grows past 24 MiB with zero recompilation.
    void add_dual_residency(const KfdKernelSpec& base_spec);

    const std::vector<KfdKernelSpec>& specs() const noexcept { return specs_; }
    uint64_t model_key() const noexcept;
    std::string model_key_hex() const;
    std::string to_json() const;

private:
    std::string model_name_;
    KfdHwProfile hw_;
    std::vector<KfdKernelSpec> specs_;
};

} // namespace kfd_v2
