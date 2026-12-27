#pragma once

#include "kfd_hw_profile.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace kfd_v2 {

enum class KfdLayoutKind : uint8_t {
    PackedRowMajor = 0, // Standard ggml row-major (nb1 == raw_row_bytes)
    PaddedRowMajor = 1, // KFD_REPACK: rows padded (+128/+256 B) to break 4 KB/8 KB aliasing
};

struct KfdTensorLayout {
    uintptr_t base_va = 0;
    uint64_t raw_row_bytes = 0;     // Original ggml row byte size
    uint64_t padded_row_bytes = 0;  // Actual stored stride in KFD_REPACK buffer
    uint64_t n_rows = 0;            // Total rows across all outer dims (ne1 * ne2 * ne3)
    uint64_t alloc_bytes = 0;       // padded_row_bytes * n_rows (rounded to alignment)
    uint32_t quant_type = 0;        // ggml_type numeric id
    KfdLayoutKind kind = KfdLayoutKind::PackedRowMajor;

    bool is_padded() const noexcept { return kind == KfdLayoutKind::PaddedRowMajor; }
};

// Computes upload-time allocation size for KFD_REPACK (is_host=false buffer type).
// Always safe to pass directly to ggml_backend_buft_i::get_alloc_size.
KfdTensorLayout compute_repack_layout(const KfdHwProfile& hw,
                                      uint64_t raw_row_bytes,
                                      uint64_t n_rows,
                                      uint32_t quant_type,
                                      bool multi_row_access,
                                      uint64_t align_bytes = 128);

// Upload-time repack helpers (used in KFD_REPACK set_tensor / get_tensor).
// Zero runtime overhead during compute: padding happens once at model load.
void pack_rows_padded(const uint8_t* src_aos,
                      uint8_t* dst_padded,
                      uint64_t raw_row_bytes,
                      uint64_t padded_row_bytes,
                      uint64_t n_rows);

void unpack_rows_padded(const uint8_t* src_padded,
                        uint8_t* dst_aos,
                        uint64_t raw_row_bytes,
                        uint64_t padded_row_bytes,
                        uint64_t n_rows);

// Thread-safe private registry mapping tensor->data VA -> KfdTensorLayout.
class KfdLayoutRegistry {
public:
    void register_layout(uintptr_t base_va, const KfdTensorLayout& layout);
    bool find(uintptr_t base_va, KfdTensorLayout& out) const;
    void erase_range(uintptr_t lo, uintptr_t hi);
    void clear();
    size_t size() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<uintptr_t, KfdTensorLayout> map_;
};

} // namespace kfd_v2
