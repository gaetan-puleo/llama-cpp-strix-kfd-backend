#include "kfd_layout.h"

#include <cstring>

namespace kfd_v2 {

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1) return v;
    return ((v + a - 1) / a) * a;
}

KfdTensorLayout compute_repack_layout(const KfdHwProfile& hw,
                                      uint64_t raw_row_bytes,
                                      uint64_t n_rows,
                                      uint32_t quant_type,
                                      bool multi_row_access,
                                      uint64_t align_bytes) {
    KfdTensorLayout L;
    L.raw_row_bytes = raw_row_bytes;
    L.padded_row_bytes = raw_row_bytes;
    L.n_rows = n_rows;
    L.quant_type = quant_type;
    L.kind = KfdLayoutKind::PackedRowMajor;

    if (n_rows >= 4 && multi_row_access && hw.is_alias_hazard_stride(raw_row_bytes)) {
        const uint64_t safe = hw.safe_row_stride(raw_row_bytes, align_bytes);
        if (safe > raw_row_bytes) {
            L.padded_row_bytes = safe;
            L.kind = KfdLayoutKind::PaddedRowMajor;
        }
    }
    L.alloc_bytes = align_up_u64(L.padded_row_bytes * n_rows, align_bytes);
    return L;
}

void pack_rows_padded(const uint8_t* src_aos,
                      uint8_t* dst_padded,
                      uint64_t raw_row_bytes,
                      uint64_t padded_row_bytes,
                      uint64_t n_rows) {
    if (raw_row_bytes == 0 || n_rows == 0) return;
    if (padded_row_bytes == raw_row_bytes) {
        std::memcpy(dst_padded, src_aos, size_t(raw_row_bytes * n_rows));
        return;
    }
    const uint64_t pad = padded_row_bytes - raw_row_bytes;
    for (uint64_t r = 0; r < n_rows; ++r) {
        const uint8_t* sp = src_aos + r * raw_row_bytes;
        uint8_t* dp = dst_padded + r * padded_row_bytes;
        std::memcpy(dp, sp, size_t(raw_row_bytes));
        std::memset(dp + raw_row_bytes, 0, size_t(pad));
    }
}

void unpack_rows_padded(const uint8_t* src_padded,
                        uint8_t* dst_aos,
                        uint64_t raw_row_bytes,
                        uint64_t padded_row_bytes,
                        uint64_t n_rows) {
    if (raw_row_bytes == 0 || n_rows == 0) return;
    if (padded_row_bytes == raw_row_bytes) {
        std::memcpy(dst_aos, src_padded, size_t(raw_row_bytes * n_rows));
        return;
    }
    for (uint64_t r = 0; r < n_rows; ++r) {
        std::memcpy(dst_aos + r * raw_row_bytes,
                    src_padded + r * padded_row_bytes,
                    size_t(raw_row_bytes));
    }
}

void KfdLayoutRegistry::register_layout(uintptr_t base_va, const KfdTensorLayout& layout) {
    std::lock_guard<std::mutex> lock(mu_);
    KfdTensorLayout copy = layout;
    copy.base_va = base_va;
    map_[base_va] = copy;
}

bool KfdLayoutRegistry::find(uintptr_t base_va, KfdTensorLayout& out) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(base_va);
    if (it == map_.end()) return false;
    out = it->second;
    return true;
}

void KfdLayoutRegistry::erase_range(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = map_.begin(); it != map_.end();) {
        const uintptr_t tlo = it->first;
        const uintptr_t thi = tlo + static_cast<uintptr_t>(it->second.alloc_bytes);
        if (tlo < hi && lo < thi) {
            it = map_.erase(it);
        } else {
            ++it;
        }
    }
}

void KfdLayoutRegistry::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    map_.clear();
}

size_t KfdLayoutRegistry::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return map_.size();
}

} // namespace kfd_v2
