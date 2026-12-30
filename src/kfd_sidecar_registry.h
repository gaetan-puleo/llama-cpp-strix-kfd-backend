#pragma once

#include "kfd_runtime.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace kfd_backend {

// Unified Strix Halo UMA sidecar allocation registry.
// Tracks GPU allocations, live byte totals, and overlapping source ranges across
// all 7 transformed weight/cache formats under a single mutex and teardown path.
enum class KfdSidecarKind : uint8_t {
    Zip      = 0,
    HcPack   = 1,
    Q8Kmaj   = 2,
    Q8Dc     = 3,
    LmheadQ4 = 4,
    LmheadRq = 5,
    C11Bf16  = 6,
    Count    = 7,
};

class KfdSidecarRegistry {
public:
    static constexpr size_t kKindCount = static_cast<size_t>(KfdSidecarKind::Count);

    struct Record {
        KfdSidecarKind kind = KfdSidecarKind::Zip;
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0;
        uintptr_t src_hi = 0;
        KfdAllocation alloc{};
        KfdAllocation aux_alloc{};
        size_t bytes = 0;
        size_t aux_bytes = 0;
    };

    explicit KfdSidecarRegistry(KfdRuntime& rt) : runtime_(rt) {}

    void register_entry(KfdSidecarKind kind, const void* src_ptr,
                        uintptr_t src_lo, uintptr_t src_hi,
                        const KfdAllocation& alloc, size_t bytes) {
        if (!alloc.va) return;
        std::lock_guard<std::mutex> lk(mu_);
        Record r{};
        r.kind = kind;
        r.src_ptr = src_ptr;
        r.src_lo = src_lo;
        r.src_hi = src_hi;
        r.alloc = alloc;
        r.bytes = bytes;
        records_.push_back(r);
        total_bytes_ += bytes;
        kind_bytes_[static_cast<size_t>(kind)] += bytes;
        if (src_lo < min_lo_) {
            min_lo_ = src_lo;
            min_lo_a_.store(min_lo_, std::memory_order_release);
        }
        if (src_hi > max_hi_) {
            max_hi_ = src_hi;
            max_hi_a_.store(max_hi_, std::memory_order_release);
        }
    }

    void set_aux_alloc(KfdSidecarKind kind, const void* src_ptr,
                       uintptr_t src_lo, uintptr_t src_hi,
                       const KfdAllocation& aux_alloc, size_t aux_bytes) {
        if (!aux_alloc.va) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = records_.rbegin(); it != records_.rend(); ++it) {
            if (it->kind == kind && it->src_ptr == src_ptr &&
                it->src_lo == src_lo && it->src_hi == src_hi && !it->aux_alloc.va) {
                it->aux_alloc = aux_alloc;
                it->aux_bytes = aux_bytes;
                total_bytes_ += aux_bytes;
                kind_bytes_[static_cast<size_t>(kind)] += aux_bytes;
                return;
            }
        }
        Record r{};
        r.kind = kind;
        r.src_ptr = src_ptr;
        r.src_lo = src_lo;
        r.src_hi = src_hi;
        r.aux_alloc = aux_alloc;
        r.aux_bytes = aux_bytes;
        records_.push_back(r);
        total_bytes_ += aux_bytes;
        kind_bytes_[static_cast<size_t>(kind)] += aux_bytes;
        if (src_lo < min_lo_) {
            min_lo_ = src_lo;
            min_lo_a_.store(min_lo_, std::memory_order_release);
        }
        if (src_hi > max_hi_) {
            max_hi_ = src_hi;
            max_hi_a_.store(max_hi_, std::memory_order_release);
        }
    }

    // Frees all sidecar primary & auxiliary allocations overlapping [lo, hi).
    bool invalidate_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return false;
        const uintptr_t mlo = min_lo_a_.load(std::memory_order_acquire);
        const uintptr_t mhi = max_hi_a_.load(std::memory_order_acquire);
        if (__builtin_expect(hi <= mlo || lo >= mhi, 1)) return false;
        std::vector<KfdAllocation> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (records_.empty() || hi <= min_lo_ || lo >= max_hi_) return false;
            size_t w = 0;
            bool changed = false;
            for (size_t i = 0; i < records_.size(); ++i) {
                const Record& r = records_[i];
                if (lo < r.src_hi && r.src_lo < hi) {
                    if (r.alloc.va) to_free.push_back(r.alloc);
                    if (r.aux_alloc.va) to_free.push_back(r.aux_alloc);
                    const size_t drop = r.bytes + r.aux_bytes;
                    const size_t ki = static_cast<size_t>(r.kind);
                    total_bytes_ = (total_bytes_ >= drop) ? (total_bytes_ - drop) : 0;
                    kind_bytes_[ki] = (kind_bytes_[ki] >= drop) ? (kind_bytes_[ki] - drop) : 0;
                    changed = true;
                } else {
                    if (w != i) records_[w] = r;
                    ++w;
                }
            }
            if (!changed) return false;
            records_.resize(w);
            rebuild_bounds_locked();
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        for (const auto& a : to_free) {
            if (a.va) runtime_.release(a);
        }
        return true;
    }

    void release_all() {
        std::vector<KfdAllocation> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            to_free.reserve(records_.size());
            for (const auto& r : records_) {
                if (r.alloc.va) to_free.push_back(r.alloc);
                if (r.aux_alloc.va) to_free.push_back(r.aux_alloc);
            }
            records_.clear();
            total_bytes_ = 0;
            kind_bytes_.fill(0);
            min_lo_ = UINTPTR_MAX;
            max_hi_ = 0;
            min_lo_a_.store(UINTPTR_MAX, std::memory_order_release);
            max_hi_a_.store(0, std::memory_order_release);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        for (const auto& a : to_free) {
            if (a.va) runtime_.release(a);
        }
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    size_t kind_bytes(KfdSidecarKind kind) const {
        std::lock_guard<std::mutex> lk(mu_);
        return kind_bytes_[static_cast<size_t>(kind)];
    }

    uint64_t epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

private:
    void rebuild_bounds_locked() {
        min_lo_ = UINTPTR_MAX;
        max_hi_ = 0;
        for (const auto& r : records_) {
            if (r.src_lo < min_lo_) min_lo_ = r.src_lo;
            if (r.src_hi > max_hi_) max_hi_ = r.src_hi;
        }
        min_lo_a_.store(min_lo_, std::memory_order_release);
        max_hi_a_.store(max_hi_, std::memory_order_release);
    }

    KfdRuntime& runtime_;
    mutable std::mutex mu_;
    std::vector<Record> records_;
    size_t total_bytes_ = 0;
    std::array<size_t, kKindCount> kind_bytes_{};
    uintptr_t min_lo_ = UINTPTR_MAX;
    uintptr_t max_hi_ = 0;
    std::atomic<uintptr_t> min_lo_a_{UINTPTR_MAX};
    std::atomic<uintptr_t> max_hi_a_{0};
    std::atomic<uint64_t> epoch_{1};
};

} // namespace kfd_backend
