#include "kfd_runtime.h"
#include "kfd_tuning.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#endif

static void nt_memcpy_to_gtt(void* dst_p, const void* src_p, size_t n) {
#if defined(__x86_64__) && defined(__AVX2__)
    if (n >= 256u) {
        uint8_t* d = static_cast<uint8_t*>(dst_p);
        const uint8_t* s = static_cast<const uint8_t*>(src_p);
        size_t head = (32u - (reinterpret_cast<uintptr_t>(d) & 31u)) & 31u;
        if (head) { std::memcpy(d, s, head); d += head; s += head; n -= head; }
        size_t n128 = n & ~127u;
        for (size_t i = 0; i < n128; i += 128) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
            __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
            __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 32), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 64), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(d + i + 96), v3);
        }
        d += n128; s += n128; n -= n128;
        if (n) std::memcpy(d, s, n);
        _mm_sfence();
        return;
    }
#endif
    std::memcpy(dst_p, src_p, n);
}

extern "C" ggml_backend_reg_t ggml_backend_init(void);

namespace {

constexpr size_t KFD_BUFFER_ALIGNMENT = 4096;
constexpr float KFD_PI = 3.14159265358979323846f;

static inline bool kfd_w12_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W12") == nullptr);
    return en;
}
static inline bool kfd_w12_hc_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_HC") == nullptr);
    return en;
}
static inline bool kfd_w12_im2col_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_IM2COL") == nullptr);
    return en;
}
static inline bool kfd_w12_moe_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_MOE") == nullptr);
    return en;
}
static inline bool kfd_w12_mvq_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_MVQ") == nullptr);
    return en;
}
static inline bool kfd_w12_pack_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_PACK") == nullptr);
    return en;
}
static inline bool kfd_w12_ssm_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_SSM") == nullptr);
    return en;
}
static inline bool kfd_w12_sort_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_SORT") == nullptr);
    return en;
}
static inline bool kfd_w12_conv_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_CONV") == nullptr);
    return en;
}
static inline bool kfd_w12_idx_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_IDX") == nullptr);
    return en;
}
static inline bool kfd_w12_quant_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_QUANT") == nullptr);
    return en;
}
static inline bool kfd_w12_hcp_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_HCP") == nullptr);
    return en;
}
static inline bool kfd_w12_lay_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_LAY") == nullptr);
    return en;
}
static inline bool kfd_w12_moe3_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_MOE3") == nullptr);
    return en;
}
static inline bool kfd_w12_moe4_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_MOE4") == nullptr);
    return en;
}
static inline bool kfd_w12_fa_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_FA") == nullptr);
    return en;
}
static inline bool kfd_w12_spec_enabled() {
    static const bool en = kfd_w12_enabled() && (std::getenv("GGML_KFD_NO_W12_SPEC") == nullptr);
    return en;
}
static inline bool kfd_w12_moe_type(ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ||
           t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_BF16 ||
           t == GGML_TYPE_F16;
}
struct KfdFastDiv32 {
    uint32_t mul;
    uint32_t sh;
};
static inline KfdFastDiv32 kfd_make_fast_div32(uint32_t d) {
    if (d <= 1u) return {0u, 0u};
    const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(d - 1u));
    uint32_t mul = 0u;
    if ((d & (d - 1u)) != 0u) {
        const uint64_t rem = (1ULL << l) - d;
        mul = static_cast<uint32_t>(((rem << 32) / d) + 1ULL);
    }
    return {mul, l - 1u};
}

struct KfdRegistry;

struct KfdBuffer {
    KfdRegistry* registry = nullptr;
    KfdAllocation allocation{};
    size_t size = 0;
};

struct KfdBackend {
    ggml_backend backend{};
    ggml_guid guid{};
    KfdRegistry* registry = nullptr;
};

struct KfdRegistry {
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};

    KfdRuntime runtime;
    KfdTuning tuning;
    std::mutex mutex;
    bool ready_attempted = false;
    bool ready = false;
    std::string error;
    KfdAllocation scratch{};
    size_t scratch_bytes = 0;
    std::vector<KfdAllocation> retired_scratch;
    KfdAllocation zipf_buf{};
    static constexpr size_t kZipfMaxLayers = 128;
    static constexpr size_t kZipfStrideBytes = 1280; // u64 mask[4] + u32 ctr + u32 pad[7] + u32 cnt[256]
    void* ensure_zipf_slot(size_t layer_idx) {
        if (layer_idx >= kZipfMaxLayers) return nullptr;
        if (!zipf_buf.va) {
            zipf_buf = runtime.alloc(kZipfMaxLayers * kZipfStrideBytes);
            if (!zipf_buf.va) return nullptr;
            std::memset(runtime.address(zipf_buf), 0, zipf_buf.size);
            runtime.mark_host_written();
        }
        return static_cast<uint8_t*>(runtime.address(zipf_buf)) + layer_idx * kZipfStrideBytes;
    }
    KfdAllocation mega_sync_buf{};
    static constexpr size_t kMegaSyncMaxSlots = 128;
    static constexpr size_t kMegaSyncStrideBytes = 1024; // 256 u32 counters/slot, self-cleaned to 0 before kernel exit
    void* ensure_mega_sync_slot(size_t slot_idx) {
        if (!mega_sync_buf.va) {
            mega_sync_buf = runtime.alloc_vram(kMegaSyncMaxSlots * kMegaSyncStrideBytes);
            if (!mega_sync_buf.va) return nullptr;
            std::memset(runtime.address(mega_sync_buf), 0, mega_sync_buf.size);
            runtime.mark_host_written();
        }
        return static_cast<uint8_t*>(runtime.address(mega_sync_buf)) + (slot_idx % kMegaSyncMaxSlots) * kMegaSyncStrideBytes;
    }

    KfdAllocation mega_moe_sync_buf{};
    static constexpr size_t kMegaMoeMaxSlots = 256;
    static constexpr size_t kMegaMoeSyncStride = 64; // 16 x u32 (sync[0..14] + finish_cnt[15])
    void* ensure_mega_moe_sync_slot(size_t slot_idx, bool* created_out = nullptr) {
        if (slot_idx >= kMegaMoeMaxSlots) return nullptr;
        if (!mega_moe_sync_buf.va) {
            mega_moe_sync_buf = runtime.alloc(kMegaMoeMaxSlots * kMegaMoeSyncStride);
            if (!mega_moe_sync_buf.va) return nullptr;
            uint8_t* sp_ = static_cast<uint8_t*>(runtime.address(mega_moe_sync_buf));
            std::memset(sp_, 0, mega_moe_sync_buf.size);
#if defined(__x86_64__)
            for (size_t off_c = 0; off_c < mega_moe_sync_buf.size; off_c += 64u) _mm_clflush(sp_ + off_c);
            _mm_sfence();
#endif
            if (created_out) *created_out = true;
            else runtime.mark_host_written();
        }
        return static_cast<uint8_t*>(runtime.address(mega_moe_sync_buf)) + slot_idx * kMegaMoeSyncStride;
    }
    KfdAllocation mega_moe_hbuf{};
    void* ensure_mega_moe_hbuf(size_t bytes) {
        if (bytes > 65536u) return nullptr;
        if (!mega_moe_hbuf.va) {
            mega_moe_hbuf = runtime.alloc_vram(65536u);
            if (!mega_moe_hbuf.va) return nullptr;
        }
        return runtime.address(mega_moe_hbuf);
    }

    bool ensure_ready();
    void* ensure_scratch(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > scratch_bytes) {
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (scratch.va) retired_scratch.push_back(scratch);
            scratch = next;
            scratch_bytes = next.size;
        }
        return runtime.address(scratch);
    }

    static constexpr int kPackSlots = 6;
    struct PackedBCache {
        bool valid = false;
        bool is_bf16 = false;
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t m = 0, k = 0, k_pad = 0, batch2 = 0, batch3 = 0;
        uint64_t s_nb1 = 0, s_nb2 = 0, s_nb3 = 0;
        uint64_t d_nb1 = 0, d_nb2 = 0, d_nb3 = 0;
        void* dst_ptr = nullptr;
        uint64_t lru = 0;
        int src_type = -1;
        bool batch_contig = false;
    };
    struct PackSlot {
        KfdAllocation buf{};
        size_t bytes = 0;
        bool in_use = false;
        PackedBCache cache{};
    } pack_slots[kPackSlots];
    uint64_t pack_lru_clock = 0;

    KfdAllocation moe_buf{};
    size_t moe_buf_bytes = 0;
    bool moe_buf_in_use = false;
    struct MoEGroupCache {
        bool valid = false;
        bool is_bf16 = false;
        const void* ids_ptr = nullptr;
        uintptr_t ids_lo = 0, ids_hi = 0;
        const void* b_ptr = nullptr;
        uintptr_t b_lo = 0, b_hi = 0;
        int b_type = 0;
        uint32_t n_experts = 0, n_slots = 0, n_tokens = 0, tile_bn = 0, k = 0, b_ne1 = 0;
        uint64_t ids_nb0 = 0, ids_nb1 = 0, b_nb1 = 0, b_nb2 = 0;
        uint8_t* p_meta = nullptr;
        uint8_t* p_pairs = nullptr;
        uint8_t* p_desc = nullptr;
        uint8_t* p_bpad = nullptr;
        uint8_t* p_tokpos = nullptr;
        bool has_w12_meta = false;
    } moe_cache;
    struct W9aMoeCache {
        bool valid = false;
        const void* ids_ptr = nullptr;
        uintptr_t ids_lo = 0, ids_hi = 0;
        uint32_t n_slots = 0, n_tokens = 0;
        uint64_t ids_nb0 = 0, ids_nb1 = 0;
        void* p_tasks = nullptr;
    } w9a_moe_cache;

    void clear_in_use() {
        for (int s = 0; s < kPackSlots; ++s) pack_slots[s].in_use = false;
        moe_buf_in_use = false;
    }
    void invalidate_caches() {
        for (int s = 0; s < kPackSlots; ++s) { pack_slots[s].cache.valid = false; pack_slots[s].in_use = false; }
        moe_cache.valid = false;
        w9a_moe_cache.valid = false;
        moe_buf_in_use = false;
    }

    void* ensure_moe_buf(size_t bytes) {
        if (bytes == 0) return nullptr;
        if (bytes > moe_buf_bytes) {
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (moe_buf.va) retired_scratch.push_back(moe_buf);
            moe_buf = next;
            moe_buf_bytes = next.size;
            moe_cache.valid = false;
            w9a_moe_cache.valid = false;
            moe_buf_in_use = false;
        }
        return runtime.address(moe_buf);
    }

    void* ensure_pack_slot(int slot_idx, size_t bytes) {
        if (bytes == 0) return nullptr;
        auto& sl = pack_slots[slot_idx];
        if (bytes > sl.bytes) {
            const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
            KfdAllocation next = runtime.alloc_vram(aligned);
            if (!next.va) return nullptr;
            if (sl.buf.va) retired_scratch.push_back(sl.buf);
            sl.buf = next;
            sl.bytes = next.size;
            sl.cache.valid = false;
            sl.in_use = false;
        }
        return runtime.address(sl.buf);
    }

    // --- Lossless Bit-Exact ZipWeightCache (ZipBF16-4) ---
    struct ZipEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t n = 0, k = 0;
        uint64_t nb1 = 0;
        int type = 0;
        int fmt = 0; // 0 = incompressible, 1 = zip_bf16_4
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t row_stride = 0;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t orig_bytes = 0;
        size_t zip_bytes = 0;
    };
    std::mutex zip_mutex;
    std::vector<ZipEntry> zip_entries;
    std::unordered_map<const void*, size_t> zip_by_ptr;
    uintptr_t zip_min_lo = UINTPTR_MAX;
    uintptr_t zip_max_hi = 0;
    uint64_t zip_epoch = 1;
    size_t zip_total_bytes = 0;

    // --- WAVE-7B: Lossless Bit-Exact 4-Row Interleaved HC_UP Pack Cache ---
    struct HcPackEntry {
        const void* src_ptr = nullptr;
        uintptr_t src_lo = 0, src_hi = 0;
        uint32_t n = 0, k = 0;
        uint64_t nb1 = 0;
        int type = 0;
        int fmt = 0; // 0 = skip, 1 = zip4_interleaved_bf16 (1536B/grp), 2 = interleaved_q8_0 (1088B/grp)
        KfdAllocation alloc{};
        void* ptr = nullptr;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t pack_bytes = 0;
    };
    std::mutex hc_mutex;
    std::vector<HcPackEntry> hc_entries;
    std::unordered_map<const void*, size_t> hc_by_ptr;
    uintptr_t hc_min_lo = UINTPTR_MAX;
    uintptr_t hc_max_hi = 0;
    size_t hc_total_bytes = 0;

    void drain_retired_scratch() {
        for (auto& a : retired_scratch) {
            if (a.va) runtime.release(a);
        }
        retired_scratch.clear();
    }

    ~KfdRegistry() {
        drain_retired_scratch();
        for (auto& e : zip_entries) {
            if (e.alloc.va) runtime.release(e.alloc);
        }
        zip_entries.clear();
        zip_by_ptr.clear();
        for (auto& e : hc_entries) {
            if (e.alloc.va) runtime.release(e.alloc);
        }
        hc_entries.clear();
        hc_by_ptr.clear();
    }

    void rebuild_zip_index_locked() {
        zip_by_ptr.clear();
        zip_min_lo = UINTPTR_MAX;
        zip_max_hi = 0;
        for (size_t i = 0; i < zip_entries.size(); ++i) {
            const auto& e = zip_entries[i];
            zip_by_ptr[e.src_ptr] = i;
            if (e.src_lo < zip_min_lo) zip_min_lo = e.src_lo;
            if (e.src_hi > zip_max_hi) zip_max_hi = e.src_hi;
        }
    }

    void invalidate_zip_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::mutex> lk(zip_mutex);
        if (zip_entries.empty() || hi <= zip_min_lo || lo >= zip_max_hi) return;
        bool changed = false;
        size_t w = 0;
        for (size_t i = 0; i < zip_entries.size(); ++i) {
            auto& e = zip_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.alloc.va) {
                    runtime.release(e.alloc);
                    if (zip_total_bytes >= e.zip_bytes) zip_total_bytes -= e.zip_bytes;
                    else zip_total_bytes = 0;
                }
                changed = true;
            } else {
                if (w != i) zip_entries[w] = e;
                ++w;
            }
        }
        if (changed) {
            zip_entries.resize(w);
            rebuild_zip_index_locked();
            ++zip_epoch;
        }
        invalidate_hc_range(lo, hi);
    }

    void rebuild_hc_index_locked() {
        hc_by_ptr.clear();
        hc_min_lo = UINTPTR_MAX;
        hc_max_hi = 0;
        for (size_t i = 0; i < hc_entries.size(); ++i) {
            const auto& e = hc_entries[i];
            hc_by_ptr[e.src_ptr] = i;
            if (e.src_lo < hc_min_lo) hc_min_lo = e.src_lo;
            if (e.src_hi > hc_max_hi) hc_max_hi = e.src_hi;
        }
    }

    void invalidate_hc_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        std::lock_guard<std::mutex> lk(hc_mutex);
        if (hc_entries.empty() || hi <= hc_min_lo || lo >= hc_max_hi) return;
        bool changed = false;
        size_t w = 0;
        for (size_t i = 0; i < hc_entries.size(); ++i) {
            auto& e = hc_entries[i];
            if (lo < e.src_hi && e.src_lo < hi) {
                if (e.alloc.va) {
                    runtime.release(e.alloc);
                    if (hc_total_bytes >= e.pack_bytes) hc_total_bytes -= e.pack_bytes;
                    else hc_total_bytes = 0;
                }
                changed = true;
            } else {
                if (w != i) hc_entries[w] = e;
                ++w;
            }
        }
        if (changed) {
            hc_entries.resize(w);
            rebuild_hc_index_locked();
            ++zip_epoch;
        }
    }

    const HcPackEntry* find_hc_pack(const ggml_tensor* a) {
        if (!a || !a->data) return nullptr;
        std::lock_guard<std::mutex> lk(hc_mutex);
        auto it = hc_by_ptr.find(a->data);
        if (it == hc_by_ptr.end()) return nullptr;
        const HcPackEntry& e = hc_entries[it->second];
        if (e.fmt == 0) return nullptr;
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] ||
            e.type != static_cast<int>(a->type)) return nullptr;
        return &e;
    }

    bool ensure_hc_pack(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data) return false;
        if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_Q8_0) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if (k != 256u || n < 4u || (n & 3u) != 0u) return false;
        const uint32_t n_embd = n >> 2;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        const uint64_t nb1 = a->nb[1];
        if (a->type == GGML_TYPE_BF16) {
            if (a->nb[0] != 2u || (nb1 & 15u) != 0u || (lo & 15u) != 0u) return false;
        } else {
            if (nb1 < 272u || ((lo | nb1) & 1u) != 0u) return false;
        }
        const size_t row_bytes = (a->type == GGML_TYPE_BF16) ? 512u : 272u;
        const uintptr_t hi = lo + static_cast<size_t>(n - 1u) * nb1 + row_bytes;

        {
            std::lock_guard<std::mutex> lk(hc_mutex);
            auto it = hc_by_ptr.find(a->data);
            if (it != hc_by_ptr.end()) {
                const auto& e = hc_entries[it->second];
                if (e.n == n && e.k == k && e.nb1 == nb1 && e.type == static_cast<int>(a->type)) {
                    return e.fmt != 0;
                }
                return false;
            }
            if (hc_total_bytes + static_cast<size_t>(n) * 512u > (2048ULL << 20)) return false;
        }

        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);

        if (a->type == GGML_TYPE_Q8_0) {
            const size_t data_bytes = static_cast<size_t>(n_embd) * 1088u;
            const size_t alloc_sz = (data_bytes + 4095u) & ~size_t(4095u);
            KfdAllocation alloc = runtime.alloc(alloc_sz, false);
            if (!alloc.va) return false;
            std::vector<uint8_t> tmp(data_bytes);
            for (uint32_t i0 = 0; i0 < n_embd; ++i0) {
                uint8_t* grp = tmp.data() + static_cast<size_t>(i0) * 1088u;
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint8_t* rp = src_base + static_cast<size_t>(i0 + r * n_embd) * nb1;
                    const uint32_t half_base = (r >= 2u) ? 544u : 0u;
                    const uint32_t sub_off   = (r & 1u) ? 8u : 0u;
                    uint16_t* sc_out = reinterpret_cast<uint16_t*>(grp + half_base + 512u + (r & 1u) * 16u);
                    for (uint32_t bi = 0; bi < 8u; ++bi) {
                        const uint8_t* blk = rp + static_cast<size_t>(bi) * 34u;
                        uint16_t d = 0;
                        std::memcpy(&d, blk, 2u);
                        sc_out[bi] = d;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            const uint32_t lane = bi * 4u + g;
                            std::memcpy(grp + half_base + lane * 16u + sub_off, blk + 2u + g * 8u, 8u);
                        }
                    }
                }
            }
            uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
            nt_memcpy_to_gtt(dst_base, tmp.data(), data_bytes);
#if defined(__x86_64__) && defined(__AVX2__)
            for (size_t off_c = data_bytes & ~size_t(127u); off_c < data_bytes; off_c += 64u) {
                _mm_clflush(dst_base + off_c);
            }
            _mm_clflush(dst_base);
            _mm_clflush(dst_base + data_bytes - 1u);
            _mm_sfence();
#endif
            {
                std::lock_guard<std::mutex> lk(hc_mutex);
                if (hc_by_ptr.find(a->data) != hc_by_ptr.end()) {
                    runtime.release(alloc);
                    return false;
                }
                HcPackEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 2;
                e.alloc = alloc;
                e.ptr = dst_base;
                e.pack_bytes = data_bytes;
                hc_total_bytes += data_bytes;
                hc_entries.push_back(e);
                rebuild_hc_index_locked();
                ++zip_epoch;
            }
            created_any = true;
            return true;
        }

        // BF16 -> 4-row per-lane interleaved ZipBF16-4 (1536B/group, 3 x 512B b128!)
        uint64_t hist[256] = {};
        for (uint32_t r = 0; r < n; ++r) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < 256u; ++c) ++hist[(row[c] >> 7) & 0xffu];
        }
        uint32_t order[256];
        for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
        std::partial_sort(order, order + 15, order + 256,
                          [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        uint8_t exp2code[256];
        std::memset(exp2code, 15, sizeof(exp2code));
        uint32_t pal_bits[16] = {};
        for (uint32_t i = 0; i < 15u; ++i) {
            exp2code[order[i]] = static_cast<uint8_t>(i);
            pal_bits[i] = order[i] << 23;
        }
        pal_bits[15] = 0u;

        struct EscItemHc { uint32_t col; uint32_t f32_bits; };
        const size_t data_bytes = static_cast<size_t>(n_embd) * 1536u;
        std::vector<uint8_t> payload(256u + data_bytes, 0u);
        std::memcpy(payload.data(), pal_bits, sizeof(pal_bits));
        std::vector<uint32_t> row_esc_cnt(n, 0u);
        std::vector<EscItemHc> all_escs;
        all_escs.reserve(static_cast<size_t>(n));

        for (uint32_t i0 = 0; i0 < n_embd; ++i0) {
            uint8_t* grp = payload.data() + 256u + static_cast<size_t>(i0) * 1536u;
            const uint16_t* rows[4];
            for (uint32_t r = 0; r < 4u; ++r) {
                rows[r] = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(i0 + r * n_embd) * nb1);
            }
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t half_base = (r >= 2u) ? 768u : 0u;
                const uint32_t sub_sm    = (r & 1u) ? 8u : 0u;
                const uint32_t sub_ex    = (r & 1u) ? 4u : 0u;
                const uint16_t* rp = rows[r];
                uint32_t rcnt = 0u;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint8_t* sm_out = grp + half_base + lane * 16u + sub_sm;
                    uint8_t* ex_out = grp + half_base + 512u + lane * 8u + sub_ex;
                    const uint32_t c0 = lane * 8u;
                    for (uint32_t j = 0; j < 8u; j += 2u) {
                        const uint16_t w0 = rp[c0 + j];
                        const uint16_t w1 = rp[c0 + j + 1u];
                        const uint8_t k0 = exp2code[(w0 >> 7) & 0xffu];
                        const uint8_t k1 = exp2code[(w1 >> 7) & 0xffu];
                        ex_out[j >> 1] = static_cast<uint8_t>(k0 | (k1 << 4));
                        if (__builtin_expect(k0 != 15u, 1)) {
                            sm_out[j] = static_cast<uint8_t>((w0 & 0x7fu) | ((w0 >> 8) & 0x80u));
                        } else {
                            sm_out[j] = 0u;
                            all_escs.push_back({c0 + j, static_cast<uint32_t>(w0) << 16});
                            ++rcnt;
                        }
                        if (__builtin_expect(k1 != 15u, 1)) {
                            sm_out[j + 1u] = static_cast<uint8_t>((w1 & 0x7fu) | ((w1 >> 8) & 0x80u));
                        } else {
                            sm_out[j + 1u] = 0u;
                            all_escs.push_back({c0 + j + 1u, static_cast<uint32_t>(w1) << 16});
                            ++rcnt;
                        }
                    }
                }
                row_esc_cnt[i0 * 4u + r] = rcnt;
            }
        }

        const size_t orig_bytes = static_cast<size_t>(n) * 512u;
        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t final_bytes = 256u + data_bytes;
        if (!all_escs.empty()) {
            esc_off_byte = (256u + data_bytes + 63u) & ~size_t(63u);
            esc_dat_byte = (esc_off_byte + static_cast<size_t>(n + 1u) * 4u + 63u) & ~size_t(63u);
            final_bytes = esc_dat_byte + all_escs.size() * sizeof(EscItemHc);
        }
        if (final_bytes > (orig_bytes * 90ULL) / 100ULL) {
            std::lock_guard<std::mutex> lk(hc_mutex);
            if (hc_by_ptr.find(a->data) == hc_by_ptr.end()) {
                HcPackEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 0;
                hc_entries.push_back(e);
                rebuild_hc_index_locked();
            }
            return false;
        }
        const size_t alloc_sz = (final_bytes + 4095u) & ~size_t(4095u);
        KfdAllocation alloc = runtime.alloc(alloc_sz, false);
        if (!alloc.va) return false;
        uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
        nt_memcpy_to_gtt(dst_base, payload.data(), 256u + data_bytes);
#if defined(__x86_64__) && defined(__AVX2__)
        for (size_t off_c = (256u + data_bytes) & ~size_t(127u); off_c < 256u + data_bytes; off_c += 64u) {
            _mm_clflush(dst_base + off_c);
        }
        for (size_t off_c = 0; off_c < 256u; off_c += 64u) _mm_clflush(dst_base + off_c);
#endif
        if (!all_escs.empty()) {
            uint32_t* eoff = reinterpret_cast<uint32_t*>(dst_base + esc_off_byte);
            uint32_t acc = 0;
            for (uint32_t r = 0; r < n; ++r) { eoff[r] = acc; acc += row_esc_cnt[r]; }
            eoff[n] = acc;
            nt_memcpy_to_gtt(dst_base + esc_dat_byte, all_escs.data(), all_escs.size() * sizeof(EscItemHc));
#if defined(__x86_64__) && defined(__AVX2__)
            for (size_t off_c = 0; off_c < static_cast<size_t>(n + 1u) * 4u; off_c += 64u) {
                _mm_clflush(dst_base + esc_off_byte + off_c);
            }
            for (size_t off_c = 0; off_c < all_escs.size() * sizeof(EscItemHc); off_c += 64u) {
                _mm_clflush(dst_base + esc_dat_byte + off_c);
            }
#endif
        }
#if defined(__x86_64__) && defined(__AVX2__)
        _mm_sfence();
#endif
        {
            std::lock_guard<std::mutex> lk(hc_mutex);
            if (hc_by_ptr.find(a->data) != hc_by_ptr.end()) {
                runtime.release(alloc);
                return false;
            }
            HcPackEntry e{};
            e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
            e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
            e.fmt = 1;
            e.alloc = alloc;
            e.ptr = dst_base;
            e.esc_off_byte = esc_off_byte;
            e.esc_dat_byte = esc_dat_byte;
            e.pack_bytes = final_bytes;
            hc_total_bytes += final_bytes;
            hc_entries.push_back(e);
            rebuild_hc_index_locked();
            ++zip_epoch;
        }
        created_any = true;
        return true;
    }

    const ZipEntry* find_zip(const ggml_tensor* a) {
        if (!a || !a->data) return nullptr;
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return nullptr;
        const ZipEntry& e = zip_entries[it->second];
        if (e.fmt == 0) return nullptr;
        if (e.n != static_cast<uint32_t>(a->ne[1]) ||
            e.k != static_cast<uint32_t>(a->ne[0]) ||
            e.nb1 != a->nb[1] ||
            e.type != static_cast<int>(a->type)) return nullptr;
        return &e;
    }

    bool ensure_zip_bf16(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_BF16) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint64_t ne = static_cast<uint64_t>(n) * k;
        if (ne < 1048576ULL || (k & 255u) != 0u || a->nb[0] != 2u || (a->nb[1] & 15u) != 0u) return false;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        if ((lo & 15u) != 0u) return false;
        const size_t orig_bytes = static_cast<size_t>(ne) * 2u;
        const uintptr_t hi = lo + (n > 0 ? (static_cast<size_t>(n - 1u) * a->nb[1] + static_cast<size_t>(k) * 2u) : 0u);

        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const auto& e = zip_entries[it->second];
                if (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(a->type)) {
                    return e.fmt != 0;
                }
                return false; // different view at same address: skip safely
            }
            static const size_t max_zip_bytes = []() -> size_t {
                const char* e = std::getenv("GGML_KFD_ZIP_MAX_MB");
                if (e && e[0]) return static_cast<size_t>(std::strtoull(e, nullptr, 10)) << 20;
                return size_t(8192) << 20; // 8 GiB safety cap
            }();
            if (zip_total_bytes + (orig_bytes * 3u) / 4u > max_zip_bytes) return false;
        }

        const uint8_t* src_base = static_cast<const uint8_t*>(a->data);
        const uint64_t nb1 = a->nb[1];

        // Pass 1: Fast exponent histogram (sample rows if very large)
        uint64_t hist[256] = {};
        const uint32_t row_step = (ne >= 4194304ULL && n >= 64u) ? 8u : 1u;
        uint64_t sampled = 0;
        for (uint32_t r = 0; r < n; r += row_step) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
            for (uint32_t c = 0; c < k; ++c) {
                ++hist[(row[c] >> 7) & 0xffu];
            }
            sampled += k;
        }
        uint32_t order[256];
        for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
        std::partial_sort(order, order + 15, order + 256,
                          [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
        uint64_t top15_cnt = 0;
        for (uint32_t i = 0; i < 15u; ++i) top15_cnt += hist[order[i]];

        auto cache_incompressible = [&]() {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) == zip_by_ptr.end()) {
                ZipEntry e{};
                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                e.fmt = 0; e.orig_bytes = orig_bytes;
                zip_entries.push_back(e);
                rebuild_zip_index_locked();
            }
        };

        // Zip mode selection: auto (0) picks ZipBF16-3 (352B 32B-aligned tile + 1-byte raw_exp, ~11.15 b/w = 69.7%)
        // for long-K concentrated BF16 matrices (k >= 4096, Top-7 >= 98.0%, final <= 71.5%) where pipelining hides
        // escape-table latency and beats ZipBF16-4 + NT; otherwise falls back cleanly to ZipBF16-4 + NT (75.2%).
        static const int zip_mode_env = []() -> int {
            const char* e = std::getenv("GGML_KFD_ZIP_MODE");
            if (!e || !e[0]) return 0;
            if (e[0] == '3') return 3;
            if (e[0] == '4') return 4;
            return 0;
        }();
        static const int w7_zip3_exp = []() -> int {
            if (std::getenv("GGML_KFD_NO_W7_ZIP3") != nullptr) return 0;
            return 2; // Wave-7B default ON: Contiguous-Row ZipBF16-3 (fmt=3) on k>=2048, n>=2048
        }();
        uint64_t top7_cnt = 0;
        for (uint32_t i = 0; i < 7u; ++i) top7_cnt += hist[order[i]];
        const bool w7_try_zip3 = (w7_zip3_exp > 0) && (k >= 2048u && k <= 32768u) && (n >= 2048u) &&
            (top7_cnt * 1000ULL >= sampled * 920ULL);
        const bool try_zip3 = (k <= 32768u) &&
            ((zip_mode_env == 3) ||
             (zip_mode_env == 0 && ((k >= 4096u && top7_cnt * 1000ULL >= sampled * 980ULL) || w7_try_zip3)));

        if (try_zip3) {
            uint8_t exp2code3[256];
            std::memset(exp2code3, 7, sizeof(exp2code3));
            uint32_t pal_bits3[8] = {};
            for (uint32_t i = 0; i < 7u; ++i) {
                exp2code3[order[i]] = static_cast<uint8_t>(i);
                pal_bits3[i] = order[i] << 23;
            }
            pal_bits3[7] = 0u;

            const uint32_t ntiles = k >> 8;
            const uint64_t row_stride3 = static_cast<uint64_t>(ntiles) * 352u;
            const size_t data_bytes3 = static_cast<size_t>(n) * static_cast<size_t>(row_stride3);
            const size_t max_allowed3 = (orig_bytes * ((zip_mode_env == 3 || w7_try_zip3) ? 735ULL : 715ULL)) / 1000ULL;

            // WAVE-7B Contiguous-Row ZipBF16-3 (fmt=3): [tiles][rel_off][esc_bytes] per row in ONE 32B-aligned DRAM burst!
            if (w7_zip3_exp == 2 && zip_mode_env == 0 && ntiles <= 31u) {
                const uint32_t rel_pad = ((ntiles + 1u) * 2u + 15u) & ~15u;
                const size_t rows_start = (256u + static_cast<size_t>(n) * 4u + 63u) & ~size_t(63u);
                const uint32_t n_threads3c = (ne >= 1048576ULL)
                    ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u))
                    : 1u;
                std::vector<uint32_t> row_len32(n, 0u);
                std::vector<std::vector<uint8_t>> thr_bufs(n_threads3c);
                std::vector<uint64_t> thr_escs_cnt(n_threads3c, 0ULL);

                auto encode_range3c = [&](uint32_t tid, uint32_t r_beg, uint32_t r_end) {
                    auto& out_b = thr_bufs[tid];
                    const size_t est_row = static_cast<size_t>(row_stride3) + rel_pad + static_cast<size_t>(k >> 4) + 32u;
                    out_b.reserve(static_cast<size_t>(r_end - r_beg) * est_row);
                    std::vector<uint8_t> r_escs;
                    r_escs.reserve(static_cast<size_t>(k >> 3));
                    std::vector<uint16_t> rel_r(ntiles + 1u);
                    uint64_t my_esc_tot = 0;
                    for (uint32_t r = r_beg; r < r_end; ++r) {
                        const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
                        const size_t base_pos = out_b.size();
                        out_b.resize(base_pos + static_cast<size_t>(row_stride3) + rel_pad, 0u);
                        r_escs.clear();
                        uint32_t rcnt = 0;
                        for (uint32_t t = 0; t < ntiles; ++t) {
                            const uint16_t* st = srow + (t << 8);
                            uint8_t* sm_out = out_b.data() + base_pos + static_cast<size_t>(t) * 352u;
                            uint8_t* ex_out = sm_out + 256u;
                            rel_r[t] = static_cast<uint16_t>(rcnt);
                            uint8_t codes[256];
                            bool any_esc = false;
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint32_t ex24 = 0u;
                                const uint32_t base = l << 3;
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const uint16_t w = st[base + j];
                                    const uint8_t c = exp2code3[(w >> 7) & 0xffu];
                                    codes[base + j] = c;
                                    ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                    sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                    if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                }
                                ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                            }
                            if (any_esc) {
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    for (uint32_t l = 0; l < 32u; ++l) {
                                        const uint32_t idx = (l << 3) + j;
                                        if (__builtin_expect(codes[idx] == 7u, 0)) {
                                            r_escs.push_back(static_cast<uint8_t>((st[idx] >> 7) & 0xffu));
                                            ++rcnt;
                                        }
                                    }
                                }
                            }
                        }
                        rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                        std::memcpy(out_b.data() + base_pos + static_cast<size_t>(row_stride3),
                                    rel_r.data(), static_cast<size_t>(ntiles + 1u) * sizeof(uint16_t));
                        const size_t row_bytes_pad = (static_cast<size_t>(row_stride3) + rel_pad + rcnt + 31u) & ~size_t(31u);
                        out_b.resize(base_pos + row_bytes_pad, 0u);
                        if (rcnt > 0) {
                            std::memcpy(out_b.data() + base_pos + static_cast<size_t>(row_stride3) + rel_pad,
                                        r_escs.data(), rcnt);
                        }
                        row_len32[r] = static_cast<uint32_t>(row_bytes_pad >> 5);
                        my_esc_tot += rcnt;
                    }
                    thr_escs_cnt[tid] = my_esc_tot;
                };

                if (n_threads3c <= 1u) {
                    encode_range3c(0, 0, n);
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads3c - 1u);
                    const uint32_t chunk = (n + n_threads3c - 1u) / n_threads3c;
                    for (uint32_t t = 1u; t < n_threads3c; ++t) {
                        const uint32_t rb = std::min(n, t * chunk);
                        const uint32_t re = std::min(n, rb + chunk);
                        workers.emplace_back(encode_range3c, t, rb, re);
                    }
                    encode_range3c(0, 0, std::min(n, chunk));
                    for (auto& w : workers) w.join();
                }

                size_t total_row_bytes = 0;
                uint64_t total_esc3c = 0;
                for (uint32_t t = 0; t < n_threads3c; ++t) {
                    total_row_bytes += thr_bufs[t].size();
                    total_esc3c += thr_escs_cnt[t];
                }
                const size_t final_bytes3c = rows_start + total_row_bytes + 64u;
                if (final_bytes3c <= max_allowed3) {
                    const size_t exact_sz = (final_bytes3c + 4095u) & ~size_t(4095u);
                    KfdAllocation alloc3c = runtime.alloc(exact_sz, false);
                    if (alloc3c.va) {
                        uint8_t* dst3c = static_cast<uint8_t*>(runtime.address(alloc3c));
                        uint8_t hdr3c[256] = {};
                        std::memcpy(hdr3c, pal_bits3, sizeof(pal_bits3));
                        nt_memcpy_to_gtt(dst3c, hdr3c, 256);
                        uint32_t* roff = reinterpret_cast<uint32_t*>(dst3c + 256u);
                        uint32_t cur32 = static_cast<uint32_t>(rows_start >> 5);
                        for (uint32_t r = 0; r < n; ++r) {
                            roff[r] = cur32;
                            cur32 += row_len32[r];
                        }
                        size_t dst_pos = rows_start;
                        for (uint32_t t = 0; t < n_threads3c; ++t) {
                            if (!thr_bufs[t].empty()) {
                                uint8_t* dp = dst3c + dst_pos;
                                const size_t nb = thr_bufs[t].size();
                                nt_memcpy_to_gtt(dp, thr_bufs[t].data(), nb);
#if defined(__x86_64__) && defined(__AVX2__)
                                _mm_clflush(dp);
                                for (size_t off_c = nb & ~size_t(127u); off_c < nb; off_c += 64u) _mm_clflush(dp + off_c);
                                _mm_clflush(dp + nb - 1u);
#endif
                                dst_pos += nb;
                            }
                        }
#if defined(__x86_64__) && defined(__AVX2__)
                        for (size_t off_c = 0; off_c < rows_start; off_c += 64u) _mm_clflush(dst3c + off_c);
                        _mm_sfence();
#endif
                        static const bool zip_log3c = std::getenv("GGML_KFD_ZIP_LOG") != nullptr;
                        if (zip_log3c) {
                            std::fprintf(stderr, "[kfd-zip3c] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f%%, esc=%llu = %.3f%%)\n",
                                         k, n, orig_bytes / 1e6, final_bytes3c / 1e6,
                                         100.0 * double(final_bytes3c) / double(orig_bytes),
                                         static_cast<unsigned long long>(total_esc3c),
                                         100.0 * double(total_esc3c) / double(ne));
                        }
                        {
                            std::lock_guard<std::mutex> lk(zip_mutex);
                            if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) {
                                runtime.release(alloc3c);
                                return false;
                            }
                            ZipEntry e{};
                            e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                            e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                            e.fmt = 3;
                            e.alloc = alloc3c;
                            e.ptr = dst3c;
                            e.row_stride = row_stride3;
                            e.esc_off_byte = 256u;
                            e.esc_dat_byte = rel_pad;
                            e.orig_bytes = orig_bytes;
                            e.zip_bytes = final_bytes3c;
                            zip_total_bytes += final_bytes3c;
                            zip_entries.push_back(e);
                            rebuild_zip_index_locked();
                            ++zip_epoch;
                        }
                        created_any = true;
                        return true;
                    }
                }
            }
            const size_t esc_off_byte3 = (256u + data_bytes3 + 63u) & ~size_t(63u);
            const size_t meta_bytes3 = static_cast<size_t>(n) * 4u + static_cast<size_t>(n) * static_cast<size_t>(ntiles + 1u) * 2u;
            const size_t esc_dat_byte3 = (esc_off_byte3 + meta_bytes3 + 63u) & ~size_t(63u);

            if (esc_dat_byte3 + 64u < max_allowed3) {
                const uint64_t est_esc3 = ((sampled - top7_cnt) * ne) / std::max<uint64_t>(sampled, 1ULL);
                size_t alloc_bytes3 = esc_dat_byte3 + static_cast<size_t>(est_esc3 + (est_esc3 >> 2) + 16384ULL);
                if (alloc_bytes3 > max_allowed3) alloc_bytes3 = max_allowed3;
                alloc_bytes3 = (alloc_bytes3 + 4095u) & ~size_t(4095u);

                KfdAllocation alloc3 = runtime.alloc(alloc_bytes3, false);
                if (alloc3.va) {
                    uint8_t* dst3 = static_cast<uint8_t*>(runtime.address(alloc3));
                    uint8_t hdr3[256] = {};
                    std::memcpy(hdr3, pal_bits3, sizeof(pal_bits3));
                    nt_memcpy_to_gtt(dst3, hdr3, 256);
#if defined(__x86_64__) && defined(__AVX2__)
                    for (size_t off_c = 0; off_c < 256; off_c += 64) _mm_clflush(dst3 + off_c);
#endif
                    const uint32_t n_threads3 = (ne >= 1048576ULL)
                        ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u))
                        : 1u;
                    std::vector<uint32_t> row_esc_cnt3(n, 0u);
                    std::vector<uint16_t> tile_rel3(static_cast<size_t>(n) * static_cast<size_t>(ntiles + 1u), 0u);
                    std::vector<std::vector<uint8_t>> thr_escs3(n_threads3);

                    auto encode_range3 = [&](uint32_t tid, uint32_t r_beg, uint32_t r_end) {
                        auto& my_escs = thr_escs3[tid];
                        std::vector<uint8_t> row_buf(static_cast<size_t>(row_stride3));
                        for (uint32_t r = r_beg; r < r_end; ++r) {
                            const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
                            uint8_t* drow = dst3 + 256u + static_cast<size_t>(r) * static_cast<size_t>(row_stride3);
                            uint16_t* rel_r = tile_rel3.data() + static_cast<size_t>(r) * static_cast<size_t>(ntiles + 1u);
                            uint32_t rcnt = 0;
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                const uint16_t* st = srow + (t << 8);
                                uint8_t* sm_out = row_buf.data() + static_cast<size_t>(t) * 352u;
                                uint8_t* ex_out = sm_out + 256u;
                                rel_r[t] = static_cast<uint16_t>(rcnt);
                                uint8_t codes[256];
                                bool any_esc = false;
                                for (uint32_t l = 0; l < 32u; ++l) {
                                    uint32_t ex24 = 0u;
                                    const uint32_t base = l << 3;
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        const uint16_t w = st[base + j];
                                        const uint8_t c = exp2code3[(w >> 7) & 0xffu];
                                        codes[base + j] = c;
                                        ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                        sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                        if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                    }
                                    ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                    ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                    ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                                }
                                if (any_esc) {
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        for (uint32_t l = 0; l < 32u; ++l) {
                                            const uint32_t idx = (l << 3) + j;
                                            if (__builtin_expect(codes[idx] == 7u, 0)) {
                                                my_escs.push_back(static_cast<uint8_t>((st[idx] >> 7) & 0xffu));
                                                ++rcnt;
                                            }
                                        }
                                    }
                                }
                            }
                            rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                            nt_memcpy_to_gtt(drow, row_buf.data(), static_cast<size_t>(row_stride3));
#if defined(__x86_64__) && defined(__AVX2__)
                            const size_t head = (32u - (reinterpret_cast<uintptr_t>(drow) & 31u)) & 31u;
                            if (head) _mm_clflush(drow);
                            const size_t rem = static_cast<size_t>(row_stride3) - head;
                            const size_t n128 = rem & ~size_t(127u);
                            for (size_t off_c = head + n128; off_c < static_cast<size_t>(row_stride3); off_c += 64) {
                                _mm_clflush(drow + off_c);
                            }
                            if (static_cast<size_t>(row_stride3) > 0u) {
                                _mm_clflush(drow + static_cast<size_t>(row_stride3) - 1u);
                            }
#endif
                            row_esc_cnt3[r] = rcnt;
                        }
                    };

                    if (n_threads3 <= 1u) {
                        encode_range3(0, 0, n);
                    } else {
                        std::vector<std::thread> workers;
                        workers.reserve(n_threads3 - 1u);
                        const uint32_t chunk = (n + n_threads3 - 1u) / n_threads3;
                        for (uint32_t t = 1u; t < n_threads3; ++t) {
                            const uint32_t rb = std::min(n, t * chunk);
                            const uint32_t re = std::min(n, rb + chunk);
                            workers.emplace_back(encode_range3, t, rb, re);
                        }
                        encode_range3(0, 0, std::min(n, chunk));
                        for (auto& w : workers) w.join();
                    }

                    uint64_t total_esc3 = 0;
                    for (uint32_t t = 0; t < n_threads3; ++t) total_esc3 += thr_escs3[t].size();
                    const size_t final_bytes3 = esc_dat_byte3 + static_cast<size_t>(total_esc3) + 64u;
                    if (final_bytes3 <= max_allowed3) {
                        if (final_bytes3 > alloc3.size) {
                            const size_t exact_sz = (final_bytes3 + 4095u) & ~size_t(4095u);
                            KfdAllocation alloc_r = runtime.alloc(exact_sz, false);
                            if (!alloc_r.va) {
                                runtime.release(alloc3);
                                alloc3 = {};
                            } else {
                                uint8_t* dst_r = static_cast<uint8_t*>(runtime.address(alloc_r));
                                nt_memcpy_to_gtt(dst_r, dst3, 256u + data_bytes3);
#if defined(__x86_64__) && defined(__AVX2__)
                                const size_t tot_copy = 256u + data_bytes3;
                                for (size_t off_c = tot_copy & ~size_t(127u); off_c < tot_copy; off_c += 64) _mm_clflush(dst_r + off_c);
                                _mm_clflush(dst_r + tot_copy - 1u);
#endif
                                runtime.release(alloc3);
                                alloc3 = alloc_r;
                                dst3 = dst_r;
                            }
                        }
                        if (alloc3.va) {
                            uint32_t* row_ebase = reinterpret_cast<uint32_t*>(dst3 + esc_off_byte3);
                            uint32_t acc = 0;
                            for (uint32_t r = 0; r < n; ++r) {
                                row_ebase[r] = acc;
                                acc += row_esc_cnt3[r];
                            }
                            uint8_t* rel_dst = dst3 + esc_off_byte3 + static_cast<size_t>(n) * 4u;
                            const size_t rel_bytes = tile_rel3.size() * sizeof(uint16_t);
                            nt_memcpy_to_gtt(rel_dst, tile_rel3.data(), rel_bytes);
                            uint8_t* edat3 = dst3 + esc_dat_byte3;
                            size_t pos3 = 0;
                            for (uint32_t t = 0; t < n_threads3; ++t) {
                                if (!thr_escs3[t].empty()) {
                                    nt_memcpy_to_gtt(edat3 + pos3, thr_escs3[t].data(), thr_escs3[t].size());
                                    pos3 += thr_escs3[t].size();
                                }
                            }
#if defined(__x86_64__) && defined(__AVX2__)
                            for (size_t off_c = 0; off_c < meta_bytes3; off_c += 64) _mm_clflush(dst3 + esc_off_byte3 + off_c);
                            for (size_t off_c = 0; off_c < static_cast<size_t>(total_esc3) + 64u; off_c += 64) _mm_clflush(dst3 + esc_dat_byte3 + off_c);
                            _mm_sfence();
#endif
                            static const bool zip_log3 = std::getenv("GGML_KFD_ZIP_LOG") != nullptr;
                            if (zip_log3) {
                                std::fprintf(stderr, "[kfd-zip3] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f%%, esc=%llu = %.3f%%)\n",
                                             k, n, orig_bytes / 1e6, final_bytes3 / 1e6,
                                             100.0 * double(final_bytes3) / double(orig_bytes),
                                             static_cast<unsigned long long>(total_esc3),
                                             100.0 * double(total_esc3) / double(ne));
                            }
                            {
                                std::lock_guard<std::mutex> lk(zip_mutex);
                                if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) {
                                    runtime.release(alloc3);
                                    return false;
                                }
                                ZipEntry e{};
                                e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                                e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
                                e.fmt = 2;
                                e.alloc = alloc3;
                                e.ptr = dst3;
                                e.row_stride = row_stride3;
                                e.esc_off_byte = esc_off_byte3;
                                e.esc_dat_byte = esc_dat_byte3;
                                e.orig_bytes = orig_bytes;
                                e.zip_bytes = alloc3.size;
                                zip_total_bytes += alloc3.size;
                                zip_entries.push_back(e);
                                rebuild_zip_index_locked();
                                ++zip_epoch;
                            }
                            created_any = true;
                            return true;
                        }
                    } else {
                        runtime.release(alloc3);
                    }
                }
            }
            if (zip_mode_env == 3) {
                cache_incompressible();
                return false;
            }
        }

        // Require >= 97% in top-15 on sample (even 98.5% -> 12 + 0.015*64 = 12.96 bits = 81% of 16 bits)
        if (top15_cnt * 100ULL < sampled * 97ULL) {
            cache_incompressible();
            return false;
        }

        uint8_t exp2code[256];
        std::memset(exp2code, 15, sizeof(exp2code));
        uint32_t pal_bits[16] = {};
        for (uint32_t i = 0; i < 15u; ++i) {
            exp2code[order[i]] = static_cast<uint8_t>(i);
            pal_bits[i] = order[i] << 23;
        }
        pal_bits[15] = 0u;

        const uint64_t row_stride = static_cast<uint64_t>(k) + static_cast<uint64_t>(k >> 1);
        const size_t data_bytes = static_cast<size_t>(n) * static_cast<size_t>(row_stride);
        const size_t max_allowed = (orig_bytes * 82ULL) / 100ULL;
        const size_t esc_off_byte_cand = (256u + data_bytes + 63u) & ~size_t(63u);
        const size_t esc_dat_byte_cand = (esc_off_byte_cand + static_cast<size_t>(n + 1u) * 4u + 63u) & ~size_t(63u);
        if (esc_dat_byte_cand >= max_allowed) {
            cache_incompressible();
            return false;
        }

        // Estimate escapes with generous headroom (still bounded by max_allowed)
        const uint64_t est_esc = ((sampled - top15_cnt) * ne) / std::max<uint64_t>(sampled, 1ULL);
        size_t alloc_bytes = esc_dat_byte_cand + static_cast<size_t>(est_esc * 2ULL + 8192ULL) * 8u;
        if (alloc_bytes > max_allowed) alloc_bytes = max_allowed;
        alloc_bytes = (alloc_bytes + 4095u) & ~size_t(4095u);

        KfdAllocation alloc = runtime.alloc(alloc_bytes, false);
        if (!alloc.va) return false;
        uint8_t* dst_base = static_cast<uint8_t*>(runtime.address(alloc));
        uint8_t hdr_tmp[256] = {};
        std::memcpy(hdr_tmp, pal_bits, sizeof(pal_bits));
        nt_memcpy_to_gtt(dst_base, hdr_tmp, 256);
#if defined(__x86_64__) && defined(__AVX2__)
        for (size_t off_c = 0; off_c < 256; off_c += 64) _mm_clflush(dst_base + off_c);
#endif

        // Pass 2: Parallel row encoding into dst_base + 256
        struct EscItem { uint32_t col; uint32_t fbits; };
        const uint32_t n_threads = (ne >= 1048576ULL)
            ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency() / 2u))
            : 1u;
        std::vector<uint32_t> row_esc_cnt(n, 0u);
        std::vector<std::vector<EscItem>> thr_escs(n_threads);

        auto encode_range = [&](uint32_t tid, uint32_t r_beg, uint32_t r_end) {
            auto& my_escs = thr_escs[tid];
            std::vector<uint8_t> row_buf(static_cast<size_t>(row_stride));
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<size_t>(r) * nb1);
                uint8_t* drow = dst_base + 256u + static_cast<size_t>(r) * static_cast<size_t>(row_stride);
                uint32_t rcnt = 0;
                const uint32_t ntiles = k >> 8;
                for (uint32_t t = 0; t < ntiles; ++t) {
                    const uint16_t* st = srow + (t << 8);
                    uint8_t* sm_out = row_buf.data() + static_cast<size_t>(t) * 384u;
                    uint8_t* ex_out = sm_out + 256u;
                    const uint32_t col_base = t << 8;
                    for (uint32_t j = 0; j < 256u; j += 2u) {
                        const uint16_t w0 = st[j];
                        const uint16_t w1 = st[j + 1u];
                        const uint8_t c0 = exp2code[(w0 >> 7) & 0xffu];
                        const uint8_t c1 = exp2code[(w1 >> 7) & 0xffu];
                        ex_out[j >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
                        if (__builtin_expect(c0 != 15u, 1)) {
                            sm_out[j] = static_cast<uint8_t>((w0 & 0x7fu) | ((w0 >> 8) & 0x80u));
                        } else {
                            sm_out[j] = 0u;
                            my_escs.push_back({col_base + j, static_cast<uint32_t>(w0) << 16});
                            ++rcnt;
                        }
                        if (__builtin_expect(c1 != 15u, 1)) {
                            sm_out[j + 1u] = static_cast<uint8_t>((w1 & 0x7fu) | ((w1 >> 8) & 0x80u));
                        } else {
                            sm_out[j + 1u] = 0u;
                            my_escs.push_back({col_base + j + 1u, static_cast<uint32_t>(w1) << 16});
                            ++rcnt;
                        }
                    }
                }
                nt_memcpy_to_gtt(drow, row_buf.data(), static_cast<size_t>(row_stride));
                row_esc_cnt[r] = rcnt;
            }
        };

        if (n_threads <= 1u) {
            encode_range(0, 0, n);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_threads - 1u);
            const uint32_t chunk = (n + n_threads - 1u) / n_threads;
            for (uint32_t t = 1u; t < n_threads; ++t) {
                const uint32_t rb = std::min(n, t * chunk);
                const uint32_t re = std::min(n, rb + chunk);
                workers.emplace_back(encode_range, t, rb, re);
            }
            encode_range(0, 0, std::min(n, chunk));
            for (auto& w : workers) w.join();
        }

        uint64_t total_esc = 0;
        for (uint32_t t = 0; t < n_threads; ++t) total_esc += thr_escs[t].size();

        uint64_t esc_off_byte = 0;
        uint64_t esc_dat_byte = 0;
        size_t final_bytes = 256u + data_bytes;
        if (total_esc > 0) {
            esc_off_byte = esc_off_byte_cand;
            esc_dat_byte = esc_dat_byte_cand;
            final_bytes = esc_dat_byte + static_cast<size_t>(total_esc) * 8u;
            if (final_bytes > max_allowed) {
                runtime.release(alloc);
                cache_incompressible();
                return false;
            }
            if (final_bytes > alloc.size) {
                const size_t exact_sz = (final_bytes + 4095u) & ~size_t(4095u);
                KfdAllocation alloc2 = runtime.alloc(exact_sz, false);
                if (!alloc2.va) {
                    runtime.release(alloc);
                    return false;
                }
                uint8_t* dst2 = static_cast<uint8_t*>(runtime.address(alloc2));
                nt_memcpy_to_gtt(dst2, dst_base, 256u + data_bytes);
                runtime.release(alloc);
                alloc = alloc2;
                dst_base = dst2;
            }
            uint32_t* eoff = reinterpret_cast<uint32_t*>(dst_base + esc_off_byte);
            uint32_t acc = 0;
            for (uint32_t r = 0; r < n; ++r) {
                eoff[r] = acc;
                acc += row_esc_cnt[r];
            }
            eoff[n] = acc;
            EscItem* edat = reinterpret_cast<EscItem*>(dst_base + esc_dat_byte);
            size_t pos = 0;
            for (uint32_t t = 0; t < n_threads; ++t) {
                if (!thr_escs[t].empty()) {
                    nt_memcpy_to_gtt(edat + pos, thr_escs[t].data(), thr_escs[t].size() * sizeof(EscItem));
                    pos += thr_escs[t].size();
                }
            }
#if defined(__x86_64__) && defined(__AVX2__)
            for (size_t off_c = 0; off_c < static_cast<size_t>(n + 1u) * 4u; off_c += 64) {
                _mm_clflush(dst_base + esc_off_byte + off_c);
            }
            for (size_t off_c = 0; off_c < static_cast<size_t>(total_esc) * sizeof(EscItem); off_c += 64) {
                _mm_clflush(dst_base + esc_dat_byte + off_c);
            }
            _mm_sfence();
#endif
        }

        static const bool zip_log = std::getenv("GGML_KFD_ZIP_LOG") != nullptr;
        if (zip_log) {
            std::fprintf(stderr, "[kfd-zip] BF16 %ux%u: %.2f MB -> %.2f MB (%.2f%%, esc=%llu = %.4f%%)\n",
                         k, n, orig_bytes / 1e6, final_bytes / 1e6,
                         100.0 * double(final_bytes) / double(orig_bytes),
                         static_cast<unsigned long long>(total_esc),
                         100.0 * double(total_esc) / double(ne));
        }

        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            if (zip_by_ptr.find(a->data) != zip_by_ptr.end()) {
                runtime.release(alloc);
                return false;
            }
            ZipEntry e{};
            e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
            e.n = n; e.k = k; e.nb1 = nb1; e.type = static_cast<int>(a->type);
            e.fmt = 1;
            e.alloc = alloc;
            e.ptr = dst_base;
            e.row_stride = row_stride;
            e.esc_off_byte = esc_off_byte;
            e.esc_dat_byte = esc_dat_byte;
            e.orig_bytes = orig_bytes;
            e.zip_bytes = alloc.size;
            zip_total_bytes += alloc.size;
            zip_entries.push_back(e);
            rebuild_zip_index_locked();
            ++zip_epoch;
        }
        created_any = true;
        return true;
    }

    // Wave-6B Jackpot #1: Lossless 100% Bit-Exact BF16-in-F32 Router Compressor (ZipBF16-3 fmt=2 or plain BF16 fmt=3)
    // Verifies (w & 0xFFFF) == 0 on EVERY element of F32 router weight tensor; falls back cleanly to F32 if ANY bit is non-zero!
    const ZipEntry* find_f32_router_zip(const ggml_tensor* a) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return nullptr;
        if (a->nb[0] != 4u) return nullptr;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        std::lock_guard<std::mutex> lk(zip_mutex);
        auto it = zip_by_ptr.find(a->data);
        if (it == zip_by_ptr.end()) return nullptr;
        const ZipEntry& e = zip_entries[it->second];
        if (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(GGML_TYPE_F32) &&
            (e.fmt == 2 || e.fmt == 3)) {
            return &e;
        }
        return nullptr;
    }

    bool ensure_f32_router_zip(const ggml_tensor* a, bool& created_any) {
        if (!a || !a->data || a->type != GGML_TYPE_F32 || a->ne[2] != 1 || a->ne[3] != 1) return false;
        if (a->nb[0] != 4u) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        if (n < 8u || n > 256u || k < 256u || (k & 255u) != 0u || a->nb[1] != static_cast<uint64_t>(k) * 4u) return false;
        constexpr int rzip_mode = 2;

        {
            std::lock_guard<std::mutex> lk(zip_mutex);
            auto it = zip_by_ptr.find(a->data);
            if (it != zip_by_ptr.end()) {
                const ZipEntry& e = zip_entries[it->second];
                return (e.n == n && e.k == k && e.nb1 == a->nb[1] && e.type == static_cast<int>(GGML_TYPE_F32) &&
                        (e.fmt == 2 || e.fmt == 3));
            }
        }

        const uintptr_t lo = reinterpret_cast<uintptr_t>(a->data);
        const size_t orig_bytes = static_cast<size_t>(n) * static_cast<size_t>(a->nb[1]);
        const uintptr_t hi = lo + orig_bytes;
        const uint32_t* w32 = static_cast<const uint32_t*>(a->data);
        const size_t ne = static_cast<size_t>(n) * static_cast<size_t>(k);

        // Step 1: 100% lossless bit-exact verification: every F32 element must have low16 == 0!
        std::vector<uint16_t> bf16(ne);
        uint32_t hist[256] = {};
        for (size_t idx = 0; idx < ne; ++idx) {
            const uint32_t w = w32[idx];
            if (__builtin_expect((w & 0xffffu) != 0u, 0)) {
                std::lock_guard<std::mutex> lk(zip_mutex);
                if (zip_by_ptr.find(a->data) == zip_by_ptr.end()) {
                    ZipEntry e{};
                    e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                    e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
                    e.fmt = 0;
                    zip_entries.push_back(e);
                    rebuild_zip_index_locked();
                }
                return false;
            }
            const uint16_t b = static_cast<uint16_t>(w >> 16);
            bf16[idx] = b;
            ++hist[(b >> 7) & 0xffu];
        }

        // Step 2: Try exact ZipBF16-3 (fmt=2, ~11.1 b/w -> ~2.87x smaller than F32!) if rzip_mode == 2
        if (rzip_mode == 2) {
            uint32_t order[256];
            for (uint32_t i = 0; i < 256u; ++i) order[i] = i;
            std::partial_sort(order, order + 7, order + 256, [&](uint32_t x, uint32_t y) { return hist[x] > hist[y]; });
            uint64_t top7_cnt = 0;
            for (uint32_t i = 0; i < 7u; ++i) top7_cnt += hist[order[i]];
            if (top7_cnt * 1000ULL >= static_cast<uint64_t>(ne) * 900ULL) {
                uint8_t exp2code3[256];
                std::memset(exp2code3, 7, sizeof(exp2code3));
                uint32_t pal_bits3[8] = {};
                for (uint32_t i = 0; i < 7u; ++i) {
                    exp2code3[order[i]] = static_cast<uint8_t>(i);
                    pal_bits3[i] = order[i] << 23;
                }
                pal_bits3[7] = 0u;
                const uint32_t ntiles = k >> 8;
                const uint64_t row_stride3 = static_cast<uint64_t>(ntiles) * 352u;
                const size_t data_bytes3 = static_cast<size_t>(n) * static_cast<size_t>(row_stride3);
                const size_t esc_off_byte3 = (256u + data_bytes3 + 63u) & ~size_t(63u);
                const size_t meta_bytes3 = static_cast<size_t>(n) * 4u + static_cast<size_t>(n) * static_cast<size_t>(ntiles + 1u) * 2u;
                const size_t esc_dat_byte3 = (esc_off_byte3 + meta_bytes3 + 63u) & ~size_t(63u);
                const uint64_t exact_esc = static_cast<uint64_t>(ne) - top7_cnt;
                const size_t total_bytes3 = (esc_dat_byte3 + static_cast<size_t>(exact_esc) + 4095u) & ~size_t(4095u);
                // Only use Zip3 if strictly smaller than plain BF16!
                if (total_bytes3 < ne * 2u) {
                    KfdAllocation alloc3 = runtime.alloc(total_bytes3, false);
                    if (alloc3.va) {
                        uint8_t* dst3 = static_cast<uint8_t*>(runtime.address(alloc3));
                        std::memset(dst3, 0, 256);
                        std::memcpy(dst3, pal_bits3, sizeof(pal_bits3));
                        uint32_t* row_ebase = reinterpret_cast<uint32_t*>(dst3 + esc_off_byte3);
                        uint16_t* rel_all = reinterpret_cast<uint16_t*>(dst3 + esc_off_byte3 + static_cast<size_t>(n) * 4u);
                        uint8_t* esc_out = dst3 + esc_dat_byte3;
                        uint32_t esc_pos = 0u;
                        for (uint32_t r = 0; r < n; ++r) {
                            const uint16_t* srow = bf16.data() + static_cast<size_t>(r) * k;
                            uint8_t* drow = dst3 + 256u + static_cast<size_t>(r) * static_cast<size_t>(row_stride3);
                            uint16_t* rel_r = rel_all + static_cast<size_t>(r) * static_cast<size_t>(ntiles + 1u);
                            row_ebase[r] = esc_pos;
                            uint32_t rcnt = 0u;
                            for (uint32_t t = 0; t < ntiles; ++t) {
                                const uint16_t* st = srow + (t << 8);
                                uint8_t* sm_out = drow + static_cast<size_t>(t) * 352u;
                                uint8_t* ex_out = sm_out + 256u;
                                rel_r[t] = static_cast<uint16_t>(rcnt);
                                uint8_t codes[256];
                                bool any_esc = false;
                                for (uint32_t l = 0; l < 32u; ++l) {
                                    uint32_t ex24 = 0u;
                                    const uint32_t base = l << 3;
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        const uint16_t w = st[base + j];
                                        const uint8_t c = exp2code3[(w >> 7) & 0xffu];
                                        codes[base + j] = c;
                                        ex24 |= static_cast<uint32_t>(c) << (j * 3u);
                                        sm_out[base + j] = static_cast<uint8_t>((w & 0x7fu) | ((w >> 8) & 0x80u));
                                        if (__builtin_expect(c == 7u, 0)) any_esc = true;
                                    }
                                    ex_out[l * 3u + 0u] = static_cast<uint8_t>(ex24 & 0xffu);
                                    ex_out[l * 3u + 1u] = static_cast<uint8_t>((ex24 >> 8) & 0xffu);
                                    ex_out[l * 3u + 2u] = static_cast<uint8_t>((ex24 >> 16) & 0xffu);
                                }
                                if (any_esc) {
                                    for (uint32_t j = 0; j < 8u; ++j) {
                                        for (uint32_t l = 0; l < 32u; ++l) {
                                            const uint32_t idx = (l << 3) + j;
                                            if (__builtin_expect(codes[idx] == 7u, 0)) {
                                                esc_out[esc_pos++] = static_cast<uint8_t>((st[idx] >> 7) & 0xffu);
                                                ++rcnt;
                                            }
                                        }
                                    }
                                }
                            }
                            rel_r[ntiles] = static_cast<uint16_t>(rcnt);
                        }
#if defined(__x86_64__)
                        for (size_t off_c = 0; off_c < total_bytes3; off_c += 64u) _mm_clflush(dst3 + off_c);
                        _mm_sfence();
#endif
                        std::lock_guard<std::mutex> lk(zip_mutex);
                        ZipEntry e{};
                        e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
                        e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
                        e.fmt = 2;
                        e.alloc = alloc3;
                        e.ptr = dst3;
                        e.row_stride = row_stride3;
                        e.esc_off_byte = esc_off_byte3;
                        e.esc_dat_byte = esc_dat_byte3;
                        e.orig_bytes = orig_bytes;
                        e.zip_bytes = alloc3.size;
                        zip_total_bytes += alloc3.size;
                        zip_entries.push_back(e);
                        rebuild_zip_index_locked();
                        ++zip_epoch;
                        created_any = true;
                        return true;
                    }
                }
            }
        }

        // Step 3: Fallback to exact plain BF16 (fmt=3, 2.00x smaller than F32!)
        const size_t bf_bytes = (ne * 2u + 4095u) & ~size_t(4095u);
        KfdAllocation alloc_bf = runtime.alloc(bf_bytes, false);
        if (!alloc_bf.va) return false;
        uint8_t* dst_bf = static_cast<uint8_t*>(runtime.address(alloc_bf));
        nt_memcpy_to_gtt(dst_bf, bf16.data(), ne * 2u);
#if defined(__x86_64__)
        for (size_t off_c = 0; off_c < bf_bytes; off_c += 64u) _mm_clflush(dst_bf + off_c);
        _mm_sfence();
#endif
        std::lock_guard<std::mutex> lk(zip_mutex);
        ZipEntry e{};
        e.src_ptr = a->data; e.src_lo = lo; e.src_hi = hi;
        e.n = n; e.k = k; e.nb1 = a->nb[1]; e.type = static_cast<int>(GGML_TYPE_F32);
        e.fmt = 3;
        e.alloc = alloc_bf;
        e.ptr = dst_bf;
        e.row_stride = static_cast<uint64_t>(k) * 2u;
        e.orig_bytes = orig_bytes;
        e.zip_bytes = alloc_bf.size;
        zip_total_bytes += alloc_bf.size;
        zip_entries.push_back(e);
        rebuild_zip_index_locked();
        ++zip_epoch;
        created_any = true;
        return true;
    }
};

static inline bool kfd_zip_disabled() {
    static const bool disabled = []() {
        const char* e = std::getenv("GGML_KFD_NO_ZIP");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return disabled;
}

std::string dirname_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

bool path_exists(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

bool find_kernels_hsaco(std::string& out_path) {
    const char* env_path = std::getenv("GGML_KFD_HSACO");
    if (env_path && env_path[0] && path_exists(env_path)) {
        out_path = env_path;
        return true;
    }
    std::vector<std::string> candidates;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&ggml_backend_init), &info) != 0 &&
        info.dli_fname && info.dli_fname[0]) {
        const std::string so_path(info.dli_fname);
        const std::string dir = dirname_of(so_path);
        candidates.push_back(dir + "/kfd_kernels.hsaco");
        candidates.push_back(dir + "/kernels/kfd_kernels.hsaco");
        candidates.push_back(dir + "/../kernels/kfd_kernels.hsaco");
    }
#ifdef KFD_HSACO_PATH
    candidates.push_back(KFD_HSACO_PATH);
#endif
    candidates.push_back("kfd_kernels.hsaco");
    candidates.push_back("kernels/kfd_kernels.hsaco");
    for (const std::string& candidate : candidates) {
        if (path_exists(candidate)) {
            out_path = candidate;
            return true;
        }
    }
    return false;
}

bool KfdRegistry::ensure_ready() {
    std::lock_guard<std::mutex> lock(mutex);
    if (ready_attempted) return ready;
    ready_attempted = true;
    if (!runtime.initialize()) {
        error = "cannot initialize KFD runtime: " + runtime.last_error();
        return false;
    }
    std::string hsaco_path;
    if (!find_kernels_hsaco(hsaco_path)) {
        error = "cannot locate kfd_kernels.hsaco (set GGML_KFD_HSACO or build the project)";
        runtime.close();
        return false;
    }
    if (!runtime.load_hsaco(hsaco_path)) {
        error = "cannot load HSACO " + hsaco_path + ": " + runtime.last_error();
        runtime.close();
        return false;
    }
    ready = true;
    return true;
}

KfdRegistry* registry_from_dev(ggml_backend_dev_t dev) {
    return static_cast<KfdRegistry*>(dev->context);
}
KfdRegistry* registry_from_buft(ggml_backend_buffer_type_t buft) {
    return static_cast<KfdRegistry*>(buft->context);
}
KfdBackend* backend_from(ggml_backend_t backend) {
    return static_cast<KfdBackend*>(backend->context);
}
KfdBuffer* buffer_from(ggml_backend_buffer_t buffer) {
    return static_cast<KfdBuffer*>(buffer->context);
}

bool buffer_range_valid(KfdBuffer* ctx, const ggml_tensor* tensor, size_t offset, size_t size) {
    if (size == 0) return true;
    if (!ctx || !ctx->allocation.va || !tensor || !tensor->data) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->registry->runtime.address(ctx->allocation));
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(tensor->data);
    if (ptr < base || ptr - base > ctx->size) return false;
    const size_t tensor_offset = static_cast<size_t>(ptr - base);
    return offset <= ctx->size - tensor_offset && size <= ctx->size - tensor_offset - offset;
}

void buffer_free(ggml_backend_buffer_t buffer) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx) return;
    if (ctx->allocation.va) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->registry->runtime.address(ctx->allocation));
        ctx->registry->invalidate_zip_range(base, base + ctx->size);
        ctx->registry->runtime.release(ctx->allocation);
    }
    delete ctx;
}
void* buffer_get_base(ggml_backend_buffer_t buffer) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !ctx->allocation.va) return nullptr;
    return ctx->registry->runtime.address(ctx->allocation);
}
void buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, uint8_t value, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid memset range\n");
        return;
    }
    if (size != 0) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        std::memset(static_cast<uint8_t*>(tensor->data) + offset, value, size);
        ctx->registry->runtime.mark_host_written();
    }
}
void buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid set_tensor range\n");
        return;
    }
    if (size != 0) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        nt_memcpy_to_gtt(static_cast<uint8_t*>(tensor->data) + offset, data, size);
        ctx->registry->runtime.mark_host_written();
    }
}
void buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid get_tensor range\n");
        return;
    }
    if (size != 0) std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
}
bool buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* src, ggml_tensor* dst) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !src || !dst || !src->data || !dst->data) return false;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes != ggml_nbytes(dst)) return false;
    if (nbytes != 0) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(dst->data);
        ctx->registry->invalidate_zip_range(lo, lo + nbytes);
        std::memcpy(dst->data, src->data, nbytes);
        if (!ctx->registry->runtime.mark_host_written()) return false;
    }
    return true;
}
void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !ctx->allocation.va) return;
    void* base = ctx->registry->runtime.address(ctx->allocation);
    if (ctx->size != 0) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        ctx->registry->invalidate_zip_range(lo, lo + ctx->size);
        std::memset(base, value, ctx->size);
        ctx->registry->runtime.mark_host_written();
    }
}

const char* buft_get_name(ggml_backend_buffer_type_t) { return "KFD"; }
ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    KfdRegistry* registry = registry_from_buft(buft);
    if (!registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", registry->error.c_str());
        return nullptr;
    }
    KfdBuffer* ctx = new (std::nothrow) KfdBuffer;
    if (!ctx) return nullptr;
    ctx->registry = registry;
    ctx->size = size;
    if (size != 0) {
        const size_t alloc_size = ((size + KFD_BUFFER_ALIGNMENT - 1) / KFD_BUFFER_ALIGNMENT) * KFD_BUFFER_ALIGNMENT;
        ctx->allocation = registry->runtime.alloc(alloc_size);
        if (!ctx->allocation.va) {
            std::fprintf(stderr, "ggml-kfd: allocation of %zu bytes failed: %s\n", size, registry->runtime.last_error().c_str());
            delete ctx;
            return nullptr;
        }
    }
    ggml_backend_buffer_i iface{};
    iface.free_buffer = buffer_free;
    iface.get_base = buffer_get_base;
    iface.memset_tensor = buffer_memset_tensor;
    iface.set_tensor = buffer_set_tensor;
    iface.get_tensor = buffer_get_tensor;
    iface.cpy_tensor = buffer_cpy_tensor;
    iface.clear = buffer_clear;
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, iface, ctx, size);
    if (!buffer) {
        if (ctx->allocation.va) registry->runtime.release(ctx->allocation);
        delete ctx;
    }
    return buffer;
}
size_t buft_get_alignment(ggml_backend_buffer_type_t) { return KFD_BUFFER_ALIGNMENT; }
size_t buft_get_max_size(ggml_backend_buffer_type_t) { return std::numeric_limits<size_t>::max(); }
bool buft_is_host(ggml_backend_buffer_type_t) {
    // Unified GTT memory is mapped into the host address space with standard
    // ggml layout. llama.cpp writes graph inputs/masks and loads weights
    // directly through this mapping; all graph compute is dispatched on KFD.
    return true;
}
const char* dev_get_name(ggml_backend_dev_t) { return "KFD0"; }
const char* dev_get_description(ggml_backend_dev_t) { return "Direct /dev/kfd backend (gfx1151/GTT)"; }
void dev_get_memory(ggml_backend_dev_t, size_t* free_mem, size_t* total_mem) {
    size_t free_bytes = 0, total_bytes = 0;
    KfdRuntime::memory_info(&free_bytes, &total_bytes);
    if (free_mem) *free_mem = free_bytes;
    if (total_mem) *total_mem = total_bytes;
}
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; }
void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    if (!props) return;
    *props = {};
    props->name = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
}

// ---------------------------------------------------------------------------
// Helpers for op support / dispatch
// ---------------------------------------------------------------------------

int32_t op_i32(const ggml_tensor* t, size_t i) {
    int32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + 4 * i, 4);
    return v;
}
float op_f32(const ggml_tensor* t, size_t i) {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const uint8_t*>(t->op_params) + 4 * i, 4);
    return v;
}

int type_code(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32: return 3;
        case GGML_TYPE_F8_E4M3: return 4;
        case GGML_TYPE_I16: return 5;
        case GGML_TYPE_I64: return 6;
        case GGML_TYPE_I8: return 7;
        default: return -1;
    }
}
int kv_type_id(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_Q4_0: return 3;
        case GGML_TYPE_Q4_1: return 4;
        case GGML_TYPE_Q5_0: return 5;
        case GGML_TYPE_Q5_1: return 6;
        case GGML_TYPE_Q8_0: return 7;
        case GGML_TYPE_Q2_K: return 8;
        case GGML_TYPE_Q3_K: return 9;
        case GGML_TYPE_Q4_K: return 10;
        case GGML_TYPE_Q5_K: return 11;
        case GGML_TYPE_Q6_K: return 12;
        case GGML_TYPE_IQ4_NL: return 13;
        case GGML_TYPE_IQ4_XS: return 14;
        case GGML_TYPE_MXFP4: return 15;
        case GGML_TYPE_NVFP4: return 16;
        case GGML_TYPE_F8_E4M3: return 17;
        case GGML_TYPE_Q1_0: return 18;
        case GGML_TYPE_Q2_0: return 19;
        case GGML_TYPE_TQ1_0: return 20;
        case GGML_TYPE_TQ2_0: return 21;
        case GGML_TYPE_PTQ1_0: return 22;
        case GGML_TYPE_IQ2_XXS: return 23;
        case GGML_TYPE_IQ2_XS: return 24;
        case GGML_TYPE_IQ2_S: return 25;
        case GGML_TYPE_IQ3_XXS: return 26;
        case GGML_TYPE_IQ3_S: return 27;
        case GGML_TYPE_IQ1_S: return 28;
        case GGML_TYPE_IQ1_M: return 29;
        default: return -1;
    }
}
bool fa_fast_available(uint32_t nq, uint32_t nav) {
    switch (nq * 100u + nav) {
        case 101: case 202: case 203: case 204: case 302: case 303: case 402:
        case 403: case 404: case 604: case 606: case 804: case 808: case 1008:
        case 1616: case 1802: case 1816:
            return true;
        default:
            return false;
    }
}
bool is_float_io(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}
bool is_float_or_i32(ggml_type t) {
    return is_float_io(t) || t == GGML_TYPE_I32;
}
bool is_binary_float(ggml_type t) {
    return is_float_io(t) || t == GGML_TYPE_F8_E4M3;
}
bool is_known_raw_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
            return true;
        default:
            return false;
    }
}
bool quant_from_float_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
            return true;
        default:
            return false;
    }
}
bool quant_dequant_ok(ggml_type t) {
    if (quant_from_float_ok(t)) return true;
    switch (t) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}
bool copy_convert_ok(ggml_type s, ggml_type d) {
    if (s == d) return is_known_raw_type(s);
    if (s == GGML_TYPE_I32) return d == GGML_TYPE_F32;
    if (d == GGML_TYPE_I32) return s == GGML_TYPE_F32;
    auto fl = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 ||
               t == GGML_TYPE_BF16 || t == GGML_TYPE_F8_E4M3;
    };
    return fl(s) && fl(d);
}
uint32_t unary_generic_code(int32_t uop) {
    switch (uop) {
        case GGML_UNARY_OP_ABS: return 0;
        case GGML_UNARY_OP_SGN: return 1;
        case GGML_UNARY_OP_NEG: return 2;
        case GGML_UNARY_OP_STEP: return 3;
        case GGML_UNARY_OP_TANH: return 4;
        case GGML_UNARY_OP_ELU: return 5;
        case GGML_UNARY_OP_RELU: return 6;
        case GGML_UNARY_OP_SIGMOID: return 7;
        case GGML_UNARY_OP_GELU: return 8;
        case GGML_UNARY_OP_GELU_QUICK: return 9;
        case GGML_UNARY_OP_SILU: return 10;
        case GGML_UNARY_OP_HARDSWISH: return 11;
        case GGML_UNARY_OP_HARDSIGMOID: return 12;
        case GGML_UNARY_OP_EXP: return 13;
        case GGML_UNARY_OP_EXPM1: return 14;
        case GGML_UNARY_OP_SOFTPLUS: return 15;
        case GGML_UNARY_OP_GELU_ERF: return 16;
        case GGML_UNARY_OP_FLOOR: return 17;
        case GGML_UNARY_OP_CEIL: return 18;
        case GGML_UNARY_OP_ROUND: return 19;
        case GGML_UNARY_OP_TRUNC: return 20;
        case GGML_UNARY_OP_XIELU: return 21;
        default: return 0xffffffffu;
    }
}
const char* type_suffix(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return "f32";
        case GGML_TYPE_F16: return "f16";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_Q4_0: return "q4_0";
        case GGML_TYPE_Q4_1: return "q4_1";
        case GGML_TYPE_Q5_0: return "q5_0";
        case GGML_TYPE_Q5_1: return "q5_1";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q2_K: return "q2_k";
        case GGML_TYPE_Q3_K: return "q3_k";
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_MXFP4: return "mxfp4";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_F8_E4M3: return "f8_e4m3";
        case GGML_TYPE_Q1_0: return "q1_0";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_TQ1_0: return "tq1_0";
        case GGML_TYPE_TQ2_0: return "tq2_0";
        case GGML_TYPE_PTQ1_0: return "ptq1_0";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ2_XS: return "iq2_xs";
        case GGML_TYPE_IQ2_S: return "iq2_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ3_S: return "iq3_s";
        case GGML_TYPE_IQ1_S: return "iq1_s";
        case GGML_TYPE_IQ1_M: return "iq1_m";
        default: return nullptr;
    }
}
bool type_needs_scale(ggml_type t) {
    return t == GGML_TYPE_NVFP4 || t == GGML_TYPE_F8_E4M3;
}
bool dims_fit_u32(const ggml_tensor* t) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] < 0 || t->ne[i] > 0x7fffffffLL) return false;
    }
    return true;
}
bool same_type_float(const ggml_tensor* a, const ggml_tensor* b) {
    return a && b && a->type == b->type && is_float_io(a->type);
}
bool contiguous_f32_same(const ggml_tensor* a, const ggml_tensor* b, const ggml_tensor* c) {
    return a && b && c && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
           c->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
           ggml_is_contiguous(c) && ggml_are_same_shape(a, b) && ggml_are_same_shape(a, c);
}
uint32_t n_head_log2_of(uint32_t n_head) {
    if (n_head == 0) return 1;
    uint32_t v = 1;
    while ((v << 1) <= n_head) v <<= 1;
    return v;
}
bool can_mul_mat(const ggml_tensor* a, const ggml_tensor* b) {
    return a->ne[0] == b->ne[0] &&
           a->ne[2] > 0 && a->ne[3] > 0 &&
           b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0;
}

struct ArgBuf {
    alignas(8) uint8_t data[512];
    size_t size = 0;
    void align(size_t a) {
        while (size % a) data[size++] = 0;
    }
    void append(const void* p, size_t n) {
        if (__builtin_expect(size + n > sizeof(data), 0)) {
            std::fprintf(stderr, "ggml-kfd: ArgBuf overflow (%zu + %zu > %zu)\n", size, n, sizeof(data));
            std::abort();
        }
        std::memcpy(data + size, p, n);
        size += n;
    }
    void ptr(const void* p) {
        uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        align(8); append(&v, 8);
    }
    void u64(uint64_t v) { align(8); append(&v, 8); }
    void u32(uint32_t v) { align(4); append(&v, 4); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) { uint32_t b; std::memcpy(&b, &v, 4); u32(b); }
};

struct KfdProfileData {
    std::mutex mu;
    std::map<std::string, double> total_ms;
    std::map<std::string, uint64_t> counts;
    ~KfdProfileData() {
        if (total_ms.empty()) return;
        std::vector<std::pair<double, std::string>> rows;
        for (const auto& kv : total_ms) rows.push_back({kv.second, kv.first});
        std::sort(rows.begin(), rows.end());
        double sum = 0.0;
        for (const auto& r : rows) sum += r.first;
        std::fprintf(stderr, "[kfd-prof] total=%.3f ms\n", sum);
        for (const auto& r : rows) {
            std::fprintf(stderr, "[kfd-prof] %10.3f ms %6.1f%% %8llu calls %9.3f us/call  %s\n",
                         r.first, 100.0 * r.first / sum,
                         (unsigned long long) counts[r.second],
                         1000.0 * r.first / (double) counts[r.second], r.second.c_str());
        }
    }
};
struct TsRec { std::string name; uint32_t gx; uint32_t bx; };
std::vector<TsRec>* g_ts_recs = nullptr;
uint64_t g_ts_va = 0;
uint32_t g_ts_idx = 0;
KfdProfileData& kfd_profile_data() { static KfdProfileData d; return d; }
bool kfd_profile_enabled() { static bool on = std::getenv("GGML_KFD_PROFILE") != nullptr; return on; }

static thread_local bool g_nt_graph_large = false;
static thread_local bool g_nt_gdn_large = false;
static thread_local size_t g_kv_active_bytes = 0;
static thread_local std::vector<const void*> g_mall_pinned_ptrs;
static thread_local uint32_t g_zipf_hot_k = 0;

static inline bool kfd_w7_hc_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W7_HC") == nullptr);
    return en;
}
static inline bool kfd_w7_mall_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W7_MALL") == nullptr);
    return en;
}
static inline bool kfd_w8b_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W8B") == nullptr);
    return en;
}
static inline bool kfd_w9b_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W9B") == nullptr);
    return en;
}
static inline bool kfd_w9b_qkv_dec_enabled() {
    static const bool en = kfd_w9b_enabled() && (std::getenv("GGML_KFD_NO_W9B_QKV_DEC") == nullptr);
    return en;
}
static inline bool kfd_w9b_qkv_pre_enabled() {
    static const bool en = kfd_w9b_enabled() && (std::getenv("GGML_KFD_NO_W9B_QKV_PRE") == nullptr);
    return en;
}
static inline bool kfd_w9b_mv_enabled() {
    static const bool en = kfd_w9b_enabled() && (std::getenv("GGML_KFD_NO_W9B_MV") == nullptr);
    return en;
}
static inline bool kfd_w8b_hc_enabled() {
    static const bool en = kfd_w8b_enabled() && (std::getenv("GGML_KFD_NO_W8B_HC") == nullptr);
    return en;
}
static inline bool kfd_w8b_gdn_enabled() {
    static const bool en = kfd_w8b_enabled() && (std::getenv("GGML_KFD_NO_W8B_GDN") == nullptr);
    return en;
}
static inline bool kfd_w8b_gemm_enabled() {
    static const bool en = kfd_w8b_enabled() && (std::getenv("GGML_KFD_NO_W8B_GEMM") == nullptr);
    return en;
}
static inline bool kfd_w8b_rnn_enabled() {
    static const bool en = kfd_w8b_enabled() && (std::getenv("GGML_KFD_NO_W8B_RNN") == nullptr);
    return en;
}

static uint32_t w8b_wmma_sk64_factor(const ggml_tensor* a, uint32_t n, uint32_t m, uint32_t k, uint32_t bz) {
    if (!kfd_w8b_gemm_enabled() || k < 2048u || m < 24u || n == 0u || bz == 0u) return 1u;
    if (a->type != GGML_TYPE_Q8_0 && a->type != GGML_TYPE_BF16 &&
        a->type != GGML_TYPE_F16  && a->type != GGML_TYPE_F32) return 1u;
    const uint64_t nt64 = (m + 63u) / 64u;
    const uint64_t mt64 = (n + 63u) / 64u;
    const uint64_t wgs64 = nt64 * mt64 * bz;
    if (wgs64 == 0u || wgs64 > 24u) return 1u;
    uint32_t sk = (wgs64 <= 12u) ? 8u : 4u;
    while (sk > 1u && (k / sk < 512u || static_cast<uint64_t>(n) * m * bz * sk * sizeof(float) > (16ULL << 20))) sk >>= 1;
    return sk;
}

static inline bool kfd_nt_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_NT") == nullptr);
    return enabled;
}
static inline bool kfd_w8a_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W8A") == nullptr);
    return en;
}
static inline bool kfd_w8a_moe_enabled() {
    static const bool en = kfd_w8a_enabled() && (std::getenv("GGML_KFD_NO_W8A_MOE") == nullptr);
    return en;
}
static inline bool kfd_w8a_fa_enabled() {
    static const bool en = kfd_w8a_enabled() && (std::getenv("GGML_KFD_NO_W8A_FA") == nullptr);
    return en;
}
static inline bool kfd_w8a_quant_enabled() {
    static const bool en = kfd_w8a_enabled() && (std::getenv("GGML_KFD_NO_W8A_QUANT") == nullptr);
    return en;
}
static inline bool kfd_w8a_idx_enabled() {
    static const bool en = kfd_w8a_enabled() && (std::getenv("GGML_KFD_NO_W8A_IDX") == nullptr);
    return en;
}
static inline bool kfd_w9a_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W9A") == nullptr);
    return en;
}
static inline bool kfd_w9a_mm_enabled() {
    static const bool en = kfd_w9a_enabled() && (std::getenv("GGML_KFD_NO_W9A_MM") == nullptr);
    return en;
}
static inline bool kfd_w9a_moe_enabled() {
    static const bool en = kfd_w9a_enabled() && (std::getenv("GGML_KFD_NO_W9A_MOE") == nullptr);
    return en;
}
static inline bool kfd_w9a_hc_enabled() {
    static const bool en = kfd_w9a_enabled() && (std::getenv("GGML_KFD_NO_W9A_HC") == nullptr);
    return en;
}
static inline bool kfd_w9a_router_enabled() {
    static const bool en = kfd_w9a_enabled() && (std::getenv("GGML_KFD_NO_W9A_ROUTER") == nullptr);
    return en;
}
static inline bool kfd_w10a_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W10A") == nullptr);
    return en;
}
static inline bool kfd_w10b_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W10B") == nullptr);
    return en;
}
static inline bool kfd_w11_enabled() {
    static const bool en = (std::getenv("GGML_KFD_NO_W11") == nullptr);
    return en;
}
static inline bool w12_mvq_type_ok(ggml_type t, uint32_t k, uint32_t n) {
    switch (t) {
        case GGML_TYPE_Q4_K:
            return (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 144ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q5_K:
            return (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 176ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q6_K:
            return (k & 255u) == 0u && (static_cast<uint64_t>(k >> 8) * 210ULL) <= 0x7fffffffULL;
        case GGML_TYPE_Q8_0:
            return n > 16384u && (k & 31u) == 0u && (static_cast<uint64_t>(k >> 5) * 34ULL) <= 0x7fffffffULL;
        default:
            return false;
    }
}
static inline bool w12_mvq_use_sk(ggml_type t, uint32_t n, uint32_t k) {
    if (t == GGML_TYPE_Q8_0) {
        return (k >= 2048u && n < 2048u) || (k >= 1024u && n <= 512u);
    }
    return (k >= 4096u && n < 2048u) || (k >= 2048u && n <= 512u);
}
static inline const char* w12_mvq_kernel_name(ggml_type t, bool use_sk, bool use_slc) {
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_Q4_K: return use_slc ? "k_w12_mvq_sk_q4_k_slc" : "k_w12_mvq_sk_q4_k_c";
            case GGML_TYPE_Q5_K: return use_slc ? "k_w12_mvq_sk_q5_k_slc" : "k_w12_mvq_sk_q5_k_c";
            case GGML_TYPE_Q6_K: return use_slc ? "k_w12_mvq_sk_q6_k_slc" : "k_w12_mvq_sk_q6_k_c";
            case GGML_TYPE_Q8_0: return use_slc ? "k_w12_mvq_sk_q8_0_slc" : "k_w12_mvq_sk_q8_0_c";
            default: return nullptr;
        }
    }
    switch (t) {
        case GGML_TYPE_Q4_K: return use_slc ? "k_w12_mvq_mv1_q4_k_slc" : "k_w12_mvq_mv1_q4_k_c";
        case GGML_TYPE_Q5_K: return use_slc ? "k_w12_mvq_mv1_q5_k_slc" : "k_w12_mvq_mv1_q5_k_c";
        case GGML_TYPE_Q6_K: return use_slc ? "k_w12_mvq_mv1_q6_k_slc" : "k_w12_mvq_mv1_q6_k_c";
        case GGML_TYPE_Q8_0: return use_slc ? "k_w12_mvq_mv1_q8_0_slc" : "k_w12_mvq_mv1_q8_0_c";
        default: return nullptr;
    }
}
static inline const char* w12_mvq_swiglu_kernel_name(ggml_type t, bool use_sk, bool use_slc) {
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_Q4_K: return use_slc ? "k_w12_mvq_sk_swiglu_q4_k_slc" : "k_w12_mvq_sk_swiglu_q4_k_c";
            case GGML_TYPE_Q5_K: return use_slc ? "k_w12_mvq_sk_swiglu_q5_k_slc" : "k_w12_mvq_sk_swiglu_q5_k_c";
            case GGML_TYPE_Q6_K: return use_slc ? "k_w12_mvq_sk_swiglu_q6_k_slc" : "k_w12_mvq_sk_swiglu_q6_k_c";
            case GGML_TYPE_Q8_0: return use_slc ? "k_w12_mvq_sk_swiglu_q8_0_slc" : "k_w12_mvq_sk_swiglu_q8_0_c";
            default: return nullptr;
        }
    }
    switch (t) {
        case GGML_TYPE_Q4_K: return use_slc ? "k_w12_mvq_swiglu_q4_k_slc" : "k_w12_mvq_swiglu_q4_k_c";
        case GGML_TYPE_Q5_K: return use_slc ? "k_w12_mvq_swiglu_q5_k_slc" : "k_w12_mvq_swiglu_q5_k_c";
        case GGML_TYPE_Q6_K: return use_slc ? "k_w12_mvq_swiglu_q6_k_slc" : "k_w12_mvq_swiglu_q6_k_c";
        case GGML_TYPE_Q8_0: return use_slc ? "k_w12_mvq_swiglu_q8_0_slc" : "k_w12_mvq_swiglu_q8_0_c";
        default: return nullptr;
    }
}
static inline bool kfd_w10b_moe_enabled() {
    static const bool en = kfd_w10b_enabled() && (std::getenv("GGML_KFD_NO_W10B_MOE") == nullptr);
    return en;
}
static inline bool kfd_w10b_im2col_enabled() {
    static const bool en = kfd_w10b_enabled() && (std::getenv("GGML_KFD_NO_W10B_IM2COL") == nullptr);
    return en;
}
static inline bool kfd_w7_moe_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_W7_MOE") == nullptr);
    return enabled;
}
static inline bool kfd_mall_pin_enabled() {
    static const bool enabled = (std::getenv("GGML_KFD_NO_MALL_PIN") == nullptr);
    return enabled;
}
static inline size_t kfd_mall_budget_cap() {
    static const size_t cap = []() -> size_t {
        if (const char* e = std::getenv("GGML_KFD_MALL_BUDGET_MB")) {
            long mb = std::strtol(e, nullptr, 10);
            if (mb >= 0 && mb <= 32) return static_cast<size_t>(mb) << 20;
        }
        return 26ULL << 20; // Empirically verified on 32 MiB Strix Halo MALL
    }();
    return cap;
}
static inline uint32_t kfd_zipf_hot_k_override() {
    static const int32_t v = []() -> int32_t {
        if (const char* e = std::getenv("GGML_KFD_ZIPF_HOT_K")) {
            long k = std::strtol(e, nullptr, 10);
            if (k >= 0 && k <= 64) return static_cast<int32_t>(k);
        }
        return -1;
    }();
    return (v >= 0) ? static_cast<uint32_t>(v) : UINT32_MAX;
}
static inline bool kfd_is_mall_pinned(const void* wptr) {
    return wptr && !g_mall_pinned_ptrs.empty() &&
           std::binary_search(g_mall_pinned_ptrs.begin(), g_mall_pinned_ptrs.end(), wptr);
}
static inline bool kfd_use_nt_for(size_t wbytes, const void* wptr = nullptr) {
    if (!kfd_nt_enabled() || !g_nt_graph_large || wbytes < (256ULL << 10)) return false;
    if (kfd_is_mall_pinned(wptr)) return false;
    return true;
}

static const char* mv_kernel_name(ggml_type t, bool use_sk, bool use_2l, bool use_nt = false) {
    if (use_nt) {
        if (use_sk) {
            switch (t) {
                case GGML_TYPE_F32:  return "k_mv_sk_f32_nt";
                case GGML_TYPE_F16:  return "k_mv_sk_f16_nt";
                case GGML_TYPE_BF16: return "k_mv_sk_bf16_nt";
                case GGML_TYPE_Q8_0: return "k_mv_sk_q8_0_nt";
                default: break;
            }
        } else {
            if (use_2l && t == GGML_TYPE_Q8_0) {
                return kfd_w7_mall_enabled() ? "k_w7_mv1_2l_q8_0_slc" : "k_mv1_2l_q8_0";
            }
            switch (t) {
                case GGML_TYPE_F32:  return "k_mv1_f32_nt";
                case GGML_TYPE_F16:  return "k_mv1_f16_nt";
                case GGML_TYPE_BF16: return "k_mv1_bf16_nt";
                case GGML_TYPE_Q8_0: return "k_mv1_q8_0_nt";
                case GGML_TYPE_Q6_K:
                    if (kfd_w7_moe_enabled()) return "k_w7_mv1_q6_k_slc";
                    break;
                default: break;
            }
        }
    }
    if (use_sk) {
        switch (t) {
            case GGML_TYPE_F32:    return "k_mv_sk_f32";
            case GGML_TYPE_F16:    return "k_mv_sk_f16";
            case GGML_TYPE_BF16:   return "k_mv_sk_bf16";
            case GGML_TYPE_Q8_0:   return "k_mv_sk_q8_0";
            case GGML_TYPE_Q4_0:   return "k_mv_sk_q4_0";
            case GGML_TYPE_Q4_1:   return "k_mv_sk_q4_1";
            case GGML_TYPE_Q5_0:   return "k_mv_sk_q5_0";
            case GGML_TYPE_Q5_1:   return "k_mv_sk_q5_1";
            case GGML_TYPE_IQ4_NL: return "k_mv_sk_iq4_nl";
            case GGML_TYPE_MXFP4:  return "k_mv_sk_mxfp4";
            case GGML_TYPE_Q4_K:   return "k_mv_sk_q4_k";
            case GGML_TYPE_Q5_K:   return "k_mv_sk_q5_k";
            case GGML_TYPE_Q6_K:   return "k_mv_sk_q6_k";
            case GGML_TYPE_IQ4_XS:  return "k_mv_sk_iq4_xs";
            case GGML_TYPE_Q2_K:    return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_q2_k"    : nullptr;
            case GGML_TYPE_Q3_K:    return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_q3_k"    : nullptr;
            case GGML_TYPE_IQ2_XXS: return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq2_xxs" : nullptr;
            case GGML_TYPE_IQ2_XS:  return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq2_xs"  : nullptr;
            case GGML_TYPE_IQ2_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq2_s"   : nullptr;
            case GGML_TYPE_IQ3_XXS: return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq3_xxs" : nullptr;
            case GGML_TYPE_IQ3_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq3_s"   : nullptr;
            case GGML_TYPE_IQ1_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq1_s"   : nullptr;
            case GGML_TYPE_IQ1_M:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_iq1_m"   : nullptr;
            case GGML_TYPE_TQ1_0:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_tq1_0"   : nullptr;
            case GGML_TYPE_TQ2_0:   return kfd_w9b_mv_enabled() ? "k_w9b_mv_sk_tq2_0"   : nullptr;
            default: return nullptr;
        }
    }
    if (use_2l && t == GGML_TYPE_Q8_0) return "k_mv1_2l_q8_0";
    switch (t) {
        case GGML_TYPE_F32:     return "k_mv1_f32";
        case GGML_TYPE_F16:     return "k_mv1_f16";
        case GGML_TYPE_BF16:    return "k_mv1_bf16";
        case GGML_TYPE_Q8_0:    return "k_mv1_q8_0";
        case GGML_TYPE_Q4_0:    return "k_mv1_q4_0";
        case GGML_TYPE_Q4_1:    return "k_mv1_q4_1";
        case GGML_TYPE_Q5_0:    return "k_mv1_q5_0";
        case GGML_TYPE_Q5_1:    return "k_mv1_q5_1";
        case GGML_TYPE_IQ4_NL:  return "k_mv1_iq4_nl";
        case GGML_TYPE_MXFP4:   return "k_mv1_mxfp4";
        case GGML_TYPE_Q4_K:    return "k_mv1_q4_k";
        case GGML_TYPE_Q5_K:    return "k_mv1_q5_k";
        case GGML_TYPE_Q6_K:    return "k_mv1_q6_k";
        case GGML_TYPE_IQ4_XS:  return "k_mv1_iq4_xs";
        case GGML_TYPE_Q2_K:    return kfd_w9b_mv_enabled() ? "k_w9b_mv1_q2_k"    : nullptr;
        case GGML_TYPE_Q3_K:    return kfd_w9b_mv_enabled() ? "k_w9b_mv1_q3_k"    : nullptr;
        case GGML_TYPE_IQ2_XXS: return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq2_xxs" : nullptr;
        case GGML_TYPE_IQ2_XS:  return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq2_xs"  : nullptr;
        case GGML_TYPE_IQ2_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq2_s"   : nullptr;
        case GGML_TYPE_IQ3_XXS: return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq3_xxs" : nullptr;
        case GGML_TYPE_IQ3_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq3_s"   : nullptr;
        case GGML_TYPE_IQ1_S:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq1_s"   : nullptr;
        case GGML_TYPE_IQ1_M:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_iq1_m"   : nullptr;
        case GGML_TYPE_TQ1_0:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_tq1_0"   : nullptr;
        case GGML_TYPE_TQ2_0:   return kfd_w9b_mv_enabled() ? "k_w9b_mv1_tq2_0"   : nullptr;
        default: return nullptr;
    }
}

bool launch_args_impl(KfdRuntime& runtime, const char* name, bool is_static,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      const ArgBuf& args) {
    static const bool kfd_ts = std::getenv("GGML_KFD_TS") != nullptr;
    if (__builtin_expect(kfd_ts, 0)) {
        if (g_ts_recs && g_ts_va && g_ts_idx < 8190u) {
            runtime.record_timestamp(g_ts_va + static_cast<uint64_t>(g_ts_idx) * 8u);
            bool ok = is_static
                ? runtime.launch_static(name, gx, gy, gz, bx, by, bz, args.data, args.size)
                : runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
            runtime.record_timestamp(g_ts_va + static_cast<uint64_t>(g_ts_idx + 1u) * 8u);
            g_ts_recs->push_back({name, gx, bx});
            g_ts_idx += 2u;
            return ok;
        }
    }
    if (__builtin_expect(!kfd_profile_enabled(), 1)) {
        return is_static
            ? runtime.launch_static(name, gx, gy, gz, bx, by, bz, args.data, args.size)
            : runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
    if (ok) ok = runtime.finish();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto& prof = kfd_profile_data();
    std::string key(name);
    if ((std::strncmp(name, "k_mm_", 5) == 0 || std::strncmp(name, "k_gemm_", 7) == 0 ||
         std::strncmp(name, "k_mv_", 5) == 0) && std::getenv("GGML_KFD_PROFILE_DETAIL")) {
        key += " gx=" + std::to_string(gx) + " bx=" + std::to_string(bx);
    }
    std::lock_guard<std::mutex> lock(prof.mu);
    prof.total_ms[key] += ms;
    prof.counts[key] += 1;
    return ok;
}

inline bool launch_args_static(KfdRuntime& runtime, const char* static_name,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const ArgBuf& args) {
    return launch_args_impl(runtime, static_name, true, gx, gy, gz, bx, by, bz, args);
}

inline bool launch_args(KfdRuntime& runtime, const char* name,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const ArgBuf& args) {
    return launch_args_impl(runtime, name, false, gx, gy, gz, bx, by, bz, args);
}

uint32_t grid_for(uint64_t total, uint32_t block) {
    if (total == 0) return 0;
    return static_cast<uint32_t>((total + block - 1) / block);
}

bool launch_copy(KfdRuntime& runtime, const void* src, void* dst, uint32_t n, const char* kernel_name) {
    if (n == 0) return true;
    ArgBuf args;
    args.ptr(src); args.ptr(dst); args.u32(n);
    const bool vec4 = std::strstr(kernel_name, "_v4") != nullptr;
    const uint32_t lanes = vec4 ? (n / 4u) : n;
    return launch_args(runtime, kernel_name, grid_for(lanes, 256), 1, 1, 256, 1, 1, args);
}

static bool dispatch_w8b_gdn_wy_s128(
    KfdRuntime& runtime, KfdRegistry* registry,
    const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
    const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state,
    void* dst_data, void* state_dst_data,
    float q_eps, float q_sc, float k_eps, float k_sc) {
    (void)registry;
    static const bool no_wmma = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
    if (no_wmma || !kfd_w8b_gdn_enabled()) return false;
    const uint32_t H = static_cast<uint32_t>(v->ne[1]);
    const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
    const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
    if (nt < 128u || H == 0u || ns == 0u) return false;
    const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
    const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
    const uint32_t rq3  = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
    const uint32_t rk3  = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);

    ArgBuf a;
    a.ptr(q->data); a.ptr(k->data); a.ptr(v->data);
    a.ptr(g->data); a.ptr(beta->data); a.ptr(state->data);
    a.ptr(dst_data); a.ptr(state_dst_data);
    a.u32(H); a.u32(nt); a.u32(ns);
    a.u32(neq1); a.u32(nek1); a.u32(rq3); a.u32(rk3);
    a.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
    a.u64(q->nb[1]); a.u64(q->nb[2]); a.u64(q->nb[3]);
    a.u64(k->nb[1]); a.u64(k->nb[2]); a.u64(k->nb[3]);
    a.u64(v->nb[1]); a.u64(v->nb[2]); a.u64(v->nb[3]);
    a.u64(g->nb[1]); a.u64(g->nb[2]); a.u64(g->nb[3]);
    a.u64(beta->nb[1]); a.u64(beta->nb[2]); a.u64(beta->nb[3]);
    a.f32(q_eps); a.f32(q_sc); a.f32(k_eps); a.f32(k_sc);
    return launch_args(runtime, "k_w8b_gdn_fast_s128", ns * H * 2u, 1, 1, 256, 1, 1, a);
}

bool launch_elementwise(KfdRuntime& runtime, const char* kernel_name,
                        const void* a, const void* b, void* dst,
                        const void* extra_scalar, uint32_t n) {
    if (n == 0) return true;
    ArgBuf args;
    args.ptr(a);
    if (b != nullptr) {
        args.ptr(b);
        args.ptr(dst);
        args.u32(n);
    } else {
        args.ptr(dst);
        float s = 0.0f;
        std::memcpy(&s, extra_scalar, sizeof(float));
        args.f32(s);
        args.u32(n);
    }
    const bool vec4 = std::strstr(kernel_name, "_v4") != nullptr;
    const uint32_t lanes = vec4 ? (n / 4u) : n;
    return launch_args(runtime, kernel_name, grid_for(lanes, 256), 1, 1, 256, 1, 1, args);
}

bool launch_fill_f32(KfdRuntime& runtime, void* dst, float value, uint32_t n) {
    if (n == 0) return true;
    ArgBuf args;
    args.ptr(dst); args.f32(value); args.u32(n);
    if ((n & 3u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        return launch_args(runtime, "k_fill_f32_v4", grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
    }
    return launch_args(runtime, "k_fill_f32", grid_for(n, 256), 1, 1, 256, 1, 1, args);
}

bool aligned16(const void* ptr) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}
const char* pick_elem_kernel(const KfdRegistry* registry,
                             const char* scalar_name, const char* vec4_name,
                             uint32_t n, const void* a, const void* b, void* dst) {
    if (registry->tuning.elem_mode == KfdTuning::ElemMode::Scalar) return scalar_name;
    const bool can_vec4 = (n % 4u == 0u) && aligned16(a) && aligned16(dst) &&
                          (b == nullptr || aligned16(b));
    return can_vec4 ? vec4_name : scalar_name;
}

const char* unary_name(enum ggml_unary_op op) {
    switch (op) {
        case GGML_UNARY_OP_ABS: return "abs";
        case GGML_UNARY_OP_SGN: return "sgn";
        case GGML_UNARY_OP_NEG: return "neg";
        case GGML_UNARY_OP_STEP: return "step";
        case GGML_UNARY_OP_TANH: return "tanh";
        case GGML_UNARY_OP_ELU: return "elu";
        case GGML_UNARY_OP_RELU: return "relu";
        case GGML_UNARY_OP_SIGMOID: return "sigmoid";
        case GGML_UNARY_OP_GELU: return "gelu";
        case GGML_UNARY_OP_GELU_QUICK: return "gelu_quick";
        case GGML_UNARY_OP_SILU: return "silu";
        case GGML_UNARY_OP_HARDSWISH: return "hardswish";
        case GGML_UNARY_OP_HARDSIGMOID: return "hardsigmoid";
        case GGML_UNARY_OP_EXP: return "exp";
        case GGML_UNARY_OP_EXPM1: return "expm1";
        case GGML_UNARY_OP_SOFTPLUS: return "softplus";
        case GGML_UNARY_OP_GELU_ERF: return "gelu_erf";
        case GGML_UNARY_OP_FLOOR: return "floor";
        case GGML_UNARY_OP_CEIL: return "ceil";
        case GGML_UNARY_OP_ROUND: return "round";
        case GGML_UNARY_OP_TRUNC: return "trunc";
        default: return nullptr;
    }
}
const char* glu_name(enum ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_REGLU: return "reglu";
        case GGML_GLU_OP_GEGLU: return "geglu";
        case GGML_GLU_OP_SWIGLU: return "swiglu";
        case GGML_GLU_OP_SWIGLU_OAI: return "swiglu_oai";
        case GGML_GLU_OP_GEGLU_ERF: return "geglu_erf";
        case GGML_GLU_OP_GEGLU_QUICK: return "geglu_quick";
        case GGML_GLU_OP_SWIGLU_CLAMP: return "swiglu_clamp";
        default: return nullptr;
    }
}

// ---------------------------------------------------------------------------
// supports_op
// ---------------------------------------------------------------------------

bool supports_op(const ggml_tensor* op) {
    if (!op) return false;
    const ggml_tensor* src0 = op->src[0];
    const ggml_tensor* src1 = op->src[1];
    const ggml_tensor* src2 = op->src[2];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            if (!src0) return false;
            if (ggml_nelements(src0) != ggml_nelements(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(op)) return false;
            if (src0->data != nullptr && src0->data == op->data) {
                if (src0->nb[0] != op->nb[0] || src0->nb[1] != op->nb[1] ||
                    src0->nb[2] != op->nb[2] || src0->nb[3] != op->nb[3]) return false;
            }
            const bool s_q = ggml_is_quantized(src0->type);
            const bool d_q = ggml_is_quantized(op->type);
            if (!s_q && !d_q) {
                return copy_convert_ok(src0->type, op->type);
            }
            if (s_q && d_q) {
                if (src0->type != op->type || !quant_dequant_ok(src0->type)) return false;
                const int64_t blk = ggml_blck_size(src0->type);
                if (src0->nb[0] != ggml_type_size(src0->type) ||
                    op->nb[0] != ggml_type_size(op->type)) return false;
                if (src0->ne[0] % blk != 0 || op->ne[0] % blk != 0) return false;
                return true;
            }
            if (s_q && !d_q) {
                if (op->type != GGML_TYPE_F32 || !quant_dequant_ok(src0->type)) return false;
                const int64_t blk = ggml_blck_size(src0->type);
                if (src0->nb[0] != ggml_type_size(src0->type)) return false;
                if (src0->ne[0] % blk != 0) return false;
                return true;
            }
            if (!s_q && d_q) {
                if (!quant_from_float_ok(op->type)) return false;
                if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                      src0->type == GGML_TYPE_BF16)) return false;
                if (!ggml_are_same_shape(src0, op)) return false;
                if (!ggml_is_contiguous(op)) return false;
                if (src0->nb[0] != ggml_type_size(src0->type)) return false;
                const int64_t blk = ggml_blck_size(op->type);
                if (op->ne[0] % blk != 0) return false;
                return true;
            }
            return false;
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            if (!src0 || !src1) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_can_repeat(src1, src0)) return false;
            if (!is_binary_float(src0->type) || !is_binary_float(src1->type) || !is_binary_float(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_SCALE: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_FILL: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_UNARY: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            const int32_t uop = op_i32(op, 0);
            if (uop < 0 || uop >= GGML_UNARY_OP_COUNT) return false;
            if (uop == GGML_UNARY_OP_XIELU) {
                return dims_fit_u32(op);
            }
            return unary_name(static_cast<enum ggml_unary_op>(uop)) != nullptr && dims_fit_u32(op);
        }
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_GLU: {
            if (!src0) return false;
            if (!same_type_float(src0, op)) return false;
            if (src1 && (src1->type != src0->type || !ggml_are_same_shape(src0, src1))) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            if (src1 && src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (src1) {
                if (!ggml_are_same_shape(src0, op)) return false;
            } else {
                if (op->ne[0] != src0->ne[0] / 2 || op->ne[1] != src0->ne[1] ||
                    op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            }
            const int32_t gop = op_i32(op, 0);
            if (gop < 0 || gop >= GGML_GLU_OP_COUNT) return false;
            return glu_name(static_cast<enum ggml_glu_op>(gop)) != nullptr &&
                   dims_fit_u32(op) && dims_fit_u32(src0);
        }
        case GGML_OP_ADD_ID: {
            const ggml_tensor* ids = op->src[2];
            if (!src0 || !src1 || !ids) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            if (src0->ne[0] != src1->ne[0] || src0->ne[1] != ids->ne[0] ||
                src0->ne[2] != ids->ne[1] || src0->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_MUL_MAT: {
            if (!src0 || !src1) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (!is_float_io(src1->type)) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) return false;
            if (!can_mul_mat(src0, src1)) return false;
            const int32_t hint = op_i32(op, 1);
            if (hint != 0 && hint != GGML_HINT_SRC0_IS_HADAMARD) return false;
            if (hint == GGML_HINT_SRC0_IS_HADAMARD) {
                if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
                if (op->type == GGML_TYPE_F32) {
                    if (op->ne[0] != src1->ne[0]) return false;
                    if (src1->ne[0] <= 0 || (src1->ne[0] & (src1->ne[0] - 1)) != 0) return false;
                    if (src1->nb[0] != ggml_type_size(src1->type) || op->nb[0] != sizeof(float)) return false;
                }
            }
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(op)) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) return false;
            if (src0->ne[0] % ggml_blck_size(src0->type) != 0) return false;
            if (op->ne[0] != src0->ne[1] || op->ne[1] != src1->ne[1] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            const ggml_tensor* sa = op->src[2];
            const ggml_tensor* sb = op->src[3];
            if (sa) {
                if (sa->type != GGML_TYPE_F32) return false;
                if (!(sa->ne[0] == 1 || sa->ne[0] == src0->ne[1]) || sa->ne[1] != 1 ||
                    sa->ne[2] != 1 || sa->ne[3] != 1) return false;
            }
            if (sb) {
                if (sb->type != GGML_TYPE_F32 || !ggml_is_scalar(sb)) return false;
            }
            if (type_needs_scale(src0->type) && !sa) return false;
            return true;
        }
        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor* ids = op->src[2];
            if (!src0 || !src1 || !ids) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (!is_float_io(src1->type)) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) return false;
            if (ids->type != GGML_TYPE_I32) return false;
            if (src0->ne[3] != 1 || src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            if (src0->ne[0] != src1->ne[0]) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0) return false;
            if (src1->ne[1] <= 0 || ids->ne[0] % src1->ne[1] != 0) return false;
            if (ids->ne[1] != src1->ne[2]) return false;
            if (op->ne[0] != src0->ne[1] || op->ne[1] != ids->ne[0] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != 1) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(ids) || !dims_fit_u32(op)) return false;
            const ggml_tensor* sa = op->src[3];
            const ggml_tensor* sb = op->src[4];
            if (sa) {
                if (sa->type != GGML_TYPE_F32) return false;
                const int64_t sne = ggml_nelements(sa);
                const bool per_tensor = ggml_is_scalar(sa);
                const bool per_expert = sne == src0->ne[2];
                const bool per_ch_exp = sa->ne[0] == src0->ne[1] && sa->ne[1] == src0->ne[2] &&
                                        sa->ne[2] == 1 && sa->ne[3] == 1;
                if (!per_tensor && !per_expert && !per_ch_exp) return false;
            }
            if (sb) {
                if (sb->type != GGML_TYPE_F32) return false;
                const bool per_tensor = ggml_is_scalar(sb);
                const bool per_expert = sb->ne[0] == src0->ne[2] && sb->ne[1] == 1 && sb->ne[2] == 1 && sb->ne[3] == 1;
                if (!per_tensor && !per_expert) return false;
            }
            if (type_needs_scale(src0->type) && !sa) return false;
            return true;
        }
        case GGML_OP_GET_ROWS: {
            if (!src0 || !src1) return false;
            if (src1->type != GGML_TYPE_I32) return false;
            if (src0->ne[2] != src1->ne[1] || src0->ne[3] != src1->ne[2] || src1->ne[3] != 1) return false;
            if (src1->ne[0] < 0 || src0->ne[0] <= 0) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[0] ||
                op->ne[2] != src1->ne[1] || op->ne[3] != src1->ne[2]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (src0->nb[1] < 0) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            if (src0->type == GGML_TYPE_I32) {
                if (op->type != GGML_TYPE_I32) return false;
            } else {
                const char* suffix = type_suffix(src0->type);
                if (!suffix || op->type != GGML_TYPE_F32) return false;
                if (!is_float_io(src0->type) && !ggml_is_quantized(src0->type)) {
                    if (src0->type != GGML_TYPE_F8_E4M3) return false;
                }
                if (ggml_blck_size(src0->type) > 1 && src0->ne[0] % ggml_blck_size(src0->type) != 0) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SET_ROWS: {
            const ggml_tensor* c = op->src[1];
            const ggml_tensor* a = op->src[2];
            if (!src0 || !c || !a) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                  src0->type == GGML_TYPE_BF16)) return false;
            const bool aq = ggml_is_quantized(a->type);
            if (!aq && !is_known_raw_type(a->type)) return false;
            if (aq && !quant_from_float_ok(a->type)) return false;
            if (c->type != GGML_TYPE_I32 && c->type != GGML_TYPE_I64) return false;
            if (a->ne[0] != src0->ne[0] || a->ne[2] != src0->ne[2] || a->ne[3] != src0->ne[3]) return false;
            if (src0->ne[1] != c->ne[0]) return false;
            if (c->ne[1] <= 0 || c->ne[2] <= 0 || c->ne[3] != 1) return false;
            if (src0->ne[2] % c->ne[1] != 0 || src0->ne[3] % c->ne[2] != 0) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (a->nb[0] != ggml_type_size(a->type)) return false;
            if (c->nb[0] != ggml_type_size(c->type)) return false;
            if (op->type != a->type) return false;
            if (aq && a->ne[0] % ggml_blck_size(a->type) != 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(a) && dims_fit_u32(c);
        }
        case GGML_OP_SOFT_MAX: {
            const ggml_tensor* mask = op->src[1];
            const ggml_tensor* sinks = op->src[2];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (mask) {
                if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) return false;
                if (mask->ne[0] != src0->ne[0] || mask->ne[1] < src0->ne[1] ||
                    mask->ne[2] <= 0 || mask->ne[3] <= 0) return false;
                if (mask->nb[0] != ggml_type_size(mask->type)) return false;
            }
            if (sinks) {
                if (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != src0->ne[2]) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const ggml_tensor* pos = src1;
            const ggml_tensor* freq = op->src[2];
            if (!src0 || !pos || !is_float_io(src0->type)) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op)) return false;
            if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos)) return false;
            if (freq && (freq->type != GGML_TYPE_F32 || !ggml_is_contiguous(freq))) return false;
            const int n_dims = op_i32(op, 1);
            const int mode = op_i32(op, 2);
            const int n_offs = op_i32(op, 15);
            if (n_dims <= 0 || (n_dims & 1) || n_dims > src0->ne[0]) return false;
            if (n_offs < 0 || (n_offs & 1) || n_offs + n_dims > src0->ne[0]) return false;
            if (!(mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                  mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE ||
                  mode == GGML_ROPE_TYPE_VISION)) return false;
            if (mode == GGML_ROPE_TYPE_VISION && n_dims != src0->ne[0] / 2) return false;
            const int64_t npairs = (mode == GGML_ROPE_TYPE_VISION) ? n_dims : n_dims / 2;
            if (npairs * 2 > 1280) return false;
            if (freq && freq->ne[0] < n_dims / 2) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_FLASH_ATTN_BACK: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = op->src[2];
            const ggml_tensor* dgrad = op->src[3];
            if (!q || !k || !v || !dgrad) return false;
            if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
                v->type != GGML_TYPE_F32 || dgrad->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) return false;
            const int64_t D = q->ne[0];
            const int64_t N = q->ne[1];
            const int64_t M = k->ne[1];
            if (D <= 0 || N <= 0 || M < N) return false;
            if (k->ne[0] != D || v->ne[0] != M || v->ne[1] != D ||
                dgrad->ne[0] != D || dgrad->ne[1] != N) return false;
            if (k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || k->ne[2] != v->ne[2]) return false;
            if (dgrad->ne[2] != q->ne[2] || dgrad->ne[3] != q->ne[3]) return false;
            if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3] || q->ne[3] <= 0) return false;
            if (q->nb[0] != 4 || k->nb[0] != 4 || v->nb[0] != 4 ||
                dgrad->nb[0] != 4 || op->nb[0] != 4) return false;
            const uint64_t elem_q = static_cast<uint64_t>(ggml_nelements(q));
            const uint64_t elem_k = static_cast<uint64_t>(ggml_nelements(k));
            const uint64_t elem_v = static_cast<uint64_t>(ggml_nelements(v));
            const uint64_t off_k = GGML_PAD(elem_q * 4u, GGML_MEM_ALIGN);
            const uint64_t off_v = off_k + GGML_PAD(elem_k * 4u, GGML_MEM_ALIGN);
            const uint64_t need = off_v + GGML_PAD(elem_v * 4u, GGML_MEM_ALIGN);
            if (static_cast<uint64_t>(ggml_nelements(op)) * 4u < need) return false;
            if (!dims_fit_u32(q) || !dims_fit_u32(k) || !dims_fit_u32(v) ||
                !dims_fit_u32(dgrad) || !dims_fit_u32(op)) return false;
            return true;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = op->src[2];
            const ggml_tensor* mask = op->src[3];
            const ggml_tensor* sinks = op->src[4];
            const ggml_tensor* kv_rows = op->src[5];
            const ggml_tensor* bias = op->src[6];
            const ggml_tensor* bias_idxs = op->src[7];
            if (!q || !k || !v) return false;
            if (q->type != GGML_TYPE_F32) return false;
            const int ktid = kv_type_id(k->type);
            const int vtid = kv_type_id(v->type);
            if (ktid < 0 || vtid < 0) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (k->ne[0] != q->ne[0] || v->ne[0] != op->ne[0]) return false;
            if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) return false;
            if (q->ne[2] % k->ne[2] != 0 || q->ne[3] % k->ne[3] != 0) return false;
            if (op->ne[0] != v->ne[0] || op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1] || op->ne[3] != q->ne[3]) return false;
            if (q->ne[0] <= 0 || op->ne[0] <= 0) return false;
            if (q->ne[0] + op->ne[0] + 32 > 1280) return false;
            if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
                v->nb[0] != ggml_type_size(v->type) || op->nb[0] != sizeof(float)) return false;
            if (ggml_blck_size(k->type) > 1 && k->ne[0] % ggml_blck_size(k->type) != 0) return false;
            if (ggml_blck_size(v->type) > 1 && v->ne[0] % ggml_blck_size(v->type) != 0) return false;
            const int32_t prec = op_i32(op, 3);
            if (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32 && prec != GGML_PREC_BF16) return false;
            if (mask) {
                if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) return false;
                if (mask->nb[0] != ggml_type_size(mask->type)) return false;
                if (mask->ne[1] < q->ne[1] || mask->ne[2] <= 0 || mask->ne[3] <= 0) return false;
                if (kv_rows) {
                    if (mask->ne[0] != kv_rows->ne[0]) return false;
                } else if (mask->ne[0] < k->ne[1]) return false;
            }
            if (kv_rows) {
                if (!mask) return false;
                if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
                    !ggml_is_matrix(kv_rows) || kv_rows->ne[1] != q->ne[3]) return false;
                if (k->ne[3] != 1 || v->ne[3] != 1) return false;
            }
            if (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[2])) return false;
            if (bias || bias_idxs) {
                if (!bias || !bias_idxs || !mask) return false;
                if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) return false;
                if (bias_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_idxs) || !ggml_is_matrix(bias_idxs)) return false;
                if (bias->ne[0] <= 0 || bias->ne[1] != q->ne[2] || bias->ne[3] != 1) return false;
                if (bias->ne[2] != q->ne[1] * q->ne[3]) return false;
                if (bias_idxs->ne[0] != mask->ne[0] || bias_idxs->ne[1] != bias->ne[2]) return false;
            }
            const float max_bias = op_f32(op, 1);
            if (max_bias > 0.0f && !mask) return false;
            if (kv_rows && kv_rows->ne[0] <= 0) return false;
            return dims_fit_u32(q) && dims_fit_u32(k) && dims_fit_u32(v) &&
                   dims_fit_u32(op) && (!kv_rows || dims_fit_u32(kv_rows));
        }
        case GGML_OP_RMS_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->ne[0] != 1 || op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ARGMAX: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[2] != 1 || src0->ne[3] != 1 || op->ne[0] != src0->ne[1]) return false;
            if (src0->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ARGSORT: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[0] <= 0 || src0->ne[0] > (1 << 24)) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TOP_K: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[0] <= 0 || src0->ne[0] > (1 << 24)) return false;
            if (op->ne[0] <= 0 || op->ne[0] > src0->ne[0]) return false;
            if (op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_CONCAT: {
            if (!src0 || !src1) return false;
            if (src0->type != src1->type || op->type != src0->type) return false;
            const int dim = op_i32(op, 0);
            if (dim < 0 || dim >= GGML_MAX_DIMS) return false;
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                if (d == dim) {
                    if (op->ne[d] != src0->ne[d] + src1->ne[d]) return false;
                } else if (op->ne[d] != src0->ne[d] || src0->ne[d] != src1->ne[d]) {
                    return false;
                }
            }
            if (ggml_is_quantized(src0->type)) {
                if (type_suffix(src0->type) == nullptr) return false;
                const size_t ts = ggml_type_size(src0->type);
                if (src0->nb[0] != ts || src1->nb[0] != ts || op->nb[0] != ts) return false;
                if (dim == 0) {
                    const int64_t bs = ggml_blck_size(src0->type);
                    if (src0->ne[0] % bs != 0 || src1->ne[0] % bs != 0) return false;
                }
            } else {
                if (!is_known_raw_type(src0->type)) return false;
                const size_t es = ggml_type_size(src0->type);
                if (op->nb[0] != es) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_ACC: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1)) return false;
            if (op_i32(op, 0) < 0 || op_i32(op, 1) < 0 || op_i32(op, 2) < 0 || op_i32(op, 3) < 0) return false;
            return true;
        }
        case GGML_OP_SET: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32)) return false;
            if (src1->type != src0->type || op->type != src0->type) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1)) return false;
            return true;
        }
        case GGML_OP_SUM: {
            if (!src0) return false;
            if (!is_float_io(src0->type) || op->type != src0->type) return false;
            if (!ggml_is_scalar(op)) return false;
            return dims_fit_u32(src0);
        }
        case GGML_OP_CUMSUM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != 4 || op->nb[0] != 4) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_COUNT_EQUAL: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_I32 || src1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I64) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_is_scalar(op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1);
        }
        case GGML_OP_REPEAT: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 &&
                src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_I16) return false;
            if (op->type != src0->type || !ggml_can_repeat(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_REPEAT_BACK: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_can_repeat(op, src0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK: {
            if (!src0 || !src1) return false;
            if (!is_float_io(src0->type) || src0->type != src1->type || op->type != src0->type) return false;
            if (!ggml_are_same_shape(src0, op) || !ggml_are_same_shape(src1, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_RMS_NORM_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_OUT_PROD: {
            if (!src0 || !src1) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[0] <= 0) return false;
            if (src0->ne[1] != src1->ne[1]) return false;
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) return false;
            if (src0->type != GGML_TYPE_F32 && (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3])) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[0] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_GET_ROWS_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) return false;
            if (src1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] != op->ne[0]) return false;
            if (src0->ne[2] != 1 || src0->ne[3] != 1 || op->ne[2] != 1 || op->ne[3] != 1) return false;
            if (src1->ne[2] != 1 || src1->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_DIAG: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type) return false;
            if (src0->ne[1] != 1 || src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3]) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[0]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SOFT_MAX_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) return false;
            if (op_f32(op, 1) != 0.0f) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_PAD: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            for (int d = 0; d < 4; ++d) {
                const int64_t lp = op_i32(op, 2 * d);
                const int64_t rp = op_i32(op, 2 * d + 1);
                if (lp < 0 || rp < 0) return false;
                if (op->ne[d] != src0->ne[d] + lp + rp) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_PAD_REFLECT_1D: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t p0 = op_i32(op, 0), p1 = op_i32(op, 1);
            if (p0 < 0 || p1 < 0 || p0 >= src0->ne[0] || p1 >= src0->ne[0]) return false;
            if (!ggml_is_contiguous(src0)) return false;
            if (op->ne[0] != src0->ne[0] + p0 + p1 || op->ne[1] != src0->ne[1] ||
                op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ROLL: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op) || src0->nb[0] != 4) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ARANGE: {
            if (op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_TIMESTEP_EMBEDDING: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t dim = op_i32(op, 0);
            if (dim <= 0 || op->ne[0] != dim || op->ne[1] != src0->ne[0]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TRI: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op) || !ggml_is_contiguous(src0)) return false;
            const int32_t tt = op_i32(op, 0);
            return tt >= 0 && tt < 4 && dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SOLVE_TRI: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] != src0->ne[1] || src1->ne[1] != src0->ne[0]) return false;
            if (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3]) return false;
            if (op->ne[0] != src1->ne[0] || op->ne[1] != src1->ne[1] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_PART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || src0->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_UNPART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GET_REL_POS: {
            if (!src0 || src0->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F16) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != op->ne[2] || op->ne[3] != 1) return false;
            if (op->ne[1] * 2 - 1 != src0->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ADD_REL_POS: {
            if (!src0 || !src1 || !src2) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32 || !ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(src2) || !ggml_is_contiguous(op)) return false;
            if (src1->ne[0] != src2->ne[0] || src1->ne[1] != src2->ne[1] || src1->ne[2] != src2->ne[2]) return false;
            if (src1->ne[3] != src0->ne[2] || src1->ne[0] * src1->ne[0] != src0->ne[0]) return false;
            if (src1->ne[1] * src1->ne[2] != src0->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_UPSCALE: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t flags = op_i32(op, 0);
            if ((flags & 0xFF) >= 3) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SLEEP: {
            return src0 != nullptr;
        }
        case GGML_OP_CONV_TRANSPOSE_1D: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_TRANSPOSE_2D: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_COL2IM_1D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16)) return false;
            if (op->type != src0->type) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL: {
            if (!src0 || !src1) return false;
            const bool ok_type =
                (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16)) ||
                (op->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32);
            if (!ok_type) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 ||
                (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16)) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_is_contiguous(src0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_3D: {
            if (!src0 || !src1) return false;
            if (!(op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) || src1->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D: {
            if (!src0 || !src1) return false;
            if (!ggml_is_contiguous(src0)) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D_DW: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_3D: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_1D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_2D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_2D_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!(src1->type == GGML_TYPE_F32 || op_i32(op, 0) == GGML_OP_POOL_AVG)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SSM_CONV: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (op->type != src0->type || src1->type != GGML_TYPE_F32) return false;
            if (src0->ne[3] != 1 || src0->ne[0] < src1->ne[0] || src0->ne[1] != src1->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SSM_SCAN: {
            if (!src0 || !src1 || !src2 || !op->src[3] || !op->src[4] || !op->src[5] || !op->src[6]) return false;
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->src[6]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
            const int32_t K = op_i32(op, 0);
            if (K < 1) return false;
            if (K != 1 && op->src[3]->ne[0] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7: {
            if (!src0 || !src1) return false;
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GATED_DELTA_NET: {
            if (!src0 || !src1 || !src2 || !op->src[3] || !op->src[4] || !op->src[5]) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || src2->type != src0->type) return false;
            if (op->src[3]->type != GGML_TYPE_F32 || op->src[4]->type != GGML_TYPE_F32 || op->src[5]->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32) return false;
            const int32_t K = op_i32(op, 0);
            if (K < 1) return false;
            if (op->src[6]) {
                if (!op->src[7] || !op->src[8] || !op->src[9]) return false;
                if (op->src[6]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_F32 ||
                    op->src[8]->type != GGML_TYPE_F32 || op->src[9]->type != GGML_TYPE_I32) return false;
                if (K != 1) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src2) && dims_fit_u32(op);
        }
        case GGML_OP_LIGHTNING_INDEXER: {
            if (!src0 || !src1 || !op->src[2] || !op->src[3]) return false;
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* w = op->src[2];
            const ggml_tensor* m = op->src[3];
            if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16) return false;
            if (!type_suffix(k->type) || op->type != GGML_TYPE_F32) return false;
            if (q->ne[0] != k->ne[0] || m->ne[0] != k->ne[2]) return false;
            if (q->ne[1] != w->ne[0] || k->ne[1] != 1 || m->ne[1] != q->ne[2]) return false;
            if (w->ne[1] != q->ne[2] || w->ne[2] != 1 || m->ne[2] != 1) return false;
            if (q->ne[3] != k->ne[3] || k->ne[3] != w->ne[3]) return false;
            if (w->ne[3] % m->ne[3] != 0) return false;
            if (q->ne[0] + 32 > 1280) return false;
            if (ggml_blck_size(k->type) > 1 && q->ne[0] % ggml_blck_size(k->type) != 0) return false;
            return dims_fit_u32(q) && dims_fit_u32(k) && dims_fit_u32(op);
        }
        case GGML_OP_DSV4_HC_COMB: {
            if (!src0 || !src1 || !src2) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] != 24 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
            if (src2->ne[0] != 24 || src2->ne[1] != 1 || src2->ne[2] != 1 || src2->ne[3] != 1) return false;
            if (src1->ne[0] < 3 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
            if (op->ne[0] != 4 || op->ne[1] != 4 || op->ne[2] != src0->ne[1] || op->ne[3] != 1) return false;
            if (op_i32(op, 1) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_DSV4_HC_PRE: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || op->type != src0->type) return false;
            const bool gated = op_i32(op, 1) != 0;
            if (gated) {
                if (src1->ne[0] != src0->ne[0] || src1->ne[1] != src0->ne[1] || src1->ne[2] != src0->ne[2]) return false;
            } else {
                if (src1->ne[0] != src0->ne[1] || src1->ne[1] != src0->ne[2] || src1->ne[2] != 1) return false;
            }
            if (src0->ne[3] != 1 || src1->ne[3] != 1) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[2]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_DSV4_HC_POST: {
            if (!src0 || !src1 || !src2) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || src2->type != src0->type || op->type != src0->type) return false;
            const ggml_tensor* comb = op->src[3];
            if (comb && comb->type != src0->type) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[1] || op->ne[2] != src0->ne[1]) return false;
            if (src1->ne[0] != src0->ne[0] || src1->ne[2] != src0->ne[1]) return false;
            if (src2->ne[0] != src1->ne[1] || src2->ne[1] != src0->ne[1]) return false;
            if (comb && (comb->ne[0] != src1->ne[1] || comb->ne[1] != src1->ne[1] || comb->ne[2] != src0->ne[1])) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TOP_K_MASK: {
            if (!src0 || !src1) return false;
            const ggml_tensor* mask = src0;
            const ggml_tensor* top_k = src1;
            const ggml_tensor* score = op->src[2];
            const ggml_tensor* blocks = op->src[3];
            const ggml_tensor* extra = op->src[4];
            if (!(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32)) return false;
            if (op->type != mask->type || top_k->type != GGML_TYPE_I32) return false;
            if (mask->nb[0] != ggml_type_size(mask->type)) return false;
            for (int d = 1; d < 4; ++d) {
                if (mask->ne[d] <= 0 || top_k->ne[d] % mask->ne[d] != 0) return false;
            }
            if (op->ne[0] != mask->ne[0] || op->ne[1] != top_k->ne[1] ||
                op->ne[2] != top_k->ne[2] || op->ne[3] != top_k->ne[3]) return false;
            if (score) {
                if (score->type != GGML_TYPE_F32 || score->ne[1] != top_k->ne[1] ||
                    score->ne[2] != top_k->ne[2] || score->ne[3] != top_k->ne[3]) return false;
            }
            if (blocks) {
                if (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1) return false;
                if (score && blocks->ne[1] != score->ne[0]) return false;
            }
            if (extra) {
                if (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                    extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3]) return false;
            }
            return dims_fit_u32(mask) && dims_fit_u32(top_k) && dims_fit_u32(op);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_is_scalar(op)) return false;
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
            const ggml_tensor* grad = src0;
            const ggml_tensor* logits = src1;
            const ggml_tensor* labels = op->src[2];
            if (!grad || !logits || !labels) return false;
            if (grad->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 ||
                labels->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_scalar(grad) || !ggml_are_same_shape(logits, labels) ||
                !ggml_are_same_shape(logits, op)) return false;
            if (logits->nb[0] != sizeof(float) || labels->nb[0] != sizeof(float) ||
                op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(logits) && dims_fit_u32(labels) && dims_fit_u32(op);
        }
        case GGML_OP_OPT_STEP_ADAMW: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* m = op->src[2];
            const ggml_tensor* v = op->src[3];
            const ggml_tensor* params = op->src[4];
            if (!src0 || !grad || !m || !v || !params) return false;
            if (src0->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                m->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
                params->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, grad) || !ggml_are_same_shape(src0, m) ||
                !ggml_are_same_shape(src0, v) || ggml_nelements(params) != 7 ||
                !ggml_is_contiguous(params)) return false;
            if (src0->nb[0] != sizeof(float) || grad->nb[0] != sizeof(float) ||
                m->nb[0] != sizeof(float) || v->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_OPT_STEP_SGD: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* params = op->src[2];
            if (!src0 || !grad || !params) return false;
            if (src0->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                params->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, grad) || ggml_nelements(params) != 2 ||
                !ggml_is_contiguous(params)) return false;
            if (src0->nb[0] != sizeof(float) || grad->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_CUSTOM: {
            struct CustomParams { void* fun; int32_t n_tasks; void* userdata; };
            CustomParams cp{};
            std::memcpy(&cp, op->op_params, sizeof(cp));
            if (cp.fun != nullptr || cp.userdata == nullptr) return false;
            const char* id = static_cast<const char*>(cp.userdata);
            if (std::strcmp(id, "ggml_internal_saxpy") == 0) {
                if (!src0 || !src1) return false;
                if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
                if (!ggml_are_same_shape(src0, op) || !ggml_are_same_shape(src1, op)) return false;
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) return false;
                return dims_fit_u32(op);
            }
            if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                const ggml_tensor* top_k = src0;
                const ggml_tensor* score = src1;
                const ggml_tensor* blocks = src2;
                const ggml_tensor* extra = op->src[3];
                if (!top_k || top_k->type != GGML_TYPE_I32) return false;
                if (!(op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32)) return false;
                if (op->nb[0] != ggml_type_size(op->type)) return false;
                if (score && (score->type != GGML_TYPE_F32 || score->ne[1] != top_k->ne[1] ||
                              score->ne[2] != top_k->ne[2] || score->ne[3] != top_k->ne[3])) return false;
                if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1)) return false;
                if (extra && (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                              extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3])) return false;
                const int32_t n_group = op_i32(op, 9);
                if (n_group <= 0) return false;
                if (n_group <= 1 && top_k->ne[0] > 2048) return false;
                return dims_fit_u32(top_k) && dims_fit_u32(op);
            }
            return false;
        }
        default:
            return false;
    }
}

const char* backend_get_name(ggml_backend_t) { return "KFD"; }
void backend_free(ggml_backend_t backend) {
    KfdBackend* ctx = backend_from(backend);
    delete ctx;
}
void backend_synchronize(ggml_backend_t backend) {
    KfdBackend* ctx = backend_from(backend);
    if (!ctx || !ctx->registry) return;
    if (!ctx->registry->runtime.finish()) {
        std::fprintf(stderr, "ggml-kfd: synchronize failed: %s\n", ctx->registry->runtime.last_error().c_str());
    }
}

// ---------------------------------------------------------------------------
// Op dispatch
// ---------------------------------------------------------------------------

bool launch_unary_generic(KfdRuntime& runtime, const ggml_tensor* node,
                          uint32_t opcode, float p0, float p1, float p2, float p3) {
    const ggml_tensor* src0 = node->src[0];
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));
    if (total == 0) return true;
    if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
        src0->nb[0] == 4u && node->nb[0] == 4u && (node->ne[0] & 3) == 0 &&
        (opcode == 0u || opcode == 2u || opcode == 4u || opcode == 6u || opcode == 7u ||
         opcode == 10u || opcode == 13u || opcode == 15u || opcode == 29u) &&
        aligned16(src0->data) && aligned16(node->data) &&
        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
        ArgBuf vargs;
        vargs.ptr(src0->data); vargs.ptr(node->data);
        vargs.u32(opcode); vargs.f32(p0); vargs.f32(p1);
        vargs.u32(static_cast<uint32_t>(node->ne[0]));
        vargs.u32(static_cast<uint32_t>(node->ne[1]));
        vargs.u32(static_cast<uint32_t>(node->ne[2]));
        vargs.u32(static_cast<uint32_t>(node->ne[3]));
        vargs.u64(src0->nb[1]); vargs.u64(src0->nb[2]); vargs.u64(src0->nb[3]);
        vargs.u64(node->nb[1]); vargs.u64(node->nb[2]); vargs.u64(node->nb[3]);
        return launch_args(runtime, "k_unary_strided_f32_v4", grid_for(total >> 2, 256), 1, 1, 256, 1, 1, vargs);
    }
    ArgBuf args;
    args.ptr(src0->data); args.ptr(node->data);
    args.u32(static_cast<uint32_t>(type_code(src0->type)));
    args.u32(opcode);
    args.f32(p0); args.f32(p1); args.f32(p2); args.f32(p3);
    args.u32(static_cast<uint32_t>(node->ne[0]));
    args.u32(static_cast<uint32_t>(node->ne[1]));
    args.u32(static_cast<uint32_t>(node->ne[2]));
    args.u32(static_cast<uint32_t>(node->ne[3]));
    args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
    args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
    return launch_args(runtime, "k_unary_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
}

bool dispatch_conv2d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry,
                                  const ggml_tensor* ker, const ggml_tensor* inp,
                                  const ggml_tensor* dst, int32_t p0, int32_t p1) {
    const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
    const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
    const uint32_t cin = static_cast<uint32_t>(ker->ne[2]);
    const uint32_t cout = static_cast<uint32_t>(ker->ne[3]);
    const uint32_t iw = static_cast<uint32_t>(inp->ne[0]);
    const uint32_t ih = static_cast<uint32_t>(inp->ne[1]);
    const uint32_t ow = static_cast<uint32_t>(dst->ne[0]);
    const uint32_t oh = static_cast<uint32_t>(dst->ne[1]);
    const uint32_t nbatch = static_cast<uint32_t>(dst->ne[3]);
    if (kw == 0u || kh == 0u || ow == 0u || oh == 0u || cout == 0u || nbatch == 0u) return true;
    if (kfd_w12_conv_enabled() && kw <= 3u && kh <= 3u && cin > 0u &&
        inp->nb[0] == 4u && dst->nb[0] == 4u &&
        (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32)) {
        const uint32_t n_ow_t = (ow + 31u) / 32u;
        const uint32_t n_oh_t = (oh + 3u) / 4u;
        const uint32_t n_oc_128 = (cout + 127u) / 128u;
        const uint64_t wgs_128 = static_cast<uint64_t>(n_oc_128) * n_ow_t * n_oh_t * nbatch;
        const bool use_128 = (cout >= 128u && wgs_128 >= 160u);
        const uint32_t oc_tile_sz = use_128 ? 128u : 64u;
        const uint32_t n_oc_t = (cout + oc_tile_sz - 1u) / oc_tile_sz;
        const uint32_t oc_pad = n_oc_t * oc_tile_sz;
        const uint32_t n_ic_blk = (cin + 31u) / 32u;
        const uint64_t w_bytes = static_cast<uint64_t>(n_ic_blk) * kh * kw * oc_pad * 64u;
        const uint64_t gx = static_cast<uint64_t>(n_oc_t) * n_ow_t * n_oh_t;
        if (w_bytes <= (64ULL << 20) && gx > 0u && gx <= 0xffffffffULL) {
            void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
            if (w_pk) {
                ArgBuf pa;
                pa.ptr(ker->data); pa.ptr(w_pk);
                pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
                pa.u32(kw); pa.u32(kh); pa.u32(cin); pa.u32(cout); pa.u32(oc_pad);
                pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
                if (!launch_args(runtime, "k_w12_conv2d_pack_w_f16",
                                 n_ic_blk, grid_for(oc_pad, 8), 1, 256, 1, 1, pa)) return false;
                if (!runtime.barrier()) return false;
                ArgBuf wa;
                wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
                wa.u32(kw); wa.u32(kh); wa.u32(cin); wa.u32(cout); wa.u32(oc_pad); wa.u32(n_ic_blk);
                wa.u32(iw); wa.u32(ih); wa.u32(ow); wa.u32(oh); wa.i32(p0); wa.i32(p1);
                wa.u32(n_oc_t); wa.u32(n_ow_t);
                wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
                wa.u64(dst->nb[1]); wa.u64(dst->nb[2]); wa.u64(dst->nb[3]);
                return launch_args(runtime,
                                   use_128 ? "k_w12_conv2d_wmma_128x128_bk32_f16"
                                           : "k_w12_conv2d_wmma_64x128_bk32_f16",
                                   static_cast<uint32_t>(gx), 1, nbatch, 128, 1, 1, wa);
            }
        }
    }
    const uint32_t ic_pad = (cin + 15u) & ~15u;
    const uint64_t w_bytes = static_cast<uint64_t>(kh) * kw * cout * ic_pad * 2u;
    if (w_bytes > (64ULL << 20)) return false;
    void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
    if (!w_pk) return false;
    ArgBuf pa;
    pa.ptr(ker->data); pa.ptr(w_pk);
    pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
    pa.u32(kw); pa.u32(kh); pa.u32(cin); pa.u32(cout); pa.u32(ic_pad);
    pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
    if (!launch_args(runtime, "k_conv2d_pack_w_f16", grid_for(ic_pad, 32), cout, kh * kw, 32, 1, 1, pa)) return false;
    if (!runtime.barrier()) return false;
    const uint32_t n_oc_t = (cout + 127u) / 128u;
    const uint32_t n_ow_t = (ow + 31u) / 32u;
    const uint32_t n_oh_t = (oh + 3u) / 4u;
    ArgBuf wa;
    wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
    wa.u32(kw); wa.u32(kh); wa.u32(cin); wa.u32(cout); wa.u32(ic_pad);
    wa.u32(iw); wa.u32(ih); wa.u32(ow); wa.u32(oh); wa.i32(p0); wa.i32(p1);
    wa.u32(n_oc_t); wa.u32(n_ow_t);
    wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
    wa.u64(dst->nb[1]); wa.u64(dst->nb[2]); wa.u64(dst->nb[3]);
    return launch_args(runtime, "k_conv2d_wmma_128x128_f16",
                       n_oc_t * n_ow_t * n_oh_t, 1, nbatch, 256, 1, 1, wa);
}

bool dispatch_conv3d_wmma_direct(KfdRuntime& runtime, KfdRegistry* registry,
                                  const ggml_tensor* ker, const ggml_tensor* inp,
                                  const ggml_tensor* dst, uint32_t IC, uint32_t OC,
                                  uint32_t ow, uint32_t oh, uint32_t od, uint32_t nbatch,
                                  int32_t p0, int32_t p1, int32_t p2) {
    const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
    const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
    const uint32_t kd = static_cast<uint32_t>(ker->ne[2]);
    const uint32_t iw = static_cast<uint32_t>(inp->ne[0]);
    const uint32_t ih = static_cast<uint32_t>(inp->ne[1]);
    const uint32_t id = static_cast<uint32_t>(inp->ne[2]);
    if (kw == 0u || kh == 0u || kd == 0u || ow == 0u || oh == 0u || od == 0u || OC == 0u || nbatch == 0u) return true;
    if (kfd_w12_conv_enabled() && kw <= 3u && kh <= 3u && kd <= 3u && IC > 0u &&
        inp->nb[0] == 4u && (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32)) {
        const uint32_t n_ow_t = (ow + 31u) / 32u;
        const uint32_t n_oh_t = (oh + 3u) / 4u;
        const uint32_t n_oc_128 = (OC + 127u) / 128u;
        const uint64_t wgs_128 = static_cast<uint64_t>(n_oc_128) * n_ow_t * n_oh_t * od * nbatch;
        const bool use_128 = (OC >= 128u && wgs_128 >= 200u);
        const uint32_t oc_tile_sz = use_128 ? 128u : 64u;
        const uint32_t n_oc_t = (OC + oc_tile_sz - 1u) / oc_tile_sz;
        const uint32_t oc_pad = n_oc_t * oc_tile_sz;
        const uint32_t n_ic_blk = (IC + 31u) / 32u;
        const uint64_t w_bytes = static_cast<uint64_t>(kd) * n_ic_blk * kh * kw * oc_pad * 64u;
        const uint64_t gx = static_cast<uint64_t>(n_oc_t) * n_ow_t * n_oh_t * od;
        if (w_bytes <= (64ULL << 20) && gx > 0u && gx <= 0xffffffffULL) {
            void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
            if (w_pk) {
                ArgBuf pa;
                pa.ptr(ker->data); pa.ptr(w_pk);
                pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
                pa.u32(kw); pa.u32(kh); pa.u32(kd); pa.u32(IC); pa.u32(OC); pa.u32(oc_pad); pa.u32(n_ic_blk);
                pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
                if (!launch_args(runtime, "k_w12_conv3d_pack_w_f16",
                                 n_ic_blk, grid_for(oc_pad, 4), 1, 128, 1, 1, pa)) return false;
                if (!runtime.barrier()) return false;
                const uint64_t d_nb1 = static_cast<uint64_t>(ow) * 4u;
                const uint64_t d_nb2 = d_nb1 * oh;
                const uint64_t d_nb3 = d_nb2 * od;
                ArgBuf wa;
                wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
                wa.u32(kw); wa.u32(kh); wa.u32(kd); wa.u32(IC); wa.u32(OC); wa.u32(oc_pad); wa.u32(n_ic_blk);
                wa.u32(iw); wa.u32(ih); wa.u32(id); wa.u32(ow); wa.u32(oh); wa.u32(od);
                wa.i32(p0); wa.i32(p1); wa.i32(p2);
                wa.u32(n_oc_t); wa.u32(n_ow_t); wa.u32(n_oh_t);
                wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
                wa.u64(d_nb1); wa.u64(d_nb2); wa.u64(d_nb3);
                return launch_args(runtime,
                                   use_128 ? "k_w12_conv3d_wmma_128x128_bk32_f16"
                                           : "k_w12_conv3d_wmma_64x128_bk32_f16",
                                   static_cast<uint32_t>(gx), 1, nbatch, 128, 1, 1, wa);
            }
        }
    }
    const uint32_t ic_pad = (IC + 15u) & ~15u;
    const uint64_t w_bytes = static_cast<uint64_t>(kd) * kh * kw * OC * ic_pad * 2u;
    if (w_bytes > (64ULL << 20)) return false;
    void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
    if (!w_pk) return false;
    ArgBuf pa;
    pa.ptr(ker->data); pa.ptr(w_pk);
    pa.u32(ker->type == GGML_TYPE_F16 ? 1u : 0u);
    pa.u32(kw); pa.u32(kh); pa.u32(kd); pa.u32(IC); pa.u32(OC); pa.u32(ic_pad);
    pa.u64(ker->nb[0]); pa.u64(ker->nb[1]); pa.u64(ker->nb[2]); pa.u64(ker->nb[3]);
    if (!launch_args(runtime, "k_conv3d_pack_w_f16", grid_for(ic_pad, 32), OC, kd * kh * kw, 32, 1, 1, pa)) return false;
    if (!runtime.barrier()) return false;
    const uint32_t n_oc_t = (OC + 127u) / 128u;
    const uint32_t n_ow_t = (ow + 15u) / 16u;
    const uint32_t n_oh_t = (oh + 3u) / 4u;
    const uint32_t n_od_t = (od + 1u) / 2u;
    const uint64_t d_nb1 = static_cast<uint64_t>(ow) * 4u;
    const uint64_t d_nb2 = d_nb1 * oh;
    const uint64_t d_nb3 = d_nb2 * od;
    ArgBuf wa;
    wa.ptr(w_pk); wa.ptr(inp->data); wa.ptr(dst->data);
    wa.u32(kw); wa.u32(kh); wa.u32(kd); wa.u32(IC); wa.u32(OC); wa.u32(ic_pad);
    wa.u32(iw); wa.u32(ih); wa.u32(id); wa.u32(ow); wa.u32(oh); wa.u32(od);
    wa.i32(p0); wa.i32(p1); wa.i32(p2);
    wa.u32(n_oc_t); wa.u32(n_ow_t); wa.u32(n_oh_t);
    wa.u64(inp->nb[1]); wa.u64(inp->nb[2]); wa.u64(inp->nb[3]);
    wa.u64(d_nb1); wa.u64(d_nb2); wa.u64(d_nb3);
    return launch_args(runtime, "k_conv3d_wmma_128x128_f16",
                       n_oc_t * n_ow_t * n_oh_t * n_od_t, 1, nbatch, 256, 1, 1, wa);
}

struct FaGateOpt {
    const ggml_tensor* gate;
    const ggml_tensor* out;
    uint32_t umode; // 0=sigmoid, 1=silu
    bool applied;
};

static void* w9a_ensure_moe_tasks(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* ids) {
    if (!registry || !ids || !ids->data) return nullptr;
    const uint32_t n_slots  = static_cast<uint32_t>(ids->ne[0]);
    const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
    if (n_slots < 1u || n_slots > 16u || n_tokens < 2u || n_tokens > 8u) return nullptr;
    const uint32_t P = n_slots * n_tokens;
    if (P > 128u) return nullptr;
    auto& wc = registry->w9a_moe_cache;
    if (wc.valid && wc.ids_ptr == ids->data && wc.n_slots == n_slots && wc.n_tokens == n_tokens &&
        wc.ids_nb0 == ids->nb[0] && wc.ids_nb1 == ids->nb[1] && registry->moe_buf_bytes >= 4096u) {
        return wc.p_tasks;
    }
    void* buf = registry->ensure_moe_buf(4096u);
    if (!buf) return nullptr;
    if (registry->moe_buf_in_use) {
        if (!runtime.barrier()) return nullptr;
        registry->clear_in_use();
    }
    registry->moe_cache.valid = false;
    ArgBuf ga;
    ga.ptr(ids->data); ga.ptr(buf);
    ga.u32(n_slots); ga.u32(n_tokens);
    ga.u64(ids->nb[0]); ga.u64(ids->nb[1]);
    if (P <= 32u) {
        if (!launch_args(runtime, "k_w9a_moe_group_p32", 1, 1, 1, 32, 1, 1, ga)) return nullptr;
    } else {
        if (!launch_args(runtime, "k_w9a_moe_group_m2_8", 1, 1, 1, 128, 1, 1, ga)) return nullptr;
    }
    if (!runtime.barrier()) return nullptr;
    registry->clear_in_use();
    const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
    wc = {true, ids->data, ilo, ilo + ggml_nbytes(ids), n_slots, n_tokens, ids->nb[0], ids->nb[1], buf};
    return buf;
}

static bool w12_launch_moe_group(
    KfdRuntime& runtime, const ggml_tensor* ids,
    uint8_t* p_meta, uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_desc,
    uint32_t n_experts, uint32_t n_slots, uint32_t n_tokens, uint32_t tile_bn) {
    if (kfd_w12_pack_enabled() && p_tokpos != nullptr) {
        ArgBuf gargs;
        gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_tokpos); gargs.ptr(p_desc);
        gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
        gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
        return launch_args(runtime, "k_w12_moe_group_pairs", 1, 1, 1, 256, 1, 1, gargs);
    }
    ArgBuf gargs;
    gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
    gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
    gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
    return launch_args(runtime, "k_moe_group_pairs", 1, 1, 1, 256, 1, 1, gargs);
}

static bool w12_launch_moe_pack_b(
    KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* b,
    uint8_t* p_pairs, uint8_t* p_tokpos, uint8_t* p_meta, uint8_t* p_bpad,
    uint32_t n_tokens, uint32_t n_slots, uint32_t k, uint32_t k_pad,
    uint64_t d_nb1, uint64_t bpad_sz, bool moe_bf16) {
    const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
    const uint32_t P_tot = n_slots * n_tokens;
    if (kfd_w12_pack_enabled()) {
        const uint32_t cpr = (k_pad + 255u) >> 8;
        if (b_ne1_u == 1u && p_tokpos != nullptr) {
            const void* src_ptr = b->data;
            uint32_t src_btype = static_cast<uint32_t>(type_code(b->type));
            uint64_t src_nb2 = b->nb[2];
            bool src_from_cache = false;
            if (registry) {
                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                    auto& sl = registry->pack_slots[s];
                    const auto& pc = sl.cache;
                    const bool rows_match = (pc.batch2 == 1u && pc.batch3 == 1u && pc.m == n_tokens) ||
                                            (pc.batch_contig && static_cast<uint64_t>(pc.m) * pc.batch2 * pc.batch3 == n_tokens);
                    if (pc.valid && pc.is_bf16 == moe_bf16 && pc.src_type == static_cast<int>(b->type) &&
                        pc.src_ptr == b->data && pc.k == k && pc.k_pad == k_pad && rows_match &&
                        (n_tokens == 1u || pc.s_nb1 == b->nb[2])) {
                        sl.cache.lru = ++registry->pack_lru_clock;
                        src_ptr = pc.dst_ptr;
                        src_btype = moe_bf16 ? 2u : 1u;
                        src_nb2 = pc.d_nb1;
                        src_from_cache = true;
                        break;
                    }
                }
            }
            const bool al16 = src_from_cache ||
                (((reinterpret_cast<uintptr_t>(src_ptr) | (n_tokens > 1u ? src_nb2 : 0ULL)) & 15u) == 0ULL);
            const uint64_t tw = static_cast<uint64_t>(n_tokens) * cpr;
            if (al16 && tw > 0 && tw <= 0xffffffffULL) {
                const uint64_t src_bytes = static_cast<uint64_t>(n_tokens) * k * (src_btype == 0u ? 4ULL : 2ULL);
                uint32_t flags = 0u;
                if (src_bytes > (24ULL << 20)) flags |= 1u;
                if (bpad_sz > (24ULL << 20))   flags |= 2u;
                ArgBuf sargs;
                sargs.ptr(src_ptr); sargs.ptr(p_tokpos); sargs.ptr(p_bpad);
                sargs.u32(n_tokens); sargs.u32(n_slots); sargs.u32(k); sargs.u32(k_pad); sargs.u32(src_btype);
                sargs.u64(src_nb2); sargs.u64(d_nb1); sargs.u32(flags);
                return launch_args(runtime, moe_bf16 ? "k_w12_moe_scatter_b_bf16_pad" : "k_w12_moe_scatter_b_f16_pad",
                                   grid_for(tw, 8u), 1, 1, 256, 1, 1, sargs);
            }
        }
        const bool al16 = ((reinterpret_cast<uintptr_t>(b->data) |
                            (b_ne1_u > 1u ? b->nb[1] : 0ULL) |
                            (n_tokens > 1u ? b->nb[2] : 0ULL)) & 15u) == 0ULL;
        const uint64_t tw = static_cast<uint64_t>(P_tot) * cpr;
        if (al16 && tw > 0 && tw <= 0xffffffffULL) {
            const uint32_t btype = static_cast<uint32_t>(type_code(b->type));
            const uint64_t src_bytes = static_cast<uint64_t>(n_tokens) * b_ne1_u * k * (btype == 0u ? 4ULL : 2ULL);
            uint32_t flags = 0u;
            if (src_bytes > (24ULL << 20)) flags |= 1u;
            if (bpad_sz > (24ULL << 20))   flags |= 2u;
            ArgBuf bargs;
            bargs.ptr(b->data); bargs.ptr(p_pairs); bargs.ptr(p_meta); bargs.ptr(p_bpad);
            bargs.u32(k); bargs.u32(k_pad); bargs.u32(b_ne1_u); bargs.u32(btype);
            bargs.u64(b->nb[1]); bargs.u64(b->nb[2]); bargs.u64(d_nb1); bargs.u32(flags);
            return launch_args(runtime, moe_bf16 ? "k_w12_moe_gather_b_bf16_pad" : "k_w12_moe_gather_b_f16_pad",
                               grid_for(tw, 8u), 1, 1, 256, 1, 1, bargs);
        }
    }
    ArgBuf bargs;
    bargs.ptr(b->data); bargs.ptr(p_pairs); bargs.ptr(p_meta); bargs.ptr(p_bpad);
    bargs.u32(k); bargs.u32(k_pad); bargs.u32(b_ne1_u);
    bargs.u32(static_cast<uint32_t>(type_code(b->type)));
    bargs.u64(b->nb[1]); bargs.u64(b->nb[2]); bargs.u64(d_nb1);
    return launch_args(runtime, moe_bf16 ? "k_moe_gather_b_bf16_pad" : "k_moe_gather_b_f16_pad",
                       grid_for(k_pad / 8u, 32), grid_for(P_tot, 8), 1, 256, 1, 1, bargs);
}

bool dispatch_op(KfdRuntime& runtime, KfdRegistry* registry, const ggml_tensor* node, bool src0_readonly = false, FaGateOpt* fa_gate = nullptr, bool dual_pack_b = false) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const uint32_t ne0 = static_cast<uint32_t>(node->ne[0]);
    const uint32_t ne1 = static_cast<uint32_t>(node->ne[1]);
    const uint32_t ne2 = static_cast<uint32_t>(node->ne[2]);
    const uint32_t ne3 = static_cast<uint32_t>(node->ne[3]);
    const uint64_t total = static_cast<uint64_t>(ggml_nelements(node));

    switch (node->op) {
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            if (src0->type == node->type && !ggml_is_quantized(src0->type) &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(node)) {
                const uint64_t nbytes = static_cast<uint64_t>(ggml_nbytes(node));
                if ((nbytes & 3u) == 0 && (nbytes >> 2) <= 0xffffffffULL &&
                    ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(node->data)) & 3u) == 0) {
                    const uint32_t n32 = static_cast<uint32_t>(nbytes >> 2);
                    const char* kernel = pick_elem_kernel(registry, "k_copy_f32", "k_copy_f32_v4",
                                                          n32, src0->data, nullptr, node->data);
                    return launch_copy(runtime, src0->data, node->data, n32, kernel);
                }
            }
            const bool src_q = ggml_is_quantized(src0->type);
            const bool dst_q = ggml_is_quantized(node->type);
            if (src_q && !dst_q) {
                const uint32_t blk = static_cast<uint32_t>(ggml_blck_size(src0->type));
                const uint32_t total_blocks = static_cast<uint32_t>(ggml_nelements(src0) / blk);
                const bool d_contig = ggml_is_contiguous(node);
                std::string name = std::string("k_copy_dequant_") + type_suffix(src0->type);
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(static_cast<uint32_t>(src0->ne[0] / blk));
                args.u32(static_cast<uint32_t>(src0->ne[1]));
                args.u32(static_cast<uint32_t>(src0->ne[2]));
                args.u32(static_cast<uint32_t>(src0->ne[3]));
                args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
                args.u32(total_blocks);
                args.u32(d_contig ? 1u : 0u);
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                const uint64_t work = d_contig ? static_cast<uint64_t>(total_blocks) * blk : total_blocks;
                return launch_args(runtime, name.c_str(), grid_for(work, 256), 1, 1, 256, 1, 1, args);
            }
            if (!src_q && dst_q) {
                const uint32_t blk = static_cast<uint32_t>(ggml_blck_size(node->type));
                const uint32_t total_blocks = static_cast<uint32_t>(ggml_nelements(node) / blk);
                const bool has_warp_q = (src0->type == GGML_TYPE_F32 && src0->nb[0] == 4u &&
                                         (node->type == GGML_TYPE_Q8_0 || node->type == GGML_TYPE_Q4_0 ||
                                          node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K ||
                                          node->type == GGML_TYPE_Q6_K || node->type == GGML_TYPE_IQ4_XS));
                if (has_warp_q) {
                    const bool use_w12_q = kfd_w12_quant_enabled() &&
                        (node->type == GGML_TYPE_Q6_K || node->type == GGML_TYPE_IQ4_XS);
                    const bool use_w8a_q = !use_w12_q && kfd_w8a_quant_enabled() &&
                        (node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K);
                    const char* wname = use_w12_q
                        ? (node->type == GGML_TYPE_Q6_K ? "k_w12_quant_q6_k" : "k_w12_quant_iq4_xs")
                        : use_w8a_q
                        ? (node->type == GGML_TYPE_Q4_K ? "k_w8a_quant_warp_q4_k"
                         : "k_w8a_quant_warp_q5_k")
                        : (node->type == GGML_TYPE_Q8_0 ? "k_quant_warp_q8_0"
                         : node->type == GGML_TYPE_Q4_0 ? "k_quant_warp_q4_0"
                         : node->type == GGML_TYPE_Q4_K ? "k_quant_warp_q4_k"
                         : node->type == GGML_TYPE_Q5_K ? "k_quant_warp_q5_k"
                         : node->type == GGML_TYPE_Q6_K ? "k_quant_warp_q6_k"
                         : "k_quant_warp_iq4_xs");
                    ArgBuf wargs;
                    wargs.ptr(src0->data); wargs.ptr(node->data);
                    wargs.u32(static_cast<uint32_t>(node->ne[0] / blk));
                    wargs.u32(static_cast<uint32_t>(node->ne[1]));
                    wargs.u32(static_cast<uint32_t>(node->ne[2]));
                    wargs.u32(static_cast<uint32_t>(node->ne[3]));
                    wargs.u32(total_blocks);
                    wargs.u64(src0->nb[1]); wargs.u64(src0->nb[2]); wargs.u64(src0->nb[3]);
                    wargs.u64(node->nb[0]); wargs.u64(node->nb[1]); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                    const uint32_t sb_per_wg = (node->type == GGML_TYPE_Q8_0 || node->type == GGML_TYPE_Q4_0) ? 32u
                        : ((node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K) ? 16u : 8u);
                    return launch_args_static(runtime, wname, grid_for(total_blocks, sb_per_wg), 1, 1, 128, 1, 1, wargs);
                }
                std::string name = std::string("k_copy_quant_") + type_suffix(node->type);
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(static_cast<uint32_t>(ggml_type_size(src0->type)));
                args.u32(static_cast<uint32_t>(type_code(src0->type)));
                args.u32(static_cast<uint32_t>(node->ne[0] / blk));
                args.u32(static_cast<uint32_t>(node->ne[1]));
                args.u32(static_cast<uint32_t>(node->ne[2]));
                args.u32(static_cast<uint32_t>(node->ne[3]));
                args.u32(total_blocks);
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                const bool q_single = (node->type == GGML_TYPE_Q2_K || node->type == GGML_TYPE_Q3_K ||
                                       node->type == GGML_TYPE_Q4_K || node->type == GGML_TYPE_Q5_K ||
                                       node->type == GGML_TYPE_Q6_K || node->type == GGML_TYPE_IQ4_NL ||
                                       node->type == GGML_TYPE_IQ4_XS);
                return launch_args(runtime, name.c_str(), q_single ? total_blocks : grid_for(total_blocks, 32), 1, 1, 32, 1, 1, args);
            }
            if (src0->type == node->type) {
                const bool quant = ggml_is_quantized(src0->type);
                const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
                if (!quant && (es == 4u || es == 2u) && ggml_are_same_shape(src0, node)) {
                    const uintptr_t sa = reinterpret_cast<uintptr_t>(src0->data);
                    const uintptr_t da = reinterpret_cast<uintptr_t>(node->data);
                    const bool ptr_al = ((sa | da) & (es - 1u)) == 0;
                    // Fast 64x64 diagonal-swizzled (W12) / 32x32 LDS tiled transpose
                    if (ptr_al && src0->nb[1] == es && node->nb[0] == es &&
                        src0->nb[0] > es && ne0 > 1u && ne1 > 1u &&
                        ((src0->nb[0] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0) {
                        const uint64_t gz = static_cast<uint64_t>(ne2) * ne3;
                        if (kfd_w12_lay_enabled() && gz > 0 && gz <= 0xffffffffULL) {
                            const uint32_t tx_tiles = (ne0 + 63u) / 64u;
                            const uint32_t ty_tiles = (ne1 + 63u) / 64u;
                            const KfdFastDiv32 fd_tx  = kfd_make_fast_div32(tx_tiles);
                            const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2);
                            const uint64_t tbytes = static_cast<uint64_t>(ne0) * ne1 * gz * es;
                            const bool use_nt = tbytes >= (24ULL << 20);
                            const char* kname = (es == 4u)
                                ? (use_nt ? "k_w12_transpose_u32_nt" : "k_w12_transpose_u32")
                                : (use_nt ? "k_w12_transpose_u16_nt" : "k_w12_transpose_u16");
                            ArgBuf targs;
                            targs.ptr(src0->data); targs.ptr(node->data);
                            targs.u32(ne0); targs.u32(ne1); targs.u32(ne2); targs.u32(ne3);
                            targs.u64(src0->nb[0]); targs.u64(src0->nb[2]); targs.u64(src0->nb[3]);
                            targs.u64(node->nb[1]); targs.u64(node->nb[2]); targs.u64(node->nb[3]);
                            targs.u32(tx_tiles); targs.u32(ty_tiles);
                            targs.u32(fd_tx.mul); targs.u32(fd_tx.sh);
                            targs.u32(fd_ne2.mul); targs.u32(fd_ne2.sh);
                            return launch_args(runtime, kname,
                                               ty_tiles, tx_tiles, static_cast<uint32_t>(gz), 256, 1, 1, targs);
                        }
                        const uint32_t tx_tiles = (ne0 + 31u) / 32u;
                        const uint32_t ty_tiles = (ne1 + 31u) / 32u;
                        if (gz <= 0xffffffffULL) {
                            ArgBuf targs;
                            targs.ptr(src0->data); targs.ptr(node->data);
                            targs.u32(ne0); targs.u32(ne1); targs.u32(ne2); targs.u32(ne3);
                            targs.u64(src0->nb[0]); targs.u64(src0->nb[2]); targs.u64(src0->nb[3]);
                            targs.u64(node->nb[1]); targs.u64(node->nb[2]); targs.u64(node->nb[3]);
                            targs.u32(tx_tiles); targs.u32(ty_tiles);
                            return launch_args(runtime, es == 4u ? "k_transpose_u32" : "k_transpose_u16",
                                               tx_tiles, ty_tiles, static_cast<uint32_t>(gz), 256, 1, 1, targs);
                        }
                    }
                    // Fast coalesced dim0-contiguous copy (f32x4 vectorized when 16B aligned!)
                    if (ptr_al && src0->nb[0] == es && node->nb[0] == es &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0) {
                        const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                        if (rows > 0 && rows <= 0xffffffffULL) {
                            ArgBuf cargs;
                            cargs.ptr(src0->data); cargs.ptr(node->data);
                            cargs.u32(ne0); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                            cargs.u64(src0->nb[1]); cargs.u64(src0->nb[2]); cargs.u64(src0->nb[3]);
                            cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                            if (es == 4u && (ne0 & 3u) == 0 && aligned16(src0->data) && aligned16(node->data) &&
                                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                                return launch_args(runtime, "k_copy_contig0_u32_v4",
                                                   grid_for(ne0 >> 2, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, cargs);
                            }
                            return launch_args(runtime, es == 4u ? "k_copy_contig0_u32" : "k_copy_contig0_u16",
                                               grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, cargs);
                        }
                    }
                }
                const uint32_t blk = quant ? static_cast<uint32_t>(ggml_blck_size(src0->type)) : 1u;
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.u32(es);
                args.u32(static_cast<uint32_t>(src0->ne[0] / blk));
                args.u32(static_cast<uint32_t>(src0->ne[1]));
                args.u32(static_cast<uint32_t>(src0->ne[2]));
                args.u32(static_cast<uint32_t>(src0->ne[3]));
                args.u32(static_cast<uint32_t>(node->ne[0] / blk));
                args.u32(static_cast<uint32_t>(node->ne[1]));
                args.u32(static_cast<uint32_t>(node->ne[2]));
                args.u32(static_cast<uint32_t>(node->ne[3]));
                args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                const uint64_t units = static_cast<uint64_t>(ggml_nelements(src0)) / blk;
                return launch_args(runtime, "k_copy_raw", grid_for(units, 256), 1, 1, 256, 1, 1, args);
            }
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(node) && total <= 0xffffffffULL && (total & 3u) == 0) {
                const uintptr_t sa = reinterpret_cast<uintptr_t>(src0->data);
                const uintptr_t da = reinterpret_cast<uintptr_t>(node->data);
                const char* cvt = nullptr;
                if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16 && (sa & 15u) == 0 && (da & 7u) == 0) cvt = "k_copy_f32_to_f16_v4";
                else if (src0->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32 && (sa & 7u) == 0 && (da & 15u) == 0) cvt = "k_copy_f16_to_f32_v4";
                else if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_BF16 && (sa & 15u) == 0 && (da & 7u) == 0) cvt = "k_copy_f32_to_bf16_v4";
                else if (src0->type == GGML_TYPE_BF16 && node->type == GGML_TYPE_F32 && (sa & 7u) == 0 && (da & 15u) == 0) cvt = "k_copy_bf16_to_f32_v4";
                if (cvt) {
                    ArgBuf cargs;
                    cargs.ptr(src0->data); cargs.ptr(node->data); cargs.u32(static_cast<uint32_t>(total));
                    return launch_args(runtime, cvt, grid_for(total / 4u, 256), 1, 1, 256, 1, 1, cargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(static_cast<uint32_t>(src0->ne[0]));
            args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_copy_convert", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const char* opname = node->op == GGML_OP_ADD ? "add" :
                                 node->op == GGML_OP_SUB ? "sub" :
                                 node->op == GGML_OP_MUL ? "mul" : "div";
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(src0, src1) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                ggml_is_contiguous(node) && node->op != GGML_OP_DIV) {
                if (total == 0) return true;
                if (kfd_w12_lay_enabled() && total >= 65536ULL && total <= 0xffffffffULL &&
                    (total & 3u) == 0 && registry->tuning.elem_mode != KfdTuning::ElemMode::Scalar &&
                    aligned16(src0->data) && aligned16(src1->data) && aligned16(node->data)) {
                    const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                    const bool use_nt = (total * 4ULL) >= (24ULL << 20);
                    char kname[48];
                    std::snprintf(kname, sizeof(kname), "k_w12_%s_f32_v4x4%s", opname, use_nt ? "_nt" : "");
                    ArgBuf eargs;
                    eargs.ptr(src0->data); eargs.ptr(src1->data); eargs.ptr(node->data);
                    eargs.u32(n4);
                    return launch_args(runtime, kname, grid_for(n4, 1024u), 1, 1, 256, 1, 1, eargs);
                }
                const uint32_t n = static_cast<uint32_t>(total);
                char scalar_name[32], vec4_name[32];
                std::snprintf(scalar_name, sizeof(scalar_name), "k_%s_f32", opname);
                std::snprintf(vec4_name, sizeof(vec4_name), "k_%s_f32_v4", opname);
                const char* kernel = pick_elem_kernel(registry, scalar_name, vec4_name, n,
                                                      src0->data, src1->data, node->data);
                return launch_elementwise(runtime, kernel, src0->data, src1->data, node->data, nullptr, n);
            }
            const uint32_t opcode = node->op == GGML_OP_ADD ? 0u : node->op == GGML_OP_SUB ? 1u :
                                    node->op == GGML_OP_MUL ? 2u : 3u;
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && node->nb[0] == 4u) {
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (rows > 0 && rows <= 0xffffffffULL) {
                    if (src1->ne[0] == node->ne[0] && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                        src1->nb[0] == 4u && (ne0 & 3u) == 0 &&
                        aligned16(src0->data) && aligned16(src1->data) && aligned16(node->data) &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                        ArgBuf bargs;
                        bargs.ptr(src0->data); bargs.ptr(src1->data); bargs.ptr(node->data);
                        bargs.u32(opcode); bargs.u32(ne0); bargs.u32(ne1); bargs.u32(ne2); bargs.u32(ne3);
                        bargs.u64(src0->nb[1]); bargs.u64(src0->nb[2]); bargs.u64(src0->nb[3]);
                        bargs.u64(node->nb[1]); bargs.u64(node->nb[2]); bargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_binary_row_f32_v4",
                                           grid_for(static_cast<uint64_t>(ne0 >> 2) * rows, 256), 1, 1, 256, 1, 1, bargs);
                    }
                    const uint32_t bne0 = static_cast<uint32_t>(src1->ne[0]);
                    if ((ne0 & 3u) == 0 && (bne0 == 1u || ((bne0 & 3u) == 0 && src1->nb[0] == 4u)) &&
                        aligned16(src0->data) && aligned16(node->data) &&
                        ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0 &&
                        (bne0 == 1u || (aligned16(src1->data) && ((src1->nb[1] | src1->nb[2] | src1->nb[3]) & 15u) == 0))) {
                        ArgBuf vargs;
                        vargs.ptr(src0->data); vargs.ptr(src1->data); vargs.ptr(node->data);
                        vargs.u32(opcode); vargs.u32(ne0); vargs.u32(ne1); vargs.u32(ne2); vargs.u32(ne3);
                        vargs.u32(bne0); vargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        vargs.u32(static_cast<uint32_t>(src1->ne[2])); vargs.u32(static_cast<uint32_t>(src1->ne[3]));
                        vargs.u64(src0->nb[1]); vargs.u64(src0->nb[2]); vargs.u64(src0->nb[3]);
                        vargs.u64(src1->nb[1]); vargs.u64(src1->nb[2]); vargs.u64(src1->nb[3]);
                        vargs.u64(node->nb[1]); vargs.u64(node->nb[2]); vargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_binary_bcast_f32_v4",
                                           grid_for(static_cast<uint64_t>(ne0 >> 2) * rows, 256), 1, 1, 256, 1, 1, vargs);
                    }
                    ArgBuf bargs;
                    bargs.ptr(src0->data); bargs.ptr(src1->data); bargs.ptr(node->data);
                    bargs.u32(opcode); bargs.u32(ne0); bargs.u32(ne1); bargs.u32(ne2); bargs.u32(ne3);
                    bargs.u32(static_cast<uint32_t>(src1->ne[0])); bargs.u32(static_cast<uint32_t>(src1->ne[1]));
                    bargs.u32(static_cast<uint32_t>(src1->ne[2])); bargs.u32(static_cast<uint32_t>(src1->ne[3]));
                    bargs.u64(src0->nb[1]); bargs.u64(src0->nb[2]); bargs.u64(src0->nb[3]);
                    bargs.u64(src1->nb[0]); bargs.u64(src1->nb[1]); bargs.u64(src1->nb[2]); bargs.u64(src1->nb[3]);
                    bargs.u64(node->nb[1]); bargs.u64(node->nb[2]); bargs.u64(node->nb[3]);
                    return launch_args(runtime, "k_binary_bcast_f32",
                                       grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, bargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(type_code(src1->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(opcode);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.u32(static_cast<uint32_t>(src1->ne[2])); args.u32(static_cast<uint32_t>(src1->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_binary_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SCALE: {
            const float s = op_f32(node, 0);
            const float b = op_f32(node, 1);
            const uint32_t n = static_cast<uint32_t>(total);
            const char* suffix = type_suffix(src0->type);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 29u, s, b, 0.0f, 0.0f);
            }
            if (src0->type == GGML_TYPE_F32 && b == 0.0f && aligned16(node->data)) {
                const char* kernel = pick_elem_kernel(registry, "k_scale_f32", "k_scale_f32_v4", n,
                                                      src0->data, nullptr, node->data);
                return launch_elementwise(runtime, kernel, src0->data, nullptr, node->data, &s, n);
            }
            std::string name = std::string("k_scale_bias_") + suffix;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.f32(s); args.f32(b); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_FILL: {
            const float value = op_f32(node, 0);
            const uint32_t n = static_cast<uint32_t>(total);
            if (src0->type == GGML_TYPE_F32) return launch_fill_f32(runtime, node->data, value, n);
            std::string name = std::string("k_fill_") + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(node->data); args.f32(value); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CLAMP: {
            const float minv = op_f32(node, 0);
            const float maxv = op_f32(node, 1);
            const uint32_t n = static_cast<uint32_t>(total);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 27u, minv, maxv, 0.0f, 0.0f);
            }
            std::string name = std::string("k_clamp_") + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.f32(minv); args.f32(maxv); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_LEAKY_RELU: {
            const float slope = op_f32(node, 0);
            const uint32_t n = static_cast<uint32_t>(total);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                return launch_unary_generic(runtime, node, 28u, slope, 0.0f, 0.0f, 0.0f);
            }
            std::string name = std::string("k_leaky_relu_") + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.f32(slope); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_UNARY: {
            const int32_t uop = op_i32(node, 0);
            const char* suffix = type_suffix(src0->type);
            const uint32_t n = static_cast<uint32_t>(total);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                const uint32_t code = unary_generic_code(uop);
                if (code == 0xffffffffu) return false;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                if (uop == GGML_UNARY_OP_XIELU) {
                    p0 = op_f32(node, 1); p1 = op_f32(node, 2);
                    p2 = op_f32(node, 3); p3 = op_f32(node, 4);
                }
                return launch_unary_generic(runtime, node, code, p0, p1, p2, p3);
            }
            if (uop == GGML_UNARY_OP_XIELU) {
                std::string name = std::string("k_xielu_") + suffix;
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data);
                args.f32(op_f32(node, 1)); args.f32(op_f32(node, 2));
                args.f32(op_f32(node, 3)); args.f32(op_f32(node, 4));
                args.u32(n);
                return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
            }
            const char* uname = unary_name(static_cast<enum ggml_unary_op>(uop));
            if (!uname) return false;
            if (src0->type == GGML_TYPE_F32 && (n & 3u) == 0 && aligned16(src0->data) && aligned16(node->data)) {
                const bool has_v4 = (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID ||
                                     uop == GGML_UNARY_OP_SOFTPLUS || uop == GGML_UNARY_OP_GELU ||
                                     uop == GGML_UNARY_OP_GELU_ERF || uop == GGML_UNARY_OP_GELU_QUICK ||
                                     uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_EXP ||
                                     uop == GGML_UNARY_OP_TANH || uop == GGML_UNARY_OP_NEG ||
                                     uop == GGML_UNARY_OP_ABS);
                if (has_v4) {
                    char v4name[48];
                    std::snprintf(v4name, sizeof(v4name), "k_unary_%s_f32_v4", uname);
                    ArgBuf args;
                    args.ptr(src0->data); args.ptr(node->data); args.u32(n);
                    return launch_args(runtime, v4name, grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
                }
            }
            std::string name = std::string("k_unary_") + uname + "_" + suffix;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS: {
            const char* opname = node->op == GGML_OP_SQR ? "sqr" : node->op == GGML_OP_SQRT ? "sqrt" :
                                 node->op == GGML_OP_LOG ? "log" : node->op == GGML_OP_SIN ? "sin" : "cos";
            const uint32_t n = static_cast<uint32_t>(total);
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(node)) {
                const uint32_t code = node->op == GGML_OP_SQR ? 22u : node->op == GGML_OP_SQRT ? 23u :
                                      node->op == GGML_OP_LOG ? 24u : node->op == GGML_OP_SIN ? 25u : 26u;
                return launch_unary_generic(runtime, node, code, 0.0f, 0.0f, 0.0f, 0.0f);
            }
            std::string name = std::string("k_") + opname + "_" + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.u32(n);
            return launch_args(runtime, name.c_str(), grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_GLU: {
            const int32_t gop = op_i32(node, 0);
            const char* gname = glu_name(static_cast<enum ggml_glu_op>(gop));
            if (!gname) return false;
            const uint32_t nc = static_cast<uint32_t>(node->ne[0]);
            const uint32_t rows = static_cast<uint32_t>(node->ne[1] * node->ne[2] * node->ne[3]);
            const uint32_t swapped = static_cast<uint32_t>(op_i32(node, 1));
            const uint32_t split = src1 ? 1u : 0u;
            std::string name = std::string("k_glu_") + gname + "_" + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data);
            args.ptr(src1 ? src1->data : src0->data);
            args.ptr(node->data);
            args.u32(nc); args.u32(swapped); args.u32(split);
            args.f32(op_f32(node, 2)); args.f32(op_f32(node, 3));
            args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1 ? src1->nb[1] : src0->nb[1]);
            args.u64(src1 ? src1->nb[2] : src0->nb[2]);
            args.u64(src1 ? src1->nb[3] : src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            if (src0->type == GGML_TYPE_F32 && (nc & 3u) == 0 && rows > 0 &&
                (gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU || gop == GGML_GLU_OP_REGLU ||
                 gop == GGML_GLU_OP_GEGLU_ERF || gop == GGML_GLU_OP_GEGLU_QUICK) &&
                aligned16(src0->data) && aligned16(src1 ? src1->data : src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0 &&
                (!src1 || ((src1->nb[1] | src1->nb[2] | src1->nb[3]) & 15u) == 0)) {
                if (kfd_w8b_hc_enabled() && gop == GGML_GLU_OP_SWIGLU) {
                    const uint32_t n4 = nc >> 2;
                    if (n4 == 0) return true;
                    const uint64_t row_bytes = static_cast<uint64_t>(nc) * 4u;
                    if (split && src1 &&
                        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(node) &&
                        src0->nb[1] == row_bytes && src1->nb[1] == row_bytes && node->nb[1] == row_bytes) {
                        const uint64_t total4 = static_cast<uint64_t>(n4) * rows;
                        ArgBuf fa;
                        fa.ptr(swapped ? src1->data : src0->data);
                        fa.ptr(swapped ? src0->data : src1->data);
                        fa.ptr(node->data);
                        fa.u64(total4);
                        return launch_args(runtime, "k_w8b_glu_swiglu_f32_v4_flat",
                                           grid_for(total4, 256), 1, 1, 256, 1, 1, fa);
                    }
                    ArgBuf fa;
                    fa.ptr(src0->data); fa.ptr(src1 ? src1->data : src0->data); fa.ptr(node->data);
                    fa.u32(nc); fa.u32(swapped); fa.u32(split);
                    fa.u32(ne1); fa.u32(ne2); fa.u32(ne3);
                    fa.u64(src0->nb[1]); fa.u64(src0->nb[2]); fa.u64(src0->nb[3]);
                    fa.u64(src1 ? src1->nb[1] : src0->nb[1]);
                    fa.u64(src1 ? src1->nb[2] : src0->nb[2]);
                    fa.u64(src1 ? src1->nb[3] : src0->nb[3]);
                    fa.u64(node->nb[1]); fa.u64(node->nb[2]); fa.u64(node->nb[3]);
                    return launch_args(runtime, "k_w8b_glu_swiglu_f32_v4_bx128",
                                       grid_for(n4, 128), rows, 1, 128, 1, 1, fa);
                }
                char v4name[48];
                std::snprintf(v4name, sizeof(v4name), "k_glu_%s_f32_v4", gname);
                const uint32_t gx4 = grid_for(nc / 4u, 256);
                if (gx4 == 0) return true;
                return launch_args(runtime, v4name, gx4, rows, 1, 256, 1, 1, args);
            }
            const uint32_t gx = grid_for(nc, 256);
            if (gx == 0 || rows == 0) return true;
            return launch_args(runtime, name.c_str(), gx, rows, 1, 256, 1, 1, args);
        }
        case GGML_OP_GET_ROWS: {
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t ne10 = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t ne11 = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t nr_total = static_cast<uint32_t>(src1->ne[0] * src1->ne[1] * src1->ne[2]);
            if (nc == 0 || nr_total == 0) return true;
            const bool f32_v4 = (src0->type == GGML_TYPE_F32 && (nc & 3u) == 0 &&
                                 aligned16(src0->data) && aligned16(node->data) &&
                                 ((src0->nb[1] | src0->nb[2] | src0->nb[3] |
                                   node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0);
            std::string name = f32_v4
                ? std::string("k_get_rows_f32_v4")
                : (src0->type == GGML_TYPE_I32
                    ? std::string("k_get_rows_i32")
                    : std::string("k_get_rows_") + type_suffix(src0->type));
            const uint32_t col_tiles = f32_v4 ? (((nc >> 2) + 255u) / 256u) : ((nc + 255u) / 256u);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(nc); args.u32(nr_total); args.u32(ne10); args.u32(ne11); args.u32(col_tiles);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            const uint64_t total_wgs = static_cast<uint64_t>(nr_total) * col_tiles;
            if (total_wgs > 0xffffffffULL) return false;
            return launch_args(runtime, name.c_str(), static_cast<uint32_t>(total_wgs), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SET_ROWS: {
            const ggml_tensor* c = src1;
            const ggml_tensor* a = node->src[2];
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nr_total = static_cast<uint32_t>(src0->ne[1] * src0->ne[2] * src0->ne[3]);
            const bool aq = ggml_is_quantized(a->type);
            std::string name = aq ? (std::string("k_set_rows_") + type_suffix(a->type))
                                  : std::string("k_set_rows");
            int tc = type_code(a->type);
            if (tc < 0) tc = 0;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(a->data); args.ptr(c->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(tc));
            args.u32(c->type == GGML_TYPE_I64 ? 1u : 0u);
            args.u32(nc); args.u32(nr_total);
            args.u32(static_cast<uint32_t>(src0->ne[1])); args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(c->ne[1])); args.u32(static_cast<uint32_t>(c->ne[2]));
            args.u64(c->nb[0]); args.u64(c->nb[1]); args.u64(c->nb[2]);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(a->nb[1]); args.u64(a->nb[2]); args.u64(a->nb[3]);
            if (!aq && src0->type == GGML_TYPE_F32) {
                if (a->type == GGML_TYPE_F16) {
                    return launch_args(runtime, "k_set_rows_f32_to_f16", nr_total, 1, 1, 128, 1, 1, args);
                }
                if (a->type == GGML_TYPE_F32) {
                    return launch_args(runtime, "k_set_rows_f32_to_f32", nr_total, 1, 1, 128, 1, 1, args);
                }
                if (a->type == GGML_TYPE_BF16) {
                    return launch_args(runtime, "k_set_rows_f32_to_bf16", nr_total, 1, 1, 128, 1, 1, args);
                }
            }
            if (aq && src0->type == GGML_TYPE_F32 && (nc & 31u) == 0 &&
                (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q4_1 ||
                 a->type == GGML_TYPE_Q5_0 || a->type == GGML_TYPE_Q5_1)) {
                const uint64_t total_blocks = static_cast<uint64_t>(nr_total) * (nc >> 5);
                if (total_blocks > 0 && total_blocks <= 0xffffffffULL) {
                    std::string wname = std::string("k_set_rows_warp_") + type_suffix(a->type);
                    const uint32_t gx_sr = (nr_total <= 32u) ? grid_for(total_blocks, 4) : nr_total;
                    return launch_args(runtime, wname.c_str(), gx_sr, 1, 1, 128, 1, 1, args);
                }
            }
            return launch_args(runtime, name.c_str(), nr_total, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_MUL_MAT: {
            const ggml_tensor* a = src0;
            const ggml_tensor* b = src1;
            if (op_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD && node->type == GGML_TYPE_F32) {
                const uint32_t n = static_cast<uint32_t>(b->ne[0]);
                const uint32_t ne11 = static_cast<uint32_t>(b->ne[1]);
                const uint32_t ne12 = static_cast<uint32_t>(b->ne[2]);
                const uint32_t ne13 = static_cast<uint32_t>(b->ne[3]);
                const uint64_t rows = static_cast<uint64_t>(ne11) * ne12 * ne13;
                if (n == 0 || rows == 0) return true;
                ArgBuf args;
                args.ptr(b->data); args.ptr(node->data);
                args.u32(n);
                args.u32(b->type == GGML_TYPE_F16 ? 1u : 0u);
                args.u32(ne11); args.u32(ne12); args.u32(ne13);
                args.u64(b->nb[1]); args.u64(b->nb[2]); args.u64(b->nb[3]);
                args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                const char* kname = n <= 2048u ? "k_fwht_lds_f32" : "k_fwht_global_f32";
                return launch_args(runtime, kname, static_cast<uint32_t>(rows), 1, 1, 256, 1, 1, args);
            }
            const ggml_tensor* sa = node->src[2];
            const uint32_t n = static_cast<uint32_t>(a->ne[1]);
            const uint32_t m = static_cast<uint32_t>(b->ne[1]);
            const uint32_t k = static_cast<uint32_t>(a->ne[0]);
            const uint32_t btype = static_cast<uint32_t>(type_code(b->type));
            const uint32_t dtype = static_cast<uint32_t>(type_code(node->type));
            const uint32_t batch2 = static_cast<uint32_t>(b->ne[2]);
            const uint32_t batch3 = static_cast<uint32_t>(b->ne[3]);
            const uint32_t a_ne2 = static_cast<uint32_t>(a->ne[2]);
            const uint32_t a_ne3 = static_cast<uint32_t>(a->ne[3]);
            if (a_ne2 == 0 || a_ne3 == 0) return false;
            const ggml_tensor* sb = node->src[3];
            const bool fast_layout = !sa && !sb && batch2 == 1u && batch3 == 1u &&
                                     a_ne2 == 1u && a_ne3 == 1u &&
                                     b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                                     b->nb[0] == sizeof(float) && b->nb[1] > 0 &&
                                     node->nb[0] == sizeof(float) &&
                                     n > 0 && m > 0 && k > 0;
            const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
            const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
            if (fast_layout && m == 1u && (b_addr & 15u) == 0) {
                const char* mv_sfx = nullptr;
                bool mv_ok = false;
                switch (a->type) {
                    case GGML_TYPE_F32:    mv_sfx = "f32";    mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
                    case GGML_TYPE_F16:    mv_sfx = "f16";    mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
                    case GGML_TYPE_BF16:   mv_sfx = "bf16";   mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
                    case GGML_TYPE_Q8_0:   mv_sfx = "q8_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q4_0:   mv_sfx = "q4_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q4_1:   mv_sfx = "q4_1";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q5_0:   mv_sfx = "q5_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q5_1:   mv_sfx = "q5_1";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_IQ4_NL: mv_sfx = "iq4_nl"; mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_MXFP4:  mv_sfx = "mxfp4";  mv_ok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q4_K:   mv_sfx = "q4_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q5_K:   mv_sfx = "q5_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q6_K:   mv_sfx = "q6_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_IQ4_XS:  mv_sfx = "iq4_xs";  mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
                    case GGML_TYPE_Q2_K:    mv_sfx = "q2_k";    mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_Q3_K:    mv_sfx = "q3_k";    mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_XXS: mv_sfx = "iq2_xxs"; mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_XS:  mv_sfx = "iq2_xs";  mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_S:   mv_sfx = "iq2_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_XXS: mv_sfx = "iq3_xxs"; mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_S:   mv_sfx = "iq3_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_S:   mv_sfx = "iq1_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_M:   mv_sfx = "iq1_m";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_TQ1_0:   mv_sfx = "tq1_0";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    case GGML_TYPE_TQ2_0:   mv_sfx = "tq2_0";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
                    default: break;
                }
                if (mv_sfx && mv_ok) {
                    if (src0_readonly && a->type == GGML_TYPE_BF16 && !kfd_zip_disabled()) {
                        if (const auto* ze = registry->find_zip(a)) {
                            ArgBuf zargs;
                            zargs.ptr(ze->ptr); zargs.ptr(b->data); zargs.ptr(node->data); zargs.ptr(nullptr);
                            zargs.u32(n); zargs.u32(k);
                            zargs.u64(ze->row_stride); zargs.u64(ze->esc_off_byte); zargs.u64(ze->esc_dat_byte);
                            zargs.u64(node->nb[0]);
                            const bool use_nt_z = kfd_use_nt_for(ze->zip_bytes);
                            if (ze->fmt == 3) {
                                ArgBuf zc;
                                zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(node->data); zc.ptr(nullptr);
                                zc.u32(n); zc.u32(k);
                                zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte)); zc.u64(node->nb[0]);
                                if (k == 2048u && n >= 4096u && n <= 16384u) {
                                    return launch_args_static(runtime, "k_w7_mv_sk2_bx64_zip3c_bf16_slc", n, 1, 1, 64, 1, 1, zc);
                                }
                                const bool use_sk_zc = (k >= 1024u) && ((n <= 16384u) || k >= 8192u);
                                return launch_args_static(runtime, use_sk_zc ? "k_w7_mv_sk_zip3c_bf16_slc" : "k_w7_mv1_zip3c_bf16_slc",
                                                          use_sk_zc ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, zc);
                            }
                            if (ze->fmt == 2) {
                                if (k == 512u && n >= 1024u) {
                                    return launch_args(runtime, use_nt_z ? "k_mv_sk2_zip3_bf16_nt" : "k_mv_sk2_zip3_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, zargs);
                                }
                                const bool use_sk_z = (k >= 1024u) && ((n <= 16384u && n != 8192u) || k >= 8192u);
                                const char* zk = use_sk_z
                                    ? (use_nt_z ? "k_mv_sk_zip3_bf16_nt" : "k_mv_sk_zip3_bf16")
                                    : (use_nt_z ? "k_mv1_zip3_bf16_nt" : "k_mv1_zip3_bf16");
                                const uint32_t zgx = use_sk_z ? n : ((n + 3u) / 4u);
                                return launch_args_static(runtime, zk, zgx, 1, 1, 128, 1, 1, zargs);
                            }
                            if (k == 256u && n >= 4096u) {
                                return launch_args(runtime, use_nt_z ? "k_mv8_zip_bf16_nt" : "k_mv8_zip_bf16", (n + 15u) / 16u, 1, 1, 128, 1, 1, zargs);
                            }
                            if (k == 512u && n >= 1024u) {
                                return launch_args(runtime, use_nt_z ? "k_mv_sk2_zip_bf16_nt" : "k_mv_sk2_zip_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, zargs);
                            }
                            const bool use_sk_z = (k >= 1024u) && ((n <= 16384u && n != 8192u) || k >= 8192u);
                            const char* zk = use_sk_z
                                ? (use_nt_z ? "k_mv_sk_zip_bf16_nt" : "k_mv_sk_zip_bf16")
                                : (use_nt_z ? "k_mv1_zip_bf16_nt" : "k_mv1_zip_bf16");
                            const uint32_t zgx = use_sk_z ? n : ((n + 3u) / 4u);
                            return launch_args_static(runtime, zk, zgx, 1, 1, 128, 1, 1, zargs);
                        }
                    }
                    ArgBuf fargs;
                    fargs.ptr(a->data); fargs.ptr(b->data); fargs.ptr(node->data); fargs.ptr(nullptr);
                    fargs.u32(n); fargs.u32(k);
                    fargs.u64(a->nb[1]); fargs.u64(node->nb[0]);
                    if (a->type == GGML_TYPE_BF16 && k == 256u && n >= 4096u) {
                        return launch_args(runtime, "k_mv8_bf16", (n + 15u) / 16u, 1, 1, 128, 1, 1, fargs);
                    }
                    const bool use_nt = kfd_use_nt_for(static_cast<size_t>(n) * a->nb[1], a->data);
                    if (kfd_w12_mvq_enabled() && w12_mvq_type_ok(a->type, k, n)) {
                        const bool use_w12_sk = w12_mvq_use_sk(a->type, n, k);
                        const char* w12_kn = w12_mvq_kernel_name(a->type, use_w12_sk, use_nt);
                        const uint32_t w12_gx = use_w12_sk ? n : ((n + 3u) / 4u);
                        return launch_args_static(runtime, w12_kn, w12_gx, 1, 1, 128, 1, 1, fargs);
                    }
                    if (a->type == GGML_TYPE_BF16 && k == 512u && n >= 1024u && aligned16(a->data) && (a->nb[1] & 15u) == 0 && aligned16(b->data)) {
                        return launch_args(runtime, use_nt ? "k_mv_sk2_bf16_nt" : "k_mv_sk2_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, fargs);
                    }
                    if (a->type == GGML_TYPE_F32 && n <= 512u && k >= 1024u && (k & 255u) == 0 && aligned16(a->data) && (a->nb[1] & 15u) == 0 && aligned16(b->data)) {
                        return launch_args(runtime, use_nt ? "k_mv_sk8_f32_nt" : "k_mv_sk8_f32", n, 1, 1, 256, 1, 1, fargs);
                    }
                    if (a->type == GGML_TYPE_Q8_0 && k >= 2048u && (k & 511u) == 0 && n <= 16384u) {
                        return launch_args(runtime, use_nt ? ((k >= 4096u && kfd_w9b_mv_enabled()) ? "k_w9b_mv_sk_2l_q8_0_slc" : "k_mv_sk_2l_q8_0_nt") : "k_mv_sk_2l_q8_0", n, 1, 1, 128, 1, 1, fargs);
                    }
                    const bool use_sk = (k >= 1024u) && (n <= 4096u || k >= 8192u || ((a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K) && n <= 16384u) || (a->type == GGML_TYPE_Q8_0 && n <= 8192u));
                    const bool use_2l = !use_sk && a->type == GGML_TYPE_Q8_0 && k >= 1024u;
                    const char* kname = mv_kernel_name(a->type, use_sk, use_2l, use_nt);
                    const uint32_t gx = use_sk ? n : ((n + 3u) / 4u);
                    return launch_args_static(runtime, kname, gx, 1, 1, 128, 1, 1, fargs);
                }
            }
            // WAVE-9A: Register-tiled M=2..8 speculative verify MatMul (reads weights ONCE with SLC=1/DLC=0!)
            if (kfd_w9a_mm_enabled() && !sa && !sb &&
                b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                b->nb[0] == sizeof(float) && b->nb[1] > 0 && node->nb[0] == sizeof(float) &&
                m >= 2u && m <= 8u && n > 0 && k > 0 &&
                (b_addr & 15u) == 0 && (b->nb[1] & 15u) == 0 &&
                (b->nb[2] & 15u) == 0 && (b->nb[3] & 15u) == 0 &&
                (static_cast<uint64_t>(batch2) * batch3) <= 0xffffffffULL) {
                const uint32_t r2 = batch2 / a_ne2;
                const uint32_t r3 = batch3 / a_ne3;
                const uint32_t bz = batch2 * batch3;
                const bool use_sk = (k >= 512u) && ((static_cast<uint64_t>(n) * bz) < 1024u);
                const uint32_t gx = use_sk ? n : ((n + 3u) / 4u);
                const uint32_t mtier = (m <= 4u) ? 4u : 8u;
                // Check ZipBF16 (fmt=3 contiguous-row, fmt=1 4-bit, fmt=2 3-bit) for BF16 dense matrices!
                if (a->type == GGML_TYPE_BF16 && bz == 1u && a_ne2 == 1u && a_ne3 == 1u &&
                    !kfd_zip_disabled() && src0_readonly && registry) {
                    if (const KfdRegistry::ZipEntry* ze = registry->find_zip(a)) {
                        if (ze->fmt == 3) {
                            ArgBuf zc;
                            zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(node->data); zc.ptr(nullptr);
                            zc.u32(n); zc.u32(m); zc.u32(k);
                            zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte));
                            zc.u64(b->nb[1]); zc.u64(node->nb[0]); zc.u64(node->nb[1]); zc.u32(0u);
                            char zk[64];
                            if (kfd_w12_spec_enabled()) {
                                const bool use_sk2r2 = !use_sk && (n < 4096u) && (k >= 1024u);
                                const char* zm = use_sk ? "sk" : (use_sk2r2 ? "sk2r2" : "r4");
                                const uint32_t zgx = use_sk ? n : (use_sk2r2 ? ((n + 1u) / 2u) : ((n + 3u) / 4u));
                                std::snprintf(zk, sizeof(zk), "k_w12_sp_mm_%s_zip3c_bf16_m%u_slc", zm, mtier);
                                return launch_args(runtime, zk, zgx, 1, 1, 128, 1, 1, zc);
                            }
                            std::snprintf(zk, sizeof(zk), "k_w9a_mm_%s_zip3c_bf16_m%u_slc", use_sk ? "sk" : "r4", mtier);
                            return launch_args(runtime, zk, gx, 1, 1, 128, 1, 1, zc);
                        } else if (kfd_w12_spec_enabled() && (ze->fmt == 1 || ze->fmt == 2)) {
                            ArgBuf z4;
                            z4.ptr(ze->ptr); z4.ptr(b->data); z4.ptr(node->data); z4.ptr(nullptr);
                            z4.u32(n); z4.u32(m); z4.u32(k);
                            z4.u64(ze->row_stride); z4.u64(ze->esc_off_byte); z4.u64(ze->esc_dat_byte);
                            z4.u64(b->nb[1]); z4.u64(node->nb[0]); z4.u64(node->nb[1]); z4.u32(0u);
                            const bool use_sk2r2 = (ze->fmt == 1) && !use_sk && (n < 4096u) && (k >= 1024u);
                            const char* zm = use_sk ? "sk" : (use_sk2r2 ? "sk2r2" : "r4");
                            const uint32_t zgx = use_sk ? n : (use_sk2r2 ? ((n + 1u) / 2u) : ((n + 3u) / 4u));
                            char zk[64];
                            std::snprintf(zk, sizeof(zk), "k_w12_sp_mm_%s_%s_bf16_m%u_slc",
                                          zm, ze->fmt == 1 ? "zip" : "zip3", mtier);
                            return launch_args(runtime, zk, zgx, 1, 1, 128, 1, 1, z4);
                        }
                    }
                }
                const char* w9sfx = nullptr;
                bool w9ok = false;
                const uint64_t a_al = a_addr | a->nb[1] | a->nb[2] | a->nb[3];
                switch (a->type) {
                    case GGML_TYPE_Q8_0: w9sfx = "q8_0"; w9ok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_F16:  w9sfx = "f16";  w9ok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_BF16: w9sfx = "bf16"; w9ok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_F32:  w9sfx = "f32";  w9ok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_Q4_K: w9sfx = "q4_k"; w9ok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_K: w9sfx = "q5_k"; w9ok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q6_K: w9sfx = "q6_k"; w9ok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    default: break;
                }
                if (w9ok) {
                    ArgBuf w9a;
                    w9a.ptr(a->data); w9a.ptr(b->data); w9a.ptr(node->data); w9a.ptr(nullptr);
                    w9a.u32(n); w9a.u32(m); w9a.u32(k);
                    w9a.u32(batch2); w9a.u32(r2); w9a.u32(r3);
                    w9a.u64(a->nb[1]); w9a.u64(a->nb[2]); w9a.u64(a->nb[3]);
                    w9a.u64(b->nb[1]); w9a.u64(b->nb[2]); w9a.u64(b->nb[3]);
                    w9a.u64(node->nb[0]); w9a.u64(node->nb[1]); w9a.u64(node->nb[2]); w9a.u64(node->nb[3]);
                    w9a.u32(0u);
                    char kname[64];
                    if (kfd_w12_spec_enabled()) {
                        const uint64_t nbz = static_cast<uint64_t>(n) * bz;
                        if (a->type == GGML_TYPE_F32 && nbz <= 128u && k >= 1024u) {
                            std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_sk8_f32_m%u_slc", mtier);
                            return launch_args(runtime, kname, n, 1, bz, 256, 1, 1, w9a);
                        } else if (a->type == GGML_TYPE_Q8_0) {
                            if (nbz <= 128u && k >= 2048u) {
                                std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_sk8_q8_0_m%u_slc", mtier);
                                return launch_args(runtime, kname, n, 1, bz, 256, 1, 1, w9a);
                            }
                            std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_%s_q8_0_m%u_slc", use_sk ? "sk" : "r4", mtier);
                            return launch_args(runtime, kname, gx, 1, bz, 128, 1, 1, w9a);
                        } else if (!use_sk && (a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_F16)) {
                            std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_r4_%s_m%u_slc", w9sfx, mtier);
                            return launch_args(runtime, kname, gx, 1, bz, 128, 1, 1, w9a);
                        }
                    }
                    std::snprintf(kname, sizeof(kname), "k_w9a_mm_%s_%s_m%u_slc", use_sk ? "sk" : "r4", w9sfx, mtier);
                    return launch_args(runtime, kname, gx, 1, bz, 128, 1, 1, w9a);
                }
            }
            static const bool no_wmma = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const enum ggml_prec prec_s0 = ggml_prec_get_src(node, 0);
            const enum ggml_prec prec_s1 = ggml_prec_get_src(node, 1);
            const bool allow_f16_wmma = (prec_s0 == GGML_PREC_UNDEFINED || prec_s0 >= GGML_PREC_F16) &&
                                        (prec_s1 == GGML_PREC_UNDEFINED || prec_s1 >= GGML_PREC_F16);
            const bool wmma_sa_ok = (!sa || sa->type == GGML_TYPE_F32);
            const bool b_is_fp = (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16);
            const size_t b_esz = ggml_type_size(b->type);
            const bool wmma_layout = !no_wmma && allow_f16_wmma && wmma_sa_ok && !sb &&
                                     b_is_fp && node->type == GGML_TYPE_F32 &&
                                     b->nb[0] == b_esz && b->nb[1] > 0 &&
                                     node->nb[0] == sizeof(float) &&
                                     m >= 2u && n > 0 && k > 0 &&
                                     (b->type != GGML_TYPE_F32 || ((b_addr & 15u) == 0 && (b->nb[1] & 15u) == 0 &&
                                                                   (b->nb[2] & 15u) == 0 && (b->nb[3] & 15u) == 0)) &&
                                     (static_cast<uint64_t>(batch2) * batch3) <= 0xffffffffULL;
            if (wmma_layout) {
                const char* wsfx = nullptr;
                bool wok = false;
                const uint64_t a_al = a_addr | a->nb[1] | a->nb[2] | a->nb[3];
                switch (a->type) {
                    case GGML_TYPE_F16:    wsfx = "f16";    wok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_BF16:   wsfx = "bf16";   wok = (a_al & 15u) == 0; break;
                    case GGML_TYPE_F32:    wsfx = "f32";    wok = (a_al & 15u) == 0 && op_i32(node, 0) != GGML_PREC_F32; break;
                    case GGML_TYPE_Q8_0:   wsfx = "q8_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q4_0:   wsfx = "q4_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q4_1:   wsfx = "q4_1";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_0:   wsfx = "q5_0";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_1:   wsfx = "q5_1";   wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_IQ4_NL: wsfx = "iq4_nl"; wok = (k & 31u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_MXFP4:  wsfx = "mxfp4";  wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q2_K:   wsfx = "q2_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q3_K:   wsfx = "q3_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q4_K:   wsfx = "q4_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q5_K:   wsfx = "q5_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_Q6_K:   wsfx = "q6_k";   wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_IQ4_XS: wsfx = "iq4_xs"; wok = (k & 255u) == 0 && (a_al & 1u) == 0; break;
                    case GGML_TYPE_NVFP4:  wsfx = "nvfp4";  wok = (k & 63u) == 0; break;
                    case GGML_TYPE_F8_E4M3:wsfx = "f8_e4m3";wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q1_0:   wsfx = "q1_0";   wok = (k & 127u) == 0; break;
                    case GGML_TYPE_Q2_0:   wsfx = "q2_0";   wok = (k & 63u) == 0; break;
                    case GGML_TYPE_TQ1_0:  wsfx = "tq1_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_TQ2_0:  wsfx = "tq2_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_PTQ1_0: wsfx = "ptq1_0"; wok = (k & 127u) == 0; break;
                    case GGML_TYPE_IQ2_XXS:wsfx = "iq2_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_XS: wsfx = "iq2_xs"; wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_S:  wsfx = "iq2_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_XXS:wsfx = "iq3_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_S:  wsfx = "iq3_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_S:  wsfx = "iq1_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_M:  wsfx = "iq1_m";  wok = (k & 255u) == 0; break;
                    default: break;
                }
                if (wsfx && wok) {
                    const uint32_t bz = batch2 * batch3;
                    const char* cfg = "sm";
                    uint32_t bx = 128u;
                    uint32_t nt = (m + 15u) / 16u;
                    uint32_t mt = (n + 63u) / 64u;
                    const bool has_128x256 = true;
                    static const bool no_256 = std::getenv("GGML_KFD_NO_256") != nullptr;
                    const uint32_t nt256 = (m + 255u) / 256u;
                    const uint32_t mt128 = (n + 127u) / 128u;
                    const uint64_t wgs_256 = static_cast<uint64_t>(nt256) * mt128 * bz;
                    const bool pow2_fp_alias = (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16) &&
                                               ((a->nb[1] & 2047u) == 0u);
                    if (has_128x256 && !no_256 && m >= 256u && n >= 128u && k >= 128u &&
                        (wgs_256 >= 20u || (wgs_256 >= 16u && k >= 1024u))) {
                        cfg = "128x256"; bx = 256u; nt = nt256; mt = mt128;
                    } else if (m >= 96u && n >= 128u) {
                        const uint32_t nt128 = (m + 127u) / 128u;
                        if (static_cast<uint64_t>(nt128) * mt128 * bz >= 40u) {
                            cfg = "128"; bx = 256u; nt = nt128; mt = mt128;
                        } else {
                            cfg = "64"; bx = 128u; nt = (m + 63u) / 64u; mt = (n + 63u) / 64u;
                        }
                    } else if (m >= 24u || b->type != GGML_TYPE_F32) {
                        cfg = "64"; bx = 128u; nt = (m + 63u) / 64u; mt = (n + 63u) / 64u;
                    }
                    const uint64_t gx = static_cast<uint64_t>(nt) * mt;
                    if (gx > 0 && gx <= 0xffffffffULL) {
                        const void* a_ptr = a->data;
                        uint64_t a_nb1_eff = a->nb[1], a_nb2_eff = a->nb[2], a_nb3_eff = a->nb[3];
                        const char* wsfx_eff = wsfx;
                        int used_pack_a_slot = -1;
                        const void* b_ptr = b->data;
                        int used_pack_slot = -1;
                        uint64_t b_nb1_eff = b->nb[1], b_nb2_eff = b->nb[2], b_nb3_eff = b->nb[3];
                        bool need_pack_barrier = false;
                        if (cfg[0] != 's') {
                            const uint32_t k_pad = ((k + 63u) & ~63u);
                            uint32_t k_stride = (k_pad + 127u) & ~127u;
                            if ((k_stride & 128u) == 0u) k_stride += 128u;
                            const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                            const uint64_t d_nb2 = d_nb1 * m;
                            const uint64_t d_nb3 = d_nb2 * batch2;
                            const uint64_t pbytes = d_nb3 * batch3;
                            const bool need_bf16 = (a->type == GGML_TYPE_BF16);
                            auto pick_pack_victim = [&](int exclude_slot) {
                                int victim = -1;
                                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                                    if (s == exclude_slot) continue;
                                    if (!registry->pack_slots[s].in_use && !registry->pack_slots[s].cache.valid) return s;
                                    if (victim < 0) { victim = s; continue; }
                                    if (!registry->pack_slots[s].in_use && registry->pack_slots[victim].in_use) { victim = s; continue; }
                                    if (registry->pack_slots[s].in_use == registry->pack_slots[victim].in_use &&
                                        registry->pack_slots[s].cache.lru < registry->pack_slots[victim].cache.lru) {
                                        victim = s;
                                    }
                                }
                                return victim < 0 ? 0 : victim;
                            };
                            const bool b_batch_contig =
                                (batch2 == 1u || b->nb[2] == b->nb[1] * m) &&
                                (batch3 == 1u || b->nb[3] == b->nb[2] * batch2);
                            const uint64_t b_tot_rows = static_cast<uint64_t>(m) * batch2 * batch3;
                            const int b_src_type = static_cast<int>(b->type);
                            auto match_pack_b_slot = [&](bool target_bf16) -> int {
                                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                                    const auto& pc = registry->pack_slots[s].cache;
                                    if (!pc.valid || pc.is_bf16 != target_bf16 || pc.src_ptr != b->data ||
                                        pc.src_type != b_src_type || pc.k != k || pc.k_pad != k_pad) continue;
                                    if (pc.m == m && pc.batch2 == batch2 && pc.batch3 == batch3 &&
                                        (m == 1u || pc.s_nb1 == b->nb[1]) &&
                                        (batch2 == 1u || pc.s_nb2 == b->nb[2]) &&
                                        (batch3 == 1u || pc.s_nb3 == b->nb[3])) {
                                        return s;
                                    }
                                    if (b_batch_contig && pc.batch_contig &&
                                        static_cast<uint64_t>(pc.m) * pc.batch2 * pc.batch3 == b_tot_rows &&
                                        (b_tot_rows == 1u || pc.s_nb1 == b->nb[1])) {
                                        return s;
                                    }
                                }
                                return -1;
                            };
                            const int hit_slot = match_pack_b_slot(need_bf16);
                            if (hit_slot >= 0) {
                                auto& sl = registry->pack_slots[hit_slot];
                                sl.cache.lru = ++registry->pack_lru_clock;
                                b_ptr = sl.cache.dst_ptr;
                                b_nb1_eff = sl.cache.d_nb1;
                                b_nb2_eff = sl.cache.d_nb1 * m;
                                b_nb3_eff = b_nb2_eff * batch2;
                                used_pack_slot = hit_slot;
                            } else {
                                const int victim = pick_pack_victim(-1);
                                const uint64_t pack_b_cap = kfd_w11_enabled() ? (512ULL << 20) : (128ULL << 20);
                                void* b_pad = (pbytes <= pack_b_cap) ? registry->ensure_pack_slot(victim, static_cast<size_t>(pbytes)) : nullptr;
                                if (!b_pad) {
                                    cfg = "sm"; bx = 128u; nt = (m + 15u) / 16u; mt = (n + 63u) / 64u;
                                } else {
                                    const uint32_t cpr_b = (k_pad + 255u) >> 8;
                                    const uint64_t tw_b = static_cast<uint64_t>(m) * cpr_b;
                                    const bool b_al16 = ((reinterpret_cast<uintptr_t>(b->data) |
                                                          (m > 1u ? b->nb[1] : 0ULL) |
                                                          (batch2 > 1u ? b->nb[2] : 0ULL) |
                                                          (batch3 > 1u ? b->nb[3] : 0ULL)) & 15u) == 0ULL;
                                    const bool use_w12_b = kfd_w12_pack_enabled() && b_al16 && tw_b > 0 && tw_b <= 0xffffffffULL;
                                    const bool want_dual = use_w12_b && dual_pack_b && b->type == GGML_TYPE_F32 &&
                                                           pbytes <= (32ULL << 20) && match_pack_b_slot(!need_bf16) < 0;
                                    int victim2 = -1;
                                    void* b_pad2 = nullptr;
                                    if (want_dual) {
                                        victim2 = pick_pack_victim(victim);
                                        b_pad2 = registry->ensure_pack_slot(victim2, static_cast<size_t>(pbytes));
                                        if (!b_pad2) victim2 = -1;
                                    }
                                    if (registry->pack_slots[victim].in_use ||
                                        (victim2 >= 0 && registry->pack_slots[victim2].in_use)) {
                                        if (!runtime.barrier()) return false;
                                        registry->clear_in_use();
                                    }
                                    const uint64_t src_bytes_b = b_tot_rows * k * (b->type == GGML_TYPE_F32 ? 4ULL : 2ULL);
                                    if (victim2 >= 0) {
                                        void* dst_f16  = need_bf16 ? b_pad2 : b_pad;
                                        void* dst_bf16 = need_bf16 ? b_pad  : b_pad2;
                                        uint32_t pflags = 0u;
                                        if (src_bytes_b > (24ULL << 20)) pflags |= 1u;
                                        if (pbytes > (24ULL << 20)) pflags |= 6u;
                                        else if (pbytes * 2ULL > (24ULL << 20)) pflags |= (need_bf16 ? 2u : 4u);
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(dst_f16); pargs.ptr(dst_bf16);
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        pargs.u32(pflags);
                                        if (!launch_args(runtime, "k_w12_pack_b_f32_to_f16_bf16_pad",
                                                         grid_for(tw_b, 8u), 1, bz, 256, 1, 1, pargs)) return false;
                                        const uintptr_t slo = reinterpret_cast<uintptr_t>(b->data);
                                        registry->pack_slots[victim2].cache = {
                                            true, !need_bf16, b->data, slo, slo + ggml_nbytes(b), m, k, k_pad, batch2, batch3,
                                            b->nb[1], b->nb[2], b->nb[3], d_nb1, d_nb2, d_nb3, b_pad2,
                                            ++registry->pack_lru_clock, b_src_type, b_batch_contig};
                                    } else if (use_w12_b && b->type == GGML_TYPE_F32) {
                                        uint32_t pflags = 0u;
                                        if (src_bytes_b > (24ULL << 20)) pflags |= 1u;
                                        if (pbytes > (24ULL << 20))      pflags |= 2u;
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(b_pad);
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        pargs.u32(pflags);
                                        if (!launch_args(runtime, need_bf16 ? "k_w12_pack_b_f32_to_bf16_pad" : "k_w12_pack_b_f32_to_f16_pad",
                                                         grid_for(tw_b, 8u), 1, bz, 256, 1, 1, pargs)) return false;
                                    } else if (use_w12_b) {
                                        uint32_t pflags = 0u;
                                        if (src_bytes_b > (24ULL << 20)) pflags |= 1u;
                                        if (pbytes > (24ULL << 20))      pflags |= 2u;
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(b_pad);
                                        pargs.u32(static_cast<uint32_t>(type_code(b->type)));
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        pargs.u32(pflags);
                                        if (!launch_args(runtime, need_bf16 ? "k_w12_pack_b_any_to_bf16_pad" : "k_w12_pack_b_any_to_f16_pad",
                                                         grid_for(tw_b, 8u), 1, bz, 256, 1, 1, pargs)) return false;
                                    } else if (b->type == GGML_TYPE_F32) {
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(b_pad);
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        if (!launch_args(runtime, need_bf16 ? "k_pack_b_f32_to_bf16_pad" : "k_pack_b_f32_to_f16_pad",
                                                         grid_for(k_pad / 8u, 32), grid_for(m, 8), bz, 256, 1, 1, pargs)) return false;
                                    } else {
                                        ArgBuf pargs;
                                        pargs.ptr(b->data); pargs.ptr(b_pad);
                                        pargs.u32(static_cast<uint32_t>(type_code(b->type)));
                                        pargs.u32(m); pargs.u32(k); pargs.u32(k_pad); pargs.u32(batch2); pargs.u32(batch3);
                                        pargs.u64(b->nb[1]); pargs.u64(b->nb[2]); pargs.u64(b->nb[3]);
                                        pargs.u64(d_nb1); pargs.u64(d_nb2); pargs.u64(d_nb3);
                                        if (!launch_args(runtime, need_bf16 ? "k_pack_b_any_to_bf16_pad" : "k_pack_b_any_to_f16_pad",
                                                         grid_for(k_pad / 8u, 32), grid_for(m, 8), bz, 256, 1, 1, pargs)) return false;
                                    }
                                    need_pack_barrier = true;
                                    const uintptr_t slo = reinterpret_cast<uintptr_t>(b->data);
                                    registry->pack_slots[victim].cache = {
                                        true, need_bf16, b->data, slo, slo + ggml_nbytes(b), m, k, k_pad, batch2, batch3,
                                        b->nb[1], b->nb[2], b->nb[3], d_nb1, d_nb2, d_nb3, b_pad,
                                        ++registry->pack_lru_clock, b_src_type, b_batch_contig};
                                    b_ptr = b_pad;
                                    b_nb1_eff = d_nb1; b_nb2_eff = d_nb2; b_nb3_eff = d_nb3;
                                    used_pack_slot = victim;
                                }
                            }
                            const char* pack_a_qname = nullptr;
                            switch (a->type) {
                                case GGML_TYPE_F8_E4M3: pack_a_qname = "k_pack_a_f8_e4m3_to_f16_pad"; break;
                                case GGML_TYPE_Q5_0:    pack_a_qname = "k_pack_a_q5_0_to_f16_pad"; break;
                                case GGML_TYPE_Q5_1:    pack_a_qname = "k_pack_a_q5_1_to_f16_pad"; break;
                                case GGML_TYPE_Q3_K:    pack_a_qname = "k_pack_a_q3_k_to_f16_pad"; break;
                                case GGML_TYPE_Q4_K:    pack_a_qname = "k_pack_a_q4_k_to_f16_pad"; break;
                                case GGML_TYPE_Q5_K:    pack_a_qname = "k_pack_a_q5_k_to_f16_pad"; break;
                                case GGML_TYPE_Q6_K:    pack_a_qname = "k_pack_a_q6_k_to_f16_pad"; break;
                                case GGML_TYPE_MXFP4:   pack_a_qname = "k_pack_a_mxfp4_to_f16_pad"; break;
                                case GGML_TYPE_IQ4_NL:  pack_a_qname = "k_pack_a_iq4_nl_to_f16_pad"; break;
                                case GGML_TYPE_IQ4_XS:  pack_a_qname = "k_pack_a_iq4_xs_to_f16_pad"; break;
                                case GGML_TYPE_NVFP4:   pack_a_qname = "k_pack_a_nvfp4_to_f16_pad"; break;
                                case GGML_TYPE_TQ1_0:   pack_a_qname = "k_pack_a_tq1_0_to_f16_pad"; break;
                                case GGML_TYPE_IQ3_S:   pack_a_qname = "k_pack_a_iq3_s_to_f16_pad"; break;
                                case GGML_TYPE_IQ2_XXS: pack_a_qname = "k_pack_a_iq2_xxs_to_f16_pad"; break;
                                case GGML_TYPE_IQ1_S:   pack_a_qname = "k_pack_a_iq1_s_to_f16_pad"; break;
                                default: break;
                            }
                            const bool can_dbA64 = pow2_fp_alias && (k & 63u) == 0u && k >= 128u && !(n >= 4096u && k >= 4096u && m >= 4096u);
                            const bool want_pack_a = (std::strcmp(cfg, "128x256") == 0) &&
                                                     batch2 == 1u && batch3 == 1u && m >= 1024u &&
                                                     ((pow2_fp_alias && (!kfd_w12_pack_enabled() || !can_dbA64)) ||
                                                      a->type == GGML_TYPE_F32 || pack_a_qname != nullptr);
                            if (want_pack_a) {
                                const uint64_t a_pbytes = d_nb1 * n;
                                const uint64_t pack_a_cap = kfd_w11_enabled() ? (128ULL << 20) : (64ULL << 20);
                                if (a_pbytes <= pack_a_cap) {
                                    const int a_src_type = static_cast<int>(a->type);
                                    int ahit = -1;
                                    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                                        if (s == used_pack_slot) continue;
                                        const auto& pc = registry->pack_slots[s].cache;
                                        if (pc.valid && pc.is_bf16 == need_bf16 && pc.src_type == a_src_type &&
                                            pc.src_ptr == a->data &&
                                            pc.m == n && pc.k == k && pc.k_pad == k_pad &&
                                            pc.batch2 == 1u && pc.batch3 == 1u &&
                                            (n == 1u || pc.s_nb1 == a->nb[1])) {
                                            ahit = s;
                                            break;
                                        }
                                    }
                                    if (ahit >= 0) {
                                        auto& sl = registry->pack_slots[ahit];
                                        sl.cache.lru = ++registry->pack_lru_clock;
                                        a_ptr = sl.cache.dst_ptr;
                                        a_nb1_eff = sl.cache.d_nb1; a_nb2_eff = sl.cache.d_nb2; a_nb3_eff = sl.cache.d_nb3;
                                        wsfx_eff = need_bf16 ? "bf16" : "f16";
                                        used_pack_a_slot = ahit;
                                    } else {
                                        const int avic = pick_pack_victim(used_pack_slot);
                                        void* a_pad = registry->ensure_pack_slot(avic, static_cast<size_t>(a_pbytes));
                                        if (a_pad) {
                                            if (registry->pack_slots[avic].in_use) {
                                                if (!runtime.barrier()) return false;
                                                registry->clear_in_use();
                                            }
                                            bool pok = false;
                                            const uint32_t cpr_a = (k_pad + 255u) >> 8;
                                            const uint64_t tw_a = static_cast<uint64_t>(n) * cpr_a;
                                            const bool a_al16 = ((reinterpret_cast<uintptr_t>(a->data) |
                                                                  (n > 1u ? a->nb[1] : 0ULL)) & 15u) == 0ULL;
                                            const bool use_w12_a = kfd_w12_pack_enabled() && a_al16 && tw_a > 0 && tw_a <= 0xffffffffULL;
                                            if (pack_a_qname) {
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad);
                                                pargs.u64(a->nb[1]); pargs.u64(d_nb1);
                                                pok = launch_args(runtime, pack_a_qname,
                                                                  grid_for(k_pad / 8u, 32), grid_for(n, 8), 1, 256, 1, 1, pargs);
                                            } else if (a->type == GGML_TYPE_F32 && use_w12_a) {
                                                const uint32_t aflags = 1u | (a_pbytes > (24ULL << 20) ? 2u : 0u);
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad); pargs.u32(1u); pargs.u32(1u);
                                                pargs.u64(a->nb[1]); pargs.u64(a->nb[2]); pargs.u64(a->nb[3]);
                                                pargs.u64(d_nb1); pargs.u64(a_pbytes); pargs.u64(a_pbytes);
                                                pargs.u32(aflags);
                                                pok = launch_args(runtime, "k_w12_pack_b_f32_to_f16_pad",
                                                                  grid_for(tw_a, 8u), 1, 1, 256, 1, 1, pargs);
                                            } else if (a->type == GGML_TYPE_F32) {
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad); pargs.u32(1u); pargs.u32(1u);
                                                pargs.u64(a->nb[1]); pargs.u64(a->nb[2]); pargs.u64(a->nb[3]);
                                                pargs.u64(d_nb1); pargs.u64(a_pbytes); pargs.u64(a_pbytes);
                                                pok = launch_args(runtime, "k_pack_b_f32_to_f16_pad",
                                                                  grid_for(k_pad / 8u, 32), grid_for(n, 8), 1, 256, 1, 1, pargs);
                                            } else if (use_w12_a) {
                                                const uint32_t aflags = 1u | (a_pbytes > (24ULL << 20) ? 2u : 0u);
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(static_cast<uint32_t>(type_code(a->type)));
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad); pargs.u32(1u); pargs.u32(1u);
                                                pargs.u64(a->nb[1]); pargs.u64(a->nb[2]); pargs.u64(a->nb[3]);
                                                pargs.u64(d_nb1); pargs.u64(a_pbytes); pargs.u64(a_pbytes);
                                                pargs.u32(aflags);
                                                pok = launch_args(runtime, need_bf16 ? "k_w12_pack_b_any_to_bf16_pad" : "k_w12_pack_b_any_to_f16_pad",
                                                                  grid_for(tw_a, 8u), 1, 1, 256, 1, 1, pargs);
                                            } else {
                                                ArgBuf pargs;
                                                pargs.ptr(a->data); pargs.ptr(a_pad);
                                                pargs.u32(static_cast<uint32_t>(type_code(a->type)));
                                                pargs.u32(n); pargs.u32(k); pargs.u32(k_pad); pargs.u32(1u); pargs.u32(1u);
                                                pargs.u64(a->nb[1]); pargs.u64(a->nb[2]); pargs.u64(a->nb[3]);
                                                pargs.u64(d_nb1); pargs.u64(a_pbytes); pargs.u64(a_pbytes);
                                                pok = launch_args(runtime, need_bf16 ? "k_pack_b_any_to_bf16_pad" : "k_pack_b_any_to_f16_pad",
                                                                  grid_for(k_pad / 8u, 32), grid_for(n, 8), 1, 256, 1, 1, pargs);
                                            }
                                            if (!pok) return false;
                                            need_pack_barrier = true;
                                            const uintptr_t slo = reinterpret_cast<uintptr_t>(a->data);
                                            registry->pack_slots[avic].cache = {
                                                true, need_bf16, a->data, slo, slo + ggml_nbytes(a), n, k, k_pad, 1u, 1u,
                                                a->nb[1], a->nb[2], a->nb[3], d_nb1, a_pbytes, a_pbytes, a_pad,
                                                ++registry->pack_lru_clock, a_src_type, true};
                                            a_ptr = a_pad;
                                            a_nb1_eff = d_nb1; a_nb2_eff = a_pbytes; a_nb3_eff = a_pbytes;
                                            wsfx_eff = need_bf16 ? "bf16" : "f16";
                                            used_pack_a_slot = avic;
                                        }
                                    }
                                }
                            }
                            if (need_pack_barrier) {
                                if (!runtime.barrier()) return false;
                                registry->clear_in_use();
                            }
                        }
                        const uint64_t gx_eff = static_cast<uint64_t>(nt) * mt;
                        const bool is_256 = (std::strcmp(cfg, "128x256") == 0);
                        const bool is_64  = (std::strcmp(cfg, "64") == 0);
                        const bool fold_sa_ok = (!sa || (sa->type == GGML_TYPE_F32 && ggml_nelements(sa) == 1));
                        const uint32_t w8b_r2 = batch2 / a_ne2;
                        const uint32_t w8b_r3 = batch3 / a_ne3;
                        const bool w8b_fp_align4 = ((reinterpret_cast<uintptr_t>(a_ptr) & 3u) == 0u && (a_nb1_eff & 3u) == 0u &&
                                                    (reinterpret_cast<uintptr_t>(b_ptr) & 3u) == 0u && (b_nb1_eff & 3u) == 0u);
                        const bool w8b_a_need_align4 = (std::strcmp(wsfx_eff, "bf16") == 0 || std::strcmp(wsfx_eff, "f16") == 0 || std::strcmp(wsfx_eff, "f32") == 0);
                        const bool w8b_align_ok = (!w8b_a_need_align4 || w8b_fp_align4) && ((reinterpret_cast<uintptr_t>(b_ptr) & 3u) == 0u && (b_nb1_eff & 3u) == 0u);
                        // Wave-8B Target 3A: Double-buffered 64x64 Split-K WMMA for starved small-grid large-K GEMMs!
                        if (is_64 && fold_sa_ok && w8b_align_ok && kfd_w8b_gemm_enabled() && registry) {
                            const uint32_t sk = w8b_wmma_sk64_factor(a, n, m, k, bz);
                            if (sk > 1u) {
                                const uint64_t plane = static_cast<uint64_t>(n) * m * bz;
                                void* scr = registry->ensure_scratch(static_cast<size_t>(plane * sk * sizeof(float)));
                                if (scr) {
                                    char skname[48];
                                    std::snprintf(skname, sizeof(skname), "k_w8b_wmma_64_sk_%s", wsfx_eff);
                                    ArgBuf ska;
                                    ska.ptr(a_ptr); ska.ptr(b_ptr); ska.ptr(scr);
                                    ska.u32(n); ska.u32(m); ska.u32(k); ska.u32(nt); ska.u32(sk); ska.u32(bz);
                                    ska.u32(batch2); ska.u32(w8b_r2); ska.u32(w8b_r3);
                                    ska.u64(a_nb1_eff); ska.u64(a_nb2_eff); ska.u64(a_nb3_eff);
                                    ska.u64(b_nb1_eff); ska.u64(b_nb2_eff); ska.u64(b_nb3_eff);
                                    if (!launch_args(runtime, skname, static_cast<uint32_t>(gx_eff), sk, bz, 128, 1, 1, ska)) return false;
                                    if (!runtime.barrier()) return false;
                                    ArgBuf ra;
                                    ra.ptr(scr); ra.ptr(node->data); ra.ptr(sa ? sa->data : nullptr);
                                    ra.u32(n); ra.u32(m); ra.u32(bz); ra.u32(sk);
                                    ra.u64(node->nb[0]); ra.u64(node->nb[1]); ra.u64(node->nb[2]); ra.u64(node->nb[3]);
                                    ra.u32(batch2);
                                    if (!launch_args(runtime, "k_w8b_splitk_reduce_f32", grid_for(plane, 256u), 1, 1, 256, 1, 1, ra)) return false;
                                    if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                                    if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                                    return true;
                                }
                            }
                        }
                        // Wave-8B Target 3B: Double-buffered 128x128 2-WG/CU WMMA for starved wgs_256 <= 24 (e.g., 0.8B gx=16)!
                        static const bool w8b_no_db128 = std::getenv("GGML_KFD_NO_W8B_DB128") != nullptr;
                        if (is_256 && !w8b_no_db128 && kfd_w8b_gemm_enabled() && fold_sa_ok && w8b_align_ok &&
                            gx_eff * bz <= 24ULL &&
                            (std::strcmp(wsfx_eff, "bf16") == 0 || std::strcmp(wsfx_eff, "f16") == 0 || std::strcmp(wsfx_eff, "q8_0") == 0)) {
                            const uint32_t nt128 = (m + 127u) / 128u;
                            const uint32_t mt128_ = (n + 127u) / 128u;
                            const uint64_t gx128 = static_cast<uint64_t>(nt128) * mt128_;
                            if (gx128 > 0 && gx128 <= 0xffffffffULL) {
                                char dname[48];
                                std::snprintf(dname, sizeof(dname), "k_w8b_wmma_128x128_db_%s", wsfx_eff);
                                ArgBuf da;
                                da.ptr(a_ptr); da.ptr(b_ptr); da.ptr(node->data);
                                da.u32(n); da.u32(m); da.u32(k); da.u32(nt128);
                                da.u32(batch2); da.u32(w8b_r2); da.u32(w8b_r3);
                                da.u64(a_nb1_eff); da.u64(a_nb2_eff); da.u64(a_nb3_eff);
                                da.u64(b_nb1_eff); da.u64(b_nb2_eff); da.u64(b_nb3_eff);
                                da.u64(node->nb[0]); da.u64(node->nb[1]); da.u64(node->nb[2]); da.u64(node->nb[3]);
                                da.ptr(sa ? sa->data : nullptr);
                                if (!launch_args(runtime, dname, static_cast<uint32_t>(gx128), 1, bz, 256, 1, 1, da)) return false;
                                if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                                if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                                return true;
                            }
                        }
                        const bool use_dbA64 = is_256 && (used_pack_a_slot < 0) && pow2_fp_alias && (k & 63u) == 0u && k >= 128u;
                        const bool fold_sa = is_256 && sa && sa->type == GGML_TYPE_F32 && ggml_nelements(sa) == 1;
                        char wname[48];
                        if (use_dbA64) {
                            std::snprintf(wname, sizeof(wname), "k_wmma_128x256_dbA64_%s", wsfx_eff);
                        } else {
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_%s", cfg, wsfx_eff);
                        }
                        ArgBuf wargs;
                        wargs.ptr(a_ptr); wargs.ptr(b_ptr); wargs.ptr(node->data);
                        wargs.u32(n); wargs.u32(m); wargs.u32(k);
                        wargs.u32(batch2); wargs.u32(batch2 / a_ne2); wargs.u32(batch3 / a_ne3); wargs.u32(nt);
                        wargs.u64(a_nb1_eff); wargs.u64(a_nb2_eff); wargs.u64(a_nb3_eff);
                        wargs.u64(b_nb1_eff); wargs.u64(b_nb2_eff); wargs.u64(b_nb3_eff);
                        wargs.u64(node->nb[0]); wargs.u64(node->nb[1]); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                        if (is_256) wargs.ptr(fold_sa ? sa->data : nullptr);
                        if (!launch_args(runtime, wname, static_cast<uint32_t>(gx_eff), 1, bz, bx, 1, 1, wargs)) return false;
                        if (used_pack_slot >= 0) registry->pack_slots[used_pack_slot].in_use = true;
                        if (used_pack_a_slot >= 0) registry->pack_slots[used_pack_a_slot].in_use = true;
                        if (sa && !fold_sa) {
                            if (!runtime.barrier()) return false;
                            const uint64_t c_tot = static_cast<uint64_t>(n) * m * batch2 * batch3;
                            ArgBuf sargs;
                            sargs.ptr(node->data); sargs.ptr(sa->data);
                            sargs.u32(n); sargs.u32(m); sargs.u32(batch2); sargs.u32(batch3);
                            sargs.u32(static_cast<uint32_t>(sa->ne[0])); sargs.u32(static_cast<uint32_t>(sa->ne[1]));
                            sargs.u32(static_cast<uint32_t>(sa->ne[2])); sargs.u32(static_cast<uint32_t>(sa->ne[3]));
                            sargs.u64(node->nb[0]); sargs.u64(node->nb[1]); sargs.u64(node->nb[2]); sargs.u64(node->nb[3]);
                            sargs.u64(sa->nb[0]); sargs.u64(sa->nb[1]); sargs.u64(sa->nb[2]); sargs.u64(sa->nb[3]);
                            return launch_args(runtime, "k_post_scale_a_f32", grid_for(c_tot, 256), 1, 1, 256, 1, 1, sargs);
                        }
                        return true;
                    }
                }
            }
            const bool fast_type = (a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_Q8_0);
            if (fast_type && fast_layout && (b_addr & 15u) == 0 && (b->nb[1] & 15u) == 0) {
                const bool gemm_align = a->type == GGML_TYPE_F16
                    ? ((a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0)
                    : ((a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0);
                if ((m & 63u) == 0 && (n & 63u) == 0 && (k & 31u) == 0 && gemm_align) {
                    uint64_t grid = 0;
                    uint32_t bx = 256;
                    std::string fname;
                    if ((m & 127u) == 0 && (n & 127u) == 0) {
                        const uint64_t g128 = static_cast<uint64_t>(n / 128u) * (m / 128u);
                        if (g128 >= 40u) {
                            grid = g128; bx = 512;
                            fname = a->type == GGML_TYPE_F16 ? "k_gemm128_f16" : "k_gemm128_q8_0";
                        } else {
                            const uint64_t g128x64 = static_cast<uint64_t>(n / 128u) * (m / 64u);
                            if (g128x64 >= 40u) {
                                grid = g128x64; bx = 256;
                                fname = a->type == GGML_TYPE_F16 ? "k_gemm128x64_f16" : "k_gemm128x64_q8_0";
                            }
                        }
                    }
                    if (grid == 0) {
                        grid = static_cast<uint64_t>(n / 64u) * (m / 64u);
                        bx = 256;
                        fname = a->type == GGML_TYPE_F16 ? "k_gemm_f16" : "k_gemm_q8_0";
                    }
                    if (grid > 0xffffffffULL) return false;
                    ArgBuf fargs;
                    fargs.ptr(a->data); fargs.ptr(b->data); fargs.ptr(node->data);
                    fargs.u32(n); fargs.u32(k);
                    fargs.u64(a->nb[1]); fargs.u64(b->nb[1]);
                    fargs.u64(node->nb[0]); fargs.u64(node->nb[1]);
                    return launch_args(runtime, fname.c_str(), static_cast<uint32_t>(grid), 1, 1, bx, 1, 1, fargs);
                }
            }
            const uint64_t n_tiles = (static_cast<uint64_t>(n) + 7u) / 8u;
            const uint64_t total_wgs = n_tiles * ((static_cast<uint64_t>(m) + 3u) / 4u) * batch2 * batch3;
            std::string name = std::string("k_mm_") + type_suffix(a->type);
            ArgBuf args;
            args.ptr(a->data); args.ptr(b->data); args.ptr(node->data);
            args.ptr(sa ? sa->data : nullptr);
            args.u32(n); args.u32(m); args.u32(k);
            args.u32(btype); args.u32(dtype);
            args.u32(batch2); args.u32(batch3); args.u32(a_ne2); args.u32(a_ne3);
            args.u32(b->type == GGML_TYPE_F32 ? 4u : 2u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[0]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[1]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[2]) : 1u);
            args.u32(sa ? static_cast<uint32_t>(sa->ne[3]) : 1u);
            args.u64(a->nb[1]); args.u64(a->nb[2]); args.u64(a->nb[3]);
            args.u64(b->nb[1]); args.u64(b->nb[2]); args.u64(b->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u64(sa ? sa->nb[0] : 0u); args.u64(sa ? sa->nb[1] : 0u);
            args.u64(sa ? sa->nb[2] : 0u); args.u64(sa ? sa->nb[3] : 0u);
            if (total_wgs == 0 || total_wgs > 0xffffffffULL) return total_wgs == 0;
            return launch_args(runtime, name.c_str(), static_cast<uint32_t>(total_wgs),
                               1, 1, 256, 1, 1, args);
        }
        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor* as = src0;
            const ggml_tensor* b = src1;
            const ggml_tensor* ids = node->src[2];
            const ggml_tensor* sa = node->src[3];
            const uint32_t n = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k = static_cast<uint32_t>(as->ne[0]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            uint32_t sa_mode = 0;
            if (sa) {
                const bool per_ch_exp = sa->ne[0] == as->ne[1] && sa->ne[1] == as->ne[2] &&
                                        sa->ne[2] == 1 && sa->ne[3] == 1;
                if (per_ch_exp) sa_mode = 3;
                else if (ggml_nelements(sa) == as->ne[2]) sa_mode = 2;
                else sa_mode = 1;
            }
            static const bool no_wmma_moe = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const uint32_t n_experts = static_cast<uint32_t>(as->ne[2]);
            const uint32_t P_tot = n_slots * n_tokens;
            const enum ggml_prec mp0 = ggml_prec_get_src(node, 0);
            const enum ggml_prec mp1 = ggml_prec_get_src(node, 1);
            const bool moe_allow_wmma = !no_wmma_moe &&
                                        (mp0 == GGML_PREC_UNDEFINED || mp0 >= GGML_PREC_F16) &&
                                        (mp1 == GGML_PREC_UNDEFINED || mp1 >= GGML_PREC_F16);
            // WAVE-9A: Expert-deduplicated M=2..8 standalone MUL_MAT_ID (reads each unique expert ONCE!)
            if (kfd_w9a_moe_enabled() && !sa && !node->src[4] &&
                b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                n_tokens >= 2u && n_tokens <= 8u && n_slots >= 1u && n_slots <= 16u && P_tot <= 128u &&
                n > 0u && k > 0u && b->ne[1] > 0 &&
                b->nb[0] == 4u && (reinterpret_cast<uintptr_t>(b->data) & 15u) == 0 &&
                ((b->nb[1] | b->nb[2]) & 15u) == 0 && node->nb[0] == 4u) {
                const uint64_t aa_w9 = reinterpret_cast<uintptr_t>(as->data) | as->nb[1] | as->nb[2];
                const char* w9msfx = nullptr;
                bool w9mok = false;
                switch (as->type) {
                    case GGML_TYPE_Q4_K: w9msfx = "q4_k"; w9mok = (k & 255u) == 0 && (aa_w9 & 1u) == 0; break;
                    case GGML_TYPE_Q5_K: w9msfx = "q5_k"; w9mok = (k & 255u) == 0 && (aa_w9 & 1u) == 0; break;
                    case GGML_TYPE_Q6_K: w9msfx = "q6_k"; w9mok = (k & 255u) == 0 && (aa_w9 & 1u) == 0; break;
                    case GGML_TYPE_Q8_0: w9msfx = "q8_0"; w9mok = (k & 31u)  == 0 && (aa_w9 & 1u) == 0; break;
                    case GGML_TYPE_BF16: w9msfx = "bf16"; w9mok = (aa_w9 & 15u) == 0; break;
                    case GGML_TYPE_F16:  w9msfx = "f16";  w9mok = (aa_w9 & 15u) == 0; break;
                    default: break;
                }
                if (w9mok) {
                    void* tbuf = w9a_ensure_moe_tasks(runtime, registry, ids);
                    if (tbuf) {
                        ArgBuf ma;
                        ma.ptr(as->data); ma.ptr(b->data); ma.ptr(node->data); ma.ptr(tbuf);
                        ma.u32(n); ma.u32(k); ma.u32(static_cast<uint32_t>(b->ne[1]));
                        ma.u64(as->nb[1]); ma.u64(as->nb[2]);
                        ma.u64(b->nb[1]); ma.u64(b->nb[2]);
                        ma.u64(node->nb[0]); ma.u64(node->nb[1]); ma.u64(node->nb[2]);
                        char kname[64];
                        std::snprintf(kname, sizeof(kname), "k_w9a_moe_single_%s_slc", w9msfx);
                        if (!launch_args(runtime, kname, grid_for(n, 4), P_tot, 1, 128, 1, 1, ma)) return false;
                        registry->moe_buf_in_use = true;
                        return true;
                    }
                }
            }
            if (moe_allow_wmma && !node->src[4] && node->type == GGML_TYPE_F32 &&
                (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16) &&
                (!sa || sa->type == GGML_TYPE_F32) &&
                n_tokens >= 8u && n_experts > 0u && n_experts <= 512u && n_tokens < 65536u && n_slots < 65536u &&
                n >= 32u && k >= 32u && b->nb[0] == ggml_type_size(b->type)) {
                const char* wsfx = nullptr;
                bool wok = false;
                const uint64_t aa = reinterpret_cast<uintptr_t>(as->data) | as->nb[1] | as->nb[2];
                switch (as->type) {
                    case GGML_TYPE_F16:    wsfx = "f16";    wok = (aa & 15u) == 0; break;
                    case GGML_TYPE_BF16:   wsfx = "bf16";   wok = (aa & 15u) == 0; break;
                    case GGML_TYPE_F32:    wsfx = "f32";    wok = (aa & 15u) == 0 && op_i32(node, 0) != GGML_PREC_F32; break;
                    case GGML_TYPE_Q8_0:   wsfx = "q8_0";   wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q4_0:   wsfx = "q4_0";   wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q4_1:   wsfx = "q4_1";   wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q5_0:   wsfx = "q5_0";   wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q5_1:   wsfx = "q5_1";   wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_IQ4_NL: wsfx = "iq4_nl"; wok = (k & 31u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_MXFP4:  wsfx = "mxfp4";  wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q2_K:   wsfx = "q2_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q3_K:   wsfx = "q3_k";   wok = (k & 255u) == 0; break;
                    case GGML_TYPE_Q4_K:   wsfx = "q4_k";   wok = (k & 255u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q5_K:   wsfx = "q5_k";   wok = (k & 255u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_Q6_K:   wsfx = "q6_k";   wok = (k & 255u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_IQ4_XS: wsfx = "iq4_xs"; wok = (k & 255u) == 0 && (aa & 1u) == 0; break;
                    case GGML_TYPE_NVFP4:  wsfx = "nvfp4";  wok = (k & 63u) == 0; break;
                    case GGML_TYPE_F8_E4M3:wsfx = "f8_e4m3";wok = (k & 31u) == 0; break;
                    case GGML_TYPE_Q1_0:   wsfx = "q1_0";   wok = (k & 127u) == 0; break;
                    case GGML_TYPE_Q2_0:   wsfx = "q2_0";   wok = (k & 63u) == 0; break;
                    case GGML_TYPE_TQ1_0:  wsfx = "tq1_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_TQ2_0:  wsfx = "tq2_0";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_PTQ1_0: wsfx = "ptq1_0"; wok = (k & 127u) == 0; break;
                    case GGML_TYPE_IQ2_XXS:wsfx = "iq2_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_XS: wsfx = "iq2_xs"; wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ2_S:  wsfx = "iq2_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_XXS:wsfx = "iq3_xxs";wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ3_S:  wsfx = "iq3_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_S:  wsfx = "iq1_s";  wok = (k & 255u) == 0; break;
                    case GGML_TYPE_IQ1_M:  wsfx = "iq1_m";  wok = (k & 255u) == 0; break;
                    default: break;
                }
                if (wsfx && wok) {
                    // WAVE-12 (#03): Direct-Gather-B + SLC=1 + Shared-LDS MoE for avg_tok <= 32
                    const uint32_t avg_tok_w12 = (P_tot + n_experts - 1u) / n_experts;
                    const uint32_t b_ne1_w12 = static_cast<uint32_t>(b->ne[1]);
                    const uintptr_t out_lo_m = reinterpret_cast<uintptr_t>(node->data);
                    const uintptr_t out_hi_m = out_lo_m + ggml_nbytes(node);
                    auto overlaps_out_m = [&](const ggml_tensor* t) -> bool {
                        if (!t || !t->data) return false;
                        const uintptr_t t_lo = reinterpret_cast<uintptr_t>(t->data);
                        const uintptr_t t_hi = t_lo + ggml_nbytes(t);
                        return t_lo < out_hi_m && out_lo_m < t_hi;
                    };
                    const bool moe3_std_type =
                        as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K ||
                        as->type == GGML_TYPE_Q6_K || as->type == GGML_TYPE_Q4_0;
                    if (kfd_w12_moe3_enabled() && moe3_std_type &&
                        avg_tok_w12 <= 32u && b_ne1_w12 > 0u && n_slots > 0u &&
                        ggml_nbytes(b) <= (24ULL << 20) &&
                        !overlaps_out_m(b) && !overlaps_out_m(ids)) {
                        const uint32_t tile_bn_03 = (avg_tok_w12 <= 10u) ? 16u : 64u;
                        const uint32_t T_max_03 = (P_tot / tile_bn_03) + std::min(P_tot, n_experts);
                        const uint64_t meta_sz_03  = 256ULL;
                        const uint64_t pairs_sz_03 = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                        const uint64_t desc_sz_03  = (static_cast<uint64_t>(T_max_03) * 12u + 255ULL) & ~255ULL;
                        const uint64_t total_moe_sz_03 = meta_sz_03 + pairs_sz_03 + desc_sz_03;
                        auto& mc = registry->moe_cache;
                        const bool ids_hit = mc.valid && mc.p_tokpos == nullptr &&
                                             mc.ids_ptr == ids->data &&
                                             mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                             mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_03 &&
                                             mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                             total_moe_sz_03 <= registry->moe_buf_bytes;
                        void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                            : registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz_03));
                        if (buf) {
                            uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                            uint8_t* p_pairs = p_meta + meta_sz_03;
                            uint8_t* p_desc  = p_pairs + pairs_sz_03;
                            if (!ids_hit) {
                                if (registry->moe_buf_in_use) {
                                    if (!runtime.barrier()) return false;
                                    registry->clear_in_use();
                                }
                                ArgBuf gargs;
                                gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                                gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_03);
                                gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                                registry->w9a_moe_cache.valid = false;
                                if (!launch_args(runtime, "k_w12_03_moe_group_pairs", 1, 1, 1, 256, 1, 1, gargs)) return false;
                                if (!runtime.barrier()) return false;
                                registry->clear_in_use();
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                mc = {true, (as->type == GGML_TYPE_BF16), ids->data, ilo, ilo + ggml_nbytes(ids),
                                      nullptr, 0u, 0u, -1,
                                      n_experts, n_slots, n_tokens, tile_bn_03, 0u, 0u,
                                      ids->nb[0], ids->nb[1], 0u, 0u,
                                      p_meta, p_pairs, p_desc, nullptr, nullptr, false};
                            }
                            ArgBuf zargs;
                            zargs.ptr(ids->data); zargs.ptr(p_meta); zargs.ptr(node->data);
                            zargs.u32(n); zargs.u32(n_slots); zargs.u32(n_tokens); zargs.u32(n_experts);
                            zargs.u64(ids->nb[0]); zargs.u64(ids->nb[1]);
                            zargs.u64(node->nb[0]); zargs.u64(node->nb[1]); zargs.u64(node->nb[2]);
                            if (!launch_args(runtime, "k_moe_zero_neg", std::min(P_tot, 80u), 1, 1, 256, 1, 1, zargs)) return false;
                            const uint32_t m_tiles = (n + 127u) / 128u;
                            char mname[48];
                            std::snprintf(mname, sizeof(mname), "k_w12_wmma_moe_%u_%s", tile_bn_03, wsfx);
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(node->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.ptr(sa ? sa->data : nullptr);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sa_mode);
                            wargs.u32(b_ne1_w12); wargs.u32(static_cast<uint32_t>(type_code(b->type)));
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                            wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                            wargs.u64(node->nb[0]); wargs.u64(node->nb[1]); wargs.u64(node->nb[2]);
                            wargs.u64(sa ? sa->nb[0] : 0u); wargs.u64(sa ? sa->nb[1] : 0u);
                            if (!launch_args(runtime, mname, m_tiles * T_max_03, 1, 1, 256, 1, 1, wargs)) return false;
                            registry->moe_buf_in_use = true;
                            return true;
                        }
                    }
                    const uint32_t k_pad = (k + 63u) & ~63u;
                    const uint32_t k_stride = k_pad + 64u;
                    const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                    const bool has_sub_bn = (as->type == GGML_TYPE_F16 || as->type == GGML_TYPE_BF16 ||
                                             as->type == GGML_TYPE_F32 || as->type == GGML_TYPE_Q8_0 ||
                                             as->type == GGML_TYPE_Q4_0 || as->type == GGML_TYPE_Q4_K ||
                                             as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K ||
                                             as->type == GGML_TYPE_MXFP4 || as->type == GGML_TYPE_IQ4_XS);
                    const bool has_bn128 = (as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_BF16 ||
                                            as->type == GGML_TYPE_F16 || as->type == GGML_TYPE_Q4_K ||
                                            as->type == GGML_TYPE_Q4_0);
                    const uint32_t avg_tok = (P_tot + n_experts - 1u) / n_experts;
                    const uint32_t tile_bn = (has_bn128 && avg_tok >= 48u && n >= 128u) ? 128u
                                           : (!has_sub_bn ? 64u : (avg_tok <= 8u ? 16u : (avg_tok <= 28u ? 32u : 64u)));
                    const uint32_t T_max = (P_tot / tile_bn) + std::min(P_tot, n_experts);
                    const uint64_t meta_sz   = 256ULL;
                    const uint64_t pairs_sz  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                    const uint64_t tokpos_sz = kfd_w12_pack_enabled() ? pairs_sz : 0ULL;
                    const uint64_t desc_sz   = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
                    const uint64_t bpad_sz   = static_cast<uint64_t>(P_tot) * d_nb1;
                    const uint64_t moe_sz_cap = kfd_w11_enabled() ? (1024ULL << 20) : (256ULL << 20);
                    const uint64_t total_moe_sz = meta_sz + pairs_sz + tokpos_sz + desc_sz + bpad_sz;
                    if (total_moe_sz <= moe_sz_cap) {
                        const bool moe_bf16 = (as->type == GGML_TYPE_BF16);
                        auto& mc = registry->moe_cache;
                        const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
                        const bool ids_hit = mc.valid &&
                                             ((tokpos_sz != 0u) == (mc.p_tokpos != nullptr)) &&
                                             mc.ids_ptr == ids->data &&
                                             mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                             mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                             mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                             total_moe_sz <= registry->moe_buf_bytes;
                        const bool mhit = ids_hit && mc.is_bf16 == moe_bf16 &&
                                          mc.b_ptr == b->data &&
                                          mc.b_type == static_cast<int>(b->type) &&
                                          mc.k == k && mc.b_ne1 == b_ne1_u &&
                                          mc.b_nb1 == b->nb[1] && mc.b_nb2 == b->nb[2];
                        void* buf = (mhit || ids_hit) ? static_cast<void*>(mc.p_meta)
                                                      : registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz));
                        if (buf) {
                            uint8_t* p_meta   = static_cast<uint8_t*>(buf);
                            uint8_t* p_pairs  = p_meta + meta_sz;
                            uint8_t* p_tokpos = tokpos_sz ? (p_pairs + pairs_sz) : nullptr;
                            uint8_t* p_desc   = p_pairs + pairs_sz + tokpos_sz;
                            uint8_t* p_bpad   = p_desc + desc_sz;
                            if (!mhit) {
                                if (registry->moe_buf_in_use) {
                                    if (!runtime.barrier()) return false;
                                    registry->clear_in_use();
                                }
                                if (!ids_hit) {
                                    if (registry) registry->w9a_moe_cache.valid = false;
                                    if (!w12_launch_moe_group(runtime, ids, p_meta, p_pairs, p_tokpos, p_desc,
                                                              n_experts, n_slots, n_tokens, tile_bn)) return false;
                                    if (!runtime.barrier()) return false;
                                }
                                if (!w12_launch_moe_pack_b(runtime, registry, b, p_pairs, p_tokpos, p_meta, p_bpad,
                                                           n_tokens, n_slots, k, k_pad, d_nb1, bpad_sz, moe_bf16)) return false;
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                                mc = {true, moe_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                      b->data, blo, blo + ggml_nbytes(b), static_cast<int>(b->type),
                                      n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                      ids->nb[0], ids->nb[1], b->nb[1], b->nb[2],
                                      p_meta, p_pairs, p_desc, p_bpad, p_tokpos};
                            }
                            ArgBuf zargs;
                            zargs.ptr(ids->data); zargs.ptr(p_meta); zargs.ptr(node->data);
                            zargs.u32(n); zargs.u32(n_slots); zargs.u32(n_tokens); zargs.u32(n_experts);
                            zargs.u64(ids->nb[0]); zargs.u64(ids->nb[1]);
                            zargs.u64(node->nb[0]); zargs.u64(node->nb[1]); zargs.u64(node->nb[2]);
                            if (!launch_args(runtime, "k_moe_zero_neg", std::min(P_tot, 80u), 1, 1, 256, 1, 1, zargs)) return false;
                            if (!mhit) {
                                if (!runtime.barrier()) return false;
                                registry->clear_in_use();
                            }
                            // 3. Expert-grouped BK=64 WMMA GEMM across all active experts!
                            const bool use_dir32 = false;
                            const uint32_t bm_moe = (tile_bn == 128u) ? 128u : 64u;
                            const uint32_t bx_moe = (tile_bn == 128u) ? 256u : 128u;
                            const uint32_t m_tiles = (n + bm_moe - 1u) / bm_moe;
                            const bool w10b_bn64 = (tile_bn == 64u) &&
                                                   ((as->type == GGML_TYPE_Q4_K && (k & 255u) == 0u) ||
                                                    (as->type == GGML_TYPE_Q5_1 && (k & 31u) == 0u));
                            const bool use_w10b_moe = kfd_w10b_moe_enabled() && !use_dir32 && w10b_bn64 &&
                                                      as->nb[1] >= ggml_row_size(as->type, k) &&
                                                      static_cast<uint64_t>(64u) * as->nb[1] <= 0x7fffffffULL;
                            char mname[48];
                            if (use_w10b_moe) std::snprintf(mname, sizeof(mname), "k_w10b_wmma_moe_64_%s", wsfx);
                            else if (use_dir32) std::snprintf(mname, sizeof(mname), "k_wmma_moe_dir32_%s", wsfx);
                            else std::snprintf(mname, sizeof(mname), "k_wmma_moe_%u_%s", tile_bn, wsfx);
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(p_bpad); wargs.ptr(node->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.ptr(sa ? sa->data : nullptr);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sa_mode);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]); wargs.u64(d_nb1);
                            wargs.u64(node->nb[0]); wargs.u64(node->nb[1]); wargs.u64(node->nb[2]);
                            wargs.u64(sa ? sa->nb[0] : 0u); wargs.u64(sa ? sa->nb[1] : 0u);
                            if (!launch_args(runtime, mname, m_tiles * T_max, 1, 1, bx_moe, 1, 1, wargs)) return false;
                            registry->moe_buf_in_use = true;
                            return true;
                        }
                    }
                }
            }
            if (kfd_w10b_moe_enabled() && as->type == GGML_TYPE_Q5_1 && !node->src[4] &&
                b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                b->nb[0] == 4u && (reinterpret_cast<uintptr_t>(b->data) & 15u) == 0 &&
                (b->nb[1] & 15u) == 0 && (b->nb[2] & 15u) == 0 &&
                (k & 31u) == 0 && static_cast<uint64_t>(k >> 5) * 24u <= 0x7fffffffULL) {
                const uint64_t n2_q51 = static_cast<uint64_t>((n + 1u) >> 1) * n_slots * n_tokens;
                if (n2_q51 > 0 && n2_q51 <= 0xffffffffULL) {
                    ArgBuf margs;
                    margs.ptr(as->data); margs.ptr(b->data); margs.ptr(node->data); margs.ptr(ids->data);
                    margs.ptr(sa ? sa->data : nullptr);
                    margs.u32(n); margs.u32(k); margs.u32(n_slots); margs.u32(n_tokens);
                    margs.u32(static_cast<uint32_t>(b->ne[1])); margs.u32(sa_mode);
                    margs.u64(ids->nb[0]); margs.u64(ids->nb[1]);
                    margs.u64(as->nb[1]); margs.u64(as->nb[2]);
                    margs.u64(b->nb[1]); margs.u64(b->nb[2]);
                    margs.u64(node->nb[0]); margs.u64(node->nb[1]); margs.u64(node->nb[2]);
                    margs.u64(sa ? sa->nb[0] : 0u); margs.u64(sa ? sa->nb[1] : 0u);
                    return launch_args(runtime, "k_w10b_mm_id_fast2_q5_1_slc", grid_for(n2_q51, 4), 1, 1, 128, 1, 1, margs);
                }
            }
            if (!sa && !node->src[4] && b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                b->nb[0] == 4u && (reinterpret_cast<uintptr_t>(b->data) & 15u) == 0 &&
                (b->nb[1] & 15u) == 0 && (b->nb[2] & 15u) == 0) {
                const uint64_t total_waves = static_cast<uint64_t>(n) * n_slots * n_tokens;
                const uintptr_t aa = reinterpret_cast<uintptr_t>(as->data);
                const char* msfx = nullptr;
                bool mok = false;
                switch (as->type) {
                    case GGML_TYPE_Q4_K:   msfx = "q4_k";   mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_Q5_K:   msfx = "q5_k";   mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_Q6_K:   msfx = "q6_k";   mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_IQ4_XS: msfx = "iq4_xs"; mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_Q8_0:   msfx = "q8_0";   mok = (k & 31u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_Q4_0:   msfx = "q4_0";   mok = (k & 31u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 1u) == 0; break;
                    case GGML_TYPE_MXFP4:  msfx = "mxfp4";  mok = (k & 31u) == 0; break;
                    case GGML_TYPE_F16:    msfx = "f16";    mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 15u) == 0; break;
                    case GGML_TYPE_BF16:   msfx = "bf16";   mok = (k & 255u) == 0 && ((aa | as->nb[1] | as->nb[2]) & 15u) == 0; break;
                    default: break;
                }
                if (msfx && mok && total_waves > 0) {
                    const bool use_f8  = (as->type == GGML_TYPE_Q8_0) && (k == 512u) && (total_waves >= 1024u) && (total_waves <= 0xffffffffULL);
                    const bool use_f16 = !use_f8 && (as->type == GGML_TYPE_Q8_0) && (k <= 1024u) && ((k & 255u) == 0u) && (total_waves <= 0xffffffffULL);
                    const bool use_f2  = !use_f8 && !use_f16 && (as->type == GGML_TYPE_Q8_0 || as->type == GGML_TYPE_Q4_K) && (n >= 64u) && (total_waves <= 0xffffffffULL);
                    char mname[32];
                    std::snprintf(mname, sizeof(mname), use_f8 ? "k_mm_id_fast8_%s" : (use_f16 ? "k_mm_id_fast16_%s" : (use_f2 ? "k_mm_id_fast2_%s" : "k_mm_id_fast_%s")), msfx);
                    ArgBuf margs;
                    margs.ptr(as->data); margs.ptr(b->data); margs.ptr(node->data); margs.ptr(ids->data);
                    margs.u32(n); margs.u32(k); margs.u32(n_slots); margs.u32(n_tokens);
                    margs.u32(static_cast<uint32_t>(b->ne[1]));
                    margs.u64(ids->nb[0]); margs.u64(ids->nb[1]);
                    margs.u64(as->nb[1]); margs.u64(as->nb[2]);
                    margs.u64(b->nb[1]); margs.u64(b->nb[2]);
                    margs.u64(node->nb[0]); margs.u64(node->nb[1]); margs.u64(node->nb[2]);
                    const uint32_t gx_m = use_f8 ? grid_for(total_waves, 16)
                                        : (use_f16 ? grid_for(total_waves, 8)
                                                   : grid_for(use_f2 ? (static_cast<uint64_t>((n + 1u) >> 1) * n_slots * n_tokens) : total_waves, 4));
                    return launch_args(runtime, mname, gx_m, 1, 1, 128, 1, 1, margs);
                }
            }
            std::string name = std::string("k_mm_id_") + type_suffix(as->type);
            ArgBuf args;
            args.ptr(as->data); args.ptr(b->data); args.ptr(node->data);
            args.ptr(ids->data); args.ptr(sa ? sa->data : nullptr); args.ptr(nullptr);
            args.u32(n); args.u32(k); args.u32(n_slots); args.u32(n_tokens);
            args.u32(static_cast<uint32_t>(b->ne[1]));
            args.u32(static_cast<uint32_t>(type_code(b->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(sa_mode); args.u32(0u);
            args.u32(b->type == GGML_TYPE_F32 ? 4u : 2u);
            args.u64(ids->nb[0]); args.u64(ids->nb[1]);
            args.u64(as->nb[1]); args.u64(as->nb[2]);
            args.u64(b->nb[1]); args.u64(b->nb[2]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]);
            args.u64(sa ? sa->nb[0] : 0u); args.u64(sa ? sa->nb[1] : 0u);
            const uint64_t total_waves = static_cast<uint64_t>(n) * n_slots * n_tokens;
            const uint32_t gx = grid_for(total_waves, 4);
            if (gx == 0) return true;
            return launch_args(runtime, name.c_str(), gx, 1, 1, 128, 1, 1, args);
        }
        case GGML_OP_SOFT_MAX: {
            const ggml_tensor* mask = src1;
            const ggml_tensor* sinks = node->src[2];
            const uint32_t mask_type = mask ? (mask->type == GGML_TYPE_F16 ? 1u : 2u) : 0u;
            const uint32_t n_rows = ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(mask ? mask->data : nullptr);
            args.ptr(sinks ? sinks->data : nullptr); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(mask_type);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
            args.u32(n_head_log2_of(ne2));
            args.f32(op_f32(node, 0)); args.f32(op_f32(node, 1));
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(mask ? mask->nb[1] : 0u); args.u64(mask ? mask->nb[2] : 0u); args.u64(mask ? mask->nb[3] : 0u);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            if (ne0 >= 256u) {
                return launch_args(runtime, "k_softmax_256", n_rows, 1, 1, 256, 1, 1, args);
            }
            return launch_args(runtime, "k_softmax", n_rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const ggml_tensor* pos = src1;
            const ggml_tensor* freq = node->src[2];
            const int n_dims = op_i32(node, 1);
            const int mode = op_i32(node, 2);
            const int n_ctx_orig = op_i32(node, 4);
            const bool truncate = op_i32(node, 3) == 0;
            const float freq_base = op_f32(node, 5);
            const float freq_scale = op_f32(node, 6);
            const float ext_factor = op_f32(node, 7);
            const float attn_factor = op_f32(node, 8);
            const float beta_fast = op_f32(node, 9);
            const float beta_slow = op_f32(node, 10);
            const int n_offs = op_i32(node, 15);
            const int32_t s0 = op_i32(node, 11), s1 = op_i32(node, 12);
            const int32_t s2 = op_i32(node, 13), s3 = op_i32(node, 14);
            const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
            auto corr_dim = [&](float n_rot) -> float {
                return static_cast<float>(n_dims) *
                       std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * KFD_PI)) /
                       (2.0f * std::log(freq_base));
            };
            float corr0 = corr_dim(beta_fast);
            float corr1 = corr_dim(beta_slow);
            if (truncate) {
                corr0 = std::floor(corr0);
                corr1 = std::ceil(corr1);
            }
            corr0 = std::max(0.0f, corr0);
            corr1 = std::min(static_cast<float>(n_dims - 1), corr1);
            float mscale = attn_factor;
            if (ext_factor != 0.0f) {
                mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
            }
            const uint32_t rows = ne1 * ne2 * ne3;
            if (rows == 0) return true;
            if (mode == 24) {
                std::string name = std::string("k_rope_vision_") + type_suffix(src0->type);
                ArgBuf args;
                args.ptr(src0->data); args.ptr(node->data); args.ptr(pos->data);
                args.ptr(freq ? freq->data : nullptr);
                args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
                args.u32(static_cast<uint32_t>(n_dims)); args.u32(static_cast<uint32_t>(mode));
                args.u32(static_cast<uint32_t>(n_offs));
                args.u32(static_cast<uint32_t>(s0)); args.u32(static_cast<uint32_t>(s1));
                args.u32(static_cast<uint32_t>(s2)); args.u32(static_cast<uint32_t>(s3));
                args.f32(theta_scale); args.f32(freq_scale); args.f32(ext_factor);
                args.f32(mscale); args.f32(corr0); args.f32(corr1);
                args.f32(node->op == GGML_OP_ROPE_BACK ? -1.0f : 1.0f);
                args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
                args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                return launch_args(runtime, name.c_str(), rows, 1, 1, 32, 1, 1, args);
            }
            const float log2_ts = std::log2(theta_scale);
            const uint32_t wpw = (rows <= 64u) ? 1u : 4u;
            std::string name = std::string("k_rope_") + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data); args.ptr(pos->data);
            args.ptr(freq ? freq->data : nullptr);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(n_dims)); args.u32(static_cast<uint32_t>(mode));
            args.u32(static_cast<uint32_t>(n_offs));
            args.u32(static_cast<uint32_t>(s0)); args.u32(static_cast<uint32_t>(s1));
            args.u32(static_cast<uint32_t>(s2)); args.u32(static_cast<uint32_t>(s3));
            args.f32(log2_ts); args.f32(freq_scale); args.f32(ext_factor);
            args.f32(mscale); args.f32(corr0); args.f32(corr1);
            args.f32(node->op == GGML_OP_ROPE_BACK ? -1.0f : 1.0f);
            args.u32(wpw);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, name.c_str(), grid_for(rows, wpw), 1, 1, wpw * 32u, 1, 1, args);
        }
        case GGML_OP_FLASH_ATTN_BACK: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* dgrad = node->src[3];
            const uint32_t D = static_cast<uint32_t>(q->ne[0]);
            const uint32_t N = static_cast<uint32_t>(q->ne[1]);
            const uint32_t M = static_cast<uint32_t>(k->ne[1]);
            const uint32_t P = M - N;
            const uint32_t n_qh = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_kh = static_cast<uint32_t>(k->ne[2]);
            const uint32_t n_batch = static_cast<uint32_t>(q->ne[3]);
            const uint32_t masked = op_i32(node, 0) != 0 ? 1u : 0u;
            const uint64_t n_elem_out = static_cast<uint64_t>(ggml_nelements(node));
            if (n_elem_out != 0) {
                if (!launch_fill_f32(runtime, node->data, 0.0f, static_cast<uint32_t>(n_elem_out))) return false;
                if (!runtime.barrier()) return false;
            }
            const uint64_t elem_q = static_cast<uint64_t>(ggml_nelements(q));
            const uint64_t elem_k = static_cast<uint64_t>(ggml_nelements(k));
            const uint64_t off_k = GGML_PAD(elem_q * 4u, GGML_MEM_ALIGN);
            const uint64_t off_v = off_k + GGML_PAD(elem_k * 4u, GGML_MEM_ALIGN);
            const uint64_t scratch_bytes = static_cast<uint64_t>(n_kh) * n_batch * 2u * M * 4u;
            void * scratch = registry->ensure_scratch(static_cast<size_t>(scratch_bytes));
            if (!scratch) return false;
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(v->data); args.ptr(dgrad->data);
            args.ptr(node->data); args.ptr(scratch);
            args.u32(D); args.u32(N); args.u32(P); args.u32(M);
            args.u32(n_qh); args.u32(n_kh); args.u32(n_batch); args.u32(masked);
            args.f32(1.0f / std::sqrt(static_cast<float>(D)));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[1]); args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(v->nb[1]); args.u64(v->nb[2]); args.u64(v->nb[3]);
            args.u64(dgrad->nb[1]); args.u64(dgrad->nb[2]); args.u64(dgrad->nb[3]);
            args.u64(off_k); args.u64(off_v);
            return launch_args(runtime, "k_flash_attn_back_f32", n_kh * n_batch, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* mask = node->src[3];
            const ggml_tensor* sinks = node->src[4];
            const ggml_tensor* kv_rows = node->src[5];
            const ggml_tensor* bias = node->src[6];
            const ggml_tensor* bias_idxs = node->src[7];
            const uint32_t n_q = static_cast<uint32_t>(q->ne[1]);
            const uint32_t n_h = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_batch = static_cast<uint32_t>(q->ne[3]);
            const uint32_t n_cols = static_cast<uint32_t>(kv_rows ? kv_rows->ne[0] : k->ne[1]);
            const uint32_t mask_type = mask ? (mask->type == GGML_TYPE_F16 ? 1u : 2u) : 0u;
            const uint32_t dk_fa = static_cast<uint32_t>(q->ne[0]);
            const uint32_t dv_fa = static_cast<uint32_t>(v->ne[0]);
            const uint32_t nq_b = (dk_fa + 31u) / 32u;
            const uint32_t nav_b = (dv_fa + 31u) / 32u;
            const bool fa_kv_same_fast = (k->type == v->type) &&
                                         (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 ||
                                          ((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                                           (dk_fa & 31u) == 0u && (dv_fa & 31u) == 0u));
            static const bool no_fa_wmma = std::getenv("GGML_KFD_NO_FA_WMMA") != nullptr;
            if (fa_kv_same_fast && dk_fa <= 256u && dv_fa <= 256u) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t rows_group = rk2 * n_q;
                const bool kv_is_float = (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32);
                const char* kvsfx = (k->type == GGML_TYPE_F16) ? "f16" :
                                    (k->type == GGML_TYPE_F32) ? "f32" :
                                    (k->type == GGML_TYPE_Q8_0) ? "q8_0" : "q4_0";
                const bool use_w9b_wmma = !no_fa_wmma && !kv_is_float && kfd_w9b_qkv_pre_enabled() &&
                                          (rows_group >= 16u && n_q >= 8u);
                const bool use_wmma = use_w9b_wmma || (!no_fa_wmma && kv_is_float && (rows_group >= 16u && n_q >= 8u) &&
                                      (op_i32(node, 3) != GGML_PREC_F32 || k->type == GGML_TYPE_F16));
                if (!kv_is_float && !use_w9b_wmma && rows_group >= 16u && n_q >= 8u) goto fa_tile_fallback;
                if (use_wmma && kfd_w8a_fa_enabled() && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && q->type == GGML_TYPE_F32) {
                    const bool is128 = (dk_fa <= 128u && dv_fa <= 128u);
                    const bool use_w12_fa = kfd_w12_fa_enabled();
                    const bool use_w12_fa256 = (!is128 && use_w12_fa);
                    const bool use_w11_fa = kfd_w11_enabled();
                    const uint32_t br_w8a = is128 ? 128u : 64u;
                    const uint32_t bx_w8a = 256u;
                    const uint32_t row_tiles_w8a = (rows_group + br_w8a - 1u) / br_w8a;
                    const uint64_t base_wgs_w8a = static_cast<uint64_t>(n_batch) * k_h * row_tiles_w8a;
                    uint32_t split_w8a = 1u;
                    uint32_t chunk_cols_w8a = n_cols;
                    const uint32_t min_chunk_w8a = 256u;
                    const uint32_t bc_w8a = is128 ? 64u : 32u;
                    if (base_wgs_w8a > 0 && base_wgs_w8a < 80u && n_cols > min_chunk_w8a) {
                        uint64_t want = (160u + base_wgs_w8a - 1u) / base_wgs_w8a;
                        const uint32_t max_split = (n_cols + min_chunk_w8a - 1u) / min_chunk_w8a;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_w8a = static_cast<uint32_t>(want);
                            chunk_cols_w8a = (n_cols + split_w8a - 1u) / split_w8a;
                            chunk_cols_w8a = (chunk_cols_w8a + bc_w8a - 1u) & ~(bc_w8a - 1u);
                            split_w8a = (n_cols + chunk_cols_w8a - 1u) / chunk_cols_w8a;
                        }
                    } else if (use_w12_fa256 && !mask && base_wgs_w8a >= 80u && base_wgs_w8a < 160u &&
                               (base_wgs_w8a % 40u) > 0u && (base_wgs_w8a % 40u) <= 16u && n_cols >= 2048u) {
                        chunk_cols_w8a = ((n_cols + 1u) / 2u + bc_w8a - 1u) & ~(bc_w8a - 1u);
                        split_w8a = (n_cols + chunk_cols_w8a - 1u) / chunk_cols_w8a;
                    }
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    const uint32_t q_dpad = is128 ? 128u : 256u;
                    const uint64_t q_f16_bytes = use_w12_fa256 ? 0ULL
                        : ((static_cast<uint64_t>(n_batch) * k_h * rows_group * q_dpad * 2u + 255u) & ~255ULL);
                    const uint64_t part_bytes = (split_w8a > 1u) ? (rows_total * split_w8a * (2u + dv_fa) * 4u) : 0ULL;
                    void * scratch_all = nullptr;
                    if (q_f16_bytes + part_bytes > 0ULL) {
                        scratch_all = registry->ensure_scratch(static_cast<size_t>(q_f16_bytes + part_bytes));
                        if (!scratch_all) return false;
                    }
                    void * q_f16_ptr = use_w12_fa256 ? nullptr : scratch_all;
                    void * scratch = (split_w8a > 1u) ? static_cast<void *>(static_cast<uint8_t *>(scratch_all) + q_f16_bytes) : nullptr;
                    if (!use_w12_fa256) {
                        const uint64_t total_g8 = static_cast<uint64_t>(n_batch) * k_h * rows_group * (q_dpad >> 3);
                        ArgBuf qargs;
                        qargs.ptr(q->data); qargs.ptr(q_f16_ptr);
                        qargs.u32(dk_fa); qargs.u32(q_dpad);
                        qargs.u32(n_q); qargs.u32(n_h); qargs.u32(k_h); qargs.u32(n_batch);
                        qargs.u64(q->nb[1]); qargs.u64(q->nb[2]); qargs.u64(q->nb[3]);
                        if (!launch_args(runtime, use_w12_fa ? "k_w12_fa_pack_q_f16" : "k_fa_pack_q_f16",
                                         grid_for(total_g8, 256u), 1, 1, 256, 1, 1, qargs)) return false;
                        if (!runtime.barrier()) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_w8a == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    ArgBuf fargs;
                    fargs.ptr(use_w12_fa256 ? q->data : q_f16_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(dk_fa); fargs.u32(dv_fa);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                    fargs.u32(split_w8a); fargs.u32(split_w8a > 1u ? 1u : 0u);
                    fargs.u32(row_tiles_w8a); fargs.u32(chunk_cols_w8a);
                    fargs.u32(inline_gate ? fa_gate->umode : 0u);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    if (use_w12_fa256) {
                        fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(q->nb[3]);
                    }
                    fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                    fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[1] : 0u);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[2] : 0u);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[3] : 0u);
                    fargs.u64(dst_t->nb[1]); fargs.u64(dst_t->nb[2]); fargs.u64(dst_t->nb[3]);
                    fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                    fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                    fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                    fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                    const uint64_t grid = base_wgs_w8a * split_w8a;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    if (!launch_args(runtime, is128 ? "k_w8a_fa_wmma128_f16"
                                                    : (use_w12_fa256 ? "k_w12_fa_wmma256_f16"
                                                                     : (use_w11_fa ? "k_w11_fa_wmma256_f16" : "k_w8a_fa_wmma256_f16")),
                                     static_cast<uint32_t>(grid), 1, 1, bx_w8a, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_w8a > 1u) {
                        if (!runtime.barrier()) return false;
                        if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
                        if (fa_gate) {
                            ArgBuf rargs;
                            rargs.ptr(scratch);
                            rargs.ptr(sinks ? sinks->data : nullptr);
                            rargs.ptr(fa_gate->gate->data);
                            rargs.ptr(fa_gate->out->data);
                            rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                            rargs.u32(split_w8a); rargs.u32(fa_gate->umode);
                            rargs.u64(fa_gate->gate->nb[1]); rargs.u64(fa_gate->gate->nb[2]); rargs.u64(fa_gate->gate->nb[3]);
                            rargs.u64(fa_gate->out->nb[1]); rargs.u64(fa_gate->out->nb[2]); rargs.u64(fa_gate->out->nb[3]);
                            if (!launch_args(runtime, "k_w8a_fa_reduce_gate", grid_for(rows_total, 4u), 1, 1, 128, 1, 1, rargs)) return false;
                            fa_gate->applied = true;
                        } else {
                            ArgBuf rargs;
                            rargs.ptr(scratch);
                            rargs.ptr(sinks ? sinks->data : nullptr);
                            rargs.ptr(node->data);
                            rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                            rargs.u32(split_w8a);
                            rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                            if (!launch_args(runtime, "k_w8a_fa_reduce", grid_for(rows_total, 4u), 1, 1, 128, 1, 1, rargs)) return false;
                        }
                    }
                    return true;
                }
                if (use_w9b_wmma && kfd_w12_fa_enabled() && q->type == GGML_TYPE_F32 &&
                    (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) && v->type == k->type) {
                    const bool is128 = (dk_fa <= 128u && dv_fa <= 128u);
                    const uint32_t br_w12 = is128 ? 128u : 64u;
                    const uint32_t bx_w12 = 256u;
                    const uint32_t row_tiles_w12 = (rows_group + br_w12 - 1u) / br_w12;
                    const uint64_t base_wgs_w12 = static_cast<uint64_t>(n_batch) * k_h * row_tiles_w12;
                    uint32_t split_w12 = 1u;
                    uint32_t chunk_cols_w12 = n_cols;
                    const uint32_t min_chunk_w12 = 256u;
                    if (base_wgs_w12 > 0 && base_wgs_w12 < 80u && n_cols > min_chunk_w12) {
                        uint64_t want = (160u + base_wgs_w12 - 1u) / base_wgs_w12;
                        const uint32_t max_split = (n_cols + min_chunk_w12 - 1u) / min_chunk_w12;
                        if (want > max_split) want = max_split;
                        if (want > 128u) want = 128u;
                        if (want > 1u) {
                            split_w12 = static_cast<uint32_t>(want);
                            chunk_cols_w12 = (n_cols + split_w12 - 1u) / split_w12;
                            chunk_cols_w12 = (chunk_cols_w12 + 31u) & ~31u;
                            split_w12 = (n_cols + chunk_cols_w12 - 1u) / chunk_cols_w12;
                        }
                    }
                    const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                    const uint32_t q_dpad = is128 ? 128u : 256u;
                    const uint64_t q_f16_bytes = (static_cast<uint64_t>(n_batch) * k_h * rows_group * q_dpad * 2u + 255u) & ~255ULL;
                    const uint64_t part_bytes = (split_w12 > 1u) ? (rows_total * split_w12 * (2u + dv_fa) * 4u) : 0ULL;
                    void * scratch_all = registry->ensure_scratch(static_cast<size_t>(q_f16_bytes + part_bytes));
                    if (!scratch_all) return false;
                    void * q_f16_ptr = scratch_all;
                    void * scratch = (split_w12 > 1u) ? static_cast<void *>(static_cast<uint8_t *>(scratch_all) + q_f16_bytes) : nullptr;
                    {
                        const uint64_t total_g8 = static_cast<uint64_t>(n_batch) * k_h * rows_group * (q_dpad >> 3);
                        ArgBuf qargs;
                        qargs.ptr(q->data); qargs.ptr(q_f16_ptr);
                        qargs.u32(dk_fa); qargs.u32(q_dpad);
                        qargs.u32(n_q); qargs.u32(n_h); qargs.u32(k_h); qargs.u32(n_batch);
                        qargs.u64(q->nb[1]); qargs.u64(q->nb[2]); qargs.u64(q->nb[3]);
                        if (!launch_args(runtime, "k_w12_fa_pack_q_f16", grid_for(total_g8, 256u), 1, 1, 256, 1, 1, qargs)) return false;
                        if (!runtime.barrier()) return false;
                    }
                    const bool inline_gate = (fa_gate != nullptr && split_w12 == 1u);
                    const ggml_tensor* dst_t = inline_gate ? fa_gate->out : node;
                    ArgBuf fargs;
                    fargs.ptr(q_f16_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                    fargs.ptr(mask ? mask->data : nullptr);
                    fargs.ptr(sinks ? sinks->data : nullptr);
                    fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                    fargs.ptr(bias ? bias->data : nullptr);
                    fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                    fargs.ptr(inline_gate ? fa_gate->gate->data : nullptr);
                    fargs.ptr(dst_t->data); fargs.ptr(scratch);
                    fargs.u32(dk_fa); fargs.u32(dv_fa);
                    fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                    fargs.u32(k_h); fargs.u32(k_b);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                    fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                    fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                    fargs.u32(split_w12); fargs.u32(split_w12 > 1u ? 1u : 0u);
                    fargs.u32(row_tiles_w12); fargs.u32(chunk_cols_w12);
                    fargs.u32(inline_gate ? fa_gate->umode : 0u);
                    fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                    fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                    fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[1] : 0u);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[2] : 0u);
                    fargs.u64(inline_gate ? fa_gate->gate->nb[3] : 0u);
                    fargs.u64(dst_t->nb[1]); fargs.u64(dst_t->nb[2]); fargs.u64(dst_t->nb[3]);
                    fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                    fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                    fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                    fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                    const uint64_t grid = base_wgs_w12 * split_w12;
                    if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                    const char* w12_qkv_name = is128
                        ? (k->type == GGML_TYPE_Q8_0 ? "k_w12_fa_wmma128_q8_0" : "k_w12_fa_wmma128_q4_0")
                        : (k->type == GGML_TYPE_Q8_0 ? "k_w12_fa_wmma256_q8_0" : "k_w12_fa_wmma256_q4_0");
                    if (!launch_args(runtime, w12_qkv_name, static_cast<uint32_t>(grid), 1, 1, bx_w12, 1, 1, fargs)) return false;
                    if (inline_gate) fa_gate->applied = true;
                    if (split_w12 > 1u) {
                        if (!runtime.barrier()) return false;
                        if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
                        if (fa_gate) {
                            ArgBuf rargs;
                            rargs.ptr(scratch);
                            rargs.ptr(sinks ? sinks->data : nullptr);
                            rargs.ptr(fa_gate->gate->data);
                            rargs.ptr(fa_gate->out->data);
                            rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                            rargs.u32(split_w12); rargs.u32(fa_gate->umode);
                            rargs.u64(fa_gate->gate->nb[1]); rargs.u64(fa_gate->gate->nb[2]); rargs.u64(fa_gate->gate->nb[3]);
                            rargs.u64(fa_gate->out->nb[1]); rargs.u64(fa_gate->out->nb[2]); rargs.u64(fa_gate->out->nb[3]);
                            if (!launch_args(runtime, "k_w8a_fa_reduce_gate", grid_for(rows_total, 4u), 1, 1, 128, 1, 1, rargs)) return false;
                            fa_gate->applied = true;
                        } else {
                            ArgBuf rargs;
                            rargs.ptr(scratch);
                            rargs.ptr(sinks ? sinks->data : nullptr);
                            rargs.ptr(node->data);
                            rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                            rargs.u32(split_w12);
                            rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                            if (!launch_args(runtime, "k_w8a_fa_reduce", grid_for(rows_total, 4u), 1, 1, 128, 1, 1, rargs)) return false;
                        }
                    }
                    return true;
                }
                const uint64_t w9b_k_span = static_cast<uint64_t>(k->ne[1]) * k->nb[1];
                const uint64_t w9b_v_span = static_cast<uint64_t>(v->ne[1]) * v->nb[1];
                const bool use_w9b_dec_wmma = !no_fa_wmma && !use_wmma && !kv_is_float && kfd_w9b_qkv_dec_enabled() &&
                                              (rows_group >= 4u) &&
                                              !bias && op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                              (!mask || mask->ne[2] == 1) &&
                                              w9b_k_span <= 0x70000000ULL && w9b_v_span <= 0x70000000ULL;
                const bool use_w11_f16_dec_wmma = !no_fa_wmma && !use_wmma && !use_w9b_dec_wmma &&
                                                  kfd_w11_enabled() &&
                                                  k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                                                  (rows_group >= 4u) &&
                                                  !bias && op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                                  (!mask || mask->ne[2] == 1) &&
                                                  w9b_k_span <= 0x70000000ULL && w9b_v_span <= 0x70000000ULL;
                const bool use_dec_wmma = !no_fa_wmma && !use_wmma && !use_w9b_dec_wmma && !use_w11_f16_dec_wmma &&
                                          (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
                                          (rows_group >= 4u) &&
                                          !bias && op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                          (!mask || mask->ne[2] == 1);
                const bool any_dec_wmma = use_w9b_dec_wmma || use_w11_f16_dec_wmma || use_dec_wmma;
                const bool use_dec_g4 = !use_wmma && !any_dec_wmma && n_q == 1u &&
                                        k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                                        (dk_fa > 128u || dv_fa > 128u) &&
                                        !bias && op_f32(node, 1) == 0.0f && op_f32(node, 2) == 0.0f &&
                                        (!mask || mask->ne[2] == 1);
                const bool dec128 = (!use_wmma && !use_dec_g4 && dk_fa <= 128u && dv_fa <= 128u);
                const uint32_t br = use_wmma ? ((dk_fa <= 128u && dv_fa <= 128u) ? 128u : 64u)
                                             : (any_dec_wmma ? (dec128 ? 16u : 8u)
                                                             : (use_dec_g4 ? 4u : 8u));
                const uint32_t bx = use_wmma ? 256u : 128u;
                const uint32_t row_tiles = (rows_group + br - 1u) / br;
                const uint64_t base_wgs = static_cast<uint64_t>(n_batch) * k_h * row_tiles;
                uint32_t split = 1u;
                uint32_t chunk_cols = n_cols;
                const uint32_t min_chunk = use_wmma ? 128u : (n_cols <= 256u ? 64u : 32u);
                const bool splitd_dec = use_w9b_dec_wmma || use_w11_f16_dec_wmma;
                const uint32_t target_wgs = use_wmma ? 320u
                                                     : (splitd_dec ? 80u : (use_dec_wmma ? 120u : 160u));
                if (base_wgs > 0 && base_wgs < target_wgs && n_cols > min_chunk) {
                    uint64_t want = any_dec_wmma ? (target_wgs / base_wgs) : ((target_wgs + base_wgs - 1u) / base_wgs);
                    if (use_wmma && base_wgs >= 40u && n_cols <= 2048u) want = 1u;
                    const uint32_t max_split = (n_cols + min_chunk - 1u) / min_chunk;
                    if (want > max_split) want = max_split;
                    if (want > 128u) want = 128u;
                    if (want > 1u) {
                        split = static_cast<uint32_t>(want);
                        chunk_cols = (n_cols + split - 1u) / split;
                        if (use_wmma) {
                            const uint32_t bc = (dk_fa <= 128u && dv_fa <= 128u) ? 64u : 32u;
                            chunk_cols = (chunk_cols + bc - 1u) & ~(bc - 1u);
                            split = (n_cols + chunk_cols - 1u) / chunk_cols;
                        } else if (splitd_dec && n_cols >= 256u) {
                            const uint32_t al = dec128 ? 64u : 32u;
                            chunk_cols = (chunk_cols + al - 1u) & ~(al - 1u);
                            split = (n_cols + chunk_cols - 1u) / chunk_cols;
                        } else if (use_dec_wmma && n_cols >= 256u) {
                            chunk_cols = (chunk_cols + 15u) & ~15u;
                            split = (n_cols + chunk_cols - 1u) / chunk_cols;
                        } else {
                            split = (n_cols + chunk_cols - 1u) / chunk_cols;
                        }
                    }
                }
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                const uint32_t q_dpad = (dk_fa <= 128u && dv_fa <= 128u) ? 128u : 256u;
                const uint64_t q_f16_bytes = use_wmma ? ((static_cast<uint64_t>(n_batch) * k_h * rows_group * q_dpad * 2u + 255u) & ~255ULL) : 0u;
                const uint64_t part_bytes = (split > 1u) ? (rows_total * split * (2u + dv_fa) * 4u) : 0u;
                void * scratch_all = nullptr;
                if (q_f16_bytes + part_bytes > 0u) {
                    scratch_all = registry->ensure_scratch(static_cast<size_t>(q_f16_bytes + part_bytes));
                    if (!scratch_all) return false;
                }
                void * q_ptr = use_wmma ? scratch_all : q->data;
                void * scratch = (split > 1u) ? static_cast<void *>(static_cast<uint8_t *>(scratch_all) + q_f16_bytes) : nullptr;
                if (use_wmma) {
                    const uint64_t total_g8 = static_cast<uint64_t>(n_batch) * k_h * rows_group * (q_dpad >> 3);
                    if (total_g8 > 0u) {
                        ArgBuf pargs;
                        pargs.ptr(q->data); pargs.ptr(q_ptr);
                        pargs.u32(dk_fa); pargs.u32(q_dpad);
                        pargs.u32(n_q); pargs.u32(n_h); pargs.u32(k_h); pargs.u32(n_batch);
                        pargs.u64(q->nb[1]); pargs.u64(q->nb[2]); pargs.u64(q->nb[3]);
                        const uint64_t pgx = (total_g8 + 255u) / 256u;
                        if (pgx > 0xffffffffULL) return false;
                        if (!launch_args(runtime, "k_fa_pack_q_f16", static_cast<uint32_t>(pgx), 1, 1, 256, 1, 1, pargs)) return false;
                        if (!runtime.barrier()) return false;
                    }
                }
                char faname[64];
                if (use_wmma) {
                    std::snprintf(faname, sizeof(faname), use_w9b_wmma ? "k_w9b_fa_wmma%u_%s" : "k_fa_wmma%u_%s",
                                  (dk_fa <= 128u && dv_fa <= 128u) ? 128u : 256u, kvsfx);
                } else if (use_w9b_dec_wmma) {
                    const bool use_kv_slc = kfd_nt_enabled() && g_nt_graph_large && g_kv_active_bytes > (24ULL << 20);
                    std::snprintf(faname, sizeof(faname), "k_w9b_fa_dec_wmma%u_%s%s",
                                  dec128 ? 128u : 256u, kvsfx, use_kv_slc ? "_slc" : "");
                } else if (use_w11_f16_dec_wmma) {
                    const bool use_kv_slc = kfd_nt_enabled() && g_nt_graph_large && g_kv_active_bytes > (24ULL << 20);
                    std::snprintf(faname, sizeof(faname), "k_w11_fa_dec_wmma%u_f16%s",
                                  dec128 ? 128u : 256u, use_kv_slc ? "_slc" : "");
                } else if (use_dec_wmma) {
                    std::snprintf(faname, sizeof(faname), "k_fa_dec_wmma%u_%s",
                                  dec128 ? 128u : 256u, kvsfx);
                } else if (use_dec_g4) {
                    std::snprintf(faname, sizeof(faname), "k_fa_decode256_g4_f16");
                } else {
                    std::snprintf(faname, sizeof(faname), "k_fa_decode%u_%s", dec128 ? 128u : 256u, kvsfx);
                }
                const uint64_t q_nb1_eff = use_wmma ? static_cast<uint64_t>(q_dpad) * 2u : static_cast<uint64_t>(q->nb[1]);
                const uint64_t q_nb2_eff = use_wmma ? static_cast<uint64_t>(rows_group) * q_nb1_eff : static_cast<uint64_t>(q->nb[2]);
                const uint64_t q_nb3_eff = use_wmma ? static_cast<uint64_t>(k_h) * q_nb2_eff : static_cast<uint64_t>(q->nb[3]);
                ArgBuf fargs;
                fargs.ptr(q_ptr); fargs.ptr(k->data); fargs.ptr(v->data);
                fargs.ptr(mask ? mask->data : nullptr);
                fargs.ptr(sinks ? sinks->data : nullptr);
                fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                fargs.ptr(bias ? bias->data : nullptr);
                fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                fargs.ptr(node->data); fargs.ptr(scratch);
                fargs.u32(dk_fa); fargs.u32(dv_fa);
                fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                fargs.u32(k_h); fargs.u32(k_b);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                fargs.u32(split); fargs.u32(split > 1u ? 1u : 0u);
                fargs.u32(row_tiles); fargs.u32(chunk_cols);
                fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                fargs.u64(q_nb1_eff); fargs.u64(q_nb2_eff); fargs.u64(q_nb3_eff);
                fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                const uint64_t grid = base_wgs * split;
                if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                if (!launch_args(runtime, faname, static_cast<uint32_t>(grid), 1, 1, bx, 1, 1, fargs)) return false;
                if (split > 1u) {
                    if (!runtime.barrier()) return false;
                    if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
                    const bool use_w11_red = kfd_w11_enabled() && split >= 16u && split <= 256u;
                    const bool use_w9b_red = !use_w11_red && kfd_w9b_qkv_dec_enabled() && split <= 128u;
                    if (fa_gate) {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(fa_gate->gate->data);
                        rargs.ptr(fa_gate->out->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split); rargs.u32(fa_gate->umode);
                        rargs.u64(fa_gate->gate->nb[1]); rargs.u64(fa_gate->gate->nb[2]); rargs.u64(fa_gate->gate->nb[3]);
                        rargs.u64(fa_gate->out->nb[1]); rargs.u64(fa_gate->out->nb[2]); rargs.u64(fa_gate->out->nb[3]);
                        const char* rname = use_w11_red ? "k_w11_fa_reduce_gate"
                                          : (use_w9b_red ? "k_w9b_fa_reduce_gate" : "k_fa_reduce_gate");
                        if (!launch_args(runtime, rname,
                                         static_cast<uint32_t>(rows_total),
                                         (use_w11_red || use_w9b_red) ? ((dv_fa + 63u) / 64u) : ((dv_fa + 31u) / 32u), 1,
                                         use_w9b_red ? 128 : 256, 1, 1, rargs)) return false;
                        fa_gate->applied = true;
                    } else {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(node->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split);
                        rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                        const char* rname = use_w11_red ? "k_w11_fa_reduce"
                                          : (use_w9b_red ? "k_w9b_fa_reduce" : "k_fa_reduce");
                        if (!launch_args(runtime, rname,
                                         static_cast<uint32_t>(rows_total),
                                         (use_w11_red || use_w9b_red) ? ((dv_fa + 63u) / 64u) : ((dv_fa + 31u) / 32u), 1,
                                         use_w9b_red ? 128 : 256, 1, 1, rargs)) return false;
                    }
                }
                return true;
            }
            fa_tile_fallback:
            if (nav_b >= 1u && nav_b <= 16u) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t warps = 16u;
                const uint32_t row_tiles = (rk2 * n_q + warps - 1u) / warps;
                const uint64_t base_wgs = static_cast<uint64_t>(n_batch) * k_h * row_tiles;
                uint32_t split = 1u;
                uint32_t chunk_cols = n_cols;
                if (base_wgs > 0 && base_wgs < 160u && n_cols > 64u) {
                    uint64_t want = (160u + base_wgs - 1u) / base_wgs;
                    const uint32_t max_split = (n_cols + 63u) / 64u;
                    if (want > max_split) want = max_split;
                    if (want > 128u) want = 128u;
                    if (want > 1u) {
                        split = static_cast<uint32_t>(want);
                        chunk_cols = (n_cols + split - 1u) / split;
                        split = (n_cols + chunk_cols - 1u) / chunk_cols;
                    }
                }
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                void * scratch = nullptr;
                if (split > 1u) {
                    const uint64_t bytes = rows_total * split * (2u + dv_fa) * 4u;
                    scratch = registry->ensure_scratch(static_cast<size_t>(bytes));
                    if (!scratch) return false;
                }
                std::string tname = std::string("k_fa_tile_") + std::to_string(nav_b);
                ArgBuf targs;
                targs.ptr(q->data); targs.ptr(k->data); targs.ptr(v->data);
                targs.ptr(mask ? mask->data : nullptr);
                targs.ptr(sinks ? sinks->data : nullptr);
                targs.ptr(kv_rows ? kv_rows->data : nullptr);
                targs.ptr(bias ? bias->data : nullptr);
                targs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                targs.ptr(node->data); targs.ptr(scratch);
                targs.u32(dk_fa); targs.u32(dv_fa);
                targs.u32(n_q); targs.u32(n_h); targs.u32(n_batch); targs.u32(n_cols);
                targs.u32(k_h); targs.u32(k_b);
                targs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                targs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                targs.u32(mask_type); targs.u32(n_head_log2_of(n_h));
                targs.u32(split); targs.u32(split > 1u ? 1u : 0u);
                targs.u32(row_tiles); targs.u32(chunk_cols);
                targs.f32(op_f32(node, 0)); targs.f32(op_f32(node, 1)); targs.f32(op_f32(node, 2));
                targs.u64(q->nb[1]); targs.u64(q->nb[2]); targs.u64(q->nb[3]);
                targs.u64(k->nb[1]); targs.u64(k->nb[2]); targs.u64(k->nb[3]);
                targs.u64(v->nb[1]); targs.u64(v->nb[2]); targs.u64(v->nb[3]);
                targs.u64(node->nb[1]); targs.u64(node->nb[2]); targs.u64(node->nb[3]);
                targs.u64(mask ? mask->nb[1] : 0u); targs.u64(mask ? mask->nb[2] : 0u); targs.u64(mask ? mask->nb[3] : 0u);
                targs.u64(bias ? bias->nb[1] : 0u); targs.u64(bias ? bias->nb[2] : 0u);
                targs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                targs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                targs.u32(static_cast<uint32_t>(kv_type_id(k->type)));
                targs.u32(static_cast<uint32_t>(kv_type_id(v->type)));
                const uint64_t grid = base_wgs * split;
                if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                if (!launch_args(runtime, tname.c_str(), static_cast<uint32_t>(grid),
                                 1, 1, 512, 1, 1, targs)) return false;
                if (split > 1u) {
                    if (!runtime.barrier()) return false;
                    if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
                    if (fa_gate) {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(fa_gate->gate->data);
                        rargs.ptr(fa_gate->out->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split); rargs.u32(fa_gate->umode);
                        rargs.u64(fa_gate->gate->nb[1]); rargs.u64(fa_gate->gate->nb[2]); rargs.u64(fa_gate->gate->nb[3]);
                        rargs.u64(fa_gate->out->nb[1]); rargs.u64(fa_gate->out->nb[2]); rargs.u64(fa_gate->out->nb[3]);
                        if (!launch_args(runtime, "k_fa_reduce_gate", static_cast<uint32_t>(rows_total), (dv_fa + 31u) / 32u, 1, 256, 1, 1, rargs)) return false;
                        fa_gate->applied = true;
                    } else {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(node->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split);
                        rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                        if (!launch_args(runtime, "k_fa_reduce", static_cast<uint32_t>(rows_total), (dv_fa + 31u) / 32u, 1, 256, 1, 1, rargs)) return false;
                    }
                }
                return true;
            }
            if (fa_fast_available(nq_b, nav_b)) {
                const uint32_t k_h = static_cast<uint32_t>(k->ne[2]);
                const uint32_t k_b = static_cast<uint32_t>(k->ne[3]);
                const uint32_t rk2 = n_h / k_h;
                const uint32_t warps = 8u;
                const uint32_t row_tiles = (rk2 * n_q + warps - 1u) / warps;
                const uint64_t base_wgs = static_cast<uint64_t>(n_batch) * k_h * row_tiles;
                uint32_t split = 1u;
                uint32_t chunk_cols = n_cols;
                if (base_wgs > 0 && base_wgs < 160u && n_cols > 64u) {
                    uint64_t want = (160u + base_wgs - 1u) / base_wgs;
                    const uint32_t max_split = (n_cols + 63u) / 64u;
                    if (want > max_split) want = max_split;
                    if (want > 128u) want = 128u;
                    if (want > 1u) {
                        split = static_cast<uint32_t>(want);
                        chunk_cols = (n_cols + split - 1u) / split;
                        split = (n_cols + chunk_cols - 1u) / chunk_cols;
                    }
                }
                uint32_t tk = 2048u / (nq_b * 32u);
                const uint32_t tk_v = 1280u / (nav_b * 32u);
                if (tk_v < tk) tk = tk_v;
                if (tk > 16u) tk = 16u;
                if (tk < 1u) tk = 1u;
                const uint64_t rows_total = static_cast<uint64_t>(n_batch) * n_h * n_q;
                void * scratch = nullptr;
                if (split > 1u) {
                    const uint64_t bytes = rows_total * split * (2u + dv_fa) * 4u;
                    scratch = registry->ensure_scratch(static_cast<size_t>(bytes));
                    if (!scratch) return false;
                }
                std::string fname = std::string("k_fa_fast_") + std::to_string(nq_b) + "_" +
                                    std::to_string(nav_b);
                ArgBuf fargs;
                fargs.ptr(q->data); fargs.ptr(k->data); fargs.ptr(v->data);
                fargs.ptr(mask ? mask->data : nullptr);
                fargs.ptr(sinks ? sinks->data : nullptr);
                fargs.ptr(kv_rows ? kv_rows->data : nullptr);
                fargs.ptr(bias ? bias->data : nullptr);
                fargs.ptr(bias_idxs ? bias_idxs->data : nullptr);
                fargs.ptr(node->data); fargs.ptr(scratch);
                fargs.u32(dk_fa); fargs.u32(dv_fa);
                fargs.u32(n_q); fargs.u32(n_h); fargs.u32(n_batch); fargs.u32(n_cols);
                fargs.u32(k_h); fargs.u32(k_b);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
                fargs.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
                fargs.u32(mask_type); fargs.u32(n_head_log2_of(n_h));
                fargs.u32(warps); fargs.u32(tk); fargs.u32(split);
                fargs.u32(split > 1u ? 1u : 0u);
                fargs.u32(row_tiles); fargs.u32(chunk_cols);
                fargs.f32(op_f32(node, 0)); fargs.f32(op_f32(node, 1)); fargs.f32(op_f32(node, 2));
                fargs.u64(q->nb[1]); fargs.u64(q->nb[2]); fargs.u64(q->nb[3]);
                fargs.u64(k->nb[1]); fargs.u64(k->nb[2]); fargs.u64(k->nb[3]);
                fargs.u64(v->nb[1]); fargs.u64(v->nb[2]); fargs.u64(v->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.u64(mask ? mask->nb[1] : 0u); fargs.u64(mask ? mask->nb[2] : 0u); fargs.u64(mask ? mask->nb[3] : 0u);
                fargs.u64(bias ? bias->nb[1] : 0u); fargs.u64(bias ? bias->nb[2] : 0u);
                fargs.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
                fargs.u64(kv_rows ? kv_rows->nb[1] : 0u);
                fargs.u32(static_cast<uint32_t>(kv_type_id(k->type)));
                fargs.u32(static_cast<uint32_t>(kv_type_id(v->type)));
                const uint64_t grid = base_wgs * split;
                if (grid == 0 || grid > 0xffffffffULL) return grid == 0;
                if (!launch_args(runtime, fname.c_str(), static_cast<uint32_t>(grid),
                                 1, 1, warps * 32u, 1, 1, fargs)) return false;
                if (split > 1u) {
                    if (!runtime.barrier()) return false;
                    if (rows_total == 0 || rows_total > 0xffffffffULL) return rows_total == 0;
                    if (fa_gate) {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(fa_gate->gate->data);
                        rargs.ptr(fa_gate->out->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split); rargs.u32(fa_gate->umode);
                        rargs.u64(fa_gate->gate->nb[1]); rargs.u64(fa_gate->gate->nb[2]); rargs.u64(fa_gate->gate->nb[3]);
                        rargs.u64(fa_gate->out->nb[1]); rargs.u64(fa_gate->out->nb[2]); rargs.u64(fa_gate->out->nb[3]);
                        if (!launch_args(runtime, "k_fa_reduce_gate", static_cast<uint32_t>(rows_total), (dv_fa + 31u) / 32u, 1, 256, 1, 1, rargs)) return false;
                        fa_gate->applied = true;
                    } else {
                        ArgBuf rargs;
                        rargs.ptr(scratch);
                        rargs.ptr(sinks ? sinks->data : nullptr);
                        rargs.ptr(node->data);
                        rargs.u32(dv_fa); rargs.u32(n_q); rargs.u32(n_h); rargs.u32(n_batch);
                        rargs.u32(split);
                        rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                        if (!launch_args(runtime, "k_fa_reduce", static_cast<uint32_t>(rows_total), (dv_fa + 31u) / 32u, 1, 256, 1, 1, rargs)) return false;
                    }
                }
                return true;
            }
            const bool fast_same_float = (k->type == v->type) &&
                (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16);
            std::string name = fast_same_float
                ? (std::string("k_flash_attn_") + type_suffix(k->type))
                : std::string("k_flash_attn_generic");
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(v->data);
            args.ptr(mask ? mask->data : nullptr);
            args.ptr(sinks ? sinks->data : nullptr);
            args.ptr(kv_rows ? kv_rows->data : nullptr);
            args.ptr(bias ? bias->data : nullptr);
            args.ptr(bias_idxs ? bias_idxs->data : nullptr);
            args.ptr(node->data);
            args.u32(static_cast<uint32_t>(q->ne[0]));
            args.u32(static_cast<uint32_t>(v->ne[0]));
            args.u32(n_q); args.u32(n_h); args.u32(n_batch); args.u32(n_cols);
            args.u32(static_cast<uint32_t>(k->ne[2])); args.u32(static_cast<uint32_t>(k->ne[3]));
            args.u32(mask ? static_cast<uint32_t>(mask->ne[2]) : 1u);
            args.u32(mask ? static_cast<uint32_t>(mask->ne[3]) : 1u);
            args.u32(mask_type);
            args.u32(n_head_log2_of(n_h));
            args.f32(op_f32(node, 0)); args.f32(op_f32(node, 1)); args.f32(op_f32(node, 2));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[1]); args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(v->nb[1]); args.u64(v->nb[2]); args.u64(v->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u64(mask ? mask->nb[1] : 0u); args.u64(mask ? mask->nb[2] : 0u); args.u64(mask ? mask->nb[3] : 0u);
            args.u64(bias ? bias->nb[1] : 0u); args.u64(bias ? bias->nb[2] : 0u);
            args.u64(bias_idxs ? bias_idxs->nb[1] : 0u);
            args.u64(kv_rows ? kv_rows->nb[1] : 0u);
            if (!fast_same_float) {
                args.u32(static_cast<uint32_t>(kv_type_id(k->type)));
                args.u32(static_cast<uint32_t>(kv_type_id(v->type)));
            }
            const uint64_t total_work = static_cast<uint64_t>(n_q) * n_h * n_batch;
            if (total_work == 0) return true;
            return launch_args(runtime, name.c_str(), static_cast<uint32_t>(total_work),
                               1, 1, 32, 1, 1, args);
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const uint32_t rows = ne1 * ne2 * ne3;
            if (node->op == GGML_OP_RMS_NORM && src0->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && node->nb[0] == 4u && (ne0 & 3u) == 0 &&
                aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                ArgBuf fargs;
                fargs.ptr(src0->data); fargs.ptr(node->data);
                fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src0->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.f32(op_f32(node, 0));
                if (ne0 <= 1024u) {
                    return launch_args(runtime, "k_rms_norm_f32_v4_32", grid_for(rows, 8), 1, 1, 256, 1, 1, fargs);
                }
                return launch_args(runtime, "k_rms_norm_f32_v4_256", rows, 1, 1, 256, 1, 1, fargs);
            }
            if (node->op == GGML_OP_RMS_NORM && src0->type == GGML_TYPE_BF16 &&
                src0->nb[0] == 2u && node->nb[0] == 2u && ne0 >= 512u) {
                ArgBuf fargs;
                fargs.ptr(src0->data); fargs.ptr(node->data);
                fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src0->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.f32(op_f32(node, 0));
                return launch_args(runtime, "k_rms_norm_bf16_256", rows, 1, 1, 256, 1, 1, fargs);
            }
            if (node->op == GGML_OP_NORM && src0->nb[0] == 4u && node->nb[0] == 4u && ne0 >= 512u) {
                ArgBuf fargs;
                fargs.ptr(src0->data); fargs.ptr(node->data);
                fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src0->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                fargs.f32(op_f32(node, 0));
                return launch_args(runtime, "k_norm_f32_256", rows, 1, 1, 256, 1, 1, fargs);
            }
            std::string name = node->op == GGML_OP_RMS_NORM
                ? std::string("k_rms_norm_") + type_suffix(src0->type)
                : std::string("k_norm_f32");
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.f32(op_f32(node, 0));
            return launch_args(runtime, name.c_str(), rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            const uint32_t rows = ne1 * ne2 * ne3;
            const uint32_t s_ne0 = static_cast<uint32_t>(src0->ne[0]);
            const bool use256 = (s_ne0 >= 256u);
            const char* name = node->op == GGML_OP_SUM_ROWS
                ? (use256 ? "k_sum_rows_f32_256" : "k_sum_rows_f32")
                : (use256 ? "k_mean_f32_256" : "k_mean_f32");
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(s_ne0);
            args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, name, rows, 1, 1, use256 ? 256u : 32u, 1, 1, args);
        }
        case GGML_OP_ARGMAX: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[0]));
            args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u64(src0->nb[1]);
            args.u64(4u);
            return launch_args(runtime, "k_argmax_f32", static_cast<uint32_t>(src0->ne[1]), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: {
            const uint32_t n = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t out_count = node->op == GGML_OP_ARGSORT ? n : static_cast<uint32_t>(node->ne[0]);
            const uint32_t n_rows = static_cast<uint32_t>(src0->ne[1] * src0->ne[2] * src0->ne[3]);
            uint32_t P = 1;
            while (P < n) P <<= 1;
            const uint32_t asc = node->op == GGML_OP_TOP_K ? 0u :
                                 (op_i32(node, 0) == GGML_SORT_ORDER_ASC ? 1u : 0u);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            if (node->op == GGML_OP_TOP_K && n >= 256u && out_count > 0u && out_count < n) {
                if (kfd_w12_idx_enabled()) {
                    ArgBuf rargs;
                    rargs.ptr(src0->data); rargs.ptr(node->data);
                    rargs.u32(n); rargs.u32(out_count);
                    rargs.u32(static_cast<uint32_t>(src0->ne[1]));
                    rargs.u32(static_cast<uint32_t>(src0->ne[2]));
                    rargs.u64(src0->nb[1]); rargs.u64(src0->nb[2]); rargs.u64(src0->nb[3]);
                    rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                    const char* rk = (n <= 4096u) ? "k_w12_topk_radix_4k_f32" : "k_w12_topk_radix_large_f32";
                    return launch_args_static(runtime, rk, n_rows, 1, 1, 256, 1, 1, rargs);
                }
                ArgBuf rargs;
                rargs.ptr(src0->data); rargs.ptr(node->data);
                rargs.u32(n); rargs.u32(out_count);
                rargs.u64(src0->nb[1]); rargs.u64(node->nb[1]);
                return launch_args(runtime, "k_topk_radix_f32", n_rows, 1, 1, 256, 1, 1, rargs);
            }
            if (kfd_w12_sort_enabled() && n <= 8192u) {
                if (n_rows == 0u || out_count == 0u) return true;
                const uint32_t ne1_s = static_cast<uint32_t>(src0->ne[1]);
                const uint32_t ne2_s = static_cast<uint32_t>(src0->ne[2]);
                if (P <= 128u || (P == 256u && n_rows >= 20u) || (P == 512u && n_rows >= 40u)) {
                    const uint32_t wpr = (n_rows == 1u) ? 1u : 4u;
                    const char* wk = (P <= 32u)  ? "k_w12_bitonic_warp32_f32"
                                   : (P == 64u)  ? "k_w12_bitonic_warp64_f32"
                                   : (P == 128u) ? "k_w12_bitonic_warp128_f32"
                                   : (P == 256u) ? "k_w12_bitonic_warp256_f32"
                                                 : "k_w12_bitonic_warp512_f32";
                    ArgBuf wargs;
                    wargs.ptr(src0->data); wargs.ptr(node->data);
                    wargs.u32(n); wargs.u32(out_count); wargs.u32(asc);
                    wargs.u32(n_rows); wargs.u32(wpr);
                    wargs.u32(ne1_s); wargs.u32(ne2_s);
                    wargs.u64(src0->nb[1]); wargs.u64(src0->nb[2]); wargs.u64(src0->nb[3]);
                    wargs.u64(node->nb[1]); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                    return launch_args_static(runtime, wk,
                                              grid_for(n_rows, wpr), 1, 1, wpr * 32u, 1, 1, wargs);
                }
                if (P <= 1024u) {
                    const char* lk = (P == 256u) ? "k_w12_bitonic_lds256_f32"
                                   : (P == 512u) ? "k_w12_bitonic_lds512_f32"
                                                 : "k_w12_bitonic_lds1024_f32";
                    const uint32_t lbx = (P == 256u) ? 64u : 128u;
                    ArgBuf largs;
                    largs.ptr(src0->data); largs.ptr(node->data);
                    largs.u32(n); largs.u32(out_count); largs.u32(asc);
                    largs.u32(n_rows);
                    largs.u32(ne1_s); largs.u32(ne2_s);
                    largs.u64(src0->nb[1]); largs.u64(src0->nb[2]); largs.u64(src0->nb[3]);
                    largs.u64(node->nb[1]); largs.u64(node->nb[2]); largs.u64(node->nb[3]);
                    return launch_args_static(runtime, lk, n_rows, 1, 1, lbx, 1, 1, largs);
                }
                const char* rk = (n <= 2048u) ? "k_w12_argsort_radix2k_f32"
                               : (n <= 4096u) ? "k_w12_argsort_radix4k_f32"
                                              : "k_w12_argsort_radix8k_f32";
                ArgBuf rargs;
                rargs.ptr(src0->data); rargs.ptr(node->data);
                rargs.u32(n); rargs.u32(out_count); rargs.u32(asc);
                rargs.u32(ne1_s); rargs.u32(ne2_s);
                rargs.u64(src0->nb[1]); rargs.u64(src0->nb[2]); rargs.u64(src0->nb[3]);
                rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                return launch_args_static(runtime, rk, n_rows, 1, 1, 256, 1, 1, rargs);
            }
            if (P <= 32u) {
                args.u32(n); args.u32(P); args.u32(out_count); args.u32(asc); args.u32(n_rows);
                args.u64(src0->nb[1]); args.u64(node->nb[1]);
                return launch_args(runtime, "k_bitonic_warp_small_f32",
                                   grid_for(n_rows, 4u), 1, 1, 128, 1, 1, args);
            }
            if (kfd_w8a_idx_enabled() && P == 64u && n_rows >= 8u) {
                args.u32(n); args.u32(P); args.u32(out_count); args.u32(asc); args.u32(n_rows);
                args.u64(src0->nb[1]); args.u64(node->nb[1]);
                return launch_args(runtime, "k_w8a_argsort_n64_f32",
                                   grid_for(n_rows, 4u), 1, 1, 128, 1, 1, args);
            }
            if (P <= 512u) {
                args.u32(n); args.u32(P); args.u32(out_count); args.u32(asc); args.u32(n_rows);
                args.u64(src0->nb[1]); args.u64(node->nb[1]);
                return launch_args(runtime, "k_bitonic_lds_small_f32",
                                   n_rows, 1, 1, 256, 1, 1, args);
            }
            if (n > 1024u && n <= 8192u) {
                args.u32(n); args.u32(out_count); args.u32(asc);
                args.u64(src0->nb[1]); args.u64(node->nb[1]);
                return launch_args_static(runtime, kfd_w8a_idx_enabled() ? "k_w8a_argsort_radix8k_f32" : "k_argsort_radix8k_f32",
                                          n_rows, 1, 1, 512, 1, 1, args);
            }
            if (P <= 8192u) {
                args.u32(n); args.u32(P); args.u32(out_count); args.u32(asc);
                args.u64(src0->nb[1]); args.u64(node->nb[1]);
                return launch_args_static(runtime, (P <= 4096u) ? "k_bitonic_lds4k_f32" : "k_bitonic_lds8k_f32",
                                          n_rows, 1, 1, P >> 4, 1, 1, args);
            }
            const uint64_t scratch_bytes = static_cast<uint64_t>(n_rows) * P * 4u;
            void * scratch = registry->ensure_scratch(static_cast<size_t>(scratch_bytes));
            if (!scratch) return false;
            {
                ArgBuf iargs;
                iargs.ptr(scratch);
                iargs.u32(n); iargs.u32(P); iargs.u32(n_rows);
                if (!launch_args(runtime, "k_bitonic_init_f32", n_rows, 1, 1, 256, 1, 1, iargs)) return false;
            }
            if (!runtime.barrier()) return false;
            for (uint32_t ksz = 2u; ksz <= P; ksz <<= 1) {
                for (uint32_t j = ksz >> 1; j > 0u; j >>= 1) {
                    ArgBuf sargs;
                    sargs.ptr(src0->data); sargs.ptr(scratch);
                    sargs.u32(P); sargs.u32(ksz); sargs.u32(j); sargs.u32(asc);
                    sargs.u64(src0->nb[1]); sargs.u32(n_rows);
                    if (!launch_args(runtime, "k_bitonic_stage_f32", n_rows, 1, 1, 256, 1, 1, sargs)) return false;
                    if (!runtime.barrier()) return false;
                }
            }
            ArgBuf oargs;
            oargs.ptr(scratch); oargs.ptr(node->data);
            oargs.u32(P); oargs.u32(out_count); oargs.u32(n_rows);
            oargs.u64(node->nb[1]);
            return launch_args(runtime, "k_bitonic_out_f32", n_rows, 1, 1, 256, 1, 1, oargs);
        }
        case GGML_OP_ADD_ID: {
            const ggml_tensor* ids = node->src[2];
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(ids->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(ids->nb[0]); args.u64(ids->nb[1]);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_add_id_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ACC:
        case GGML_OP_SET: {
            const bool is_acc = node->op == GGML_OP_ACC;
            const bool inplace = op_i32(node, 4) != 0;
            if (!inplace) {
                ArgBuf cargs;
                cargs.ptr(src0->data); cargs.ptr(node->data);
                cargs.u32(static_cast<uint32_t>(type_code(src0->type)));
                cargs.u32(static_cast<uint32_t>(type_code(node->type)));
                cargs.u32(ne0); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                cargs.u64(src0->nb[0]); cargs.u64(src0->nb[1]); cargs.u64(src0->nb[2]); cargs.u64(src0->nb[3]);
                cargs.u64(node->nb[0]); cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                if (!launch_args(runtime, "k_copy_generic", grid_for(total, 256), 1, 1, 256, 1, 1, cargs)) return false;
                if (!runtime.barrier()) return false;
            }
            const uint64_t reg_nb1 = static_cast<uint32_t>(op_i32(node, 0));
            const uint64_t reg_nb2 = static_cast<uint32_t>(op_i32(node, 1));
            const uint64_t reg_nb3 = static_cast<uint32_t>(op_i32(node, 2));
            const uint64_t offset = static_cast<uint32_t>(op_i32(node, 3));
            ArgBuf args;
            args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.u32(static_cast<uint32_t>(src1->ne[2])); args.u32(static_cast<uint32_t>(src1->ne[3]));
            args.u64(reg_nb1); args.u64(reg_nb2); args.u64(reg_nb3); args.u64(offset);
            args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            const uint64_t n = static_cast<uint64_t>(ggml_nelements(src1));
            return launch_args(runtime, is_acc ? "k_acc_add" : "k_set_region",
                               grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SUM: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_sum_generic", 1, 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CUMSUM: {
            const uint32_t rows = ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_cumsum_f32", rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_COUNT_EQUAL: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            return launch_args(runtime, "k_count_equal_i32", 1, 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_REPEAT: {
            if (total == 0) return true;
            if (kfd_w12_lay_enabled()) {
                const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
                const uint32_t a_ne0 = static_cast<uint32_t>(src0->ne[0]);
                const uint32_t a_ne1 = static_cast<uint32_t>(src0->ne[1]);
                const uint32_t a_ne2 = static_cast<uint32_t>(src0->ne[2]);
                const uint32_t a_ne3 = static_cast<uint32_t>(src0->ne[3]);
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const bool use_nt_dst = (total * es) >= (24ULL << 20);
                const bool d_al16 = aligned16(node->data) && ((node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0u;
                const bool s_al16 = aligned16(src0->data) && ((src0->nb[1] | src0->nb[2] | src0->nb[3]) & 15u) == 0u;
                const bool s_ales = ((reinterpret_cast<uintptr_t>(src0->data) | src0->nb[1] | src0->nb[2] | src0->nb[3]) & (es - 1u)) == 0u;
                const bool can_v4 = (es == 4u && src0->nb[0] == 4u && node->nb[0] == 4u && (ne0 & 3u) == 0u &&
                                     d_al16 && ((a_ne0 == 1u && s_ales) || ((a_ne0 & 3u) == 0u && s_al16)));
                const bool can_v8 = (es == 2u && src0->nb[0] == 2u && node->nb[0] == 2u && (ne0 & 7u) == 0u &&
                                     d_al16 && ((a_ne0 == 1u && s_ales) || ((a_ne0 & 7u) == 0u && s_al16)));
                if (can_v4 || can_v8) {
                    const uint32_t sh_v = can_v4 ? 2u : 3u;
                    const uint32_t nv = ne0 >> sh_v;
                    const uint32_t av = (a_ne0 == 1u) ? 1u : (a_ne0 >> sh_v);
                    const uint64_t total_v = static_cast<uint64_t>(nv) * rows;
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2);
                    const KfdFastDiv32 fd_a0  = kfd_make_fast_div32(av);
                    const KfdFastDiv32 fd_a1  = kfd_make_fast_div32(a_ne1);
                    const KfdFastDiv32 fd_a2  = kfd_make_fast_div32(a_ne2);
                    const KfdFastDiv32 fd_a3  = kfd_make_fast_div32(a_ne3);
                    if (nv >= 64u && rows <= 0xffffffffULL) {
                        const char* kn = can_v4
                            ? (use_nt_dst ? "k_w12_repeat_contig0_u32_v4_nt" : "k_w12_repeat_contig0_u32_v4")
                            : (use_nt_dst ? "k_w12_repeat_contig0_u16_v8_nt" : "k_w12_repeat_contig0_u16_v8");
                        ArgBuf rargs;
                        rargs.ptr(src0->data); rargs.ptr(node->data);
                        rargs.u32(ne0); rargs.u32(ne1); rargs.u32(ne2); rargs.u32(ne3);
                        rargs.u32(a_ne0); rargs.u32(a_ne1); rargs.u32(a_ne2); rargs.u32(a_ne3);
                        rargs.u64(src0->nb[1]); rargs.u64(src0->nb[2]); rargs.u64(src0->nb[3]);
                        rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                        rargs.u32(fd_ne1.mul); rargs.u32(fd_ne1.sh); rargs.u32(fd_ne2.mul); rargs.u32(fd_ne2.sh);
                        rargs.u32(fd_a0.mul);  rargs.u32(fd_a0.sh);  rargs.u32(fd_a1.mul);  rargs.u32(fd_a1.sh);
                        rargs.u32(fd_a2.mul);  rargs.u32(fd_a2.sh);  rargs.u32(fd_a3.mul);  rargs.u32(fd_a3.sh);
                        return launch_args(runtime, kn, grid_for(nv, 1024u), static_cast<uint32_t>(rows), 1, 256, 1, 1, rargs);
                    }
                    if (total_v <= 0xffffffffULL) {
                        const KfdFastDiv32 fd_nv = kfd_make_fast_div32(nv);
                        const char* kn = can_v4
                            ? (use_nt_dst ? "k_w12_repeat_contig0_u32_v4_1d_nt" : "k_w12_repeat_contig0_u32_v4_1d")
                            : (use_nt_dst ? "k_w12_repeat_contig0_u16_v8_1d_nt" : "k_w12_repeat_contig0_u16_v8_1d");
                        ArgBuf rargs;
                        rargs.ptr(src0->data); rargs.ptr(node->data);
                        rargs.u32(ne0); rargs.u32(ne1); rargs.u32(ne2); rargs.u32(ne3);
                        rargs.u32(a_ne0); rargs.u32(a_ne1); rargs.u32(a_ne2); rargs.u32(a_ne3);
                        rargs.u64(src0->nb[1]); rargs.u64(src0->nb[2]); rargs.u64(src0->nb[3]);
                        rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                        rargs.u32(fd_nv.mul);  rargs.u32(fd_nv.sh);
                        rargs.u32(fd_ne1.mul); rargs.u32(fd_ne1.sh); rargs.u32(fd_ne2.mul); rargs.u32(fd_ne2.sh);
                        rargs.u32(fd_a0.mul);  rargs.u32(fd_a0.sh);  rargs.u32(fd_a1.mul);  rargs.u32(fd_a1.sh);
                        rargs.u32(fd_a2.mul);  rargs.u32(fd_a2.sh);  rargs.u32(fd_a3.mul);  rargs.u32(fd_a3.sh);
                        rargs.u32(static_cast<uint32_t>(total_v));
                        rargs.u32(ggml_is_contiguous(node) ? 1u : 0u);
                        return launch_args(runtime, kn, grid_for(total_v, 1024u), 1, 1, 256, 1, 1, rargs);
                    }
                }
                if ((es == 4u || es == 2u) && total <= 0xffffffffULL &&
                    ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(node->data) |
                      src0->nb[0] | src0->nb[1] | src0->nb[2] | src0->nb[3] |
                      node->nb[0] | node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0u) {
                    const KfdFastDiv32 fd_ne0 = kfd_make_fast_div32(ne0);
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2);
                    const KfdFastDiv32 fd_a0  = kfd_make_fast_div32(a_ne0);
                    const KfdFastDiv32 fd_a1  = kfd_make_fast_div32(a_ne1);
                    const KfdFastDiv32 fd_a2  = kfd_make_fast_div32(a_ne2);
                    const KfdFastDiv32 fd_a3  = kfd_make_fast_div32(a_ne3);
                    ArgBuf rargs;
                    rargs.ptr(src0->data); rargs.ptr(node->data);
                    rargs.u32(ne0); rargs.u32(ne1); rargs.u32(ne2); rargs.u32(ne3);
                    rargs.u32(a_ne0); rargs.u32(a_ne1); rargs.u32(a_ne2); rargs.u32(a_ne3);
                    rargs.u64(src0->nb[0]); rargs.u64(src0->nb[1]); rargs.u64(src0->nb[2]); rargs.u64(src0->nb[3]);
                    rargs.u64(node->nb[0]); rargs.u64(node->nb[1]); rargs.u64(node->nb[2]); rargs.u64(node->nb[3]);
                    rargs.u32(fd_ne0.mul); rargs.u32(fd_ne0.sh); rargs.u32(fd_ne1.mul); rargs.u32(fd_ne1.sh); rargs.u32(fd_ne2.mul); rargs.u32(fd_ne2.sh);
                    rargs.u32(fd_a0.mul);  rargs.u32(fd_a0.sh);  rargs.u32(fd_a1.mul);  rargs.u32(fd_a1.sh);
                    rargs.u32(fd_a2.mul);  rargs.u32(fd_a2.sh);  rargs.u32(fd_a3.mul);  rargs.u32(fd_a3.sh);
                    rargs.u32(static_cast<uint32_t>(total));
                    return launch_args(runtime, es == 4u ? "k_w12_repeat_fast_u32" : "k_w12_repeat_fast_u16",
                                       grid_for(total, 1024u), 1, 1, 256, 1, 1, rargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_repeat_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_REPEAT_BACK: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0] / node->ne[0]));
            args.u32(static_cast<uint32_t>(src0->ne[1] / node->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2] / node->ne[2]));
            args.u32(static_cast<uint32_t>(src0->ne[3] / node->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_repeat_back_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, node->op == GGML_OP_SILU_BACK ? "k_silu_back" : "k_sigmoid_back",
                               grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_RMS_NORM_BACK: {
            const uint32_t rows = ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.f32(op_f32(node, 0));
            return launch_args(runtime, "k_rms_norm_back_f32", rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_GROUP_NORM: {
            const uint32_t n_groups = static_cast<uint32_t>(op_i32(node, 0));
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(n_groups); args.f32(op_f32(node, 1));
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_group_norm_f32", n_groups * ne3, 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_L2_NORM: {
            const uint32_t rows = ne1 * ne2 * ne3;
            if (src0->nb[0] == 4u && node->nb[0] == 4u && ne0 >= 256u && (ne0 & 3u) == 0 &&
                aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | src0->nb[3] | node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0) {
                ArgBuf fargs;
                fargs.ptr(src0->data); fargs.ptr(node->data);
                fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                fargs.f32(op_f32(node, 0));
                fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src0->nb[3]);
                fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                return launch_args(runtime, "k_l2_norm_f32_v4_256", rows, 1, 1, 256, 1, 1, fargs);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.f32(op_f32(node, 0));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_l2_norm_f32", rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_OUT_PROD: {
            const uint32_t m = static_cast<uint32_t>(ne0);
            const uint32_t n = static_cast<uint32_t>(node->ne[1]);
            const uint32_t k = static_cast<uint32_t>(src0->ne[1]);
            const uint64_t ototal = static_cast<uint64_t>(m) * n * ne2 * ne3;
            std::string name = std::string("k_out_prod_") + type_suffix(src0->type);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(m); args.u32(n); args.u32(k); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(ne2 / src0->ne[2]));
            args.u32(static_cast<uint32_t>(ne3 / src0->ne[3]));
            args.u32(static_cast<uint32_t>(type_code(src1->type)));
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, name.c_str(), grid_for(ototal, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_GET_ROWS_BACK: {
            const uint32_t nr_total = static_cast<uint32_t>(src1->ne[0] * src1->ne[1]);
            const uint32_t nc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nm = static_cast<uint32_t>(node->ne[1]);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(nc); args.u32(nm); args.u32(nr_total);
            args.u64(src0->nb[1]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]);
            args.u32(static_cast<uint32_t>(src1->ne[0]));
            return launch_args(runtime, "k_get_rows_back_f32", grid_for(static_cast<uint64_t>(nc) * nm, 256),
                               1, 1, 256, 1, 1, args);
        }
        case GGML_OP_DIAG: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_diag_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SOFT_MAX_BACK: {
            const uint32_t rows = ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.f32(op_f32(node, 0));
            return launch_args(runtime, "k_softmax_back_f32", rows, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_PAD: {
            if (total == 0) return true;
            const int32_t lp0 = op_i32(node, 0), rp0 = op_i32(node, 1);
            const int32_t lp1 = op_i32(node, 2), rp1 = op_i32(node, 3);
            const int32_t lp2 = op_i32(node, 4), rp2 = op_i32(node, 5);
            const int32_t lp3 = op_i32(node, 6), rp3 = op_i32(node, 7);
            const uint32_t circular = static_cast<uint32_t>(op_i32(node, 8));
            (void) rp0; (void) rp1; (void) rp2; (void) rp3;
            if (kfd_w12_lay_enabled() && circular == 0u && src0->nb[0] == 4u && ggml_is_contiguous(node)) {
                const uint32_t s_ne0 = static_cast<uint32_t>(src0->ne[0]);
                const uint32_t s_ne1 = static_cast<uint32_t>(src0->ne[1]);
                const uint32_t s_ne2 = static_cast<uint32_t>(src0->ne[2]);
                const uint32_t s_ne3 = static_cast<uint32_t>(src0->ne[3]);
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2);
                const bool vec4_ok = (lp0 >= 0) && ((lp0 & 3) == 0) && ((s_ne0 & 3u) == 0u) && ((ne0 & 3u) == 0u) &&
                    aligned16(src0->data) && aligned16(node->data) &&
                    ((src0->nb[1] | src0->nb[2] | src0->nb[3]) & 15u) == 0u;
                const bool use_nt = (total * 4ULL) >= (24ULL << 20);
                if (vec4_ok && (ne0 >> 2) >= 64u && rows <= 0xffffffffULL) {
                    ArgBuf pargs;
                    pargs.ptr(src0->data); pargs.ptr(node->data);
                    pargs.u32(ne0); pargs.u32(ne1); pargs.u32(ne2); pargs.u32(ne3);
                    pargs.u32(s_ne0); pargs.u32(s_ne1); pargs.u32(s_ne2); pargs.u32(s_ne3);
                    pargs.i32(lp0); pargs.i32(lp1); pargs.i32(lp2); pargs.i32(lp3);
                    pargs.u64(src0->nb[1]); pargs.u64(src0->nb[2]); pargs.u64(src0->nb[3]);
                    pargs.u32(fd_ne1.mul); pargs.u32(fd_ne1.sh); pargs.u32(fd_ne2.mul); pargs.u32(fd_ne2.sh);
                    return launch_args(runtime, use_nt ? "k_w12_pad_contig0_f32_v4_nt" : "k_w12_pad_contig0_f32_v4",
                                       grid_for(ne0 >> 2, 1024u), static_cast<uint32_t>(rows), 1, 256, 1, 1, pargs);
                }
                if (vec4_ok && (total >> 2) <= 0xffffffffULL) {
                    const uint32_t n4 = ne0 >> 2;
                    const uint32_t total4 = static_cast<uint32_t>(total >> 2);
                    const KfdFastDiv32 fd_n0 = kfd_make_fast_div32(n4);
                    ArgBuf pargs;
                    pargs.ptr(src0->data); pargs.ptr(node->data);
                    pargs.u32(ne0); pargs.u32(ne1); pargs.u32(ne2); pargs.u32(ne3);
                    pargs.u32(s_ne0); pargs.u32(s_ne1); pargs.u32(s_ne2); pargs.u32(s_ne3);
                    pargs.i32(lp0); pargs.i32(lp1); pargs.i32(lp2); pargs.i32(lp3);
                    pargs.u64(src0->nb[1]); pargs.u64(src0->nb[2]); pargs.u64(src0->nb[3]);
                    pargs.u32(fd_n0.mul); pargs.u32(fd_n0.sh);
                    pargs.u32(fd_ne1.mul); pargs.u32(fd_ne1.sh); pargs.u32(fd_ne2.mul); pargs.u32(fd_ne2.sh);
                    pargs.u32(total4);
                    return launch_args(runtime, use_nt ? "k_w12_pad_contig0_f32_v4_1d_nt" : "k_w12_pad_contig0_f32_v4_1d",
                                       grid_for(total4, 1024u), 1, 1, 256, 1, 1, pargs);
                }
                if (total <= 0xffffffffULL) {
                    const KfdFastDiv32 fd_n0 = kfd_make_fast_div32(ne0);
                    ArgBuf pargs;
                    pargs.ptr(src0->data); pargs.ptr(node->data);
                    pargs.u32(ne0); pargs.u32(ne1); pargs.u32(ne2); pargs.u32(ne3);
                    pargs.u32(s_ne0); pargs.u32(s_ne1); pargs.u32(s_ne2); pargs.u32(s_ne3);
                    pargs.i32(lp0); pargs.i32(lp1); pargs.i32(lp2); pargs.i32(lp3);
                    pargs.u64(src0->nb[1]); pargs.u64(src0->nb[2]); pargs.u64(src0->nb[3]);
                    pargs.u32(fd_n0.mul); pargs.u32(fd_n0.sh);
                    pargs.u32(fd_ne1.mul); pargs.u32(fd_ne1.sh); pargs.u32(fd_ne2.mul); pargs.u32(fd_ne2.sh);
                    pargs.u32(static_cast<uint32_t>(total));
                    return launch_args(runtime, "k_w12_pad_contig0_f32",
                                       grid_for(total, 1024u), 1, 1, 256, 1, 1, pargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.i32(lp0); args.i32(lp1); args.i32(lp2); args.i32(lp3);
            args.u32(circular);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_pad_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_PAD_REFLECT_1D: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0]));
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u32(static_cast<uint32_t>(op_i32(node, 1)));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_pad_reflect_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ROLL: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1));
            args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_roll_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ARANGE: {
            ArgBuf args;
            args.ptr(node->data); args.f32(op_f32(node, 0)); args.f32(op_f32(node, 2));
            args.u32(static_cast<uint32_t>(total));
            return launch_args(runtime, "k_arange_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_TIMESTEP_EMBEDDING: {
            const uint32_t dim = static_cast<uint32_t>(op_i32(node, 0));
            const uint32_t max_period = static_cast<uint32_t>(op_i32(node, 1));
            const uint64_t ts_total = static_cast<uint64_t>(src0->ne[0]) * dim;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(dim); args.u32(max_period);
            return launch_args(runtime, "k_timestep_embedding_f32", grid_for(ts_total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_TRI: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_tri_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SOLVE_TRI: {
            const uint32_t n = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t k = static_cast<uint32_t>(src1->ne[0]);
            const uint64_t stotal = static_cast<uint64_t>(k) * src0->ne[2] * src0->ne[3];
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(n); args.u32(k);
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_solve_tri_f32", grid_for(stotal, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_WIN_PART: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[1])); args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(op_i32(node, 0))); args.u32(static_cast<uint32_t>(op_i32(node, 1)));
            args.u32(static_cast<uint32_t>(op_i32(node, 2)));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_win_part_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_WIN_UNPART: {
            const uint64_t utotal = static_cast<uint64_t>(ne0) * ne1 * ne2;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2);
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_win_unpart_f32", grid_for(utotal, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_GET_REL_POS: {
            const uint64_t rtotal = static_cast<uint64_t>(src0->ne[0]) * ne1 * ne2;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(ne1); args.u32(ne2);
            return launch_args(runtime, "k_get_rel_pos_f16", grid_for(rtotal, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_ADD_REL_POS: {
            const ggml_tensor* pw = src1;
            const ggml_tensor* ph = node->src[2];
            const uint32_t ne10 = static_cast<uint32_t>(pw->ne[0]);
            const uint32_t nblocks = static_cast<uint32_t>(pw->ne[1] * pw->ne[2] * pw->ne[3]);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(pw->data); args.ptr(ph->data); args.ptr(node->data);
            args.u32(ne10); args.u32(nblocks);
            return launch_args(runtime, "k_add_rel_pos_f32",
                               grid_for(static_cast<uint64_t>(nblocks) * ne10 * ne10, 256),
                               1, 1, 256, 1, 1, args);
        }
        case GGML_OP_UPSCALE: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_upscale_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SLEEP: {
            return true;
        }
        case GGML_OP_CONV_TRANSPOSE_1D: {
            const uint32_t L = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t K = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t cout = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t lout = static_cast<uint32_t>(ne0);
            const int32_t s0 = op_i32(node, 0);
            if (s0 > 0 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                cin >= 16u && cout >= 16u && lout > 0u) {
                static const bool no_wmma_ct = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
                const uint32_t s0u = static_cast<uint32_t>(s0);
                const uint32_t t_max = (lout + s0u - 1u) / s0u;
                const uint32_t P = (K + s0u - 1u) / s0u;
                const uint32_t N_g = cout * s0u;
                const uint32_t K_g = cin * P;
                if (!no_wmma_ct && N_g >= 64u && t_max >= 32u && K_g >= 32u) {
                    const uint32_t k_pad = (K_g + 63u) & ~63u;
                    const uint32_t k_stride = k_pad + 64u;
                    const uint64_t a_bytes = (static_cast<uint64_t>(N_g) * k_stride * 2u + 255ULL) & ~255ULL;
                    const uint64_t b_bytes = (static_cast<uint64_t>(t_max) * k_stride * 2u + 255ULL) & ~255ULL;
                    const uint64_t c_bytes = (static_cast<uint64_t>(N_g) * t_max * 4u + 255ULL) & ~255ULL;
                    if (a_bytes + b_bytes + c_bytes <= (256ULL << 20)) {
                        void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes + c_bytes));
                        if (buf) {
                            uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                            uint8_t* b_f16 = a_f16 + a_bytes;
                            uint8_t* c_tmp = b_f16 + b_bytes;
                            ArgBuf pa;
                            pa.ptr(src0->data); pa.ptr(a_f16);
                            pa.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                            pa.u32(K); pa.u32(cout); pa.u32(cin); pa.u32(s0u); pa.u32(P); pa.u32(k_stride);
                            pa.u64(src0->nb[0]); pa.u64(src0->nb[1]); pa.u64(src0->nb[2]);
                            if (!launch_args(runtime, "k_ct1d_pack_a_f16", grid_for(k_stride, 256), N_g, 1, 256, 1, 1, pa)) return false;
                            ArgBuf pb;
                            pb.ptr(src1->data); pb.ptr(b_f16);
                            pb.u32(L); pb.u32(cin); pb.u32(P); pb.u32(t_max); pb.u32(k_stride);
                            pb.u64(src1->nb[0]); pb.u64(src1->nb[1]);
                            if (!launch_args(runtime, "k_ct1d_pack_b_f16", grid_for(k_stride, 256), t_max, 1, 256, 1, 1, pb)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use128 = (t_max >= 96u && N_g >= 128u &&
                                                 static_cast<uint64_t>((t_max + 127u) / 128u) * ((N_g + 127u) / 128u) >= 40u);
                            const char* cfg = use128 ? "128" : "64";
                            const uint32_t bx = use128 ? 256u : 128u;
                            const uint32_t nt = use128 ? ((t_max + 127u) / 128u) : ((t_max + 63u) / 64u);
                            const uint32_t mt = use128 ? ((N_g + 127u) / 128u) : ((N_g + 63u) / 64u);
                            char wname[32];
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_f16", cfg);
                            ArgBuf wa;
                            wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(c_tmp);
                            wa.u32(N_g); wa.u32(t_max); wa.u32(K_g);
                            wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                            wa.u64(static_cast<uint64_t>(k_stride) * 2u); wa.u64(0u); wa.u64(0u);
                            wa.u64(static_cast<uint64_t>(k_stride) * 2u); wa.u64(0u); wa.u64(0u);
                            wa.u64(4u); wa.u64(static_cast<uint64_t>(N_g) * 4u); wa.u64(0u); wa.u64(0u);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                            if (!runtime.barrier()) return false;
                            ArgBuf ua;
                            ua.ptr(c_tmp); ua.ptr(node->data);
                            ua.u32(cout); ua.u32(s0u); ua.u32(lout); ua.u64(node->nb[1]);
                            return launch_args(runtime, "k_ct1d_unpack_f32", grid_for(lout, 256), cout, 1, 256, 1, 1, ua);
                        }
                    }
                }
                ArgBuf targs;
                targs.ptr(src0->data); targs.ptr(src1->data); targs.ptr(node->data);
                targs.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                targs.u32(L); targs.u32(K); targs.u32(cin); targs.u32(cout); targs.u32(lout); targs.u32(s0u);
                targs.u64(src0->nb[0]); targs.u64(src0->nb[1]); targs.u64(src0->nb[2]);
                targs.u64(src1->nb[0]); targs.u64(src1->nb[1]); targs.u64(node->nb[1]);
                return launch_args(runtime, "k_conv_transpose_1d_tiled",
                                   grid_for(t_max, 32), grid_for(cout, 32), s0u, 256, 1, 1, targs);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(L); args.u32(K); args.u32(cin); args.u32(cout); args.u32(lout);
            args.i32(op_i32(node, 0));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(node->nb[1]);
            args.u32(4u);
            return launch_args(runtime, "k_conv_transpose_1d",
                               grid_for(static_cast<uint64_t>(lout) * cout, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CONV_TRANSPOSE_2D: {
            static const bool no_wmma_ct2 = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const uint32_t ow = ne0, oh = ne1;
            const uint32_t cout = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t nbatch = ne3;
            const uint32_t sw = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t sh = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[3]);
            const uint32_t kw = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t kh = static_cast<uint32_t>(src0->ne[1]);
            const int32_t stride_i = op_i32(node, 0);
            const uint32_t M_ct = ow * oh;
            const uint32_t K_ct = cin * kh * kw;
            if (!no_wmma_ct2 && stride_i == 1 && kw <= 3u && kh <= 3u &&
                cin >= 16u && ow * oh >= 64u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                node->type == GGML_TYPE_F32 && node->nb[0] == 4u) {
                const uint32_t ic_pad = (cin + 31u) & ~31u;
                const uint64_t w_bytes = static_cast<uint64_t>(kh) * kw * cout * ic_pad * 2u;
                if (w_bytes <= (64ULL << 20)) {
                    void* w_pk = registry->ensure_scratch(static_cast<size_t>(w_bytes));
                    if (w_pk) {
                        ArgBuf pa;
                        pa.ptr(src0->data); pa.ptr(w_pk);
                        pa.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.u32(kw); pa.u32(kh); pa.u32(cout); pa.u32(cin); pa.u32(ic_pad);
                        pa.u64(src0->nb[0]); pa.u64(src0->nb[1]); pa.u64(src0->nb[2]); pa.u64(src0->nb[3]);
                        if (!launch_args(runtime, "k_ct2d_pack_w_f16", grid_for(ic_pad, 32), cout, kh * kw, 32, 1, 1, pa)) return false;
                        if (!runtime.barrier()) return false;
                        const uint32_t n_oc_t = (cout + 15u) / 16u;
                        const bool use_w8b_ct2d = kfd_w8b_rnn_enabled() && ow >= 64u && (n_oc_t * ((ow + 63u) / 64u) * ((oh + 7u) / 8u) * nbatch >= 40u);
                        const uint32_t n_ow_t = use_w8b_ct2d ? ((ow + 63u) / 64u) : ((ow + 31u) / 32u);
                        const uint32_t n_oh_t = (oh + 7u) / 8u;
                        ArgBuf wa;
                        wa.ptr(w_pk); wa.ptr(src1->data); wa.ptr(node->data);
                        wa.u32(kw); wa.u32(kh); wa.u32(cin); wa.u32(cout); wa.u32(ic_pad);
                        wa.u32(sw); wa.u32(sh); wa.u32(ow); wa.u32(oh);
                        wa.u32(n_oc_t); wa.u32(n_ow_t);
                        wa.u64(src1->nb[1]); wa.u64(src1->nb[2]); wa.u64(src1->nb[3]);
                        wa.u64(node->nb[1]); wa.u64(node->nb[2]); wa.u64(node->nb[3]);
                        return launch_args(runtime, use_w8b_ct2d ? "k_w8b_ct2d_wmma_16x512_f16" : "k_ct2d_wmma_16x256_f16",
                                           n_oc_t * n_ow_t * n_oh_t, 1, nbatch, 256, 1, 1, wa);
                    }
                }
            }
            if (!no_wmma_ct2 && stride_i > 1 && kw == static_cast<uint32_t>(stride_i) && kh == static_cast<uint32_t>(stride_i) &&
                ow == sw * kw && oh == sh * kh &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                const uint32_t s_u = kw;
                const uint32_t n_dir = cout * s_u * s_u;
                const uint32_t m_dir = sw * sh;
                const uint32_t k_pad = (cin + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(n_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t b_bytes = (static_cast<uint64_t>(m_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t t_bytes = (static_cast<uint64_t>(m_dir) * n_dir * 4u + 255ULL) & ~255ULL;
                if (a_bytes + b_bytes + t_bytes <= (128ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes + t_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        uint8_t* tmp_c = b_f16 + b_bytes;
                        ArgBuf pa;
                        pa.ptr(src0->data); pa.ptr(a_f16);
                        pa.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.u32(s_u); pa.u32(cout); pa.u32(cin); pa.u32(k_stride);
                        pa.u64(src0->nb[0]); pa.u64(src0->nb[1]); pa.u64(src0->nb[2]); pa.u64(src0->nb[3]);
                        if (!launch_args(runtime, "k_ct2d_direct_pack_a_f16", grid_for(k_stride, 256), n_dir, 1, 256, 1, 1, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            if (nb > 0u && !runtime.barrier()) return false;
                            ArgBuf pb;
                            pb.ptr(src1->data); pb.ptr(b_f16);
                            pb.u32(sw); pb.u32(sh); pb.u32(cin); pb.u32(k_stride); pb.u32(nb);
                            pb.u64(src1->nb[0]); pb.u64(src1->nb[1]); pb.u64(src1->nb[2]); pb.u64(src1->nb[3]);
                            if (!launch_args(runtime, "k_ct2d_direct_pack_b_f16",
                                             grid_for(static_cast<uint64_t>(m_dir) * k_stride, 256), 1, 1, 256, 1, 1, pb)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (m_dir >= 256u && n_dir >= 128u && cin >= 128u);
                            const bool use128 = !use256 && (m_dir >= 128u && n_dir >= 128u);
                            const char* cfg = use256 ? "128x256" : (use128 ? "128" : "64");
                            const uint32_t bx = (use256 || use128) ? 256u : 128u;
                            const uint32_t nt = use256 ? ((m_dir + 255u) / 256u) : (use128 ? ((m_dir + 127u) / 128u) : ((m_dir + 63u) / 64u));
                            const uint32_t mt = (use256 || use128) ? ((n_dir + 127u) / 128u) : ((n_dir + 63u) / 64u);
                            char wname[32];
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_f16", cfg);
                            ArgBuf wa;
                            wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(tmp_c);
                            wa.u32(n_dir); wa.u32(m_dir); wa.u32(cin);
                            wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                            wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                            wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                            wa.u64(4u); wa.u64(static_cast<uint64_t>(n_dir) * 4u); wa.u64(0u); wa.u64(0u);
                            if (use256) wa.ptr(nullptr);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                            if (!runtime.barrier()) return false;
                            uint8_t* dst_nb = static_cast<uint8_t*>(node->data) + static_cast<uint64_t>(nb) * node->nb[3];
                            ArgBuf sa;
                            sa.ptr(tmp_c); sa.ptr(dst_nb);
                            sa.u32(sw); sa.u32(sh); sa.u32(s_u); sa.u32(cout);
                            if (!launch_args(runtime, "k_ct2d_direct_scatter_f32",
                                             grid_for(static_cast<uint64_t>(ow) * oh * cout, 256), 1, 1, 256, 1, 1, sa)) return false;
                        }
                        return true;
                    }
                }
            }
            if (!no_wmma_ct2 && stride_i >= 1 && cin >= 32u && sw * sh >= 64u && cout * kw * kh >= 32u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                const uint32_t s_u = static_cast<uint32_t>(stride_i);
                const uint32_t n_dir = cout * kh * kw;
                const uint32_t k_pad = (cin + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(n_dir) * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t bytes_per_iy = static_cast<uint64_t>(sw) * (d_nb1 + static_cast<uint64_t>(n_dir) * 4u);
                uint32_t iy_budget = bytes_per_iy > 0 ? static_cast<uint32_t>((14ULL << 20) / bytes_per_iy) : 1u;
                const uint32_t halo_iy = (kh + s_u - 1u) / s_u;
                uint32_t oy_chunk = (iy_budget > halo_iy + 2u) ? (iy_budget - halo_iy) * s_u : s_u * 4u;
                if (oy_chunk > oh) oy_chunk = oh;
                const uint32_t max_iy_cnt = std::min(sh, (oy_chunk + kh + s_u - 1u) / s_u + 1u);
                const uint64_t b_bytes = (static_cast<uint64_t>(max_iy_cnt) * sw * d_nb1 + 255ULL) & ~255ULL;
                const uint64_t t_bytes = (static_cast<uint64_t>(max_iy_cnt) * sw * n_dir * 4u + 255ULL) & ~255ULL;
                if (a_bytes + b_bytes + t_bytes <= (64ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes + t_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        uint8_t* tmp_c = b_f16 + b_bytes;
                        ArgBuf pa;
                        pa.ptr(src0->data); pa.ptr(a_f16);
                        pa.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.u32(kw); pa.u32(kh); pa.u32(cout); pa.u32(cin); pa.u32(k_stride);
                        pa.u64(src0->nb[0]); pa.u64(src0->nb[1]); pa.u64(src0->nb[2]); pa.u64(src0->nb[3]);
                        if (!launch_args(runtime, "k_ct2d_in_pack_a_f16", grid_for(k_stride, 256), n_dir, 1, 256, 1, 1, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            uint8_t* dst_nb = static_cast<uint8_t*>(node->data) + static_cast<uint64_t>(nb) * node->nb[3];
                            for (uint32_t oy0 = 0u; oy0 < oh; oy0 += oy_chunk) {
                                const uint32_t oy_c = std::min(oy_chunk, oh - oy0);
                                const uint32_t oy_end = oy0 + oy_c - 1u;
                                const uint32_t iy_min = (oy0 >= kh - 1u) ? ((oy0 - (kh - 1u)) / s_u) : 0u;
                                const uint32_t iy_max = std::min(sh - 1u, oy_end / s_u);
                                if (iy_min > iy_max) continue;
                                const uint32_t iy_c = iy_max - iy_min + 1u;
                                const uint32_t m_dir = iy_c * sw;
                                if (!runtime.barrier()) return false;
                                ArgBuf pb;
                                pb.ptr(src1->data); pb.ptr(b_f16);
                                pb.u32(sw); pb.u32(sh); pb.u32(cin); pb.u32(k_stride);
                                pb.u32(iy_min); pb.u32(iy_c); pb.u32(nb);
                                pb.u64(src1->nb[0]); pb.u64(src1->nb[1]); pb.u64(src1->nb[2]); pb.u64(src1->nb[3]);
                                if (!launch_args(runtime, "k_ct2d_in_pack_b_f16",
                                                 grid_for(k_stride, 64), grid_for(sw, 32), iy_c, 256, 1, 1, pb)) return false;
                                if (!runtime.barrier()) return false;
                                const bool use256 = (m_dir >= 256u && n_dir >= 128u && cin >= 128u &&
                                                     static_cast<uint64_t>((m_dir + 255u) / 256u) * ((n_dir + 127u) / 128u) >= 16u);
                                const bool use128 = !use256 && (m_dir >= 128u && n_dir >= 128u);
                                const char* cfg = use256 ? "128x256" : (use128 ? "128" : "64");
                                const uint32_t bx = (use256 || use128) ? 256u : 128u;
                                const uint32_t nt = use256 ? ((m_dir + 255u) / 256u) : (use128 ? ((m_dir + 127u) / 128u) : ((m_dir + 63u) / 64u));
                                const uint32_t mt = (use256 || use128) ? ((n_dir + 127u) / 128u) : ((n_dir + 63u) / 64u);
                                char wname[32];
                                std::snprintf(wname, sizeof(wname), "k_wmma_%s_f16", cfg);
                                ArgBuf wa;
                                wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(tmp_c);
                                wa.u32(n_dir); wa.u32(m_dir); wa.u32(cin);
                                wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(static_cast<uint64_t>(m_dir) * 4u); wa.u64(4u); wa.u64(0u); wa.u64(0u);
                                if (use256) wa.ptr(nullptr);
                                if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                                if (!runtime.barrier()) return false;
                                ArgBuf ga;
                                ga.ptr(tmp_c); ga.ptr(dst_nb);
                                ga.u32(sw); ga.u32(sh); ga.u32(ow); ga.u32(oh);
                                ga.u32(kw); ga.u32(kh); ga.u32(cout); ga.u32(s_u);
                                ga.u32(oy0); ga.u32(oy_c); ga.u32(iy_min); ga.u32(iy_c);
                                if (!launch_args(runtime, "k_ct2d_in_gather_f32",
                                                 grid_for(ow, 256), oy_c, cout, 256, 1, 1, ga)) return false;
                            }
                        }
                        return true;
                    }
                }
            }
            if (!no_wmma_ct2 && stride_i > 0 && M_ct >= 64u && cout >= 8u && K_ct >= 32u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node)) {
                const uint32_t k_pad = (K_ct + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                const uint64_t a_bytes = (static_cast<uint64_t>(cout) * d_nb1 + 255ULL) & ~255ULL;
                uint32_t m_chunk = static_cast<uint32_t>((32ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 128u) * 128u;
                if (m_chunk < 128u) m_chunk = 128u;
                if (m_chunk > M_ct) m_chunk = M_ct;
                const uint64_t b_bytes = static_cast<uint64_t>(m_chunk) * d_nb1;
                if (a_bytes + b_bytes <= (128ULL << 20)) {
                    void* buf = registry->ensure_scratch(static_cast<size_t>(a_bytes + b_bytes));
                    if (buf) {
                        uint8_t* a_f16 = static_cast<uint8_t*>(buf);
                        uint8_t* b_f16 = a_f16 + a_bytes;
                        ArgBuf pa;
                        pa.ptr(src0->data); pa.ptr(a_f16);
                        pa.u32(src0->type == GGML_TYPE_F16 ? 1u : 0u);
                        pa.u32(kw); pa.u32(kh); pa.u32(cout); pa.u32(cin); pa.u32(k_stride);
                        pa.u64(src0->nb[0]); pa.u64(src0->nb[1]); pa.u64(src0->nb[2]); pa.u64(src0->nb[3]);
                        if (!launch_args(runtime, "k_ct2d_pack_a_f16", grid_for(k_stride, 256), cout, 1, 256, 1, 1, pa)) return false;
                        for (uint32_t nb = 0u; nb < nbatch; ++nb) {
                            for (uint32_t m0 = 0u; m0 < M_ct; m0 += m_chunk) {
                                const uint32_t mc = std::min(m_chunk, M_ct - m0);
                                if (nb > 0u || m0 > 0u) { if (!runtime.barrier()) return false; }
                                ArgBuf pb;
                                pb.ptr(src1->data); pb.ptr(b_f16);
                                pb.u32(sw); pb.u32(sh); pb.u32(cin); pb.u32(kw); pb.u32(kh);
                                pb.u32(static_cast<uint32_t>(stride_i));
                                pb.u32(ow); pb.u32(oh); pb.u32(k_pad); pb.u32(m0); pb.u32(mc); pb.u32(nb);
                                pb.u64(src1->nb[0]); pb.u64(src1->nb[1]); pb.u64(src1->nb[2]); pb.u64(src1->nb[3]);
                                pb.u64(d_nb1);
                                if (!launch_args(runtime, "k_ct2d_im2col_f16_pad",
                                                 grid_for(k_pad, 32), grid_for(mc, 32), 1, 256, 1, 1, pb)) return false;
                                if (!runtime.barrier()) return false;
                                const bool use128 = (mc >= 96u && cout >= 128u &&
                                                     static_cast<uint64_t>((mc + 127u) / 128u) * ((cout + 127u) / 128u) >= 40u);
                                const char* cfg = use128 ? "128" : "64";
                                const uint32_t bx = use128 ? 256u : 128u;
                                const uint32_t nt = use128 ? ((mc + 127u) / 128u) : ((mc + 63u) / 64u);
                                const uint32_t mt = use128 ? ((cout + 127u) / 128u) : ((cout + 63u) / 64u);
                                char wname[32];
                                std::snprintf(wname, sizeof(wname), "k_wmma_%s_f16", cfg);
                                uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                                   static_cast<uint64_t>(nb) * node->nb[3] +
                                                   static_cast<uint64_t>(m0) * 4u;
                                ArgBuf wa;
                                wa.ptr(a_f16); wa.ptr(b_f16); wa.ptr(dst_off);
                                wa.u32(cout); wa.u32(mc); wa.u32(K_ct);
                                wa.u32(1u); wa.u32(1u); wa.u32(1u); wa.u32(nt);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(d_nb1); wa.u64(0u); wa.u64(0u);
                                wa.u64(node->nb[2]); wa.u64(4u); wa.u64(0u); wa.u64(0u);
                                if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wa)) return false;
                            }
                        }
                        return true;
                    }
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(ow); args.u32(oh); args.u32(cout); args.u32(nbatch);
            args.u32(sw); args.u32(sh); args.u32(cin); args.u32(kw); args.u32(kh);
            args.i32(op_i32(node, 0));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            const uint64_t n = static_cast<uint64_t>(ow) * oh * cout * nbatch;
            return launch_args(runtime, "k_conv_transpose_2d", grid_for(n, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_COL2IM_1D: {
            const uint32_t k_oc = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t tin = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t tout = static_cast<uint32_t>(ne0);
            const uint32_t oc = static_cast<uint32_t>(op_i32(node, 1));
            const uint32_t K = k_oc / oc;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(k_oc); args.u32(tin); args.u32(tout); args.u32(oc); args.u32(K);
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 2));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]);
            return launch_args(runtime, "k_col2im_1d",
                               grid_for(static_cast<uint64_t>(tout) * oc, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_IM2COL: {
            const uint32_t is_2d = op_i32(node, 6) == 1 ? 1u : 0u;
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = is_2d ? static_cast<uint32_t>(src0->ne[1]) : 1u;
            const uint32_t IC = is_2d ? static_cast<uint32_t>(src1->ne[2]) : static_cast<uint32_t>(src1->ne[1]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = is_2d ? static_cast<uint32_t>(src1->ne[1]) : 1u;
            if (is_2d && src1->type == GGML_TYPE_F32 &&
                (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) &&
                node->nb[0] == ggml_type_size(node->type)) {
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (rows > 0 && rows <= 0xffffffffULL) {
                    if (KW == 3u && KH == 3u && op_i32(node, 0) == 1 && op_i32(node, 4) == 1 &&
                        src1->nb[0] == 4u && ne1 >= 8u && IC >= 4u &&
                        static_cast<uint64_t>(ne2) * ne3 <= 0xffffffffULL) {
                        if (kfd_w12_im2col_enabled() && IC >= 128u && ne2 >= 1u && ne3 >= 1u) {
                            const uint32_t n_ic = grid_for(IC, 128);
                            const uint32_t n_ow = grid_for(ne1, 32);
                            const bool can_slide = (op_i32(node, 1) == 1 && op_i32(node, 5) == 1);
                            const uint32_t target_wgs = (node->type == GGML_TYPE_F16) ? 160u : 80u;
                            uint32_t oh_step = 1u;
                            if (can_slide) {
                                if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 8) * ne3 >= target_wgs) oh_step = 8u;
                                else if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 4) * ne3 >= target_wgs) oh_step = 4u;
                                else if (static_cast<uint64_t>(n_ic) * n_ow * grid_for(ne2, 2) * ne3 >= target_wgs) oh_step = 2u;
                            }
                            const uint32_t n_oh_t = grid_for(ne2, oh_step);
                            ArgBuf wargs;
                            wargs.ptr(src1->data); wargs.ptr(node->data);
                            wargs.u32(IC); wargs.u32(IW); wargs.u32(IH);
                            wargs.i32(op_i32(node, 1)); wargs.i32(op_i32(node, 2));
                            wargs.i32(op_i32(node, 3)); wargs.i32(op_i32(node, 5));
                            wargs.u32(ne1); wargs.u32(ne2); wargs.u32(oh_step); wargs.u32(n_oh_t);
                            wargs.u64(src1->nb[1]); wargs.u64(src1->nb[2]); wargs.u64(src1->nb[3]);
                            wargs.u64(node->nb[1]); wargs.u64(node->nb[2]); wargs.u64(node->nb[3]);
                            return launch_args(runtime,
                                               (node->type == GGML_TYPE_F16) ? "k_w12_im2col_2d_c128_k3_f16"
                                                                             : "k_w12_im2col_2d_c128_k3_f32",
                                               n_ic, n_ow, n_oh_t * ne3, 256, 1, 1, wargs);
                        }
                        ArgBuf cargs;
                        cargs.ptr(src1->data); cargs.ptr(node->data);
                        cargs.u32(node->type == GGML_TYPE_F16 ? 1u : 0u);
                        cargs.u32(IC); cargs.u32(IW); cargs.u32(IH);
                        cargs.i32(op_i32(node, 1)); cargs.i32(op_i32(node, 2));
                        cargs.i32(op_i32(node, 3)); cargs.i32(op_i32(node, 5));
                        cargs.u32(ne1); cargs.u32(ne2);
                        cargs.u64(src1->nb[1]); cargs.u64(src1->nb[2]); cargs.u64(src1->nb[3]);
                        cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                        return launch_args(runtime, kfd_w10b_im2col_enabled() ? "k_w10b_im2col_2d_c32_k3_f32" : "k_im2col_2d_c32_k3_f32",
                                           grid_for(IC, 32), grid_for(ne1, 32), ne2 * ne3, 256, 1, 1, cargs);
                    }
                    ArgBuf fargs;
                    fargs.ptr(src1->data); fargs.ptr(node->data);
                    fargs.u32(node->type == GGML_TYPE_F16 ? 1u : 0u);
                    fargs.u32(KW); fargs.u32(KH); fargs.u32(IC); fargs.u32(IW); fargs.u32(IH);
                    fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                    fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                    fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                    fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                    fargs.u64(src1->nb[0]); fargs.u64(src1->nb[1]); fargs.u64(src1->nb[2]); fargs.u64(src1->nb[3]);
                    fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                    if (ne1 >= 8u && ne0 >= 32u && static_cast<uint64_t>(ne2) * ne3 <= 0xffffffffULL) {
                        return launch_args(runtime, "k_im2col_2d_tiled_f32",
                                           grid_for(ne0, 64), grid_for(ne1, 32), ne2 * ne3, 256, 1, 1, fargs);
                    }
                    return launch_args(runtime, "k_im2col_2d_f32", grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, fargs);
                }
            }
            ArgBuf args;
            args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src1->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(is_2d);
            args.u32(KW); args.u32(KH); args.u32(IC); args.u32(IW); args.u32(IH);
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1));
            args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_im2col_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_IM2COL_BACK: {
            const uint32_t is_2d = op_i32(node, 6) == 1 ? 1u : 0u;
            const uint32_t KW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t KH = is_2d ? static_cast<uint32_t>(src1->ne[1]) : 1u;
            const uint32_t IC = is_2d ? static_cast<uint32_t>(node->ne[2]) : static_cast<uint32_t>(node->ne[1]);
            const uint32_t OW = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t OH = is_2d ? static_cast<uint32_t>(src0->ne[2]) : 1u;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(IC); args.u32(KH); args.u32(KW); args.u32(OW); args.u32(OH); args.u32(is_2d);
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1));
            args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_im2col_back_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_IM2COL_3D: {
            if (total == 0) return true;
            const uint32_t IC = static_cast<uint32_t>(op_i32(node, 9));
            const uint32_t N = static_cast<uint32_t>(src1->ne[3] / IC);
            const uint32_t OD = static_cast<uint32_t>(ne3 / N);
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t KD = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t ID = static_cast<uint32_t>(src1->ne[2]);
            const uint32_t OW = ne1, OH = ne2;
            if (KW == 3u && KH == 3u && KD == 3u && op_i32(node, 0) == 1 && op_i32(node, 6) == 1 &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                (node->type == GGML_TYPE_F32 || node->type == GGML_TYPE_F16) &&
                node->nb[0] == ggml_type_size(node->type) &&
                OW >= 8u && IC >= 2u && static_cast<uint64_t>(OH) * OD * N <= 0xffffffffULL) {
                ArgBuf cargs;
                cargs.ptr(src1->data); cargs.ptr(node->data);
                cargs.u32(node->type == GGML_TYPE_F16 ? 1u : 0u);
                cargs.u32(IC); cargs.u32(IW); cargs.u32(IH); cargs.u32(ID);
                cargs.i32(op_i32(node, 1)); cargs.i32(op_i32(node, 2));
                cargs.i32(op_i32(node, 3)); cargs.i32(op_i32(node, 4)); cargs.i32(op_i32(node, 5));
                cargs.i32(op_i32(node, 7)); cargs.i32(op_i32(node, 8));
                cargs.u32(OW); cargs.u32(OH); cargs.u32(OD);
                cargs.u64(src1->nb[1]); cargs.u64(src1->nb[2]); cargs.u64(src1->nb[3]);
                cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                return launch_args(runtime, "k_im2col_3d_c8_k3_f32",
                                   grid_for(IC, 8), grid_for(OW, 32), OH * OD * N, 256, 1, 1, cargs);
            }
            ArgBuf args;
            args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src1->type)));
            args.u32(static_cast<uint32_t>(type_code(node->type)));
            args.u32(KW); args.u32(KH); args.u32(KD); args.u32(IC); args.u32(N);
            args.u32(IW); args.u32(IH); args.u32(ID); args.u32(OW); args.u32(OH); args.u32(OD);
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1)); args.i32(op_i32(node, 2));
            args.i32(op_i32(node, 3)); args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.i32(op_i32(node, 6)); args.i32(op_i32(node, 7)); args.i32(op_i32(node, 8));
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_im2col_3d_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CONV_2D: {
            static const bool no_wmma_conv = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const uint32_t kw = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t kh = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t cin = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t cout = static_cast<uint32_t>(src0->ne[3]);
            const uint32_t K = kw * kh * cin;
            const uint32_t M = ne0 * ne1; // OW * OH
            const uint32_t N = ne3;
            const bool k_contig = ggml_is_contiguous(src0);
            const bool d_contig = ggml_is_contiguous(node);
            if (!no_wmma_conv && kw <= 3u && kh <= 3u &&
                op_i32(node, 0) == 1 && op_i32(node, 1) == 1 &&
                op_i32(node, 4) == 1 && op_i32(node, 5) == 1 &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                node->type == GGML_TYPE_F32 && node->nb[0] == 4u &&
                cin >= 16u && cout >= 32u && M >= 64u) {
                if (dispatch_conv2d_wmma_direct(runtime, registry, src0, src1, node, op_i32(node, 2), op_i32(node, 3))) {
                    return true;
                }
            }
            if (!no_wmma_conv && k_contig && d_contig &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                K >= 16u && M * N >= 16u && cout >= 16u &&
                ((reinterpret_cast<uintptr_t>(src0->data) | src0->nb[3]) & 15u) == 0) {
                const char* wsfx = (src0->type == GGML_TYPE_F16) ? "f16" : "f32";
                const uint32_t k_pad = (K + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                uint32_t m_chunk = static_cast<uint32_t>((16ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 256u) * 256u;
                if (m_chunk < 256u) m_chunk = 256u;
                if (m_chunk > M) m_chunk = M;
                void* col_buf = registry->ensure_scratch(static_cast<size_t>(static_cast<uint64_t>(m_chunk) * d_nb1));
                if (col_buf) {
                    for (uint32_t nb = 0u; nb < N; ++nb) {
                        for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                            const uint32_t mc = std::min(m_chunk, M - m0);
                            if (nb > 0u || m0 > 0u) {
                                if (!runtime.barrier()) return false;
                            }
                            ArgBuf iargs;
                            iargs.ptr(src1->data); iargs.ptr(col_buf);
                            iargs.u32(cin); iargs.u32(kw); iargs.u32(kh);
                            iargs.u32(static_cast<uint32_t>(src1->ne[0])); iargs.u32(static_cast<uint32_t>(src1->ne[1]));
                            iargs.i32(op_i32(node, 0)); iargs.i32(op_i32(node, 1));
                            iargs.i32(op_i32(node, 2)); iargs.i32(op_i32(node, 3));
                            iargs.i32(op_i32(node, 4)); iargs.i32(op_i32(node, 5));
                            iargs.u32(ne0); iargs.u32(ne1); iargs.u32(K); iargs.u32(k_pad);
                            iargs.u32(m0); iargs.u32(mc); iargs.u32(nb);
                            iargs.u64(src1->nb[0]); iargs.u64(src1->nb[1]); iargs.u64(src1->nb[2]); iargs.u64(src1->nb[3]);
                            iargs.u64(d_nb1);
                            if (!launch_args(runtime, "k_im2col_2d_f16_pad",
                                             grid_for(k_pad, 64), grid_for(mc, 32), 1, 256, 1, 1, iargs)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (mc >= 256u && cout >= 128u && K >= 128u &&
                                                 static_cast<uint64_t>((mc + 255u) / 256u) * ((cout + 127u) / 128u) >= 20u);
                            const bool use128 = !use256 && (mc >= 96u && cout >= 128u &&
                                                            static_cast<uint64_t>((mc + 127u) / 128u) * ((cout + 127u) / 128u) >= 40u);
                            const char* cfg = use256 ? "128x256" : (use128 ? "128" : "64");
                            const uint32_t bx = (use256 || use128) ? 256u : 128u;
                            const uint32_t nt = use256 ? ((mc + 255u) / 256u) : (use128 ? ((mc + 127u) / 128u) : ((mc + 63u) / 64u));
                            const uint32_t mt = (use256 || use128) ? ((cout + 127u) / 128u) : ((cout + 63u) / 64u);
                            char wname[40];
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_%s", cfg, wsfx);
                            uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                               static_cast<uint64_t>(nb) * node->nb[3] +
                                               static_cast<uint64_t>(m0) * node->nb[0];
                            ArgBuf wargs;
                            wargs.ptr(src0->data); wargs.ptr(col_buf); wargs.ptr(dst_off);
                            wargs.u32(cout); wargs.u32(mc); wargs.u32(K);
                            wargs.u32(1u); wargs.u32(1u); wargs.u32(1u); wargs.u32(nt);
                            wargs.u64(src0->nb[3]); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(d_nb1); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(node->nb[2]); wargs.u64(node->nb[0]); wargs.u64(0u); wargs.u64(0u);
                            if (use256) wargs.ptr(nullptr);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wargs)) return false;
                        }
                    }
                    return true;
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2])); args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1));
            args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_conv_2d_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CONV_2D_DW: {
            if (total == 0) return true;
            if (kfd_w12_conv_enabled() &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32) {
                const uint32_t kcode = static_cast<uint32_t>(type_code(src0->type));
                if (src1->nb[2] == 4u && node->nb[2] == 4u) {
                    const uint64_t rows = static_cast<uint64_t>(ne0) * ne1 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data); fargs.u32(kcode);
                        fargs.u32(static_cast<uint32_t>(src1->ne[0])); fargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        fargs.u32(static_cast<uint32_t>(src0->ne[0])); fargs.u32(static_cast<uint32_t>(src0->ne[1]));
                        fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                        fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                        fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                        fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                        fargs.u64(src0->nb[0]); fargs.u64(src0->nb[1]); fargs.u64(src0->nb[3]);
                        fargs.u64(src1->nb[0]); fargs.u64(src1->nb[1]); fargs.u64(src1->nb[3]);
                        fargs.u64(node->nb[0]); fargs.u64(node->nb[1]); fargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_w12_conv_2d_dw_cwhn_v4",
                                           grid_for(ne2, 256), static_cast<uint32_t>(rows), 1, 64, 1, 1, fargs);
                    }
                } else if (node->nb[0] == 4u && ne0 >= 32u) {
                    const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data); fargs.u32(kcode);
                        fargs.u32(static_cast<uint32_t>(src1->ne[0])); fargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        fargs.u32(static_cast<uint32_t>(src0->ne[0])); fargs.u32(static_cast<uint32_t>(src0->ne[1]));
                        fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                        fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                        fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                        fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                        fargs.u64(src0->nb[0]); fargs.u64(src0->nb[1]); fargs.u64(src0->nb[3]);
                        fargs.u64(src1->nb[0]); fargs.u64(src1->nb[1]); fargs.u64(src1->nb[2]); fargs.u64(src1->nb[3]);
                        fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_w12_conv_2d_dw_whcn_v4",
                                           grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 64, 1, 1, fargs);
                    }
                } else {
                    const uint64_t rows = static_cast<uint64_t>(ne0) * ne1 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data); fargs.u32(kcode);
                        fargs.u32(static_cast<uint32_t>(src1->ne[0])); fargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        fargs.u32(static_cast<uint32_t>(src0->ne[0])); fargs.u32(static_cast<uint32_t>(src0->ne[1]));
                        fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                        fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                        fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                        fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                        fargs.u64(src0->nb[0]); fargs.u64(src0->nb[1]); fargs.u64(src0->nb[3]);
                        fargs.u64(src1->nb[0]); fargs.u64(src1->nb[1]); fargs.u64(src1->nb[2]); fargs.u64(src1->nb[3]);
                        fargs.u64(node->nb[0]); fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_w12_conv_2d_dw_ch_par",
                                           grid_for(ne2, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, fargs);
                    }
                }
            }
            if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32) {
                if (src1->nb[2] == 4u && node->nb[2] == 4u) {
                    const uint64_t rows = static_cast<uint64_t>(ne0) * ne1 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data);
                        fargs.u32(static_cast<uint32_t>(src1->ne[0])); fargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        fargs.u32(static_cast<uint32_t>(src0->ne[0])); fargs.u32(static_cast<uint32_t>(src0->ne[1]));
                        fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                        fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                        fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                        fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                        fargs.u64(src0->nb[0]); fargs.u64(src0->nb[1]); fargs.u64(src0->nb[3]);
                        fargs.u64(src1->nb[0]); fargs.u64(src1->nb[1]); fargs.u64(src1->nb[3]);
                        fargs.u64(node->nb[0]); fargs.u64(node->nb[1]); fargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_conv_2d_dw_cwhn_f32", grid_for(ne2, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, fargs);
                    }
                } else if (src1->nb[0] == 4u && node->nb[0] == 4u) {
                    const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                    if (rows > 0 && rows <= 0xffffffffULL) {
                        ArgBuf fargs;
                        fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data);
                        fargs.u32(static_cast<uint32_t>(src1->ne[0])); fargs.u32(static_cast<uint32_t>(src1->ne[1]));
                        fargs.u32(static_cast<uint32_t>(src0->ne[0])); fargs.u32(static_cast<uint32_t>(src0->ne[1]));
                        fargs.i32(op_i32(node, 0)); fargs.i32(op_i32(node, 1));
                        fargs.i32(op_i32(node, 2)); fargs.i32(op_i32(node, 3));
                        fargs.i32(op_i32(node, 4)); fargs.i32(op_i32(node, 5));
                        fargs.u32(ne0); fargs.u32(ne1); fargs.u32(ne2); fargs.u32(ne3);
                        fargs.u64(src0->nb[0]); fargs.u64(src0->nb[1]); fargs.u64(src0->nb[3]);
                        fargs.u64(src1->nb[1]); fargs.u64(src1->nb[2]); fargs.u64(src1->nb[3]);
                        fargs.u64(node->nb[1]); fargs.u64(node->nb[2]); fargs.u64(node->nb[3]);
                        return launch_args(runtime, "k_conv_2d_dw_whcn_f32", grid_for(ne0, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, fargs);
                    }
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1));
            args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_conv_2d_dw_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CONV_3D: {
            static const bool no_wmma_c3d = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            const uint32_t IC = static_cast<uint32_t>(op_i32(node, 9));
            const uint32_t OC = static_cast<uint32_t>(op_i32(node, 11));
            const uint32_t KW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t KH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t KD = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t IW = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t ID = static_cast<uint32_t>(src1->ne[2]);
            const uint32_t K = KW * KH * KD * IC;
            const uint32_t M = ne0 * ne1 * ne2;
            const uint32_t N = (OC > 0u) ? (ne3 / OC) : 0u;
            const uint64_t a_row_bytes = static_cast<uint64_t>(K) * ggml_type_size(src0->type);
            if (!no_wmma_c3d && N > 0u && KW <= 3u && KH <= 3u && KD <= 3u &&
                op_i32(node, 0) == 1 && op_i32(node, 1) == 1 && op_i32(node, 2) == 1 &&
                op_i32(node, 6) == 1 && op_i32(node, 7) == 1 && op_i32(node, 8) == 1 &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && src1->nb[0] == 4u &&
                node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                IC >= 16u && OC >= 32u && M >= 64u) {
                if (dispatch_conv3d_wmma_direct(runtime, registry, src0, src1, node, IC, OC,
                                                ne0, ne1, ne2, N,
                                                op_i32(node, 3), op_i32(node, 4), op_i32(node, 5))) {
                    return true;
                }
            }
            if (!no_wmma_c3d && N > 0u && M >= 32u && OC >= 32u && K >= 16u &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(node) &&
                ((reinterpret_cast<uintptr_t>(src0->data) | a_row_bytes) & 15u) == 0) {
                const uint32_t k_pad = (K + 63u) & ~63u;
                const uint32_t k_stride = k_pad + 64u;
                const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
                // Bound scratch to <= 16 MiB so B_f16_pad stays 100% hot inside Strix Halo's 32MB MALL!
                uint32_t m_chunk = static_cast<uint32_t>((16ULL << 20) / d_nb1);
                m_chunk = (m_chunk / 256u) * 256u;
                if (m_chunk < 256u) m_chunk = 256u;
                if (m_chunk > M) m_chunk = M;
                void* col_buf = registry->ensure_scratch(static_cast<size_t>(static_cast<uint64_t>(m_chunk) * d_nb1));
                if (col_buf) {
                    const char* wsfx = (src0->type == GGML_TYPE_F16) ? "f16" : "f32";
                    for (uint32_t nb = 0u; nb < N; ++nb) {
                        for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
                            const uint32_t mc = std::min(m_chunk, M - m0);
                            if (nb > 0u || m0 > 0u) {
                                if (!runtime.barrier()) return false;
                            }
                            ArgBuf iargs;
                            iargs.ptr(src1->data); iargs.ptr(col_buf);
                            iargs.u32(IC); iargs.u32(KW); iargs.u32(KH); iargs.u32(KD);
                            iargs.u32(IW); iargs.u32(IH); iargs.u32(ID);
                            iargs.i32(op_i32(node, 0)); iargs.i32(op_i32(node, 1)); iargs.i32(op_i32(node, 2));
                            iargs.i32(op_i32(node, 3)); iargs.i32(op_i32(node, 4)); iargs.i32(op_i32(node, 5));
                            iargs.i32(op_i32(node, 6)); iargs.i32(op_i32(node, 7)); iargs.i32(op_i32(node, 8));
                            iargs.u32(ne0); iargs.u32(ne1); iargs.u32(ne2);
                            iargs.u32(K); iargs.u32(k_pad); iargs.u32(m0); iargs.u32(mc); iargs.u32(nb);
                            iargs.u64(src1->nb[0]); iargs.u64(src1->nb[1]); iargs.u64(src1->nb[2]); iargs.u64(src1->nb[3]);
                            iargs.u64(d_nb1);
                            if (!launch_args(runtime, "k_im2col_3d_f16_pad",
                                             grid_for(k_pad, 64), grid_for(mc, 32), 1, 256, 1, 1, iargs)) return false;
                            if (!runtime.barrier()) return false;
                            const bool use256 = (mc >= 256u && OC >= 128u && K >= 128u &&
                                                 static_cast<uint64_t>((mc + 255u) / 256u) * ((OC + 127u) / 128u) >= 20u);
                            const bool use128 = !use256 && (mc >= 96u && OC >= 128u &&
                                                            static_cast<uint64_t>((mc + 127u) / 128u) * ((OC + 127u) / 128u) >= 40u);
                            const char* cfg = use256 ? "128x256" : (use128 ? "128" : "64");
                            const uint32_t bx = (use256 || use128) ? 256u : 128u;
                            const uint32_t nt = use256 ? ((mc + 255u) / 256u) : (use128 ? ((mc + 127u) / 128u) : ((mc + 63u) / 64u));
                            const uint32_t mt = (use256 || use128) ? ((OC + 127u) / 128u) : ((OC + 63u) / 64u);
                            char wname[40];
                            std::snprintf(wname, sizeof(wname), "k_wmma_%s_%s", cfg, wsfx);
                            uint8_t* dst_off = static_cast<uint8_t*>(node->data) +
                                               static_cast<uint64_t>(nb) * OC * node->nb[3] +
                                               static_cast<uint64_t>(m0) * 4u;
                            ArgBuf wargs;
                            wargs.ptr(src0->data); wargs.ptr(col_buf); wargs.ptr(dst_off);
                            wargs.u32(OC); wargs.u32(mc); wargs.u32(K);
                            wargs.u32(1u); wargs.u32(1u); wargs.u32(1u); wargs.u32(nt);
                            wargs.u64(a_row_bytes); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(d_nb1); wargs.u64(0u); wargs.u64(0u);
                            wargs.u64(node->nb[3]); wargs.u64(4u); wargs.u64(0u); wargs.u64(0u);
                            if (use256) wargs.ptr(nullptr);
                            if (!launch_args(runtime, wname, nt * mt, 1, 1, bx, 1, 1, wargs)) return false;
                        }
                    }
                    return true;
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(IC); args.u32(OC);
            args.u32(static_cast<uint32_t>(src0->ne[0])); args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(src1->ne[0])); args.u32(static_cast<uint32_t>(src1->ne[1]));
            args.u32(static_cast<uint32_t>(src1->ne[2]));
            args.i32(op_i32(node, 0)); args.i32(op_i32(node, 1)); args.i32(op_i32(node, 2));
            args.i32(op_i32(node, 3)); args.i32(op_i32(node, 4)); args.i32(op_i32(node, 5));
            args.i32(op_i32(node, 6)); args.i32(op_i32(node, 7)); args.i32(op_i32(node, 8));
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_conv_3d_generic", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_POOL_1D: {
            const uint32_t IW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t OW = ne0;
            const uint32_t rows = ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u32(IW); args.u32(OW); args.u32(rows);
            args.u32(static_cast<uint32_t>(src0->ne[1])); args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.i32(op_i32(node, 1)); args.i32(op_i32(node, 2)); args.i32(op_i32(node, 3));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_pool1d",
                               grid_for(static_cast<uint64_t>(rows) * OW, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_POOL_2D: {
            const uint32_t IW = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t IH = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t OW = ne0, OH = ne1;
            const uint32_t sne2 = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t sne3 = static_cast<uint32_t>(src0->ne[3]);
            ArgBuf args;
            args.ptr(src0->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(static_cast<uint32_t>(op_i32(node, 0)));
            args.u32(IW); args.u32(IH); args.u32(OW); args.u32(OH); args.u32(sne2); args.u32(sne3);
            args.i32(op_i32(node, 1)); args.i32(op_i32(node, 2));
            args.i32(op_i32(node, 3)); args.i32(op_i32(node, 4));
            args.i32(op_i32(node, 5)); args.i32(op_i32(node, 6));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            if (src0->type == GGML_TYPE_F32 && src0->nb[0] == 4u && op_i32(node, 1) >= 16) {
                ArgBuf wargs;
                wargs.ptr(src0->data); wargs.ptr(node->data);
                wargs.u32(static_cast<uint32_t>(op_i32(node, 0)));
                wargs.u32(IW); wargs.u32(IH); wargs.u32(OW); wargs.u32(OH); wargs.u32(sne2); wargs.u32(sne3);
                wargs.i32(op_i32(node, 1)); wargs.i32(op_i32(node, 2));
                wargs.i32(op_i32(node, 3)); wargs.i32(op_i32(node, 4));
                wargs.i32(op_i32(node, 5)); wargs.i32(op_i32(node, 6));
                wargs.u64(src0->nb[1]); wargs.u64(src0->nb[2]); wargs.u64(src0->nb[3]);
                return launch_args(runtime, "k_pool2d_warp_f32", grid_for(total, 4), 1, 1, 128, 1, 1, wargs);
            }
            return launch_args(runtime, "k_pool2d", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_POOL_2D_BACK: {
            const ggml_tensor* grad = src0;
            const ggml_tensor* fwd = src1;
            const uint32_t iw = static_cast<uint32_t>(fwd->ne[0]);
            const uint32_t ih = static_cast<uint32_t>(fwd->ne[1]);
            const uint32_t px = static_cast<uint32_t>(grad->ne[0]);
            const uint32_t py = static_cast<uint32_t>(grad->ne[1]);
            const uint32_t planes = static_cast<uint32_t>(fwd->ne[2] * fwd->ne[3]);
            const int32_t pop = op_i32(node, 0);
            const int32_t k0 = op_i32(node, 1), k1 = op_i32(node, 2);
            const int32_t s0 = op_i32(node, 3), s1 = op_i32(node, 4);
            const int32_t p0 = op_i32(node, 5), p1 = op_i32(node, 6);
            if (pop == GGML_OP_POOL_AVG) {
                const uint64_t tot_out = static_cast<uint64_t>(iw) * ih * planes;
                if (tot_out == 0) return true;
                ArgBuf fargs;
                fargs.ptr(grad->data); fargs.ptr(node->data);
                fargs.u32(iw); fargs.u32(ih); fargs.u32(px); fargs.u32(py); fargs.u32(planes);
                fargs.i32(k0); fargs.i32(k1); fargs.i32(s0); fargs.i32(s1); fargs.i32(p0); fargs.i32(p1);
                return launch_args(runtime, "k_pool2d_back_avg_fast", grid_for(tot_out, 256), 1, 1, 256, 1, 1, fargs);
            }
            if (pop == GGML_OP_POOL_MAX && s0 >= k0 && s1 >= k1 &&
                (fwd->type == GGML_TYPE_F32 || fwd->type == GGML_TYPE_F16)) {
                const uint64_t tot_out = static_cast<uint64_t>(iw) * ih * planes;
                const uint64_t tot_in = static_cast<uint64_t>(px) * py * planes;
                if (tot_out > 0 && tot_out <= 0xffffffffULL) {
                    if (!launch_fill_f32(runtime, node->data, 0.0f, static_cast<uint32_t>(tot_out))) return false;
                    if (tot_in == 0) return true;
                    if (!runtime.barrier()) return false;
                    ArgBuf fargs;
                    fargs.ptr(grad->data); fargs.ptr(fwd->data); fargs.ptr(node->data);
                    fargs.u32(static_cast<uint32_t>(type_code(fwd->type)));
                    fargs.u32(iw); fargs.u32(ih); fargs.u32(px); fargs.u32(py); fargs.u32(planes);
                    fargs.i32(k0); fargs.i32(k1); fargs.i32(s0); fargs.i32(s1); fargs.i32(p0); fargs.i32(p1);
                    return launch_args(runtime, "k_pool2d_back_max_disjoint", grid_for(tot_in, 256), 1, 1, 256, 1, 1, fargs);
                }
            }
            ArgBuf args;
            args.ptr(grad->data); args.ptr(fwd->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(fwd->type)));
            args.u32(static_cast<uint32_t>(pop));
            args.u32(iw); args.u32(ih); args.u32(px); args.u32(py); args.u32(planes);
            args.i32(k0); args.i32(k1); args.i32(s0); args.i32(s1); args.i32(p0); args.i32(p1);
            return launch_args(runtime, "k_pool2d_back", planes, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_SSM_CONV: {
            const uint32_t nc = static_cast<uint32_t>(src1->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(src1->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(node->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(node->ne[2]);
            if (src0->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                src0->nb[0] == 4u && src1->nb[0] == 4u && node->nb[0] == 4u) {
                if (nt == 1u) {
                    ArgBuf fargs;
                    fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data);
                    fargs.u32(nc); fargs.u32(nr); fargs.u32(ns);
                    fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src1->nb[1]); fargs.u64(node->nb[2]);
                    return launch_args(runtime, "k_ssm_conv_f32_nt1", grid_for(nr, 256), ns, 1, 256, 1, 1, fargs);
                }
                if (nc <= 16u) {
                    ArgBuf fargs;
                    fargs.ptr(src0->data); fargs.ptr(src1->data); fargs.ptr(node->data);
                    fargs.u32(nc); fargs.u32(nr); fargs.u32(nt); fargs.u32(ns);
                    fargs.u64(src0->nb[1]); fargs.u64(src0->nb[2]); fargs.u64(src1->nb[1]);
                    fargs.u64(node->nb[1]); fargs.u64(node->nb[2]);
                    return launch_args(runtime, "k_ssm_conv_f32_tiled",
                                       (nr + 31u) / 32u, (nt + 31u) / 32u, ns, 256, 1, 1, fargs);
                }
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(nc); args.u32(nr); args.u32(nt); args.u32(ns);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]);
            return launch_args(runtime, "k_ssm_conv",
                               grid_for(static_cast<uint64_t>(nr) * nt * ns, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_SSM_SCAN: {
            const ggml_tensor* s_in = src0;
            const ggml_tensor* x = src1;
            const ggml_tensor* dt = node->src[2];
            const ggml_tensor* A = node->src[3];
            const ggml_tensor* B = node->src[4];
            const ggml_tensor* C = node->src[5];
            const ggml_tensor* ids = node->src[6];
            const uint32_t nc = static_cast<uint32_t>(s_in->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(s_in->ne[1]);
            const uint32_t nh = static_cast<uint32_t>(x->ne[1]);
            const uint32_t ng = static_cast<uint32_t>(B->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(x->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(x->ne[3]);
            const uint32_t K = static_cast<uint32_t>(op_i32(node, 0));
            const uint64_t s_off = static_cast<uint64_t>(ggml_nelements(x)) * 4u;
            ArgBuf args;
            args.ptr(s_in->data); args.ptr(x->data); args.ptr(dt->data); args.ptr(A->data);
            args.ptr(B->data); args.ptr(C->data); args.ptr(ids->data); args.ptr(node->data);
            args.u32(nc); args.u32(nr); args.u32(nh); args.u32(ng); args.u32(nt); args.u32(ns);
            args.u32(K); args.u32(static_cast<uint32_t>(A->ne[0]));
            args.u64(s_off);
            args.u64(s_in->nb[2]); args.u64(s_in->nb[3]);
            args.u64(x->nb[2]); args.u64(x->nb[3]);
            args.u64(dt->nb[1]); args.u64(dt->nb[2]);
            args.u64(B->nb[2]); args.u64(B->nb[3]);
            args.u64(C->nb[2]); args.u64(C->nb[3]);
            if (K == 1u && nc <= 128u) {
                static const bool no_wmma_ssm = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
                if (!no_wmma_ssm && A->ne[0] == 1 && nt >= 16u && nr >= 8u) {
                    if (kfd_w12_ssm_enabled() && registry && nt >= 128u && nc >= 1u &&
                        nh >= 1u && ng >= 1u && (nh % ng) == 0u && ns >= 1u) {
                        const uint32_t nc_pad  = (nc + 15u) & ~15u;
                        const uint32_t M       = (nt + 63u) / 64u;
                        const uint32_t r_tiles = (nr + 15u) / 16u;
                        const uint32_t r_blks  = (nr + 63u) / 64u;
                        const uint64_t h_bytes  = static_cast<uint64_t>(ns) * nh * M * nr * nc_pad * sizeof(float);
                        const uint64_t g_bytes  = static_cast<uint64_t>(ns) * nh * M * sizeof(float);
                        const uint64_t sc_bytes = static_cast<uint64_t>(ns) * nh * M * r_tiles * sizeof(float);
                        const uint64_t g_off    = (h_bytes + 255u) & ~uint64_t(255u);
                        const uint64_t sc_off   = (g_off + g_bytes + 255u) & ~uint64_t(255u);
                        const uint64_t tot_scr  = sc_off + sc_bytes;
                        if (tot_scr <= (64ULL << 20)) {
                            void* scr_base = registry->ensure_scratch(static_cast<size_t>(tot_scr));
                            if (scr_base) {
                                uint8_t* sb = static_cast<uint8_t*>(scr_base);
                                void* scr_H  = sb;
                                void* scr_G  = sb + g_off;
                                void* scr_sc = sb + sc_off;

                                ArgBuf s1_args;
                                s1_args.ptr(x->data); s1_args.ptr(dt->data); s1_args.ptr(A->data); s1_args.ptr(B->data);
                                s1_args.ptr(scr_H); s1_args.ptr(scr_G);
                                s1_args.u32(nc); s1_args.u32(nc_pad); s1_args.u32(nr); s1_args.u32(nh);
                                s1_args.u32(ng); s1_args.u32(nt); s1_args.u32(ns); s1_args.u32(M);
                                s1_args.u64(x->nb[2]); s1_args.u64(x->nb[3]);
                                s1_args.u64(dt->nb[1]); s1_args.u64(dt->nb[2]);
                                s1_args.u64(B->nb[2]); s1_args.u64(B->nb[3]);
                                if (!launch_args(runtime, "k_w12_ssm_chunk_state_f32",
                                                 r_blks, M, nh * ns, 128, 1, 1, s1_args)) return false;
                                if (!runtime.barrier()) return false;

                                ArgBuf s2_args;
                                s2_args.ptr(s_in->data); s2_args.ptr(ids->data); s2_args.ptr(node->data);
                                s2_args.ptr(scr_H); s2_args.ptr(scr_G); s2_args.ptr(scr_sc);
                                s2_args.u32(nc); s2_args.u32(nc_pad); s2_args.u32(nr); s2_args.u32(nh);
                                s2_args.u32(ns); s2_args.u32(M); s2_args.u32(r_tiles);
                                s2_args.u64(s_off); s2_args.u64(s_in->nb[2]); s2_args.u64(s_in->nb[3]);
                                if (!launch_args(runtime, "k_w12_ssm_chunk_scan_f32",
                                                 r_tiles, nh, ns, 256, 1, 1, s2_args)) return false;
                                if (!runtime.barrier()) return false;

                                ArgBuf s3_args;
                                s3_args.ptr(x->data); s3_args.ptr(dt->data); s3_args.ptr(A->data);
                                s3_args.ptr(B->data); s3_args.ptr(C->data);
                                s3_args.ptr(scr_H); s3_args.ptr(scr_sc); s3_args.ptr(node->data);
                                s3_args.u32(nc); s3_args.u32(nc_pad); s3_args.u32(nr); s3_args.u32(nh);
                                s3_args.u32(ng); s3_args.u32(nt); s3_args.u32(ns); s3_args.u32(M); s3_args.u32(r_tiles);
                                s3_args.u64(x->nb[2]); s3_args.u64(x->nb[3]);
                                s3_args.u64(dt->nb[1]); s3_args.u64(dt->nb[2]);
                                s3_args.u64(B->nb[2]); s3_args.u64(B->nb[3]);
                                s3_args.u64(C->nb[2]); s3_args.u64(C->nb[3]);
                                return launch_args(runtime, "k_w12_ssm_chunk_out_f32",
                                                   r_blks, M, nh * ns, 128, 1, 1, s3_args);
                            }
                        }
                    }
                    ArgBuf cargs;
                    cargs.ptr(s_in->data); cargs.ptr(x->data); cargs.ptr(dt->data);
                    cargs.ptr(A->data); cargs.ptr(B->data); cargs.ptr(C->data);
                    cargs.ptr(ids->data); cargs.ptr(node->data);
                    cargs.u32(nc); cargs.u32(nr); cargs.u32(nh); cargs.u32(ng); cargs.u32(nt); cargs.u32(ns);
                    cargs.u64(s_off);
                    cargs.u64(s_in->nb[2]); cargs.u64(s_in->nb[3]);
                    cargs.u64(x->nb[2]); cargs.u64(x->nb[3]);
                    cargs.u64(dt->nb[1]); cargs.u64(dt->nb[2]);
                    cargs.u64(B->nb[2]); cargs.u64(B->nb[3]);
                    cargs.u64(C->nb[2]); cargs.u64(C->nb[3]);
                    if (kfd_w8b_rnn_enabled()) {
                        return launch_args(runtime, "k_w8b_ssm_scan_wmma_f32", grid_for(nr, 16), nh, ns, 128, 1, 1, cargs);
                    }
                    return launch_args(runtime, "k_ssm_scan_wmma_f32", grid_for(nr, 16), nh, ns, 128, 1, 1, cargs);
                }
                ArgBuf fargs;
                fargs.ptr(s_in->data); fargs.ptr(x->data); fargs.ptr(dt->data);
                fargs.ptr(A->data); fargs.ptr(B->data); fargs.ptr(C->data);
                fargs.ptr(ids->data); fargs.ptr(node->data);
                fargs.u32(nc); fargs.u32(nr); fargs.u32(nh); fargs.u32(ng); fargs.u32(nt); fargs.u32(ns);
                fargs.u32(static_cast<uint32_t>(A->ne[0]));
                fargs.u64(s_off);
                fargs.u64(s_in->nb[2]); fargs.u64(s_in->nb[3]);
                fargs.u64(x->nb[2]); fargs.u64(x->nb[3]);
                fargs.u64(dt->nb[1]); fargs.u64(dt->nb[2]);
                fargs.u64(B->nb[2]); fargs.u64(B->nb[3]);
                fargs.u64(C->nb[2]); fargs.u64(C->nb[3]);
                return launch_args(runtime, "k_ssm_scan_fast_f32", grid_for(nr, 4), nh, ns, 128, 1, 1, fargs);
            }
            return launch_args(runtime, "k_ssm_scan_f32", ns * nh, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_RWKV_WKV6: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[5]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            if (S == 64u || S == 128u) {
                ArgBuf fa;
                fa.ptr(src0->data); fa.ptr(src1->data); fa.ptr(node->src[2]->data);
                fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data); fa.ptr(node->src[5]->data); fa.ptr(node->data);
                fa.u32(H); fa.u32(T); fa.u32(ns); fa.u32(T / ns);
                if (S == 64u && H > 0u && (T / ns) >= 16u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[4]->data) &&
                    aligned16(node->src[5]->data) && aligned16(node->data)) {
                    return launch_args(runtime, "k_rwkv_wkv6_fast64_lds_f32", ns * H * 2u, 1, 1, 128, 1, 1, fa);
                }
                return launch_args(runtime, (S == 64u) ? "k_rwkv_wkv6_fast64_f32" : "k_rwkv_wkv6_fast128_f32",
                                   ns * H * (S / 16u), 1, 1, 128, 1, 1, fa);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->src[2]->data);
            args.ptr(node->src[3]->data); args.ptr(node->src[4]->data); args.ptr(node->src[5]->data); args.ptr(node->data);
            args.u32(S); args.u32(H); args.u32(T); args.u32(ns); args.u32(T / ns);
            return launch_args(runtime, "k_rwkv_wkv6_f32", ns * H, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_GATED_LINEAR_ATTN: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[4]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            if (S == 64u || S == 128u) {
                ArgBuf fa;
                fa.ptr(src0->data); fa.ptr(src1->data); fa.ptr(node->src[2]->data);
                fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data); fa.ptr(node->data);
                fa.u32(H); fa.u32(T); fa.u32(ns); fa.u32(T / ns);
                fa.f32(op_f32(node, 0));
                if (S == 128u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[3]->data) &&
                    aligned16(node->src[4]->data) && aligned16(node->data)) {
                    if (kfd_w8b_rnn_enabled() && (T / ns) >= 16u) {
                        return launch_args(runtime, "k_w8b_gla_fast128_lds_f32", ns * H * 4u, 1, 1, 128, 1, 1, fa);
                    }
                    return launch_args(runtime, "k_gla_fast128_v4_f32", ns * H * 8u, 1, 1, 128, 1, 1, fa);
                }
                return launch_args(runtime, (S == 64u) ? "k_gla_fast64_f32" : "k_gla_fast128_f32",
                                   ns * H * (S / 32u), 1, 1, 128, 1, 1, fa);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->src[2]->data);
            args.ptr(node->src[3]->data); args.ptr(node->src[4]->data); args.ptr(node->data);
            args.u32(S); args.u32(H); args.u32(T); args.u32(ns); args.u32(T / ns);
            args.f32(op_f32(node, 0));
            return launch_args(runtime, "k_gla_f32", ns * H, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_RWKV_WKV7: {
            const uint32_t S = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t H = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t T = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(node->src[6]->ne[1]);
            if (ns == 0 || T % ns != 0) return false;
            if (S == 64u || S == 128u) {
                ArgBuf fa;
                fa.ptr(src0->data); fa.ptr(src1->data); fa.ptr(node->src[2]->data); fa.ptr(node->src[3]->data);
                fa.ptr(node->src[4]->data); fa.ptr(node->src[5]->data); fa.ptr(node->src[6]->data); fa.ptr(node->data);
                fa.u32(H); fa.u32(T); fa.u32(ns); fa.u32(T / ns);
                if (S == 64u && H > 0u && (T / ns) >= 16u && aligned16(src0->data) && aligned16(src1->data) &&
                    aligned16(node->src[2]->data) && aligned16(node->src[3]->data) &&
                    aligned16(node->src[4]->data) && aligned16(node->src[5]->data) && aligned16(node->data)) {
                    return launch_args(runtime, "k_rwkv_wkv7_fast64_lds_f32", ns * H * 2u, 1, 1, 128, 1, 1, fa);
                }
                return launch_args(runtime, (S == 64u) ? "k_rwkv_wkv7_fast64_f32" : "k_rwkv_wkv7_fast128_f32",
                                   ns * H * (S / 16u), 1, 1, 128, 1, 1, fa);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->src[2]->data); args.ptr(node->src[3]->data);
            args.ptr(node->src[4]->data); args.ptr(node->src[5]->data); args.ptr(node->src[6]->data); args.ptr(node->data);
            args.u32(S); args.u32(H); args.u32(T); args.u32(ns); args.u32(T / ns);
            return launch_args(runtime, "k_rwkv_wkv7_f32", ns * H, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_GATED_DELTA_NET: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* g = node->src[3];
            const ggml_tensor* beta = node->src[4];
            const ggml_tensor* state = node->src[5];
            const ggml_tensor* pk = node->src[6];
            const ggml_tensor* pv = node->src[7];
            const ggml_tensor* pgb = node->src[8];
            const ggml_tensor* nrep = node->src[9];
            (void) beta; (void) g;
            const uint32_t S = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t K = static_cast<uint32_t>(op_i32(node, 0));
            const uint32_t kda = (node->src[3]->ne[0] == v->ne[0]) ? 1u : 0u;
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            const bool has_replay = pk != nullptr;
            const int32_t n_pend = has_replay ? op_i32(node, 1) : 0;
            const uint32_t keep = (has_replay && op_i32(node, 2) != 0) ? 1u : 0u;
            const uint32_t qkv_type = static_cast<uint32_t>(type_code(q->type));
            const bool gdn_al16 = aligned16(q->data) && aligned16(k->data) && aligned16(v->data) && aligned16(state->data) &&
                ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[1] | k->nb[2] | k->nb[3] | v->nb[1] | v->nb[2] | v->nb[3]) & 15u) == 0u;
            if (!has_replay && keep == 0u && K == 1u && (S == 64u || (S == 128u && (kda || gdn_al16))) && qkv_type == 0u &&
                q->nb[0] == 4u && k->nb[0] == 4u && v->nb[0] == 4u) {
                if (S == 128u && !kda && gdn_al16 && nt >= 32u &&
                    dispatch_w8b_gdn_wy_s128(runtime, registry, q, k, v, node->src[3], node->src[4], state,
                                             node->data, nullptr, 0.0f, 0.0f, 0.0f, 0.0f)) {
                    return true;
                }
                const uint32_t wgs_per_head = (S == 128u) ? 8u : 4u;
                const uint32_t grid = ns * H * wgs_per_head;
                ArgBuf fa;
                fa.ptr(q->data); fa.ptr(k->data); fa.ptr(v->data);
                fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data); fa.ptr(state->data);
                fa.ptr(node->data); fa.ptr(nullptr);
                fa.u32(H); fa.u32(nt); fa.u32(ns); fa.u32(neq1); fa.u32(nek1);
                fa.u32(rq3); fa.u32(rk3);
                fa.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
                fa.u64(q->nb[1]); fa.u64(q->nb[2]); fa.u64(q->nb[3]);
                fa.u64(k->nb[1]); fa.u64(k->nb[2]); fa.u64(k->nb[3]);
                fa.u64(v->nb[1]); fa.u64(v->nb[2]); fa.u64(v->nb[3]);
                fa.u64(node->src[3]->nb[1]); fa.u64(node->src[3]->nb[2]); fa.u64(node->src[3]->nb[3]);
                fa.u64(node->src[4]->nb[1]); fa.u64(node->src[4]->nb[2]); fa.u64(node->src[4]->nb[3]);
                const char* gname = S == 128u
                    ? (kda ? "k_gated_delta_net_fast_s128_kda" : "k_gated_delta_net_fast_s128")
                    : (kda ? "k_gated_delta_net_fast_s64_kda" : "k_gated_delta_net_fast_s64");
                return launch_args(runtime, gname, grid, 1, 1, 128, 1, 1, fa);
            }
            const void* dummy = q->data;
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(v->data);
            args.ptr(node->src[3]->data); args.ptr(node->src[4]->data); args.ptr(state->data);
            args.ptr(pk ? pk->data : dummy); args.ptr(pv ? pv->data : dummy);
            args.ptr(pgb ? pgb->data : dummy); args.ptr(nrep ? nrep->data : dummy);
            args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(q->type)));
            args.u32(S); args.u32(H); args.u32(nt); args.u32(ns); args.u32(K);
            args.u32(kda); args.u32(neq1); args.u32(nek1); args.u32(rq3); args.u32(rk3);
            args.i32(n_pend); args.u32(keep); args.u32(has_replay ? 1u : 0u);
            args.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[1]); args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(v->nb[1]); args.u64(v->nb[2]); args.u64(v->nb[3]);
            args.u64(node->src[3]->nb[1]); args.u64(node->src[3]->nb[2]); args.u64(node->src[3]->nb[3]);
            args.u64(node->src[4]->nb[1]); args.u64(node->src[4]->nb[2]); args.u64(node->src[4]->nb[3]);
            args.u64(pk ? pk->nb[1] : 0); args.u64(pk ? pk->nb[2] : 0); args.u64(pk ? pk->nb[3] : 0);
            args.u64(pv ? pv->nb[1] : 0); args.u64(pv ? pv->nb[2] : 0); args.u64(pv ? pv->nb[3] : 0);
            args.u64(pgb ? pgb->nb[1] : 0); args.u64(pgb ? pgb->nb[2] : 0); args.u64(pgb ? pgb->nb[3] : 0);
            return launch_args(runtime, "k_gated_delta_net", ns * H, 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_LIGHTNING_INDEXER: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* w = node->src[2];
            const ggml_tensor* m = node->src[3];
            const uint32_t hsk = static_cast<uint32_t>(q->ne[0]);
            const uint32_t nh = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nb_tokens = static_cast<uint32_t>(q->ne[2]);
            const uint32_t n_streams = static_cast<uint32_t>(q->ne[3]);
            const uint32_t n_kv = static_cast<uint32_t>(k->ne[2]);
            std::string name = std::string("k_lightning_indexer_") + type_suffix(k->type);
            ArgBuf args;
            args.ptr(q->data); args.ptr(k->data); args.ptr(w->data); args.ptr(m->data); args.ptr(node->data);
            args.u32(hsk); args.u32(nh); args.u32(nb_tokens); args.u32(n_streams); args.u32(n_kv);
            args.u32(static_cast<uint32_t>(m->ne[3]));
            args.u64(q->nb[1]); args.u64(q->nb[2]); args.u64(q->nb[3]);
            args.u64(k->nb[2]); args.u64(k->nb[3]);
            args.u64(w->nb[1]); args.u64(w->nb[3]);
            args.u64(m->nb[1]); args.u64(m->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[3]);
            static const bool no_wmma_li = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
            if (k->type == GGML_TYPE_F32 && q->nb[0] == 4u && k->nb[0] == 4u && w->nb[0] == 4u &&
                (reinterpret_cast<uintptr_t>(q->data) & 15u) == 0 && (reinterpret_cast<uintptr_t>(k->data) & 15u) == 0 &&
                (q->nb[1] & 15u) == 0 && (q->nb[2] & 15u) == 0 && (q->nb[3] & 15u) == 0 &&
                (k->nb[2] & 15u) == 0 && (k->nb[3] & 15u) == 0) {
                if (!no_wmma_li && hsk == 128u && nh <= 16u && nb_tokens >= 16u && n_kv >= 16u) {
                    if (kfd_w12_idx_enabled() && nh >= 1u && nh <= 4u) {
                        const uint32_t gy = grid_for(nb_tokens, 64u);
                        const uint32_t n_kv_tiles = grid_for(n_kv, 128u);
                        const uint32_t min_wgs = (nh <= 2u) ? 80u : 40u;
                        uint32_t gx = (min_wgs + gy * n_streams - 1u) / (gy * n_streams);
                        if (gx < 1u) gx = 1u;
                        if (gy * n_streams > min_wgs && n_kv_tiles >= 4u) {
                            uint32_t best_gx = 1u;
                            uint32_t best_waste = 40u;
                            for (uint32_t c = 2u; c <= 5u && c <= n_kv_tiles; ++c) {
                                uint32_t w_rem = (c * gy * n_streams) % 40u;
                                uint32_t waste = (w_rem == 0u) ? 0u : (40u - w_rem);
                                if (waste < best_waste) { best_waste = waste; best_gx = c; }
                            }
                            gx = best_gx;
                        }
                        if (gx > n_kv_tiles) gx = n_kv_tiles;
                        args.u32(gx);
                        const char* lk = (nh <= 2u) ? "k_w12_li_h128_nh2_f32" : "k_w12_li_h128_nh4_f32";
                        return launch_args_static(runtime, lk, gx, gy, n_streams, 256, 1, 1, args);
                    }
                    return launch_args(runtime, kfd_w8a_idx_enabled() ? "k_w8a_lightning_indexer_wmma_h128_f32" : "k_lightning_indexer_wmma_h128_f32",
                                       grid_for(n_kv, 64), grid_for(nb_tokens, 128), n_streams, 256, 1, 1, args);
                }
                if (!no_wmma_li && nb_tokens >= 8u && n_kv >= 16u && hsk >= 16u) {
                    return launch_args(runtime, "k_lightning_indexer_wmma_f32",
                                       grid_for(n_kv, 64), grid_for(nb_tokens, 64), n_streams, 128, 1, 1, args);
                }
                if (kfd_w12_idx_enabled() && hsk == 128u && nh >= 1u && nh <= 4u) {
                    return launch_args_static(runtime, "k_w12_li_dec_h128_nh4_f32",
                                              grid_for(n_kv, 32u), nb_tokens, n_streams, 256, 1, 1, args);
                }
                if ((hsk & 3u) == 0 && nh * hsk <= 2048u && nh <= 64u) {
                    return launch_args(runtime, "k_lightning_indexer_dec_f32",
                                       grid_for(n_kv, 8), nb_tokens, n_streams, 256, 1, 1, args);
                }
            }
            return launch_args(runtime, name.c_str(),
                               static_cast<uint32_t>(static_cast<uint64_t>(n_kv) * nb_tokens * n_streams),
                               1, 1, 32, 1, 1, args);
        }
        case GGML_OP_DSV4_HC_COMB: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->src[2]->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.f32(op_f32(node, 0)); args.i32(op_i32(node, 1));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src1->nb[0]); args.u64(node->src[2]->nb[0]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]);
            return launch_args(runtime, "k_dsv4_hc_comb",
                               grid_for(static_cast<uint64_t>(src0->ne[1]), 32), 1, 1, 32, 1, 1, args);
        }
        case GGML_OP_DSV4_HC_PRE: {
            const uint32_t n_embd = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(src0->ne[2]);
            const uint32_t gated = op_i32(node, 1) != 0 ? 1u : 0u;
            if (src0->type == GGML_TYPE_F32 && (n_embd & 3u) == 0 &&
                src0->nb[0] == 4u && node->nb[0] == 4u && aligned16(src0->data) && aligned16(node->data) &&
                ((src0->nb[1] | src0->nb[2] | node->nb[1]) & 15u) == 0 &&
                (!gated || (src1->nb[0] == 4u && aligned16(src1->data) && ((src1->nb[1] | src1->nb[2]) & 15u) == 0))) {
                const uint32_t bx = (nt <= 8u) ? 32u : 256u;
                ArgBuf vargs;
                vargs.ptr(src0->data); vargs.ptr(src1->data); vargs.ptr(node->data);
                vargs.u32(n_embd); vargs.u32(hc); vargs.u32(nt); vargs.u32(bx);
                vargs.f32(op_f32(node, 0)); vargs.u32(gated);
                vargs.u64(src0->nb[1]); vargs.u64(src0->nb[2]);
                vargs.u64(src1->nb[0]); vargs.u64(src1->nb[1]); vargs.u64(src1->nb[2]);
                vargs.u64(node->nb[1]);
                return launch_args(runtime, "k_dsv4_hc_pre_f32_v4",
                                   grid_for(n_embd >> 2, bx), nt, 1, bx, 1, 1, vargs);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(n_embd); args.u32(hc); args.u32(nt);
            args.f32(op_f32(node, 0)); args.u32(op_i32(node, 1) != 0 ? 1u : 0u);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]);
            args.u64(node->nb[0]); args.u64(node->nb[1]);
            return launch_args(runtime, "k_dsv4_hc_pre",
                               grid_for(static_cast<uint64_t>(n_embd) * nt, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_DSV4_HC_POST: {
            const ggml_tensor* residual = src1;
            const ggml_tensor* post = node->src[2];
            const ggml_tensor* comb = node->src[3];
            const uint32_t n_embd = static_cast<uint32_t>(src0->ne[0]);
            const uint32_t nt = static_cast<uint32_t>(src0->ne[1]);
            const uint32_t hc = static_cast<uint32_t>(residual->ne[1]);
            if (src0->type == GGML_TYPE_F32 && (n_embd & 3u) == 0 &&
                src0->nb[0] == 4u && residual->nb[0] == 4u && node->nb[0] == 4u &&
                aligned16(src0->data) && aligned16(residual->data) && aligned16(node->data) &&
                ((src0->nb[1] | residual->nb[1] | residual->nb[2] | node->nb[1] | node->nb[2]) & 15u) == 0) {
                if (kfd_w12_hcp_enabled() && !comb && hc == 4u) {
                    ArgBuf wargs;
                    wargs.ptr(src0->data); wargs.ptr(residual->data); wargs.ptr(post->data); wargs.ptr(node->data);
                    wargs.u32(n_embd); wargs.u32(nt);
                    wargs.u64(src0->nb[1]); wargs.u64(residual->nb[1]); wargs.u64(residual->nb[2]);
                    wargs.u64(post->nb[0]); wargs.u64(post->nb[1]);
                    wargs.u64(node->nb[1]); wargs.u64(node->nb[2]);
                    if (nt <= 8u) {
                        return launch_args(runtime, "k_w12_dsv4_hc_post_hc4_small_f32",
                                           grid_for(n_embd >> 2, 32u), nt, 1, 32u, 1, 1, wargs);
                    }
                    const uint64_t total_bytes = static_cast<uint64_t>(n_embd) * nt * (1u + 2u * hc) * 4u;
                    const bool use_nt = (total_bytes > (30ULL << 20));
                    return launch_args(runtime, use_nt ? "k_w12_dsv4_hc_post_hc4_f32_nt" : "k_w12_dsv4_hc_post_hc4_f32",
                                       grid_for(n_embd >> 2, 512u), nt, 1, 256u, 1, 1, wargs);
                }
                const uint32_t bx = (nt <= 8u) ? 32u : 256u;
                ArgBuf vargs;
                vargs.ptr(src0->data); vargs.ptr(residual->data); vargs.ptr(post->data);
                vargs.ptr(comb ? comb->data : post->data); vargs.ptr(node->data);
                vargs.u32(n_embd); vargs.u32(hc); vargs.u32(nt); vargs.u32(bx); vargs.u32(comb ? 1u : 0u);
                vargs.u64(src0->nb[1]); vargs.u64(residual->nb[1]); vargs.u64(residual->nb[2]);
                vargs.u64(post->nb[0]); vargs.u64(post->nb[1]);
                vargs.u64(comb ? comb->nb[0] : 0); vargs.u64(comb ? comb->nb[1] : 0); vargs.u64(comb ? comb->nb[2] : 0);
                vargs.u64(node->nb[1]); vargs.u64(node->nb[2]);
                return launch_args(runtime, "k_dsv4_hc_post_f32_v4",
                                   grid_for(n_embd >> 2, bx), nt, 1, bx, 1, 1, vargs);
            }
            const void* dummy = src0->data;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(residual->data); args.ptr(post->data);
            args.ptr(comb ? comb->data : dummy); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(type_code(src0->type)));
            args.u32(n_embd); args.u32(hc); args.u32(nt); args.u32(comb ? 1u : 0u);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]);
            args.u64(residual->nb[0]); args.u64(residual->nb[1]); args.u64(residual->nb[2]);
            args.u64(post->nb[0]); args.u64(post->nb[1]);
            args.u64(comb ? comb->nb[0] : 0); args.u64(comb ? comb->nb[1] : 0); args.u64(comb ? comb->nb[2] : 0);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]);
            return launch_args(runtime, "k_dsv4_hc_post",
                               grid_for(static_cast<uint64_t>(n_embd) * hc * nt, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_TOP_K_MASK: {
            const ggml_tensor* mask = src0;
            const ggml_tensor* top_k = src1;
            const ggml_tensor* score = node->src[2];
            const ggml_tensor* blocks = node->src[3];
            const ggml_tensor* extra = node->src[4];
            const void* dummy = mask->data;
            const uint32_t n_blk = blocks ? static_cast<uint32_t>(blocks->ne[0]) : 1u;
            uint32_t n_pick;
            if (blocks) n_pick = static_cast<uint32_t>(blocks->ne[1]);
            else if (score) n_pick = static_cast<uint32_t>(score->ne[0]);
            else n_pick = static_cast<uint32_t>(mask->ne[0]);
            const uint32_t n_kv_u = static_cast<uint32_t>(mask->ne[0]);
            const uint64_t n_rows_tk = static_cast<uint64_t>(ne1) * ne2 * ne3;
            const bool fast_tkm = !blocks && !extra && top_k->nb[0] == 4u &&
                (!score || (score->nb[0] == 4u && aligned16(score->data) && ((score->nb[1] | score->nb[2] | score->nb[3]) & 15u) == 0)) &&
                (mask->type == GGML_TYPE_F16 || (aligned16(node->data) && ((node->nb[1] | node->nb[2] | node->nb[3]) & 15u) == 0));
            if (fast_tkm && n_kv_u <= 131072u) {
                if (kfd_w12_idx_enabled() && n_rows_tk > 4u) {
                    uint32_t kv_splits = 1u;
                    if (n_rows_tk <= 4u && n_kv_u >= 2048u) kv_splits = 8u;
                    else if (n_rows_tk <= 16u && n_kv_u >= 2048u) kv_splits = 4u;
                    while ((n_kv_u + kv_splits - 1u) / kv_splits > 32768u) kv_splits *= 2u;
                    const uint32_t chunk_kv = (((n_kv_u + kv_splits - 1u) / kv_splits) + 31u) & ~31u;
                    const uint32_t gy = (n_kv_u + chunk_kv - 1u) / chunk_kv;
                    const uint64_t elem_b = (mask->type == GGML_TYPE_F16) ? 2ULL : 4ULL;
                    const uint64_t m_rows = static_cast<uint64_t>(mask->ne[1]) * mask->ne[2] * mask->ne[3];
                    const uint64_t foot_b = (m_rows * n_kv_u * elem_b)
                                          + (n_rows_tk * n_kv_u * elem_b)
                                          + (n_rows_tk * static_cast<uint64_t>(top_k->ne[0]) * 4ULL)
                                          + (score ? (n_rows_tk * n_pick * 4ULL) : 0ULL);
                    const uint32_t use_nt_dst = (foot_b > (28ULL << 20)) ? 1u : 0u;
                    ArgBuf fa;
                    fa.ptr(mask->data); fa.ptr(top_k->data); fa.ptr(score ? score->data : dummy); fa.ptr(node->data);
                    fa.u32(mask->type == GGML_TYPE_F16 ? 1u : 0u);
                    fa.u32(n_kv_u); fa.u32(chunk_kv);
                    fa.u32(ne1); fa.u32(ne2); fa.u32(ne3);
                    fa.u32(static_cast<uint32_t>(mask->ne[1])); fa.u32(static_cast<uint32_t>(mask->ne[2]));
                    fa.u32(static_cast<uint32_t>(mask->ne[3]));
                    fa.u32(static_cast<uint32_t>(top_k->ne[0])); fa.u32(n_pick);
                    fa.u32(score ? 1u : 0u); fa.u32(use_nt_dst);
                    fa.u64(mask->nb[1]); fa.u64(mask->nb[2]); fa.u64(mask->nb[3]);
                    fa.u64(node->nb[1]); fa.u64(node->nb[2]); fa.u64(node->nb[3]);
                    fa.u64(top_k->nb[1]); fa.u64(top_k->nb[2]); fa.u64(top_k->nb[3]);
                    fa.u64(score ? score->nb[1] : 0); fa.u64(score ? score->nb[2] : 0); fa.u64(score ? score->nb[3] : 0);
                    return launch_args_static(runtime, "k_w12_top_k_mask_fast",
                                              static_cast<uint32_t>(n_rows_tk), gy, 1, 256, 1, 1, fa);
                }
                const bool use_w8a_tkm = kfd_w8a_idx_enabled() && (n_rows_tk >= 8u);
                uint32_t kv_splits = 1u;
                if (use_w8a_tkm && n_rows_tk <= 4u && n_kv_u >= 4096u) kv_splits = 32u;
                else if (n_rows_tk <= 4u && n_kv_u >= 2048u) kv_splits = 8u;
                else if (n_rows_tk <= 16u && n_kv_u >= 2048u) kv_splits = 4u;
                while ((n_kv_u + kv_splits - 1u) / kv_splits > 32768u) kv_splits *= 2u;
                const uint32_t chunk_kv = (((n_kv_u + kv_splits - 1u) / kv_splits) + 31u) & ~31u;
                const uint32_t gy = (n_kv_u + chunk_kv - 1u) / chunk_kv;
                ArgBuf fa;
                fa.ptr(mask->data); fa.ptr(top_k->data); fa.ptr(score ? score->data : dummy); fa.ptr(node->data);
                fa.u32(mask->type == GGML_TYPE_F16 ? 1u : 0u);
                fa.u32(n_kv_u); fa.u32(chunk_kv);
                fa.u32(ne1); fa.u32(ne2); fa.u32(ne3);
                fa.u32(static_cast<uint32_t>(mask->ne[1])); fa.u32(static_cast<uint32_t>(mask->ne[2]));
                fa.u32(static_cast<uint32_t>(mask->ne[3]));
                fa.u32(static_cast<uint32_t>(top_k->ne[0])); fa.u32(n_pick);
                fa.u32(score ? 1u : 0u);
                if (use_w8a_tkm) fa.u32((n_rows_tk >= 16u) ? 1u : 0u);
                fa.u64(mask->nb[1]); fa.u64(mask->nb[2]); fa.u64(mask->nb[3]);
                fa.u64(node->nb[1]); fa.u64(node->nb[2]); fa.u64(node->nb[3]);
                fa.u64(top_k->nb[1]); fa.u64(top_k->nb[2]); fa.u64(top_k->nb[3]);
                fa.u64(score ? score->nb[1] : 0); fa.u64(score ? score->nb[2] : 0); fa.u64(score ? score->nb[3] : 0);
                return launch_args(runtime, use_w8a_tkm ? "k_w8a_top_k_mask_fast" : "k_top_k_mask_fast",
                                   static_cast<uint32_t>(n_rows_tk), gy, 1, 256, 1, 1, fa);
            }
            ArgBuf args;
            args.ptr(mask->data); args.ptr(top_k->data); args.ptr(score ? score->data : dummy);
            args.ptr(blocks ? blocks->data : dummy); args.ptr(extra ? extra->data : dummy); args.ptr(node->data);
            args.u32(mask->type == GGML_TYPE_F16 ? 1u : 0u);
            args.u32(static_cast<uint32_t>(mask->ne[0]));
            args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(mask->ne[1])); args.u32(static_cast<uint32_t>(mask->ne[2]));
            args.u32(static_cast<uint32_t>(mask->ne[3]));
            args.u32(static_cast<uint32_t>(top_k->ne[0]));
            args.u32(n_blk); args.u32(n_pick);
            args.u32(extra ? static_cast<uint32_t>(extra->ne[0]) : 0u);
            args.u32(score ? 1u : 0u); args.u32(blocks ? 1u : 0u); args.u32(extra ? 1u : 0u);
            args.u64(mask->nb[1]); args.u64(mask->nb[2]); args.u64(mask->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            args.u64(top_k->nb[0]); args.u64(top_k->nb[1]); args.u64(top_k->nb[2]); args.u64(top_k->nb[3]);
            args.u64(score ? score->nb[0] : 0); args.u64(score ? score->nb[1] : 0);
            args.u64(score ? score->nb[2] : 0); args.u64(score ? score->nb[3] : 0);
            args.u64(blocks ? blocks->nb[0] : 0); args.u64(blocks ? blocks->nb[1] : 0);
            args.u64(extra ? extra->nb[0] : 0); args.u64(extra ? extra->nb[1] : 0);
            args.u64(extra ? extra->nb[2] : 0); args.u64(extra ? extra->nb[3] : 0);
            return launch_args(runtime, "k_top_k_mask",
                               static_cast<uint32_t>(static_cast<uint64_t>(ne1) * ne2 * ne3), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CUSTOM: {
            struct CustomParams { void* fun; int32_t n_tasks; void* userdata; };
            CustomParams cp{};
            std::memcpy(&cp, node->op_params, sizeof(cp));
            if (cp.fun != nullptr || cp.userdata == nullptr) return false;
            const char* id = static_cast<const char*>(cp.userdata);
            if (std::strcmp(id, "ggml_internal_saxpy") == 0) {
                const uint32_t n = static_cast<uint32_t>(total);
                ArgBuf args;
                args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
                args.f32(op_f32(node, 8)); args.u32(n);
                return launch_args(runtime, "k_saxpy", grid_for(n, 256), 1, 1, 256, 1, 1, args);
            }
            if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                const ggml_tensor* top_k = src0;
                const ggml_tensor* score = src1;
                const ggml_tensor* blocks = node->src[2];
                const ggml_tensor* extra = node->src[3];
                const void* dummy = top_k->data;
                const int32_t n_kv = op_i32(node, 8);
                const int32_t n_group = op_i32(node, 9);
                const uint32_t n_blk = blocks ? static_cast<uint32_t>(blocks->ne[0]) : 1u;
                uint32_t n_pick;
                if (blocks) n_pick = static_cast<uint32_t>(blocks->ne[1]);
                else if (score) n_pick = static_cast<uint32_t>(score->ne[0]);
                else n_pick = static_cast<uint32_t>(n_kv);
                const uint32_t n_extra = extra ? static_cast<uint32_t>(extra->ne[0]) : 0u;
                uint32_t dtype = 0;
                uint32_t is_list = 0;
                if (node->type == GGML_TYPE_I32) { dtype = 3; is_list = 1; }
                else if (node->type == GGML_TYPE_F16) dtype = 1;
                ArgBuf args;
                args.ptr(top_k->data); args.ptr(score ? score->data : dummy);
                args.ptr(blocks ? blocks->data : dummy); args.ptr(extra ? extra->data : dummy);
                args.ptr(node->data);
                args.u32(dtype); args.u32(static_cast<uint32_t>(node->ne[0]));
                args.u32(ne1); args.u32(ne2); args.u32(ne3);
                args.u32(static_cast<uint32_t>(top_k->ne[0]));
                if (n_group > 1) args.u32(static_cast<uint32_t>(top_k->ne[1]));
                args.u32(static_cast<uint32_t>(n_kv));
                if (n_group > 1) args.u32(static_cast<uint32_t>(n_group));
                args.u32(n_blk); args.u32(n_pick); args.u32(n_extra);
                args.u32(score ? 1u : 0u); args.u32(blocks ? 1u : 0u); args.u32(extra ? 1u : 0u);
                args.u32(is_list);
                args.u64(top_k->nb[0]); args.u64(top_k->nb[1]); args.u64(top_k->nb[2]); args.u64(top_k->nb[3]);
                args.u64(score ? score->nb[0] : 0); args.u64(score ? score->nb[1] : 0);
                args.u64(score ? score->nb[2] : 0); args.u64(score ? score->nb[3] : 0);
                args.u64(blocks ? blocks->nb[0] : 0); args.u64(blocks ? blocks->nb[1] : 0);
                args.u64(extra ? extra->nb[0] : 0); args.u64(extra ? extra->nb[1] : 0);
                args.u64(extra ? extra->nb[2] : 0); args.u64(extra ? extra->nb[3] : 0);
                args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
                if (n_group <= 1) {
                    const uint64_t grid = static_cast<uint64_t>(ne1) * ne2 * ne3;
                    return launch_args(runtime, "k_top_k_rows_single", static_cast<uint32_t>(grid), 1, 1, 256, 1, 1, args);
                } else {
                    const uint64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
                    const uint64_t grid = n_grp1 * ne2 * ne3;
                    if (kfd_w12_idx_enabled() && n_group <= 32) {
                        const char* gk;
                        if (n_group <= 16) {
                            gk = (n_pick <= 8192u) ? "k_w12_top_k_rows_grouped_g16_8k" : "k_w12_top_k_rows_grouped_g16_16k";
                        } else {
                            gk = (n_pick <= 4096u) ? "k_w12_top_k_rows_grouped_g32_4k" : "k_w12_top_k_rows_grouped_g32_8k";
                        }
                        return launch_args_static(runtime, gk, static_cast<uint32_t>(grid), 1, 1, 256, 1, 1, args);
                    }
                    return launch_args(runtime, "k_top_k_rows_grouped", static_cast<uint32_t>(grid), 1, 1, 256, 1, 1, args);
                }
            }
            return false;
        }
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(src0->ne[0]));
            args.u32(static_cast<uint32_t>(src0->ne[1]));
            args.u32(static_cast<uint32_t>(src0->ne[2]));
            args.u32(static_cast<uint32_t>(src0->ne[3]));
            args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            return launch_args(runtime, "k_cross_entropy_loss_f32", 1, 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
            const ggml_tensor* logits = src1;
            const ggml_tensor* labels = node->src[2];
            const uint32_t rows = ne1 * ne2 * ne3;
            if (rows == 0) return true;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(logits->data); args.ptr(labels->data); args.ptr(node->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(logits->nb[1]); args.u64(logits->nb[2]); args.u64(logits->nb[3]);
            args.u64(labels->nb[1]); args.u64(labels->nb[2]); args.u64(labels->nb[3]);
            args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_cross_entropy_loss_back_f32", rows, 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_OPT_STEP_ADAMW: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* m = node->src[2];
            const ggml_tensor* v = node->src[3];
            const ggml_tensor* params = node->src[4];
            if (total == 0) return true;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(grad) &&
                ggml_is_contiguous(m) && ggml_is_contiguous(v) &&
                (total & 3u) == 0 && (total >> 2) <= 0xffffffffULL &&
                aligned16(src0->data) && aligned16(grad->data) && aligned16(m->data) && aligned16(v->data)) {
                const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                ArgBuf vargs;
                vargs.ptr(src0->data); vargs.ptr(grad->data); vargs.ptr(m->data); vargs.ptr(v->data);
                vargs.ptr(params->data); vargs.u32(n4);
                return launch_args(runtime, "k_opt_step_adamw_f32_v4", grid_for(n4, 256), 1, 1, 256, 1, 1, vargs);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(grad->data); args.ptr(m->data); args.ptr(v->data);
            args.ptr(params->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_opt_step_adamw_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_OPT_STEP_SGD: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* params = node->src[2];
            if (total == 0) return true;
            if (ggml_is_contiguous(src0) && ggml_is_contiguous(grad) &&
                (total & 3u) == 0 && (total >> 2) <= 0xffffffffULL &&
                aligned16(src0->data) && aligned16(grad->data)) {
                const uint32_t n4 = static_cast<uint32_t>(total >> 2);
                ArgBuf vargs;
                vargs.ptr(src0->data); vargs.ptr(grad->data); vargs.ptr(params->data); vargs.u32(n4);
                return launch_args(runtime, "k_opt_step_sgd_f32_v4", grid_for(n4, 256), 1, 1, 256, 1, 1, vargs);
            }
            ArgBuf args;
            args.ptr(src0->data); args.ptr(grad->data); args.ptr(params->data);
            args.u32(ne0); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            return launch_args(runtime, "k_opt_step_sgd_f32", grid_for(total, 256), 1, 1, 256, 1, 1, args);
        }
        case GGML_OP_CONCAT: {
            const int dim = op_i32(node, 0);
            const bool quant = ggml_is_quantized(src0->type);
            const uint32_t blk = quant ? static_cast<uint32_t>(ggml_blck_size(src0->type)) : 1u;
            const uint32_t d_ne0_units = quant ? static_cast<uint32_t>(ne0 / blk) : ne0;
            const uint32_t split_at = dim == 0
                ? (quant ? static_cast<uint32_t>(src0->ne[0] / blk) : static_cast<uint32_t>(src0->ne[0]))
                : static_cast<uint32_t>(src0->ne[dim]);
            const uint32_t es = static_cast<uint32_t>(ggml_type_size(src0->type));
            if (!quant && es == 4u && dim == 0 && node->nb[0] == 4u &&
                src1->nb[1] == 4u && src1->nb[0] > 4u && ne1 > 1u &&
                ((reinterpret_cast<uintptr_t>(src0->data) | reinterpret_cast<uintptr_t>(src1->data) | reinterpret_cast<uintptr_t>(node->data)) & 3u) == 0 &&
                ((src0->nb[0] | src0->nb[1] | src0->nb[2] | src0->nb[3] |
                  src1->nb[0] | src1->nb[2] | src1->nb[3] |
                  node->nb[1] | node->nb[2] | node->nb[3]) & 3u) == 0) {
                const uint64_t gz = static_cast<uint64_t>(ne2) * ne3;
                if (gz > 0 && gz <= 0xffffffffULL) {
                    ArgBuf targs;
                    targs.ptr(src0->data); targs.ptr(src1->data); targs.ptr(node->data);
                    targs.u32(split_at); targs.u32(d_ne0_units); targs.u32(ne1); targs.u32(ne2); targs.u32(ne3);
                    targs.u64(src0->nb[0]); targs.u64(src0->nb[1]); targs.u64(src0->nb[2]); targs.u64(src0->nb[3]);
                    targs.u64(src1->nb[0]); targs.u64(src1->nb[2]); targs.u64(src1->nb[3]);
                    targs.u64(node->nb[1]); targs.u64(node->nb[2]); targs.u64(node->nb[3]);
                    if (d_ne0_units <= 8u) {
                        return launch_args(runtime, "k_concat_dim0_small_u32",
                                           grid_for(ne1, 256), 1, static_cast<uint32_t>(gz),
                                           256, 1, 1, targs);
                    }
                    return launch_args(runtime, "k_concat_dim0_trans_u32",
                                       (ne1 + 31u) / 32u, (d_ne0_units + 31u) / 32u, static_cast<uint32_t>(gz),
                                       256, 1, 1, targs);
                }
            }
            if (!quant && (es == 4u || es == 2u) &&
                src0->nb[0] == es && src1->nb[0] == es && node->nb[0] == es) {
                const uintptr_t p0 = reinterpret_cast<uintptr_t>(src0->data);
                const uintptr_t p1 = reinterpret_cast<uintptr_t>(src1->data);
                const uintptr_t pd = reinterpret_cast<uintptr_t>(node->data);
                const uint64_t rows = static_cast<uint64_t>(ne1) * ne2 * ne3;
                if (((p0 | p1 | pd) & (es - 1u)) == 0 && rows > 0 && rows <= 0xffffffffULL &&
                    ((src0->nb[1] | src0->nb[2] | src0->nb[3] |
                      src1->nb[1] | src1->nb[2] | src1->nb[3] |
                      node->nb[1] | node->nb[2] | node->nb[3]) & (es - 1u)) == 0) {
                    ArgBuf cargs;
                    cargs.ptr(src0->data); cargs.ptr(src1->data); cargs.ptr(node->data);
                    cargs.u32(static_cast<uint32_t>(dim));
                    cargs.u32(split_at);
                    cargs.u32(d_ne0_units); cargs.u32(ne1); cargs.u32(ne2); cargs.u32(ne3);
                    cargs.u64(src0->nb[1]); cargs.u64(src0->nb[2]); cargs.u64(src0->nb[3]);
                    cargs.u64(src1->nb[1]); cargs.u64(src1->nb[2]); cargs.u64(src1->nb[3]);
                    cargs.u64(node->nb[1]); cargs.u64(node->nb[2]); cargs.u64(node->nb[3]);
                    return launch_args(runtime, es == 4u ? "k_concat_contig0_u32" : "k_concat_contig0_u16",
                                       grid_for(d_ne0_units, 256), static_cast<uint32_t>(rows), 1, 256, 1, 1, cargs);
                }
            }
            const uint64_t total_units = static_cast<uint64_t>(d_ne0_units) * ne1 * ne2 * ne3;
            ArgBuf args;
            args.ptr(src0->data); args.ptr(src1->data); args.ptr(node->data);
            args.u32(static_cast<uint32_t>(dim));
            args.u32(split_at);
            args.u32(d_ne0_units); args.u32(ne1); args.u32(ne2); args.u32(ne3);
            args.u32(static_cast<uint32_t>(ggml_type_size(src0->type)));
            args.u64(src0->nb[0]); args.u64(src0->nb[1]); args.u64(src0->nb[2]); args.u64(src0->nb[3]);
            args.u64(src1->nb[0]); args.u64(src1->nb[1]); args.u64(src1->nb[2]); args.u64(src1->nb[3]);
            args.u64(node->nb[0]); args.u64(node->nb[1]); args.u64(node->nb[2]); args.u64(node->nb[3]);
            return launch_args(runtime, "k_concat_raw", grid_for(total_units, 256), 1, 1, 256, 1, 1, args);
        }
        default:
            return false;
    }
}

ggml_status backend_graph_compute(ggml_backend_t backend, ggml_cgraph* cgraph) {
    KfdBackend* ctx = backend_from(backend);
    if (!ctx || !ctx->registry || !cgraph) return GGML_STATUS_FAILED;
    if (!ctx->registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", ctx->registry->error.c_str());
        return GGML_STATUS_FAILED;
    }
    KfdRuntime& runtime = ctx->registry->runtime;
    KfdRuntime::BatchGuard batch_guard(runtime);
    static const bool kfd_timing = std::getenv("GGML_KFD_TIMING") != nullptr;
    static const char* kfd_ts_env = std::getenv("GGML_KFD_TS");
    static const int kfd_ts_target = kfd_ts_env ? (std::atoi(kfd_ts_env) > 1 ? std::atoi(kfd_ts_env) : 4) : -1;
    static int ts_graph_num = 0;
    static KfdAllocation ts_alloc{};
    static std::vector<TsRec> ts_recs;
    const bool do_ts = (kfd_ts_target >= 0) && (ts_graph_num == kfd_ts_target);
    ++ts_graph_num;
    if (do_ts) {
        if (!ts_alloc.va) ts_alloc = runtime.alloc(8192u * 8u, true);
        ts_recs.clear(); ts_recs.reserve(4096);
        g_ts_recs = &ts_recs; g_ts_va = ts_alloc.va; g_ts_idx = 0u;
    }
    const auto t_enter = (kfd_timing || do_ts) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    static auto t_last_exit = std::chrono::steady_clock::now();
    uint32_t stat_barriers = 0u;
    uint32_t stat_flush_barriers = 0u;
    uint32_t stat_fuse[40] = {};
    uint32_t stat_op[128] = {};
    // Host-side tensor writes may have modified GTT memory.
    if (!runtime.mark_host_written()) {
        std::fprintf(stderr, "ggml-kfd: cache invalidation failed: %s\n", runtime.last_error().c_str());
        return GGML_STATUS_FAILED;
    }

    static const bool strict_barrier = std::getenv("GGML_KFD_STRICT_BARRIER") != nullptr;
    static const bool no_sched = std::getenv("GGML_KFD_NO_SCHED") != nullptr;
    static const bool kfd_trace = std::getenv("GGML_KFD_TRACE") != nullptr;
    if (__builtin_expect(kfd_trace, 0)) std::fprintf(stderr, "[kfd] graph nodes=%d\n", cgraph->n_nodes);

    struct TypeMetaCache {
        uint16_t blk[64];
        uint16_t sz[64];
        TypeMetaCache() {
            for (int t = 0; t < 64; ++t) {
                if (t < GGML_TYPE_COUNT) {
                    blk[t] = static_cast<uint16_t>(ggml_blck_size(static_cast<ggml_type>(t)));
                    sz[t]  = static_cast<uint16_t>(ggml_type_size(static_cast<ggml_type>(t)));
                } else {
                    blk[t] = 1; sz[t] = 0;
                }
            }
        }
    };
    static const TypeMetaCache tmeta;

    struct MemRange { uintptr_t lo; uintptr_t hi; };
    auto tensor_range = [](const ggml_tensor* t) -> MemRange {
        if (!t || !t->data) return {0, 0};
        const uintptr_t lo = reinterpret_cast<uintptr_t>(t->data);
        const int ti = static_cast<int>(t->type);
        const size_t blk = (ti >= 0 && ti < 64) ? tmeta.blk[ti] : static_cast<size_t>(ggml_blck_size(t->type));
        const size_t ts  = (ti >= 0 && ti < 64) ? tmeta.sz[ti]  : ggml_type_size(t->type);
        size_t span = ts;
        if (__builtin_expect(t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0, 1)) {
            const size_t n0 = static_cast<size_t>(t->ne[0]);
            const size_t nb0_steps = (blk == 1u) ? n0 : ((n0 + blk - 1u) / blk);
            span += (nb0_steps > 0 ? nb0_steps - 1u : 0u) * t->nb[0];
            span += static_cast<size_t>(t->ne[1] - 1) * t->nb[1];
            span += static_cast<size_t>(t->ne[2] - 1) * t->nb[2];
            span += static_cast<size_t>(t->ne[3] - 1) * t->nb[3];
        }
        return {lo, lo + span};
    };
    auto ranges_overlap = [](const MemRange& a, const MemRange& b) -> bool {
        return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
    };

    // Reset B-pack cache at graph start (host may have written tensors)
    ctx->registry->invalidate_caches();

    // PM4 Ring-Image Graph Replay Cache (2-slot LRU, exact full-graph metadata validation)
    static const bool no_replay = std::getenv("GGML_KFD_NO_REPLAY") != nullptr;
    const bool allow_replay = !no_replay && !do_ts && !kfd_trace && !strict_barrier && !kfd_profile_enabled();
    struct MetaSnap {
        uint8_t op;
        uint8_t type;
        uint16_t flags;
        uint32_t src_mask;
        const void* data;
        const void* view_src_data;
    };
    struct ComputeSnap {
        int32_t node_idx;
        int32_t _pad;
        int64_t ne[4];
        size_t nb[4];
        int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    };
    struct SrcSnap {
        const void* data;
        uint8_t type;
        uint8_t slot;
        uint16_t _pad;
        int32_t _pad2;
        int64_t ne[4];
        size_t nb[4];
    };
    struct CachedGraph {
        bool valid = false;
        int n_nodes = 0;
        const KfdRegistry* reg_ptr = nullptr;
        uint64_t lru = 0;
        uint64_t scratch_va = 0;
        uint64_t moe_va = 0;
        uint64_t pack_va[KfdRegistry::kPackSlots] = {};
        uint64_t zip_epoch = 0;
        uint64_t karg_gen = 0;
        uint32_t stat_bars = 0;
        uint32_t stat_fbars = 0;
        std::vector<MetaSnap> meta;
        std::vector<ComputeSnap> comp;
        std::vector<SrcSnap> srcs;
        std::vector<uint32_t> pm4;
        std::vector<uint8_t> karg;
    };
    static thread_local CachedGraph replay_cache[2];
    static thread_local uint64_t replay_lru = 0;

    auto match_cached_graph = [&](const CachedGraph& cg) -> bool {
        if (!cg.valid || cg.reg_ptr != ctx->registry || cg.n_nodes != cgraph->n_nodes) return false;
        if (cg.scratch_va != ctx->registry->scratch.va || cg.moe_va != ctx->registry->moe_buf.va) return false;
        for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
            if (cg.pack_va[s] != ctx->registry->pack_slots[s].buf.va) return false;
        }
        if (cg.zip_epoch != ctx->registry->zip_epoch) return false;
        const MetaSnap* ms = cg.meta.data();
        const ComputeSnap* cs = cg.comp.data();
        const SrcSnap* ss = cg.srcs.data();
        size_t ci = 0, si = 0;
        const size_t n_comp = cg.comp.size(), n_srcs = cg.srcs.size();
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            const MetaSnap& m = ms[j];
            if (!t) { if (m.op != 0xff) return false; continue; }
            if (m.op != static_cast<uint8_t>(t->op) ||
                m.type != static_cast<uint8_t>(t->type) ||
                m.flags != static_cast<uint16_t>(t->flags & 0xffff) ||
                m.data != t->data ||
                m.view_src_data != (t->view_src ? t->view_src->data : nullptr)) return false;
            if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE) continue;
            if (ci >= n_comp) return false;
            const ComputeSnap& c = cs[ci++];
            if (c.node_idx != j ||
                std::memcmp(c.ne, t->ne, sizeof(c.ne)) != 0 ||
                std::memcmp(c.nb, t->nb, sizeof(c.nb)) != 0 ||
                std::memcmp(c.op_params, t->op_params, sizeof(c.op_params)) != 0) return false;
            uint32_t mask = 0u;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* st = t->src[s];
                if (!st) continue;
                mask |= (1u << s);
                if (si >= n_srcs) return false;
                const SrcSnap& sc = ss[si++];
                if (sc.slot != static_cast<uint8_t>(s) ||
                    sc.data != st->data ||
                    sc.type != static_cast<uint8_t>(st->type) ||
                    std::memcmp(sc.ne, st->ne, sizeof(sc.ne)) != 0 ||
                    std::memcmp(sc.nb, st->nb, sizeof(sc.nb)) != 0) return false;
            }
            if (mask != m.src_mask) return false;
        }
        return ci == n_comp && si == n_srcs;
    };

    if (allow_replay && cgraph->n_nodes >= 4) {
        for (int slot = 0; slot < 2; ++slot) {
            CachedGraph& cg = replay_cache[slot];
            if (match_cached_graph(cg)) {
                uint64_t new_gen = 0;
                if (runtime.replay(cg.pm4, cg.karg, cg.karg_gen, new_gen)) {
                    cg.karg_gen = new_gen;
                    cg.lru = ++replay_lru;
                    const auto t_before_fin_r = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!runtime.finish()) {
                        std::fprintf(stderr, "ggml-kfd: replay finish failed: %s\n", runtime.last_error().c_str());
                        return GGML_STATUS_FAILED;
                    }
                    if (kfd_timing) {
                        const auto t_exit_r = std::chrono::steady_clock::now();
                        double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
                        double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin_r - t_enter).count();
                        double gpu_ms = std::chrono::duration<double, std::milli>(t_exit_r - t_before_fin_r).count();
                        t_last_exit = t_exit_r;
                        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms gpu=%.3fms tot=%.3fms [REPLAY]\n",
                                     cgraph->n_nodes, cg.stat_bars, cg.stat_fbars, out_ms, enc_ms, gpu_ms, out_ms + enc_ms + gpu_ms);
                    }
                    return GGML_STATUS_SUCCESS;
                }
            }
        }
    }

    bool is_prefill_graph = false;
    if (allow_replay && cgraph->n_nodes >= 4) {
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && t->op == GGML_OP_MUL_MAT &&
                (!kfd_w9b_enabled() || op_i32(t, 1) != GGML_HINT_SRC0_IS_HADAMARD) &&
                t->src[1] && t->src[1]->ne[1] >= (kfd_w9a_enabled() ? 9 : 8)) {
                is_prefill_graph = true;
                break;
            }
        }
    }
    static const bool no_mega_gdn_pre = (std::getenv("GGML_KFD_NO_MEGA") != nullptr);
    if (!no_mega_gdn_pre && !is_prefill_graph) {
        ctx->registry->ensure_mega_sync_slot(0);
    }
    if (kfd_w9a_moe_enabled() && !is_prefill_graph && cgraph->n_nodes >= 2) {
        ctx->registry->ensure_moe_buf(4096u);
    }
    // WAVE-7B: Pre-pack HC_UP 4-row interleaved buffers BEFORE begin_capture() so PM4 replay never hangs!
    if (kfd_w7_hc_enabled() && !is_prefill_graph && cgraph->n_nodes >= 2) {
        static thread_local std::vector<MemRange> pre_wr;
        pre_wr.clear();
        bool has_hc_pre = false;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (t && t->op == GGML_OP_DSV4_HC_PRE && op_i32(t, 1) != 0) { has_hc_pre = true; break; }
        }
        if (has_hc_pre) {
            pre_wr.reserve(static_cast<size_t>(cgraph->n_nodes));
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* t = cgraph->nodes[j];
                if (!t) continue;
                const ggml_op op = t->op;
                if (op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW ||
                    op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) continue;
                const MemRange wr = tensor_range(t);
                if (wr.lo < wr.hi) pre_wr.push_back(wr);
                if (op == GGML_OP_SET_ROWS && t->src[2]) {
                    const MemRange wr2 = tensor_range(t->src[2]);
                    if (wr2.lo < wr2.hi) pre_wr.push_back(wr2);
                } else if (op == GGML_OP_SET || op == GGML_OP_ACC ||
                           op == GGML_OP_OPT_STEP_ADAMW || op == GGML_OP_OPT_STEP_SGD) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (t->src[s]) {
                            const MemRange wr2 = tensor_range(t->src[s]);
                            if (wr2.lo < wr2.hi) pre_wr.push_back(wr2);
                        }
                    }
                }
            }
            auto pre_is_written = [&](const ggml_tensor* a) -> bool {
                if (!a || !a->data || a->op != GGML_OP_NONE) return true;
                const MemRange ar = tensor_range(a);
                if (ar.lo >= ar.hi) return true;
                for (const auto& wr : pre_wr) {
                    if (ar.lo < wr.hi && wr.lo < ar.hi) return true;
                }
                return false;
            };
            bool hc_created = false;
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* hn = cgraph->nodes[j];
                if (!hn || hn->op != GGML_OP_DSV4_HC_PRE || op_i32(hn, 1) == 0) continue;
                if (!hn->src[0] || !hn->src[1] || hn->src[0]->ne[1] != 4) continue;
                const ggml_tensor* mm = hn->src[1];
                while (mm && mm->op != GGML_OP_MUL_MAT && mm->view_src) mm = mm->view_src;
                if (!mm || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) continue;
                const ggml_tensor* a = mm->src[0];
                if (a->ne[0] != 256 || a->ne[1] != hn->src[0]->ne[0] * 4) continue;
                const int64_t hc_m = mm->src[1]->ne[1];
                const int64_t hc_mmax = kfd_w9a_hc_enabled() ? 8 : 1;
                if (hc_m < 1 || hc_m > hc_mmax || hn->src[0]->ne[2] != hc_m || a->ne[2] != 1 || a->ne[3] != 1) continue;
                if (a->type != GGML_TYPE_BF16 && a->type != GGML_TYPE_Q8_0) continue;
                if (pre_is_written(a)) continue;
                ctx->registry->ensure_hc_pack(a, hc_created);
            }
            if (hc_created) {
#if defined(__x86_64__) && defined(__AVX2__)
                _mm_sfence();
#endif
                runtime.mark_host_written();
            }
        }
    }

    // Build exact consumer counts for safe universal 2-op fusion (RMS_NORM+MUL, SILU+MUL, MUL_MAT(m=1)+ADD)
    static const bool no_fuse = std::getenv("GGML_KFD_NO_FUSE") != nullptr;
    static const bool no_wmma_f29 = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
    struct UseSlot { const ggml_tensor* key; uint32_t gen; uint32_t cnt; };
    static thread_local std::vector<UseSlot> use_tbl;
    static thread_local uint32_t use_gen = 0;
    static thread_local std::vector<int> next_real_arr;
    static thread_local std::vector<int> real_nodes;
    uint32_t use_mask = 0;
    ggml_backend_buffer_t written_bufs[16];
    uint32_t n_written_bufs = 0u;
    bool written_bufs_overflow = false;
    auto tensor_buf = [](const ggml_tensor* t) -> ggml_backend_buffer_t {
        if (!t) return nullptr;
        while (t->view_src) t = t->view_src;
        return t->buffer;
    };
    auto record_written_buf = [&](const ggml_tensor* t) {
        ggml_backend_buffer_t b = tensor_buf(t);
        if (!b) { written_bufs_overflow = true; return; }
        if (written_bufs_overflow) return;
        for (uint32_t k_ = 0u; k_ < n_written_bufs; ++k_) {
            if (written_bufs[k_] == b) return;
        }
        if (n_written_bufs < 16u) written_bufs[n_written_bufs++] = b;
        else written_bufs_overflow = true;
    };
    auto is_buf_written = [&](const ggml_tensor* t) -> bool {
        if (!t || !t->data) return false;
        if (written_bufs_overflow) return true;
        ggml_backend_buffer_t b = tensor_buf(t);
        if (!b) return true;
        for (uint32_t k_ = 0u; k_ < n_written_bufs; ++k_) {
            if (written_bufs[k_] == b) return true;
        }
        return false;
    };

    const int n_nodes_g = cgraph->n_nodes;
    real_nodes.clear();
    if (static_cast<int>(real_nodes.capacity()) < n_nodes_g) real_nodes.reserve(n_nodes_g);
    next_real_arr.resize(static_cast<size_t>(n_nodes_g));

    if (!no_fuse && n_nodes_g >= 2) {
        size_t need = static_cast<size_t>(n_nodes_g) * 2u + 16u;
        size_t cap = 64u;
        while (cap < need) cap <<= 1;
        if (use_tbl.size() < cap) use_tbl.assign(cap, {nullptr, 0u, 0u});
        use_mask = static_cast<uint32_t>(use_tbl.size() - 1u);
        if (++use_gen == 0u) {
            for (auto& sl : use_tbl) sl.gen = 0u;
            use_gen = 1u;
        }
        auto add_use = [&](const ggml_tensor* k, uint32_t delta) {
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(k) >> 5) * 2654435761u) & use_mask;
            while (use_tbl[h].gen == use_gen && use_tbl[h].key != k) h = (h + 1u) & use_mask;
            if (use_tbl[h].gen != use_gen) { use_tbl[h] = {k, use_gen, delta}; }
            else { use_tbl[h].cnt += delta; }
        };
        for (int j = 0; j < n_nodes_g; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (!t) continue;
            if (t->view_src) add_use(t->view_src, 2u);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = t->src[s];
                if (src && src->op != GGML_OP_NONE) add_use(src, 1u);
            }
            const ggml_op op = t->op;
            if (op != GGML_OP_NONE && op != GGML_OP_RESHAPE && op != GGML_OP_VIEW &&
                op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE &&
                t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
                real_nodes.push_back(j);
                record_written_buf(t);
                if (op == GGML_OP_SET_ROWS || op == GGML_OP_SET || op == GGML_OP_ACC ||
                    op == GGML_OP_OPT_STEP_ADAMW || op == GGML_OP_OPT_STEP_SGD) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (t->src[s]) record_written_buf(t->src[s]);
                    }
                }
            }
        }
    } else {
        for (int j = 0; j < n_nodes_g; ++j) {
            const ggml_tensor* t = cgraph->nodes[j];
            if (!t) continue;
            const ggml_op op = t->op;
            if (op != GGML_OP_NONE && op != GGML_OP_RESHAPE && op != GGML_OP_VIEW &&
                op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE &&
                t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
                real_nodes.push_back(j);
                record_written_buf(t);
                if (op == GGML_OP_SET_ROWS || op == GGML_OP_SET || op == GGML_OP_ACC ||
                    op == GGML_OP_OPT_STEP_ADAMW || op == GGML_OP_OPT_STEP_SGD) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (t->src[s]) record_written_buf(t->src[s]);
                    }
                }
            }
        }
    }
    {
        size_t decode_wbytes = 0;
        size_t small_cached_wbytes = 0;
        size_t gdn_state_bytes = 0;
        size_t kv_active_bytes = 0;
        size_t moe_layer_count = 0;
        size_t moe_one_expert_bytes = 0;
        struct MallCand { const void* ptr; size_t bytes; };
        static thread_local std::vector<MallCand> mall_cands;
        mall_cands.clear();
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
                t->src[1]->ne[1] == 1 && t->src[1]->ne[2] == 1 && t->src[1]->ne[3] == 1) {
                const size_t wb = static_cast<size_t>(t->src[0]->ne[1]) * t->src[0]->nb[1];
                decode_wbytes += wb;
                if (wb < (256ULL << 10)) {
                    small_cached_wbytes += wb;
                } else if (t->src[0]->data && t->src[0]->op == GGML_OP_NONE) {
                    mall_cands.push_back({t->src[0]->data, wb});
                }
            } else if (t->op == GGML_OP_MUL_MAT_ID && t->src[0] && t->src[2] && t->src[2]->ne[1] == 1) {
                const size_t per_exp = static_cast<size_t>(t->src[0]->ne[1]) * t->src[0]->nb[1];
                decode_wbytes += per_exp * static_cast<size_t>(t->src[2]->ne[0]);
                if (t->src[0]->ne[2] > 1) {
                    moe_one_expert_bytes += per_exp;
                    ++moe_layer_count;
                }
            } else if (t->op == GGML_OP_GATED_DELTA_NET && t->src[5]) {
                gdn_state_bytes += ggml_nbytes(t->src[5]);
            } else if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] && t->src[2]) {
                const ggml_tensor* fk = t->src[1];
                const ggml_tensor* fv = t->src[2];
                const ggml_tensor* kv_rows = t->src[5];
                const size_t n_cols = static_cast<size_t>(kv_rows ? kv_rows->ne[0] : fk->ne[1]);
                kv_active_bytes += n_cols * fk->nb[1] * static_cast<size_t>(fk->ne[2] * fk->ne[3])
                                 + n_cols * fv->nb[1] * static_cast<size_t>(fv->ne[2] * fv->ne[3]);
            }
        }
        g_nt_graph_large = (decode_wbytes > (32ULL << 20));
        g_kv_active_bytes = kv_active_bytes;
        static const bool no_gdn_nt = std::getenv("GGML_KFD_NO_GDN_NT") != nullptr;
        g_nt_gdn_large = !no_gdn_nt && (gdn_state_bytes > (24ULL << 20));
        g_mall_pinned_ptrs.clear();
        g_zipf_hot_k = 0;

        if (kfd_nt_enabled() && kfd_mall_pin_enabled() && g_nt_graph_large) {
            const size_t mall_cap = kfd_mall_budget_cap();
            const size_t gdn_res  = g_nt_gdn_large ? 0 : gdn_state_bytes;
            const size_t act_res  = (2ULL << 20);
            size_t avail_mall = 0;
            if (kv_active_bytes <= (24ULL << 20)) {
                const size_t used_ws = gdn_res + kv_active_bytes + act_res + small_cached_wbytes;
                if (mall_cap > used_ws) avail_mall = mall_cap - used_ws;
            }
            // Deduplicate candidates by weight pointer, then Tier-1 greedy knapsack by smallest 100%-hit tensors
            std::sort(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr < b.ptr; });
            mall_cands.erase(std::unique(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) { return a.ptr == b.ptr; }), mall_cands.end());
            std::sort(mall_cands.begin(), mall_cands.end(),
                      [](const MallCand& a, const MallCand& b) {
                          return (a.bytes != b.bytes) ? (a.bytes < b.bytes) : (a.ptr < b.ptr);
                      });
            size_t pinned_bytes = 0;
            for (const auto& c : mall_cands) {
                if (pinned_bytes + c.bytes <= avail_mall) {
                    g_mall_pinned_ptrs.push_back(c.ptr);
                    pinned_bytes += c.bytes;
                }
            }
            std::sort(g_mall_pinned_ptrs.begin(), g_mall_pinned_ptrs.end());

            // Tier-2: Zipf Hot-Expert Selective _nt if leftover MALL budget fits >= 1 hot expert per MoE layer
            const uint32_t zipf_ov = kfd_zipf_hot_k_override();
            if (zipf_ov != UINT32_MAX) {
                g_zipf_hot_k = zipf_ov;
            } else if (avail_mall > pinned_bytes && moe_one_expert_bytes > 0) {
                const size_t rem = avail_mall - pinned_bytes;
                const size_t kh = rem / moe_one_expert_bytes;
                if (kh >= 1) g_zipf_hot_k = static_cast<uint32_t>(std::min<size_t>(kh, 32));
            }
        }
    }
    {
        int prev_r = -1;
        for (int idx_r : real_nodes) {
            if (prev_r >= 0) next_real_arr[prev_r] = idx_r;
            prev_r = idx_r;
        }
        if (prev_r >= 0) next_real_arr[prev_r] = -1;
    }

    // Build exact written byte-ranges for safe read-only weight detection (works even in single-buffer graphs!)
    static thread_local std::vector<MemRange> graph_written_ranges;
    graph_written_ranges.clear();
    auto is_tensor_written = [&](const ggml_tensor* a) -> bool {
        if (!a || !a->data) return true;
        if (a->op != GGML_OP_NONE) return true;
        const MemRange ar = tensor_range(a);
        if (ar.lo >= ar.hi) return true;
        for (const auto& wr : graph_written_ranges) {
            if (ar.lo < wr.hi && wr.lo < ar.hi) return true;
        }
        return false;
    };
    static const bool no_mega_moe_pre = std::getenv("GGML_KFD_NO_MEGA_MOE") != nullptr;
    if (!kfd_zip_disabled()) {
        graph_written_ranges.reserve(real_nodes.size());
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (!t) continue;
            const MemRange wr = tensor_range(t);
            if (wr.lo < wr.hi) graph_written_ranges.push_back(wr);
            if (t->op == GGML_OP_SET_ROWS && t->src[2]) {
                const MemRange wr2 = tensor_range(t->src[2]);
                if (wr2.lo < wr2.hi) graph_written_ranges.push_back(wr2);
            } else if (t->op == GGML_OP_SET || t->op == GGML_OP_ACC ||
                       t->op == GGML_OP_OPT_STEP_ADAMW || t->op == GGML_OP_OPT_STEP_SGD) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (t->src[s]) {
                        const MemRange wr2 = tensor_range(t->src[s]);
                        if (wr2.lo < wr2.hi) graph_written_ranges.push_back(wr2);
                    }
                }
            }
        }
        bool zip_created = false;
        if (!kfd_zip_disabled()) for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            if (!t || t->op != GGML_OP_MUL_MAT) continue;
            const ggml_tensor* a = t->src[0];
            const ggml_tensor* b = t->src[1];
            if (!a || !b || t->src[2] || t->src[3]) continue;
            if (b->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32) continue;
            const int64_t z_mmax = kfd_w9a_enabled() ? 8 : 1;
            if (b->ne[1] < 1 || b->ne[1] > z_mmax || a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) continue;
            if (is_tensor_written(a)) continue;
            if (a->type == GGML_TYPE_BF16) {
                if (!(kfd_w7_hc_enabled() && ctx->registry->find_hc_pack(a) != nullptr)) {
                    ctx->registry->ensure_zip_bf16(a, zip_created);
                }
            } else if (a->type == GGML_TYPE_F32 && !no_mega_moe_pre && a->ne[1] >= 8 && a->ne[1] <= 256) {
                ctx->registry->ensure_f32_router_zip(a, zip_created);
            }
        }
        if (zip_created) {
#if defined(__x86_64__) && defined(__AVX2__)
            _mm_sfence();
#endif
            runtime.mark_host_written();
        }
    }
    if (!no_mega_moe_pre) {
        if (!ctx->registry->mega_moe_sync_buf.va) {
            bool sync_created = false;
            ctx->registry->ensure_mega_moe_sync_slot(0, &sync_created);
            if (sync_created) runtime.mark_host_written();
        }
        if (!ctx->registry->mega_moe_hbuf.va) {
            ctx->registry->ensure_mega_moe_hbuf(65536u);
        }
    }
    const bool do_capture = allow_replay && !is_prefill_graph && cgraph->n_nodes >= 4 && runtime.begin_capture();

    auto get_use_cnt = [&](const ggml_tensor* prod) -> uint32_t {
        if (!prod || use_mask == 0u) return 0u;
        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(prod) >> 5) * 2654435761u) & use_mask;
        while (use_tbl[h].gen == use_gen && use_tbl[h].key != prod) h = (h + 1u) & use_mask;
        return (use_tbl[h].gen == use_gen) ? use_tbl[h].cnt : 0u;
    };
    auto can_skip_producer = [&](const ggml_tensor* prod) -> bool {
        if (no_fuse || !prod || use_mask == 0u) return false;
        if (prod->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
        return get_use_cnt(prod) == 1u;
    };
    auto is_dead_outside = [&](const ggml_tensor* prod, int from_idx, int to_idx) -> bool {
        if (no_fuse || !prod || use_mask == 0u || (prod->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        const uint32_t total_u = get_use_cnt(prod);
        if (total_u == 0u) return false;
        uint32_t inside_u = 0u;
        for (int k_ = from_idx; k_ <= to_idx; ++k_) {
            const ggml_tensor* t_ = cgraph->nodes[k_];
            if (!t_) continue;
            if (t_->view_src == prod) {
                inside_u += 2u;
                if (t_->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
                const uint32_t vu_tot = get_use_cnt(t_);
                uint32_t vu_in = 0u;
                for (int m_ = k_ + 1; m_ <= to_idx; ++m_) {
                    const ggml_tensor* u_ = cgraph->nodes[m_];
                    if (!u_) continue;
                    if (u_->view_src == t_) {
                        if (u_->flags & GGML_TENSOR_FLAG_OUTPUT) return false;
                        const uint32_t wu_tot = get_use_cnt(u_);
                        uint32_t wu_in = 0u;
                        for (int p_ = m_ + 1; p_ <= to_idx; ++p_) {
                            const ggml_tensor* w_ = cgraph->nodes[p_];
                            if (!w_) continue;
                            if (w_->view_src == u_) return false;
                            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) if (w_->src[s_] == u_) wu_in += 1u;
                        }
                        if (wu_in != wu_tot) return false;
                        vu_in += 2u;
                    }
                    for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) if (u_->src[s_] == t_) vu_in += 1u;
                }
                if (vu_in != vu_tot) return false;
            }
            for (int s_ = 0; s_ < GGML_MAX_SRC; ++s_) {
                if (t_->src[s_] == prod) inside_u += 1u;
            }
        }
        return inside_u == total_u;
    };
    auto same_or_view_of = [](const ggml_tensor* t, const ggml_tensor* base) -> bool {
        for (int d_ = 0; d_ < 4 && t; ++d_) {
            if (t == base) return true;
            t = t->view_src;
        }
        return false;
    };

    auto can_fast_mv_fused = [&](const ggml_tensor* mm, const ggml_tensor* add_node, const ggml_tensor* other) -> bool {
        const ggml_tensor* a = mm->src[0];
        const ggml_tensor* b = mm->src[1];
        if (!a || !b || mm->src[2] || mm->src[3]) return false;
        if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint32_t m = static_cast<uint32_t>(b->ne[1]);
        if (n == 0u || k == 0u) return false;
        if (m != 1u && !(kfd_w9a_mm_enabled() && m >= 2u && m <= 8u && (b->nb[1] & 15u) == 0)) return false;
        if (b->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            other->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32) return false;
        if (!ggml_are_same_shape(mm, other) || !ggml_are_same_shape(mm, add_node)) return false;
        if (!ggml_is_contiguous(other) || !ggml_is_contiguous(add_node)) return false;
        if (ranges_overlap(tensor_range(add_node), tensor_range(b)) ||
            ranges_overlap(tensor_range(add_node), tensor_range(a))) return false;
        if (b->nb[0] != sizeof(float) || b->nb[1] == 0) return false;
        const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
        const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
        if ((b_addr & 15u) != 0) return false;
        if (m >= 2u) {
            switch (a->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16: return (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0;
                case GGML_TYPE_Q8_0: return (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K: return (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
                default: return false;
            }
        }
        switch (a->type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:   return (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0;
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_IQ4_NL: return (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
            case GGML_TYPE_MXFP4:  return (k & 31u) == 0;
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS: return (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0;
            default: return false;
        }
    };

    auto try_fast_mv_fused = [&](const ggml_tensor* mm, const ggml_tensor* add_node, const ggml_tensor* other) -> bool {
        const ggml_tensor* a = mm->src[0];
        const ggml_tensor* b = mm->src[1];
        if (!a || !b || mm->src[2] || mm->src[3]) return false;
        if (a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) return false;
        const uint32_t k = static_cast<uint32_t>(a->ne[0]);
        const uint32_t n = static_cast<uint32_t>(a->ne[1]);
        const uint32_t m = static_cast<uint32_t>(b->ne[1]);
        if (n == 0u || k == 0u) return false;
        if (m >= 2u && m <= 8u && kfd_w9a_mm_enabled()) {
            const bool use_sk = (k >= 512u) && (n < 1024u);
            const uint32_t gx = use_sk ? n : ((n + 3u) / 4u);
            const uint32_t mtier = (m <= 4u) ? 4u : 8u;
            const uint32_t add_sm = static_cast<uint32_t>(other->nb[1] / sizeof(float));
            if (a->type == GGML_TYPE_BF16 && !kfd_zip_disabled() && !is_tensor_written(a)) {
                if (const KfdRegistry::ZipEntry* ze = ctx->registry->find_zip(a)) {
                    if (ze->fmt == 3) {
                        ArgBuf zc;
                        zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(add_node->data); zc.ptr(other->data);
                        zc.u32(n); zc.u32(m); zc.u32(k);
                        zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte));
                        zc.u64(b->nb[1]); zc.u64(add_node->nb[0]); zc.u64(add_node->nb[1]); zc.u32(add_sm);
                        char zk[64];
                        if (kfd_w12_spec_enabled()) {
                            const bool use_sk2r2 = !use_sk && (n < 4096u) && (k >= 1024u);
                            const char* zm = use_sk ? "sk" : (use_sk2r2 ? "sk2r2" : "r4");
                            const uint32_t zgx = use_sk ? n : (use_sk2r2 ? ((n + 1u) / 2u) : ((n + 3u) / 4u));
                            std::snprintf(zk, sizeof(zk), "k_w12_sp_mm_%s_zip3c_bf16_m%u_slc", zm, mtier);
                            return launch_args(runtime, zk, zgx, 1, 1, 128, 1, 1, zc);
                        }
                        std::snprintf(zk, sizeof(zk), "k_w9a_mm_%s_zip3c_bf16_m%u_slc", use_sk ? "sk" : "r4", mtier);
                        return launch_args(runtime, zk, gx, 1, 1, 128, 1, 1, zc);
                    } else if (kfd_w12_spec_enabled() && (ze->fmt == 1 || ze->fmt == 2)) {
                        ArgBuf z4;
                        z4.ptr(ze->ptr); z4.ptr(b->data); z4.ptr(add_node->data); z4.ptr(other->data);
                        z4.u32(n); z4.u32(m); z4.u32(k);
                        z4.u64(ze->row_stride); z4.u64(ze->esc_off_byte); z4.u64(ze->esc_dat_byte);
                        z4.u64(b->nb[1]); z4.u64(add_node->nb[0]); z4.u64(add_node->nb[1]); z4.u32(add_sm);
                        const bool use_sk2r2 = (ze->fmt == 1) && !use_sk && (n < 4096u) && (k >= 1024u);
                        const char* zm = use_sk ? "sk" : (use_sk2r2 ? "sk2r2" : "r4");
                        const uint32_t zgx = use_sk ? n : (use_sk2r2 ? ((n + 1u) / 2u) : ((n + 3u) / 4u));
                        char zk[64];
                        std::snprintf(zk, sizeof(zk), "k_w12_sp_mm_%s_%s_bf16_m%u_slc",
                                      zm, ze->fmt == 1 ? "zip" : "zip3", mtier);
                        return launch_args(runtime, zk, zgx, 1, 1, 128, 1, 1, z4);
                    }
                }
            }
            const char* w9sfx = nullptr;
            switch (a->type) {
                case GGML_TYPE_Q8_0: w9sfx = "q8_0"; break;
                case GGML_TYPE_F16:  w9sfx = "f16";  break;
                case GGML_TYPE_BF16: w9sfx = "bf16"; break;
                case GGML_TYPE_F32:  w9sfx = "f32";  break;
                case GGML_TYPE_Q4_K: w9sfx = "q4_k"; break;
                case GGML_TYPE_Q5_K: w9sfx = "q5_k"; break;
                case GGML_TYPE_Q6_K: w9sfx = "q6_k"; break;
                default: return false;
            }
            ArgBuf w9a;
            w9a.ptr(a->data); w9a.ptr(b->data); w9a.ptr(add_node->data); w9a.ptr(other->data);
            w9a.u32(n); w9a.u32(m); w9a.u32(k);
            w9a.u32(1u); w9a.u32(1u); w9a.u32(1u);
            w9a.u64(a->nb[1]); w9a.u64(a->nb[2]); w9a.u64(a->nb[3]);
            w9a.u64(b->nb[1]); w9a.u64(b->nb[2]); w9a.u64(b->nb[3]);
            w9a.u64(add_node->nb[0]); w9a.u64(add_node->nb[1]); w9a.u64(add_node->nb[2]); w9a.u64(add_node->nb[3]);
            w9a.u32(add_sm);
            char kname[64];
            if (kfd_w12_spec_enabled()) {
                if (a->type == GGML_TYPE_F32 && n <= 128u && k >= 1024u) {
                    std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_sk8_f32_m%u_slc", mtier);
                    return launch_args(runtime, kname, n, 1, 1, 256, 1, 1, w9a);
                } else if (a->type == GGML_TYPE_Q8_0) {
                    if (n <= 128u && k >= 2048u) {
                        std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_sk8_q8_0_m%u_slc", mtier);
                        return launch_args(runtime, kname, n, 1, 1, 256, 1, 1, w9a);
                    }
                    std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_%s_q8_0_m%u_slc", use_sk ? "sk" : "r4", mtier);
                    return launch_args(runtime, kname, gx, 1, 1, 128, 1, 1, w9a);
                } else if (!use_sk && (a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_F16)) {
                    std::snprintf(kname, sizeof(kname), "k_w12_sp_mm_r4_%s_m%u_slc", w9sfx, mtier);
                    return launch_args(runtime, kname, gx, 1, 1, 128, 1, 1, w9a);
                }
            }
            std::snprintf(kname, sizeof(kname), "k_w9a_mm_%s_%s_m%u_slc", use_sk ? "sk" : "r4", w9sfx, mtier);
            return launch_args(runtime, kname, gx, 1, 1, 128, 1, 1, w9a);
        }
        if (m != 1u) return false;
        if (b->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            other->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32) return false;
        if (!ggml_are_same_shape(mm, other) || !ggml_are_same_shape(mm, add_node)) return false;
        if (!ggml_is_contiguous(other) || !ggml_is_contiguous(add_node)) return false;
        if (ranges_overlap(tensor_range(add_node), tensor_range(b)) ||
            ranges_overlap(tensor_range(add_node), tensor_range(a))) return false;
        if (b->nb[0] != sizeof(float) || b->nb[1] == 0) return false;
        const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b->data);
        const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a->data);
        if ((b_addr & 15u) != 0) return false;
        const char* mv_sfx = nullptr;
        bool mv_ok = false;
        switch (a->type) {
            case GGML_TYPE_F32:    mv_sfx = "f32";    mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
            case GGML_TYPE_F16:    mv_sfx = "f16";    mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
            case GGML_TYPE_BF16:   mv_sfx = "bf16";   mv_ok = (a_addr & 15u) == 0 && (a->nb[1] & 15u) == 0; break;
            case GGML_TYPE_Q8_0:   mv_sfx = "q8_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q4_0:   mv_sfx = "q4_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q4_1:   mv_sfx = "q4_1";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q5_0:   mv_sfx = "q5_0";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q5_1:   mv_sfx = "q5_1";   mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_IQ4_NL: mv_sfx = "iq4_nl"; mv_ok = (k & 31u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_MXFP4:  mv_sfx = "mxfp4";  mv_ok = (k & 31u) == 0; break;
            case GGML_TYPE_Q4_K:   mv_sfx = "q4_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q5_K:   mv_sfx = "q5_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q6_K:   mv_sfx = "q6_k";   mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_IQ4_XS:  mv_sfx = "iq4_xs";  mv_ok = (k & 255u) == 0 && (a_addr & 1u) == 0 && (a->nb[1] & 1u) == 0; break;
            case GGML_TYPE_Q2_K:    mv_sfx = "q2_k";    mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_Q3_K:    mv_sfx = "q3_k";    mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ2_XXS: mv_sfx = "iq2_xxs"; mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ2_XS:  mv_sfx = "iq2_xs";  mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ2_S:   mv_sfx = "iq2_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ3_XXS: mv_sfx = "iq3_xxs"; mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ3_S:   mv_sfx = "iq3_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ1_S:   mv_sfx = "iq1_s";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_IQ1_M:   mv_sfx = "iq1_m";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_TQ1_0:   mv_sfx = "tq1_0";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            case GGML_TYPE_TQ2_0:   mv_sfx = "tq2_0";   mv_ok = kfd_w9b_mv_enabled() && (k & 255u) == 0; break;
            default: break;
        }
        if (!mv_sfx || !mv_ok) return false;
        if (a->type == GGML_TYPE_BF16 && !kfd_zip_disabled() && !is_tensor_written(a)) {
            if (const auto* ze = ctx->registry->find_zip(a)) {
                ArgBuf zargs;
                zargs.ptr(ze->ptr); zargs.ptr(b->data); zargs.ptr(add_node->data); zargs.ptr(other->data);
                zargs.u32(n); zargs.u32(k);
                zargs.u64(ze->row_stride); zargs.u64(ze->esc_off_byte); zargs.u64(ze->esc_dat_byte);
                zargs.u64(add_node->nb[0]);
                const bool use_nt_z = kfd_use_nt_for(ze->zip_bytes);
                if (ze->fmt == 3) {
                    ArgBuf zc;
                    zc.ptr(ze->ptr); zc.ptr(b->data); zc.ptr(add_node->data); zc.ptr(other->data);
                    zc.u32(n); zc.u32(k);
                    zc.u64(ze->esc_off_byte); zc.u32(static_cast<uint32_t>(ze->esc_dat_byte)); zc.u64(add_node->nb[0]);
                    if (k == 2048u && n >= 4096u && n <= 16384u) {
                        return launch_args_static(runtime, "k_w7_mv_sk2_bx64_zip3c_bf16_slc", n, 1, 1, 64, 1, 1, zc);
                    }
                    const bool use_sk_zc = (k >= 1024u) && ((n <= 16384u) || k >= 8192u);
                    return launch_args_static(runtime, use_sk_zc ? "k_w7_mv_sk_zip3c_bf16_slc" : "k_w7_mv1_zip3c_bf16_slc",
                                              use_sk_zc ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, zc);
                }
                if (ze->fmt == 2) {
                    if (k == 512u && n >= 1024u) {
                        return launch_args(runtime, use_nt_z ? "k_mv_sk2_zip3_bf16_nt" : "k_mv_sk2_zip3_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, zargs);
                    }
                    const bool use_sk_z = (k >= 1024u) && ((n <= 16384u && n != 8192u) || k >= 8192u);
                    const char* zk = use_sk_z
                        ? (use_nt_z ? "k_mv_sk_zip3_bf16_nt" : "k_mv_sk_zip3_bf16")
                        : (use_nt_z ? "k_mv1_zip3_bf16_nt" : "k_mv1_zip3_bf16");
                    const uint32_t zgx = use_sk_z ? n : ((n + 3u) / 4u);
                    return launch_args_static(runtime, zk, zgx, 1, 1, 128, 1, 1, zargs);
                }
                if (k == 256u && n >= 4096u) {
                    return launch_args(runtime, use_nt_z ? "k_mv8_zip_bf16_nt" : "k_mv8_zip_bf16", (n + 15u) / 16u, 1, 1, 128, 1, 1, zargs);
                }
                if (k == 512u && n >= 1024u) {
                    return launch_args(runtime, use_nt_z ? "k_mv_sk2_zip_bf16_nt" : "k_mv_sk2_zip_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, zargs);
                }
                const bool use_sk_z = (k >= 1024u) && ((n <= 16384u && n != 8192u) || k >= 8192u);
                const char* zk = use_sk_z
                    ? (use_nt_z ? "k_mv_sk_zip_bf16_nt" : "k_mv_sk_zip_bf16")
                    : (use_nt_z ? "k_mv1_zip_bf16_nt" : "k_mv1_zip_bf16");
                const uint32_t zgx = use_sk_z ? n : ((n + 3u) / 4u);
                return launch_args_static(runtime, zk, zgx, 1, 1, 128, 1, 1, zargs);
            }
        }
        ArgBuf fargs;
        fargs.ptr(a->data); fargs.ptr(b->data); fargs.ptr(add_node->data); fargs.ptr(other->data);
        fargs.u32(n); fargs.u32(k);
        fargs.u64(a->nb[1]); fargs.u64(add_node->nb[0]);
        if (a->type == GGML_TYPE_BF16 && k == 256u && n >= 4096u) {
            return launch_args(runtime, "k_mv8_bf16", (n + 15u) / 16u, 1, 1, 128, 1, 1, fargs);
        }
        const bool use_nt = kfd_use_nt_for(static_cast<size_t>(n) * a->nb[1], a->data);
        if (kfd_w12_mvq_enabled() && w12_mvq_type_ok(a->type, k, n)) {
            const bool use_w12_sk = w12_mvq_use_sk(a->type, n, k);
            const char* w12_kn = w12_mvq_kernel_name(a->type, use_w12_sk, use_nt);
            const uint32_t w12_gx = use_w12_sk ? n : ((n + 3u) / 4u);
            return launch_args_static(runtime, w12_kn, w12_gx, 1, 1, 128, 1, 1, fargs);
        }
        if (a->type == GGML_TYPE_BF16 && k == 512u && n >= 1024u && aligned16(a->data) && (a->nb[1] & 15u) == 0 && aligned16(b->data)) {
            return launch_args(runtime, use_nt ? "k_mv_sk2_bf16_nt" : "k_mv_sk2_bf16", (n + 1u) / 2u, 1, 1, 128, 1, 1, fargs);
        }
        if (a->type == GGML_TYPE_F32 && n <= 512u && k >= 1024u && (k & 255u) == 0 && aligned16(a->data) && (a->nb[1] & 15u) == 0 && aligned16(b->data)) {
            return launch_args(runtime, use_nt ? "k_mv_sk8_f32_nt" : "k_mv_sk8_f32", n, 1, 1, 256, 1, 1, fargs);
        }
        if (a->type == GGML_TYPE_Q8_0 && k >= 2048u && (k & 511u) == 0 && n <= 16384u) {
            return launch_args(runtime, use_nt ? ((k >= 4096u && kfd_w9b_mv_enabled()) ? "k_w9b_mv_sk_2l_q8_0_slc" : "k_mv_sk_2l_q8_0_nt") : "k_mv_sk_2l_q8_0", n, 1, 1, 128, 1, 1, fargs);
        }
        const bool use_sk = (k >= 1024u) && (n <= 4096u || k >= 8192u || ((a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K || a->type == GGML_TYPE_Q6_K) && n <= 16384u) || (a->type == GGML_TYPE_Q8_0 && n <= 8192u));
        const bool use_2l = !use_sk && a->type == GGML_TYPE_Q8_0 && k >= 1024u;
        const char* kname = mv_kernel_name(a->type, use_sk, use_2l, use_nt);
        const uint32_t gx = use_sk ? n : ((n + 3u) / 4u);
        return launch_args_static(runtime, kname, gx, 1, 1, 128, 1, 1, fargs);
    };

    // Phase 0: Pre-check GDN Q & K L2-Norm (RMS_NORM [+ SCALE(bias==0)]) absorption into k_gated_delta_net_fast_s128_l2!
    struct GdnL2Info {
        const ggml_tensor* q_raw = nullptr;
        float q_eps = 0.0f, q_sc = 0.0f;
        const ggml_tensor* k_raw = nullptr;
        float k_eps = 0.0f, k_sc = 0.0f;
    };
    static thread_local std::vector<uint8_t> node_absorbed;
    static thread_local std::vector<int> gdn_l2_map;
    static thread_local std::vector<GdnL2Info> gdn_l2_infos;
    node_absorbed.assign(static_cast<size_t>(n_nodes_g), 0u);
    gdn_l2_map.assign(static_cast<size_t>(n_nodes_g), -1);
    gdn_l2_infos.clear();
    if (!no_fuse && real_nodes.size() >= 2u) {
        struct NodeIdxSlot { const ggml_tensor* key; uint32_t gen; int idx; };
        static thread_local std::vector<NodeIdxSlot> nidx_tbl;
        static thread_local uint32_t nidx_gen = 0u;
        size_t need_ni = real_nodes.size() * 2u + 16u;
        size_t cap_ni = 64u;
        while (cap_ni < need_ni) cap_ni <<= 1;
        if (nidx_tbl.size() < cap_ni) nidx_tbl.assign(cap_ni, {nullptr, 0u, -1});
        const uint32_t ni_mask = static_cast<uint32_t>(nidx_tbl.size() - 1u);
        if (++nidx_gen == 0u) { for (auto& s : nidx_tbl) s.gen = 0u; nidx_gen = 1u; }
        for (int idx_r : real_nodes) {
            const ggml_tensor* t = cgraph->nodes[idx_r];
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(t) >> 5) * 2654435761u) & ni_mask;
            while (nidx_tbl[h].gen == nidx_gen && nidx_tbl[h].key != t) h = (h + 1u) & ni_mask;
            nidx_tbl[h] = {t, nidx_gen, idx_r};
        }
        auto find_real_idx = [&](const ggml_tensor* t) -> int {
            if (!t) return -1;
            uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(t) >> 5) * 2654435761u) & ni_mask;
            while (nidx_tbl[h].gen == nidx_gen && nidx_tbl[h].key != t) h = (h + 1u) & ni_mask;
            return (nidx_tbl[h].gen == nidx_gen) ? nidx_tbl[h].idx : -1;
        };
        for (size_t ri0 = 0; ri0 < real_nodes.size(); ++ri0) {
            int idx_g = real_nodes[ri0];
            const ggml_tensor* g = cgraph->nodes[idx_g];
            if (!g || g->op != GGML_OP_GATED_DELTA_NET) continue;
            if (!g->src[0] || !g->src[1] || !g->src[2] || !g->src[3] || !g->src[4] || !g->src[5] || g->src[6] != nullptr) continue;
            if (op_i32(g, 0) != 1) continue;
            if (g->src[2]->ne[0] != 128 || g->src[2]->ne[2] > 4 || g->src[3]->ne[0] == g->src[2]->ne[0]) continue; // S==128, decode nt<=4, non-KDA
            if (g->src[0]->type != GGML_TYPE_F32 || g->src[1]->type != GGML_TYPE_F32 || g->src[2]->type != GGML_TYPE_F32) continue;
            if (g->src[0]->nb[0] != 4u || g->src[1]->nb[0] != 4u || g->src[2]->nb[0] != 4u) continue;
            if (!aligned16(g->src[2]->data) || !aligned16(g->src[5]->data) ||
                ((g->src[2]->nb[1] | g->src[2]->nb[2] | g->src[2]->nb[3]) & 15u) != 0u) continue;
            auto try_l2 = [&](const ggml_tensor* inp, const ggml_tensor*& raw_out, float& eps_out, float& sc_out, int& m_a, int& m_b) -> bool {
                const ggml_tensor* prod = inp;
                while (prod && prod->view_src && prod->op != GGML_OP_RMS_NORM && prod->op != GGML_OP_SCALE) {
                    if (prod->data != prod->view_src->data || !ggml_are_same_shape(prod, prod->view_src) || !ggml_is_contiguous(prod)) return false;
                    prod = prod->view_src;
                }
                int idx_p = find_real_idx(prod);
                if (idx_p < 0 || idx_p >= idx_g || node_absorbed[idx_p]) return false;
                const ggml_tensor* rms = nullptr;
                int idx_rms = -1;
                float sc = 1.0f;
                if (prod->op == GGML_OP_SCALE && prod->src[0] && op_f32(prod, 1) == 0.0f && op_f32(prod, 0) != 0.0f) {
                    rms = prod->src[0];
                    idx_rms = find_real_idx(rms);
                    if (idx_rms < 0 || idx_rms >= idx_p || node_absorbed[idx_rms] || rms->op != GGML_OP_RMS_NORM) return false;
                    if (!can_skip_producer(rms) || !is_dead_outside(prod, idx_p + 1, idx_g)) return false;
                    sc = op_f32(prod, 0);
                    m_a = idx_rms; m_b = idx_p;
                } else if (prod->op == GGML_OP_RMS_NORM) {
                    rms = prod; idx_rms = idx_p;
                    if (!is_dead_outside(rms, idx_rms + 1, idx_g)) return false;
                    sc = 1.0f;
                    m_a = idx_rms; m_b = -1;
                } else {
                    return false;
                }
                const ggml_tensor* raw = rms->src[0];
                if (!raw || raw->type != GGML_TYPE_F32 || raw->ne[0] != 128 || raw->nb[0] != 4u) return false;
                if (!aligned16(raw->data) || ((raw->nb[1] | raw->nb[2] | raw->nb[3]) & 15u) != 0u) return false;
                if (!ggml_are_same_shape(raw, inp)) return false;
                // Ensure no non-absorbed real node between idx_rms and idx_g overwrites raw's memory range!
                const MemRange raw_r = tensor_range(raw);
                for (int k_ = next_real_arr[idx_rms]; k_ >= 0 && k_ < idx_g; k_ = next_real_arr[k_]) {
                    if (k_ == m_b || node_absorbed[k_]) continue;
                    const ggml_tensor* kn = cgraph->nodes[k_];
                    if (ranges_overlap(tensor_range(kn), raw_r)) return false;
                    if (kn->op == GGML_OP_SET_ROWS && kn->src[2] && ranges_overlap(tensor_range(kn->src[2]), raw_r)) return false;
                    if (kn->op == GGML_OP_OPT_STEP_ADAMW || kn->op == GGML_OP_OPT_STEP_SGD) return false;
                }
                raw_out = raw;
                eps_out = op_f32(rms, 0);
                sc_out  = sc;
                return true;
            };
            GdnL2Info info;
            int qa = -1, qb = -1, ka = -1, kb = -1;
            bool ok_q = try_l2(g->src[0], info.q_raw, info.q_eps, info.q_sc, qa, qb);
            bool ok_k = try_l2(g->src[1], info.k_raw, info.k_eps, info.k_sc, ka, kb);
            if (ok_q || ok_k) {
                // Verify the non-absorbed side (if any) is also aligned16 for k_gated_delta_net_fast_s128_l2
                const ggml_tensor* qe = ok_q ? info.q_raw : g->src[0];
                const ggml_tensor* ke = ok_k ? info.k_raw : g->src[1];
                if (aligned16(qe->data) && aligned16(ke->data) &&
                    ((qe->nb[1] | qe->nb[2] | qe->nb[3] | ke->nb[1] | ke->nb[2] | ke->nb[3]) & 15u) == 0u) {
                    // Double-check qa/qb/ka/kb don't collide and raw wasn't overwritten by the other side if only one matched
                    if (ok_q) { node_absorbed[qa] = 1u; if (qb >= 0) node_absorbed[qb] = 1u; }
                    if (ok_k) { node_absorbed[ka] = 1u; if (kb >= 0) node_absorbed[kb] = 1u; }
                    gdn_l2_map[idx_g] = static_cast<int>(gdn_l2_infos.size());
                    gdn_l2_infos.push_back(info);
                }
            }
        }
    }

    // Phase 1: Build OpUnit list (universal fusion matching + exact memory read/write footprints)
    struct OpUnit {
        int node_idx;
        int fuse_kind;
        int fuse_end_idx;
        ggml_tensor* fuse_out;
        ggml_tensor* fuse_out2;
        ggml_tensor* fuse_out3;
        const ggml_tensor* extra_srcs[8];
        uint32_t extra_cnt;
        int fuse_umode;
        const ggml_tensor* sw_ag;
        const ggml_tensor* sw_au;
        const ggml_tensor* f24_rope;
        const ggml_tensor* f24_set_rows;
        uint32_t f27_beta_first;
        float fuse_f0, fuse_f1, fuse_f2, fuse_f3;
        int gdn_l2_idx;
        int conv_pf_idx;
        uint32_t moe_slot_idx;
        uint32_t read_off, read_cnt;
        uint32_t write_off, write_cnt;
        uintptr_t r_min, r_max, w_min, w_max;
        bool uses_scratch;
        bool mutates_opt_srcs;
        bool is_anchor;
        // Wave-6A Mega-GDN (f34) fields
        int mega_aux_idx = -1;
        const ggml_tensor* mega_t0 = nullptr;
        const ggml_tensor* mega_t1 = nullptr;
        const ggml_tensor* mega_t2 = nullptr;
        const ggml_tensor* mega_t3 = nullptr;
        ggml_tensor* mega_t4 = nullptr;
        uint32_t mega_u0 = 0, mega_u1 = 0, mega_u2 = 0;
        uint32_t mega_slot_idx = 0;
        float mega_f0 = 0.0f;
        bool mega_has_ng = false;
        bool mega_dead = false;
    };
    // Phase 0.5 (Wave-8B): Non-adjacent Prefill CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) + SILU fusion!
    // Handles both 35B-Q8 (intervening disjoint FILL/GET_ROWS/CPY) and 0.8B (intervening GET_ROWS+CPY reusing s1 buffer).
    struct ConvPrefillFuseInfo {
        ggml_tensor* cat_node;
        ggml_tensor* cpy_node;
        ggml_tensor* coef_node;
        ggml_tensor* silu_node;
        ggml_tensor* mid_gr;   // optional intervening GET_ROWS (0.8B) redirected via scratch
        ggml_tensor* mid_cpy;  // optional intervening CPY consuming mid_gr
        bool inplace_s1_dst;
    };
    static thread_local std::vector<ConvPrefillFuseInfo> conv_pf_infos;
    static thread_local std::vector<int> conv_pf_map;
    conv_pf_infos.clear();
    conv_pf_map.assign(cgraph->n_nodes, -1);
    if (!no_fuse && kfd_w8b_hc_enabled()) {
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
            if (!ggml_is_contiguous(cpy) || ggml_nelements(cpy) != 3 * cat->ne[1] * cat->ne[2]) continue;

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
            if (!can_skip_producer(conv)) continue;
            if (silu->op != GGML_OP_UNARY || op_i32(silu, 0) != GGML_UNARY_OP_SILU || silu->src[0] != conv) continue;
            if (silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu)) continue;
            if (!aligned16(silu->data) || ((silu->nb[1] | silu->nb[2]) & 15u) != 0) continue;
            if (!is_dead_outside(cat, i_cat + 1, i_conv)) continue;

            bool ok_mid = true;
            bool need_mid_redirect = false;
            int i_mid_gr = -1, i_mid_cpy = -1;
            for (size_t rk = ri + 2; rk < r_conv; ++rk) {
                if (node_absorbed[real_nodes[rk]]) continue;
                ggml_tensor* mn = cgraph->nodes[real_nodes[rk]];
                bool touches = ranges_ov(mn, cat->src[0]) || ranges_ov(mn, cat->src[1]) ||
                               ranges_ov(mn, cpy) || ranges_ov(mn, conv->src[1]) || ranges_ov(mn, silu);
                for (int ms = 0; ms < GGML_MAX_SRC && !touches; ++ms) {
                    if (!mn->src[ms]) continue;
                    if (ranges_ov(mn->src[ms], cpy) || ranges_ov(mn->src[ms], silu) || ranges_ov(mn->src[ms], cat)) touches = true;
                }
                if (touches) {
                    if (!need_mid_redirect && rk + 1 == r_conv - 1 &&
                        mn->op == GGML_OP_GET_ROWS && mn->type == GGML_TYPE_F32 &&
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
                            is_dead_outside(mn, real_nodes[rk] + 1, i_conv - 1) &&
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
            info.inplace_s1_dst = ranges_ov(cat->src[1], silu);
            conv_pf_map[i_silu] = static_cast<int>(conv_pf_infos.size());
            conv_pf_infos.push_back(info);
        }
    }

    static thread_local std::vector<OpUnit> op_units;
    static thread_local std::vector<MemRange> unit_reads;
    static thread_local std::vector<MemRange> unit_writes;
    op_units.clear();
    unit_reads.clear();
    unit_writes.clear();
    if (op_units.capacity() < real_nodes.size()) op_units.reserve(real_nodes.size());
    if (unit_reads.capacity() < real_nodes.size() * 4u) unit_reads.reserve(real_nodes.size() * 4u);
    if (unit_writes.capacity() < real_nodes.size() * 2u) unit_writes.reserve(real_nodes.size() * 2u);

    uint32_t cur_moe_swiglu_idx = 0, cur_moe_down_idx = 0;
    uint32_t cur_mega_router_idx = 0, cur_mega_ffn_idx = 0;
    static const bool no_mega_moe = std::getenv("GGML_KFD_NO_MEGA_MOE") != nullptr;
    static const bool no_mega_moe_router = std::getenv("GGML_KFD_MEGA_MOE_ROUTER_OFF") != nullptr;
    static const bool no_mega_moe_ffn = std::getenv("GGML_KFD_MEGA_MOE_FFN") == nullptr;

    auto next_real_idx = [&](int from) -> int {
        int cur = (from >= 0 && from < n_nodes_g) ? next_real_arr[from] : -1;
        while (cur >= 0 && node_absorbed[cur]) cur = next_real_arr[cur];
        return cur;
    };
    auto append_simple_unit = [&](int u_idx) {
        ggml_tensor* un = cgraph->nodes[u_idx];
        OpUnit u{};
        u.node_idx = u_idx;
        u.fuse_kind = 0;
        u.fuse_end_idx = u_idx;
        u.gdn_l2_idx = gdn_l2_map[u_idx];
        u.conv_pf_idx = -1;
        const bool w8b_gdn_scr_s = false;
        u.uses_scratch = (w8b_gdn_scr_s || un->op == GGML_OP_FLASH_ATTN_EXT || un->op == GGML_OP_FLASH_ATTN_BACK ||
                          un->op == GGML_OP_ARGSORT || un->op == GGML_OP_TOP_K ||
                          un->op == GGML_OP_CONV_2D || un->op == GGML_OP_CONV_3D ||
                          un->op == GGML_OP_CONV_TRANSPOSE_1D || un->op == GGML_OP_CONV_TRANSPOSE_2D ||
                          (un->op == GGML_OP_MUL_MAT_ID && un->src[2] && un->src[2]->ne[1] >= 8));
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
            return GGML_STATUS_FAILED;
        }
        int hoisted_pre_idx = -1;

        const bool uses_scratch = (node->op == GGML_OP_FLASH_ATTN_EXT ||
                                   node->op == GGML_OP_ARGSORT || node->op == GGML_OP_TOP_K ||
                                   node->op == GGML_OP_CONV_2D || node->op == GGML_OP_CONV_3D ||
                                   node->op == GGML_OP_CONV_TRANSPOSE_1D || node->op == GGML_OP_CONV_TRANSPOSE_2D ||
                                   (node->op == GGML_OP_MUL_MAT_ID && node->src[2] && node->src[2]->ne[1] >= 8));
        const bool mutates_opt_srcs = (node->op == GGML_OP_OPT_STEP_ADAMW ||
                                       node->op == GGML_OP_OPT_STEP_SGD);

        auto unary_fuse_mode = [](int32_t uop) -> int {
            if (uop == GGML_UNARY_OP_SIGMOID) return 0;
            if (uop == GGML_UNARY_OP_SILU) return 1;
            if (uop == GGML_UNARY_OP_TANH) return 2;
            if (uop == GGML_UNARY_OP_EXP) return 3;
            return -1;
        };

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
        }
        const ggml_tensor* f24_rope = nullptr;
        const ggml_tensor* f24_set_rows = nullptr;
        uint32_t f27_beta_first = 1u;
        float fuse_f0 = 0.0f, fuse_f1 = 0.0f, fuse_f2 = 1.0f, fuse_f3 = 0.0f;

        const int i1 = next_real_idx(i);
        ggml_tensor* next_node = (i1 >= 0) ? cgraph->nodes[i1] : nullptr;
        if (fuse_kind == 0 && next_node && can_skip_producer(node)) {
            // 3-op FFN Gate + Up + SwiGLU fusion (dense m=1 and MoE m=1..4)
            const int i2 = next_real_idx(i1);
            ggml_tensor* third_node = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (third_node && can_skip_producer(next_node) &&
                third_node->op == GGML_OP_GLU && op_i32(third_node, 0) == GGML_GLU_OP_SWIGLU &&
                third_node->src[1] != nullptr &&
                ((third_node->src[0] == node && third_node->src[1] == next_node) ||
                 (third_node->src[0] == next_node && third_node->src[1] == node))) {
                const bool swapped = (op_i32(third_node, 1) != 0);
                const ggml_tensor* g_mm = swapped ? third_node->src[1] : third_node->src[0];
                const ggml_tensor* u_mm = swapped ? third_node->src[0] : third_node->src[1];
                if (node->op == GGML_OP_MUL_MAT && next_node->op == GGML_OP_MUL_MAT &&
                    !node->src[2] && !next_node->src[2] &&
                    node->src[1] == next_node->src[1] && node->src[1] &&
                    (node->src[1]->ne[1] == 1 ||
                     (kfd_w9a_mm_enabled() && node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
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
                    const bool ok_t = no_ovl8 && ((node->src[1]->ne[1] == 1)
                        ? (((at == GGML_TYPE_BF16 || at == GGML_TYPE_F16) && (aal & 15u) == 0) ||
                           (at == GGML_TYPE_Q8_0 && (kk & 31u) == 0 && (aal & 1u) == 0) ||
                           (at == GGML_TYPE_Q4_K && (kk & 255u) == 0 && (aal & 1u) == 0) ||
                           (kfd_w12_mvq_enabled() && (at == GGML_TYPE_Q5_K || at == GGML_TYPE_Q6_K) &&
                            w12_mvq_type_ok(at, kk, static_cast<uint32_t>(g_mm->src[0]->ne[1])) && (aal & 1u) == 0))
                        : (((at == GGML_TYPE_BF16 || at == GGML_TYPE_F16) && (aal & 15u) == 0) ||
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
                } else if (node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL_MAT_ID &&
                           !node->src[3] && !next_node->src[3] && !node->src[4] && !next_node->src[4] &&
                           node->src[1] == next_node->src[1] && node->src[2] == next_node->src[2] &&
                           g_mm->src[0]->type == u_mm->src[0]->type &&
                           (g_mm->src[0]->type == GGML_TYPE_Q8_0 || g_mm->src[0]->type == GGML_TYPE_Q4_K ||
                            g_mm->src[0]->type == GGML_TYPE_Q5_K || g_mm->src[0]->type == GGML_TYPE_Q6_K ||
                            (kfd_w9a_moe_enabled() && node->src[2]->ne[1] >= 2 && node->src[2]->ne[1] <= 8 &&
                             (g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16)) ||
                            ((kfd_w8a_moe_enabled() || kfd_w12_moe3_enabled()) && node->src[2]->ne[1] >= 8 &&
                             (g_mm->src[0]->type == GGML_TYPE_Q4_0 || g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16))) &&
                           g_mm->src[0]->ne[0] == u_mm->src[0]->ne[0] && g_mm->src[0]->ne[1] == u_mm->src[0]->ne[1] &&
                           g_mm->src[0]->ne[2] == u_mm->src[0]->ne[2] &&
                           (node->src[1]->type == GGML_TYPE_F32 || node->src[1]->type == GGML_TYPE_F16 || node->src[1]->type == GGML_TYPE_BF16) &&
                           third_node->type == GGML_TYPE_F32 &&
                           node->src[1]->nb[0] == ggml_type_size(node->src[1]->type) &&
                           (static_cast<uint32_t>(g_mm->src[0]->ne[0]) &
                            ((g_mm->src[0]->type == GGML_TYPE_Q4_K || g_mm->src[0]->type == GGML_TYPE_Q5_K || g_mm->src[0]->type == GGML_TYPE_Q6_K) ? 255u : 31u)) == 0 &&
                           ((reinterpret_cast<uintptr_t>(g_mm->src[0]->data) | reinterpret_cast<uintptr_t>(u_mm->src[0]->data) |
                             g_mm->src[0]->nb[1] | g_mm->src[0]->nb[2] | u_mm->src[0]->nb[1] | u_mm->src[0]->nb[2]) &
                            ((g_mm->src[0]->type == GGML_TYPE_BF16 || g_mm->src[0]->type == GGML_TYPE_F16) ? 15u : 1u)) == 0 &&
                           ggml_are_same_shape(node, third_node)) {
                    const uint32_t n_tok_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                    const uint32_t n_sl_  = static_cast<uint32_t>(node->src[2]->ne[0]);
                    const uint32_t n_exp_ = static_cast<uint32_t>(g_mm->src[0]->ne[2]);
                    const uint32_t n_out_ = static_cast<uint32_t>(g_mm->src[0]->ne[1]);
                    const uint32_t k_in_  = static_cast<uint32_t>(g_mm->src[0]->ne[0]);
                    const uint64_t tw = static_cast<uint64_t>(n_out_) * n_sl_ * n_tok_;
                    if (n_tok_ <= (kfd_w9a_moe_enabled() ? 8u : 4u) &&
                        g_mm->src[0]->type != GGML_TYPE_Q4_0 &&
                        node->src[1]->type == GGML_TYPE_F32 &&
                        (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                        ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                        tw > 0 && tw <= 0xffffffffULL) {
                        fuse_kind = 9;
                        fuse_end_idx = i2;
                        fuse_out = third_node;
                        sw_ag = g_mm->src[0];
                        sw_au = u_mm->src[0];
                        extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au;
                        extra_srcs[2] = node->src[1]; extra_srcs[3] = node->src[2];
                        extra_cnt = 4;
                        // Wave-6B Fusion 35: Per-Expert Tile-Pipelined MoE FFN (F9 SwiGLU + F15 Down+WSum, zero global barrier!)
                        if (!no_mega_moe && !no_mega_moe_ffn && cur_mega_ffn_idx < 128u &&
                            n_tok_ == 1u && n_sl_ >= 2u && n_sl_ <= 15u && n_out_ == 512u &&
                            third_node->nb[0] == 4u && !(third_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            const int i_dn = next_real_idx(i2);
                            const int i_dm = (i_dn >= 0) ? next_real_idx(i_dn) : -1;
                            if (i_dm >= 0) {
                                ggml_tensor* dn_node = cgraph->nodes[i_dn];
                                ggml_tensor* dn_mul  = cgraph->nodes[i_dm];
                                const ggml_type gu_t = sw_ag->type;
                                const ggml_type dn_t = (dn_node && dn_node->src[0]) ? dn_node->src[0]->type : GGML_TYPE_COUNT;
                                const bool pair_ok =
                                    (gu_t == GGML_TYPE_Q8_0 && dn_t == GGML_TYPE_Q8_0 && n_sl_ == 8u &&
                                     dn_node && dn_node->src[0] && dn_node->src[0]->ne[1] <= 2048 &&
                                     kfd_use_nt_for(static_cast<size_t>(dn_node->src[0]->ne[1]) * n_sl_ * dn_node->src[0]->nb[1]));
                                if (pair_ok && dn_node->op == GGML_OP_MUL_MAT_ID && dn_mul->op == GGML_OP_MUL &&
                                    dn_mul->src[0] == dn_node && dn_mul->src[1] &&
                                    dn_node->src[0] && dn_node->src[1] && dn_node->src[2] && !dn_node->src[3] && !dn_node->src[4] &&
                                    dn_node->src[0]->ne[0] == 512 &&
                                    dn_node->src[1]->type == GGML_TYPE_F32 &&
                                    dn_node->src[1]->data == third_node->data &&
                                    dn_node->src[1]->nb[0] == 4u && dn_node->src[1]->nb[1] == third_node->nb[1] &&
                                    dn_node->src[1]->ne[1] == n_sl_ &&
                                    dn_node->src[2]->data == node->src[2]->data &&
                                    dn_node->src[2]->ne[0] == n_sl_ && dn_node->src[2]->ne[1] == 1 &&
                                    dn_node->src[2]->nb[0] == node->src[2]->nb[0] &&
                                    dn_mul->type == GGML_TYPE_F32 && dn_mul->src[1]->type == GGML_TYPE_F32 &&
                                    dn_mul->src[1]->ne[0] == 1 && dn_mul->src[1]->ne[1] == n_sl_ && dn_mul->src[1]->ne[2] == 1 &&
                                    ggml_is_contiguous(dn_mul->src[1]) &&
                                    ((reinterpret_cast<uintptr_t>(dn_node->src[0]->data) | dn_node->src[0]->nb[1] | dn_node->src[0]->nb[2]) & 1u) == 0 &&
                                    (reinterpret_cast<uintptr_t>(dn_node->src[1]->data) & 15u) == 0 &&
                                    ((dn_node->src[1]->nb[1] | dn_node->src[1]->nb[2]) & 15u) == 0 &&
                                    ggml_is_contiguous(dn_mul) && !(dn_mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                                    const uint32_t dn_n = static_cast<uint32_t>(dn_node->src[0]->ne[1]);
                                    const uint32_t wps_default = std::max<uint32_t>(1u, std::min<uint32_t>(16u, 160u / n_sl_));
                                    const uint32_t max_embd = wps_default * n_sl_ * 4u * 4u;
                                    const uintptr_t mul_base = reinterpret_cast<uintptr_t>(dn_mul->data);
                                    const size_t slice_bytes = static_cast<size_t>(dn_n) * 4u;
                                    uint32_t mul_uses = 0u;
                                    {
                                        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(dn_mul) >> 5) * 2654435761u) & use_mask;
                                        while (use_tbl[h].gen == use_gen && use_tbl[h].key != dn_mul) h = (h + 1u) & use_mask;
                                        if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                                    }
                                    if (dn_n >= 64u && dn_n <= max_embd && mul_uses == 3u * n_sl_) {
                                        uint32_t seen_mask = 0u;
                                        int cur_i = i_dm;
                                        ggml_tensor* cur_sum = nullptr;
                                        bool ok_chain = true;
                                        for (uint32_t step = 0u; step + 1u < n_sl_; ++step) {
                                            int ni = next_real_idx(cur_i);
                                            if (ni < 0) { ok_chain = false; break; }
                                            ggml_tensor* an = cgraph->nodes[ni];
                                            if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                                !ggml_is_contiguous(an) || an->ne[0] != dn_n || ggml_nelements(an) != dn_n) {
                                                ok_chain = false; break;
                                            }
                                            if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                                            auto match_slice = [&](const ggml_tensor* s) -> int {
                                                if (!s || s->op != GGML_OP_VIEW || s->view_src != dn_mul ||
                                                    s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != dn_n) return -1;
                                                uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                                                if (p < mul_base || ((p - mul_base) % slice_bytes) != 0) return -1;
                                                size_t sl = (p - mul_base) / slice_bytes;
                                                return (sl < n_sl_) ? static_cast<int>(sl) : -1;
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
                                        auto ovl = [&](const ggml_tensor* a_, const ggml_tensor* b_) -> bool {
                                            const MemRange ra = tensor_range(a_), rb = tensor_range(b_);
                                            return ra.lo < rb.hi && rb.lo < ra.hi;
                                        };
                                        const bool h_dead = is_dead_outside(third_node, i2 + 1, cur_i);
                                        const bool c_ovl_ip = ovl(cur_sum, node->src[2]) || ovl(cur_sum, dn_mul->src[1]);
                                        const bool can_r2_lds_ip = (n_sl_ == 8u && dn_n <= 2048u && kfd_use_nt_for(static_cast<size_t>(dn_n) * n_sl_ * dn_node->src[0]->nb[1]));
                                        if (ok_chain && seen_mask == ((1u << n_sl_) - 1u) && cur_sum &&
                                            (h_dead || !ovl(cur_sum, third_node)) &&
                                            (!c_ovl_ip || can_r2_lds_ip) &&
                                            (h_dead || (!ovl(third_node, node->src[1]) && !ovl(third_node, node->src[2]) && !ovl(third_node, dn_mul->src[1])))) {
                                            fuse_kind = 35;
                                            fuse_end_idx = cur_i;
                                            fuse_out = cur_sum;
                                            fuse_out2 = h_dead ? nullptr : third_node;
                                            fuse_umode = h_dead ? 1 : 0;
                                            extra_srcs[0] = sw_ag;
                                            extra_srcs[1] = sw_au;
                                            extra_srcs[2] = node->src[1];
                                            extra_srcs[3] = node->src[2];
                                            extra_srcs[4] = dn_node->src[0];
                                            extra_srcs[5] = dn_mul->src[1];
                                            extra_cnt = 6;
                                        }
                                    }
                                }
                            }
                        }
                    } else if ((kfd_w8a_moe_enabled() || kfd_w12_moe3_enabled()) && n_tok_ >= 8u && n_exp_ > 0u && n_exp_ <= 512u && n_tok_ < 65536u && n_sl_ < 65536u &&
                               n_out_ >= 32u && k_in_ >= 64u && (k_in_ & 63u) == 0u) {
                        const uint32_t P_t = n_sl_ * n_tok_;
                        const uint32_t avg_t = (P_t + n_exp_ - 1u) / n_exp_;
                        const bool w12_f10_ok = kfd_w12_moe3_enabled() && kfd_w12_moe_type(g_mm->src[0]->type) &&
                                                n_tok_ >= 9u && avg_t >= 2u && avg_t <= 32u &&
                                                ggml_nbytes(node->src[1]) <= (24ULL << 20);
                        if (w12_f10_ok || (kfd_w8a_moe_enabled() && avg_t >= 9u && (avg_t <= 32u || kfd_w11_enabled()))) {
                            fuse_kind = 10;
                            fuse_end_idx = i2;
                            fuse_out = third_node;
                            sw_ag = g_mm->src[0];
                            sw_au = u_mm->src[0];
                            extra_srcs[0] = sw_ag; extra_srcs[1] = sw_au;
                            extra_srcs[2] = node->src[1]; extra_srcs[3] = node->src[2];
                            extra_cnt = 4;
                        }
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
                const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
                ggml_tensor* n3 = (i3 >= 0) ? cgraph->nodes[i3] : nullptr;
                if (third_node && n3 && can_skip_producer(next_node) && can_skip_producer(third_node) &&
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
                        const bool ok_w12_q = kfd_w12_mvq_enabled() && w12_mvq_type_ok(at, kk, nn) && (aal & 1u) == 0 &&
                                              !g_mm->src[3] && !u_mm->src[3];
                        const bool ok_t = no_ovl8 && (ok_w12_q || ((nn <= 4096u) && (
                                          ((at == GGML_TYPE_BF16 || at == GGML_TYPE_F16) && (aal & 15u) == 0) ||
                                          (at == GGML_TYPE_Q8_0 && (kk & 31u) == 0 && (aal & 1u) == 0) ||
                                          (at == GGML_TYPE_Q4_K && (kk & 255u) == 0 && (aal & 1u) == 0))));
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
                        if (!can_skip_producer(cur)) break;
                        int ni = next_real_idx(cur_idx);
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
                        fuse_kind = 7;
                        fuse_end_idx = cur_idx;
                        fuse_out = cur;
                        for (uint32_t a_ = 0; a_ < acnt; ++a_) extra_srcs[a_] = add_ins[a_];
                        extra_cnt = acnt;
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
                    fuse_kind = 1; fuse_end_idx = i1; fuse_out = next_node;
                    extra_srcs[0] = w; extra_cnt = 1;
                    // Upgrade f1 -> f24: RMS_NORM + MUL + ROPE (+ optional F16 SET_ROWS!)
                    const int i2_r = next_real_idx(i1);
                    if (i2_r >= 0 && node->ne[0] <= 512) {
                        ggml_tensor* n2 = cgraph->nodes[i2_r];
                        if (n2 && n2->op == GGML_OP_ROPE && n2->src[0] && n2->src[1] &&
                            same_or_view_of(n2->src[0], next_node) &&
                            n2->src[0]->data == next_node->data &&
                            ggml_are_same_shape(n2->src[0], next_node) &&
                            ggml_are_same_shape(n2, next_node) &&
                            n2->type == GGML_TYPE_F32 && n2->nb[0] == 4u &&
                            n2->src[1]->type == GGML_TYPE_I32 &&
                            (!n2->src[2] || (n2->src[2]->type == GGML_TYPE_F32 && !same_or_view_of(n2->src[2], next_node) && !same_or_view_of(n2->src[2], node))) &&
                            op_i32(n2, 2) != 24 && // non-vision RoPE
                            is_dead_outside(next_node, i1 + 1, i2_r)) {
                            fuse_kind = 24;
                            fuse_end_idx = i2_r;
                            fuse_out = n2;
                            f24_rope = n2;
                            extra_srcs[1] = n2->src[1];
                            extra_cnt = 2;
                            if (n2->src[2]) { extra_srcs[2] = n2->src[2]; extra_cnt = 3; }
                            // Check optional 4th op: SET_ROWS into F16 KV cache!
                            const int i3_sr = next_real_idx(i2_r);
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
                                    is_dead_outside(n2, i2_r + 1, i3_sr)) {
                                    f24_set_rows = n3;
                                    fuse_end_idx = i3_sr;
                                    fuse_out = n3;
                                    extra_srcs[extra_cnt++] = n3->src[1];
                                }
                            }
                        } else if (n2 && n2->op == GGML_OP_UNARY &&
                                   (op_i32(n2, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n2, 0) == GGML_UNARY_OP_SILU) &&
                                   n2->src[0] && can_skip_producer(n2)) {
                            // Upgrade f1 -> f28: RMS_NORM + MUL(w) + UNARY(SIGMOID/SILU, z) + MUL (GDN output norm+gate!)
                            const int i3_m = next_real_idx(i2_r);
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
                                    is_dead_outside(next_node, i1 + 1, i3_m)) {
                                    fuse_kind = 28;
                                    fuse_umode = (op_i32(n2, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                                    fuse_end_idx = i3_m;
                                    fuse_out = n3;
                                    extra_srcs[1] = z;
                                    extra_cnt = 2;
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
                            const int i3_u = next_real_idx(i2_r);
                            const int i4_m = (i3_u >= 0) ? next_real_idx(i3_u) : -1;
                            if (i4_m >= 0) {
                                ggml_tensor* n3 = cgraph->nodes[i3_u];
                                ggml_tensor* n4 = cgraph->nodes[i4_m];
                                if (n3 && n4 && n3->op == GGML_OP_UNARY &&
                                    (op_i32(n3, 0) == GGML_UNARY_OP_SIGMOID || op_i32(n3, 0) == GGML_UNARY_OP_SILU) &&
                                    n3->src[0] && can_skip_producer(n3) &&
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
                                        is_dead_outside(next_node, i1 + 1, i4_m)) {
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
            } else if (fuse_kind == 0 && node->op == GGML_OP_UNARY &&
                       (op_i32(node, 0) == GGML_UNARY_OP_SILU || op_i32(node, 0) == GGML_UNARY_OP_SIGMOID) &&
                       next_node->op == GGML_OP_MUL &&
                       (next_node->src[0] == node || next_node->src[1] == node)) {
                const ggml_tensor* y = (next_node->src[0] == node) ? next_node->src[1] : next_node->src[0];
                const ggml_tensor* x = node->src[0];
                const uint64_t tot = static_cast<uint64_t>(ggml_nelements(next_node));
                const bool x_ok_contig = x && ggml_is_contiguous(x);
                const bool x_ok_strided = x && !x_ok_contig && x->nb[0] == 4u && (x->ne[0] & 3u) == 0 &&
                                          ((x->nb[1] | x->nb[2] | x->nb[3]) & 15u) == 0;
                if (x && y && x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                    next_node->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(x, y) && ggml_are_same_shape(x, next_node) &&
                    (x_ok_contig || x_ok_strided) && ggml_is_contiguous(y) && ggml_is_contiguous(next_node) &&
                    (tot & 3u) == 0 && tot <= 0xffffffffULL &&
                    aligned16(x->data) && aligned16(y->data) && aligned16(next_node->data)) {
                    fuse_kind = (op_i32(node, 0) == GGML_UNARY_OP_SILU) ? 2 : 4;
                    fuse_end_idx = i1; fuse_out = next_node;
                    extra_srcs[0] = y; extra_cnt = 1;
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_SCALE && next_node->op == GGML_OP_UNARY &&
                       next_node->src[0] == node) {
                const int um = unary_fuse_mode(op_i32(next_node, 0));
                const ggml_tensor* x = node->src[0];
                const uint64_t tot = static_cast<uint64_t>(ggml_nelements(next_node));
                if (um >= 0 && x && x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    next_node->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(next_node) &&
                    (tot & 3u) == 0 && tot > 0 && tot <= 0xffffffffULL &&
                    aligned16(x->data) && aligned16(next_node->data)) {
                    fuse_kind = 5; fuse_umode = um; fuse_end_idx = i1; fuse_out = next_node;
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_UNARY && next_node->op == GGML_OP_SCALE &&
                       next_node->src[0] == node &&
                       !(op_i32(node, 0) == GGML_UNARY_OP_SIGMOID && next_real_idx(i1) >= 0 &&
                         cgraph->nodes[next_real_idx(i1)]->op == GGML_OP_DSV4_HC_POST)) {
                const int um = unary_fuse_mode(op_i32(node, 0));
                const ggml_tensor* x = node->src[0];
                const uint64_t tot = static_cast<uint64_t>(ggml_nelements(next_node));
                if (um >= 0 && x && x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    next_node->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(next_node) &&
                    (tot & 3u) == 0 && tot > 0 && tot <= 0xffffffffULL &&
                    aligned16(x->data) && aligned16(next_node->data)) {
                    fuse_kind = 6; fuse_umode = um; fuse_end_idx = i1; fuse_out = next_node;
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT && next_node->op == GGML_OP_ADD &&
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
                       node->src[0]->nb[0] == 4u && node->src[1]->nb[0] == 4u && next_node->nb[0] == 4u) {
                fuse_kind = 12; fuse_end_idx = i1; fuse_out = next_node;
            } else if (fuse_kind == 0 && node->op == GGML_OP_RMS_NORM && next_node->op == GGML_OP_SCALE &&
                       next_node->src[0] == node && node->src[0] &&
                       node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
                       ggml_are_same_shape(node, next_node) &&
                       node->src[0]->nb[0] == 4u && next_node->nb[0] == 4u && (node->ne[0] & 3u) == 0 &&
                       aligned16(node->src[0]->data) && aligned16(next_node->data) &&
                       ((node->src[0]->nb[1] | node->src[0]->nb[2] | node->src[0]->nb[3] |
                         next_node->nb[1] | next_node->nb[2] | next_node->nb[3]) & 15u) == 0) {
                fuse_kind = 13; fuse_end_idx = i1; fuse_out = next_node;
            } else if (fuse_kind == 0 && node->op == GGML_OP_ADD && next_node->op == GGML_OP_UNARY &&
                       op_i32(next_node, 0) == GGML_UNARY_OP_SOFTPLUS && next_node->src[0] == node &&
                       can_skip_producer(next_node)) {
                const int i2 = next_real_idx(i1);
                ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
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
                        add_b->ne[1] == 1 && add_b->ne[2] == 1 && add_b->ne[3] == 1 &&
                        mul_c->ne[1] == 1 && mul_c->ne[2] == 1 && mul_c->ne[3] == 1 &&
                        (ggml_nelements(n2) % add_b->ne[0]) == 0 && (ggml_nelements(n2) % mul_c->ne[0]) == 0) {
                        fuse_kind = 14; fuse_end_idx = i2; fuse_out = n2;
                        extra_srcs[0] = add_a; extra_srcs[1] = add_b; extra_srcs[2] = mul_c;
                        extra_cnt = 3;
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[3] && !node->src[4] &&
                       (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_K ||
                        node->src[0]->type == GGML_TYPE_Q5_K || node->src[0]->type == GGML_TYPE_Q6_K) &&
                       node->src[1]->type == GGML_TYPE_F32 &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] == 1 && node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == 1 && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == 4u &&
                       (static_cast<uint32_t>(node->src[0]->ne[0]) & (node->src[0]->type == GGML_TYPE_Q8_0 ? 31u : 255u)) == 0 &&
                       ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0 &&
                       (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                       ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                const size_t slice_bytes = static_cast<size_t>(n_out_) * 4u;
                uint32_t mul_uses = 0u;
                {
                    uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                    while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                    if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                }
                if (mul_uses == 3u * ns_) {
                    uint32_t seen_mask = 0u;
                    int cur_i = i1;
                    ggml_tensor* cur_sum = nullptr;
                    bool ok_chain = true;
                    for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                        int ni = next_real_idx(cur_i);
                        if (ni < 0) { ok_chain = false; break; }
                        ggml_tensor* an = cgraph->nodes[ni];
                        if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(an) || an->ne[0] != n_out_ || ggml_nelements(an) != n_out_) {
                            ok_chain = false; break;
                        }
                        if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                        auto match_slice = [&](const ggml_tensor* s) -> int {
                            if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != n_out_) return -1;
                            uintptr_t p = reinterpret_cast<uintptr_t>(s->data);
                            if (p < mul_base || ((p - mul_base) % slice_bytes) != 0) return -1;
                            size_t sl = (p - mul_base) / slice_bytes;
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
                        fuse_kind = 15;
                        fuse_end_idx = cur_i;
                        fuse_out = cur_sum;
                        extra_srcs[0] = next_node->src[1];
                        extra_cnt = 1;
                    }
                }
            } else if (fuse_kind == 0 && kfd_w9a_moe_enabled() &&
                       node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[3] && !node->src[4] &&
                       ((node->src[0]->type == GGML_TYPE_Q8_0 &&
                         (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                         ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                        ((node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K || node->src[0]->type == GGML_TYPE_Q6_K) &&
                         (static_cast<uint32_t>(node->src[0]->ne[0]) & 255u) == 0 &&
                         ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                        ((node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16) &&
                         ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 15u) == 0)) &&
                       node->src[0]->nb[1] <= 0x10000000ULL &&
                       node->src[1]->type == GGML_TYPE_F32 &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] >= 2 && node->src[2]->ne[1] <= 8 &&
                       node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == node->src[2]->ne[1] && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == 4u &&
                       (reinterpret_cast<uintptr_t>(node->src[1]->data) & 15u) == 0 &&
                       ((node->src[1]->nb[1] | node->src[1]->nb[2]) & 15u) == 0 &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t nt_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                const size_t slice_stride = next_node->nb[1];
                const size_t tok_stride = next_node->nb[2];
                uint32_t mul_uses = 0u;
                {
                    uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                    while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                    if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                }
                if (mul_uses == 3u * ns_) {
                    uint32_t seen_mask = 0u;
                    int cur_i = i1;
                    ggml_tensor* cur_sum = nullptr;
                    bool ok_chain = true;
                    for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                        int ni = next_real_idx(cur_i);
                        if (ni < 0) { ok_chain = false; break; }
                        ggml_tensor* an = cgraph->nodes[ni];
                        if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(an) || an->ne[0] != n_out_ || an->ne[1] != nt_ ||
                            ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_) {
                            ok_chain = false; break;
                        }
                        if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                        auto match_slice = [&](const ggml_tensor* s) -> int {
                            if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->ne[1] != nt_ ||
                                s->nb[0] != 4u || s->nb[1] != tok_stride) return -1;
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
                        fuse_kind = 15;
                        fuse_end_idx = cur_i;
                        fuse_out = cur_sum;
                        extra_srcs[0] = next_node->src[1];
                        extra_cnt = 1;
                    }
                }
            } else if (fuse_kind == 0 && node->op == GGML_OP_MUL_MAT_ID && next_node->op == GGML_OP_MUL &&
                       next_node->src[0] == node && next_node->src[1] &&
                       node->src[0] && node->src[1] && node->src[2] && !node->src[4] &&
                       ((!node->src[3] &&
                         ((node->src[0]->type == GGML_TYPE_Q8_0 &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                          ((node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K || node->src[0]->type == GGML_TYPE_Q6_K) &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 255u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0) ||
                          ((node->src[0]->type == GGML_TYPE_BF16 || ((kfd_w8a_moe_enabled() || kfd_w12_moe3_enabled()) && node->src[0]->type == GGML_TYPE_F16)) &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 15u) == 0) ||
                          ((kfd_w8a_moe_enabled() || kfd_w12_moe3_enabled()) && node->src[0]->type == GGML_TYPE_Q4_0 &&
                           (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                           ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1] | node->src[0]->nb[2]) & 1u) == 0))) ||
                        (kfd_w10b_moe_enabled() && node->src[0]->type == GGML_TYPE_Q5_1 &&
                         (static_cast<uint32_t>(node->src[0]->ne[0]) & 31u) == 0 &&
                         node->src[0]->nb[1] >= ggml_row_size(GGML_TYPE_Q5_1, node->src[0]->ne[0]) &&
                         static_cast<uint64_t>(64u) * node->src[0]->nb[1] <= 0x7fffffffULL)) &&
                       (node->src[1]->type == GGML_TYPE_F32 || node->src[1]->type == GGML_TYPE_F16 || node->src[1]->type == GGML_TYPE_BF16) &&
                       next_node->type == GGML_TYPE_F32 && next_node->src[1]->type == GGML_TYPE_F32 &&
                       node->src[2]->ne[1] >= 8 && node->src[2]->ne[1] < 65536 &&
                       node->src[2]->ne[0] >= 2 && node->src[2]->ne[0] <= 16 &&
                       node->src[0]->ne[2] > 0 && node->src[0]->ne[2] <= 512 &&
                       node->src[0]->ne[1] >= 32 && (node->src[0]->ne[1] & 3) == 0 &&
                       node->src[0]->ne[0] >= 32 &&
                       next_node->src[1]->ne[0] == 1 && next_node->src[1]->ne[1] == node->src[2]->ne[0] &&
                       next_node->src[1]->ne[2] == node->src[2]->ne[1] && ggml_is_contiguous(next_node->src[1]) &&
                       node->src[1]->nb[0] == ggml_type_size(node->src[1]->type) &&
                       ggml_is_contiguous(next_node) && !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                       !no_wmma_f29) {
                const uint32_t ns_ = static_cast<uint32_t>(node->src[2]->ne[0]);
                const uint32_t nt_ = static_cast<uint32_t>(node->src[2]->ne[1]);
                const uint32_t ne_ = static_cast<uint32_t>(node->src[0]->ne[2]);
                const uint32_t P_t_ = ns_ * nt_;
                const uint32_t avg_t_ = (P_t_ + ne_ - 1u) / ne_;
                const uint32_t n_out_ = static_cast<uint32_t>(node->src[0]->ne[1]);
                const bool w12_f29_ok = kfd_w12_moe3_enabled() && !node->src[3] && kfd_w12_moe_type(node->src[0]->type) &&
                                        nt_ >= 9u && avg_t_ >= 2u && avg_t_ <= 32u &&
                                        ggml_nbytes(node->src[1]) <= (24ULL << 20);
                if (w12_f29_ok || (avg_t_ >= 9u && (avg_t_ <= (kfd_w8a_moe_enabled() ? 32u : 28u) || kfd_w11_enabled()))) {
                    const uintptr_t mul_base = reinterpret_cast<uintptr_t>(next_node->data);
                    const size_t slice_stride = next_node->nb[1];
                    const size_t tok_stride = next_node->nb[2];
                    uint32_t mul_uses = 0u;
                    {
                        uint32_t h = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(next_node) >> 5) * 2654435761u) & use_mask;
                        while (use_tbl[h].gen == use_gen && use_tbl[h].key != next_node) h = (h + 1u) & use_mask;
                        if (use_tbl[h].gen == use_gen) mul_uses = use_tbl[h].cnt;
                    }
                    if (mul_uses == 3u * ns_) {
                        uint32_t seen_mask = 0u;
                        int cur_i = i1;
                        ggml_tensor* cur_sum = nullptr;
                        bool ok_chain = true;
                        for (uint32_t step = 0u; step + 1u < ns_; ++step) {
                            int ni = next_real_idx(cur_i);
                            if (ni < 0) { ok_chain = false; break; }
                            ggml_tensor* an = cgraph->nodes[ni];
                            if (!an || an->op != GGML_OP_ADD || an->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(an) || an->ne[0] != n_out_ || an->ne[1] != nt_ ||
                                ggml_nelements(an) != static_cast<int64_t>(n_out_) * nt_) {
                                ok_chain = false; break;
                            }
                            if (step > 0u && !can_skip_producer(cur_sum)) { ok_chain = false; break; }
                            auto match_slice = [&](const ggml_tensor* s) -> int {
                                if (!s || s->op != GGML_OP_VIEW || s->view_src != next_node ||
                                    s->type != GGML_TYPE_F32 || s->ne[0] != n_out_ || s->ne[1] != nt_ ||
                                    s->nb[0] != 4u || s->nb[1] != tok_stride) return -1;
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
                        if (ok_chain && seen_mask == ((1u << ns_) - 1u) && cur_sum && aligned16(cur_sum->data)) {
                            fuse_kind = 29;
                            fuse_end_idx = cur_i;
                            fuse_out = cur_sum;
                            extra_srcs[0] = next_node->src[1];
                            extra_cnt = 1;
                        }
                    }
                }
            }
        }
        // Wave-6B Fusion 34: MoE Router MUL_MAT(F32, n<=256, n_rows=1) + SOFT_MAX + ARGSORT + GET_ROWS + SUM_ROWS + CLAMP + DIV -> 1 launch, zero barrier!
        if (fuse_kind == 0 && !no_fuse && !no_mega_moe && !no_mega_moe_router && cur_mega_router_idx < 128u &&
            node->op == GGML_OP_MUL_MAT && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 ||
             (kfd_w9a_router_enabled() && node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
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
            const int i_as = next_real_idx(i1);
            const int i_gr = (i_as >= 0) ? next_real_idx(i_as) : -1;
            const int i_sr = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? next_real_idx(i_cl) : -1;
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
                    n_cl->op == GGML_OP_CLAMP && n_cl->src[0] == n_sr &&
                    n_dv->op == GGML_OP_DIV && n_dv->src[0] && n_dv->src[0]->data == n_gr->data &&
                    n_dv->src[1] == n_cl && n_dv->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n_dv) && can_skip_producer(n_sr) && can_skip_producer(n_cl)) {
                    auto ovl34 = [&](const ggml_tensor* a_, const ggml_tensor* b_) -> bool {
                        const MemRange ra = tensor_range(a_), rb = tensor_range(b_);
                        return ra.lo < rb.hi && rb.lo < ra.hi;
                    };
                    bool f34_safe = is_dead_outside(node, i + 1, i_dv) &&
                                    is_dead_outside(next_node, i1 + 1, i_dv) &&
                                    is_dead_outside(n_gr, i_gr + 1, i_dv) &&
                                    !(n_as->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                    !ovl34(node, n_as) && !ovl34(node, n_dv) && !ovl34(n_as, n_dv) &&
                                    !ovl34(node, node->src[1]);
                    if (f34_safe && n_gr->ne[1] < next_node->ne[0]) {
                        const int64_t k_written = n_gr->ne[1];
                        for (int c_ = i_dv + 1; c_ < n_nodes_g && f34_safe; ++c_) {
                            const ggml_tensor* ct = cgraph->nodes[c_];
                            if (!ct) continue;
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
                    if (f34_safe) {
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
        // Fusion 16: MoE Router SOFT_MAX(n<=256) + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV -> 1 WG!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_SOFT_MAX && next_node &&
            node->src[0] && !node->src[1] && !node->src[2] &&
            node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->ne[0] >= 8 && node->ne[0] <= 256 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node) &&
            op_f32(node, 1) == 0.0f && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            next_node->op == GGML_OP_ARGSORT && op_i32(next_node, 0) == GGML_SORT_ORDER_DESC &&
            next_node->src[0] && next_node->src[0]->data == node->data &&
            next_node->ne[0] == node->ne[0] && next_node->ne[1] == node->ne[1] &&
            ggml_is_contiguous(next_node)) {
            const int i_gr = next_real_idx(i1);
            const int i_sr = (i_gr >= 0) ? next_real_idx(i_gr) : -1;
            const int i_cl = (i_sr >= 0) ? next_real_idx(i_sr) : -1;
            const int i_dv = (i_cl >= 0) ? next_real_idx(i_cl) : -1;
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
                    n_cl->op == GGML_OP_CLAMP && n_cl->src[0] == n_sr &&
                    n_dv->op == GGML_OP_DIV && n_dv->src[0] && n_dv->src[0]->data == n_gr->data &&
                    n_dv->src[1] == n_cl && n_dv->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(n_dv) && can_skip_producer(n_sr) && can_skip_producer(n_cl)) {
                    // Verify node (SOFT_MAX) and n_gr (GET_ROWS) are dead outside F16, and ARGSORT consumers only read top-k!
                    bool f16_safe = is_dead_outside(node, i + 1, i_dv) &&
                                    is_dead_outside(n_gr, i_gr + 1, i_dv) &&
                                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT);
                    if (f16_safe && n_gr->ne[1] < node->ne[0]) {
                        const int64_t k_written = n_gr->ne[1];
                        for (int c_ = i_dv + 1; c_ < n_nodes_g && f16_safe; ++c_) {
                            const ggml_tensor* ct = cgraph->nodes[c_];
                            if (!ct) continue;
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
        // Fusion 21: 8-warp Split-K MUL_MAT(Q8_0 [k>=4096, n<=512]) + SCALE + UNARY(SILU on [0..silu_n-1]) -> -160 barriers/tok!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            next_node->op == GGML_OP_SCALE && next_node->src[0] == node &&
            can_skip_producer(node) &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_Q8_0 && node->src[1]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && next_node->type == GGML_TYPE_F32 &&
            (node->src[1]->ne[1] == 1 ||
             (kfd_w9a_hc_enabled() && node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              (node->src[1]->nb[1] & 15u) == 0)) &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[0]->ne[0] >= 4096 && (node->src[0]->ne[0] & 255) == 0 &&
            node->src[0]->ne[1] <= 512 &&
            node->src[1]->nb[0] == 4u && aligned16(node->src[1]->data) &&
            ((reinterpret_cast<uintptr_t>(node->src[0]->data) | node->src[0]->nb[1]) & 1u) == 0 &&
            ggml_is_contiguous(next_node)) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SILU &&
                n2->src[0] && n2->src[0]->data == next_node->data &&
                n2->type == GGML_TYPE_F32 && ggml_is_contiguous(n2) &&
                n2->ne[1] == node->src[1]->ne[1] && n2->ne[2] == 1 && n2->ne[3] == 1 &&
                n2->ne[0] <= next_node->ne[0] &&
                n2->src[0]->ne[0] == n2->ne[0] && n2->src[0]->ne[1] == n2->ne[1] &&
                n2->src[0]->nb[0] == 4u && (n2->ne[1] == 1 || n2->src[0]->nb[1] == next_node->nb[1])) {
                fuse_kind = 21;
                fuse_end_idx = i2;
                fuse_out = n2;         // silu_dst!
                fuse_out2 = next_node; // scale_dst (also holds inject[256..259]!)
                fuse_f0 = op_f32(next_node, 0);
                fuse_f1 = op_f32(next_node, 1);
            }
        }
        // Fusion 20: 4-in-1 CONCAT(3+nt, dim=0) + CPY(conv_state) + SSM_CONV(nc=4) + SILU -> 1 kernel!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_CONCAT && op_i32(node, 0) == 0 &&
            next_node && next_node->op == GGML_OP_CPY &&
            node->src[0] && node->src[1] &&
            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[0]->ne[0] == 3 && node->ne[0] == node->src[1]->ne[0] + 3 && node->ne[3] == 1 &&
            (node->src[1]->ne[0] == 1 ||
             (kfd_w8b_hc_enabled() && node->src[1]->ne[0] >= 2 &&
              (node->ne[1] & 3) == 0 && node->src[0]->nb[0] == 4u && node->src[1]->nb[1] == 4u &&
              aligned16(node->src[1]->data) && ((node->src[1]->nb[0] | node->src[1]->nb[2]) & 15u) == 0)) &&
            next_node->type == GGML_TYPE_F32 && next_node->src[0] && next_node->src[0]->type == GGML_TYPE_F32 &&
            next_node->src[0]->view_src == node &&
            reinterpret_cast<uintptr_t>(next_node->src[0]->data) == reinterpret_cast<uintptr_t>(node->data) + static_cast<uintptr_t>(node->src[1]->ne[0]) * 4u &&
            ggml_is_contiguous(next_node) && ggml_nelements(next_node) == 3 * node->ne[1] * node->ne[2] &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const int i2 = next_real_idx(i1);
            const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
            if (i3 >= 0) {
                ggml_tensor* n2 = cgraph->nodes[i2];
                ggml_tensor* n3 = cgraph->nodes[i3];
                if (n2->op == GGML_OP_SSM_CONV && n2->src[0] == node && n2->src[1] &&
                    n2->src[1]->type == GGML_TYPE_F32 && n2->src[1]->ne[0] == 4 &&
                    n2->src[1]->nb[0] == 4u && n2->type == GGML_TYPE_F32 && n2->ne[1] == node->src[1]->ne[0] &&
                    n2->ne[0] == node->ne[1] && n2->ne[2] == node->ne[2] &&
                    (n2->ne[1] == 1 || (aligned16(n2->src[1]->data) && (n2->src[1]->nb[1] & 15u) == 0)) &&
                    can_skip_producer(n2) &&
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
                    if (c_uses == 4u) {
                        fuse_kind = 20;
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
                bool f11_safe = !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                st_root && is_dead_outside(st_root, i + 1, i1);
                if (f11_safe) {
                    const uintptr_t st_lo = expected_state_view;
                    const uintptr_t st_hi = expected_state_view + state_elems * 4u;
                    for (int c_ = i + 1; c_ < n_nodes_g && f11_safe; ++c_) {
                        if (c_ == i1) continue;
                        const ggml_tensor* ct = cgraph->nodes[c_];
                        if (!ct) continue;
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
        // Fusion 17: MUL_MAT(hc_up BF16/Q8_0 [k=256, n_embd*4]) + DSV4_HC_PRE(gated, hc=4) -> 1 kernel!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            next_node->op == GGML_OP_DSV4_HC_PRE && op_i32(next_node, 1) != 0 &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_Q8_0) &&
            node->src[1]->type == GGML_TYPE_F32 &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            (node->src[1]->ne[1] == 1 ||
             (kfd_w9a_hc_enabled() && node->src[1]->ne[1] >= 2 && node->src[1]->ne[1] <= 8 &&
              node->src[1]->nb[0] == 4u && (node->src[1]->nb[1] & 15u) == 0 &&
              (node->src[0]->type == GGML_TYPE_Q8_0 ||
               (kfd_w8b_hc_enabled() && op_i32(node, 0) != GGML_PREC_F32 &&
                aligned16(next_node->src[0]->data) && aligned16(next_node->data) &&
                ((next_node->src[0]->nb[1] | next_node->src[0]->nb[2] | next_node->nb[1]) & 15u) == 0))) ||
             (kfd_w8b_hc_enabled() && node->src[1]->ne[1] >= 2 &&
              node->src[0]->type == GGML_TYPE_BF16 && op_i32(node, 0) != GGML_PREC_F32 &&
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
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            bool only_hc = (next_node->src[1] == node || next_node->src[1]->view_src == node) &&
                           is_dead_outside(node, i + 1, i1);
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
            can_skip_producer(node) && can_skip_producer(next_node)) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_DSV4_HC_POST && n2->src[2] == next_node && n2->src[3] == nullptr &&
                n2->src[0] && n2->src[1] && node->src[0] &&
                node->src[0]->type == GGML_TYPE_F32 && n2->src[0]->type == GGML_TYPE_F32 &&
                n2->src[1]->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                (n2->ne[0] & 3u) == 0 && n2->src[0]->nb[0] == 4u && n2->src[1]->nb[0] == 4u && n2->nb[0] == 4u &&
                aligned16(n2->src[0]->data) && aligned16(n2->src[1]->data) && aligned16(n2->data) &&
                ((n2->src[0]->nb[1] | n2->src[1]->nb[1] | n2->src[1]->nb[2] | n2->nb[1] | n2->nb[2]) & 15u) == 0) {
                fuse_kind = 18;
                fuse_end_idx = i2;
                fuse_out = n2;
                fuse_f0 = op_f32(next_node, 0);
                fuse_f1 = op_f32(next_node, 1);
                extra_srcs[0] = n2->src[0];
                extra_srcs[1] = n2->src[1];
                extra_cnt = 2;
                // Upgrade to 5-in-1 Fusion 22 if immediately followed by RMS_NORM + MUL(hc_*_norm) for hc=4, n_embd<=2048!
                if ((n2->ne[2] == 1 || (kfd_w8b_hc_enabled() && n2->ne[2] >= 2)) &&
                    n2->ne[1] == 4 && n2->ne[0] <= 2048 && ggml_is_contiguous(n2)) {
                    const int i3 = next_real_idx(i2);
                    const int i4 = (i3 >= 0) ? next_real_idx(i3) : -1;
                    if (i4 >= 0) {
                        ggml_tensor* n3 = cgraph->nodes[i3];
                        ggml_tensor* n4 = cgraph->nodes[i4];
                        if (n3->op == GGML_OP_RMS_NORM && n3->src[0] && n3->src[0]->data == n2->data &&
                            n3->type == GGML_TYPE_F32 && n3->ne[0] == n2->ne[0] &&
                            n3->ne[1] == n2->ne[1] && n3->ne[2] == n2->ne[2] && n3->ne[3] == 1 &&
                            can_skip_producer(n3) &&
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
                                fuse_kind = 22;
                                fuse_end_idx = i4;
                                fuse_out = n4;     // norm_dst!
                                fuse_out2 = n2;    // h_dst (updated residual stream)!
                                extra_srcs[2] = rw;
                                extra_cnt = 3;
                                std::memcpy(&fuse_umode, n3->op_params, 4);

                                // Wave-12: Upgrade to 6/8-in-1 Fusion 38 if dead norm_dst feeds MUL_MAT(hc_down Q8_0/BF16) [+ SCALE + SILU]!
                                if (kfd_w12_hcp_enabled() && ggml_is_contiguous(n4)) {
                                    const uint32_t nt38 = static_cast<uint32_t>(n2->ne[2]);
                                    const uint32_t ne38 = static_cast<uint32_t>(n2->ne[0]);
                                    const int i5 = next_real_idx(i4);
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
                                        is_dead_outside(n4, i4 + 1, i5)) {
                                        const ggml_tensor* wd = n5->src[0];
                                        const uint32_t n_out38 = static_cast<uint32_t>(wd->ne[1]);
                                        const bool wd_q8_ok = (wd->type == GGML_TYPE_Q8_0) &&
                                            (((reinterpret_cast<uintptr_t>(wd->data) | wd->nb[1]) & 1u) == 0u);
                                        const bool wd_bf_ok = (wd->type == GGML_TYPE_BF16) &&
                                            aligned16(wd->data) && ((wd->nb[1] & 15u) == 0u);
                                        const bool shape_ok =
                                            (nt38 == 1u && wd_q8_ok && (ne38 & 31u) == 0u && n_out38 <= 512u) ||
                                            (nt38 >= 64u && nt38 < 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 384u) ||
                                            (nt38 >= 1024u && (wd_q8_ok || wd_bf_ok) && (ne38 & 63u) == 0u && n_out38 <= 320u);
                                        if (shape_ok) {
                                            ggml_tensor* s_dst = n5;
                                            ggml_tensor* l_dst = nullptr;
                                            int end38 = i5;
                                            float dsc38 = 1.0f, dbias38 = 0.0f;
                                            const int i6 = next_real_idx(i5);
                                            const int i7 = (i6 >= 0) ? next_real_idx(i6) : -1;
                                            if (i6 >= 0 && i7 >= 0 && can_skip_producer(n5)) {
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
        // Fusion 19: MUL_MAT(ffn_gate_inp_shexp [n,1] F32) + SIGMOID + MUL(shexp) + ADD(moe) -> 1 WG (-120 launches/barriers!)
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[0]->ne[1] == 1 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            (node->src[0]->ne[0] & 3u) == 0 && ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
            aligned16(node->src[0]->data) && aligned16(node->src[1]->data) &&
            can_skip_producer(node) &&
            next_node->op == GGML_OP_UNARY && op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID &&
            next_node->src[0] == node && can_skip_producer(next_node)) {
            const int i2 = next_real_idx(i1);
            const int i3 = (i2 >= 0) ? next_real_idx(i2) : -1;
            if (i3 >= 0) {
                ggml_tensor* n2 = cgraph->nodes[i2];
                ggml_tensor* n3 = cgraph->nodes[i3];
                if (n2->op == GGML_OP_MUL && (n2->src[0] == next_node || n2->src[1] == next_node) &&
                    can_skip_producer(n2) &&
                    n3->op == GGML_OP_ADD && (n3->src[0] == n2 || n3->src[1] == n2)) {
                    const ggml_tensor* sh = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                    const ggml_tensor* mo = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                    if (sh && mo && sh->type == GGML_TYPE_F32 && mo->type == GGML_TYPE_F32 && n3->type == GGML_TYPE_F32 &&
                        sh->ne[0] == node->src[0]->ne[0] && ggml_nelements(sh) == node->src[0]->ne[0] &&
                        ggml_nelements(mo) == node->src[0]->ne[0] && ggml_nelements(n3) == node->src[0]->ne[0] &&
                        ggml_is_contiguous(sh) && ggml_is_contiguous(mo) && ggml_is_contiguous(n3) &&
                        aligned16(sh->data) && aligned16(mo->data) && aligned16(n3->data)) {
                        fuse_kind = 19;
                        fuse_end_idx = i3;
                        fuse_out = n3;
                        extra_srcs[0] = sh;
                        extra_srcs[1] = mo;
                        extra_cnt = 2;
                        // Upgrade to 9-op MEGA-FUSION 23 if immediately followed by SIGMOID + SCALE + DSV4_HC_POST + RMS_NORM + MUL!
                        if (can_skip_producer(n3) && n3->ne[0] <= 2048) {
                            const int j4 = next_real_idx(i3);
                            const int j5 = (j4 >= 0) ? next_real_idx(j4) : -1;
                            const int j6 = (j5 >= 0) ? next_real_idx(j5) : -1;
                            const int j7 = (j6 >= 0) ? next_real_idx(j6) : -1;
                            const int j8 = (j7 >= 0) ? next_real_idx(j7) : -1;
                            if (j8 >= 0) {
                                ggml_tensor* m4 = cgraph->nodes[j4];
                                ggml_tensor* m5 = cgraph->nodes[j5];
                                ggml_tensor* m6 = cgraph->nodes[j6];
                                ggml_tensor* m7 = cgraph->nodes[j7];
                                ggml_tensor* m8 = cgraph->nodes[j8];
                                if (m4->op == GGML_OP_UNARY && op_i32(m4, 0) == GGML_UNARY_OP_SIGMOID &&
                                    m4->src[0] && m4->src[0]->type == GGML_TYPE_F32 &&
                                    can_skip_producer(m4) &&
                                    m5->op == GGML_OP_SCALE && m5->src[0] == m4 && can_skip_producer(m5) &&
                                    m6->op == GGML_OP_DSV4_HC_POST && m6->src[0] == n3 && m6->src[2] == m5 && m6->src[3] == nullptr &&
                                    m6->src[1] && m6->src[1]->type == GGML_TYPE_F32 && m6->type == GGML_TYPE_F32 &&
                                    m6->ne[0] == n3->ne[0] && m6->ne[1] == 4 && m6->ne[2] == 1 && m6->ne[3] == 1 &&
                                    m6->src[1]->nb[0] == 4u && m6->nb[0] == 4u &&
                                    aligned16(m6->src[1]->data) && aligned16(m6->data) &&
                                    ((m6->src[1]->nb[1] | m6->nb[1]) & 15u) == 0 &&
                                    m7->op == GGML_OP_RMS_NORM && m7->src[0] && m7->src[0]->data == m6->data &&
                                    m7->type == GGML_TYPE_F32 && m7->ne[0] == m6->ne[0] && m7->ne[1] == 4 &&
                                    m7->ne[2] == 1 && m7->ne[3] == 1 && can_skip_producer(m7) &&
                                    m8->op == GGML_OP_MUL && (m8->src[0] == m7 || m8->src[1] == m7)) {
                                    const ggml_tensor* rw = (m8->src[0] == m7) ? m8->src[1] : m8->src[0];
                                    if (rw && rw->type == GGML_TYPE_F32 && m8->type == GGML_TYPE_F32 &&
                                        rw->ne[0] == m7->ne[0] && rw->ne[1] == 4 &&
                                        m8->ne[0] == m7->ne[0] && m8->ne[1] == 4 && m8->ne[2] == 1 && m8->ne[3] == 1 &&
                                        rw->nb[0] == 4u && m8->nb[0] == 4u &&
                                        ((rw->nb[1] | m8->nb[1]) & 15u) == 0 &&
                                        aligned16(rw->data) && aligned16(m8->data)) {
                                        fuse_kind = 23;
                                        fuse_end_idx = j8;
                                        fuse_out = m8;     // norm_dst!
                                        fuse_out2 = m6;    // h_dst!
                                        fuse_f0 = op_f32(m5, 0);
                                        fuse_f1 = op_f32(m5, 1);
                                        std::memcpy(&fuse_umode, m7->op_params, 4);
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
        // Fusion 25/26/27: GDN small MV(a/b or beta_alpha) + gate(ADD+SOFTPLUS+MUL) / SIGMOID!
        if (fuse_kind == 0 && !no_fuse && node->op == GGML_OP_MUL_MAT && next_node &&
            node->src[0] && node->src[1] && !node->src[2] && !node->src[3] &&
            node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
            node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            node->src[1]->nb[0] == 4u && aligned16(node->src[1]->data) &&
            node->src[0]->ne[1] <= 256) {
            const ggml_tensor* a_ = node->src[0];
            if (a_->type == GGML_TYPE_F16 && aligned16(a_->data) && (a_->nb[1] & 15u) == 0) {
                // f25: F16 MV + ADD(dt_bias) + SOFTPLUS + MUL(A_log)
                if (next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1] &&
                    ((same_or_view_of(next_node->src[0], node) && next_node->src[0]->data == node->data) ||
                     (same_or_view_of(next_node->src[1], node) && next_node->src[1]->data == node->data))) {
                    const int i2_ = next_real_idx(i1);
                    const int i3_ = (i2_ >= 0) ? next_real_idx(i2_) : -1;
                    if (i3_ >= 0) {
                        ggml_tensor* n2 = cgraph->nodes[i2_];
                        ggml_tensor* n3 = cgraph->nodes[i3_];
                        const ggml_tensor* dt_b = (same_or_view_of(next_node->src[0], node) && next_node->src[0]->data == node->data)
                                                    ? next_node->src[1] : next_node->src[0];
                        if (n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SOFTPLUS &&
                            n2->src[0] == next_node && can_skip_producer(next_node) && can_skip_producer(n2) &&
                            n3->op == GGML_OP_MUL && (n3->src[0] == n2 || n3->src[1] == n2)) {
                            const ggml_tensor* alog = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                            if (dt_b && alog && dt_b->type == GGML_TYPE_F32 && alog->type == GGML_TYPE_F32 &&
                                n3->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(dt_b) && ggml_is_contiguous(alog) && ggml_is_contiguous(n3) &&
                                ggml_nelements(n3) == a_->ne[1] &&
                                dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                                alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                                (a_->ne[1] % dt_b->ne[0]) == 0 && (a_->ne[1] % alog->ne[0]) == 0 &&
                                is_dead_outside(node, i + 1, i3_)) {
                                fuse_kind = 25;
                                fuse_end_idx = i3_;
                                fuse_out = n3;
                                extra_srcs[0] = dt_b;
                                extra_srcs[1] = alog;
                                extra_cnt = 2;
                                // Upgrade f25 + f26 -> f33: fused a_proj(gate) + b_proj(sigmoid) sharing input x!
                                const int i4_ = next_real_idx(i3_);
                                const int i5_ = (i4_ >= 0) ? next_real_idx(i4_) : -1;
                                if (i5_ >= 0) {
                                    ggml_tensor* n4 = cgraph->nodes[i4_];
                                    ggml_tensor* n5 = cgraph->nodes[i5_];
                                    if (n4 && n5 && n4->op == GGML_OP_MUL_MAT && !n4->src[2] && !n4->src[3] &&
                                        n4->src[0] && n4->src[1] &&
                                        n4->src[0]->type == GGML_TYPE_F16 &&
                                        aligned16(n4->src[0]->data) && (n4->src[0]->nb[1] & 15u) == 0 &&
                                        n4->src[0]->ne[0] == a_->ne[0] && n4->src[0]->ne[1] <= 256 &&
                                        n4->src[0]->ne[2] == 1 && n4->src[0]->ne[3] == 1 &&
                                        n4->src[1]->type == GGML_TYPE_F32 &&
                                        n4->src[1]->data == node->src[1]->data &&
                                        n4->src[1]->ne[1] == 1 && n4->src[1]->ne[2] == 1 && n4->src[1]->ne[3] == 1 &&
                                        n4->type == GGML_TYPE_F32 &&
                                        n5->op == GGML_OP_UNARY && op_i32(n5, 0) == GGML_UNARY_OP_SIGMOID &&
                                        n5->src[0] && same_or_view_of(n5->src[0], n4) &&
                                        n5->src[0]->data == n4->data &&
                                        n5->type == GGML_TYPE_F32 && ggml_is_contiguous(n5) &&
                                        ggml_nelements(n5) == n4->src[0]->ne[1] &&
                                        is_dead_outside(n4, i4_ + 1, i5_) &&
                                        !ranges_overlap(tensor_range(n5), tensor_range(n3)) &&
                                        !ranges_overlap(tensor_range(n4->src[0]), tensor_range(n3)) &&
                                        !ranges_overlap(tensor_range(n5), tensor_range(node->src[1])) &&
                                        !ranges_overlap(tensor_range(n3), tensor_range(node->src[1]))) {
                                        fuse_kind = 33;
                                        fuse_end_idx = i5_;
                                        fuse_out = n3;   // gate_dst
                                        fuse_out2 = n5;  // beta_dst
                                        extra_srcs[2] = n4->src[0]; // a_b
                                        extra_cnt = 3;
                                    }
                                }
                            }
                        }
                    }
                }
                // f26: F16 MV + UNARY(SIGMOID)
                if (fuse_kind == 0 && next_node->op == GGML_OP_UNARY &&
                    op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID &&
                    next_node->src[0] && same_or_view_of(next_node->src[0], node) &&
                    next_node->src[0]->data == node->data &&
                    next_node->type == GGML_TYPE_F32 && ggml_is_contiguous(next_node) &&
                    ggml_nelements(next_node) == a_->ne[1] &&
                    is_dead_outside(node, i + 1, i1)) {
                    fuse_kind = 26;
                    fuse_end_idx = i1;
                    fuse_out = next_node;
                }
            } else if (a_->type == GGML_TYPE_Q8_0 && (a_->ne[0] & 31) == 0 && (a_->ne[1] & 1) == 0 &&
                       ((reinterpret_cast<uintptr_t>(a_->data) | a_->nb[1]) & 1u) == 0) {
                // f27: Q8_0 MV(beta_alpha [k, 2*H]) + ADD/SOFTPLUS/MUL(alpha->gate) + SIGMOID(beta)
                const uint32_t nh = static_cast<uint32_t>(a_->ne[1] >> 1);
                const uintptr_t base_p = reinterpret_cast<uintptr_t>(node->data);
                const size_t half_bytes = static_cast<size_t>(nh) * 4u;
                if (next_node->op == GGML_OP_ADD && next_node->src[0] && next_node->src[1]) {
                    const ggml_tensor* a_view = same_or_view_of(next_node->src[0], node) ? next_node->src[0]
                                              : (same_or_view_of(next_node->src[1], node) ? next_node->src[1] : nullptr);
                    const ggml_tensor* dt_b = (a_view == next_node->src[0]) ? next_node->src[1] : next_node->src[0];
                    const int i2_ = next_real_idx(i1);
                    const int i3_ = (i2_ >= 0) ? next_real_idx(i2_) : -1;
                    const int i4_ = (i3_ >= 0) ? next_real_idx(i3_) : -1;
                    if (a_view && dt_b && i4_ >= 0) {
                        ggml_tensor* n2 = cgraph->nodes[i2_];
                        ggml_tensor* n3 = cgraph->nodes[i3_];
                        ggml_tensor* n4 = cgraph->nodes[i4_];
                        if (n2->op == GGML_OP_UNARY && op_i32(n2, 0) == GGML_UNARY_OP_SOFTPLUS &&
                            n2->src[0] == next_node && can_skip_producer(next_node) && can_skip_producer(n2) &&
                            n3->op == GGML_OP_MUL && (n3->src[0] == n2 || n3->src[1] == n2) &&
                            n4->op == GGML_OP_UNARY && op_i32(n4, 0) == GGML_UNARY_OP_SIGMOID &&
                            n4->src[0] && same_or_view_of(n4->src[0], node)) {
                            const ggml_tensor* alog = (n3->src[0] == n2) ? n3->src[1] : n3->src[0];
                            const uintptr_t ap = reinterpret_cast<uintptr_t>(a_view->data);
                            const uintptr_t bp = reinterpret_cast<uintptr_t>(n4->src[0]->data);
                            const bool halves_ok = (bp == base_p && ap == base_p + half_bytes) ||
                                                   (ap == base_p && bp == base_p + half_bytes);
                            if (halves_ok && alog && dt_b->type == GGML_TYPE_F32 && alog->type == GGML_TYPE_F32 &&
                                n3->type == GGML_TYPE_F32 && n4->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(a_view) && ggml_is_contiguous(n4->src[0]) &&
                                ggml_is_contiguous(dt_b) && ggml_is_contiguous(alog) &&
                                ggml_is_contiguous(n3) && ggml_is_contiguous(n4) &&
                                ggml_nelements(n3) == nh && ggml_nelements(n4) == nh &&
                                dt_b->ne[1] == 1 && dt_b->ne[2] == 1 && dt_b->ne[3] == 1 &&
                                alog->ne[1] == 1 && alog->ne[2] == 1 && alog->ne[3] == 1 &&
                                (nh % dt_b->ne[0]) == 0 && (nh % alog->ne[0]) == 0 &&
                                is_dead_outside(node, i + 1, i4_)) {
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

        // Fusion 30: ggml_conv_2d composite graph (IM2COL + RESHAPE + MUL_MAT + RESHAPE + PERMUTE + CONT) -> Direct Implicit-GEMM WMMA!
        static const bool no_wmma_conv_f = std::getenv("GGML_KFD_NO_WMMA") != nullptr;
        if (fuse_kind == 0 && !no_fuse && !no_wmma_conv_f && node->op == GGML_OP_IM2COL &&
            op_i32(node, 6) == 1 && next_node && next_node->op == GGML_OP_MUL_MAT &&
            node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
            const int i2 = next_real_idx(i1);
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
                get_use_cnt(node) == 3u && get_use_cnt(r1) == 1u &&
                r2->data == ker->data && ggml_is_contiguous(ker) &&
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
                if (r3->src[0] == next_node && r3->view_src == next_node && p->view_src == next_node &&
                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r3->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(p->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    get_use_cnt(next_node) == 5u && get_use_cnt(r3) == 1u && get_use_cnt(p) == 1u &&
                    cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
                    cont->ne[0] == ow && cont->ne[1] == oh && cont->ne[2] == cout && cont->ne[3] == nb &&
                    p->nb[0] == 4u && p->nb[1] == static_cast<size_t>(ow) * 4u &&
                    p->nb[2] == static_cast<size_t>(ow) * oh * nb * 4u &&
                    p->nb[3] == static_cast<size_t>(ow) * oh * 4u &&
                    kw <= 3u && kh <= 3u && op_i32(node, 0) == 1 && op_i32(node, 1) == 1 &&
                    op_i32(node, 4) == 1 && op_i32(node, 5) == 1 &&
                    (ker->type == GGML_TYPE_F16 || ker->type == GGML_TYPE_F32) &&
                    inp->type == GGML_TYPE_F32 && inp->nb[0] == 4u &&
                    cin >= 16u && cout >= 32u && ow * oh >= 64u) {
                    fuse_kind = 30;
                    fuse_end_idx = i2;
                    fuse_out = cont;
                }
            }
        }
        // Fusion 31: ggml_conv_3d composite graph (IM2COL_3D + RESHAPE + MUL_MAT + RESHAPE + PERMUTE + CONT) -> Direct Implicit-GEMM WMMA!
        if (fuse_kind == 0 && !no_fuse && !no_wmma_conv_f && node->op == GGML_OP_IM2COL_3D &&
            next_node && next_node->op == GGML_OP_MUL_MAT &&
            node->src[0] && node->src[1] && next_node->src[0] && next_node->src[1]) {
            const int i2 = next_real_idx(i1);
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
                get_use_cnt(node) == 3u && get_use_cnt(r1) == 1u &&
                r2->data == ker->data && ggml_is_contiguous(ker)) {
                const ggml_tensor* p = cont->src[0];
                const ggml_tensor* r3 = p->src[0];
                const uint32_t IC = static_cast<uint32_t>(op_i32(node, 9));
                const uint32_t OC = (IC > 0u) ? static_cast<uint32_t>(ker->ne[3] / IC) : 0u;
                const uint32_t N  = (IC > 0u) ? static_cast<uint32_t>(inp->ne[3] / IC) : 0u;
                const uint32_t kw = static_cast<uint32_t>(ker->ne[0]);
                const uint32_t kh = static_cast<uint32_t>(ker->ne[1]);
                const uint32_t kd = static_cast<uint32_t>(ker->ne[2]);
                const uint32_t ow = static_cast<uint32_t>(node->ne[1]);
                const uint32_t oh = static_cast<uint32_t>(node->ne[2]);
                const uint32_t od = (N > 0u) ? static_cast<uint32_t>(node->ne[3] / N) : 0u;
                if (IC >= 16u && OC >= 32u && N > 0u && od > 0u &&
                    r2->ne[0] == node->ne[0] && r2->ne[1] == OC && r2->ne[2] == 1 && r2->ne[3] == 1 &&
                    r3->src[0] == next_node && r3->view_src == next_node && p->view_src == next_node &&
                    !(next_node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(r3->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(p->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    get_use_cnt(next_node) == 5u && get_use_cnt(r3) == 1u && get_use_cnt(p) == 1u &&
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
                    ow * oh * od >= 64u) {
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
            next_node->src[0] && can_skip_producer(next_node) &&
            node->type == GGML_TYPE_F32 && node->src[0] && node->src[2]) {
            const int i2 = next_real_idx(i1);
            ggml_tensor* n2 = (i2 >= 0) ? cgraph->nodes[i2] : nullptr;
            if (n2 && n2->op == GGML_OP_MUL && n2->src[0] && n2->src[1] &&
                (n2->src[0] == next_node || n2->src[1] == next_node)) {
                const ggml_tensor* other_fa = (n2->src[0] == next_node) ? n2->src[1] : n2->src[0];
                const ggml_tensor* gate = next_node->src[0];
                const int64_t dv_f = node->ne[0];
                const int64_t nh_f = node->ne[1];
                const int64_t nq_f = node->ne[2];
                const int64_t nb_f = node->ne[3];
                if (same_or_view_of(other_fa, node) && other_fa->data == node->data &&
                    other_fa->ne[0] == dv_f && other_fa->ne[1] == nh_f && other_fa->ne[2] == nq_f && other_fa->ne[3] == nb_f &&
                    ggml_is_contiguous(other_fa) &&
                    node->src[2]->ne[0] == dv_f && node->src[0]->ne[2] == nh_f &&
                    node->src[0]->ne[1] == nq_f && node->src[0]->ne[3] == nb_f &&
                    gate->type == GGML_TYPE_F32 && n2->type == GGML_TYPE_F32 &&
                    gate->nb[0] == 4u && n2->nb[0] == 4u && ggml_is_contiguous(n2) &&
                    gate->ne[0] == dv_f && gate->ne[1] == nh_f && gate->ne[2] == nq_f && gate->ne[3] == nb_f &&
                    n2->ne[0] == dv_f && n2->ne[1] == nh_f && n2->ne[2] == nq_f && n2->ne[3] == nb_f &&
                    (dv_f & 3) == 0 && aligned16(gate->data) && aligned16(node->data) && aligned16(n2->data) &&
                    ((gate->nb[1] | gate->nb[2] | gate->nb[3]) & 15u) == 0 &&
                    !ranges_overlap(tensor_range(gate), tensor_range(node)) &&
                    !ranges_overlap(tensor_range(gate), tensor_range(n2)) &&
                    is_dead_outside(node, i + 1, i2)) {
                    fuse_kind = 32;
                    fuse_umode = (op_i32(next_node, 0) == GGML_UNARY_OP_SIGMOID) ? 0 : 1;
                    fuse_end_idx = i2;
                    fuse_out = n2;
                    extra_srcs[0] = gate;
                    extra_cnt = 1;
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
            u.gdn_l2_idx = (fuse_kind == 0 || fuse_kind == 11) ? gdn_l2_map[i] : -1;
            u.conv_pf_idx = (fuse_kind == 37) ? conv_pf_map[i] : -1;
            if (fuse_kind == 9) u.moe_slot_idx = cur_moe_swiglu_idx++;
            else if (fuse_kind == 14) u.moe_slot_idx = cur_moe_down_idx++;
            else if (fuse_kind == 34) u.moe_slot_idx = cur_mega_router_idx++;
            else if (fuse_kind == 35) u.moe_slot_idx = 128u + cur_mega_ffn_idx++;
            const bool w8b_gdn_scratch = kfd_w8b_gemm_enabled() && node->op == GGML_OP_MUL_MAT &&
                node->src[0] && node->src[1] &&
                w8b_wmma_sk64_factor(node->src[0], static_cast<uint32_t>(node->src[0]->ne[1]),
                    static_cast<uint32_t>(node->src[1]->ne[1]), static_cast<uint32_t>(node->src[0]->ne[0]),
                    static_cast<uint32_t>(node->src[1]->ne[2] * node->src[1]->ne[3])) > 1u;
            const bool f37_scr = (fuse_kind == 37 && conv_pf_infos[u.conv_pf_idx].mid_gr != nullptr);
            u.uses_scratch = uses_scratch || node->op == GGML_OP_FLASH_ATTN_BACK || w8b_gdn_scratch || f37_scr ||
                             fuse_kind == 29 || fuse_kind == 30 || fuse_kind == 31 || fuse_kind == 32;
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
                if (fuse_kind == 11 || fuse_kind == 32 || fuse_kind == 34) push_w(node);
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
                if (fuse_kind != 7 && fuse_kind != 8 && fuse_kind != 9 && fuse_kind != 10 && fuse_kind != 14 && fuse_kind != 35 && fuse_kind != 37) {
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor* st = node->src[s];
                        if (!st) continue;
                        if (fuse_kind == 11 && u.gdn_l2_idx >= 0) {
                            const GdnL2Info& gi = gdn_l2_infos[u.gdn_l2_idx];
                            if (s == 0 && gi.q_raw) st = gi.q_raw;
                            if (s == 1 && gi.k_raw) st = gi.k_raw;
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

    // Phase 1.5: Wave-6A Intra-WG Zero-Barrier Mega-GDN Fusion (f20 CONV_STATE_SSM_SILU + f11 GDN_S128_L2 [+ f28 RMS_NORM_MUL_GATE] -> f34)
    static const bool no_mega = (std::getenv("GGML_KFD_NO_MEGA") != nullptr);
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
            const uint32_t nr = static_cast<uint32_t>(cnode->ne[1]);
            const uint32_t ns_c = static_cast<uint32_t>(cnode->ne[2]);
            if (ns_c != 1u || !uc.fuse_out || !uc.fuse_out2 || (uc.fuse_out->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            const MemRange conv_out_r = tensor_range(uc.fuse_out);
            int gi_idx = -1;
            const size_t lim = std::min(op_units.size(), ui + 12u);
            for (size_t uj = ui + 1u; uj < lim; ++uj) {
                if (op_units[uj].mega_dead) continue;
                if (op_units[uj].fuse_kind == 11) {
                    const ggml_tensor* gn = cgraph->nodes[op_units[uj].node_idx];
                    const GdnL2Info* l2 = (op_units[uj].gdn_l2_idx >= 0) ? &gdn_l2_infos[op_units[uj].gdn_l2_idx] : nullptr;
                    const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : gn->src[0];
                    const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : gn->src[1];
                    const ggml_tensor* v = gn->src[2];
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
            if (!is_dead_outside(uc.fuse_out, uc.fuse_end_idx + 1, ug.fuse_end_idx)) continue;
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
                            bool can_pull_ng = true;
                            for (size_t um = static_cast<size_t>(gi_idx) + 1u; um < uk; ++um) {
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

            ug.fuse_kind = 36;
            ug.mega_aux_idx = uc.node_idx;
            ug.mega_t0 = uc.extra_srcs[0];
            ug.mega_t1 = uc.fuse_out2;
            ug.mega_u0 = q_ch;
            ug.mega_u1 = k_ch;
            ug.mega_u2 = v_ch;
            ug.mega_slot_idx = next_mega_slot++;
            ug.mega_has_ng = (ng_idx >= 0);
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
            mr_r(gn->src[3]); mr_r(gn->src[4]); mr_r(gn->src[5]);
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

    // Phase 2: Universal Dependency-Preserving Wave-Level Local List Scheduler (DAG Barrier Coalescing!)
    const size_t n_units = op_units.size();
    static thread_local std::vector<uint32_t> sched_order;
    sched_order.clear();
    sched_order.reserve(n_units);
    bool has_moe_prefill = false;
    for (const auto& u_ : op_units) {
        const ggml_tensor* un_ = cgraph->nodes[u_.node_idx];
        if ((un_->op == GGML_OP_MUL_MAT_ID && un_->src[2] && un_->src[2]->ne[1] >= 8) || u_.fuse_kind == 29) {
            has_moe_prefill = true; break;
        }
    }
    if (no_sched || strict_barrier || has_moe_prefill || n_units < 2u) {
        for (uint32_t u = 0u; u < n_units; ++u) sched_order.push_back(u);
    } else {
        constexpr uint32_t kWin = 32u;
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
                bool is_raw = uu.is_anchor || vv.is_anchor || (uu.uses_scratch && vv.uses_scratch) ||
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
            bool progress = true;
            while (progress) {
                progress = false;
                while (min_unsched < n_units && scheduled[min_unsched]) ++min_unsched;
                const uint32_t hi = std::min<uint32_t>(static_cast<uint32_t>(n_units), min_unsched + kWin);
                for (uint32_t v = min_unsched; v < hi; ++v) {
                    if (!scheduled[v] && in_deg[v] == 0u && min_wave[v] <= cur_wave) {
                        scheduled[v] = 1u;
                        if (op_units[v].uses_scratch) wave_scr.push_back(v);
                        else wave_buf.push_back(v);
                        progress = true;
                    }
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
            // Emit RAW-triggered ops FIRST in the wave so 1 full barrier() clears both dirty_writes & dirty_reads
            // instead of emitting barrier_flush_only() followed immediately by barrier()!
            for (uint32_t u : wave_buf) if (raw_wave[u] == cur_wave) emit_wave_u(u);
            for (uint32_t u : wave_buf) if (raw_wave[u] != cur_wave) emit_wave_u(u);
            for (uint32_t u : wave_scr) emit_wave_u(u);
            ++cur_wave;
        }
    }

    // Phase 3: Hazard-tracked PM4 dispatch over scheduled OpUnit order
    static thread_local std::vector<MemRange> dirty_writes;
    static thread_local std::vector<MemRange> dirty_reads;
    dirty_writes.clear();
    dirty_reads.clear();
    if (dirty_writes.capacity() < 32) dirty_writes.reserve(32);
    if (dirty_reads.capacity() < 64) dirty_reads.reserve(64);
    uintptr_t dw_min = UINTPTR_MAX, dw_max = 0;
    uintptr_t dr_min = UINTPTR_MAX, dr_max = 0;
    auto push_dw = [&](const MemRange& r) {
        if (r.lo < r.hi) {
            dirty_writes.push_back(r);
            if (r.lo < dw_min) dw_min = r.lo;
            if (r.hi > dw_max) dw_max = r.hi;
        }
    };
    auto push_dr = [&](const MemRange& r) {
        if (r.lo < r.hi) {
            dirty_reads.push_back(r);
            if (r.lo < dr_min) dr_min = r.lo;
            if (r.hi > dr_max) dr_max = r.hi;
        }
    };
    auto overlaps_dw = [&](const MemRange& r) -> bool {
        if (r.lo >= r.hi || r.lo >= dw_max || dw_min >= r.hi) return false;
        for (const auto& w : dirty_writes) {
            if (r.lo < w.hi && w.lo < r.hi) return true;
        }
        return false;
    };
    auto overlaps_dr = [&](const MemRange& r) -> bool {
        if (r.lo >= r.hi || r.lo >= dr_max || dr_min >= r.hi) return false;
        for (const auto& rd : dirty_reads) {
            if (r.lo < rd.hi && rd.lo < r.hi) return true;
        }
        return false;
    };
    bool scratch_dirty = false;
    uint32_t real_launches = 0u;

    for (size_t ui = 0; ui < sched_order.size(); ++ui) {
        const OpUnit& unit = op_units[sched_order[ui]];
        int i = unit.node_idx;
        ggml_tensor* node = cgraph->nodes[i];
        const int fuse_kind = unit.fuse_kind;
        ggml_tensor* fuse_out = unit.fuse_out;
        ggml_tensor* fuse_out2 = unit.fuse_out2;
        ggml_tensor* fuse_out3 = unit.fuse_out3;
        const ggml_tensor* const* extra_srcs = unit.extra_srcs;
        const uint32_t extra_cnt = unit.extra_cnt;
        const int fuse_umode = unit.fuse_umode;
        const ggml_tensor* sw_ag = unit.sw_ag;
        const ggml_tensor* sw_au = unit.sw_au;
        const ggml_tensor* f24_rope = unit.f24_rope;
        const ggml_tensor* f24_set_rows = unit.f24_set_rows;
        const uint32_t f27_beta_first = unit.f27_beta_first;
        const float fuse_f0 = unit.fuse_f0, fuse_f1 = unit.fuse_f1;
        const float fuse_f2 = unit.fuse_f2, fuse_f3 = unit.fuse_f3;
        const int gdn_l2_idx = unit.gdn_l2_idx;
        const bool uses_scratch = unit.uses_scratch;
        const bool mutates_opt_srcs = unit.mutates_opt_srcs;
        const MemRange* op_reads = unit_reads.data() + unit.read_off;
        const uint32_t n_op_reads = unit.read_cnt;
        const MemRange* op_writes = unit_writes.data() + unit.write_off;
        const uint32_t n_op_writes = unit.write_cnt;
        if (__builtin_expect(kfd_trace, 0)) {
            std::fprintf(stderr, "[kfd] node %d op=%s f=%d data=%p src0=%p src1=%p\n", i,
                         ggml_op_name(node->op), fuse_kind, node->data,
                         node->src[0] ? node->src[0]->data : nullptr,
                         node->src[1] ? node->src[1]->data : nullptr);
        }

        // Split RAW (requires cache invalidate) vs WAR/WAW-only (requires wave flush only, preserves GL1/GLV/GLK)
        bool need_inv_barrier = strict_barrier && (!dirty_writes.empty() || !dirty_reads.empty());
        bool need_flush_barrier = false;
        if (!need_inv_barrier && (!dirty_writes.empty() || !dirty_reads.empty())) {
            const bool uses_scratch_eff = uses_scratch;
            if (uses_scratch_eff && scratch_dirty) {
                need_inv_barrier = true;
            } else {
                for (uint32_t r_ = 0; !need_inv_barrier && r_ < n_op_reads; ++r_) {
                    if (overlaps_dw(op_reads[r_])) { need_inv_barrier = true; break; }
                }
                if (!need_inv_barrier) {
                    for (uint32_t w_ = 0; !need_flush_barrier && w_ < n_op_writes; ++w_) {
                        if (overlaps_dr(op_writes[w_]) || overlaps_dw(op_writes[w_])) {
                            need_flush_barrier = true; break;
                        }
                    }
                }
            }
        }

        if (need_inv_barrier) {
            ++stat_barriers;
            if (!runtime.barrier()) {
                if (do_capture) runtime.abort_capture();
            std::fprintf(stderr, "ggml-kfd: barrier failed: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            dirty_writes.clear();
            dirty_reads.clear();
            dw_min = UINTPTR_MAX; dw_max = 0;
            dr_min = UINTPTR_MAX; dr_max = 0;
            scratch_dirty = false;
            ctx->registry->clear_in_use();
        } else if (need_flush_barrier) {
            ++stat_flush_barriers;
            if (!runtime.barrier_flush_only()) {
                if (do_capture) runtime.abort_capture();
            std::fprintf(stderr, "ggml-kfd: barrier_flush_only failed: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            dirty_reads.clear();
            dr_min = UINTPTR_MAX; dr_max = 0;
            ctx->registry->clear_in_use();
        }

        bool fused_ok = false;
        bool f34_populated_tasks = false;
        void* f34_tasks_buf = nullptr;
        if (fuse_kind == 1) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                const bool use256 = (ne0_ >= 1024u) || (ne0_ >= 256u && rows <= 64u);
                if (kfd_w12_lay_enabled() && use256) {
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                    const bool use_nt = (rows * ne0_ * 4ULL) >= (24ULL << 20);
                    ArgBuf args;
                    args.ptr(x->data); args.ptr(w->data); args.ptr(fuse_out->data);
                    args.u32(ne0_); args.u32(ne1_); args.u32(ne2_); args.u32(ne3_);
                    args.u64(x->nb[1]); args.u64(x->nb[2]); args.u64(x->nb[3]);
                    args.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                    args.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                    args.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                    args.u64(fuse_out->nb[1]); args.u64(fuse_out->nb[2]); args.u64(fuse_out->nb[3]);
                    args.f32(op_f32(node, 0)); args.f32(1.0f / static_cast<float>(ne0_));
                    args.u32(fd_ne1.mul); args.u32(fd_ne1.sh); args.u32(fd_ne2.mul); args.u32(fd_ne2.sh);
                    fused_ok = launch_args(runtime, use_nt ? "k_w12_rms_norm_mul_f32_v4_256_nt" : "k_w12_rms_norm_mul_f32_v4_256",
                                           static_cast<uint32_t>(rows), 1, 1, 256u, 1, 1, args);
                } else {
                    ArgBuf args;
                    args.ptr(x->data); args.ptr(w->data); args.ptr(fuse_out->data);
                    args.u32(ne0_); args.u32(ne1_); args.u32(ne2_); args.u32(ne3_);
                    args.u64(x->nb[1]); args.u64(x->nb[2]); args.u64(x->nb[3]);
                    args.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                    args.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                    args.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                    args.u64(fuse_out->nb[1]); args.u64(fuse_out->nb[2]); args.u64(fuse_out->nb[3]);
                    args.f32(op_f32(node, 0));
                    const char* kn = use256 ? "k_rms_norm_mul_f32_v4_256" : "k_rms_norm_mul_f32_v4_32";
                    const uint32_t gx_rn = use256 ? static_cast<uint32_t>(rows) : grid_for(rows, 8);
                    fused_ok = launch_args(runtime, kn, gx_rn, 1, 1, 256u, 1, 1, args);
                }
            }
        } else if (fuse_kind == 24) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const ggml_tensor* rn = f24_rope;
            const ggml_tensor* pos = rn->src[1];
            const ggml_tensor* freq = rn->src[2];
            const int n_dims = op_i32(rn, 1);
            const int mode = op_i32(rn, 2);
            const int n_ctx_orig = op_i32(rn, 4);
            const bool truncate = op_i32(rn, 3) == 0;
            const float freq_base = op_f32(rn, 5);
            const float freq_scale = op_f32(rn, 6);
            const float ext_factor = op_f32(rn, 7);
            const float attn_factor = op_f32(rn, 8);
            const float beta_fast = op_f32(rn, 9);
            const float beta_slow = op_f32(rn, 10);
            const int n_offs = op_i32(rn, 15);
            const int32_t s0 = op_i32(rn, 11), s1 = op_i32(rn, 12);
            const int32_t s2 = op_i32(rn, 13), s3 = op_i32(rn, 14);
            const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
            auto corr_dim = [&](float n_rot) -> float {
                return static_cast<float>(n_dims) *
                       std::log(static_cast<float>(n_ctx_orig) / (n_rot * 2.0f * KFD_PI)) /
                       (2.0f * std::log(freq_base));
            };
            float corr0 = corr_dim(beta_fast);
            float corr1 = corr_dim(beta_slow);
            if (truncate) { corr0 = std::floor(corr0); corr1 = std::ceil(corr1); }
            corr0 = std::max(0.0f, corr0);
            corr1 = std::min(static_cast<float>(n_dims - 1), corr1);
            float mscale = attn_factor;
            if (ext_factor != 0.0f) mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
            const uint32_t ne0_ = static_cast<uint32_t>(rn->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(rn->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(rn->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(rn->ne[3]);
            const uint32_t rows = ne1_ * ne2_ * ne3_;
            const ggml_tensor* sr = f24_set_rows;
            if (kfd_w12_lay_enabled() && rows > 0u) {
                const uint32_t npairs = static_cast<uint32_t>(n_dims) >> 1;
                const bool rn_al16 = (sr != nullptr) ||
                    (aligned16(rn->data) && ((rn->nb[1] | rn->nb[2] | rn->nb[3]) & 15u) == 0u);
                const bool use_reg = rn_al16 && (ne0_ <= 256u) && (n_offs == 0) &&
                    (mode == 0 || npairs == 16u || npairs == 32u || npairs == 64u || npairs == 128u);
                const uint32_t h_chunk = (ne1_ >= 4u && rows >= 1280u) ? 4u : ((ne1_ >= 2u && rows >= 640u) ? 2u : 1u);
                const uint32_t h_groups = (ne1_ + h_chunk - 1u) / h_chunk;
                const uint32_t total_work = h_groups * ne2_ * ne3_;
                const uint32_t wpw = (total_work <= 64u) ? 1u : 4u;
                const uint32_t sect_dims_u = static_cast<uint32_t>(s0 + s1 + s2 + s3);
                const KfdFastDiv32 fd_sect = kfd_make_fast_div32(sect_dims_u > 0u ? sect_dims_u : 1u);
                const KfdFastDiv32 fd_hg   = kfd_make_fast_div32(h_groups);
                const KfdFastDiv32 fd_ne2  = kfd_make_fast_div32(ne2_);
                const float inv_corr = (ext_factor != 0.0f) ? (1.0f / std::max(0.001f, corr1 - corr0)) : 0.0f;
                const bool use_nt = use_reg && (sr == nullptr) && (static_cast<uint64_t>(rows) * ne0_ * 4ULL >= (24ULL << 20));
                const char* kn = use_reg
                    ? (use_nt ? "k_w12_rms_norm_mul_rope_f32_reg_nt" : "k_w12_rms_norm_mul_rope_f32_reg")
                    : "k_w12_rms_norm_mul_rope_f32_lds";
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(w->data); fa.ptr(rn->data);
                fa.ptr(pos->data); fa.ptr(freq ? freq->data : nullptr);
                fa.ptr(sr ? sr->src[2]->data : nullptr);
                fa.ptr(sr ? sr->src[1]->data : nullptr);
                fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                fa.u32(static_cast<uint32_t>(n_dims)); fa.u32(static_cast<uint32_t>(mode)); fa.u32(static_cast<uint32_t>(n_offs));
                fa.u32(static_cast<uint32_t>(s0)); fa.u32(static_cast<uint32_t>(s1));
                fa.u32(static_cast<uint32_t>(s2)); fa.u32(static_cast<uint32_t>(s3));
                fa.u32(fd_sect.mul); fa.u32(fd_sect.sh);
                fa.f32(op_f32(node, 0)); fa.f32(1.0f / static_cast<float>(ne0_));
                fa.f32(std::log2(theta_scale)); fa.f32(freq_scale);
                fa.f32(ext_factor); fa.f32(mscale); fa.f32(corr0); fa.f32(inv_corr); fa.f32(1.0f);
                fa.u32(sr && sr->src[1]->type == GGML_TYPE_I64 ? 1u : 0u);
                fa.u32(wpw); fa.u32(h_chunk); fa.u32(h_groups);
                fa.u32(fd_hg.mul); fa.u32(fd_hg.sh); fa.u32(fd_ne2.mul); fa.u32(fd_ne2.sh);
                fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                fa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                fa.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                fa.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                fa.u64(rn->nb[1]); fa.u64(rn->nb[2]); fa.u64(rn->nb[3]);
                fa.u64(sr ? sr->src[2]->nb[1] : 0u);
                fa.u64(sr ? sr->src[1]->nb[0] : 0u);
                fused_ok = launch_args(runtime, kn, grid_for(total_work, wpw), 1, 1, wpw * 32u, 1, 1, fa);
            } else {
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(w->data); fa.ptr(rn->data);
                fa.ptr(pos->data); fa.ptr(freq ? freq->data : nullptr);
                fa.ptr(sr ? sr->src[2]->data : nullptr);
                fa.ptr(sr ? sr->src[1]->data : nullptr);
                fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                fa.u32(static_cast<uint32_t>(n_dims)); fa.u32(static_cast<uint32_t>(mode)); fa.u32(static_cast<uint32_t>(n_offs));
                fa.u32(static_cast<uint32_t>(s0)); fa.u32(static_cast<uint32_t>(s1));
                fa.u32(static_cast<uint32_t>(s2)); fa.u32(static_cast<uint32_t>(s3));
                fa.f32(op_f32(node, 0)); fa.f32(theta_scale); fa.f32(freq_scale);
                fa.f32(ext_factor); fa.f32(mscale); fa.f32(corr0); fa.f32(corr1); fa.f32(1.0f);
                fa.u32(sr && sr->src[1]->type == GGML_TYPE_I64 ? 1u : 0u);
                fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                fa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                fa.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                fa.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                fa.u64(rn->nb[1]); fa.u64(rn->nb[2]); fa.u64(rn->nb[3]);
                fa.u64(sr ? sr->src[2]->nb[1] : 0u);
                fa.u64(sr ? sr->src[1]->nb[0] : 0u);
                fused_ok = launch_args(runtime, "k_rms_norm_mul_rope_f32", rows, 1, 1, 32, 1, 1, fa);
            }
        } else if (fuse_kind == 2 || fuse_kind == 4) {
            const ggml_tensor* ux = node->src[0];
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            if (ggml_is_contiguous(ux)) {
                ArgBuf args;
                args.ptr(ux->data); args.ptr(extra_srcs[0]->data); args.ptr(fuse_out->data); args.u32(n);
                fused_ok = launch_args(runtime, fuse_kind == 2 ? "k_silu_mul_f32_v4" : "k_sigmoid_mul_f32_v4",
                                       grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
            } else if (kfd_w12_lay_enabled() && n > 0u && ux->ne[0] >= 4) {
                const uint32_t u_ne0 = static_cast<uint32_t>(ux->ne[0]);
                const uint32_t u_ne1 = static_cast<uint32_t>(ux->ne[1]);
                const uint32_t u_ne2 = static_cast<uint32_t>(ux->ne[2]);
                const uint32_t u_ne3 = static_cast<uint32_t>(ux->ne[3]);
                const uint32_t total4 = n >> 2;
                const KfdFastDiv32 fd_n4  = kfd_make_fast_div32(u_ne0 >> 2);
                const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(u_ne1);
                const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(u_ne2);
                const bool use_nt = (static_cast<uint64_t>(n) * 4ULL) >= (24ULL << 20);
                const char* kn = (fuse_kind == 2)
                    ? (use_nt ? "k_w12_silu_strided_mul_f32_v4_nt" : "k_w12_silu_strided_mul_f32_v4")
                    : (use_nt ? "k_w12_sigmoid_strided_mul_f32_v4_nt" : "k_w12_sigmoid_strided_mul_f32_v4");
                ArgBuf args;
                args.ptr(ux->data); args.ptr(extra_srcs[0]->data); args.ptr(fuse_out->data);
                args.u32(u_ne0); args.u32(u_ne1); args.u32(u_ne2); args.u32(u_ne3);
                args.u64(ux->nb[1]); args.u64(ux->nb[2]); args.u64(ux->nb[3]);
                args.u32(fd_n4.mul); args.u32(fd_n4.sh);
                args.u32(fd_ne1.mul); args.u32(fd_ne1.sh); args.u32(fd_ne2.mul); args.u32(fd_ne2.sh);
                args.u32(total4);
                fused_ok = launch_args(runtime, kn, grid_for(total4, 1024u), 1, 1, 256, 1, 1, args);
            } else {
                ArgBuf args;
                args.ptr(ux->data); args.ptr(extra_srcs[0]->data); args.ptr(fuse_out->data);
                args.u32(static_cast<uint32_t>(ux->ne[0])); args.u32(static_cast<uint32_t>(ux->ne[1]));
                args.u32(static_cast<uint32_t>(ux->ne[2])); args.u32(static_cast<uint32_t>(ux->ne[3]));
                args.u64(ux->nb[1]); args.u64(ux->nb[2]); args.u64(ux->nb[3]);
                fused_ok = launch_args(runtime, fuse_kind == 2 ? "k_silu_strided_mul_f32_v4" : "k_sigmoid_strided_mul_f32_v4",
                                       grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
            }
        } else if (fuse_kind == 3) {
            fused_ok = try_fast_mv_fused(node, fuse_out, extra_srcs[0]);
        } else if (fuse_kind == 5) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            ArgBuf args;
            args.ptr(node->src[0]->data); args.ptr(fuse_out->data); args.u32(n);
            args.f32(op_f32(node, 0)); args.f32(op_f32(node, 1)); args.u32(static_cast<uint32_t>(fuse_umode));
            fused_ok = launch_args(runtime, "k_scale_unary_f32_v4", grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
        } else if (fuse_kind == 6) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            ArgBuf args;
            args.ptr(node->src[0]->data); args.ptr(fuse_out->data); args.u32(n);
            args.f32(op_f32(fuse_out, 0)); args.f32(op_f32(fuse_out, 1)); args.u32(static_cast<uint32_t>(fuse_umode));
            fused_ok = launch_args(runtime, "k_unary_scale_f32_v4", grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
        } else if (fuse_kind == 7) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            ArgBuf args;
            for (uint32_t a_ = 0; a_ < 8u; ++a_) args.ptr((a_ < extra_cnt) ? extra_srcs[a_]->data : extra_srcs[0]->data);
            args.ptr(fuse_out->data); args.u32(n); args.u32(extra_cnt);
            fused_ok = launch_args(runtime, "k_add_multi_f32_v4", grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
        } else if (fuse_kind == 8) {
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t m8 = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            if (m8 >= 2u && m8 <= 8u && kfd_w9a_mm_enabled()) {
                const uint32_t mtier8 = (m8 <= 4u) ? 4u : 8u;
                const KfdRegistry::ZipEntry* zg8 = nullptr;
                const KfdRegistry::ZipEntry* zu8 = nullptr;
                if (kfd_w12_spec_enabled() && sw_ag->type == GGML_TYPE_BF16 && n <= 8192u && k >= 256u &&
                    !kfd_zip_disabled() && !is_tensor_written(sw_ag) && !is_tensor_written(sw_au)) {
                    zg8 = ctx->registry->find_zip(sw_ag);
                    zu8 = ctx->registry->find_zip(sw_au);
                }
                if (zg8 && zu8 && zg8->fmt == zu8->fmt && (zg8->fmt == 1 || zg8->fmt == 2 || zg8->fmt == 3)) {
                    char zk8[64];
                    if (zg8->fmt == 3) {
                        ArgBuf za;
                        za.ptr(zg8->ptr); za.ptr(zu8->ptr); za.ptr(node->src[1]->data); za.ptr(fuse_out->data);
                        za.u32(n); za.u32(m8); za.u32(k);
                        za.u64(zg8->esc_off_byte); za.u32(static_cast<uint32_t>(zg8->esc_dat_byte));
                        za.u64(zu8->esc_off_byte); za.u32(static_cast<uint32_t>(zu8->esc_dat_byte));
                        za.u64(node->src[1]->nb[1]); za.u64(fuse_out->nb[0]); za.u64(fuse_out->nb[1]);
                        std::snprintf(zk8, sizeof(zk8), "k_w12_sp_swiglu_sk_zip3c_bf16_m%u_slc", mtier8);
                        fused_ok = launch_args(runtime, zk8, n, 1, 1, 128, 1, 1, za);
                    } else {
                        ArgBuf za;
                        za.ptr(zg8->ptr); za.ptr(zu8->ptr); za.ptr(node->src[1]->data); za.ptr(fuse_out->data);
                        za.u32(n); za.u32(m8); za.u32(k); za.u64(zg8->row_stride);
                        za.u64(zg8->esc_off_byte); za.u64(zg8->esc_dat_byte);
                        za.u64(zu8->esc_off_byte); za.u64(zu8->esc_dat_byte);
                        za.u64(node->src[1]->nb[1]); za.u64(fuse_out->nb[0]); za.u64(fuse_out->nb[1]);
                        std::snprintf(zk8, sizeof(zk8), "k_w12_sp_swiglu_sk_%s_bf16_m%u_slc",
                                      zg8->fmt == 1 ? "zip" : "zip3", mtier8);
                        fused_ok = launch_args(runtime, zk8, n, 1, 1, 128, 1, 1, za);
                    }
                } else {
                    ArgBuf fa;
                    fa.ptr(sw_ag->data); fa.ptr(sw_au->data); fa.ptr(node->src[1]->data); fa.ptr(fuse_out->data);
                    fa.u32(n); fa.u32(m8); fa.u32(k);
                    fa.u64(sw_ag->nb[1]); fa.u64(sw_au->nb[1]);
                    fa.u64(node->src[1]->nb[1]); fa.u64(fuse_out->nb[0]); fa.u64(fuse_out->nb[1]);
                    char kname8[64];
                    const bool w12_raw_sk = kfd_w12_spec_enabled() && n <= 4096u &&
                        (((sw_ag->type == GGML_TYPE_BF16 || sw_ag->type == GGML_TYPE_F16) && k >= 512u) ||
                         (sw_ag->type == GGML_TYPE_Q8_0 && k >= 1024u));
                    if (w12_raw_sk) {
                        std::snprintf(kname8, sizeof(kname8), "k_w12_sp_swiglu_sk_%s_m%u_slc",
                                      type_suffix(sw_ag->type), mtier8);
                        fused_ok = launch_args(runtime, kname8, n, 1, 1, 128, 1, 1, fa);
                    } else {
                        std::snprintf(kname8, sizeof(kname8), "k_w9a_swiglu_%s_m%u_slc",
                                      type_suffix(sw_ag->type), mtier8);
                        fused_ok = launch_args(runtime, kname8, grid_for(n, 4), 1, 1, 128, 1, 1, fa);
                    }
                }
            } else {
            const bool use_sw_sk = (k >= 1024u) && (n <= 4096u);
            const KfdRegistry::ZipEntry* zg = nullptr;
            const KfdRegistry::ZipEntry* zu = nullptr;
            if (sw_ag->type == GGML_TYPE_BF16 && !kfd_zip_disabled() &&
                !is_tensor_written(sw_ag) && !is_tensor_written(sw_au)) {
                zg = ctx->registry->find_zip(sw_ag);
                zu = ctx->registry->find_zip(sw_au);
            }
            if (zg && zu && zg->fmt == zu->fmt && (zg->fmt == 1 || zg->fmt == 2)) {
                ArgBuf zargs;
                zargs.ptr(zg->ptr); zargs.ptr(zu->ptr); zargs.ptr(node->src[1]->data); zargs.ptr(fuse_out->data);
                zargs.u32(n); zargs.u32(k); zargs.u64(zg->row_stride);
                zargs.u64(zg->esc_off_byte); zargs.u64(zg->esc_dat_byte);
                zargs.u64(zu->esc_off_byte); zargs.u64(zu->esc_dat_byte);
                zargs.u64(fuse_out->nb[0]);
                const bool use_nt_z = kfd_use_nt_for(zg->zip_bytes + zu->zip_bytes);
                const char* zk = (zg->fmt == 2)
                    ? (use_sw_sk
                        ? (use_nt_z ? "k_mv_sk_swiglu_zip3_bf16_nt" : "k_mv_sk_swiglu_zip3_bf16")
                        : (use_nt_z ? "k_mv_swiglu_zip3_bf16_nt" : "k_mv_swiglu_zip3_bf16"))
                    : (use_sw_sk
                        ? (use_nt_z ? "k_mv_sk_swiglu_zip_bf16_nt" : "k_mv_sk_swiglu_zip_bf16")
                        : (use_nt_z ? "k_mv_swiglu_zip_bf16_nt" : "k_mv_swiglu_zip_bf16"));
                fused_ok = launch_args_static(runtime, zk, use_sw_sk ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, zargs);
            } else if (kfd_w12_mvq_enabled() && w12_mvq_type_ok(sw_ag->type, k, n)) {
                const bool use_w12_sk = w12_mvq_use_sk(sw_ag->type, n, k);
                const bool use_w12_slc = kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                         kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data);
                const char* w12_kn = w12_mvq_swiglu_kernel_name(sw_ag->type, use_w12_sk, use_w12_slc);
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                fused_ok = launch_args_static(runtime, w12_kn, use_w12_sk ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, args);
            } else {
                const char* ksfx = (sw_ag->type == GGML_TYPE_BF16) ? "bf16" :
                                   (sw_ag->type == GGML_TYPE_F16  ? "f16"  :
                                   (sw_ag->type == GGML_TYPE_Q8_0 ? "q8_0" : "q4_k"));
                const bool nt8 = (kfd_use_nt_for(static_cast<size_t>(n) * sw_ag->nb[1], sw_ag->data) ||
                                  kfd_use_nt_for(static_cast<size_t>(n) * sw_au->nb[1], sw_au->data)) &&
                                 (use_sw_sk || sw_ag->type == GGML_TYPE_F16 || sw_ag->type == GGML_TYPE_Q8_0 || sw_ag->type == GGML_TYPE_Q4_K);
                char kname[48];
                if (use_sw_sk && nt8 && sw_ag->type == GGML_TYPE_Q8_0 && k >= 4096u && kfd_w9b_mv_enabled()) {
                    std::snprintf(kname, sizeof(kname), "k_w9b_mv_sk_swiglu_q8_0_slc");
                } else {
                    std::snprintf(kname, sizeof(kname), use_sw_sk ? (nt8 ? "k_mv_sk_swiglu_%s_nt" : "k_mv_sk_swiglu_%s") : (nt8 ? "k_mv_swiglu_%s_nt" : "k_mv_swiglu_%s"), ksfx);
                }
                ArgBuf args;
                args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(node->src[1]->data); args.ptr(fuse_out->data);
                args.u32(n); args.u32(k); args.u64(sw_ag->nb[1]); args.u64(sw_au->nb[1]); args.u64(fuse_out->nb[0]);
                fused_ok = launch_args(runtime, kname, use_sw_sk ? n : ((n + 3u) / 4u), 1, 1, 128, 1, 1, args);
            }
            }
        } else if (fuse_kind == 9) {
            const ggml_tensor* b = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            const uint64_t tw = static_cast<uint64_t>(n) * n_slots * n_tokens;
            ArgBuf args;
            args.ptr(sw_ag->data); args.ptr(sw_au->data); args.ptr(b->data); args.ptr(fuse_out->data); args.ptr(ids->data);
            args.u32(n); args.u32(k); args.u32(n_slots); args.u32(n_tokens); args.u32(static_cast<uint32_t>(b->ne[1]));
            args.u64(ids->nb[0]); args.u64(ids->nb[1]);
            args.u64(sw_ag->nb[1]); args.u64(sw_ag->nb[2]);
            args.u64(sw_au->nb[1]); args.u64(sw_au->nb[2]);
            args.u64(b->nb[1]); args.u64(b->nb[2]);
            args.u64(fuse_out->nb[0]); args.u64(fuse_out->nb[1]); args.u64(fuse_out->nb[2]);
            const bool is_kquant9 = (sw_ag->type == GGML_TYPE_Q4_K || sw_ag->type == GGML_TYPE_Q5_K || sw_ag->type == GGML_TYPE_Q6_K);
            const size_t wbytes9 = static_cast<size_t>(n) * n_slots * (sw_ag->nb[1] + sw_au->nb[1]);
            const bool nt9 = false; // k_mm_id_swiglu_q8_0_nt regresses Q8_0 by +153us (scale GL1 bypass)
            const bool can_w7_sw = kfd_w7_moe_enabled() &&
                                   (sw_ag->type == GGML_TYPE_Q4_K || sw_ag->type == GGML_TYPE_Q5_K) &&
                                   n_tokens == 1u && k == 2048u && n_slots >= 1u && n_slots <= 65535u &&
                                   kfd_use_nt_for(wbytes9);
            void* zslot9 = (!can_w7_sw && is_kquant9 && (n_tokens == 1u) && g_zipf_hot_k > 0 && kfd_use_nt_for(wbytes9) && sw_ag->ne[2] <= 256)
                           ? ctx->registry->ensure_zipf_slot(unit.moe_slot_idx) : nullptr;
            if (kfd_w9a_moe_enabled() && n_tokens >= 2u && n_tokens <= 8u && n_slots >= 1u && n_slots <= 16u &&
                (sw_ag->type == GGML_TYPE_Q4_K || sw_ag->type == GGML_TYPE_Q5_K || sw_ag->type == GGML_TYPE_Q6_K ||
                 sw_ag->type == GGML_TYPE_Q8_0 || sw_ag->type == GGML_TYPE_BF16 || sw_ag->type == GGML_TYPE_F16)) {
                void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                if (tbuf) {
                    ArgBuf ma;
                    ma.ptr(sw_ag->data); ma.ptr(sw_au->data); ma.ptr(b->data); ma.ptr(fuse_out->data); ma.ptr(tbuf);
                    ma.u32(n); ma.u32(k); ma.u32(static_cast<uint32_t>(b->ne[1]));
                    ma.u64(sw_ag->nb[1]); ma.u64(sw_ag->nb[2]);
                    ma.u64(sw_au->nb[1]); ma.u64(sw_au->nb[2]);
                    ma.u64(b->nb[1]); ma.u64(b->nb[2]);
                    ma.u64(fuse_out->nb[0]); ma.u64(fuse_out->nb[1]); ma.u64(fuse_out->nb[2]);
                    char kname9[64];
                    if (k == 2048u && sw_ag->type == GGML_TYPE_Q8_0 && kfd_w12_spec_enabled()) {
                        std::snprintf(kname9, sizeof(kname9), "k_w12_sp_moe_swiglu_k2048_q8_0_slc");
                    } else if (k == 2048u && sw_ag->type == GGML_TYPE_Q8_0 && kfd_w10a_enabled()) {
                        std::snprintf(kname9, sizeof(kname9), "k_w10a_moe_swiglu_k2048_q8_0_slc");
                    } else if (k == 2048u && (sw_ag->type == GGML_TYPE_Q4_K || sw_ag->type == GGML_TYPE_Q5_K)) {
                        std::snprintf(kname9, sizeof(kname9), "k_w9a_moe_swiglu_k2048_%s_slc", type_suffix(sw_ag->type));
                    } else {
                        std::snprintf(kname9, sizeof(kname9), "k_w9a_moe_swiglu_%s_slc", type_suffix(sw_ag->type));
                    }
                    fused_ok = launch_args(runtime, kname9, grid_for(n, 4), n_slots * n_tokens, 1, 128, 1, 1, ma);
                    if (fused_ok) ctx->registry->moe_buf_in_use = true;
                }
            } else if (can_w7_sw) {
                ArgBuf wa;
                wa.ptr(sw_ag->data); wa.ptr(sw_au->data); wa.ptr(b->data); wa.ptr(fuse_out->data); wa.ptr(ids->data);
                wa.u32(n); wa.u32(k); wa.u32(n_slots); wa.u32(static_cast<uint32_t>(b->ne[1]));
                wa.u64(ids->nb[0]);
                wa.u64(sw_ag->nb[1]); wa.u64(sw_ag->nb[2]);
                wa.u64(sw_au->nb[1]); wa.u64(sw_au->nb[2]);
                wa.u64(b->nb[1]); wa.u64(fuse_out->nb[0]); wa.u64(fuse_out->nb[1]);
                const char* kname9 = (sw_ag->type == GGML_TYPE_Q4_K)
                    ? "k_w7_mm_id_swiglu_lds_swiz_b128_q4_k_slc"
                    : "k_w7_mm_id_swiglu_lds_swiz_b128_q5_k_slc";
                fused_ok = launch_args(runtime, kname9, grid_for(n, 4), n_slots, 1, 128, 1, 1, wa);
            } else if (zslot9) {
                // Zero-sync GPU Zipf hot-expert tracker (1 WG of 32 threads, <0.5 us)
                ArgBuf za;
                za.ptr(ids->data); za.ptr(zslot9);
                za.u32(static_cast<uint32_t>(sw_ag->ne[2])); za.u32(n_slots); za.u32(g_zipf_hot_k);
                za.u64(ids->nb[0]);
                launch_args(runtime, "k_moe_zipf_update", 1, 1, 1, 32, 1, 1, za);
                args.ptr(zslot9);
                char kname9[40];
                std::snprintf(kname9, sizeof(kname9), "k_mm_id_swiglu_%s_sel", type_suffix(sw_ag->type));
                fused_ok = launch_args(runtime, kname9, grid_for(tw, 4), 1, 1, 128, 1, 1, args);
            } else {
                if (sw_ag->type == GGML_TYPE_Q8_0 && kfd_w12_moe_enabled() && kfd_use_nt_for(wbytes9)) {
                    if (n_tokens == 1u && k == 2048u && n_slots >= 1u && n_slots <= 65535u) {
                        ArgBuf wa;
                        wa.ptr(sw_ag->data); wa.ptr(sw_au->data); wa.ptr(b->data); wa.ptr(fuse_out->data); wa.ptr(ids->data);
                        wa.u32(n); wa.u32(k); wa.u32(n_slots); wa.u32(static_cast<uint32_t>(b->ne[1]));
                        wa.u64(ids->nb[0]);
                        wa.u64(sw_ag->nb[1]); wa.u64(sw_ag->nb[2]);
                        wa.u64(sw_au->nb[1]); wa.u64(sw_au->nb[2]);
                        wa.u64(b->nb[1]); wa.u64(fuse_out->nb[0]); wa.u64(fuse_out->nb[1]);
                        fused_ok = launch_args(runtime, "k_w12_mm_id_swiglu_lds_k2048_q8_0_slc",
                                               grid_for(n, 4), n_slots, 1, 128, 1, 1, wa);
                    } else {
                        fused_ok = launch_args(runtime, "k_w12_mm_id_swiglu_q8_0_slc",
                                               grid_for(tw, 4), 1, 1, 128, 1, 1, args);
                    }
                } else if (sw_ag->type == GGML_TYPE_Q8_0 && kfd_w7_mall_enabled() && kfd_use_nt_for(wbytes9)) {
                    fused_ok = launch_args(runtime, "k_w7_mm_id_swiglu_q8_0_slc_p", grid_for(tw, 4), 1, 1, 128, 1, 1, args);
                } else {
                    char kname9[40];
                    std::snprintf(kname9, sizeof(kname9), nt9 ? "k_mm_id_swiglu_%s_nt" : "k_mm_id_swiglu_%s", type_suffix(sw_ag->type));
                    fused_ok = launch_args(runtime, kname9, grid_for(tw, 4), 1, 1, 128, 1, 1, args);
                }
            }
        } else if (fuse_kind == 11) {
            const GdnL2Info* l2 = (gdn_l2_idx >= 0) ? &gdn_l2_infos[gdn_l2_idx] : nullptr;
            const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : node->src[0];
            const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : node->src[1];
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* state = node->src[5];
            const uint32_t S = static_cast<uint32_t>(v->ne[0]);
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t kda = (node->src[3]->ne[0] == v->ne[0]) ? 1u : 0u;
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            const uint32_t wgs_per_head = (S == 128u) ? 8u : 4u;
            ArgBuf fa;
            fa.ptr(q->data); fa.ptr(k->data); fa.ptr(v->data);
            fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data); fa.ptr(state->data);
            fa.ptr(node->data); fa.ptr(fuse_out->data);
            fa.u32(H); fa.u32(nt); fa.u32(ns); fa.u32(neq1); fa.u32(nek1);
            fa.u32(rq3); fa.u32(rk3);
            fa.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
            fa.u64(q->nb[1]); fa.u64(q->nb[2]); fa.u64(q->nb[3]);
            fa.u64(k->nb[1]); fa.u64(k->nb[2]); fa.u64(k->nb[3]);
            fa.u64(v->nb[1]); fa.u64(v->nb[2]); fa.u64(v->nb[3]);
            fa.u64(node->src[3]->nb[1]); fa.u64(node->src[3]->nb[2]); fa.u64(node->src[3]->nb[3]);
            fa.u64(node->src[4]->nb[1]); fa.u64(node->src[4]->nb[2]); fa.u64(node->src[4]->nb[3]);
            if (S == 128u && !kda && nt >= 32u &&
                dispatch_w8b_gdn_wy_s128(runtime, ctx->registry, q, k, v, node->src[3], node->src[4], state,
                                         node->data, fuse_out->data,
                                         l2 ? l2->q_eps : 0.0f, l2 ? l2->q_sc : 0.0f,
                                         l2 ? l2->k_eps : 0.0f, l2 ? l2->k_sc : 0.0f)) {
                fused_ok = true;
            } else {
            const bool use_gdn_nt = (S == 128u) && !kda && (nt == 1u) && kfd_nt_enabled() && g_nt_gdn_large;
            const char* gname = nullptr;
            if (l2 && S == 128u && !kda) {
                fa.f32(l2->q_eps); fa.f32(l2->q_sc); fa.f32(l2->k_eps); fa.f32(l2->k_sc);
                gname = use_gdn_nt ? "k_gated_delta_net_fast_s128_l2_nt" : "k_gated_delta_net_fast_s128_l2";
            } else {
                gname = (S == 128u)
                    ? (kda ? "k_gated_delta_net_fast_s128_kda" : (use_gdn_nt ? "k_gated_delta_net_fast_s128_nt" : "k_gated_delta_net_fast_s128"))
                    : (kda ? "k_gated_delta_net_fast_s64_kda" : "k_gated_delta_net_fast_s64");
            }
            fused_ok = launch_args(runtime, gname, ns * H * wgs_per_head, 1, 1, 128, 1, 1, fa);
            }
        } else if (fuse_kind == 12) {
            const uint32_t nc = static_cast<uint32_t>(node->src[1]->ne[0]);
            const uint32_t nr = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t ns = static_cast<uint32_t>(node->src[0]->ne[2]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(fuse_out->data);
            fa.u32(nc); fa.u32(nr); fa.u32(ns);
            fa.u64(node->src[0]->nb[1]); fa.u64(node->src[0]->nb[2]);
            fa.u64(node->src[1]->nb[1]); fa.u64(fuse_out->nb[2]);
            fused_ok = launch_args(runtime, "k_ssm_conv_silu_f32_nt1", grid_for(nr, 256), ns, 1, 256, 1, 1, fa);
        } else if (fuse_kind == 13) {
            const ggml_tensor* x = node->src[0];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (kfd_w12_lay_enabled()) {
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                    const bool use_r4 = (ne0_ <= 128u) && (rows >= 256ULL);
                    const bool use_nt = (rows * ne0_ * 4ULL) >= (24ULL << 20);
                    const char* kn = use_r4
                        ? (use_nt ? "k_w12_rms_norm_scale_f32_v4_r4_nt" : "k_w12_rms_norm_scale_f32_v4_r4")
                        : (use_nt ? "k_w12_rms_norm_scale_f32_v4_32_nt" : "k_w12_rms_norm_scale_f32_v4_32");
                    ArgBuf fa;
                    fa.ptr(x->data); fa.ptr(fuse_out->data);
                    fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                    fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                    fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]); fa.u64(fuse_out->nb[3]);
                    fa.f32(op_f32(node, 0)); fa.f32(1.0f / static_cast<float>(ne0_));
                    fa.f32(op_f32(fuse_out, 0)); fa.f32(op_f32(fuse_out, 1));
                    fa.u32(fd_ne1.mul); fa.u32(fd_ne1.sh); fa.u32(fd_ne2.mul); fa.u32(fd_ne2.sh);
                    fused_ok = launch_args(runtime, kn, grid_for(rows, use_r4 ? 32u : 8u), 1, 1, 256, 1, 1, fa);
                } else {
                    ArgBuf fa;
                    fa.ptr(x->data); fa.ptr(fuse_out->data);
                    fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                    fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                    fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]); fa.u64(fuse_out->nb[3]);
                    fa.f32(op_f32(node, 0)); fa.f32(op_f32(fuse_out, 0)); fa.f32(op_f32(fuse_out, 1));
                    fused_ok = launch_args(runtime, "k_rms_norm_scale_f32_v4_32", grid_for(rows, 8), 1, 1, 256, 1, 1, fa);
                }
            }
        } else if (fuse_kind == 14) {
            const uint32_t n = static_cast<uint32_t>(ggml_nelements(fuse_out));
            ArgBuf fa;
            fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data); fa.ptr(extra_srcs[2]->data);
            fa.ptr(fuse_out->data);
            fa.u32(n);
            fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
            fa.u32(static_cast<uint32_t>(extra_srcs[2]->ne[0]));
            fused_ok = launch_args(runtime, "k_add_softplus_mul_f32", grid_for(n, 256), 1, 1, 256, 1, 1, fa);
        } else if (fuse_kind == 15) {
            const ggml_tensor* as = node->src[0];
            const ggml_tensor* b  = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const uint32_t n = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k = static_cast<uint32_t>(as->ne[0]);
            const uint32_t ns = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t nt15_m = static_cast<uint32_t>(ids->ne[1]);
            if (nt15_m >= 2u && nt15_m <= 8u && kfd_w9a_moe_enabled()) {
                void* tbuf = w9a_ensure_moe_tasks(runtime, ctx->registry, ids);
                if (tbuf) {
                    const ggml_tensor* pr = extra_srcs[0];
                    ArgBuf fa;
                    fa.ptr(as->data); fa.ptr(b->data); fa.ptr(pr->data);
                    fa.ptr(fuse_out->data); fa.ptr(tbuf);
                    fa.u32(n); fa.u32(nt15_m); fa.u32(k); fa.u32(static_cast<uint32_t>(b->ne[1]));
                    fa.u64(as->nb[1]); fa.u64(as->nb[2]);
                    fa.u64(b->nb[1]); fa.u64(b->nb[2]);
                    fa.u64(pr->nb[1]); fa.u64(pr->nb[2]);
                    fa.u64(fuse_out->nb[0]); fa.u64(fuse_out->nb[1]);
                    char kname15[64];
                    uint32_t gx15 = grid_for(n, 4);
                    if (k == 512u && as->type == GGML_TYPE_Q8_0 && kfd_w12_spec_enabled()) {
                        std::snprintf(kname15, sizeof(kname15), "k_w12_sp_moe_down_wsum_k512_q8_0_m%u_slc",
                                      nt15_m <= 4u ? 4u : 8u);
                        gx15 = grid_for(n, 2);
                    } else if (k == 512u && as->type == GGML_TYPE_Q8_0 && kfd_w10a_enabled()) {
                        std::snprintf(kname15, sizeof(kname15), "k_w10a_moe_down_wsum_k512_q8_0_m%u_slc",
                                      nt15_m <= 4u ? 4u : 8u);
                    } else if (k == 512u && (as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K)) {
                        std::snprintf(kname15, sizeof(kname15), "k_w9a_moe_down_wsum_k512_%s_m%u_slc",
                                      type_suffix(as->type), nt15_m <= 4u ? 4u : 8u);
                    } else {
                        std::snprintf(kname15, sizeof(kname15), "k_w9a_moe_down_wsum_%s_m%u_slc",
                                      type_suffix(as->type), nt15_m <= 4u ? 4u : 8u);
                    }
                    fused_ok = launch_args(runtime, kname15, gx15, 1, 1, 64, 1, 1, fa);
                    if (fused_ok) ctx->registry->moe_buf_in_use = true;
                }
            } else {
            ArgBuf fa;
            fa.ptr(as->data); fa.ptr(b->data); fa.ptr(extra_srcs[0]->data);
            fa.ptr(fuse_out->data); fa.ptr(ids->data);
            fa.u32(n); fa.u32(k); fa.u32(ns); fa.u32(static_cast<uint32_t>(b->ne[1]));
            fa.u64(ids->nb[0]); fa.u64(as->nb[1]); fa.u64(as->nb[2]); fa.u64(b->nb[1]); fa.u64(fuse_out->nb[0]);
            const bool is_kquant15 = (as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K);
            const bool can_nt15 = (as->type == GGML_TYPE_Q8_0) || (is_kquant15 && k == 512u && n >= 256u);
            const bool nt15 = can_nt15 && kfd_use_nt_for(static_cast<size_t>(n) * ns * as->nb[1]);
            void* zslot15 = (is_kquant15 && g_zipf_hot_k > 0 && kfd_use_nt_for(static_cast<size_t>(n) * ns * as->nb[1]) && as->ne[2] <= 256)
                            ? ctx->registry->ensure_zipf_slot(unit.moe_slot_idx) : nullptr;
            if (as->type == GGML_TYPE_Q8_0 && k == 512u && n >= 256u) {
                const char* dk_q8 = (nt15 && kfd_w12_moe_enabled())
                    ? "k_w12_mm_id_down_wsum_r2_q8_0_slc"
                    : (nt15 ? "k_mm_id_down_wsum_r2_q8_0_nt" : "k_mm_id_down_wsum_r2_q8_0");
                fused_ok = launch_args(runtime, dk_q8, grid_for(n, 4), 1, 1, 64, 1, 1, fa);
            } else if (is_kquant15 && k == 512u && n >= 256u) {
                const bool can_w12_dn = kfd_w12_moe_enabled() && !zslot15 && nt15 &&
                                        ns >= 1u && as->nb[1] <= 0x10000000ULL;
                const bool can_w7_dn = kfd_w7_moe_enabled() && !zslot15 && nt15 &&
                                       (as->type == GGML_TYPE_Q5_K || as->type == GGML_TYPE_Q6_K) &&
                                       ns >= 1u && as->nb[1] <= 0x10000000ULL;
                if (can_w12_dn) {
                    const char* kname15 = (as->type == GGML_TYPE_Q4_K)
                        ? "k_w12_mm_id_down_wsum_r2_q4_k_slc"
                        : ((as->type == GGML_TYPE_Q5_K)
                            ? "k_w12_mm_id_down_wsum_r2_q5_k_slc"
                            : "k_w12_mm_id_down_wsum_r2_q6_k_slc");
                    fused_ok = launch_args(runtime, kname15, grid_for(n, 4), 1, 1, 64, 1, 1, fa);
                } else if (can_w7_dn) {
                    const char* kname15 = (as->type == GGML_TYPE_Q5_K)
                        ? "k_w7_mm_id_down_wsum_r2_bx64_q5_k_slc"
                        : "k_w7_mm_id_down_wsum_r2_bx64_q6_k_slc";
                    fused_ok = launch_args(runtime, kname15, grid_for(n, 4), 1, 1, 64, 1, 1, fa);
                } else {
                    char kname15[48];
                    if (zslot15) {
                        fa.ptr(zslot15);
                        std::snprintf(kname15, sizeof(kname15), "k_mm_id_down_wsum_r2_%s_sel", type_suffix(as->type));
                    } else {
                        std::snprintf(kname15, sizeof(kname15), nt15 ? "k_mm_id_down_wsum_r2_%s_nt" : "k_mm_id_down_wsum_r2_%s", type_suffix(as->type));
                    }
                    fused_ok = launch_args(runtime, kname15, grid_for(n, 8), 1, 1, 128, 1, 1, fa);
                }
            } else {
                if (as->type == GGML_TYPE_Q8_0 && nt15 && kfd_w12_moe_enabled()) {
                    fused_ok = launch_args(runtime, "k_w12_mm_id_down_wsum_q8_0_slc", grid_for(n, 4), 1, 1, 128, 1, 1, fa);
                } else {
                    char kname15[48];
                    std::snprintf(kname15, sizeof(kname15), nt15 ? "k_mm_id_down_wsum_%s_nt" : "k_mm_id_down_wsum_%s", type_suffix(as->type));
                    fused_ok = launch_args(runtime, kname15, grid_for(n, 4), 1, 1, 128, 1, 1, fa);
                }
            }
            }
        } else if (fuse_kind == 16) {
            const uint32_t n_exp = static_cast<uint32_t>(node->ne[0]);
            const uint32_t n_rows = static_cast<uint32_t>(node->ne[1]);
            const uint32_t k_top = static_cast<uint32_t>(fuse_out->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
            fa.u32(n_exp); fa.u32(k_top); fa.u32(n_rows);
            fa.f32(op_f32(node, 0)); fa.f32(fuse_f0); fa.f32(fuse_f1);
            fa.u64(node->src[0]->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
            if (kfd_w12_moe4_enabled() && n_rows >= 8u) {
                fused_ok = launch_args(runtime, "k_w12_moe_router_topk_f32", grid_for(n_rows, 8u), 1, 1, 256, 1, 1, fa);
            } else {
                fused_ok = launch_args(runtime, "k_moe_router_topk_f32", n_rows, 1, 1, 32, 1, 1, fa);
            }
            if (static const char* zfp = std::getenv("GGML_KFD_ZIPF_DUMP"); zfp && fused_ok && n_rows == 1u) {
                runtime.finish();
                static FILE* zf = std::fopen(zfp, "w");
                if (zf) {
                    const int32_t* ip = static_cast<const int32_t*>(fuse_out2->data);
                    std::fprintf(zf, "%p", (const void*)node->src[0]->data);
                    for (uint32_t kk = 0; kk < k_top; ++kk) std::fprintf(zf, " %d", ip[kk]);
                    std::fprintf(zf, "\n");
                }
            }
        } else if (fuse_kind == 34) {
            const uint32_t n_exp = static_cast<uint32_t>(node->ne[0]);
            const uint32_t m_rt  = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_in  = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t k_top = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t num_wgs = n_exp;
            void* sync_ptr = ctx->registry->ensure_mega_moe_sync_slot(unit.moe_slot_idx);
            if (sync_ptr) {
                float sm_sc_ = 1.0f;
                std::memcpy(&sm_sc_, &fuse_umode, 4);
                const KfdRegistry::ZipEntry* rze = (!kfd_zip_disabled() && !is_tensor_written(node->src[0]))
                    ? ctx->registry->find_f32_router_zip(node->src[0]) : nullptr;
                if (m_rt >= 2u && m_rt <= 8u && kfd_w9a_router_enabled()) {
                    const uint32_t mtier = (m_rt <= 4u) ? 4u : 8u;
                    if (kfd_w12_spec_enabled()) {
                        const bool can_f34_grp = kfd_w9a_moe_enabled() && k_top >= 1u && k_top <= 16u &&
                                                 (m_rt * k_top <= 128u) && fuse_out2->nb[0] == sizeof(int32_t);
                        void* tasks_buf = can_f34_grp ? ctx->registry->ensure_moe_buf(4096u) : nullptr;
                        if (tasks_buf) {
                            if (ctx->registry->moe_buf_in_use) {
                                if (!runtime.barrier()) {
                                    tasks_buf = nullptr;
                                } else {
                                    ctx->registry->clear_in_use();
                                }
                            }
                            if (tasks_buf) ctx->registry->moe_cache.valid = false;
                        }
                        if (rze && rze->fmt == 2) {
                            ArgBuf fa;
                            fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                            fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                            fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                            fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                            fa.u64(rze->row_stride); fa.u64(rze->esc_off_byte); fa.u64(rze->esc_dat_byte);
                            fa.u64(node->src[1]->nb[1]); fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                            fa.ptr(tasks_buf);
                            const char* rtz_k = (k_in == 2048u)
                                ? (mtier == 4u ? "k_w12_sp_mega_router_zip3_k2048_m4_slc" : "k_w12_sp_mega_router_zip3_k2048_m8_slc")
                                : (mtier == 4u ? "k_w12_sp_mega_router_zip3_m4_slc" : "k_w12_sp_mega_router_zip3_m8_slc");
                            fused_ok = launch_args(runtime, rtz_k, num_wgs, 1, 1, 128, 1, 1, fa);
                        } else if (rze && rze->fmt == 3) {
                            ArgBuf fa;
                            fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                            fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                            fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                            fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                            fa.u64(rze->row_stride); fa.u64(node->src[1]->nb[1]);
                            fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                            fa.ptr(tasks_buf);
                            fused_ok = launch_args(runtime, mtier == 4u ? "k_w12_sp_mega_router_bf16_m4_slc" : "k_w12_sp_mega_router_bf16_m8_slc",
                                                   num_wgs, 1, 1, 128, 1, 1, fa);
                        } else {
                            ArgBuf fa;
                            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                            fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                            fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                            fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                            fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                            fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                            fa.ptr(tasks_buf);
                            fused_ok = launch_args(runtime, mtier == 4u ? "k_w12_sp_mega_router_f32_m4_slc" : "k_w12_sp_mega_router_f32_m8_slc",
                                                   num_wgs, 1, 1, 128, 1, 1, fa);
                        }
                        if (fused_ok && tasks_buf) {
                            f34_populated_tasks = true;
                            f34_tasks_buf = tasks_buf;
                        }
                    } else if (rze && rze->fmt == 2) {
                        ArgBuf fa;
                        fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                        fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                        fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(rze->row_stride); fa.u64(rze->esc_off_byte); fa.u64(rze->esc_dat_byte);
                        fa.u64(node->src[1]->nb[1]); fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                        const char* rtz_k = (kfd_w10a_enabled() && k_in == 2048u)
                            ? (mtier == 4u ? "k_w10a_mega_router_zip3_k2048_m4_slc" : "k_w10a_mega_router_zip3_k2048_m8_slc")
                            : (mtier == 4u ? "k_w9a_mega_router_zip3_m4_slc" : "k_w9a_mega_router_zip3_m8_slc");
                        fused_ok = launch_args(runtime, rtz_k, num_wgs, 1, 1, 128, 1, 1, fa);
                    } else if (rze && rze->fmt == 3) {
                        ArgBuf fa;
                        fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                        fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                        fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(rze->row_stride); fa.u64(node->src[1]->nb[1]);
                        fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                        fused_ok = launch_args(runtime, mtier == 4u ? "k_w9a_mega_router_bf16_m4_slc" : "k_w9a_mega_router_bf16_m8_slc",
                                               num_wgs, 1, 1, 128, 1, 1, fa);
                    } else {
                        ArgBuf fa;
                        fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                        fa.u32(n_exp); fa.u32(m_rt); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                        fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                        fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                        fa.u64(node->nb[1]); fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                        fused_ok = launch_args(runtime, mtier == 4u ? "k_w9a_mega_router_f32_m4_slc" : "k_w9a_mega_router_f32_m8_slc",
                                               num_wgs, 1, 1, 128, 1, 1, fa);
                    }
                } else if (rze && rze->fmt == 2) {
                    const bool use_nt34 = kfd_use_nt_for(rze->zip_bytes, node->src[0]->data);
                    const bool can_w12_rt = kfd_w12_moe_enabled() && use_nt34 &&
                                            n_exp >= 8u && n_exp <= 256u && k_in == 2048u &&
                                            k_top >= 1u && k_top <= 16u && k_top <= n_exp;
                    const bool can_w7_rt = kfd_w7_moe_enabled() && use_nt34 &&
                                           n_exp >= 8u && n_exp <= 256u && k_in == 2048u && k_top >= 1u && k_top <= 8u;
                    const uint32_t rt_wgs = can_w12_rt ? ((n_exp <= 40u) ? n_exp : 40u) : num_wgs;
                    const uint32_t rt_bx  = can_w12_rt ? 512u : 128u;
                    ArgBuf fa;
                    fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                    fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                    fa.u32(n_exp); fa.u32(k_in); fa.u32(k_top); fa.u32(rt_wgs);
                    fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                    fa.u64(rze->row_stride); fa.u64(rze->esc_off_byte); fa.u64(rze->esc_dat_byte);
                    const char* rtk = can_w12_rt ? "k_w12_mega_moe_router_zip3_40cu_k2048_slc"
                                                 : (can_w7_rt ? "k_w7_mega_moe_router_zip3_sk4_k2048_early_slc"
                                                              : (use_nt34 ? "k_mega_moe_router_zip3_bf16_nt" : "k_mega_moe_router_zip3_bf16"));
                    fused_ok = launch_args(runtime, rtk, rt_wgs, 1, 1, rt_bx, 1, 1, fa);
                } else if (rze && rze->fmt == 3) {
                    const bool use_nt34 = kfd_use_nt_for(rze->zip_bytes, node->src[0]->data);
                    ArgBuf fa;
                    fa.ptr(rze->ptr); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                    fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                    fa.u32(n_exp); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                    fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                    fa.u64(rze->row_stride);
                    fused_ok = launch_args(runtime, use_nt34 ? "k_mega_moe_router_bf16_nt" : "k_mega_moe_router_bf16",
                                           num_wgs, 1, 1, 128, 1, 1, fa);
                } else {
                    const bool use_nt34 = kfd_use_nt_for(static_cast<size_t>(n_exp) * node->src[0]->nb[1], node->src[0]->data);
                    ArgBuf fa;
                    fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(node->data);
                    fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data); fa.ptr(sync_ptr);
                    fa.u32(n_exp); fa.u32(k_in); fa.u32(k_top); fa.u32(num_wgs);
                    fa.f32(sm_sc_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                    fa.u64(node->src[0]->nb[1]);
                    fused_ok = launch_args(runtime, use_nt34 ? "k_mega_moe_router_sk8_f32_nt" : "k_mega_moe_router_sk8_f32",
                                           num_wgs, 1, 1, 256, 1, 1, fa);
                }
            }
        } else if (fuse_kind == 35) {
            const ggml_tensor* ag_t   = extra_srcs[0];
            const ggml_tensor* au_t   = extra_srcs[1];
            const ggml_tensor* b_in   = extra_srcs[2];
            const ggml_tensor* ids_t  = extra_srcs[3];
            const ggml_tensor* ad_t   = extra_srcs[4];
            const ggml_tensor* probs  = extra_srcs[5];
            const uint32_t n_ff    = static_cast<uint32_t>(ag_t->ne[1]);
            const uint32_t k_in    = static_cast<uint32_t>(ag_t->ne[0]);
            const uint32_t n_embd  = static_cast<uint32_t>(ad_t->ne[1]);
            const uint32_t n_slots = static_cast<uint32_t>(ids_t->ne[0]);
            const uint32_t b_ne1   = static_cast<uint32_t>(b_in->ne[1]);
            void* h_ptr = (fuse_umode != 0) ? ctx->registry->ensure_mega_moe_hbuf(static_cast<size_t>(n_slots) * n_ff * 4u)
                                            : (fuse_out2 ? fuse_out2->data : nullptr);
            const uint64_t h_nb1 = (fuse_umode != 0) ? (static_cast<uint64_t>(n_ff) * 4u)
                                                     : (fuse_out2 ? fuse_out2->nb[1] : 0u);
            void* sync_ptr = ctx->registry->ensure_mega_moe_sync_slot(unit.moe_slot_idx);
            if (sync_ptr && h_ptr && n_slots == 8u && n_embd <= 2048u) {
                const uint32_t wgs_per_slot = 32u;
                const uint32_t num_wgs = wgs_per_slot * n_slots; // 256 WGs = 1024 waves = 1 pair/wave!
                ArgBuf fa;
                fa.ptr(ag_t->data); fa.ptr(au_t->data); fa.ptr(ad_t->data);
                fa.ptr(b_in->data); fa.ptr(h_ptr); fa.ptr(probs->data);
                fa.ptr(fuse_out->data); fa.ptr(ids_t->data); fa.ptr(sync_ptr);
                fa.u32(n_ff); fa.u32(k_in); fa.u32(n_embd); fa.u32(n_slots); fa.u32(b_ne1); fa.u32(wgs_per_slot);
                fa.u64(ids_t->nb[0]);
                fa.u64(ag_t->nb[1]); fa.u64(ag_t->nb[2]); fa.u64(au_t->nb[1]); fa.u64(au_t->nb[2]);
                fa.u64(ad_t->nb[1]); fa.u64(ad_t->nb[2]);
                fa.u64(b_in->nb[1]); fa.u64(h_nb1); fa.u64(fuse_out->nb[0]);
                fused_ok = launch_args(runtime, "k_mega_moe_ffn_r2_q8_0_q8_0_dnt", num_wgs, 1, 1, 128, 1, 1, fa);
            }
        } else if (fuse_kind == 17) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t nt_hc = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_in = static_cast<uint32_t>(node->src[0]->ne[0]);
            if (nt_hc >= 2u && nt_hc <= 8u && kfd_w9a_hc_enabled()) {
                const KfdRegistry::HcPackEntry* hp = nullptr;
                if (kfd_w7_hc_enabled() && k_in == 256u && !is_tensor_written(node->src[0])) {
                    hp = ctx->registry->find_hc_pack(node->src[0]);
                }
                if (hp && hp->fmt == 2) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(node->src[1]->nb[1]); fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    fused_ok = launch_args_static(runtime, nt_hc <= 4u ? "k_w9a_hc_pre_packed_q8_0_m4_slc" : "k_w9a_hc_pre_packed_q8_0_m2_8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (hp && hp->fmt == 1) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(hp->esc_off_byte); fa.u64(hp->esc_dat_byte);
                    fa.u64(node->src[1]->nb[1]); fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    const char* hcz_k = kfd_w12_spec_enabled()
                        ? (nt_hc <= 4u ? "k_w12_sp_hc_pre_packed_zip_bf16_m4_slc" : "k_w12_sp_hc_pre_packed_zip_bf16_m8_slc")
                        : (kfd_w10a_enabled()
                            ? (nt_hc <= 4u ? "k_w10a_hc_pre_packed_zip_bf16_m4_slc" : "k_w10a_hc_pre_packed_zip_bf16_m8_slc")
                            : "k_w9a_hc_pre_packed_zip_bf16_m2_8_slc");
                    fused_ok = launch_args_static(runtime, hcz_k, grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (node->src[0]->type == GGML_TYPE_Q8_0) {
                    ArgBuf fa;
                    fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                    fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]); fa.u64(fuse_out->nb[1]);
                    fused_ok = launch_args_static(runtime, "k_w9a_hc_pre_q8_0_m2_8_slc", grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (kfd_w8b_hc_enabled() && node->src[0]->type == GGML_TYPE_BF16) {
                    ArgBuf fa;
                    fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                    fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                    fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]);
                    fa.u64(fuse_out->nb[1]);
                    const uint32_t mt_hc = (n_embd + 63u) / 64u;
                    const uint32_t nt_t  = (nt_hc + 31u) / 32u;
                    fused_ok = launch_args(runtime, "k_w8b_wmma_hc_pre_bf16",
                                           mt_hc * nt_t, 1, 1, 256, 1, 1, fa);
                }
            } else if (nt_hc >= 2u) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.u32(nt_hc); fa.f32(op_f32(fuse_out, 0));
                fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                fa.u64(extra_srcs[0]->nb[1]); fa.u64(extra_srcs[0]->nb[2]);
                fa.u64(fuse_out->nb[1]);
                const uint32_t mt_hc = (n_embd + 63u) / 64u;
                if (kfd_w12_hc_enabled() && nt_hc >= 64u) {
                    const uint32_t nt_t = (nt_hc + 63u) / 64u;
                    fused_ok = launch_args_static(runtime, "k_w12_hc_wmma_pre_bf16",
                                                  mt_hc * nt_t, 1, 1, 256, 1, 1, fa);
                } else {
                    const uint32_t nt_t  = (nt_hc + 31u) / 32u;
                    fused_ok = launch_args(runtime, (kfd_w11_enabled() && nt_hc >= 64u) ? "k_w11_wmma_hc_pre_bf16" : "k_w8b_wmma_hc_pre_bf16",
                                           mt_hc * nt_t, 1, 1, 256, 1, 1, fa);
                }
            } else {
            const KfdRegistry::HcPackEntry* hp = nullptr;
            if (kfd_w7_hc_enabled() && k_in == 256u && !is_tensor_written(node->src[0])) {
                hp = ctx->registry->find_hc_pack(node->src[0]);
            }
            if (hp) {
                const bool use_nt_h = kfd_use_nt_for(hp->pack_bytes, node->src[0]->data);
                if (hp->fmt == 1) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(hp->esc_off_byte); fa.u64(hp->esc_dat_byte); fa.u64(extra_srcs[0]->nb[1]);
                    const char* hk = use_nt_h ? "k_w7_mv_hc_pre_packed_zip_bf16_nt" : "k_w7_mv_hc_pre_packed_zip_bf16";
                    fused_ok = launch_args_static(runtime, hk, grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                } else if (hp->fmt == 2) {
                    ArgBuf fa;
                    fa.ptr(hp->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.f32(op_f32(fuse_out, 0));
                    fa.u64(extra_srcs[0]->nb[1]);
                    const char* hk = use_nt_h ? "k_w7_mv_hc_pre_packed_q8_0_slc" : "k_w7_mv_hc_pre_packed_q8_0";
                    fused_ok = launch_args_static(runtime, hk, grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
                }
            } else {
            const KfdRegistry::ZipEntry* ze = nullptr;
            if (node->src[0]->type == GGML_TYPE_BF16 && !kfd_zip_disabled() && !is_tensor_written(node->src[0])) {
                ze = ctx->registry->find_zip(node->src[0]);
            }
            if (ze && (ze->fmt == 1 || ze->fmt == 2)) {
                ArgBuf fa;
                fa.ptr(ze->ptr); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.u32(k_in); fa.f32(op_f32(fuse_out, 0));
                fa.u64(ze->row_stride); fa.u64(ze->esc_off_byte); fa.u64(ze->esc_dat_byte);
                fa.u64(extra_srcs[0]->nb[1]);
                const bool use_nt_z = kfd_use_nt_for(ze->zip_bytes);
                const char* hck = (ze->fmt == 2)
                    ? (use_nt_z ? "k_mv_hc_pre_zip3_bf16_nt" : "k_mv_hc_pre_zip3_bf16")
                    : (use_nt_z ? "k_mv_hc_pre_zip_bf16_nt" : "k_mv_hc_pre_zip_bf16");
                fused_ok = launch_args_static(runtime, hck, grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
            } else {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(extra_srcs[0]->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.u32(k_in); fa.f32(op_f32(fuse_out, 0));
                fa.u64(node->src[0]->nb[1]); fa.u64(extra_srcs[0]->nb[1]);
                const bool nt17 = kfd_use_nt_for(static_cast<size_t>(n_embd) * 4u * node->src[0]->nb[1], node->src[0]->data);
                fused_ok = launch_args(runtime, node->src[0]->type == GGML_TYPE_Q8_0 ? (nt17 ? "k_mv_hc_pre_q8_0_nt" : "k_mv_hc_pre_q8_0") : (nt17 ? "k_mv_hc_pre_bf16_nt" : "k_mv_hc_pre_bf16"), grid_for(n_embd, 4), 1, 1, 128, 1, 1, fa);
            }
            }
            }
        } else if (fuse_kind == 22) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out2->ne[1]);
            const uint32_t nt_p = static_cast<uint32_t>(fuse_out2->ne[2]);
            const ggml_tensor* x = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* rw = extra_srcs[2];
            const ggml_tensor* pin = node->src[0];
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            if (kfd_w12_hcp_enabled() && hc == 4u) {
                if (nt_p < 20u) {
                    ArgBuf fa;
                    fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                    fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                    fa.u32(n_embd); fa.u32(nt_p); fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
                    fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
                    fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
                    fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out2->nb[2]);
                    fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
                    fused_ok = launch_args(runtime, "k_w12_dsv4_hc_post_sig_rms_small_f32", hc, nt_p, 1, 256, 1, 1, fa);
                } else {
                    const MemRange rh = tensor_range(fuse_out2), rn = tensor_range(fuse_out);
                    const MemRange rx = tensor_range(x), rr = tensor_range(res), rp = tensor_range(pin), rw_r = tensor_range(rw);
                    const bool rh_rr_ok = !ranges_overlap(rh, rr) ||
                                          (fuse_out2->data == res->data && fuse_out2->nb[1] == res->nb[1] && fuse_out2->nb[2] == res->nb[2]);
                    const bool w12_safe = rh_rr_ok && !ranges_overlap(rh, rn) &&
                                          !ranges_overlap(rh, rx) && !ranges_overlap(rh, rp) && !ranges_overlap(rh, rw_r) &&
                                          !ranges_overlap(rn, rx) && !ranges_overlap(rn, rr) && !ranges_overlap(rn, rp) && !ranges_overlap(rn, rw_r);
                    if (w12_safe) {
                        const uint32_t gx = std::min<uint32_t>(nt_p, 80u);
                        const bool use_nt = (static_cast<uint64_t>(n_embd) * 4u * nt_p * 4u >= (28ULL << 20));
                        ArgBuf fa;
                        fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                        fa.u32(n_embd); fa.u32(nt_p); fa.u32(gx);
                        fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
                        fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
                        fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
                        fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out2->nb[2]);
                        fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
                        fused_ok = launch_args(runtime, use_nt ? "k_w12_dsv4_hc_post_sig_rms_f32_nt" : "k_w12_dsv4_hc_post_sig_rms_f32",
                                               gx, 1, 1, 256, 1, 1, fa);
                    } else {
                        ArgBuf fa;
                        fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                        fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                        fa.u32(n_embd); fa.u32(nt_p); fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
                        fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
                        fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
                        fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out2->nb[2]);
                        fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
                        fused_ok = launch_args(runtime, "k_w8b_dsv4_hc_post_sig_rms_f32", hc, nt_p, 1, 256, 1, 1, fa);
                    }
                }
            } else if (nt_p == 1u) {
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
                fa.u64(res->nb[1]); fa.u64(pin->nb[0]); fa.u64(fuse_out2->nb[1]);
                fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]);
                fused_ok = launch_args(runtime, "k_dsv4_hc_post_sig_rms_f32", hc, 1, 1, 256, 1, 1, fa);
            } else {
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_embd); fa.u32(nt_p); fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
                fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
                fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
                fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out2->nb[2]);
                fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
                fused_ok = launch_args(runtime, "k_w8b_dsv4_hc_post_sig_rms_f32", hc, nt_p, 1, 256, 1, 1, fa);
            }
        } else if (fuse_kind == 38) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t nt_p   = static_cast<uint32_t>(fuse_out2->ne[2]);
            const ggml_tensor* x   = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* rw  = extra_srcs[2];
            const ggml_tensor* wd  = extra_srcs[3];
            const ggml_tensor* pin = node->src[0];
            const ggml_tensor* s_dst = fuse_out;
            const ggml_tensor* l_dst = fuse_out3;
            const uint32_t n_out  = static_cast<uint32_t>(wd->ne[1]);
            const uint32_t silu_n = l_dst ? static_cast<uint32_t>(l_dst->ne[0]) : 0u;
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            if (nt_p == 1u) {
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                fa.ptr(wd->data); fa.ptr(fuse_out2->data); fa.ptr(s_dst->data); fa.ptr(l_dst ? l_dst->data : nullptr);
                fa.u32(n_embd); fa.u32(n_out); fa.u32(silu_n);
                fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_); fa.f32(fuse_f2); fa.f32(fuse_f3);
                fa.u64(res->nb[1]); fa.u64(pin->nb[0]); fa.u64(fuse_out2->nb[1]);
                fa.u64(rw->nb[1]); fa.u64(wd->nb[1]);
                fused_ok = launch_args(runtime, "k_w12_hc_post_sig_rms_down_q8_0_nt1",
                                       grid_for(n_out, 4u), 1, 1, 256, 1, 1, fa);
            } else {
                const bool is_bf = (wd->type == GGML_TYPE_BF16);
                const bool use_bn32 = (nt_p >= 1024u);
                const bool use_nt = use_bn32 && (static_cast<uint64_t>(n_embd) * 4u * nt_p * 4u >= (28ULL << 20));
                const uint32_t bn = use_bn32 ? 32u : 16u;
                const char* kn = is_bf
                    ? (use_bn32 ? (use_nt ? "k_w12_hc_post_sig_rms_down_bf16_bn32_nt" : "k_w12_hc_post_sig_rms_down_bf16_bn32")
                                : "k_w12_hc_post_sig_rms_down_bf16_bn16")
                    : (use_bn32 ? (use_nt ? "k_w12_hc_post_sig_rms_down_q8_0_bn32_nt" : "k_w12_hc_post_sig_rms_down_q8_0_bn32")
                                : "k_w12_hc_post_sig_rms_down_q8_0_bn16");
                ArgBuf fa;
                fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
                fa.ptr(wd->data); fa.ptr(fuse_out2->data); fa.ptr(s_dst->data); fa.ptr(l_dst ? l_dst->data : nullptr);
                fa.u32(n_embd); fa.u32(n_out); fa.u32(silu_n); fa.u32(nt_p);
                fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_); fa.f32(fuse_f2); fa.f32(fuse_f3);
                fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
                fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
                fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out2->nb[2]);
                fa.u64(rw->nb[1]); fa.u64(wd->nb[1]);
                fa.u64(s_dst->nb[1]); fa.u64(l_dst ? l_dst->nb[1] : 0u);
                fused_ok = launch_args(runtime, kn, grid_for(nt_p, bn), 1, 1, 256, 1, 1, fa);
            }
        } else if (fuse_kind == 18) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(fuse_out->ne[2]);
            const ggml_tensor* x = extra_srcs[0];
            const ggml_tensor* res = extra_srcs[1];
            const ggml_tensor* pin = node->src[0];
            ArgBuf fa;
            fa.ptr(x->data); fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(fuse_out->data);
            fa.u32(n_embd); fa.u32(hc); fa.u32(nt); fa.f32(fuse_f0); fa.f32(fuse_f1);
            fa.u64(x->nb[1]); fa.u64(res->nb[1]); fa.u64(res->nb[2]);
            fa.u64(pin->nb[0]); fa.u64(pin->nb[1]);
            fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
            fused_ok = launch_args(runtime, "k_dsv4_hc_post_sig_f32_v4", grid_for(n_embd >> 2, 256), nt, 1, 256, 1, 1, fa);
        } else if (fuse_kind == 23) {
            const uint32_t n_embd = static_cast<uint32_t>(fuse_out2->ne[0]);
            const uint32_t hc = static_cast<uint32_t>(fuse_out2->ne[1]);
            const ggml_tensor* sh = extra_srcs[0];
            const ggml_tensor* mo = extra_srcs[1];
            const ggml_tensor* res = extra_srcs[2];
            const ggml_tensor* pin = extra_srcs[3];
            const ggml_tensor* rw = extra_srcs[4];
            float eps_ = 1e-6f;
            std::memcpy(&eps_, &fuse_umode, 4);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
            fa.ptr(sh->data); fa.ptr(mo->data);
            fa.ptr(res->data); fa.ptr(pin->data); fa.ptr(rw->data);
            fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
            fa.u32(n_embd); fa.f32(fuse_f0); fa.f32(fuse_f1); fa.f32(eps_);
            fa.u64(res->nb[1]); fa.u64(pin->nb[0]); fa.u64(fuse_out2->nb[1]);
            fa.u64(rw->nb[1]); fa.u64(fuse_out->nb[1]);
            fused_ok = launch_args(runtime, "k_shexp_hc_post_rms_f32", hc, 1, 1, 256, 1, 1, fa);
        } else if (fuse_kind == 19) {
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
            fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data); fa.ptr(fuse_out->data);
            fa.u32(n_);
            fused_ok = launch_args(runtime, "k_shexp_gate_add_f32", 1, 1, 1, 256, 1, 1, fa);
        } else if (fuse_kind == 37) {
            const ConvPrefillFuseInfo& ci = conv_pf_infos[unit.conv_pf_idx];
            const ggml_tensor* si = ci.cat_node->src[0];
            const ggml_tensor* qv = ci.cat_node->src[1];
            const ggml_tensor* cf = ci.coef_node;
            const uint32_t nr   = static_cast<uint32_t>(ci.cat_node->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(qv->ne[0]);
            const uint32_t ns   = static_cast<uint32_t>(ci.cat_node->ne[2]);
            const uint64_t sd_nb2 = (ns > 1u) ? ci.cpy_node->nb[1] : (static_cast<uint64_t>(nr) * 12u);
            ArgBuf fa;
            fa.ptr(si->data); fa.ptr(qv->data); fa.ptr(cf->data);
            fa.ptr(ci.cpy_node->data); fa.ptr(ci.silu_node->data);
            fa.u32(nr); fa.u32(nt_c); fa.u32(ns);
            fa.u64(si->nb[1]); fa.u64(si->nb[2]);
            fa.u64(qv->nb[0]); fa.u64(qv->nb[2]);
            fa.u64(cf->nb[1]); fa.u64(sd_nb2);
            fa.u64(ci.silu_node->nb[1]); fa.u64(ci.silu_node->nb[2]);
            if (ci.inplace_s1_dst) {
                fused_ok = launch_args(runtime, "k_w8b_concat_ssm_conv_silu_inplace_f32",
                                       grid_for(nr, 32), ns, 1, 32, 1, 1, fa);
            } else {
                fused_ok = launch_args(runtime, "k_w8b_concat_ssm_conv_silu_f32",
                                       grid_for(nr >> 2, 64), grid_for(nt_c, 32), ns, 64, 1, 1, fa);
            }
            if (fused_ok && ci.mid_gr) {
                // Execute redirected GET_ROWS -> scratch -> CPY (disjoint from s1/silu_dst!)
                const ggml_tensor* gr = ci.mid_gr;
                const ggml_tensor* mc = ci.mid_cpy;
                const size_t gr_bytes = ggml_nbytes(gr);
                void* tmp_gr = ctx->registry->ensure_scratch(gr_bytes);
                if (!tmp_gr) {
                    fused_ok = false;
                } else {
                    const uint32_t g_nc = static_cast<uint32_t>(gr->src[0]->ne[0]);
                    const uint32_t g_ne10 = static_cast<uint32_t>(gr->src[1]->ne[0]);
                    const uint32_t g_ne11 = static_cast<uint32_t>(gr->src[1]->ne[1]);
                    const uint32_t g_nr = static_cast<uint32_t>(gr->src[1]->ne[0] * gr->src[1]->ne[1] * gr->src[1]->ne[2]);
                    const bool g_v4 = ((g_nc & 3u) == 0 && aligned16(gr->src[0]->data) && aligned16(tmp_gr) &&
                                       ((gr->src[0]->nb[1] | gr->src[0]->nb[2] | gr->src[0]->nb[3] |
                                         gr->nb[1] | gr->nb[2] | gr->nb[3]) & 15u) == 0);
                    const uint32_t col_tiles = g_v4 ? (((g_nc >> 2) + 255u) / 256u) : ((g_nc + 255u) / 256u);
                    ArgBuf ga;
                    ga.ptr(gr->src[0]->data); ga.ptr(gr->src[1]->data); ga.ptr(tmp_gr);
                    ga.u32(g_nc); ga.u32(g_nr); ga.u32(g_ne10); ga.u32(g_ne11); ga.u32(col_tiles);
                    ga.u64(gr->src[1]->nb[0]); ga.u64(gr->src[1]->nb[1]); ga.u64(gr->src[1]->nb[2]);
                    ga.u64(gr->src[0]->nb[1]); ga.u64(gr->src[0]->nb[2]); ga.u64(gr->src[0]->nb[3]);
                    ga.u64(gr->nb[1]); ga.u64(gr->nb[2]); ga.u64(gr->nb[3]);
                    fused_ok = launch_args(runtime, g_v4 ? "k_get_rows_f32_v4" : "k_get_rows_f32",
                                           col_tiles * g_nr, 1, 1, 256, 1, 1, ga);
                    if (fused_ok) fused_ok = runtime.barrier();
                    if (fused_ok) {
                        const uint32_t ne_c = static_cast<uint32_t>(ggml_nelements(mc));
                        const char* cpyk = pick_elem_kernel(ctx->registry, "k_copy_f32", "k_copy_f32_v4",
                                                            ne_c, tmp_gr, nullptr, mc->data);
                        fused_ok = launch_copy(runtime, tmp_gr, mc->data, ne_c, cpyk);
                    }
                }
            }
        } else if (fuse_kind == 20) {
            const ggml_tensor* si = node->src[0];
            const ggml_tensor* qv = node->src[1];
            const ggml_tensor* cf = extra_srcs[0];
            const uint32_t nr = static_cast<uint32_t>(node->ne[1]);
            const uint32_t nt_c = static_cast<uint32_t>(qv->ne[0]);
            const uint32_t ns = static_cast<uint32_t>(node->ne[2]);
            if (nt_c == 1u) {
                ArgBuf fa;
                fa.ptr(si->data); fa.ptr(qv->data); fa.ptr(cf->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(nr); fa.u32(ns);
                fa.u64(si->nb[0]); fa.u64(si->nb[1]); fa.u64(si->nb[2]);
                fa.u64(qv->nb[1]); fa.u64(qv->nb[2]);
                fa.u64(cf->nb[1]);
                fa.u64(4u); fa.u64(12u); fa.u64(static_cast<uint64_t>(nr) * 12u);
                fa.u64(fuse_out->nb[2]);
                fused_ok = launch_args(runtime, "k_conv_state_ssm_silu_f32_nt1", grid_for(nr, 256), ns, 1, 256, 1, 1, fa);
            } else {
                const uint64_t sd_nb2 = (ns > 1u) ? fuse_out2->nb[1] : (static_cast<uint64_t>(nr) * 12u);
                ArgBuf fa;
                fa.ptr(si->data); fa.ptr(qv->data); fa.ptr(cf->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(nr); fa.u32(nt_c); fa.u32(ns);
                fa.u64(si->nb[1]); fa.u64(si->nb[2]);
                fa.u64(qv->nb[0]); fa.u64(qv->nb[2]);
                fa.u64(cf->nb[1]); fa.u64(sd_nb2);
                fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]);
                fused_ok = launch_args(runtime, "k_w8b_concat_ssm_conv_silu_f32",
                                       grid_for(nr >> 2, 64), grid_for(nt_c, 32), ns, 64, 1, 1, fa);
            }
        } else if (fuse_kind == 21) {
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t m_ = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uint32_t k_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            const uint32_t sn_ = static_cast<uint32_t>(fuse_out->ne[0]);
            if (m_ >= 2u && m_ <= 8u && kfd_w9a_hc_enabled()) {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_); fa.u32(m_); fa.u32(k_); fa.u32(sn_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                fa.u64(node->src[0]->nb[1]); fa.u64(node->src[1]->nb[1]);
                fa.u64(fuse_out2->nb[1]); fa.u64(fuse_out->nb[1]);
                if (kfd_w12_spec_enabled()) {
                    fused_ok = launch_args(runtime, m_ <= 4u ? "k_w12_sp_hc_down_q8_0_m4_slc" : "k_w12_sp_hc_down_q8_0_m8_slc",
                                           n_, 1, 1, 64, 1, 1, fa);
                } else {
                    fused_ok = launch_args(runtime, m_ <= 4u ? "k_w9a_hc_down_q8_0_m4_slc" : "k_w9a_hc_down_q8_0_m8_slc",
                                           n_, 1, 1, 128, 1, 1, fa);
                }
            } else {
                ArgBuf fa;
                fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
                fa.ptr(fuse_out2->data); fa.ptr(fuse_out->data);
                fa.u32(n_); fa.u32(k_); fa.u32(sn_); fa.f32(fuse_f0); fa.f32(fuse_f1);
                fa.u64(node->src[0]->nb[1]);
                const bool nt21 = kfd_use_nt_for(static_cast<size_t>(n_) * node->src[0]->nb[1], node->src[0]->data);
                if (kfd_w12_moe_enabled() && nt21) {
                    fused_ok = launch_args(runtime, "k_w12_mv_sk4_p_hc_down_q8_0_slc", n_, 1, 1, 128, 1, 1, fa);
                } else if (kfd_w7_hc_enabled() && nt21) {
                    fused_ok = launch_args(runtime, "k_w7_mv_sk2_p_hc_down_q8_0_slc", n_, 1, 1, 64, 1, 1, fa);
                } else {
                    fused_ok = launch_args(runtime, nt21 ? "k_mv_sk8_hc_down_q8_0_nt" : "k_mv_sk8_hc_down_q8_0", n_, 1, 1, 256, 1, 1, fa);
                }
            }
        } else if (fuse_kind == 25) {
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t k_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
            fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data); fa.ptr(fuse_out->data);
            fa.u32(n_); fa.u32(k_);
            fa.u32(static_cast<uint32_t>(extra_srcs[0]->ne[0]));
            fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
            fa.u64(node->src[0]->nb[1]);
            fused_ok = launch_args(runtime, "k_mv_gdn_gate_f16", n_, 1, 1, 128, 1, 1, fa);
        } else if (fuse_kind == 26) {
            const uint32_t n_ = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t k_ = static_cast<uint32_t>(node->src[0]->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data); fa.ptr(fuse_out->data);
            fa.u32(n_); fa.u32(k_); fa.u64(node->src[0]->nb[1]);
            fused_ok = launch_args(runtime, "k_mv_gdn_sigmoid_f16", n_, 1, 1, 128, 1, 1, fa);
        } else if (fuse_kind == 27) {
            const uint32_t nh_ = static_cast<uint32_t>(node->src[0]->ne[1] >> 1);
            const uint32_t k_  = static_cast<uint32_t>(node->src[0]->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(node->src[1]->data);
            fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data);
            fa.ptr(fuse_out->data); fa.ptr(fuse_out2->data);
            fa.u32(nh_); fa.u32(k_);
            fa.u32(static_cast<uint32_t>(extra_srcs[0]->ne[0]));
            fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
            fa.u32(f27_beta_first);
            fa.u64(node->src[0]->nb[1]);
            fused_ok = launch_args(runtime, "k_mv_gdn_beta_alpha_q8_0", nh_ * 2u, 1, 1, 128, 1, 1, fa);
        } else if (fuse_kind == 28) {
            const ggml_tensor* x = node->src[0];
            const ggml_tensor* w = extra_srcs[0];
            const ggml_tensor* z = extra_srcs[1];
            const uint32_t ne0_ = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t ne1_ = static_cast<uint32_t>(fuse_out->ne[1]);
            const uint32_t ne2_ = static_cast<uint32_t>(fuse_out->ne[2]);
            const uint32_t ne3_ = static_cast<uint32_t>(fuse_out->ne[3]);
            const uint64_t rows = static_cast<uint64_t>(ne1_) * ne2_ * ne3_;
            if (rows > 0 && rows <= 0xffffffffULL) {
                if (kfd_w12_lay_enabled()) {
                    const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(ne1_);
                    const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(ne2_);
                    const bool use_r4 = (ne0_ <= 128u) && (rows >= 256ULL);
                    const bool use_nt = (rows * ne0_ * 4ULL) >= (24ULL << 20);
                    const char* kn = use_r4
                        ? (use_nt ? "k_w12_rms_norm_mul_gate_f32_v4_r4_nt" : "k_w12_rms_norm_mul_gate_f32_v4_r4")
                        : (use_nt ? "k_w12_rms_norm_mul_gate_f32_v4_32_nt" : "k_w12_rms_norm_mul_gate_f32_v4_32");
                    ArgBuf fa;
                    fa.ptr(x->data); fa.ptr(w->data); fa.ptr(z->data); fa.ptr(fuse_out->data);
                    fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                    fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                    fa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                    fa.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                    fa.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                    fa.u64(z->nb[1]); fa.u64(z->nb[2]); fa.u64(z->nb[3]);
                    fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]); fa.u64(fuse_out->nb[3]);
                    fa.f32(op_f32(node, 0)); fa.f32(1.0f / static_cast<float>(ne0_));
                    fa.u32(static_cast<uint32_t>(fuse_umode));
                    fa.u32(fd_ne1.mul); fa.u32(fd_ne1.sh); fa.u32(fd_ne2.mul); fa.u32(fd_ne2.sh);
                    fused_ok = launch_args(runtime, kn, grid_for(rows, use_r4 ? 32u : 8u), 1, 1, 256, 1, 1, fa);
                } else {
                    ArgBuf fa;
                    fa.ptr(x->data); fa.ptr(w->data); fa.ptr(z->data); fa.ptr(fuse_out->data);
                    fa.u32(ne0_); fa.u32(ne1_); fa.u32(ne2_); fa.u32(ne3_);
                    fa.u64(x->nb[1]); fa.u64(x->nb[2]); fa.u64(x->nb[3]);
                    fa.u64(w->ne[1] > 1 ? w->nb[1] : 0u);
                    fa.u64(w->ne[2] > 1 ? w->nb[2] : 0u);
                    fa.u64(w->ne[3] > 1 ? w->nb[3] : 0u);
                    fa.u64(z->nb[1]); fa.u64(z->nb[2]); fa.u64(z->nb[3]);
                    fa.u64(fuse_out->nb[1]); fa.u64(fuse_out->nb[2]); fa.u64(fuse_out->nb[3]);
                    fa.f32(op_f32(node, 0)); fa.u32(static_cast<uint32_t>(fuse_umode));
                    fused_ok = launch_args(runtime, "k_rms_norm_mul_gate_f32_v4_32", grid_for(rows, 8), 1, 1, 256, 1, 1, fa);
                }
            }
        } else if (fuse_kind == 30) {
            fused_ok = dispatch_conv2d_wmma_direct(runtime, ctx->registry,
                                                   node->src[0], node->src[1], fuse_out,
                                                   op_i32(node, 2), op_i32(node, 3));
        } else if (fuse_kind == 31) {
            const uint32_t IC_ = static_cast<uint32_t>(op_i32(node, 9));
            const uint32_t OC_ = static_cast<uint32_t>(node->src[0]->ne[3] / IC_);
            const uint32_t N_  = static_cast<uint32_t>(node->src[1]->ne[3] / IC_);
            const uint32_t OW_ = static_cast<uint32_t>(node->ne[1]);
            const uint32_t OH_ = static_cast<uint32_t>(node->ne[2]);
            const uint32_t OD_ = static_cast<uint32_t>(node->ne[3] / N_);
            fused_ok = dispatch_conv3d_wmma_direct(runtime, ctx->registry,
                                                   node->src[0], node->src[1], fuse_out,
                                                   IC_, OC_, OW_, OH_, OD_, N_,
                                                   op_i32(node, 3), op_i32(node, 4), op_i32(node, 5));
        } else if (fuse_kind == 32) {
            FaGateOpt fg{extra_srcs[0], fuse_out, static_cast<uint32_t>(fuse_umode), false};
            fused_ok = dispatch_op(runtime, ctx->registry, node, false, &fg);
            if (fused_ok && !fg.applied) {
                if (!runtime.barrier()) {
                    fused_ok = false;
                } else {
                    const ggml_tensor* gate = extra_srcs[0];
                    const uint32_t g_ne0 = static_cast<uint32_t>(fuse_out->ne[0]);
                    const uint32_t g_ne1 = static_cast<uint32_t>(fuse_out->ne[1]);
                    const uint32_t g_ne2 = static_cast<uint32_t>(fuse_out->ne[2]);
                    const uint32_t g_ne3 = static_cast<uint32_t>(fuse_out->ne[3]);
                    const uint64_t total4 = static_cast<uint64_t>(g_ne0 >> 2) * g_ne1 * g_ne2 * g_ne3;
                    if (kfd_w12_lay_enabled() && g_ne0 >= 4u && total4 > 0 && total4 <= 0xffffffffULL) {
                        const KfdFastDiv32 fd_n4  = kfd_make_fast_div32(g_ne0 >> 2);
                        const KfdFastDiv32 fd_ne1 = kfd_make_fast_div32(g_ne1);
                        const KfdFastDiv32 fd_ne2 = kfd_make_fast_div32(g_ne2);
                        const bool use_nt = (total4 * 16ULL) >= (24ULL << 20);
                        const char* kn = (fuse_umode == 0)
                            ? (use_nt ? "k_w12_sigmoid_strided_mul_f32_v4_nt" : "k_w12_sigmoid_strided_mul_f32_v4")
                            : (use_nt ? "k_w12_silu_strided_mul_f32_v4_nt"    : "k_w12_silu_strided_mul_f32_v4");
                        ArgBuf ga;
                        ga.ptr(gate->data); ga.ptr(node->data); ga.ptr(fuse_out->data);
                        ga.u32(g_ne0); ga.u32(g_ne1); ga.u32(g_ne2); ga.u32(g_ne3);
                        ga.u64(gate->nb[1]); ga.u64(gate->nb[2]); ga.u64(gate->nb[3]);
                        ga.u32(fd_n4.mul); ga.u32(fd_n4.sh);
                        ga.u32(fd_ne1.mul); ga.u32(fd_ne1.sh); ga.u32(fd_ne2.mul); ga.u32(fd_ne2.sh);
                        ga.u32(static_cast<uint32_t>(total4));
                        fused_ok = launch_args(runtime, kn, grid_for(total4, 1024u), 1, 1, 256, 1, 1, ga);
                    } else {
                        ArgBuf ga;
                        ga.ptr(gate->data); ga.ptr(node->data); ga.ptr(fuse_out->data);
                        ga.u32(g_ne0); ga.u32(g_ne1); ga.u32(g_ne2); ga.u32(g_ne3);
                        ga.u64(gate->nb[1]); ga.u64(gate->nb[2]); ga.u64(gate->nb[3]);
                        fused_ok = launch_args(runtime, fuse_umode == 0 ? "k_sigmoid_strided_mul_f32_v4" : "k_silu_strided_mul_f32_v4",
                                               grid_for(total4, 256), 1, 1, 256, 1, 1, ga);
                    }
                }
            }
        } else if (fuse_kind == 33) {
            const uint32_t na_ = static_cast<uint32_t>(node->src[0]->ne[1]);
            const uint32_t nb_ = static_cast<uint32_t>(extra_srcs[2]->ne[1]);
            const uint32_t k_  = static_cast<uint32_t>(node->src[0]->ne[0]);
            ArgBuf fa;
            fa.ptr(node->src[0]->data); fa.ptr(extra_srcs[2]->data); fa.ptr(node->src[1]->data);
            fa.ptr(extra_srcs[0]->data); fa.ptr(extra_srcs[1]->data);
            fa.ptr(fuse_out->data); fa.ptr(fuse_out2->data);
            fa.u32(na_); fa.u32(nb_); fa.u32(k_);
            fa.u32(static_cast<uint32_t>(extra_srcs[0]->ne[0]));
            fa.u32(static_cast<uint32_t>(extra_srcs[1]->ne[0]));
            fa.u64(node->src[0]->nb[1]); fa.u64(extra_srcs[2]->nb[1]);
            fused_ok = launch_args(runtime, "k_mv_gdn_gate_sigmoid_f16", na_ + nb_, 1, 1, 128, 1, 1, fa);
        } else if (fuse_kind == 10) {
            const ggml_tensor* b = node->src[1];
            const ggml_tensor* ids = node->src[2];
            const uint32_t n = static_cast<uint32_t>(sw_ag->ne[1]);
            const uint32_t k = static_cast<uint32_t>(sw_ag->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(sw_ag->ne[2]);
            const uint32_t n_slots = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens = static_cast<uint32_t>(ids->ne[1]);
            const uint32_t P_tot = n_slots * n_tokens;
            const uint32_t avg_t_10 = (P_tot + n_experts - 1u) / n_experts;
            const uint32_t tile_bn = (kfd_w11_enabled() && avg_t_10 > 80u) ? 128u
                                   : ((kfd_w11_enabled() && avg_t_10 > 32u) ? 64u : 32u);
            const uint32_t b_ne1_10 = static_cast<uint32_t>(b->ne[1]);
            const uintptr_t out_lo_10 = reinterpret_cast<uintptr_t>(fuse_out->data);
            const uintptr_t out_hi_10 = out_lo_10 + ggml_nbytes(fuse_out);
            auto overlaps_out_10 = [&](const ggml_tensor* t) -> bool {
                if (!t || !t->data) return false;
                const uintptr_t t_lo = reinterpret_cast<uintptr_t>(t->data);
                const uintptr_t t_hi = t_lo + ggml_nbytes(t);
                return t_lo < out_hi_10 && out_lo_10 < t_hi;
            };
            // Wave-12 (#03): Direct-Gather-B + SLC=1 + Sequential Gate->Up for avg_t <= 32
            const bool use_w12_03_f10 = kfd_w12_moe3_enabled() && kfd_w12_moe_type(sw_ag->type) &&
                                        avg_t_10 <= 32u && b_ne1_10 > 0u && n_slots > 0u &&
                                        ggml_nbytes(b) <= (24ULL << 20) &&
                                        !overlaps_out_10(b) && !overlaps_out_10(ids);
            if (use_w12_03_f10) {
                const uint32_t tile_bn_03 = (avg_t_10 <= 10u) ? 16u : 64u;
                const uint32_t T_max_03 = (P_tot / tile_bn_03) + std::min(P_tot, n_experts);
                const uint64_t meta_sz_03  = 256ULL;
                const uint64_t pairs_sz_03 = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                const uint64_t desc_sz_03  = (static_cast<uint64_t>(T_max_03) * 12u + 255ULL) & ~255ULL;
                const uint64_t total_moe_sz_03 = meta_sz_03 + pairs_sz_03 + desc_sz_03;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_03 &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz_03 <= ctx->registry->moe_buf_bytes;
                void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                    : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz_03));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz_03;
                    uint8_t* p_desc  = p_pairs + pairs_sz_03;
                    bool ok_p = true;
                    if (!ids_hit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            ArgBuf gargs;
                            gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                            gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_03);
                            gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = launch_args(runtime, "k_w12_03_moe_group_pairs", 1, 1, 1, 256, 1, 1, gargs) && runtime.barrier();
                            if (ok_p) {
                                ctx->registry->clear_in_use();
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                mc = {true, (sw_ag->type == GGML_TYPE_BF16), ids->data, ilo, ilo + ggml_nbytes(ids),
                                      nullptr, 0u, 0u, -1,
                                      n_experts, n_slots, n_tokens, tile_bn_03, 0u, 0u,
                                      ids->nb[0], ids->nb[1], 0u, 0u,
                                      p_meta, p_pairs, p_desc, nullptr, nullptr, false};
                            }
                        }
                    }
                    if (ok_p) {
                        ArgBuf zargs;
                        zargs.ptr(ids->data); zargs.ptr(p_meta); zargs.ptr(fuse_out->data);
                        zargs.u32(n); zargs.u32(n_slots); zargs.u32(n_tokens); zargs.u32(n_experts);
                        zargs.u64(ids->nb[0]); zargs.u64(ids->nb[1]);
                        zargs.u64(fuse_out->nb[0]); zargs.u64(fuse_out->nb[1]); zargs.u64(fuse_out->nb[2]);
                        ok_p = launch_args(runtime, "k_moe_zero_neg", std::min(P_tot, 80u), 1, 1, 256, 1, 1, zargs);
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 127u) / 128u;
                        ArgBuf wargs;
                        wargs.ptr(sw_ag->data); wargs.ptr(sw_au->data); wargs.ptr(b->data); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles);
                        wargs.u32(b_ne1_10); wargs.u32(static_cast<uint32_t>(type_code(b->type)));
                        wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                        wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                        wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                        char swname[56];
                        std::snprintf(swname, sizeof(swname), "k_w12_wmma_moe_swiglu_%u_%s", tile_bn_03, type_suffix(sw_ag->type));
                        fused_ok = launch_args(runtime, swname, m_tiles * T_max_03, 1, 1, 256, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            // Wave-12 (#04): Large-ubatch (tile_bn=64/128) zero-dup unique-token B + multi-WG grouper
            const bool w12_bf16 = (sw_ag->type == GGML_TYPE_BF16);
            const bool use_w12_04_f10 = !fused_ok && kfd_w12_moe4_enabled() &&
                                        (tile_bn == 64u || tile_bn == 128u) &&
                                        kfd_w12_moe_type(sw_ag->type) && b_ne1_10 == 1u;
            if (use_w12_04_f10) {
                int hit_slot = -1;
                for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                    const auto& pc = ctx->registry->pack_slots[s].cache;
                    if (pc.valid && pc.is_bf16 == w12_bf16 && pc.src_type == static_cast<int>(b->type) &&
                        pc.src_ptr == b->data && pc.m == n_tokens && pc.k == k &&
                        pc.k_pad >= k && (pc.k_pad & 31u) == 0u &&
                        pc.batch2 == 1u && pc.batch3 == 1u &&
                        pc.s_nb1 == b->nb[2] && (pc.d_nb1 & 15u) == 0u) {
                        hit_slot = s;
                        break;
                    }
                }
                const void* b_unique_ptr = nullptr;
                uint64_t b_unique_nb1 = 0u;
                int used_pack_slot = -1;
                bool need_pack_b = false;
                uint32_t pack_k_pad = (k + 63u) & ~63u;
                uint32_t pack_k_stride = (pack_k_pad + 127u) & ~127u;
                if ((pack_k_stride & 128u) == 0u) pack_k_stride += 128u;
                uint64_t pack_d_nb1 = static_cast<uint64_t>(pack_k_stride) * 2u;
                uint64_t pack_bytes = pack_d_nb1 * n_tokens;
                bool w12_ready = true;
                if (hit_slot >= 0) {
                    auto& sl = ctx->registry->pack_slots[hit_slot];
                    sl.cache.lru = ++ctx->registry->pack_lru_clock;
                    b_unique_ptr = sl.cache.dst_ptr;
                    b_unique_nb1 = sl.cache.d_nb1;
                    used_pack_slot = hit_slot;
                } else if (((reinterpret_cast<uintptr_t>(b->data) | b->nb[2]) & 15u) == 0u &&
                           pack_bytes <= (512ULL << 20)) {
                    int victim = -1;
                    for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                        if (!ctx->registry->pack_slots[s].in_use && !ctx->registry->pack_slots[s].cache.valid) { victim = s; break; }
                        if (victim < 0) { victim = s; continue; }
                        if (!ctx->registry->pack_slots[s].in_use && ctx->registry->pack_slots[victim].in_use) { victim = s; continue; }
                        if (ctx->registry->pack_slots[s].in_use == ctx->registry->pack_slots[victim].in_use &&
                            ctx->registry->pack_slots[s].cache.lru < ctx->registry->pack_slots[victim].cache.lru) {
                            victim = s;
                        }
                    }
                    if (victim < 0) victim = 0;
                    void* dst_p = ctx->registry->ensure_pack_slot(victim, static_cast<size_t>(pack_bytes));
                    if (dst_p) {
                        b_unique_ptr = dst_p;
                        b_unique_nb1 = pack_d_nb1;
                        used_pack_slot = victim;
                        need_pack_b = true;
                    } else {
                        w12_ready = false;
                    }
                } else {
                    w12_ready = false;
                }
                if (w12_ready) {
                    const uint32_t T_max_w12 = (P_tot / tile_bn) + std::min(P_tot, n_experts + 1u);
                    const uint32_t n_groups  = (P_tot > 4096u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                    const uint64_t meta_sz_w   = 256ULL;
                    const uint64_t pairs_sz_w  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
                    const uint64_t desc_sz_w   = (static_cast<uint64_t>(T_max_w12) * 12u + 255ULL) & ~255ULL;
                    const uint64_t hist_sz_w   = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                    const uint64_t meta_tot    = meta_sz_w + pairs_sz_w + desc_sz_w + hist_sz_w;
                    auto& mc = ctx->registry->moe_cache;
                    const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                         mc.ids_ptr == ids->data &&
                                         mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                         mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                         mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                         meta_tot <= ctx->registry->moe_buf_bytes;
                    void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                        : ctx->registry->ensure_moe_buf(static_cast<size_t>(meta_tot));
                    if (buf) {
                        uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                        uint8_t* p_pairs = p_meta + meta_sz_w;
                        uint8_t* p_desc  = p_pairs + pairs_sz_w;
                        uint8_t* p_hist  = p_desc + desc_sz_w;
                        bool ok_p = true;
                        const bool need_pre_bar = (!ids_hit && ctx->registry->moe_buf_in_use) ||
                                                  (need_pack_b && ctx->registry->pack_slots[used_pack_slot].in_use);
                        if (need_pre_bar) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && need_pack_b) {
                            const uint64_t s_nb1_b = b->nb[2];
                            const uint64_t s_nb2_b = s_nb1_b * n_tokens;
                            if (b->type == GGML_TYPE_F32) {
                                ArgBuf pargs;
                                pargs.ptr(b->data); pargs.ptr(const_cast<void*>(b_unique_ptr));
                                pargs.u32(n_tokens); pargs.u32(k); pargs.u32(pack_k_pad); pargs.u32(1u); pargs.u32(1u);
                                pargs.u64(s_nb1_b); pargs.u64(s_nb2_b); pargs.u64(s_nb2_b);
                                pargs.u64(pack_d_nb1); pargs.u64(pack_bytes); pargs.u64(pack_bytes);
                                ok_p = launch_args(runtime, w12_bf16 ? "k_pack_b_f32_to_bf16_pad" : "k_pack_b_f32_to_f16_pad",
                                                   grid_for(pack_k_pad / 8u, 32), grid_for(n_tokens, 8), 1, 256, 1, 1, pargs);
                            } else {
                                ArgBuf pargs;
                                pargs.ptr(b->data); pargs.ptr(const_cast<void*>(b_unique_ptr));
                                pargs.u32(static_cast<uint32_t>(type_code(b->type)));
                                pargs.u32(n_tokens); pargs.u32(k); pargs.u32(pack_k_pad); pargs.u32(1u); pargs.u32(1u);
                                pargs.u64(s_nb1_b); pargs.u64(s_nb2_b); pargs.u64(s_nb2_b);
                                pargs.u64(pack_d_nb1); pargs.u64(pack_bytes); pargs.u64(pack_bytes);
                                ok_p = launch_args(runtime, w12_bf16 ? "k_pack_b_any_to_bf16_pad" : "k_pack_b_any_to_f16_pad",
                                                   grid_for(pack_k_pad / 8u, 32), grid_for(n_tokens, 8), 1, 256, 1, 1, pargs);
                            }
                            if (ok_p) {
                                const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                                const size_t b_span = std::max<size_t>(ggml_nbytes(b), static_cast<size_t>(n_tokens) * s_nb1_b);
                                ctx->registry->pack_slots[used_pack_slot].cache = {
                                    true, w12_bf16, b->data, blo, blo + b_span, n_tokens, k, pack_k_pad, 1u, 1u,
                                    s_nb1_b, s_nb2_b, s_nb2_b, pack_d_nb1, pack_bytes, pack_bytes,
                                    const_cast<void*>(b_unique_ptr), ++ctx->registry->pack_lru_clock,
                                    static_cast<int>(b->type), false};
                            }
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
                            if (n_groups > 1u) {
                                ArgBuf hargs;
                                hargs.ptr(ids->data); hargs.ptr(p_hist);
                                hargs.u32(n_experts); hargs.u32(n_slots); hargs.u32(n_tokens); hargs.u32(n_groups);
                                hargs.u64(ids->nb[0]); hargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_w12_moe_group_hist", n_groups, 1, 1, 256, 1, 1, hargs) &&
                                       runtime.barrier();
                                if (ok_p) {
                                    ArgBuf sargs;
                                    sargs.ptr(ids->data); sargs.ptr(p_hist);
                                    sargs.ptr(p_meta); sargs.ptr(p_pairs); sargs.ptr(p_desc);
                                    sargs.u32(n_experts); sargs.u32(n_slots); sargs.u32(n_tokens);
                                    sargs.u32(tile_bn); sargs.u32(n_groups);
                                    sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                    ok_p = launch_args(runtime, "k_w12_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                                }
                            } else {
                                ArgBuf gargs;
                                gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                                gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
                                gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_w12_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                            }
                            if (ok_p) {
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                mc = {true, w12_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                      nullptr, 0u, 0u, 0,
                                      n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_10,
                                      ids->nb[0], ids->nb[1], 0u, 0u,
                                      p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                            }
                        }
                        if (ok_p && (!ids_hit || need_pack_b)) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            const uint32_t m_tiles = (n + 63u) / 64u;
                            const uint64_t wbytes_sw = static_cast<uint64_t>(n_experts) * n * (sw_ag->nb[1] + sw_au->nb[1]);
                            const uint64_t cbytes_sw = static_cast<uint64_t>(n) * P_tot * 4u;
                            uint32_t sw_flags = 0u;
                            if (kfd_nt_enabled() && wbytes_sw > (16ULL << 20) &&
                                !kfd_is_mall_pinned(sw_ag->data) && !kfd_is_mall_pinned(sw_au->data)) {
                                sw_flags |= 1u;
                            }
                            if (kfd_nt_enabled() && cbytes_sw > (20ULL << 20)) {
                                sw_flags |= 2u;
                            }
                            ArgBuf wargs;
                            wargs.ptr(sw_ag->data); wargs.ptr(sw_au->data);
                            wargs.ptr(b_unique_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sw_flags);
                            wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                            wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                            wargs.u64(b_unique_nb1);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                            char swname[56];
                            std::snprintf(swname, sizeof(swname), "k_w12_moe_swiglu_%u_%s", tile_bn, type_suffix(sw_ag->type));
                            fused_ok = launch_args(runtime, swname, m_tiles * T_max_w12, 1, 1, 256, 1, 1, wargs);
                            if (fused_ok) {
                                ctx->registry->moe_buf_in_use = true;
                                ctx->registry->pack_slots[used_pack_slot].in_use = true;
                            }
                        }
                    }
                }
            }
            if (!fused_ok) {
            const uint32_t k_pad = (k + 63u) & ~63u;
            const uint32_t k_stride = k_pad + 64u;
            const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
            const uint32_t T_max = (P_tot / tile_bn) + std::min(P_tot, n_experts);
            const uint64_t meta_sz   = 256ULL;
            const uint64_t pairs_sz  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
            const uint64_t tokpos_sz = kfd_w12_pack_enabled() ? pairs_sz : 0ULL;
            const uint64_t desc_sz   = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
            const uint64_t bpad_sz   = static_cast<uint64_t>(P_tot) * d_nb1;
            const uint64_t total_moe_sz = meta_sz + pairs_sz + tokpos_sz + desc_sz + bpad_sz;
            const uint64_t f10_sz_cap = kfd_w11_enabled() ? (1024ULL << 20) : (256ULL << 20);
            if (total_moe_sz <= f10_sz_cap) {
                const bool moe_bf16 = (sw_ag->type == GGML_TYPE_BF16);
                auto& mc = ctx->registry->moe_cache;
                const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
                const bool ids_hit = mc.valid &&
                                     ((tokpos_sz != 0u) == (mc.p_tokpos != nullptr)) &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz <= ctx->registry->moe_buf_bytes;
                const bool mhit = ids_hit && mc.is_bf16 == moe_bf16 &&
                                  mc.b_ptr == b->data &&
                                  mc.b_type == static_cast<int>(b->type) &&
                                  mc.k == k && mc.b_ne1 == b_ne1_u &&
                                  mc.b_nb1 == b->nb[1] && mc.b_nb2 == b->nb[2];
                void* buf = (mhit || ids_hit) ? static_cast<void*>(mc.p_meta)
                                              : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz));
                if (buf) {
                    uint8_t* p_meta   = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs  = p_meta + meta_sz;
                    uint8_t* p_tokpos = tokpos_sz ? (p_pairs + pairs_sz) : nullptr;
                    uint8_t* p_desc   = p_pairs + pairs_sz + tokpos_sz;
                    uint8_t* p_bpad   = p_desc + desc_sz;
                    bool ok_p = true;
                    if (!mhit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = w12_launch_moe_group(runtime, ids, p_meta, p_pairs, p_tokpos, p_desc,
                                                        n_experts, n_slots, n_tokens, tile_bn) && runtime.barrier();
                        }
                        if (ok_p) {
                            ok_p = w12_launch_moe_pack_b(runtime, ctx->registry, b, p_pairs, p_tokpos, p_meta, p_bpad,
                                                         n_tokens, n_slots, k, k_pad, d_nb1, bpad_sz, moe_bf16);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                            mc = {true, moe_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  b->data, blo, blo + ggml_nbytes(b), static_cast<int>(b->type),
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], b->nb[1], b->nb[2],
                                  p_meta, p_pairs, p_desc, p_bpad, p_tokpos, false};
                        }
                    }
                    if (ok_p) {
                        ArgBuf zargs;
                        zargs.ptr(ids->data); zargs.ptr(p_meta); zargs.ptr(fuse_out->data);
                        zargs.u32(n); zargs.u32(n_slots); zargs.u32(n_tokens); zargs.u32(n_experts);
                        zargs.u64(ids->nb[0]); zargs.u64(ids->nb[1]);
                        zargs.u64(fuse_out->nb[0]); zargs.u64(fuse_out->nb[1]); zargs.u64(fuse_out->nb[2]);
                        ok_p = launch_args(runtime, "k_moe_zero_neg", std::min(P_tot, 80u), 1, 1, 256, 1, 1, zargs);
                    }
                    if (ok_p && !mhit) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 63u) / 64u;
                        ArgBuf wargs;
                        wargs.ptr(sw_ag->data); wargs.ptr(sw_au->data); wargs.ptr(p_bpad); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles);
                        wargs.u64(sw_ag->nb[1]); wargs.u64(sw_ag->nb[2]);
                        wargs.u64(sw_au->nb[1]); wargs.u64(sw_au->nb[2]);
                        wargs.u64(d_nb1);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]); wargs.u64(fuse_out->nb[2]);
                        char swname[56];
                        if (tile_bn == 32u) {
                            std::snprintf(swname, sizeof(swname), "k_w8a_wmma_moe_swiglu_32_%s", type_suffix(sw_ag->type));
                        } else {
                            std::snprintf(swname, sizeof(swname), "k_w11_wmma_moe_swiglu_%u_%s", tile_bn, type_suffix(sw_ag->type));
                        }
                        fused_ok = launch_args(runtime, swname, m_tiles * T_max, 1, 1, (tile_bn == 32u) ? 128 : 256, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            }
        } else if (fuse_kind == 36) {
            // Wave-6A Intra-WG Mega-GDN: CONV_STATE_SSM_SILU + L2_NORM(Q,K) + GDN_S128 + STATE_CPY [+ RMS_NORM_MUL_GATE]
            const ggml_tensor* cnode = cgraph->nodes[unit.mega_aux_idx];
            const ggml_tensor* conv_si = cnode->src[0];
            const ggml_tensor* qkv_in  = cnode->src[1];
            const ggml_tensor* conv_cf = unit.mega_t0;
            const ggml_tensor* conv_sd = unit.mega_t1;
            const GdnL2Info* l2 = (unit.gdn_l2_idx >= 0) ? &gdn_l2_infos[unit.gdn_l2_idx] : nullptr;
            const ggml_tensor* q = (l2 && l2->q_raw) ? l2->q_raw : node->src[0];
            const ggml_tensor* k = (l2 && l2->k_raw) ? l2->k_raw : node->src[1];
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* state = node->src[5];
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            void* sync_p = ctx->registry->ensure_mega_sync_slot(unit.mega_slot_idx);
            if (sync_p) {
                ArgBuf fa;
                fa.ptr(conv_si->data); fa.ptr(qkv_in->data); fa.ptr(conv_cf->data); fa.ptr(conv_sd->data);
                fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data);
                fa.ptr(state->data); fa.ptr(node->data); fa.ptr(fuse_out->data);
                fa.ptr(sync_p);
                fa.u32(H); fa.u32(neq1); fa.u32(nek1);
                fa.u32(unit.mega_u0); fa.u32(unit.mega_u1); fa.u32(unit.mega_u2);
                fa.u64(conv_si->nb[0]); fa.u64(conv_si->nb[1]); fa.u64(qkv_in->nb[1]); fa.u64(conv_cf->nb[1]);
                fa.u64(node->src[3]->nb[1]); fa.u64(node->src[4]->nb[1]);
                fa.f32(l2 ? l2->q_eps : 0.0f); fa.f32(l2 ? l2->q_sc : 0.0f);
                fa.f32(l2 ? l2->k_eps : 0.0f); fa.f32(l2 ? l2->k_sc : 0.0f);
                if (unit.mega_has_ng) {
                    const ggml_tensor* nw = unit.mega_t2;
                    const ggml_tensor* nz = unit.mega_t3;
                    const ggml_tensor* nd = unit.mega_t4;
                    fa.ptr(nw->data); fa.ptr(nz->data); fa.ptr(nd->data);
                    fa.u64(nw->ne[1] > 1 ? nw->nb[1] : 0u);
                    fa.u64(nz->nb[1]);
                    fa.u64(nd->nb[1]);
                    fa.f32(unit.mega_f0);
                    fa.u32(static_cast<uint32_t>(unit.fuse_umode));
                }
                const bool use_gdn_nt = kfd_nt_enabled() && g_nt_gdn_large;
                const char* gname = unit.mega_has_ng
                    ? (use_gdn_nt ? "k_mega_gdn_full_s128_w4_ovl_nt" : "k_mega_gdn_full_s128_w4")
                    : (use_gdn_nt ? "k_mega_gdn_conv_s128_w4_ovl_nt" : "k_mega_gdn_conv_s128_w4");
                fused_ok = launch_args_static(runtime, gname, H * 4u, 1, 1, 256, 1, 1, fa);
            }
        } else if (fuse_kind == 29) {
            const ggml_tensor* as    = node->src[0];
            const ggml_tensor* b     = node->src[1];
            const ggml_tensor* ids   = node->src[2];
            const ggml_tensor* probs = extra_srcs[0];
            const uint32_t n = static_cast<uint32_t>(as->ne[1]);
            const uint32_t k = static_cast<uint32_t>(as->ne[0]);
            const uint32_t n_experts = static_cast<uint32_t>(as->ne[2]);
            const uint32_t n_slots   = static_cast<uint32_t>(ids->ne[0]);
            const uint32_t n_tokens  = static_cast<uint32_t>(ids->ne[1]);
            const uint32_t P_tot = n_slots * n_tokens;
            const bool f29_w10b_q51 = kfd_w10b_moe_enabled() && (as->type == GGML_TYPE_Q5_1);
            const uint32_t avg_t_29 = (P_tot + n_experts - 1u) / n_experts;
            const uint32_t tile_bn = f29_w10b_q51 ? 64u
                                   : ((kfd_w11_enabled() && avg_t_29 > 80u) ? 128u
                                   : ((kfd_w11_enabled() && avg_t_29 > 32u) ? 64u : 32u));
            const uint32_t k_pad = (k + 63u) & ~63u;
            const uint32_t k_stride = k_pad + 64u;
            const uint64_t d_nb1 = static_cast<uint64_t>(k_stride) * 2u;
            const uint32_t T_max = (P_tot / tile_bn) + std::min(P_tot, n_experts);
            const uint64_t meta_sz   = 256ULL;
            const uint64_t pairs_sz  = (static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL;
            const uint64_t tokpos_sz = kfd_w12_pack_enabled() ? pairs_sz : 0ULL;
            const uint64_t desc_sz   = (static_cast<uint64_t>(T_max) * 12u + 255ULL) & ~255ULL;
            const uintptr_t out_lo = reinterpret_cast<uintptr_t>(fuse_out->data);
            const uintptr_t out_hi = out_lo + ggml_nbytes(fuse_out);
            auto overlaps_out = [&](const ggml_tensor* t) -> bool {
                if (!t || !t->data) return false;
                const uintptr_t t_lo = reinterpret_cast<uintptr_t>(t->data);
                const uintptr_t t_hi = t_lo + ggml_nbytes(t);
                return t_lo < out_hi && out_lo < t_hi;
            };
            const bool probs_alias = overlaps_out(probs);
            const bool b_alias     = overlaps_out(b);
            const bool ids_alias   = overlaps_out(ids);
            const bool input_alias = probs_alias || b_alias || ids_alias;
            const bool weight_alias = overlaps_out(as) || overlaps_out(node->src[3]);
            const uint32_t b_ne1_29 = static_cast<uint32_t>(b->ne[1]);
            // Wave-12 (#03): Direct-Gather-B + SLC=1 + ids_hit reuse for avg_t <= 32
            const bool use_w12_03_f29 = kfd_w12_moe3_enabled() && !f29_w10b_q51 && !node->src[3] &&
                                        kfd_w12_moe_type(as->type) && avg_t_29 <= 32u &&
                                        b_ne1_29 > 0u && !input_alias && !weight_alias &&
                                        ggml_nbytes(b) <= (24ULL << 20);
            if (use_w12_03_f29) {
                const uint32_t tile_bn_12 = (avg_t_29 <= 10u) ? 16u : 64u;
                const uint32_t T_max_12 = (P_tot / tile_bn_12) + std::min(P_tot, n_experts);
                const uint64_t desc_sz_12 = (static_cast<uint64_t>(T_max_12) * 12u + 255ULL) & ~255ULL;
                const uint64_t total_moe_sz_12 = meta_sz + pairs_sz + desc_sz_12;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn_12 &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz_12 <= ctx->registry->moe_buf_bytes;
                void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                    : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz_12));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz;
                    uint8_t* p_desc  = p_pairs + pairs_sz;
                    bool ok_p = true;
                    if (!ids_hit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            ArgBuf gargs;
                            gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                            gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn_12);
                            gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = launch_args(runtime, "k_w12_03_moe_group_pairs", 1, 1, 1, 256, 1, 1, gargs);
                            if (ok_p) {
                                const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                                mc = {true, (as->type == GGML_TYPE_BF16), ids->data, ilo, ilo + ggml_nbytes(ids),
                                      nullptr, 0u, 0u, -1,
                                      n_experts, n_slots, n_tokens, tile_bn_12, 0u, 0u,
                                      ids->nb[0], ids->nb[1], 0u, 0u,
                                      p_meta, p_pairs, p_desc, nullptr, nullptr, false};
                            }
                        }
                    }
                    if (ok_p) {
                        const uint32_t n_elems = n * n_tokens;
                        ArgBuf zf;
                        zf.ptr(fuse_out->data); zf.f32(0.0f); zf.u32(n_elems);
                        ok_p = launch_args(runtime, "k_fill_f32_v4", grid_for(n_elems >> 2, 256), 1, 1, 256, 1, 1, zf);
                    }
                    if (ok_p) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 127u) / 128u;
                        ArgBuf wargs;
                        wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs->data); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles);
                        wargs.u32(b_ne1_29); wargs.u32(static_cast<uint32_t>(type_code(b->type)));
                        wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                        wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                        wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                        char f29_name[56];
                        std::snprintf(f29_name, sizeof(f29_name), "k_w12_wmma_moe_%u_down_wsum_%s", tile_bn_12, type_suffix(as->type));
                        fused_ok = launch_args(runtime, f29_name, m_tiles * T_max_12, 1, 1, 256, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            // Wave-12 (#04): Large-ubatch (tile_bn=64/128) direct-gather Down+WSum
            const bool use_w12_04_f29 = !fused_ok && kfd_w12_moe4_enabled() &&
                                        !f29_w10b_q51 && !node->src[3] &&
                                        !weight_alias && !b_alias &&
                                        (tile_bn == 64u || tile_bn == 128u) &&
                                        kfd_w12_moe_type(as->type) && b->type == GGML_TYPE_F32;
            if (use_w12_04_f29) {
                const uint32_t T_max_w12 = (P_tot / tile_bn) + std::min(P_tot, n_experts + 1u);
                const uint32_t n_groups  = (P_tot > 4096u) ? std::min<uint32_t>(32u, (P_tot + 1023u) / 1024u) : 1u;
                const uint64_t desc_sz_w = (static_cast<uint64_t>(T_max_w12) * 12u + 255ULL) & ~255ULL;
                const uint64_t hist_sz_w = (n_groups > 1u) ? ((static_cast<uint64_t>(n_groups) * 516u * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t probs_sz_w = probs_alias ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
                const uint64_t tot_w12   = meta_sz + pairs_sz + desc_sz_w + hist_sz_w + probs_sz_w;
                auto& mc = ctx->registry->moe_cache;
                const bool ids_hit = mc.valid && mc.has_w12_meta && mc.p_tokpos == nullptr &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     tot_w12 <= ctx->registry->moe_buf_bytes;
                void* buf = ids_hit ? static_cast<void*>(mc.p_meta)
                                    : ctx->registry->ensure_moe_buf(static_cast<size_t>(tot_w12));
                if (buf) {
                    uint8_t* p_meta  = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs = p_meta + meta_sz;
                    uint8_t* p_desc  = p_pairs + pairs_sz;
                    uint8_t* p_hist  = p_desc + desc_sz_w;
                    uint8_t* p_probs = p_hist + hist_sz_w;
                    const void* probs_ptr = probs->data;
                    bool ok_p = true;
                    if ((!ids_hit || probs_alias) && ctx->registry->moe_buf_in_use) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p && !ids_hit) {
                        ctx->registry->w9a_moe_cache.valid = false;
                        if (n_groups > 1u) {
                            ArgBuf hargs;
                            hargs.ptr(ids->data); hargs.ptr(p_hist);
                            hargs.u32(n_experts); hargs.u32(n_slots); hargs.u32(n_tokens); hargs.u32(n_groups);
                            hargs.u64(ids->nb[0]); hargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_w12_moe_group_hist", n_groups, 1, 1, 256, 1, 1, hargs) &&
                                   runtime.barrier();
                            if (ok_p) {
                                ArgBuf sargs;
                                sargs.ptr(ids->data); sargs.ptr(p_hist);
                                sargs.ptr(p_meta); sargs.ptr(p_pairs); sargs.ptr(p_desc);
                                sargs.u32(n_experts); sargs.u32(n_slots); sargs.u32(n_tokens);
                                sargs.u32(tile_bn); sargs.u32(n_groups);
                                sargs.u64(ids->nb[0]); sargs.u64(ids->nb[1]);
                                ok_p = launch_args(runtime, "k_w12_moe_group_scatter", n_groups, 1, 1, 256, 1, 1, sargs);
                            }
                        } else {
                            ArgBuf gargs;
                            gargs.ptr(ids->data); gargs.ptr(p_meta); gargs.ptr(p_pairs); gargs.ptr(p_desc);
                            gargs.u32(n_experts); gargs.u32(n_slots); gargs.u32(n_tokens); gargs.u32(tile_bn);
                            gargs.u64(ids->nb[0]); gargs.u64(ids->nb[1]);
                            ok_p = launch_args(runtime, "k_w12_moe_group_single", 1, 1, 1, 256, 1, 1, gargs);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            mc = {true, (as->type == GGML_TYPE_BF16), ids->data, ilo, ilo + ggml_nbytes(ids),
                                  nullptr, 0u, 0u, 0,
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_29,
                                  ids->nb[0], ids->nb[1], 0u, 0u,
                                  p_meta, p_pairs, p_desc, nullptr, nullptr, true};
                        }
                    }
                    if (ok_p && probs_alias) {
                        const char* cpyk = pick_elem_kernel(ctx->registry, "k_copy_f32", "k_copy_f32_v4",
                                                            P_tot, probs->data, nullptr, p_probs);
                        ok_p = launch_copy(runtime, probs->data, p_probs, P_tot, cpyk);
                        probs_ptr = p_probs;
                        mc.b_ptr = nullptr;
                        mc.p_bpad = nullptr;
                    }
                    if (ok_p && (probs_alias || ids_alias)) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t n_elems = n * n_tokens;
                        ArgBuf zf;
                        zf.ptr(fuse_out->data); zf.f32(0.0f); zf.u32(n_elems);
                        ok_p = launch_args(runtime, "k_fill_f32_v4", grid_for(n_elems >> 2, 256), 1, 1, 256, 1, 1, zf);
                    }
                    if (ok_p) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (n + 127u) / 128u;
                        const uint64_t wbytes_dn = static_cast<uint64_t>(n_experts) * n * as->nb[1];
                        const uint32_t dn_flags =
                            (kfd_nt_enabled() && wbytes_dn > (16ULL << 20) && !kfd_is_mall_pinned(as->data)) ? 1u : 0u;
                        ArgBuf wargs;
                        wargs.ptr(as->data); wargs.ptr(b->data); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                        wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                        wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(b_ne1_29); wargs.u32(dn_flags);
                        wargs.u64(as->nb[1]); wargs.u64(as->nb[2]);
                        wargs.u64(b->nb[1]); wargs.u64(b->nb[2]);
                        wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                        wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                        char f29_name[56];
                        std::snprintf(f29_name, sizeof(f29_name), "k_w12_moe_down_wsum_%u_%s", tile_bn, type_suffix(as->type));
                        fused_ok = launch_args(runtime, f29_name, m_tiles * T_max, 1, 1, 256, 1, 1, wargs);
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
            const uint64_t bpad_sz  = (static_cast<uint64_t>(P_tot) * d_nb1 + 255ULL) & ~255ULL;
            const uint64_t probs_sz = probs_alias ? ((static_cast<uint64_t>(P_tot) * 4u + 255ULL) & ~255ULL) : 0ULL;
            const uint64_t total_moe_sz = meta_sz + pairs_sz + tokpos_sz + desc_sz + bpad_sz + probs_sz;
            const uint64_t f29_sz_cap = kfd_w11_enabled() ? (1024ULL << 20) : (256ULL << 20);
            if (!fused_ok && !weight_alias && total_moe_sz <= f29_sz_cap) {
                const bool moe_bf16 = (as->type == GGML_TYPE_BF16);
                auto& mc = ctx->registry->moe_cache;
                const uint32_t b_ne1_u = static_cast<uint32_t>(b->ne[1]);
                const bool ids_hit = mc.valid &&
                                     ((tokpos_sz != 0u) == (mc.p_tokpos != nullptr)) &&
                                     mc.ids_ptr == ids->data &&
                                     mc.n_experts == n_experts && mc.n_slots == n_slots &&
                                     mc.n_tokens == n_tokens && mc.tile_bn == tile_bn &&
                                     mc.ids_nb0 == ids->nb[0] && mc.ids_nb1 == ids->nb[1] &&
                                     total_moe_sz <= ctx->registry->moe_buf_bytes;
                const bool mhit = ids_hit && mc.is_bf16 == moe_bf16 &&
                                  mc.b_ptr == b->data &&
                                  mc.b_type == static_cast<int>(b->type) &&
                                  mc.k == k && mc.b_ne1 == b_ne1_u &&
                                  mc.b_nb1 == b->nb[1] && mc.b_nb2 == b->nb[2];
                void* buf = (mhit || ids_hit) ? static_cast<void*>(mc.p_meta)
                                              : ctx->registry->ensure_moe_buf(static_cast<size_t>(total_moe_sz));
                if (buf) {
                    uint8_t* p_meta   = static_cast<uint8_t*>(buf);
                    uint8_t* p_pairs  = p_meta + meta_sz;
                    uint8_t* p_tokpos = tokpos_sz ? (p_pairs + pairs_sz) : nullptr;
                    uint8_t* p_desc   = p_pairs + pairs_sz + tokpos_sz;
                    uint8_t* p_bpad   = p_desc + desc_sz;
                    bool ok_p = true;
                    if (!mhit) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p && !ids_hit) {
                            ctx->registry->w9a_moe_cache.valid = false;
                            ok_p = w12_launch_moe_group(runtime, ids, p_meta, p_pairs, p_tokpos, p_desc,
                                                        n_experts, n_slots, n_tokens, tile_bn) && runtime.barrier();
                        }
                        if (ok_p) {
                            ok_p = w12_launch_moe_pack_b(runtime, ctx->registry, b, p_pairs, p_tokpos, p_meta, p_bpad,
                                                         n_tokens, n_slots, k, k_pad, d_nb1, bpad_sz, moe_bf16);
                        }
                        if (ok_p) {
                            const uintptr_t ilo = reinterpret_cast<uintptr_t>(ids->data);
                            const uintptr_t blo = reinterpret_cast<uintptr_t>(b->data);
                            mc = {true, moe_bf16, ids->data, ilo, ilo + ggml_nbytes(ids),
                                  b->data, blo, blo + ggml_nbytes(b), static_cast<int>(b->type),
                                  n_experts, n_slots, n_tokens, tile_bn, k, b_ne1_u,
                                  ids->nb[0], ids->nb[1], b->nb[1], b->nb[2],
                                  p_meta, p_pairs, p_desc, p_bpad, p_tokpos, false};
                        }
                    }
                    uint8_t* p_probs = p_bpad + bpad_sz;
                    const void* probs_ptr = probs->data;
                    if (ok_p && probs_alias) {
                        if (ctx->registry->moe_buf_in_use) {
                            ok_p = runtime.barrier();
                            if (ok_p) ctx->registry->clear_in_use();
                        }
                        if (ok_p) {
                            const char* cpyk = pick_elem_kernel(ctx->registry, "k_copy_f32", "k_copy_f32_v4",
                                                                P_tot, probs->data, nullptr, p_probs);
                            ok_p = launch_copy(runtime, probs->data, p_probs, P_tot, cpyk);
                            probs_ptr = p_probs;
                        }
                    }
                    if (ok_p && input_alias) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t n_elems = n * n_tokens;
                        ArgBuf zf;
                        zf.ptr(fuse_out->data); zf.f32(0.0f); zf.u32(n_elems);
                        ok_p = launch_args(runtime, "k_fill_f32_v4", grid_for(n_elems >> 2, 256), 1, 1, 256, 1, 1, zf);
                    }
                    if (ok_p) {
                        ok_p = runtime.barrier();
                        if (ok_p) ctx->registry->clear_in_use();
                    }
                    if (ok_p) {
                        const uint32_t m_tiles = (!f29_w10b_q51 && tile_bn >= 64u) ? ((n + 127u) / 128u) : ((n + 63u) / 64u);
                        if (f29_w10b_q51) {
                            const ggml_tensor* sa29 = node->src[3];
                            uint32_t sa_m29 = 0u;
                            if (sa29) {
                                const bool pce = sa29->ne[0] == as->ne[1] && sa29->ne[1] == as->ne[2] &&
                                                 sa29->ne[2] == 1 && sa29->ne[3] == 1;
                                if (pce) sa_m29 = 3u;
                                else if (ggml_nelements(sa29) == as->ne[2]) sa_m29 = 2u;
                                else sa_m29 = 1u;
                            }
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(p_bpad); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.ptr(sa29 ? sa29->data : nullptr);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles); wargs.u32(sa_m29);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]); wargs.u64(d_nb1);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            wargs.u64(sa29 ? sa29->nb[0] : 0u); wargs.u64(sa29 ? sa29->nb[1] : 0u);
                            fused_ok = launch_args(runtime, "k_w10b_wmma_moe_64_down_wsum_q5_1", m_tiles * T_max, 1, 1, 128, 1, 1, wargs);
                        } else {
                            ArgBuf wargs;
                            wargs.ptr(as->data); wargs.ptr(p_bpad); wargs.ptr(probs_ptr); wargs.ptr(fuse_out->data);
                            wargs.ptr(p_meta); wargs.ptr(p_pairs); wargs.ptr(p_desc);
                            wargs.u32(n); wargs.u32(k); wargs.u32(m_tiles);
                            wargs.u64(as->nb[1]); wargs.u64(as->nb[2]); wargs.u64(d_nb1);
                            wargs.u64(probs->nb[1]); wargs.u64(probs->nb[2]);
                            wargs.u64(fuse_out->nb[0]); wargs.u64(fuse_out->nb[1]);
                            char f29_name[56];
                            if (tile_bn == 32u) {
                                std::snprintf(f29_name, sizeof(f29_name), kfd_w8a_moe_enabled() ? "k_w8a_wmma_moe_32_down_wsum_%s" : "k_wmma_moe_32_down_wsum_%s", type_suffix(as->type));
                            } else {
                                std::snprintf(f29_name, sizeof(f29_name), "k_w11_wmma_moe_%u_down_wsum_%s", tile_bn, type_suffix(as->type));
                            }
                            fused_ok = launch_args(runtime, f29_name, m_tiles * T_max, 1, 1, (tile_bn == 32u) ? 128 : 256, 1, 1, wargs);
                        }
                        if (fused_ok) ctx->registry->moe_buf_in_use = true;
                    }
                }
            }
        }

        if (fuse_kind == 0 && gdn_l2_idx >= 0) {
            const GdnL2Info& l2 = gdn_l2_infos[gdn_l2_idx];
            const ggml_tensor* q = l2.q_raw ? l2.q_raw : node->src[0];
            const ggml_tensor* k = l2.k_raw ? l2.k_raw : node->src[1];
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* state = node->src[5];
            const uint32_t H = static_cast<uint32_t>(v->ne[1]);
            const uint32_t nt = static_cast<uint32_t>(v->ne[2]);
            const uint32_t ns = static_cast<uint32_t>(v->ne[3]);
            const uint32_t neq1 = static_cast<uint32_t>(q->ne[1]);
            const uint32_t nek1 = static_cast<uint32_t>(k->ne[1]);
            const uint32_t rq3 = static_cast<uint32_t>(q->ne[3] > 0 ? v->ne[3] / q->ne[3] : 1);
            const uint32_t rk3 = static_cast<uint32_t>(k->ne[3] > 0 ? v->ne[3] / k->ne[3] : 1);
            ArgBuf fa;
            fa.ptr(q->data); fa.ptr(k->data); fa.ptr(v->data);
            fa.ptr(node->src[3]->data); fa.ptr(node->src[4]->data); fa.ptr(state->data);
            fa.ptr(node->data); fa.ptr(nullptr);
            fa.u32(H); fa.u32(nt); fa.u32(ns); fa.u32(neq1); fa.u32(nek1);
            fa.u32(rq3); fa.u32(rk3);
            fa.u64(static_cast<uint64_t>(state->nb[3] / sizeof(float)));
            fa.u64(q->nb[1]); fa.u64(q->nb[2]); fa.u64(q->nb[3]);
            fa.u64(k->nb[1]); fa.u64(k->nb[2]); fa.u64(k->nb[3]);
            fa.u64(v->nb[1]); fa.u64(v->nb[2]); fa.u64(v->nb[3]);
            fa.u64(node->src[3]->nb[1]); fa.u64(node->src[3]->nb[2]); fa.u64(node->src[3]->nb[3]);
            fa.u64(node->src[4]->nb[1]); fa.u64(node->src[4]->nb[2]); fa.u64(node->src[4]->nb[3]);
            fa.f32(l2.q_eps); fa.f32(l2.q_sc); fa.f32(l2.k_eps); fa.f32(l2.k_sc);
            if (nt >= 32u &&
                dispatch_w8b_gdn_wy_s128(runtime, ctx->registry, q, k, v, node->src[3], node->src[4], state,
                                         node->data, nullptr, l2.q_eps, l2.q_sc, l2.k_eps, l2.k_sc)) {
                fused_ok = true;
            } else {
                fused_ok = launch_args(runtime, "k_gated_delta_net_fast_s128_l2", ns * H * 8u, 1, 1, 128, 1, 1, fa);
            }
            if (!fused_ok) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: launch failed for gdn_l2: %s\n", runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
        }
        if (fused_ok) {
            if (kfd_timing && fuse_kind > 0 && fuse_kind < 40) ++stat_fuse[fuse_kind];
            if (kfd_timing && fuse_kind == 0 && static_cast<int>(node->op) < 128) ++stat_op[static_cast<int>(node->op)];
        } else {
            if (fuse_kind != 0) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: fused launch f%d failed: %s\n", fuse_kind, runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
            if (kfd_timing && static_cast<int>(node->op) < 128) ++stat_op[static_cast<int>(node->op)];
            const bool src0_ro = (node->op == GGML_OP_MUL_MAT && node->src[0] && !is_tensor_written(node->src[0]));
            bool dual_pack_b = false;
            if (kfd_w12_pack_enabled() && node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                node->src[1]->type == GGML_TYPE_F32 && node->src[1]->ne[1] >= 24 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1) {
                const ggml_tensor* b0 = node->src[1];
                const bool bf0 = (node->src[0]->type == GGML_TYPE_BF16);
                const MemRange br0 = tensor_range(b0);
                const size_t look_end = std::min(sched_order.size(), ui + 32u);
                for (size_t uj = ui + 1u; uj < look_end; ++uj) {
                    const OpUnit& uu = op_units[sched_order[uj]];
                    const ggml_tensor* nj = cgraph->nodes[uu.node_idx];
                    bool overwrites = false;
                    if (uu.write_cnt > 0u && br0.lo < uu.w_max && uu.w_min < br0.hi) {
                        for (uint32_t w_ = 0u; w_ < uu.write_cnt; ++w_) {
                            if (ranges_overlap(br0, unit_writes[uu.write_off + w_])) {
                                overwrites = true;
                                break;
                            }
                        }
                    }
                    if (overwrites) break;
                    if (uu.fuse_kind == 0 && nj->op == GGML_OP_MUL_MAT && nj->src[0] && nj->src[1] &&
                        nj->src[1]->data == b0->data && nj->src[1]->type == GGML_TYPE_F32 &&
                        nj->src[1]->ne[0] == b0->ne[0] && nj->src[1]->ne[1] == b0->ne[1] &&
                        nj->src[1]->ne[2] == 1 && nj->src[1]->ne[3] == 1 &&
                        nj->src[1]->nb[1] == b0->nb[1] &&
                        !(nj->src[0]->type == GGML_TYPE_F32 && op_i32(nj, 0) == GGML_PREC_F32) &&
                        (nj->src[0]->type == GGML_TYPE_BF16) != bf0) {
                        dual_pack_b = true;
                        break;
                    }
                    if (((uu.fuse_kind == 0 && nj->op == GGML_OP_MUL_MAT_ID) || uu.fuse_kind == 10) &&
                        nj->src[1] && nj->src[1]->data == b0->data && nj->src[1]->type == GGML_TYPE_F32 &&
                        nj->src[1]->ne[0] == b0->ne[0] && nj->src[1]->ne[1] == 1 &&
                        nj->src[1]->ne[2] == b0->ne[1] && nj->src[1]->nb[2] == b0->nb[1]) {
                        const ggml_tensor* aj = (uu.fuse_kind == 10) ? uu.sw_ag : nj->src[0];
                        if (aj && (aj->type == GGML_TYPE_BF16) != bf0) {
                            dual_pack_b = true;
                            break;
                        }
                    }
                }
            }
            if (!dispatch_op(runtime, ctx->registry, node, src0_ro, nullptr, dual_pack_b)) {
                if (do_capture) runtime.abort_capture();
                std::fprintf(stderr, "ggml-kfd: launch failed for op %d (%s): %s\n",
                             static_cast<int>(node->op), ggml_op_name(node->op),
                             runtime.last_error().c_str());
                return GGML_STATUS_FAILED;
            }
        }

        for (uint32_t w_ = 0; w_ < n_op_writes; ++w_) {
            const MemRange& wr = op_writes[w_];
            push_dw(wr);
            for (int s = 0; s < KfdRegistry::kPackSlots; ++s) {
                auto& pc = ctx->registry->pack_slots[s].cache;
                if (pc.valid && ranges_overlap(wr, {pc.src_lo, pc.src_hi})) pc.valid = false;
            }
            auto& mc = ctx->registry->moe_cache;
            if (mc.valid && (ranges_overlap(wr, {mc.ids_lo, mc.ids_hi}) || ranges_overlap(wr, {mc.b_lo, mc.b_hi}))) mc.valid = false;
            auto& w9mc = ctx->registry->w9a_moe_cache;
            if (w9mc.valid && ranges_overlap(wr, {w9mc.ids_lo, w9mc.ids_hi})) w9mc.valid = false;
            if (wr.lo < wr.hi) ctx->registry->invalidate_zip_range(wr.lo, wr.hi);
        }
        if (f34_populated_tasks && f34_tasks_buf) {
            const uint32_t k_top34 = static_cast<uint32_t>(fuse_out->ne[0]);
            const uint32_t m_rt34  = static_cast<uint32_t>(node->src[1]->ne[1]);
            const uintptr_t ilo34  = reinterpret_cast<uintptr_t>(fuse_out2->data);
            ctx->registry->w9a_moe_cache = {
                true, fuse_out2->data, ilo34, ilo34 + ggml_nbytes(fuse_out2),
                k_top34, m_rt34, fuse_out2->nb[0], fuse_out2->nb[1], f34_tasks_buf
            };
            ctx->registry->moe_buf_in_use = true;
        }
        for (uint32_t r_ = 0; r_ < n_op_reads; ++r_) {
            push_dr(op_reads[r_]);
        }
        if (uses_scratch) scratch_dirty = true;
        ++real_launches;
        if (real_launches == 1u || (real_launches & 63u) == 0u) runtime.flush();
    }
    if (do_capture) {
        runtime.flush(); // Kick GPU immediately so snapshot & karg backup overlap with GPU execution!
        int slot = (!replay_cache[0].valid || (replay_cache[1].valid && replay_cache[0].lru <= replay_cache[1].lru)) ? 0 : 1;
        CachedGraph& cg = replay_cache[slot];
        std::vector<uint32_t> pm4_tmp;
        std::vector<uint8_t> karg_tmp;
        uint64_t kg_tmp = 0;
        if (runtime.end_capture(pm4_tmp, karg_tmp, kg_tmp)) {
            cg.valid = true;
            cg.reg_ptr = ctx->registry;
            cg.n_nodes = cgraph->n_nodes;
            cg.lru = ++replay_lru;
            cg.scratch_va = ctx->registry->scratch.va;
            cg.moe_va = ctx->registry->moe_buf.va;
            for (int s = 0; s < KfdRegistry::kPackSlots; ++s) cg.pack_va[s] = ctx->registry->pack_slots[s].buf.va;
            cg.zip_epoch = ctx->registry->zip_epoch;
            cg.karg_gen = kg_tmp;
            cg.stat_bars = stat_barriers;
            cg.stat_fbars = stat_flush_barriers;
            cg.pm4 = std::move(pm4_tmp);
            cg.karg = std::move(karg_tmp);
            cg.meta.resize(static_cast<size_t>(cgraph->n_nodes));
            cg.comp.clear(); cg.comp.reserve(static_cast<size_t>(cgraph->n_nodes / 2 + 16));
            cg.srcs.clear(); cg.srcs.reserve(static_cast<size_t>(cgraph->n_nodes));
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                const ggml_tensor* t = cgraph->nodes[j];
                MetaSnap& m = cg.meta[static_cast<size_t>(j)];
                if (!t) { m = {0xff, 0, 0, 0, nullptr, nullptr}; continue; }
                m.op = static_cast<uint8_t>(t->op);
                m.type = static_cast<uint8_t>(t->type);
                m.flags = static_cast<uint16_t>(t->flags & 0xffff);
                m.src_mask = 0u;
                m.data = t->data;
                m.view_src_data = t->view_src ? t->view_src->data : nullptr;
                if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                    t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                    t->op == GGML_OP_TRANSPOSE) continue;
                ComputeSnap c{};
                c.node_idx = j;
                std::memcpy(c.ne, t->ne, sizeof(c.ne));
                std::memcpy(c.nb, t->nb, sizeof(c.nb));
                std::memcpy(c.op_params, t->op_params, sizeof(c.op_params));
                cg.comp.push_back(c);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor* st = t->src[s];
                    if (!st) continue;
                    m.src_mask |= (1u << s);
                    SrcSnap sc{};
                    sc.data = st->data;
                    sc.type = static_cast<uint8_t>(st->type);
                    sc.slot = static_cast<uint8_t>(s);
                    std::memcpy(sc.ne, st->ne, sizeof(sc.ne));
                    std::memcpy(sc.nb, st->nb, sizeof(sc.nb));
                    cg.srcs.push_back(sc);
                }
            }
        }
    }
    const auto t_before_fin = kfd_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!runtime.finish()) {
        std::fprintf(stderr, "ggml-kfd: finish failed: %s\n", runtime.last_error().c_str());
        return GGML_STATUS_FAILED;
    }
    if (!ctx->registry->retired_scratch.empty()) {
        ctx->registry->drain_retired_scratch();
    }
    if (do_ts) {
        g_ts_recs = nullptr; g_ts_va = 0;
        const auto t_ts_end = std::chrono::steady_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t_ts_end - t_enter).count();
        const uint64_t* ts_p = static_cast<const uint64_t*>(runtime.address(ts_alloc));
        std::unordered_map<std::string, double> by_k;
        std::unordered_map<std::string, int> cnt_k;
        double sum_ms = 0.0, wall_ms = 0.0, freq_mhz = 100.0;
        if (g_ts_idx >= 2u && ts_p[g_ts_idx - 1u] > ts_p[0]) {
            const uint64_t total_ticks = ts_p[g_ts_idx - 1u] - ts_p[0];
            freq_mhz = static_cast<double>(total_ticks) / (cpu_ms * 1000.0);
            const double scale_ms = 1e-5; // 100 MHz GPU timestamp counter -> ms
            wall_ms = static_cast<double>(total_ticks) * scale_ms;
            for (size_t k_ = 0; k_ < ts_recs.size(); ++k_) {
                uint64_t dt = ts_p[k_*2 + 1] - ts_p[k_*2];
                double ms = static_cast<double>(dt) * scale_ms;
                char key[96];
                std::snprintf(key, sizeof(key), "%s [gx=%u]", ts_recs[k_].name.c_str(), ts_recs[k_].gx);
                by_k[key] += ms;
                cnt_k[key] += 1;
                sum_ms += ms;
            }
        }
        std::vector<std::pair<double, std::string>> rows;
        for (auto& kv : by_k) rows.push_back({kv.second, kv.first});
        std::sort(rows.begin(), rows.end(), [](const std::pair<double, std::string>& a, const std::pair<double, std::string>& b){ return a.first > b.first; });
        std::fprintf(stderr, "=== [kfd-hw-ts] kernels=%zu cpu=%.3fms gpu_wall=%.3fms (est=%.1fMHz) ksum=%.3fms gap=%.3fms ===\n",
                     ts_recs.size(), cpu_ms, wall_ms, freq_mhz, sum_ms, wall_ms - sum_ms);
        for (size_t r_ = 0; r_ < std::min<size_t>(38, rows.size()); ++r_) {
            const auto& nm = rows[r_].second;
            double ms = rows[r_].first;
            int cnt = cnt_k[nm];
            std::fprintf(stderr, "  %6.3f ms (%4.1f%%)  %4d calls  %6.2f us/call  %s\n",
                         ms, 100.0 * ms / (wall_ms > 0 ? wall_ms : 1.0), cnt, ms * 1000.0 / cnt, nm.c_str());
        }
    }
    if (kfd_timing) {
        const auto t_exit = std::chrono::steady_clock::now();
        double out_ms = std::chrono::duration<double, std::milli>(t_enter - t_last_exit).count();
        double enc_ms = std::chrono::duration<double, std::milli>(t_before_fin - t_enter).count();
        double gpu_ms = std::chrono::duration<double, std::milli>(t_exit - t_before_fin).count();
        t_last_exit = t_exit;
        std::fprintf(stderr, "[kfd-time] nodes=%4d bars=%4u(+%u flush) out=%.3fms enc=%.3fms gpu=%.3fms tot=%.3fms\n",
                     cgraph->n_nodes, stat_barriers, stat_flush_barriers, out_ms, enc_ms, gpu_ms, out_ms + enc_ms + gpu_ms);
        static int printed_once = 0;
        if (printed_once++ == 3) {
            std::fprintf(stderr, "[kfd-fuse]");
            for (int fk = 1; fk < 40; ++fk) if (stat_fuse[fk]) std::fprintf(stderr, " f%d=%u", fk, stat_fuse[fk]);
            std::fprintf(stderr, "\n[kfd-ops]");
            for (int ok = 0; ok < 128; ++ok) if (stat_op[ok]) std::fprintf(stderr, " %s=%u", ggml_op_name(static_cast<ggml_op>(ok)), stat_op[ok]);
            std::fprintf(stderr, "\n");
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    KfdRegistry* registry = registry_from_dev(dev);
    if (!registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", registry->error.c_str());
        return nullptr;
    }
    KfdBackend* ctx = new (std::nothrow) KfdBackend;
    if (!ctx) return nullptr;
    ctx->registry = registry;
    ctx->backend.device = dev;
    ctx->backend.context = ctx;
    ctx->backend.guid = &ctx->guid;
    static const uint8_t prefix[4] = {'K', 'F', 'D', 0};
    std::memcpy(ctx->guid, prefix, sizeof(prefix));
    const uintptr_t id = reinterpret_cast<uintptr_t>(ctx);
    std::memcpy(ctx->guid + sizeof(prefix), &id, sizeof(id));
    ctx->backend.iface = {};
    ctx->backend.iface.get_name = backend_get_name;
    ctx->backend.iface.free = backend_free;
    ctx->backend.iface.synchronize = backend_synchronize;
    ctx->backend.iface.graph_compute = backend_graph_compute;
    return &ctx->backend;
}

ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t dev) {
    return &registry_from_dev(dev)->buft;
}
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) { return supports_op(op); }
bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == &registry_from_dev(dev)->buft;
}
bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor*) { return false; }

const char* reg_get_name(ggml_backend_reg_t) { return "kfd"; }
size_t reg_get_device_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (index != 0) return nullptr;
    return &static_cast<KfdRegistry*>(reg->context)->dev;
}
void* reg_get_proc_address(ggml_backend_reg_t, const char*) { return nullptr; }

ggml_backend_reg_t make_registry() {
    KfdRegistry* ctx = new (std::nothrow) KfdRegistry;
    if (!ctx) return nullptr;
    ctx->tuning = KfdTuning::load();
    ctx->reg.api_version = GGML_BACKEND_API_VERSION;
    ctx->reg.context = ctx;
    ctx->reg.iface = {};
    ctx->reg.iface.get_name = reg_get_name;
    ctx->reg.iface.get_device_count = reg_get_device_count;
    ctx->reg.iface.get_device = reg_get_device;
    ctx->reg.iface.get_proc_address = reg_get_proc_address;
    ctx->dev.reg = &ctx->reg;
    ctx->dev.context = ctx;
    ctx->dev.iface = {};
    ctx->dev.iface.get_name = dev_get_name;
    ctx->dev.iface.get_description = dev_get_description;
    ctx->dev.iface.get_memory = dev_get_memory;
    ctx->dev.iface.get_type = dev_get_type;
    ctx->dev.iface.get_props = dev_get_props;
    ctx->dev.iface.init_backend = dev_init_backend;
    ctx->dev.iface.get_buffer_type = dev_get_buffer_type;
    ctx->dev.iface.supports_op = dev_supports_op;
    ctx->dev.iface.supports_buft = dev_supports_buft;
    ctx->dev.iface.offload_op = dev_offload_op;
    ctx->buft.device = &ctx->dev;
    ctx->buft.context = ctx;
    ctx->buft.iface = {};
    ctx->buft.iface.get_name = buft_get_name;
    ctx->buft.iface.alloc_buffer = buft_alloc_buffer;
    ctx->buft.iface.get_alignment = buft_get_alignment;
    ctx->buft.iface.get_max_size = buft_get_max_size;
    ctx->buft.iface.is_host = buft_is_host;
    return &ctx->reg;
}

} // namespace

#if defined(__GNUC__)
#define KFD_EXPORT __attribute__((visibility("default")))
#else
#define KFD_EXPORT
#endif

extern "C" KFD_EXPORT ggml_backend_reg_t ggml_backend_init(void) {
    return make_registry();
}
extern "C" KFD_EXPORT int ggml_backend_score(void) {
    return KfdRuntime::available() ? 100 : 0;
}
