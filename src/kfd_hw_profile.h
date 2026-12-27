#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace kfd_v2 {

// Measured hardware memory hierarchy profile for dynamic planning & cache keying.
// Defaults reflect empirical measurements on Strix Halo (gfx1151, strix-01/strix-02).
// See docs/strix-halo-memory-map.md for full benchmark methodology and raw tables.
struct KfdHwProfile {
    std::string arch = "gfx1151";
    uint32_t cu_count = 40;
    uint32_t wgp_count = 20;
    uint32_t sa_count = 4;
    uint32_t wave_size = 32;

    // Capacities (bytes) from /sys/class/kfd/kfd/topology/nodes/1/caches/*
    uint64_t l0s_bytes_per_wgp = 16ULL << 10;   // 16 KiB scalar data cache / WGP
    uint64_t l0v_bytes_per_cu  = 32ULL << 10;   // 32 KiB vector data cache / CU (1.25 MiB total)
    uint64_t lds_bytes_per_cu  = 64ULL << 10;   // 64 KiB LDS / CU (2.5 MiB total)
    uint64_t gl1_bytes_per_sa  = 256ULL << 10;  // 256 KiB / SA (1.0 MiB total)
    uint64_t gl2_bytes         = 2ULL << 20;    // 2.0 MiB unified GPU L2
    uint64_t mall_bytes        = 32ULL << 20;   // 32.0 MiB Infinity Cache (L3)
    uint64_t mall_budget_bytes = 30ULL << 20;   // Safe pinning budget (leaves 2 MiB headroom)
    uint64_t mall_kv_budget    = 24ULL << 20;   // Safe KV pinning budget

    // Measured sustained bandwidths (GB/s) at hot clocks (sclk=2900/mclk=1000/fclk=2000 MHz)
    double l0v_read_gbs        = 14740.0;       // 99.3% of 14.85 TB/s theoretical
    double lds_read_gbs        = 7650.0;        // ~66 B/cycle/CU (1.93x slower than L0V!)
    double lds_write_gbs       = 8540.0;        // ~74 B/cycle/CU
    double mall_read_aux2_gbs  = 1142.9;        // aux=2 (SLC only) — best MALL hit
    double mall_read_aux0_gbs  = 1016.1;        // aux=0 (normal)
    double mall_read_aux4_gbs  = 220.2;         // aux=4 (DLC) — bypasses MALL!
    double mall_read_aux6_gbs  = 249.7;         // aux=6 (SLC|DLC) — bypasses MALL!
    double dram_read_gbs       = 232.6;         // GPU-only peak (90.9% of 256.0 raw pin rate)
    double dram_write_norm_gbs = 223.1;         // Beats non-temporal write_slc (218.5 GB/s)
    double dram_write_slc_gbs  = 218.5;
    double dram_copy_gbs       = 213.0;
    double combined_cpu_gpu_gbs = 239.85;       // 93.7% of 256.0 GB/s raw pin rate

    // Measured latencies (ns, Sattolo single-cycle pointer chase)
    double lds_lat_ns          = 17.9;          // 2.5x lower latency than L0V
    double l0v_lat_ns          = 45.5;
    double gl1_lat_ns          = 60.7;
    double gl2_lat_ns          = 106.6;
    double mall_lat_ns         = 208.9;
    double dram_lat_ns         = 196.1;

    // LPDDR5X stride aliasing rule (multi-row same-column waves collapse -34% to -57%)
    uint32_t alias_period_bytes = 4096;
    uint32_t alias_pad_bytes    = 256;          // Recovers 100 -> 232.6 GB/s peak

    // Verified cache hint encoding on gfx1151 (confirmed via llvm-objdump)
    uint32_t aux_normal = 0; // no modifier
    uint32_t aux_mall   = 2; // slc       -> hits MALL at 1,142.9 GB/s
    uint32_t aux_stream = 6; // slc dlc   -> bypasses MALL cleanly for cold streaming

    // Always true for gfx1151: VRAM carveout (1 GiB) == GTT (124 GiB)
    bool vram_equals_gtt = true;

    static KfdHwProfile strix_halo_default() noexcept {
        return KfdHwProfile{};
    }

    uint64_t l0v_total_bytes() const noexcept {
        return uint64_t(cu_count) * l0v_bytes_per_cu;
    }

    bool fits_l0v_per_cu(uint64_t bytes) const noexcept {
        return bytes <= l0v_bytes_per_cu;
    }

    bool fits_lds_per_cu(uint64_t bytes) const noexcept {
        return bytes <= lds_bytes_per_cu;
    }

    bool fits_mall(uint64_t bytes) const noexcept {
        return bytes <= mall_budget_bytes;
    }

    // Detects strides where multi-row same-column reads alias on LPDDR5X channels.
    // Empirical data: mod 4096 == 0 -> -57% (100 GB/s), mod 4096 == 64 or 4032 -> -34% (154 GB/s).
    bool is_alias_hazard_stride(uint64_t row_stride_bytes) const noexcept {
        if (alias_period_bytes == 0 || row_stride_bytes + 64 < alias_period_bytes) return false;
        const uint64_t rem = row_stride_bytes % alias_period_bytes;
        return rem == 0 || rem == 64 || rem == (alias_period_bytes - 64);
    }

    // Returns a safe padded row stride (>= row_stride_bytes, 128 B aligned, no 4 KB alias).
    uint64_t safe_row_stride(uint64_t row_stride_bytes, uint64_t align_bytes = 128) const noexcept {
        if (row_stride_bytes == 0) return 0;
        const uint64_t a = (align_bytes > 0) ? align_bytes : 1;
        uint64_t s = ((row_stride_bytes + a - 1) / a) * a;
        if (is_alias_hazard_stride(s)) {
            s += alias_pad_bytes;
            s = ((s + a - 1) / a) * a;
            if (is_alias_hazard_stride(s)) s += 128;
        }
        return s;
    }

    // Deterministic FNV-1a 64-bit hardware fingerprint for automatic cache invalidation.
    uint64_t fingerprint() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) {
                h ^= b[i];
                h *= 1099511628211ULL;
            }
        };
        auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
        mix_bytes(arch.data(), arch.size());
        mix_u64(cu_count);
        mix_u64(wgp_count);
        mix_u64(sa_count);
        mix_u64(wave_size);
        mix_u64(l0v_bytes_per_cu);
        mix_u64(lds_bytes_per_cu);
        mix_u64(gl1_bytes_per_sa);
        mix_u64(gl2_bytes);
        mix_u64(mall_bytes);
        mix_u64(mall_budget_bytes);
        mix_u64(alias_period_bytes);
        mix_u64(alias_pad_bytes);
        mix_u64(aux_normal);
        mix_u64(aux_mall);
        mix_u64(aux_stream);
        return h;
    }

    std::string fingerprint_hex() const {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fingerprint()));
        return std::string(buf);
    }

    std::string to_json() const {
        char buf[1024];
        std::snprintf(
            buf, sizeof(buf),
            "{\n"
            "  \"arch\": \"%s\",\n"
            "  \"fingerprint\": \"%s\",\n"
            "  \"cu_count\": %u,\n"
            "  \"l0v_bytes_per_cu\": %llu,\n"
            "  \"lds_bytes_per_cu\": %llu,\n"
            "  \"gl2_bytes\": %llu,\n"
            "  \"mall_bytes\": %llu,\n"
            "  \"mall_budget_bytes\": %llu,\n"
            "  \"alias_period_bytes\": %u,\n"
            "  \"alias_pad_bytes\": %u,\n"
            "  \"aux_normal\": %u,\n"
            "  \"aux_mall\": %u,\n"
            "  \"aux_stream\": %u,\n"
            "  \"l0v_read_gbs\": %.1f,\n"
            "  \"lds_read_gbs\": %.1f,\n"
            "  \"mall_read_aux2_gbs\": %.1f,\n"
            "  \"dram_read_gbs\": %.1f\n"
            "}\n",
            arch.c_str(),
            fingerprint_hex().c_str(),
            cu_count,
            static_cast<unsigned long long>(l0v_bytes_per_cu),
            static_cast<unsigned long long>(lds_bytes_per_cu),
            static_cast<unsigned long long>(gl2_bytes),
            static_cast<unsigned long long>(mall_bytes),
            static_cast<unsigned long long>(mall_budget_bytes),
            alias_period_bytes,
            alias_pad_bytes,
            aux_normal,
            aux_mall,
            aux_stream,
            l0v_read_gbs,
            lds_read_gbs,
            mall_read_aux2_gbs,
            dram_read_gbs);
        return std::string(buf);
    }
};

} // namespace kfd_v2
