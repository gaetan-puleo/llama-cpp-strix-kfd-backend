#pragma once

#include "kfd_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace kfd_backend {

// Generic runtime GPU hardware-timestamp autotuner (Loom-style persistent cache).
//
// Env controls:
//   (unset)                     : read-only load of ~/.cache/ggml-kfd/autotune.json (<1 ms, 0% inference overhead)
//   GGML_KFD_AUTOTUNE=1         : live GPU hardware-timestamp probing on cache misses + atomic JSON save
//   GGML_KFD_AUTOTUNE=0         : bypass cache & probing (built-in defaults)
//   GGML_KFD_DETERMINISTIC=1    : bypass cache & probing (built-in defaults)
//   GGML_KFD_AUTOTUNE_CACHE=... : override persistent JSON cache path

enum KfdTuneOp : uint32_t {
    TUNE_GEMM_PATH = 1u, // M=5..16 dense MUL_MAT: 0=default, 1=alternate (m4 vs wmma_64)
    TUNE_MOE_PATH  = 2u, // M=5..16 MoE: 0=default, 1=alternate (m4 dedup vs wmma_64)
    TUNE_GDN_PATH  = 3u, // nt>=128 GDN S=128: 0=wmma_c64 (default), 1=fast
    TUNE_FA_PATH   = 4u, // M=2..16 FA: 0=default (rows_group>=48 wmma else dec_wmma), 1=alternate
};

struct KfdTuneKey {
    uint32_t op    = 0u;
    uint32_t dtype = 0u;
    uint32_t m     = 0u;
    uint32_t n     = 0u;
    uint32_t k     = 0u;

    bool operator==(const KfdTuneKey& o) const noexcept {
        return op == o.op && dtype == o.dtype && m == o.m && n == o.n && k == o.k;
    }
};

struct KfdTuneKeyHash {
    size_t operator()(const KfdTuneKey& x) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint32_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix(x.op); mix(x.dtype); mix(x.m); mix(x.n); mix(x.k);
        return static_cast<size_t>(h);
    }
};

enum class KfdAutotuneMode : uint8_t {
    Disabled = 0, // GGML_KFD_AUTOTUNE=0 or GGML_KFD_DETERMINISTIC=1
    ReadOnly = 1, // default: load persistent JSON once, 0 probing, 0% overhead
    Probe    = 2, // GGML_KFD_AUTOTUNE=1: probe misses with GPU hw timestamps + save JSON
};

inline KfdAutotuneMode kfd_autotune_mode() {
    static const KfdAutotuneMode mode = []() {
        if (std::getenv("GGML_KFD_DETERMINISTIC") != nullptr) return KfdAutotuneMode::Disabled;
        const char* env = std::getenv("GGML_KFD_AUTOTUNE");
        if (!env || !env[0]) return KfdAutotuneMode::ReadOnly;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return KfdAutotuneMode::Disabled;
        }
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
            return KfdAutotuneMode::Probe;
        }
        return KfdAutotuneMode::ReadOnly;
    }();
    return mode;
}

inline bool kfd_autotune_probing() {
    return kfd_autotune_mode() == KfdAutotuneMode::Probe;
}

class KfdAutotuneCache {
public:
    static constexpr const char* kGfxArch = "gfx1151";
    static constexpr uint32_t    kCuCount = 40u;

    static KfdAutotuneCache& instance() {
        static KfdAutotuneCache inst;
        return inst;
    }

    // Fast lookup: returns true and sets out_knob on cache hit.
    bool lookup(const KfdTuneKey& key, int& out_knob) {
        if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return false;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it == map_.end()) return false;
        out_knob = it->second;
        return true;
    }

    // Store winning knob and persist atomically to JSON cache.
    void store(const KfdTuneKey& key, int knob) {
        if (kfd_autotune_mode() != KfdAutotuneMode::Probe) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        map_[key] = knob;
        save_locked();
    }

    size_t size() {
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        return map_.size();
    }

private:
    KfdAutotuneCache() = default;

    static std::string resolve_cache_path() {
        if (const char* p = std::getenv("GGML_KFD_AUTOTUNE_CACHE"); p && p[0]) {
            return std::string(p);
        }
        const char* home = std::getenv("HOME");
        if (!home || !home[0]) return "/tmp/ggml-kfd-autotune.json";
        return std::string(home) + "/.cache/ggml-kfd/autotune.json";
    }

    static void mkdir_p_parent(const std::string& filepath) {
        const size_t slash = filepath.rfind('/');
        if (slash == std::string::npos || slash == 0) return;
        std::string dir = filepath.substr(0, slash);
        for (size_t i = 1; i <= dir.size(); ++i) {
            if (i == dir.size() || dir[i] == '/') {
                std::string sub = dir.substr(0, i);
                ::mkdir(sub.c_str(), 0755);
            }
        }
    }

    void ensure_loaded() {
        std::call_once(load_once_, [this]() {
            path_ = resolve_cache_path();
            if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return;
            std::ifstream ifs(path_);
            if (!ifs.is_open()) return;
            std::ostringstream ss;
            ss << ifs.rdbuf();
            const std::string content = ss.str();
            // Validate gfx_arch and cu_count match before loading entries
            if (content.find(std::string("\"gfx_arch\": \"") + kGfxArch + "\"") == std::string::npos &&
                content.find(std::string("\"gfx_arch\":\"") + kGfxArch + "\"") == std::string::npos) {
                return;
            }
            const std::string cu_s1 = "\"cu_count\": " + std::to_string(kCuCount);
            const std::string cu_s2 = "\"cu_count\":" + std::to_string(kCuCount);
            if (content.find(cu_s1) == std::string::npos && content.find(cu_s2) == std::string::npos) {
                return;
            }
            const size_t ent_pos = content.find("\"entries\"");
            if (ent_pos == std::string::npos) return;
            const size_t brace_lo = content.find('{', ent_pos);
            if (brace_lo == std::string::npos) return;
            const size_t brace_hi = content.find('}', brace_lo);
            if (brace_hi == std::string::npos) return;
            size_t pos = brace_lo + 1u;
            while (pos < brace_hi) {
                const size_t q0 = content.find('"', pos);
                if (q0 == std::string::npos || q0 >= brace_hi) break;
                const size_t q1 = content.find('"', q0 + 1u);
                if (q1 == std::string::npos || q1 >= brace_hi) break;
                const size_t colon = content.find(':', q1 + 1u);
                if (colon == std::string::npos || colon >= brace_hi) break;
                const std::string kstr = content.substr(q0 + 1u, q1 - q0 - 1u);
                unsigned int op = 0, dt = 0, m = 0, n = 0, k = 0;
                if (std::sscanf(kstr.c_str(), "%u:%u:%u:%u:%u", &op, &dt, &m, &n, &k) == 5) {
                    const char* vptr = content.c_str() + colon + 1u;
                    char* vend = nullptr;
                    const long val = std::strtol(vptr, &vend, 10);
                    if (vend && vend != vptr) {
                        map_[{op, dt, m, n, k}] = static_cast<int>(val);
                        pos = static_cast<size_t>(vend - content.c_str());
                        continue;
                    }
                }
                pos = colon + 1u;
            }
        });
    }

    void save_locked() {
        if (path_.empty()) return;
        mkdir_p_parent(path_);
        const std::string tmp = path_ + ".tmp." + std::to_string(static_cast<long>(::getpid()));
        FILE* f = std::fopen(tmp.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "{\n  \"schema\": 1,\n  \"gfx_arch\": \"%s\",\n  \"cu_count\": %u,\n  \"entries\": {\n",
                     kGfxArch, kCuCount);
        size_t idx = 0;
        const size_t total = map_.size();
        for (const auto& kv : map_) {
            const KfdTuneKey& k = kv.first;
            std::fprintf(f, "    \"%u:%u:%u:%u:%u\": %d%s\n",
                         k.op, k.dtype, k.m, k.n, k.k, kv.second,
                         (++idx < total) ? "," : "");
        }
        std::fprintf(f, "  }\n}\n");
        const bool write_err = (std::ferror(f) != 0);
        const bool close_err = (std::fclose(f) != 0);
        if (write_err || close_err || ::rename(tmp.c_str(), path_.c_str()) != 0) {
            std::remove(tmp.c_str());
        }
    }

    std::once_flag load_once_;
    std::mutex mu_;
    std::string path_;
    std::unordered_map<KfdTuneKey, int, KfdTuneKeyHash> map_;
};

// Probes 2 idempotent candidate dispatch lambdas (fn0 = default knob 0, fn1 = alt knob 1)
// using KFD GPU hardware timestamps (1 warmup + median of 3 timed runs, 2% hysteresis favoring default 0).
// Returns the winning knob (0 or 1), or -1 on GPU launch failure.
// Note: if the winning candidate is fn0, runs fn0 one final time so dst holds the winning output if fn1 ran last.
template <typename Fn0, typename Fn1>
inline int kfd_autotune_probe_binary(KfdRuntime& rt, KfdAllocation& ts_alloc,
                                     const KfdTuneKey& key,
                                     Fn0&& fn0, Fn1&& fn1,
                                     bool leave_valid_output = true) {
    if (!ts_alloc.va) {
        ts_alloc = rt.alloc(64u, /*uncached=*/true);
        if (!ts_alloc.va) {
            if (leave_valid_output && !fn0()) return -1;
            return 0;
        }
    }
    volatile uint64_t* ts_ptr = static_cast<volatile uint64_t*>(rt.address(ts_alloc));
    if (!ts_ptr) {
        if (leave_valid_output && !fn0()) return -1;
        return 0;
    }
    const uint64_t va0 = ts_alloc.va;
    const uint64_t va1 = ts_alloc.va + 8u;

    auto bench_one = [&](auto&& fn, uint64_t& med_ticks) -> bool {
        // 1 warmup
        if (!rt.barrier() || !fn() || !rt.finish()) return false;
        uint64_t samples[3] = {0, 0, 0};
        for (int r = 0; r < 3; ++r) {
            ts_ptr[0] = 0ULL;
            ts_ptr[1] = 0ULL;
            if (!rt.barrier()) return false;
            rt.record_timestamp(va0);
            if (!fn()) return false;
            if (!rt.barrier()) return false;
            rt.record_timestamp(va1);
            if (!rt.finish()) return false;
            const uint64_t t0 = ts_ptr[0];
            const uint64_t t1 = ts_ptr[1];
            samples[r] = (t0 != 0ULL && t1 > t0) ? (t1 - t0) : UINT64_MAX;
        }
        std::sort(samples, samples + 3);
        med_ticks = samples[1];
        return true;
    };

    uint64_t med0 = UINT64_MAX, med1 = UINT64_MAX;
    if (!bench_one(fn0, med0)) return -1;
    if (!bench_one(fn1, med1)) {
        // Candidate 1 unsupported/failed -> lock in default 0
        if (leave_valid_output && !fn0()) return -1;
        KfdAutotuneCache::instance().store(key, 0);
        return 0;
    }
    // 2% hysteresis favoring default knob 0 (require valid positive timestamps on both)
    const int winner = (med0 < UINT64_MAX && med1 < UINT64_MAX &&
                        med1 < med0 && (med1 * 100ULL) < (med0 * 98ULL)) ? 1 : 0;
    KfdAutotuneCache::instance().store(key, winner);
    if (leave_valid_output && winner == 0) {
        if (!fn0()) return -1;
    }
    return winner;
}

} // namespace kfd_backend
