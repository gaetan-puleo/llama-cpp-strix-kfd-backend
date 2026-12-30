#pragma once

#include "kfd_config.h"
#include "kfd_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kfd_backend {

// Generic runtime GPU hardware-timestamp autotuner (Loom-style persistent cache).
//
// Env controls:
//   (unset)                     : whole-graph coordinate-descent autotuner (PM4 replay ON) + atomic JSON save;
//                                 cached done_sigs skip discovery/trials immediately (<1 ms, 0% inference overhead)
//   GGML_KFD_AUTOTUNE=whole|1   : (or =on/=true) explicit whole-graph autotuner (also logs DONE n_sites=0 helpers)
//   GGML_KFD_AUTOTUNE=readonly  : (or =cache) read-only load of persistent JSON cache, 0 tuning/probing
//   GGML_KFD_AUTOTUNE_APPROX=1  : allow TUNE_LMHEAD_RABITQ inside whole-graph autotuning
//   GGML_KFD_AUTOTUNE=0         : (or =off/=false) bypass cache & tuning (built-in defaults)
//   GGML_KFD_DETERMINISTIC=1    : bypass cache & tuning (built-in defaults)
//   GGML_KFD_AUTOTUNE_CACHE=... : override persistent JSON cache path

enum KfdTuneOp : uint32_t {
    TUNE_GEMM_PATH = 1u, // M=5..16 dense MUL_MAT: 0=default, 1=alternate (m4 vs wmma_64)
    TUNE_MOE_PATH  = 2u, // M=5..16 MoE: 0=default, 1=alternate (m4 dedup vs wmma_64)
    TUNE_GDN_PATH  = 3u, // nt>=128 GDN S=128: 0=wmma_c64 (default), 1=fast
    TUNE_FA_PATH   = 4u, // M=2..16 FA: 0=default (rows_group>=48 wmma else dec_wmma), 1=alternate
    TUNE_WMMA_TILE = 5u, // m>=256 dense MUL_MAT: 0=128x256, 1=64x64 (per type,m,n,k)
    TUNE_HC_NT        = 6u,  // DSV4 HC prefill op: 0=cached, 1=stream_dlc (per op,n_embd,hc,nt)
    TUNE_MOE_BN       = 7u,  // MoE prefill WMMA tile_bn: 0=BN=64, 1=BN=128 (per nt,n_experts,ns)
    TUNE_WMMA_DBA64   = 8u,  // 128x256 quant WMMA: 0=BK32, 1=dbA64 (per type,m,n,k)
    TUNE_HC_PRE_TT    = 9u,  // HC-pre Q8_0 WMMA: 0=tt1 (32 tok/WG), 1=tt2 (64 tok/WG) (per type,nt,n_embd,hc)
    TUNE_HC_POST_KERN = 10u, // HC-post mode 3/6: 0=k_hc_post_op, 1=k_hc_post_sig_rms_pack (per mode,nt,n_embd,hc)
    TUNE_WMMA_PACK_A  = 11u, // 128x256 quant WMMA: 0=direct, 1=pack_a_fp16 (per type,m,n,k)
    TUNE_V2_WMMA_CFG  = 12u, // kfd-v2 dynamic dbA64: 0..7 = grp{8,12,16,20} x koff{none,m7} (per fmt,m,n,k)
    TUNE_V2_HC_PRE_TT     = 13u, // kfd-v2 dynamic HC-pre: 0=tt1, 1=tt2 (per fmt,nt,n_embd,hc)
    TUNE_V2_HC_POST       = 14u, // kfd-v2 dynamic HC-post: 0..8 = slc x nt_pad (per mode,nt,n_embd,hc)
    TUNE_V2_MOE_GLU_DB64  = 15u, // kfd-v2 MoE GLU db64: 0..3 = koff x sb, 4=static bk32
    TUNE_V2_MOE_DOWN_DB64 = 16u, // kfd-v2 MoE DOWN db64: 0..3 = koff x sb, 4=static bk32
    TUNE_DBA64_FP16_MALL  = 17u, // dbA64_fp16: 0=normal, 1=mallb (A=slc dlc, B=slc MALL_PIN)
    TUNE_MV_BF16_C11      = 18u, // M=1..8 BF16 GEMV/MM: 0=zip3c/fp16, 1=c11 (per type,m,n,k)
    TUNE_LMHEAD_RABITQ    = 19u, // M=1 lm_head Q8_0/Q6_K: 0=dense, 1 or 8/12/16/24=RaBitQ psteps (per type,1,n,k)
    TUNE_PACK_B_PAD       = 20u, // k_pack_b_pad: 0=default (>24MiB), 1=force DLC+NT, 2=cached, 3=DLC src+cached dst
    TUNE_MOE_GRP_N        = 21u, // persistent grp4 n_grps: 0=20, 1=10, 2=16, 3=24, 4=32
    TUNE_Q8_DC            = 22u, // Q8_0 regw_q8_dc: 0=dc, 1=AoS skip repack, 2=128x256_q8_0, 3=dbA64_q8_0
    TUNE_MOE_UP_REGW      = 23u, // MoE up Q4_K (out_sorted_f16, no probs): 0=down_wsum_q4_k, 1=down_regw_q4_k
};

inline const char* kfd_tune_op_name(uint32_t op) noexcept {
    switch (op) {
        case TUNE_GEMM_PATH:        return "GEMM_PATH";
        case TUNE_MOE_PATH:         return "MOE_PATH";
        case TUNE_GDN_PATH:         return "GDN_PATH";
        case TUNE_FA_PATH:          return "FA_PATH";
        case TUNE_WMMA_TILE:        return "WMMA_TILE";
        case TUNE_HC_NT:            return "HC_NT";
        case TUNE_MOE_BN:           return "MOE_BN";
        case TUNE_WMMA_DBA64:       return "WMMA_DBA64";
        case TUNE_HC_PRE_TT:        return "HC_PRE_TT";
        case TUNE_HC_POST_KERN:     return "HC_POST_KERN";
        case TUNE_WMMA_PACK_A:      return "WMMA_PACK_A";
        case TUNE_V2_WMMA_CFG:      return "V2_WMMA_CFG";
        case TUNE_V2_HC_PRE_TT:     return "V2_HC_PRE_TT";
        case TUNE_V2_HC_POST:       return "V2_HC_POST";
        case TUNE_V2_MOE_GLU_DB64:  return "V2_MOE_GLU_DB64";
        case TUNE_V2_MOE_DOWN_DB64: return "V2_MOE_DOWN_DB64";
        case TUNE_DBA64_FP16_MALL:  return "DBA64_FP16_MALL";
        case TUNE_MV_BF16_C11:      return "MV_BF16_C11";
        case TUNE_LMHEAD_RABITQ:    return "LMHEAD_RABITQ";
        case TUNE_PACK_B_PAD:       return "PACK_B_PAD";
        case TUNE_MOE_GRP_N:        return "MOE_GRP_N";
        case TUNE_Q8_DC:            return "Q8_DC";
        case TUNE_MOE_UP_REGW:      return "MOE_UP_REGW";
        default:                    return "UNKNOWN";
    }
}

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

inline uint32_t kfd_tune_m_bucket(uint32_t m) noexcept {
    if (m <= 1u)    return 1u;
    if (m <= 4u)    return 4u;
    if (m <= 8u)    return 8u;
    if (m <= 16u)   return 16u;
    if (m <= 31u)   return 24u;
    if (m <= 127u)  return 64u;
    if (m <= 511u)  return 256u;
    if (m <= 1023u) return 512u;
    if (m <= 2048u) return 2048u;
    if (m <= 4096u) return 4096u;
    return 8192u;
}

enum class KfdAutotuneMode : uint8_t {
    Disabled = 0, // GGML_KFD_AUTOTUNE=0 or GGML_KFD_DETERMINISTIC=1
    ReadOnly = 1, // GGML_KFD_AUTOTUNE=readonly|cache: load persistent JSON once, 0 tuning/probing
    Probe    = 2, // retained for kfd_v2_bridge.cpp ABI compatibility (never selected by env)
    Whole    = 3, // default (unset) or GGML_KFD_AUTOTUNE=whole|1|on|true (PM4 replay ON)
};

struct KfdAutotuneEnvCfg {
    KfdAutotuneMode mode = KfdAutotuneMode::Whole;
    bool explicit_whole  = false;
};

inline const KfdAutotuneEnvCfg& kfd_autotune_env_cfg() {
    static const KfdAutotuneEnvCfg cfg = []() -> KfdAutotuneEnvCfg {
        if (kfd_config().deterministic) return {KfdAutotuneMode::Disabled, false};
        const char* env = std::getenv("GGML_KFD_AUTOTUNE");
        if (!env || !env[0]) return {KfdAutotuneMode::Whole, false};
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return {KfdAutotuneMode::Disabled, false};
        }
        if (std::strcmp(env, "readonly") == 0 || std::strcmp(env, "cache") == 0) {
            return {KfdAutotuneMode::ReadOnly, false};
        }
        if (std::strcmp(env, "whole") == 0 || std::strcmp(env, "1") == 0 ||
            std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) {
            return {KfdAutotuneMode::Whole, true};
        }
        return {KfdAutotuneMode::ReadOnly, false};
    }();
    return cfg;
}

inline KfdAutotuneMode kfd_autotune_mode() {
    return kfd_autotune_env_cfg().mode;
}

inline bool kfd_autotune_explicit_whole() {
    return kfd_autotune_env_cfg().explicit_whole;
}

inline bool kfd_autotune_probing() {
    return false;
}

inline bool kfd_autotune_whole() {
    return kfd_autotune_mode() == KfdAutotuneMode::Whole;
}

inline bool kfd_autotune_approx_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("GGML_KFD_AUTOTUNE_APPROX");
        return e && e[0] && std::strcmp(e, "0") != 0;
    }();
    return en;
}

inline std::atomic<uint64_t>& kfd_whole_autotune_gen_ref() {
    static std::atomic<uint64_t> gen{0u};
    return gen;
}

inline uint64_t kfd_whole_autotune_gen() noexcept {
    return kfd_whole_autotune_gen_ref().load(std::memory_order_acquire);
}

inline const std::string& kfd_so_build_id() {
    static const std::string bid = []() -> std::string {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&kfd_autotune_mode), &info) || !info.dli_fname || !info.dli_fname[0]) {
            return "unknown";
        }
        FILE* f = std::fopen(info.dli_fname, "rb");
        if (!f) return "unknown";
        struct stat st{};
        const bool have_st = (::fstat(::fileno(f), &st) == 0);
        // Try ELF64 .note.gnu.build-id (NT_GNU_BUILD_ID = 3, name "GNU")
        Elf64_Ehdr eh{};
        if (std::fread(&eh, 1, sizeof(eh), f) == sizeof(eh) &&
            std::memcmp(eh.e_ident, ELFMAG, SELFMAG) == 0 && eh.e_ident[EI_CLASS] == ELFCLASS64 &&
            eh.e_shoff != 0u && eh.e_shnum > 0u && eh.e_shentsize == sizeof(Elf64_Shdr)) {
            std::vector<Elf64_Shdr> sh(eh.e_shnum);
            if (std::fseek(f, static_cast<long>(eh.e_shoff), SEEK_SET) == 0 &&
                std::fread(sh.data(), sizeof(Elf64_Shdr), eh.e_shnum, f) == eh.e_shnum) {
                for (uint16_t si = 0; si < eh.e_shnum; ++si) {
                    if (sh[si].sh_type != SHT_NOTE || sh[si].sh_size < 16u || sh[si].sh_size > 4096u) continue;
                    std::vector<uint8_t> buf(sh[si].sh_size);
                    if (std::fseek(f, static_cast<long>(sh[si].sh_offset), SEEK_SET) != 0 ||
                        std::fread(buf.data(), 1, buf.size(), f) != buf.size()) continue;
                    size_t off = 0u;
                    while (off + 12u <= buf.size()) {
                        uint32_t namesz = 0, descsz = 0, type = 0;
                        std::memcpy(&namesz, buf.data() + off, 4);
                        std::memcpy(&descsz, buf.data() + off + 4, 4);
                        std::memcpy(&type, buf.data() + off + 8, 4);
                        const size_t n_al = (static_cast<size_t>(namesz) + 3u) & ~size_t(3u);
                        const size_t d_al = (static_cast<size_t>(descsz) + 3u) & ~size_t(3u);
                        if (off + 12u + n_al + d_al > buf.size()) break;
                        if (type == 3u && namesz == 4u && descsz > 0u &&
                            std::memcmp(buf.data() + off + 12u, "GNU\0", 4) == 0) {
                            std::string hex;
                            hex.reserve(descsz * 2u);
                            static constexpr char kHex[] = "0123456789abcdef";
                            for (uint32_t j = 0; j < descsz; ++j) {
                                const uint8_t b = buf[off + 12u + n_al + j];
                                hex.push_back(kHex[b >> 4]);
                                hex.push_back(kHex[b & 15u]);
                            }
                            std::fclose(f);
                            return hex;
                        }
                        off += 12u + n_al + d_al;
                    }
                }
            }
        }
        // Fallback: FNV-1a 64-bit of size + mtime + first/last 64 KiB
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&](const uint8_t* p, size_t n) {
            for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        };
        if (have_st) {
            const uint64_t sz = static_cast<uint64_t>(st.st_size);
            const uint64_t mt = static_cast<uint64_t>(st.st_mtime);
            mix_bytes(reinterpret_cast<const uint8_t*>(&sz), sizeof(sz));
            mix_bytes(reinterpret_cast<const uint8_t*>(&mt), sizeof(mt));
        }
        std::vector<uint8_t> chunk(65536u);
        if (std::fseek(f, 0, SEEK_SET) == 0) {
            const size_t nr = std::fread(chunk.data(), 1, chunk.size(), f);
            mix_bytes(chunk.data(), nr);
        }
        if (have_st && st.st_size > 65536) {
            if (std::fseek(f, st.st_size - 65536, SEEK_SET) == 0) {
                const size_t nr = std::fread(chunk.data(), 1, chunk.size(), f);
                mix_bytes(chunk.data(), nr);
            }
        }
        std::fclose(f);
        char hbuf[24];
        std::snprintf(hbuf, sizeof(hbuf), "fnv%016llx", static_cast<unsigned long long>(h));
        return std::string(hbuf);
    }();
    return bid;
}

class KfdAutotuneCache {
public:
    static constexpr const char* kGfxArch = "gfx1151";
    static constexpr uint32_t    kCuCount = 40u;
    static constexpr uint32_t    kSchema  = 2u;

    static KfdAutotuneCache& instance() {
        static KfdAutotuneCache inst;
        return inst;
    }

    // Fast lookup: exact key first, then bucketized m-bucket fallback when m >= 32.
    bool lookup(const KfdTuneKey& key, int& out_knob) {
        if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return false;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end() && key.m >= 32u) {
            const uint32_t bm = kfd_tune_m_bucket(key.m);
            if (bm != key.m) {
                it = map_.find(KfdTuneKey{key.op, key.dtype, bm, key.n, key.k});
            }
        }
        if (it == map_.end()) return false;
        out_knob = it->second;
        return true;
    }

    // Exact lookup only (no m-bucket fallback), used by RESUME so prior bucketized wins
    // are never misattributed to exact trial keys.
    bool lookup_exact(const KfdTuneKey& key, int& out_knob) {
        if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return false;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = map_.find(key);
        if (it == map_.end()) return false;
        out_knob = it->second;
        return true;
    }

    // Store winning knob and persist atomically to JSON cache (Probe mode).
    void store(const KfdTuneKey& key, int knob) {
        if (kfd_autotune_mode() != KfdAutotuneMode::Probe) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        map_[key] = knob;
        dirty_keys_.insert(key);
        save_locked();
    }

    // Store winning knob (plus m-bucket alias when m >= 32) and persist atomically (Whole mode).
    void store_whole(const KfdTuneKey& key, int knob) {
        if (kfd_autotune_mode() != KfdAutotuneMode::Whole) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        map_[key] = knob;
        dirty_keys_.insert(key);
        if (key.m >= 32u) {
            const uint32_t bm = kfd_tune_m_bucket(key.m);
            if (bm != key.m) {
                const KfdTuneKey bkey{key.op, key.dtype, bm, key.n, key.k};
                map_[bkey] = knob;
                dirty_keys_.insert(bkey);
            }
        }
        save_locked();
    }

    bool get_progress(uint64_t sig_id, size_t& idx, double& base_ms, double& best_ms) {
        if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return false;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = progress_.find(sig_id);
        if (it == progress_.end()) return false;
        idx = it->second.idx;
        base_ms = it->second.base_ms;
        best_ms = it->second.best_ms;
        return true;
    }

    void set_progress(uint64_t sig_id, size_t idx, double base_ms, double best_ms) {
        if (kfd_autotune_mode() != KfdAutotuneMode::Whole) return;
        if (!std::isfinite(base_ms) || !std::isfinite(best_ms) || base_ms <= 0.0 || best_ms <= 0.0) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        progress_[sig_id] = ProgressEntry{idx, base_ms, best_ms};
        save_locked();
    }

    bool is_sig_done(uint64_t sig_id) {
        if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return false;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        return done_sigs_.count(sig_id) != 0u;
    }

    void mark_sig_done(uint64_t sig_id) {
        if (kfd_autotune_mode() != KfdAutotuneMode::Whole) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        const bool erased_prog = (progress_.erase(sig_id) > 0u);
        const bool inserted_done = done_sigs_.insert(sig_id).second;
        if (erased_prog || inserted_done) {
            save_locked();
        }
    }

    void flush_whole() {
        if (kfd_autotune_mode() != KfdAutotuneMode::Whole) return;
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        save_locked();
    }

    size_t size() {
        ensure_loaded();
        std::lock_guard<std::mutex> lk(mu_);
        return map_.size();
    }

private:
    struct ProgressEntry {
        size_t idx = 0u;
        double base_ms = 0.0;
        double best_ms = 0.0;
    };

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

    static bool parse_cache_file(const std::string& path,
                                 const std::string& so_id,
                                 std::unordered_map<KfdTuneKey, int, KfdTuneKeyHash>& out_map,
                                 std::unordered_set<uint64_t>& out_done,
                                 std::unordered_map<uint64_t, ProgressEntry>& out_prog) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string content = ss.str();
        // Validate schema, gfx_arch, cu_count, and so_id match before loading entries
        const std::string sch_s1 = "\"schema\": " + std::to_string(kSchema);
        const std::string sch_s2 = "\"schema\":" + std::to_string(kSchema);
        if (content.find(sch_s1) == std::string::npos && content.find(sch_s2) == std::string::npos) {
            return false;
        }
        if (content.find(std::string("\"gfx_arch\": \"") + kGfxArch + "\"") == std::string::npos &&
            content.find(std::string("\"gfx_arch\":\"") + kGfxArch + "\"") == std::string::npos) {
            return false;
        }
        const std::string cu_s1 = "\"cu_count\": " + std::to_string(kCuCount);
        const std::string cu_s2 = "\"cu_count\":" + std::to_string(kCuCount);
        if (content.find(cu_s1) == std::string::npos && content.find(cu_s2) == std::string::npos) {
            return false;
        }
        if (content.find(std::string("\"so_id\": \"") + so_id + "\"") == std::string::npos &&
            content.find(std::string("\"so_id\":\"") + so_id + "\"") == std::string::npos) {
            return false;
        }
        const size_t ent_pos = content.find("\"entries\"");
        if (ent_pos != std::string::npos) {
            const size_t brace_lo = content.find('{', ent_pos);
            const size_t brace_hi = (brace_lo != std::string::npos) ? content.find('}', brace_lo) : std::string::npos;
            if (brace_lo != std::string::npos && brace_hi != std::string::npos) {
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
                            out_map[{op, dt, m, n, k}] = static_cast<int>(val);
                            pos = static_cast<size_t>(vend - content.c_str());
                            continue;
                        }
                    }
                    pos = colon + 1u;
                }
            }
        }
        // Optional "done_sigs": ["%016llx", ...] (backwards-compatible with schema-2 files lacking it)
        const size_t ds_pos = content.find("\"done_sigs\"");
        if (ds_pos != std::string::npos) {
            const size_t arr_lo = content.find('[', ds_pos);
            const size_t arr_hi = (arr_lo != std::string::npos) ? content.find(']', arr_lo) : std::string::npos;
            if (arr_lo != std::string::npos && arr_hi != std::string::npos) {
                size_t pos = arr_lo + 1u;
                while (pos < arr_hi) {
                    const size_t q0 = content.find('"', pos);
                    if (q0 == std::string::npos || q0 >= arr_hi) break;
                    const size_t q1 = content.find('"', q0 + 1u);
                    if (q1 == std::string::npos || q1 >= arr_hi) break;
                    const std::string sstr = content.substr(q0 + 1u, q1 - q0 - 1u);
                    char* send = nullptr;
                    const unsigned long long sv = std::strtoull(sstr.c_str(), &send, 16);
                    if (send && send != sstr.c_str() && *send == '\0' && sv != 0ULL) {
                        out_done.insert(static_cast<uint64_t>(sv));
                    }
                    pos = q1 + 1u;
                }
            }
        }
        // Optional "progress": {"<sig>": [idx, base_ms, best_ms], ...}
        const size_t pr_pos = content.find("\"progress\"");
        if (pr_pos != std::string::npos) {
            const size_t pb_lo = content.find('{', pr_pos);
            const size_t pb_hi = (pb_lo != std::string::npos) ? content.find('}', pb_lo) : std::string::npos;
            if (pb_lo != std::string::npos && pb_hi != std::string::npos) {
                size_t pos = pb_lo + 1u;
                while (pos < pb_hi) {
                    const size_t q0 = content.find('"', pos);
                    if (q0 == std::string::npos || q0 >= pb_hi) break;
                    const size_t q1 = content.find('"', q0 + 1u);
                    if (q1 == std::string::npos || q1 >= pb_hi) break;
                    const size_t ab_lo = content.find('[', q1 + 1u);
                    if (ab_lo == std::string::npos || ab_lo >= pb_hi) break;
                    const size_t ab_hi = content.find(']', ab_lo + 1u);
                    if (ab_hi == std::string::npos || ab_hi > pb_hi) break;
                    const std::string sstr = content.substr(q0 + 1u, q1 - q0 - 1u);
                    char* send = nullptr;
                    const unsigned long long sv = std::strtoull(sstr.c_str(), &send, 16);
                    if (send && send != sstr.c_str() && *send == '\0' && sv != 0ULL) {
                        const std::string astr = content.substr(ab_lo + 1u, ab_hi - ab_lo - 1u);
                        unsigned long long pidx = 0ULL;
                        double pbase = 0.0, pbest = 0.0;
                        if (std::sscanf(astr.c_str(), " %llu , %lf , %lf", &pidx, &pbase, &pbest) == 3 &&
                            std::isfinite(pbase) && std::isfinite(pbest) && pbase > 0.0 && pbest > 0.0) {
                            out_prog[static_cast<uint64_t>(sv)] = ProgressEntry{static_cast<size_t>(pidx), pbase, pbest};
                        }
                    }
                    pos = ab_hi + 1u;
                }
            }
        }
        return true;
    }

    void ensure_loaded() {
        std::call_once(load_once_, [this]() {
            path_ = resolve_cache_path();
            if (kfd_autotune_mode() == KfdAutotuneMode::Disabled) return;
            (void)parse_cache_file(path_, kfd_so_build_id(), map_, done_sigs_, progress_);
        });
    }

    void save_locked() {
        if (path_.empty()) return;
        mkdir_p_parent(path_);
        const std::string& so_id = kfd_so_build_id();
        const std::string lock_path = path_ + ".lock";
        int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (lock_fd >= 0) {
            int frc = 0;
            do {
                frc = ::flock(lock_fd, LOCK_EX);
            } while (frc < 0 && errno == EINTR);
            if (frc < 0) {
                ::close(lock_fd);
                return;
            }
        }
        // Re-read and merge on-disk state so concurrent processes do not drop each other's wins/sigs.
        std::unordered_map<KfdTuneKey, int, KfdTuneKeyHash> disk_map;
        std::unordered_set<uint64_t> disk_done;
        std::unordered_map<uint64_t, ProgressEntry> disk_prog;
        if (parse_cache_file(path_, so_id, disk_map, disk_done, disk_prog)) {
            for (const auto& kv : disk_map) {
                if (dirty_keys_.count(kv.first) == 0u) {
                    map_[kv.first] = kv.second;
                }
            }
            for (uint64_t sig : disk_done) done_sigs_.insert(sig);
            for (const auto& kv : disk_prog) {
                if (done_sigs_.count(kv.first) != 0u) continue;
                auto it = progress_.find(kv.first);
                if (it == progress_.end() || kv.second.idx > it->second.idx) {
                    progress_[kv.first] = kv.second;
                }
            }
            for (uint64_t sig : done_sigs_) progress_.erase(sig);
        }
        std::string tmp_tmpl = path_ + ".tmp.XXXXXX";
        std::vector<char> tmp_buf(tmp_tmpl.begin(), tmp_tmpl.end());
        tmp_buf.push_back('\0');
        int tmp_fd = ::mkstemp(tmp_buf.data());
        if (tmp_fd < 0) {
            if (lock_fd >= 0) { (void)::flock(lock_fd, LOCK_UN); ::close(lock_fd); }
            return;
        }
        FILE* f = ::fdopen(tmp_fd, "w");
        if (!f) {
            ::close(tmp_fd);
            std::remove(tmp_buf.data());
            if (lock_fd >= 0) { (void)::flock(lock_fd, LOCK_UN); ::close(lock_fd); }
            return;
        }
        std::fprintf(f, "{\n  \"schema\": %u,\n  \"gfx_arch\": \"%s\",\n  \"cu_count\": %u,\n  \"so_id\": \"%s\",\n  \"entries\": {\n",
                     kSchema, kGfxArch, kCuCount, so_id.c_str());
        size_t idx = 0;
        const size_t total = map_.size();
        for (const auto& kv : map_) {
            const KfdTuneKey& k = kv.first;
            std::fprintf(f, "    \"%u:%u:%u:%u:%u\": %d%s\n",
                         k.op, k.dtype, k.m, k.n, k.k, kv.second,
                         (++idx < total) ? "," : "");
        }
        std::fprintf(f, "  },\n  \"done_sigs\": [\n");
        std::vector<uint64_t> sorted_sigs(done_sigs_.begin(), done_sigs_.end());
        std::sort(sorted_sigs.begin(), sorted_sigs.end());
        for (size_t i = 0; i < sorted_sigs.size(); ++i) {
            std::fprintf(f, "    \"%016llx\"%s\n",
                         static_cast<unsigned long long>(sorted_sigs[i]),
                         (i + 1u < sorted_sigs.size()) ? "," : "");
        }
        std::fprintf(f, "  ],\n  \"progress\": {\n");
        std::vector<uint64_t> sorted_prog;
        sorted_prog.reserve(progress_.size());
        for (const auto& kv : progress_) sorted_prog.push_back(kv.first);
        std::sort(sorted_prog.begin(), sorted_prog.end());
        for (size_t i = 0; i < sorted_prog.size(); ++i) {
            const uint64_t sig = sorted_prog[i];
            const ProgressEntry& pe = progress_.at(sig);
            std::fprintf(f, "    \"%016llx\": [%zu, %.6f, %.6f]%s\n",
                         static_cast<unsigned long long>(sig),
                         pe.idx, pe.base_ms, pe.best_ms,
                         (i + 1u < sorted_prog.size()) ? "," : "");
        }
        std::fprintf(f, "  }\n}\n");
        const bool write_err = (std::ferror(f) != 0);
        const bool close_err = (std::fclose(f) != 0);
        if (write_err || close_err || ::rename(tmp_buf.data(), path_.c_str()) != 0) {
            std::remove(tmp_buf.data());
        }
        if (lock_fd >= 0) {
            (void)::flock(lock_fd, LOCK_UN);
            ::close(lock_fd);
        }
    }

    std::once_flag load_once_;
    std::mutex mu_;
    std::string path_;
    std::unordered_map<KfdTuneKey, int, KfdTuneKeyHash> map_;
    std::unordered_set<KfdTuneKey, KfdTuneKeyHash> dirty_keys_;
    std::unordered_set<uint64_t> done_sigs_;
    std::unordered_map<uint64_t, ProgressEntry> progress_;
};

// Evicts the 32 MiB MALL via a 64 MiB streaming GPU write before cold-cache micro-probing.
// Allocates scratch lazily only when probing is active.
// Set GGML_KFD_AUTOTUNE_COLD_FLUSH=0 to disable for diagnostic comparisons.
inline bool kfd_autotune_cold_flush(KfdRuntime& rt, KfdAllocation* flush_buf) {
    if (!flush_buf) return true;
    static const bool enabled = []() {
        const char* env = std::getenv("GGML_KFD_AUTOTUNE_COLD_FLUSH");
        return !(env && std::strcmp(env, "0") == 0);
    }();
    if (!enabled) return true;
    static constexpr size_t kFlushBytes = 64u * 1024u * 1024u; // 2x Strix Halo 32 MiB MALL
    static constexpr uint32_t kFlushF4  = static_cast<uint32_t>(kFlushBytes / 16u);
    if (!flush_buf->va) {
        *flush_buf = rt.alloc(kFlushBytes, /*uncached=*/false);
        if (!flush_buf->va) return true; // soft fallback if memory tight
    }
    struct FillArgs { uint64_t dst; float val; uint32_t n; uint32_t mode; } args{
        flush_buf->va, 0.0f, kFlushF4, 2u
    };
    const uint32_t gx = (kFlushF4 + 1023u) / 1024u;
    if (!rt.launch("k_fill_f32", gx, 1u, 1u, 256u, 1u, 1u, &args, sizeof(args))) return false;
    return rt.barrier();
}

// Probes 2 idempotent candidate dispatch lambdas (fn0 = default knob 0, fn1 = alt knob 1)
// using KFD GPU hardware timestamps (1 warmup + median of 3 timed runs, 2% hysteresis favoring default 0).
// Returns the winning knob (0 or 1), or -1 on GPU launch failure.
// Note: if the winning candidate is fn0, runs fn0 one final time so dst holds the winning output if fn1 ran last.
// If `flush_buf` is provided, performs a 64 MiB MALL-evicting cold flush before each timed sample.
template <typename Fn0, typename Fn1>
inline int kfd_autotune_probe_binary(KfdRuntime& rt, KfdAllocation& ts_alloc,
                                     const KfdTuneKey& key,
                                     Fn0&& fn0, Fn1&& fn1,
                                     bool leave_valid_output = true,
                                     KfdAllocation* flush_buf = nullptr) {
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
            if (flush_buf && !kfd_autotune_cold_flush(rt, flush_buf)) return false;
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
                        med1 < med0 - (med0 / 50ULL)) ? 1 : 0;
    KfdAutotuneCache::instance().store(key, winner);
    if (leave_valid_output && winner == 0) {
        if (!fn0()) return -1;
    }
    return winner;
}

// Probes N idempotent candidate indices [0..n_cands) via run_fn(idx) using KFD GPU
// hardware timestamps (1 warmup + median of 3 timed runs, 2% hysteresis favoring default 0).
// If `flush_buf` is provided, performs a 64 MiB MALL-evicting cold flush before each timed sample.
template <typename RunFn>
inline int kfd_autotune_probe_multi(KfdRuntime& rt, KfdAllocation& ts_alloc,
                                    const KfdTuneKey& key,
                                    int n_cands, int default_idx,
                                    RunFn&& run_fn,
                                    bool leave_valid_output = true,
                                    KfdAllocation* flush_buf = nullptr) {
    if (n_cands <= 0) return -1;
    if (default_idx < 0 || default_idx >= n_cands) default_idx = 0;
    if (!ts_alloc.va) {
        ts_alloc = rt.alloc(64u, /*uncached=*/true);
        if (!ts_alloc.va) {
            if (leave_valid_output && !run_fn(default_idx)) return -1;
            return default_idx;
        }
    }
    volatile uint64_t* ts_ptr = static_cast<volatile uint64_t*>(rt.address(ts_alloc));
    if (!ts_ptr) {
        if (leave_valid_output && !run_fn(default_idx)) return -1;
        return default_idx;
    }
    const uint64_t va0 = ts_alloc.va;
    const uint64_t va1 = ts_alloc.va + 8u;
    int best_idx = default_idx;
    uint64_t best_med = UINT64_MAX;
    uint64_t def_med = UINT64_MAX;
    int last_ran = -1;
    for (int ci = 0; ci < n_cands; ++ci) {
        if (!rt.barrier() || !run_fn(ci) || !rt.finish()) continue;
        last_ran = ci;
        uint64_t samples[3] = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
        bool ok = true;
        for (int r = 0; r < 3; ++r) {
            if (flush_buf && !kfd_autotune_cold_flush(rt, flush_buf)) { ok = false; break; }
            ts_ptr[0] = 0ULL;
            ts_ptr[1] = 0ULL;
            if (!rt.barrier()) { ok = false; break; }
            rt.record_timestamp(va0);
            if (!run_fn(ci)) { ok = false; break; }
            if (!rt.barrier()) { ok = false; break; }
            rt.record_timestamp(va1);
            if (!rt.finish()) { ok = false; break; }
            const uint64_t t0 = ts_ptr[0];
            const uint64_t t1 = ts_ptr[1];
            samples[r] = (t0 != 0ULL && t1 > t0) ? (t1 - t0) : UINT64_MAX;
        }
        if (!ok) continue;
        std::sort(samples, samples + 3);
        const uint64_t med = samples[1];
        if (ci == default_idx) def_med = med;
        if (med < best_med) {
            best_med = med;
            best_idx = ci;
        }
    }
    if (best_med == UINT64_MAX) return -1;
    // 2% hysteresis favoring default_idx
    if (def_med < UINT64_MAX && best_idx != default_idx && best_med >= def_med - (def_med / 50ULL)) {
        best_idx = default_idx;
    }
    KfdAutotuneCache::instance().store(key, best_idx);
    if (leave_valid_output && last_ran != best_idx) {
        if (!run_fn(best_idx)) return -1;
    }
    return best_idx;
}

// Whole-graph coordinate-descent autotuner (GGML_KFD_AUTOTUNE=whole).
// Keeps PM4 replay ON during timed runs (invalidating replay cache via kfd_whole_autotune_gen()
// whenever a trial knob changes) and persists winning knobs atomically to schema-2 autotune.json.
class KfdWholeGraphTuner {
public:
    struct SiteInfo {
        KfdTuneKey key{};
        int default_knob = 0;
        int n_cands = 2;
        uint64_t calls = 0u;
    };

    enum class Phase : uint8_t { Discover = 0, Baseline = 1, Trial = 2, Done = 3 };

    struct SigState {
        uint64_t sig_id = 0u;
        bool is_prefill = false;
        int32_t n_nodes = 0;
        int64_t n_in = 0;
        Phase phase = Phase::Discover;
        int discover_graphs = 0;
        int warmup_left = 0;
        int samples_needed = 7;
        uint64_t ref_sites_fp = 0u;
        uint64_t ref_calls = 0u;
        std::unordered_map<KfdTuneKey, SiteInfo, KfdTuneKeyHash> sites_map;
        std::unordered_set<KfdTuneKey, KfdTuneKeyHash> site_keys;
        std::vector<SiteInfo> sites;
        std::vector<std::pair<size_t, int>> trials;
        size_t trial_idx = 0u;
        bool has_override = false;
        KfdTuneKey ov_key{};
        int ov_knob = 0;
        int ov_def = 0;
        std::unordered_map<KfdTuneKey, int, KfdTuneKeyHash> kept;
        std::vector<double> samples_ms;
        double base_ms = 0.0;
        double best_ms = 1e12;
        uint32_t n_kept = 0u;
        int64_t ref_kv = 0;
        bool kv_drift_active = false;
        bool drift_measuring_base = false;
        bool drift_pending_trial = false;
        int drift_er_streak = 0;
        uint64_t drift_step = 0u;
        double drift_b0_ms = 0.0;
        int64_t drift_b0_kv = 0;
        double drift_t_ms = 0.0;
        int64_t drift_t_kv = 0;
    };

    static KfdWholeGraphTuner& instance() {
        static KfdWholeGraphTuner inst;
        return inst;
    }

    static uint64_t make_sig_id(bool is_prefill, int32_t n_nodes, int64_t n_in, uint64_t model_fp = 0u) noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(is_prefill ? 1ULL : 0ULL);
        mix(static_cast<uint64_t>(n_nodes));
        mix(static_cast<uint64_t>(n_in));
        mix(model_fp);
        return h ? h : 1ULL;
    }

    void begin_graph(int32_t n_nodes, int64_t tok_est, uint64_t model_fp = 0u, int64_t kv_est = 0) {
        t_active_ = false;
        t_measuring_ = false;
        t_sig_ = nullptr;
        if (!kfd_autotune_whole() || n_nodes < 16) return;
        const bool is_prefill = (tok_est >= 32);
        const int64_t exact_tok = (tok_est > 0) ? tok_est : 1;
        // Key active tuning sessions by exact token count (never bucketized) so variable-chunk
        // llama-server graphs can never collide inside one coordinate-descent session.
        const uint64_t sig_id = make_sig_id(is_prefill, n_nodes, exact_tok, model_fp);

        std::lock_guard<std::mutex> lk(mu_);
        auto& st = sigs_[sig_id];
        if (st.sig_id == 0u) {
            st.sig_id = sig_id;
            st.is_prefill = is_prefill;
            st.n_nodes = n_nodes;
            st.n_in = exact_tok;
            st.ref_kv = kv_est;
            if (KfdAutotuneCache::instance().is_sig_done(sig_id)) {
                st.phase = Phase::Done;
            } else {
                st.phase = Phase::Discover;
                st.warmup_left = is_prefill ? 1 : 2;
                st.samples_needed = is_prefill ? 3 : 7;
            }
        }
        t_sig_ = &st;
        t_active_ = (st.phase != Phase::Done);
        if (!t_active_) return;
        t_fp_ = 14695981039346656037ULL;
        t_calls_ = 0u;
        t_kv_est_ = kv_est;
        t_unknown_site_ = false;
        t_hit_ov_ = false;
        t_drift_step_ = st.drift_step;
        t_disc_map_.clear();
        t_measuring_ = (st.phase == Phase::Baseline || st.phase == Phase::Trial);
        if (t_measuring_) {
            t_t0_ = std::chrono::steady_clock::now();
        }
    }

    int select(const KfdTuneKey& key, int default_knob, int n_cands) {
        if (n_cands <= 1) return default_knob;
        if (key.op == TUNE_LMHEAD_RABITQ && !kfd_autotune_approx_enabled()) {
            int cv = default_knob;
            return KfdAutotuneCache::instance().lookup(key, cv) ? cv : default_knob;
        }
        if (t_active_ && t_sig_) {
            auto mix_u32 = [&](uint32_t v) {
                t_fp_ ^= static_cast<uint64_t>(v);
                t_fp_ *= 1099511628211ULL;
            };
            mix_u32(key.op); mix_u32(key.dtype); mix_u32(key.m); mix_u32(key.n); mix_u32(key.k);
            ++t_calls_;
            std::lock_guard<std::mutex> lk(mu_);
            SigState& st = *t_sig_;
            if (st.phase == Phase::Discover) {
                auto it = t_disc_map_.find(key);
                if (it == t_disc_map_.end()) {
                    t_disc_map_[key] = SiteInfo{key, default_knob, n_cands, 1u};
                } else {
                    it->second.calls += 1u;
                    if (n_cands > it->second.n_cands) it->second.n_cands = n_cands;
                }
                return default_knob;
            }
            if (st.phase == Phase::Baseline) {
                return default_knob;
            }
            if (st.phase == Phase::Trial) {
                if (st.site_keys.count(key) == 0u) {
                    t_unknown_site_ = true;
                    return default_knob;
                }
                if (st.drift_step == t_drift_step_ && (!st.kv_drift_active || !st.drift_measuring_base) &&
                    st.has_override && st.ov_key == key) {
                    t_hit_ov_ = true;
                    return st.ov_knob;
                }
                const auto kit = st.kept.find(key);
                if (kit != st.kept.end()) return kit->second;
                return default_knob;
            }
        }
        int cv = default_knob;
        return KfdAutotuneCache::instance().lookup(key, cv) ? cv : default_knob;
    }

    void end_graph(KfdRuntime& rt, bool graph_ok = true) {
        if (!t_active_ || !t_sig_) return;
        const bool was_meas = t_measuring_;
        SigState* stp = t_sig_;
        t_active_ = false;
        t_measuring_ = false;
        t_sig_ = nullptr;
        if (!graph_ok) return;

        if (was_meas) {
            // Reject mismatched graph shapes BEFORE flushing, timing, or mutating session state.
            std::lock_guard<std::mutex> lk(mu_);
            const SigState& st = *stp;
            if (st.phase == Phase::Baseline) {
                if (t_drift_step_ != st.drift_step || t_fp_ != st.ref_sites_fp || t_calls_ != st.ref_calls) return;
            } else if (st.phase == Phase::Trial) {
                const bool need_ov = (!st.kv_drift_active || !st.drift_measuring_base);
                if (t_drift_step_ != st.drift_step || t_unknown_site_ || (need_ov && !t_hit_ov_)) return;
            } else {
                return;
            }
        }

        double ms = 0.0;
        if (was_meas) {
            rt.flush();
            if (!rt.finish()) return;
            ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_t0_).count();
        }

        std::lock_guard<std::mutex> lk(mu_);
        SigState& st = *stp;
        if (st.phase == Phase::Done) return;
        if (st.phase == Phase::Discover) {
            if (st.discover_graphs == 0 || t_fp_ != st.ref_sites_fp || t_calls_ != st.ref_calls) {
                st.sites_map = std::move(t_disc_map_);
                t_disc_map_.clear();
                st.ref_sites_fp = t_fp_;
                st.ref_calls = t_calls_;
                st.ref_kv = t_kv_est_;
                st.discover_graphs = 1;
                return;
            }
            if (st.ref_kv > 0 && t_kv_est_ > 0 && t_kv_est_ != st.ref_kv) {
                st.kv_drift_active = true;
            }
            ++st.discover_graphs;
            st.sites.clear();
            st.site_keys.clear();
            st.sites.reserve(st.sites_map.size());
            for (const auto& kv : st.sites_map) {
                st.sites.push_back(kv.second);
                st.site_keys.insert(kv.first);
            }
            st.sites_map.clear();
            t_disc_map_.clear();
            std::sort(st.sites.begin(), st.sites.end(), [](const SiteInfo& a, const SiteInfo& b) {
                if (a.calls != b.calls) return a.calls > b.calls;
                if (a.key.op != b.key.op) return a.key.op < b.key.op;
                if (a.key.dtype != b.key.dtype) return a.key.dtype < b.key.dtype;
                if (a.key.m != b.key.m) return a.key.m < b.key.m;
                if (a.key.n != b.key.n) return a.key.n < b.key.n;
                return a.key.k < b.key.k;
            });
            st.trials.clear();
            for (size_t si = 0; si < st.sites.size(); ++si) {
                const SiteInfo& s = st.sites[si];
                for (int c = 0; c < s.n_cands; ++c) {
                    if (c != s.default_knob) st.trials.emplace_back(si, c);
                }
            }
            if (st.trials.empty()) {
                st.phase = Phase::Done;
                KfdAutotuneCache::instance().mark_sig_done(st.sig_id);
                if (kfd_autotune_explicit_whole()) {
                    std::fprintf(stderr, "[kfd-whole-tune] DONE sig=%016llx (%s n=%d in=%lld) n_sites=0 n_kept=0\n",
                                 static_cast<unsigned long long>(st.sig_id),
                                 st.is_prefill ? "prefill" : "decode",
                                 st.n_nodes, static_cast<long long>(st.n_in));
                }
                return;
            }
            std::fprintf(stderr, "[kfd-whole-tune] DISCOVER sig=%016llx (%s n=%d in=%lld) n_sites=%zu n_trials=%zu\n",
                         static_cast<unsigned long long>(st.sig_id),
                         st.is_prefill ? "prefill" : "decode",
                         st.n_nodes, static_cast<long long>(st.n_in),
                         st.sites.size(), st.trials.size());
            size_t pidx = 0u;
            double pbase = 0.0, pbest = 0.0;
            if (!st.kv_drift_active &&
                KfdAutotuneCache::instance().get_progress(st.sig_id, pidx, pbase, pbest) &&
                pidx < st.trials.size() && pbase > 0.0 && pbest > 0.0) {
                st.kept.clear();
                for (size_t ti = 0; ti < pidx; ++ti) {
                    const auto& prev_tr = st.trials[ti];
                    const KfdTuneKey& pk = st.sites[prev_tr.first].key;
                    int cv = 0;
                    if (KfdAutotuneCache::instance().lookup_exact(pk, cv) && cv == prev_tr.second) {
                        st.kept[pk] = cv;
                    }
                }
                st.n_kept = static_cast<uint32_t>(st.kept.size());
                st.base_ms = pbase;
                st.best_ms = pbest;
                st.trial_idx = pidx;
                const auto& tr = st.trials[pidx];
                st.has_override = true;
                st.ov_key = st.sites[tr.first].key;
                st.ov_knob = tr.second;
                st.ov_def = st.sites[tr.first].default_knob;
                st.phase = Phase::Trial;
                st.warmup_left = st.is_prefill ? 1 : 2;
                st.samples_ms.clear();
                ++st.drift_step;
                kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                std::fprintf(stderr, "[kfd-whole-tune] RESUME sig=%016llx idx=%zu/%zu base=%.3fms best=%.3fms\n",
                             static_cast<unsigned long long>(st.sig_id),
                             pidx, st.trials.size(), pbase, pbest);
                return;
            }
            if (st.kv_drift_active) {
                st.trial_idx = 0u;
                const auto& tr = st.trials[0];
                st.has_override = true;
                st.ov_key = st.sites[tr.first].key;
                st.ov_knob = tr.second;
                st.ov_def = st.sites[tr.first].default_knob;
                st.phase = Phase::Trial;
                st.drift_measuring_base = true;
                st.drift_pending_trial = false;
                st.drift_er_streak = 0;
                st.warmup_left = st.is_prefill ? 1 : 2;
                st.samples_ms.clear();
                ++st.drift_step;
                kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                return;
            }
            st.phase = Phase::Baseline;
            st.warmup_left = st.is_prefill ? 1 : 2;
            st.samples_ms.clear();
            ++st.drift_step;
            return;
        }
        if (st.phase == Phase::Baseline) {
            if (!was_meas || t_drift_step_ != st.drift_step || t_fp_ != st.ref_sites_fp || t_calls_ != st.ref_calls) return;
        } else if (st.phase == Phase::Trial) {
            const bool need_ov = (!st.kv_drift_active || !st.drift_measuring_base);
            if (!was_meas || t_drift_step_ != st.drift_step || t_unknown_site_ || (need_ov && !t_hit_ov_)) return;
        }
        if (st.warmup_left > 0) {
            --st.warmup_left;
            return;
        }
        auto advance_trial = [&]() {
            ++st.trial_idx;
            ++st.drift_step;
            if (st.trial_idx < st.trials.size()) {
                const auto& tr = st.trials[st.trial_idx];
                st.has_override = true;
                st.ov_key = st.sites[tr.first].key;
                st.ov_knob = tr.second;
                st.ov_def = st.sites[tr.first].default_knob;
                st.warmup_left = st.is_prefill ? 1 : 2;
                if (!st.kv_drift_active) {
                    KfdAutotuneCache::instance().set_progress(st.sig_id, st.trial_idx, st.base_ms, st.best_ms);
                }
                kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                return;
            }
            st.has_override = false;
            st.phase = Phase::Done;
            KfdAutotuneCache::instance().mark_sig_done(st.sig_id);
            kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
            std::fprintf(stderr, "[kfd-whole-tune] DONE sig=%016llx best=%.3fms base=%.3fms n_sites=%zu n_kept=%u\n",
                         static_cast<unsigned long long>(st.sig_id),
                         st.best_ms, st.base_ms, st.sites.size(), st.n_kept);
        };
        // Detect live KV growth on the first drifting same-shape graph (never triggers on fixed-KV llama-bench).
        if (!st.kv_drift_active && st.ref_kv > 0 && t_kv_est_ > 0 && t_kv_est_ != st.ref_kv) {
            st.kv_drift_active = true;
            st.samples_ms.clear();
            st.drift_er_streak = 0;
            if (st.phase == Phase::Baseline) {
                st.base_ms = ms;
                st.best_ms = ms;
                st.drift_b0_ms = ms;
                st.drift_b0_kv = t_kv_est_;
                std::fprintf(stderr, "[kfd-whole-tune] BASE sig=%016llx base=%.3fms (W=%d S=1) [KV_DRIFT]\n",
                             static_cast<unsigned long long>(st.sig_id), ms, st.is_prefill ? 1 : 2);
                st.trial_idx = 0u;
                const auto& tr = st.trials[0];
                st.has_override = true;
                st.ov_key = st.sites[tr.first].key;
                st.ov_knob = tr.second;
                st.ov_def = st.sites[tr.first].default_knob;
                st.phase = Phase::Trial;
                st.drift_measuring_base = false;
                st.drift_pending_trial = false;
                st.warmup_left = st.is_prefill ? 1 : 2;
                ++st.drift_step;
                kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                return;
            }
            // Mid-trial drift transition: refresh B0 before retrying current trial_idx.
            st.drift_measuring_base = true;
            st.drift_pending_trial = false;
            st.warmup_left = st.is_prefill ? 1 : 2;
            ++st.drift_step;
            kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
            return;
        }
        if (st.kv_drift_active && st.phase == Phase::Trial) {
            if (st.drift_measuring_base) {
                st.drift_er_streak = 0;
                if (st.drift_pending_trial) {
                    st.drift_pending_trial = false;
                    bool bracket_ok = false;
                    double interp_base = 0.0;
                    if (st.drift_b0_kv == t_kv_est_) {
                        if (st.drift_t_kv == st.drift_b0_kv) {
                            interp_base = 0.5 * (st.drift_b0_ms + ms);
                            bracket_ok = true;
                        }
                    } else {
                        const double lo = static_cast<double>(std::min(st.drift_b0_kv, t_kv_est_));
                        const double hi = static_cast<double>(std::max(st.drift_b0_kv, t_kv_est_));
                        const double tk = static_cast<double>(st.drift_t_kv);
                        if (tk >= lo && tk <= hi) {
                            const double alpha = (tk - static_cast<double>(st.drift_b0_kv)) /
                                                 static_cast<double>(t_kv_est_ - st.drift_b0_kv);
                            interp_base = st.drift_b0_ms + alpha * (ms - st.drift_b0_ms);
                            bracket_ok = true;
                        }
                    }
                    if (!bracket_ok || !std::isfinite(interp_base) || interp_base <= 0.0) {
                        // Non-monotonic or unbracketed KV pair: discard pair and refresh B0 cleanly.
                        st.drift_b0_ms = ms;
                        st.drift_b0_kv = t_kv_est_;
                        st.drift_measuring_base = false;
                        st.warmup_left = st.is_prefill ? 1 : 2;
                        ++st.drift_step;
                        kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                        return;
                    }
                    const double frac = st.is_prefill ? ((interp_base >= 250.0) ? 0.005 : 0.010) : 0.008;
                    const double hyst = std::max(interp_base * frac, 0.015);
                    const bool keep = (st.ov_knob != st.ov_def) && (st.drift_t_ms < interp_base - hyst);
                    if (keep) {
                        st.best_ms = st.drift_t_ms;
                        st.kept[st.ov_key] = st.ov_knob;
                        ++st.n_kept;
                        KfdAutotuneCache::instance().store_whole(st.ov_key, st.ov_knob);
                        std::fprintf(stderr, "[kfd-whole-tune] KEEP sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d (%.3fms -> %.3fms) [%s def=%d] [KV_DRIFT]\n",
                                     static_cast<unsigned long long>(st.sig_id),
                                     st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                                     st.ov_knob, interp_base, st.drift_t_ms, kfd_tune_op_name(st.ov_key.op), st.ov_def);
                        // Re-measure B0 with the newly kept knob before testing the next trial.
                        st.drift_measuring_base = true;
                        advance_trial();
                        return;
                    }
                    std::fprintf(stderr, "[kfd-whole-tune] TRY sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d med=%.3fms (best=%.3fms) [%s def=%d] [KV_DRIFT]\n",
                                 static_cast<unsigned long long>(st.sig_id),
                                 st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                                 st.ov_knob, st.drift_t_ms, interp_base,
                                 kfd_tune_op_name(st.ov_key.op), st.ov_def);
                    // Reuse B1 directly as B0 for the next trial (B0 -> T0 -> B1 -> T1 -> B2 ...).
                    st.drift_b0_ms = ms;
                    st.drift_b0_kv = t_kv_est_;
                    st.drift_measuring_base = false;
                    advance_trial();
                    return;
                }
                // Initial B0 measurement (or refresh after KEEP / consecutive EARLY_REJECT).
                st.drift_b0_ms = ms;
                st.drift_b0_kv = t_kv_est_;
                if (st.base_ms <= 0.0) {
                    st.base_ms = ms;
                    st.best_ms = ms;
                    std::fprintf(stderr, "[kfd-whole-tune] BASE sig=%016llx base=%.3fms (W=%d S=1) [KV_DRIFT]\n",
                                 static_cast<unsigned long long>(st.sig_id), ms, st.is_prefill ? 1 : 2);
                }
                st.drift_measuring_base = false;
                st.warmup_left = st.is_prefill ? 1 : 2;
                ++st.drift_step;
                kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
                return;
            }
            // Trial measurement under KV drift.
            const int64_t kv_gap = t_kv_est_ - st.drift_b0_kv;
            if (st.is_prefill && st.drift_b0_ms > 0.0 && kv_gap >= 0 && kv_gap <= 512 &&
                ms > st.drift_b0_ms * 1.05) {
                std::fprintf(stderr, "[kfd-whole-tune] TRY sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d med=%.3fms (best=%.3fms) [%s def=%d] [EARLY_REJECT] [KV_DRIFT]\n",
                             static_cast<unsigned long long>(st.sig_id),
                             st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                             st.ov_knob, ms, st.drift_b0_ms, kfd_tune_op_name(st.ov_key.op), st.ov_def);
                ++st.drift_er_streak;
                st.drift_pending_trial = false;
                st.drift_measuring_base = (kv_gap > 256 || st.drift_er_streak >= 2);
                advance_trial();
                return;
            }
            st.drift_t_ms = ms;
            st.drift_t_kv = t_kv_est_;
            st.drift_pending_trial = true;
            st.drift_measuring_base = true;
            st.warmup_left = st.is_prefill ? 1 : 2;
            ++st.drift_step;
            kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
            return;
        }
        st.samples_ms.push_back(ms);
        if (st.is_prefill && st.phase == Phase::Trial &&
            st.samples_ms.size() == 1u && st.best_ms > 0.0 &&
            ms > st.best_ms * 1.005) {
            std::fprintf(stderr, "[kfd-whole-tune] TRY sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d med=%.3fms (best=%.3fms) [%s def=%d] [EARLY_REJECT]\n",
                         static_cast<unsigned long long>(st.sig_id),
                         st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                         st.ov_knob, ms, st.best_ms, kfd_tune_op_name(st.ov_key.op), st.ov_def);
            st.samples_ms.clear();
            advance_trial();
            return;
        }
        if (static_cast<int>(st.samples_ms.size()) < st.samples_needed) return;
        int n_ge_best = 0;
        for (double s : st.samples_ms) {
            if (s >= st.best_ms) ++n_ge_best;
        }
        std::sort(st.samples_ms.begin(), st.samples_ms.end());
        const double med = st.samples_ms[st.samples_ms.size() / 2u];
        st.samples_ms.clear();

        if (st.phase == Phase::Baseline) {
            st.base_ms = med;
            st.best_ms = med;
            std::fprintf(stderr, "[kfd-whole-tune] BASE sig=%016llx base=%.3fms (W=%d S=%d)\n",
                         static_cast<unsigned long long>(st.sig_id), med,
                         st.is_prefill ? 1 : 2, st.samples_needed);
            st.trial_idx = 0u;
            const auto& tr = st.trials[0];
            st.has_override = true;
            st.ov_key = st.sites[tr.first].key;
            st.ov_knob = tr.second;
            st.ov_def = st.sites[tr.first].default_knob;
            st.phase = Phase::Trial;
            st.warmup_left = st.is_prefill ? 1 : 2;
            ++st.drift_step;
            KfdAutotuneCache::instance().set_progress(st.sig_id, 0u, st.base_ms, st.best_ms);
            kfd_whole_autotune_gen_ref().fetch_add(1u, std::memory_order_release);
            return;
        }
        if (st.phase == Phase::Trial) {
            const double prefill_frac = (st.best_ms >= 250.0) ? 0.005 : 0.010;
            const double hyst = st.is_prefill
                ? std::max(st.best_ms * prefill_frac, 0.015)
                : std::max(st.best_ms * 0.008, 0.015);
            const bool anti_noise_ok = !st.is_prefill || (n_ge_best <= 1);
            const bool keep = (st.ov_knob != st.ov_def) && anti_noise_ok && (med < st.best_ms - hyst);
            if (keep) {
                const double prev = st.best_ms;
                st.best_ms = med;
                st.kept[st.ov_key] = st.ov_knob;
                ++st.n_kept;
                KfdAutotuneCache::instance().store_whole(st.ov_key, st.ov_knob);
                std::fprintf(stderr, "[kfd-whole-tune] KEEP sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d (%.3fms -> %.3fms) [%s def=%d]\n",
                             static_cast<unsigned long long>(st.sig_id),
                             st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                             st.ov_knob, prev, med, kfd_tune_op_name(st.ov_key.op), st.ov_def);
            } else {
                std::fprintf(stderr, "[kfd-whole-tune] TRY sig=%016llx op=%u dt=%u m=%u n=%u k=%u knob=%d med=%.3fms (best=%.3fms) [%s def=%d]\n",
                             static_cast<unsigned long long>(st.sig_id),
                             st.ov_key.op, st.ov_key.dtype, st.ov_key.m, st.ov_key.n, st.ov_key.k,
                             st.ov_knob, med, st.best_ms, kfd_tune_op_name(st.ov_key.op), st.ov_def);
            }
            advance_trial();
        }
    }

private:
    KfdWholeGraphTuner() = default;

    std::mutex mu_;
    std::unordered_map<uint64_t, SigState> sigs_;
    static inline thread_local SigState* t_sig_ = nullptr;
    static inline thread_local bool t_active_ = false;
    static inline thread_local bool t_measuring_ = false;
    static inline thread_local uint64_t t_fp_ = 0u;
    static inline thread_local uint64_t t_calls_ = 0u;
    static inline thread_local int64_t t_kv_est_ = 0;
    static inline thread_local bool t_unknown_site_ = false;
    static inline thread_local bool t_hit_ov_ = false;
    static inline thread_local uint64_t t_drift_step_ = 0u;
    static inline thread_local std::unordered_map<KfdTuneKey, SiteInfo, KfdTuneKeyHash> t_disc_map_{};
    static inline thread_local std::chrono::steady_clock::time_point t_t0_{};
};

// Unified knob selector:
//   Disabled : returns default_knob
//   ReadOnly : persistent cache lookup else default_knob
//   Probe    : persistent cache lookup else default_knob (callers run legacy micro-probes on miss)
//   Whole    : registers site during Discover, returns active trial override or kept winner
inline int kfd_autotune_select(const KfdTuneKey& key, int default_knob, int n_cands = 2) {
    const KfdAutotuneMode mode = kfd_autotune_mode();
    if (mode == KfdAutotuneMode::Disabled) return default_knob;
    if (mode == KfdAutotuneMode::Whole) {
        return KfdWholeGraphTuner::instance().select(key, default_knob, n_cands);
    }
    int v = default_knob;
    return KfdAutotuneCache::instance().lookup(key, v) ? v : default_knob;
}

} // namespace kfd_backend
