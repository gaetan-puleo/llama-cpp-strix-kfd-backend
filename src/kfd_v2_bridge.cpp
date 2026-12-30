#include "kfd_v2_bridge.h"

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "kfd_internal.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <spawn.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

extern char** environ;

namespace kfd_v2 {

struct ScannedWinner {
    std::string symbol;
    KfdRuntime::KernelHandle kh = nullptr;
    uint32_t waves = 4;
    uint32_t rpw = 1;
    uint32_t coop = 0;
};

static inline uint64_t pack_shape_id(uint32_t fmt_hash, uint32_t K, uint32_t S) noexcept {
    return (uint64_t(fmt_hash) << 40) | (uint64_t(K & 0xfffffu) << 20) | uint64_t(S & 0xfffffu);
}

static inline uint32_t v2_fmt_id(int t) noexcept {
    return static_cast<uint32_t>(t) & 0xffu;
}

static inline uint32_t v2_fmt_name_id(const std::string& name) noexcept {
    if (name == "f32")    return GGML_TYPE_F32;
    if (name == "f16")    return GGML_TYPE_F16;
    if (name == "bf16")   return GGML_TYPE_BF16;
    if (name == "q8_0")   return GGML_TYPE_Q8_0;
    if (name == "q4_0")   return GGML_TYPE_Q4_0;
    if (name == "q4_1")   return GGML_TYPE_Q4_1;
    if (name == "q5_0")   return GGML_TYPE_Q5_0;
    if (name == "q5_1")   return GGML_TYPE_Q5_1;
    if (name == "iq4_nl") return GGML_TYPE_IQ4_NL;
    if (name == "mxfp4")  return GGML_TYPE_MXFP4;
    if (name == "q4_k")   return GGML_TYPE_Q4_K;
    if (name == "q5_k")   return GGML_TYPE_Q5_K;
    if (name == "q6_k")   return GGML_TYPE_Q6_K;
    if (name == "iq4_xs")  return GGML_TYPE_IQ4_XS;
    if (name == "q2_k")    return GGML_TYPE_Q2_K;
    if (name == "q3_k")    return GGML_TYPE_Q3_K;
    if (name == "tq2_0")   return GGML_TYPE_TQ2_0;
    if (name == "tq1_0")   return GGML_TYPE_TQ1_0;
    if (name == "iq2_xxs") return GGML_TYPE_IQ2_XXS;
    if (name == "iq2_xs")  return GGML_TYPE_IQ2_XS;
    if (name == "iq2_s")   return GGML_TYPE_IQ2_S;
    if (name == "iq3_xxs") return GGML_TYPE_IQ3_XXS;
    if (name == "iq3_s")   return GGML_TYPE_IQ3_S;
    if (name == "iq1_s")   return GGML_TYPE_IQ1_S;
    if (name == "iq1_m")   return GGML_TYPE_IQ1_M;
    if (name == "f8_e4m3") return GGML_TYPE_F8_E4M3;
    if (name == "nvfp4")   return GGML_TYPE_NVFP4;
    if (name == "q1_0")    return GGML_TYPE_Q1_0;
    if (name == "q2_0")    return GGML_TYPE_Q2_0;
    if (name == "ptq1_0")  return GGML_TYPE_PTQ1_0;
    return 0xffu;
}

static std::mutex g_win_mu;
static std::shared_mutex g_shadow_rw;
static std::mutex g_mm4_mu;
static std::mutex g_at_mu;
static std::unordered_map<std::string, ScannedWinner> g_scanned_winners;
static std::unordered_map<uint64_t, ScannedWinner> g_fast_winners; // zero-alloc, pre-resolved handle!
static std::unordered_map<uint64_t, ScannedWinner> g_swiglu_winners; // scanned (waves, aux) SwiGLU!
static std::unordered_map<uint64_t, ScannedWinner> g_moe_glu_winners; // scanned MoE GLU M=1!
static std::unordered_map<uint64_t, ScannedWinner> g_moe_down_winners; // scanned MoE DOWN+WSUM M=1!
static std::unordered_map<uint64_t, KfdRuntime::KernelHandle> g_mm4_handles; // optional M=2..8 MTP/DFlash verify!
static bool g_winners_loaded = false;
static std::atomic<bool> g_has_repack_shadows{false};
static std::string g_loaded_model_key;

// Optional hardware timestamp profiler (GGML_KFD_V2_PROF=1, 0 ns overhead when unset!)
struct V2ProfRec {
    std::string name;
    uint64_t bytes;
    uint32_t gx;
    uint32_t slot;
};
static KfdRuntime* g_prof_rt = nullptr;
static KfdAllocation g_prof_ts{};
static uint64_t g_prof_graph = 0;
static bool g_prof_active = false;
static bool g_prof_dumped = false;
static std::vector<V2ProfRec> g_prof_recs;
static constexpr uint32_t kProfMaxRecs = 4096;

static bool v2_launch_prof(KfdRuntime* rt, KfdRuntime::KernelHandle kh,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz,
                           const void* args, size_t args_sz,
                           const char* label, uint64_t bytes) {
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    if (__builtin_expect(!prof_on || !g_prof_active || g_prof_recs.size() >= kProfMaxRecs, 1)) {
        return rt->launch_handle(kh, gx, gy, gz, bx, by, bz, args, args_sz);
    }
    if (!g_prof_ts.va) {
        g_prof_rt = rt;
        g_prof_ts = rt->alloc(uint64_t(kProfMaxRecs) * 16u, true);
    }
    const uint32_t sl = static_cast<uint32_t>(g_prof_recs.size());
    rt->barrier();
    rt->record_timestamp(g_prof_ts.va + uint64_t(sl) * 16u);
    const bool ok = rt->launch_handle(kh, gx, gy, gz, bx, by, bz, args, args_sz);
    rt->barrier();
    rt->record_timestamp(g_prof_ts.va + uint64_t(sl) * 16u + 8u);
    g_prof_recs.push_back(V2ProfRec{label ? label : "?", bytes, gx, sl});
    return ok;
}

// In-process whole-graph autotuner state (zero llama-bench dependency!)
struct AutotuneMode {
    std::string label;
    std::unordered_map<uint64_t, ScannedWinner> gemv_table;
    bool swiglu = false;
    int moe_mask = 0; // bit0=MOE_GLU, bit1=MOE_DOWN
    std::vector<double> samples_ms;
    double median_ms = 1e12;
};
static std::atomic<bool> g_at_probing{false};
static std::atomic<uint64_t> g_at_gen{0};
static std::atomic<bool> g_at_done{false};
static bool g_at_inited = false;
static thread_local bool g_at_graph_active = false;
static std::atomic<bool> g_swiglu_active{false};
static std::atomic<bool> g_moe_glu_active{false};
static std::atomic<bool> g_moe_down_active{false};
static int g_at_warmup_left = 2;
static size_t g_at_mode_idx = 0;
static int g_at_mode_skip = 1;
static thread_local std::chrono::steady_clock::time_point g_at_t0{};
static std::vector<AutotuneMode> g_at_modes;
static KfdRuntime* g_at_rt = nullptr;
static int g_at_phase = 1; // 1 = global {role, swiglu, moe}, 2 = per-shape live role flip!
static std::string g_at_best_label;
static double g_at_best_ms = 1e12;
static std::unordered_map<uint64_t, uint64_t> g_at_live_bytes;
struct RoleFlipCand {
    uint64_t key = 0; // 0 = baseline re-measure of Phase-1 winner
    std::string orig_sym;
    KfdRuntime::KernelHandle orig_kh = nullptr;
    std::string opp_sym;
    KfdRuntime::KernelHandle opp_kh = nullptr;
};
static std::vector<RoleFlipCand> g_at_flips;
static size_t g_at_flip_idx = 0;
static std::vector<double> g_at_flip_samples;
static constexpr int kAtSamplesPerMode = 8;
static constexpr int kAtSamplesPerFlip = 8;

static std::string replace_role_sym(std::string sym, const char* role) {
    for (const char* pat : {"_mall_pin_", "_stream_dlc_", "_stream_cold_"}) {
        size_t p = sym.find(pat);
        if (p != std::string::npos) {
            std::string rep = std::string("_") + role + "_";
            sym.replace(p, std::strlen(pat), rep);
            break;
        }
    }
    return sym;
}

static std::unordered_map<uint64_t, ScannedWinner> build_role_table(
    KfdRuntime* rt,
    const std::unordered_map<uint64_t, ScannedWinner>& base,
    const char* role) {
    if (!role) return base;
    std::unordered_map<uint64_t, ScannedWinner> out = base;
    for (auto& kv : out) {
        std::string ns = replace_role_sym(kv.second.symbol, role);
        if (ns != kv.second.symbol) {
            auto kh = rt->find_kernel(ns.c_str());
            if (kh) {
                kv.second.symbol = std::move(ns);
                kv.second.kh = kh;
            }
        }
    }
    return out;
}

static std::string autotune_cache_path_locked() {
    const auto& wp = bridge_state().loaded_winners_path;
    return wp.empty() ? std::string() : (wp + ".best_cfg");
}

static void apply_autotune_mode_locked(const AutotuneMode& m) {
    // Caller holds g_at_mu and g_win_mu.
    g_fast_winners = m.gemv_table;
    g_swiglu_active.store(m.swiglu, std::memory_order_release);
    g_moe_glu_active.store((m.moe_mask & 1) != 0, std::memory_order_release);
    g_moe_down_active.store((m.moe_mask & 2) != 0, std::memory_order_release);
}

static int current_moe_mask() noexcept {
    return (g_moe_glu_active.load(std::memory_order_relaxed) ? 1 : 0) |
           (g_moe_down_active.load(std::memory_order_relaxed) ? 2 : 0);
}

static bool try_load_autotune_cache_locked(KfdRuntime* rt) {
    // Caller holds g_at_mu and g_win_mu.
    const std::string cp = autotune_cache_path_locked();
    if (cp.empty()) return false;
    std::ifstream in(cp);
    if (!in) return false;
    std::string header;
    if (!std::getline(in, header)) return false;
    std::istringstream hss(header);
    std::string fp, mk, hsaco, label;
    int sw = 0, moe_raw = 0;
    double med = 0.0;
    if (!(hss >> fp >> mk >> hsaco >> label >> sw >> med)) return false;
    hss >> moe_raw; // optional 7th field: legacy 0/1 or new bitmask 0..3
    const int moe_mask = (moe_raw == 1 && label.find("+moe_g") == std::string::npos) ? 3 : (moe_raw & 3);
    const auto& st = bridge_state();
    if (fp != st.hw.fingerprint_hex() || mk != g_loaded_model_key || hsaco != st.loaded_overlay_hsaco) {
        return false;
    }
    const char* role = (label.rfind("mall_pin", 0) == 0) ? "mall_pin"
                     : (label.rfind("stream_dlc", 0) == 0) ? "stream_dlc"
                     : (label.rfind("stream_cold", 0) == 0) ? "stream_cold"
                     : nullptr;
    g_fast_winners = build_role_table(rt, g_fast_winners, role);
    // Apply any optional Phase-2 per-shape role overrides persisted after the header line
    uint32_t overrides = 0;
    while (in >> fp >> mk) {
        const uint64_t key = static_cast<uint64_t>(std::strtoull(fp.c_str(), nullptr, 16));
        auto it = g_fast_winners.find(key);
        if (it != g_fast_winners.end()) {
            if (replace_role_sym(mk, "X") != replace_role_sym(it->second.symbol, "X")) {
                continue;
            }
            auto kh = rt->find_kernel(mk.c_str());
            if (kh) {
                it->second.symbol = mk;
                it->second.kh = kh;
                ++overrides;
            }
        }
    }
    const bool sw_on = (sw != 0) && !g_swiglu_winners.empty();
    const bool mg_on = ((moe_mask & 1) != 0) && !g_moe_glu_winners.empty();
    const bool md_on = ((moe_mask & 2) != 0) && !g_moe_down_winners.empty();
    g_swiglu_active.store(sw_on, std::memory_order_release);
    g_moe_glu_active.store(mg_on, std::memory_order_release);
    g_moe_down_active.store(md_on, std::memory_order_release);
    g_at_done.store(true, std::memory_order_release);
    g_at_probing.store(false, std::memory_order_release);
    std::fprintf(stderr, "[kfd-v2-autotune] cache hit model=%s cfg=%s swiglu=%d moe_glu=%d moe_down=%d flips=%u (%.3f ms/tok = %.2f t/s)\n",
                 g_loaded_model_key.c_str(), label.c_str(), int(sw_on), int(mg_on), int(md_on), overrides, med, med > 0.0 ? (1000.0 / med) : 0.0);
    return true;
}

static bool v2_autotune_readonly() noexcept {
    return kfd_backend::kfd_autotune_mode() == kfd_backend::KfdAutotuneMode::ReadOnly;
}

static void save_autotune_cache_final_locked() {
    // Caller holds g_at_mu and g_win_mu.
    if (v2_autotune_readonly()) return;
    const std::string cp = autotune_cache_path_locked();
    if (cp.empty()) return;
    std::ofstream out(cp, std::ios::trunc);
    if (!out) return;
    const auto& st = bridge_state();
    out << st.hw.fingerprint_hex() << "\t" << g_loaded_model_key << "\t" << st.loaded_overlay_hsaco
        << "\t" << g_at_best_label << "\t" << int(g_swiglu_active.load(std::memory_order_relaxed)) << "\t" << g_at_best_ms
        << "\t" << current_moe_mask() << "\n";
    for (const auto& kv : g_fast_winners) {
        char kbuf[20];
        std::snprintf(kbuf, sizeof(kbuf), "%016llx", static_cast<unsigned long long>(kv.first));
        out << kbuf << "\t" << kv.second.symbol << "\n";
    }
}

static bool is_decode_m1_graph(const ggml_cgraph* cgraph) noexcept {
    if (!cgraph) return false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor* n = cgraph->nodes[i];
        if (!n || n->op != GGML_OP_MUL_MAT || !n->src[1]) continue;
        return (n->src[1]->ne[1] == 1 && n->src[1]->ne[2] == 1);
    }
    return false;
}

struct RepackShadow {
    KfdRuntime* rt = nullptr;
    KfdAllocation alloc{};
    uint64_t alloc_bytes = 0;
    uint64_t raw_stride = 0;
    uint64_t padded_stride = 0;
    uint64_t n_rows = 0;
    int type = 0;
    uint64_t weight_sig = 0;
};
static std::unordered_map<uintptr_t, RepackShadow> g_repack_shadows;
static uint64_t g_repack_total_bytes = 0;
static constexpr uint64_t kRepackBudgetBytes = 16ULL << 30; // 16 GiB cap on 124 GiB GTT

static uint64_t compute_weight_sig(const void* data, uint64_t raw_stride, uint64_t n_rows) noexcept {
    if (!data || raw_stride == 0 || n_rows == 0) return 0;
    if (n_rows > UINT64_MAX / raw_stride) return 0;
    const uint64_t total = raw_stride * n_rows;
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix_u64(raw_stride);
    mix_u64(n_rows);
    mix_u64(total);
    if (total <= 4096ULL) {
        uint64_t off = 0;
        for (; off + 8ULL <= total; off += 8ULL) {
            uint64_t w = 0;
            std::memcpy(&w, p + off, 8);
            mix_u64(w);
        }
        for (; off < total; ++off) {
            mix_u64(p[off]);
        }
        return h;
    }
    constexpr uint64_t kSamples = 256ULL;
    const uint64_t max_off = total - 16ULL;
    for (uint64_t s = 0; s < kSamples; ++s) {
        const uint64_t off = (s * max_off) / (kSamples - 1ULL);
        uint64_t w0 = 0, w1 = 0;
        std::memcpy(&w0, p + off, 8);
        std::memcpy(&w1, p + off + 8, 8);
        mix_u64(off);
        mix_u64(w0);
        mix_u64(w1);
    }
    return h;
}

static bool release_shadow_locked(std::unordered_map<uintptr_t, RepackShadow>::iterator it,
                                  KfdRuntime& rt,
                                  std::vector<KfdAllocation>& pending_release) {
    if (it->second.rt != nullptr && it->second.rt != &rt) {
        return false;
    }
    const uint64_t old_bytes = it->second.alloc_bytes;
    if (it->second.rt == &rt) {
        pending_release.push_back(it->second.alloc);
    }
    g_repack_total_bytes = (g_repack_total_bytes >= old_bytes) ? (g_repack_total_bytes - old_bytes) : 0ULL;
    g_repack_shadows.erase(it);
    g_has_repack_shadows.store(!g_repack_shadows.empty(), std::memory_order_release);
    return true;
}

static void maybe_repack_alias_weights(kfd_backend::KfdBackend* bctx, const ggml_cgraph* cgraph) {
    static const bool repack_on = (std::getenv("GGML_KFD_V2_REPACK") != nullptr);
    if (!repack_on || !bctx || !bctx->registry || !cgraph) return;
    auto& st = bridge_state();
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (st.loaded_winners_path.empty()) return;
    }
    if (!bctx->registry->ensure_ready()) return;
    KfdRuntime& rt = bctx->registry->runtime;

    struct RepackCandidate {
        uintptr_t va = 0;
        const void* src = nullptr;
        uint64_t raw_stride = 0;
        uint64_t n_rows = 0;
        int type = 0;
        uint64_t weight_sig = 0;
        KfdTensorLayout layout{};
    };
    std::vector<KfdAllocation> pending_release;
    std::vector<RepackCandidate> to_create;
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (st.loaded_winners_path.empty()) return;
        uint64_t projected_bytes = g_repack_total_bytes;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor* n = cgraph->nodes[i];
            if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0]) continue;
            const ggml_tensor* w = n->src[0];
            if (!w->data || w->ne[2] != 1 || w->ne[3] != 1) continue;
            const bool is_weight = (w->flags & GGML_TENSOR_FLAG_PARAM) != 0 ||
                                   (w->buffer != nullptr && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (!is_weight) continue;
            const uintptr_t va = reinterpret_cast<uintptr_t>(w->data);
            const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(w->type));
            auto it = g_repack_shadows.find(va);
            if (fmt[0] == '\0' || w->ne[0] <= 0 || (w->ne[0] % 32 != 0) || w->ne[0] > 16384 ||
                w->ne[1] < 4 || static_cast<uint64_t>(w->ne[1]) > UINT32_MAX ||
                w->nb[1] <= 0 || static_cast<uint64_t>(w->nb[1]) > UINT32_MAX) {
                if (it != g_repack_shadows.end()) (void)release_shadow_locked(it, rt, pending_release);
                continue;
            }
            const uint64_t raw_s = static_cast<uint64_t>(w->nb[1]);
            const uint64_t n_rows = static_cast<uint64_t>(w->ne[1]);
            if (!st.hw.is_alias_hazard_stride(raw_s)) {
                if (it != g_repack_shadows.end()) (void)release_shadow_locked(it, rt, pending_release);
                continue;
            }
            const uint64_t safe_s = st.hw.safe_row_stride(raw_s, 128);
            if (safe_s <= raw_s || safe_s > 0xfffffu || n_rows > (0xffffffffULL / safe_s)) {
                if (it != g_repack_shadows.end()) (void)release_shadow_locked(it, rt, pending_release);
                continue;
            }

            char skey[128];
            std::snprintf(skey, sizeof(skey), "gemv|%s|K=%u|S=%u",
                          fmt, static_cast<uint32_t>(w->ne[0]), static_cast<uint32_t>(safe_s));
            if (g_scanned_winners.find(skey) == g_scanned_winners.end()) {
                if (it != g_repack_shadows.end()) (void)release_shadow_locked(it, rt, pending_release);
                continue;
            }

            const uint64_t wsig = compute_weight_sig(w->data, raw_s, n_rows);
            if (it != g_repack_shadows.end()) {
                if (it->second.rt == &rt &&
                    it->second.raw_stride == raw_s && it->second.n_rows == n_rows &&
                    it->second.type == static_cast<int>(w->type) &&
                    it->second.weight_sig == wsig) {
                    continue;
                }
                if (!release_shadow_locked(it, rt, pending_release)) {
                    continue;
                }
                projected_bytes = g_repack_total_bytes;
            }
            bool dup = false;
            for (const auto& c : to_create) {
                if (c.va == va) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const KfdTensorLayout L = compute_repack_layout(
                st.hw, raw_s, n_rows, static_cast<uint32_t>(w->type), true, 128);
            if (!L.is_padded() || L.alloc_bytes > kRepackBudgetBytes ||
                projected_bytes > kRepackBudgetBytes - L.alloc_bytes) {
                continue;
            }
            projected_bytes += L.alloc_bytes;
            to_create.push_back(RepackCandidate{va, w->data, raw_s, n_rows, static_cast<int>(w->type), wsig, L});
        }
        if (!pending_release.empty()) {
            // Invalidate PM4 replay caches before releasing shadow VAs so captured kargs never replay freed buffers.
            bctx->registry->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        }
    }
    if (!pending_release.empty()) {
        // Global lock order: rt.mutex_ -> g_shadow_rw -> g_win_mu.
        KfdRuntime::BatchGuard rt_guard(rt);
        std::unique_lock<std::shared_mutex> shadow_lk(g_shadow_rw);
        rt.finish();
        for (const auto& al : pending_release) {
            rt.release(al);
        }
    }
    uint32_t added = 0;
    for (const auto& c : to_create) {
        // Perform rt.alloc/rt.address/pack/rt.release outside g_win_mu and g_shadow_rw.
        KfdAllocation a = rt.alloc(c.layout.alloc_bytes, false);
        if (!a.va) continue;
        auto* dst = static_cast<uint8_t*>(rt.address(a));
        if (!dst) {
            rt.release(a);
            continue;
        }
        pack_rows_padded(static_cast<const uint8_t*>(c.src), dst, c.raw_stride, c.layout.padded_row_bytes, c.n_rows);
        rt.mark_host_written();
        bool installed = false;
        {
            std::lock_guard<std::mutex> lock(g_win_mu);
            if (!st.loaded_winners_path.empty() &&
                g_repack_shadows.find(c.va) == g_repack_shadows.end() &&
                c.layout.alloc_bytes <= kRepackBudgetBytes &&
                g_repack_total_bytes <= kRepackBudgetBytes - c.layout.alloc_bytes) {
                g_repack_shadows[c.va] = RepackShadow{&rt, a, c.layout.alloc_bytes, c.raw_stride,
                                                      c.layout.padded_row_bytes, c.n_rows, c.type, c.weight_sig};
                st.layouts.register_layout(c.va, c.layout);
                g_repack_total_bytes += c.layout.alloc_bytes;
                g_has_repack_shadows.store(true, std::memory_order_release);
                installed = true;
                ++added;
            }
        }
        if (!installed) {
            rt.release(a);
        }
    }
    if (added > 0) {
        static const bool log_on = (std::getenv("GGML_KFD_V2_LOG") != nullptr);
        if (log_on) {
            std::lock_guard<std::mutex> lock(g_win_mu);
            std::fprintf(stderr, "[kfd-v2] KFD_REPACK padded %u alias_4kb weight tensors (total shadow=%llu MiB)\n",
                         added, static_cast<unsigned long long>(g_repack_total_bytes >> 20));
        }
    }
}

static bool release_shadow_entries(void* runtime_ptr, bool clear_all, uintptr_t lo, uintptr_t hi,
                                   std::atomic<uint64_t>* zip_epoch) {
    if (!g_has_repack_shadows.load(std::memory_order_acquire)) return false;
    if (!clear_all && lo >= hi) return false;
    bool removed = false;
    std::vector<std::pair<KfdRuntime*, KfdAllocation>> pending_release;
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (g_repack_shadows.empty()) {
            g_has_repack_shadows.store(false, std::memory_order_release);
            return false;
        }
        auto* target_rt = static_cast<KfdRuntime*>(runtime_ptr);
        for (auto it = g_repack_shadows.begin(); it != g_repack_shadows.end(); ) {
            if (target_rt != nullptr && it->second.rt != nullptr && it->second.rt != target_rt) {
                ++it;
                continue;
            }
            bool match = clear_all;
            if (!match) {
                const uintptr_t va = it->first;
                const uint64_t raw_s = it->second.raw_stride;
                const uint64_t n_rows = it->second.n_rows;
                if (raw_s > 0u && n_rows > 0u) {
                    const bool mul_ovf = (n_rows > (UINTPTR_MAX / raw_s));
                    const uintptr_t span = mul_ovf ? UINTPTR_MAX : static_cast<uintptr_t>(raw_s * n_rows);
                    const uintptr_t va_end = (mul_ovf || span > UINTPTR_MAX - va) ? UINTPTR_MAX : (va + span);
                    match = (va < hi && lo < va_end);
                }
            }
            if (!match) {
                ++it;
                continue;
            }
            const uint64_t old_bytes = it->second.alloc_bytes;
            if (it->second.rt != nullptr) {
                pending_release.emplace_back(it->second.rt, it->second.alloc);
            }
            g_repack_total_bytes = (g_repack_total_bytes >= old_bytes) ? (g_repack_total_bytes - old_bytes) : 0ULL;
            it = g_repack_shadows.erase(it);
            removed = true;
        }
        g_has_repack_shadows.store(!g_repack_shadows.empty(), std::memory_order_release);
        if (removed && zip_epoch != nullptr) {
            zip_epoch->fetch_add(1u, std::memory_order_acq_rel);
        }
    }
    if (!pending_release.empty()) {
        // Acquire distinct KfdRuntime::BatchGuards sorted by address before unique_lock(g_shadow_rw).
        // Global lock order: rt.mutex_ -> g_shadow_rw -> g_win_mu.
        std::vector<KfdRuntime*> distinct_rts;
        distinct_rts.reserve(pending_release.size());
        for (const auto& entry : pending_release) {
            if (entry.first != nullptr) distinct_rts.push_back(entry.first);
        }
        std::sort(distinct_rts.begin(), distinct_rts.end());
        distinct_rts.erase(std::unique(distinct_rts.begin(), distinct_rts.end()), distinct_rts.end());

        std::vector<std::unique_ptr<KfdRuntime::BatchGuard>> rt_guards;
        rt_guards.reserve(distinct_rts.size());
        for (KfdRuntime* rt : distinct_rts) {
            rt_guards.push_back(std::make_unique<KfdRuntime::BatchGuard>(*rt));
        }
        std::unique_lock<std::shared_mutex> shadow_lk(g_shadow_rw);
        for (KfdRuntime* rt : distinct_rts) {
            rt->finish();
        }
        for (const auto& entry : pending_release) {
            if (entry.first != nullptr) {
                entry.first->release(entry.second);
            }
        }
        shadow_lk.unlock();
        while (!rt_guards.empty()) {
            rt_guards.pop_back();
        }
    }
    return removed;
}

bool bridge_invalidate_shadow_range(void* runtime_ptr, uintptr_t lo, uintptr_t hi,
                                    std::atomic<uint64_t>* zip_epoch) {
    return release_shadow_entries(runtime_ptr, false, lo, hi, zip_epoch);
}

void bridge_clear_shadows(void* runtime_ptr, std::atomic<uint64_t>* zip_epoch) {
    (void)release_shadow_entries(runtime_ptr, true, 0u, 0u, zip_epoch);
}

static void maybe_load_scanned_winners(kfd_backend::KfdBackend* bctx) {
    const char* wpath = std::getenv("GGML_KFD_V2_WINNERS");
    if (!wpath || !wpath[0] || !bctx || !bctx->registry) return;
    if (!bctx->registry->ensure_ready()) return;
    // Lock order: rt.mutex_ -> g_at_mu -> g_win_mu -> g_mm4_mu.
    KfdRuntime::BatchGuard rt_guard(bctx->registry->runtime);
    std::lock_guard<std::mutex> at_lock(g_at_mu);
    std::lock_guard<std::mutex> lock(g_win_mu);
    if (g_winners_loaded && bridge_state().loaded_winners_path == wpath) return;
    std::ifstream f(wpath);
    if (!f) return;
    std::string tag, fp, mk, hsaco;
    if (!(f >> tag >> fp >> mk >> hsaco) || tag != "HEADER") return;
    if (fp != bridge_state().hw.fingerprint_hex()) {
        std::fprintf(stderr, "[kfd-v2] winners file %s hw_fingerprint mismatch (%s != %s) -> ignoring!\n",
                     wpath, fp.c_str(), bridge_state().hw.fingerprint_hex().c_str());
        return;
    }
    if (!bctx->registry->runtime.load_hsaco(hsaco)) {
        std::fprintf(stderr, "[kfd-v2] failed to load scanned hsaco %s\n", hsaco.c_str());
        return;
    }
    std::unordered_map<std::string, ScannedWinner> tmp_scanned;
    std::unordered_map<uint64_t, ScannedWinner> tmp_fast;
    std::unordered_map<uint64_t, ScannedWinner> tmp_swiglu;
    std::unordered_map<uint64_t, ScannedWinner> tmp_moe_glu;
    std::unordered_map<uint64_t, ScannedWinner> tmp_moe_down;
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        size_t p1 = line.find('\t');
        size_t p2 = (p1 == std::string::npos) ? p1 : line.find('\t', p1 + 1);
        size_t p3 = (p2 == std::string::npos) ? p2 : line.find('\t', p2 + 1);
        size_t p4 = (p3 == std::string::npos) ? p3 : line.find('\t', p3 + 1);
        size_t p5 = (p4 == std::string::npos) ? p4 : line.find('\t', p4 + 1);
        size_t p6 = (p5 == std::string::npos) ? p5 : line.find('\t', p5 + 1);
        size_t p7 = (p6 == std::string::npos) ? p6 : line.find('\t', p6 + 1);
        size_t p8 = (p7 == std::string::npos) ? p7 : line.find('\t', p7 + 1);
        if (p3 == std::string::npos) continue;
        ScannedWinner sw;
        sw.symbol = line.substr(p1 + 1, p2 - p1 - 1);
        sw.waves = static_cast<uint32_t>(std::strtoul(line.substr(p2 + 1, p3 - p2 - 1).c_str(), nullptr, 10));
        sw.rpw = (p4 != std::string::npos && p5 != std::string::npos)
            ? std::max(1u, static_cast<uint32_t>(std::strtoul(line.substr(p4 + 1, p5 - p4 - 1).c_str(), nullptr, 10)))
            : 1u;
        sw.coop = (p8 != std::string::npos)
            ? static_cast<uint32_t>(std::strtoul(line.substr(p8 + 1).c_str(), nullptr, 10))
            : 0u;
        if (sw.waves >= 1 && sw.waves <= 8) {
            sw.kh = bctx->registry->runtime.find_kernel(sw.symbol.c_str());
            const std::string skey = line.substr(0, p1);
            tmp_scanned[skey] = sw;
            // Parse "gemv|<fmt>|K=<K>|S=<S>" into packed uint64_t key for zero-alloc dispatch!
            size_t b1 = skey.find('|');
            size_t b2 = (b1 == std::string::npos) ? b1 : skey.find('|', b1 + 1);
            size_t pk = skey.find("|K=");
            size_t ps = skey.find("|S=");
            if (sw.kh && b1 != std::string::npos && b2 != std::string::npos &&
                pk != std::string::npos && ps != std::string::npos) {
                const uint32_t fid = v2_fmt_name_id(skey.substr(b1 + 1, b2 - b1 - 1));
                const unsigned long k_ul = std::strtoul(skey.c_str() + pk + 3, nullptr, 10);
                const unsigned long s_ul = std::strtoul(skey.c_str() + ps + 3, nullptr, 10);
                if (fid != 0xffu && k_ul <= 0xfffffuL && s_ul <= 0xfffffuL) {
                    const uint32_t K = static_cast<uint32_t>(k_ul);
                    const uint32_t S = static_cast<uint32_t>(s_ul);
                    if (skey.rfind("swiglu|", 0) == 0) tmp_swiglu[pack_shape_id(fid, K, S)] = sw;
                    else if (skey.rfind("moe_glu|", 0) == 0) tmp_moe_glu[pack_shape_id(fid, K, S)] = sw;
                    else if (skey.rfind("moe_down|", 0) == 0) tmp_moe_down[pack_shape_id(fid, K, S)] = sw;
                    else tmp_fast[pack_shape_id(fid, K, S)] = sw;
                }
            }
        }
    }
    g_scanned_winners.swap(tmp_scanned);
    g_fast_winners.swap(tmp_fast);
    g_swiglu_winners.swap(tmp_swiglu);
    g_moe_glu_winners.swap(tmp_moe_glu);
    g_moe_down_winners.swap(tmp_moe_down);
    {
        std::lock_guard<std::mutex> mm4_lock(g_mm4_mu);
        g_mm4_handles.clear();
    }
    bridge_state().loaded_overlay_hsaco = hsaco;
    bridge_state().loaded_winners_path = wpath;
    g_loaded_model_key = mk;
    g_winners_loaded = true;
    g_at_done.store(false, std::memory_order_release);
    g_at_inited = false;
    g_at_modes.clear();
    g_at_flips.clear();
    g_at_live_bytes.clear();
    g_at_flip_samples.clear();
    g_at_probing.store(false, std::memory_order_release);
    g_swiglu_active.store(std::getenv("GGML_KFD_V2_SWIGLU") != nullptr, std::memory_order_release);
    g_moe_glu_active.store((std::getenv("GGML_KFD_V2_MOE") != nullptr) || (std::getenv("GGML_KFD_V2_MOE_GLU") != nullptr), std::memory_order_release);
    g_moe_down_active.store((std::getenv("GGML_KFD_V2_MOE") != nullptr) || (std::getenv("GGML_KFD_V2_MOE_DOWN") != nullptr), std::memory_order_release);
    std::fprintf(stderr, "[kfd-v2] loaded %zu scanned winners from %s (hsaco=%s)\n",
                 g_scanned_winners.size(), wpath, hsaco.c_str());
}

KfdV2BridgeState& bridge_state() {
    static KfdV2BridgeState st;
    return st;
}

const char* ggml_type_to_v2_fmt(int t) noexcept {
    switch (t) {
        case GGML_TYPE_F32:    return "f32";
        case GGML_TYPE_F16:    return "f16";
        case GGML_TYPE_BF16:   return "bf16";
        case GGML_TYPE_Q8_0:   return "q8_0";
        case GGML_TYPE_Q4_0:   return "q4_0";
        case GGML_TYPE_Q4_1:   return "q4_1";
        case GGML_TYPE_Q5_0:   return "q5_0";
        case GGML_TYPE_Q5_1:   return "q5_1";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_MXFP4:  return "mxfp4";
        case GGML_TYPE_Q4_K:   return "q4_k";
        case GGML_TYPE_Q5_K:   return "q5_k";
        case GGML_TYPE_Q6_K:    return "q6_k";
        case GGML_TYPE_IQ4_XS:  return "iq4_xs";
        case GGML_TYPE_Q2_K:    return "q2_k";
        case GGML_TYPE_Q3_K:    return "q3_k";
        case GGML_TYPE_TQ2_0:   return "tq2_0";
        case GGML_TYPE_TQ1_0:   return "tq1_0";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ2_XS:  return "iq2_xs";
        case GGML_TYPE_IQ2_S:   return "iq2_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ3_S:   return "iq3_s";
        case GGML_TYPE_IQ1_S:   return "iq1_s";
        case GGML_TYPE_IQ1_M:   return "iq1_m";
        case GGML_TYPE_F8_E4M3: return "f8_e4m3";
        case GGML_TYPE_NVFP4:   return "nvfp4";
        case GGML_TYPE_Q1_0:    return "q1_0";
        case GGML_TYPE_Q2_0:    return "q2_0";
        case GGML_TYPE_PTQ1_0:  return "ptq1_0";
        default:                return "";
    }
}

size_t repack_get_alloc_size(const ggml_tensor* tensor) {
    if (!tensor) return 0;
    const size_t raw_total = ggml_nbytes(tensor);
    const uint64_t raw_row = (tensor->ne[1] > 0) ? static_cast<uint64_t>(tensor->nb[1]) : 0ULL;
    const uint64_t n_rows = (raw_row > 0) ? static_cast<uint64_t>(ggml_nrows(tensor)) : 0ULL;
    if (n_rows < 4 || raw_row == 0) return raw_total;
    const bool multi_row = (tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_F16 ||
                            tensor->type == GGML_TYPE_Q8_0 || tensor->type == GGML_TYPE_Q4_0);
    const KfdTensorLayout L = compute_repack_layout(
        bridge_state().hw, raw_row, n_rows, static_cast<uint32_t>(tensor->type), multi_row, 128);
    return L.is_padded() ? static_cast<size_t>(L.alloc_bytes) : raw_total;
}

static bool is_kv_like_name(const char* name) noexcept {
    if (!name) return false;
    return std::strstr(name, "cache_k") != nullptr ||
           std::strstr(name, "cache_v") != nullptr ||
           std::strstr(name, "k_l") != nullptr ||
           std::strstr(name, "v_l") != nullptr;
}

static bool mkdir_p(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    cur.reserve(path.size());
    size_t i = 0;
    if (path[0] == '/') {
        cur.push_back('/');
        i = 1;
    }
    while (i <= path.size()) {
        const size_t slash = path.find('/', i);
        const std::string seg = (slash == std::string::npos)
            ? path.substr(i)
            : path.substr(i, slash - i);
        if (!seg.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += seg;
            if (::mkdir(cur.c_str(), 0755) != 0) {
                if (errno != EEXIST) return false;
                struct stat st{};
                if (::stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            }
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
    return true;
}

static bool run_model_compiler(const std::string& compiler_py,
                               const std::string& spec_path,
                               const std::string& cache_dir,
                               const std::string& out_json) {
    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa) != 0) return false;
    const int add_rc = posix_spawn_file_actions_addopen(
        &fa, STDOUT_FILENO, out_json.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (add_rc != 0) {
        posix_spawn_file_actions_destroy(&fa);
        return false;
    }
    std::string arg0 = "python3";
    std::string arg1 = compiler_py;
    std::string arg2 = spec_path;
    std::string arg3 = cache_dir;
    char* argv[] = { arg0.data(), arg1.data(), arg2.data(), arg3.data(), nullptr };
    pid_t pid = -1;
    const int sp_rc = posix_spawnp(&pid, "python3", &fa, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    if (sp_rc != 0 || pid < 0) return false;
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void maybe_compile_and_load_overlay(ggml_backend* backend, const KfdModelSpec& ms) {
    static const bool do_compile = (std::getenv("GGML_KFD_V2_COMPILE") != nullptr);
    if (!do_compile || !backend || !backend->context) return;
    auto* bctx = static_cast<kfd_backend::KfdBackend*>(backend->context);
    if (!bctx->registry || !bctx->registry->ensure_ready()) return;

    const std::string mk = ms.model_key_hex();
    const char* env_cache = std::getenv("GGML_KFD_V2_CACHE");
    const std::string cache_dir = (env_cache && env_cache[0]) ? env_cache : "/tmp/kfd_v2_model_cache";
    const std::string spec_path = cache_dir + "/spec_" + mk + ".json";
    if (!mkdir_p(cache_dir)) {
        std::fprintf(stderr, "[kfd-v2] failed to create cache dir %s\n", cache_dir.c_str());
        return;
    }

    {
        std::ofstream f(spec_path, std::ios::trunc);
        if (!f) return;
        f << ms.to_json();
    }

    // Locate kernels/model_compiler.py relative to backend .so or build tree.
    const char* env_py = std::getenv("GGML_KFD_V2_COMPILER");
    std::string compiler_py = (env_py && env_py[0]) ? env_py : "kernels/model_compiler.py";
    const std::string out_json = cache_dir + "/out_" + mk + ".json";
    if (!run_model_compiler(compiler_py, spec_path, cache_dir, out_json)) {
        std::fprintf(stderr, "[kfd-v2] model_compiler failed for key=%s (falling back safely)\n", mk.c_str());
        return;
    }

    std::ifstream in(out_json);
    if (!in) return;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t pos = content.find("\"hsaco\": \"");
    if (pos == std::string::npos) return;
    const size_t start = pos + 10;
    const size_t end = content.find('"', start);
    if (end == std::string::npos) return;
    const std::string hsaco_path = content.substr(start, end - start);
    if (hsaco_path.empty()) return;

    if (bctx->registry->runtime.load_hsaco(hsaco_path)) {
        std::lock_guard<std::mutex> lock(g_win_mu);
        bridge_state().loaded_overlay_hsaco = hsaco_path;
        std::fprintf(stderr, "[kfd-v2] loaded model overlay: %s (key=%s)\n", hsaco_path.c_str(), mk.c_str());
    }
}

void bridge_optimize_graph(ggml_backend* backend,
                           ggml_cgraph* cgraph,
                           ggml_backend_graph_optimize_params* /*params*/) {
    if (!cgraph || cgraph->n_nodes <= 0) return;

    auto& st = bridge_state();
    const uint64_t opt_n = st.optimize_calls.fetch_add(1, std::memory_order_relaxed) + 1;

    std::vector<TensorAccessDesc> descs;
    std::unordered_map<const ggml_tensor*, uint32_t> tidx;
    descs.reserve(static_cast<size_t>(cgraph->n_nodes) * 2);

    auto touch_tensor = [&](const ggml_tensor* t, int node_i, bool is_write, bool multi_row) -> uint32_t {
        auto it = tidx.find(t);
        if (it == tidx.end()) {
            const uint32_t id = static_cast<uint32_t>(descs.size());
            tidx[t] = id;
            TensorAccessDesc d;
            d.id = id;
            d.name = (t->name[0] != '\0') ? t->name : "";
            d.bytes = static_cast<uint64_t>(ggml_nbytes(t));
            d.row_stride_bytes = (t->ne[1] > 0) ? static_cast<uint64_t>(t->nb[1]) : 0ULL;
            d.first_use = static_cast<uint32_t>(node_i);
            d.last_use = static_cast<uint32_t>(node_i);
            d.is_weight = (t->flags & GGML_TENSOR_FLAG_PARAM) != 0 ||
                          (t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d.is_kv_cache = is_kv_like_name(t->name);
            d.multi_row_access = multi_row;
            if (is_write) d.write_count = 1;
            else d.read_count = 1;
            descs.push_back(std::move(d));
            return id;
        }
        auto& d = descs[it->second];
        d.last_use = static_cast<uint32_t>(node_i);
        d.multi_row_access = d.multi_row_access || multi_row;
        if (is_write) ++d.write_count;
        else ++d.read_count;
        return it->second;
    };

    // 1. Collect all tensor accesses in a single pass, then run ResidencyPlanner FIRST!
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor* n = cgraph->nodes[i];
        if (!n) continue;
        const bool is_mm = (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID);
        touch_tensor(n, i, true, false);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!n->src[s]) continue;
            touch_tensor(n->src[s], i, false, is_mm && s == 0);
        }
    }
    ResidencyPlanner planner(st.hw);
    st.last_summary = planner.plan(descs);

    // 2. Build deduplicated model specializations using ResidencyPlanner's actual decisions!
    // Also track dominant real (N, calls, n_used) per (op, fmt, K, S) for optional GGML_KFD_V2_DUMP_SPEC.
    struct RealShapeStat {
        std::string op, fmt, role;
        uint32_t K = 0, S = 0, dom_N = 0, n_used = 0, calls = 0;
        uint64_t total_bytes = 0;
        std::unordered_map<uint32_t, uint64_t> n_bytes;
    };
    std::unordered_map<std::string, RealShapeStat> real_stats;
    auto record_real_stat = [&](const char* op, const char* fmt, const char* role,
                                uint32_t K, uint32_t S, uint32_t N, uint32_t n_used) {
        char rk[160];
        std::snprintf(rk, sizeof(rk), "%s|%s|%u|%u", op, fmt, K, S);
        auto& st_ = real_stats[rk];
        st_.op = op; st_.fmt = fmt; st_.role = role; st_.K = K; st_.S = S;
        st_.calls += 1;
        if (n_used > st_.n_used) st_.n_used = n_used;
        const uint64_t nb = uint64_t(N) * uint64_t(S) * (n_used ? uint64_t(n_used) : 1ULL);
        st_.total_bytes += nb;
        st_.n_bytes[N] += nb;
    };

    KfdModelSpec ms("gguf_model", st.hw);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor* n = cgraph->nodes[i];
        if (!n) continue;
        if (n->op == GGML_OP_MUL_MAT && n->src[0]) {
            const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(n->src[0]->type));
            if (fmt[0] != '\0' && n->src[0]->ne[0] > 0 && (n->src[0]->ne[0] % 32 == 0)) {
                const uint64_t raw_s = static_cast<uint64_t>(n->src[0]->nb[1]);
                const uint64_t safe_s = st.hw.safe_row_stride(raw_s, 128);
                const auto it = tidx.find(n->src[0]);
                const MemTier wtier = (it != tidx.end()) ? st.last_summary.plans[it->second].tier : MemTier::StreamCold;
                KfdKernelSpec ks;
                ks.op = "gemv";
                ks.quant_fmt = fmt;
                ks.K = static_cast<uint32_t>(n->src[0]->ne[0]);
                ks.row_stride_b = static_cast<uint32_t>(raw_s);
                static const uint32_t env_waves = []() {
                    const char* e = std::getenv("GGML_KFD_V2_WAVES");
                    int v = e ? std::atoi(e) : 4;
                    return uint32_t((v >= 1 && v <= 8) ? v : 4);
                }();
                ks.tile = env_waves;
                ks.stride_mode = "sr";
                ks.mem_role = (wtier == MemTier::MallPin) ? "MALL_PIN" : "STREAM_COLD";
                if (ks.K <= 16384 && ks.row_stride_b > 0) {
                    ms.add_spec(ks);
                    record_real_stat("gemv", fmt, ks.mem_role.c_str(), ks.K, ks.row_stride_b,
                                     static_cast<uint32_t>(n->src[0]->ne[1]), 0u);
                    if (st.hw.is_alias_hazard_stride(raw_s)) {
                        KfdKernelSpec kpad = ks;
                        kpad.row_stride_b = static_cast<uint32_t>(safe_s);
                        ms.add_spec(kpad);
                    }
                }
            }
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[0]) {
            const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(n->src[0]->type));
            if (fmt[0] != '\0' && n->src[0]->ne[0] > 0 && (n->src[0]->ne[0] % 32 == 0) &&
                n->src[0]->ne[0] <= 16384 && n->src[0]->nb[1] > 0) {
                KfdKernelSpec ks;
                ks.op = "moe_glu";
                ks.quant_fmt = fmt;
                ks.K = static_cast<uint32_t>(n->src[0]->ne[0]);
                ks.row_stride_b = static_cast<uint32_t>(n->src[0]->nb[1]);
                ks.tile = 4;
                ks.stride_mode = "sr";
                ks.mem_role = "STREAM_COLD";
                ms.add_spec(ks);
                const uint32_t n_slots = n->src[2] ? static_cast<uint32_t>(n->src[2]->ne[0]) : 8u;
                record_real_stat("moe_glu", fmt, "STREAM_COLD", ks.K, ks.row_stride_b,
                                 static_cast<uint32_t>(n->src[0]->ne[1]), n_slots);
            }
        } else if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[1]) {
            const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(n->src[1]->type));
            if (fmt[0] != '\0' && n->src[1]->ne[0] > 0 && (n->src[1]->ne[0] % 32 == 0)) {
                KfdKernelSpec ks;
                ks.op = "fa";
                ks.quant_fmt = fmt;
                ks.K = static_cast<uint32_t>(n->src[1]->ne[0]);
                ks.row_stride_b = static_cast<uint32_t>(n->src[1]->nb[1]);
                ks.masked = 0;
                ks.stride_mode = "sr";
                ms.add_dual_residency(ks);
            }
        }
    }
    const uint64_t mk = ms.model_key();
    const bool new_model = (mk != st.last_model_key.load(std::memory_order_relaxed));

    // Optional real-shape spec dump (preserves original model_key() while emitting real N, calls, n_used!).
    static const char* dump_spec_path = std::getenv("GGML_KFD_V2_DUMP_SPEC");
    if (dump_spec_path && dump_spec_path[0] && new_model && !real_stats.empty()) {
        std::ofstream df(dump_spec_path, std::ios::trunc);
        if (df) {
            df << "{\n  \"model_key\": \"" << ms.model_key_hex() << "\",\n"
               << "  \"hw_fingerprint\": \"" << st.hw.fingerprint_hex() << "\",\n"
               << "  \"specs\": [\n";
            size_t idx = 0;
            for (auto& kv : real_stats) {
                auto& rs = kv.second;
                uint64_t best_b = 0;
                for (const auto& nb : rs.n_bytes) {
                    if (nb.second > best_b) { best_b = nb.second; rs.dom_N = nb.first; }
                }
                df << "    {\"op\": \"" << rs.op << "\", \"quant_fmt\": \"" << rs.fmt
                   << "\", \"mem_role\": \"" << rs.role << "\", \"K\": " << rs.K
                   << ", \"N\": " << rs.dom_N << ", \"row_stride_b\": " << rs.S
                   << ", \"n_experts\": 0, \"n_used\": " << rs.n_used
                   << ", \"calls\": " << rs.calls << ", \"total_bytes\": " << rs.total_bytes
                   << ", \"masked\": 0, \"tile\": 4, \"stride_mode\": \"sr\"}"
                   << ((++idx < real_stats.size()) ? "," : "") << "\n";
            }
            df << "  ]\n}\n";
            std::fprintf(stderr, "[kfd-v2] dumped %zu real-N shape specs -> %s (model_key=%s)\n",
                         real_stats.size(), dump_spec_path, ms.model_key_hex().c_str());
        }
    }

    static const bool log_on = (std::getenv("GGML_KFD_V2_LOG") != nullptr);
    if (log_on && new_model) {
        std::fprintf(
            stderr,
            "[kfd-v2] graph_optimize #%llu nodes=%d tensors=%zu model_key=%s specs=%zu "
            "mall_pinned=%llu MiB stream_bypass=%llu MiB alias_4kb=%u\n",
            static_cast<unsigned long long>(opt_n),
            cgraph->n_nodes,
            descs.size(),
            ms.model_key_hex().c_str(),
            ms.specs().size(),
            static_cast<unsigned long long>(st.last_summary.mall_pinned_bytes >> 20),
            static_cast<unsigned long long>(st.last_summary.stream_bypass_bytes >> 20),
            st.last_summary.alias_hazards_fixed);
    }

    if (new_model) {
        st.last_model_key.store(mk, std::memory_order_relaxed);
        if (backend && backend->context) {
            maybe_load_scanned_winners(static_cast<kfd_backend::KfdBackend*>(backend->context));
            maybe_repack_alias_weights(static_cast<kfd_backend::KfdBackend*>(backend->context), cgraph);
        }
        bool need_compile = false;
        {
            std::lock_guard<std::mutex> lock(g_win_mu);
            need_compile = st.loaded_winners_path.empty() && !ms.specs().empty();
        }
        if (need_compile) {
            maybe_compile_and_load_overlay(backend, ms);
        }
    } else if (backend && backend->context && g_has_repack_shadows.load(std::memory_order_acquire)) {
        maybe_repack_alias_weights(static_cast<kfd_backend::KfdBackend*>(backend->context), cgraph);
    }
}

bool bridge_try_dispatch_gemv(void* runtime_ptr,
                              const ggml_tensor* W,
                              const ggml_tensor* X,
                              const ggml_tensor* Y,
                              const void* add_ptr) {
    static const bool enabled = (std::getenv("GGML_KFD_V2_DISPATCH") != nullptr);
    if (!enabled || !runtime_ptr || !W || !X || !Y) return false;
    auto& st = bridge_state();
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (st.loaded_overlay_hsaco.empty()) return false;
    }
    if (X->type != GGML_TYPE_F32 || Y->type != GGML_TYPE_F32) return false;
    if (X->nb[0] != sizeof(float) || Y->nb[0] != sizeof(float)) return false;
    if (W->ne[2] != 1 || W->ne[3] != 1 || X->ne[2] != 1 || X->ne[3] != 1) return false;

    const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(W->type));
    if (fmt[0] == '\0') return false;
    if (W->ne[0] <= 0 || W->ne[0] > 16384 || (W->ne[0] % 32) != 0 ||
        W->ne[1] <= 0 || static_cast<uint64_t>(W->ne[1]) > UINT32_MAX ||
        W->nb[1] <= 0 || static_cast<uint64_t>(W->nb[1]) > 0xfffffu) return false;
    const uint32_t K = static_cast<uint32_t>(W->ne[0]);
    const uint32_t N = static_cast<uint32_t>(W->ne[1]);
    uint32_t stride_b = static_cast<uint32_t>(W->nb[1]);
    uint64_t w_va = reinterpret_cast<uint64_t>(W->data);
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);

    static const bool repack_on = (std::getenv("GGML_KFD_V2_REPACK") != nullptr);
    static const bool log_on = (std::getenv("GGML_KFD_V2_LOG") != nullptr);
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    uint32_t use_waves = 4u;
    uint32_t use_rpw = 1u;
    uint32_t use_coop = 0u;
    KfdRuntime::KernelHandle kh = nullptr;
    uint64_t skey = 0;
    bool hit_fast = false;
    std::string sym_copy;
    std::shared_lock<std::shared_mutex> shadow_lk;
    if (__builtin_expect(repack_on, 0)) {
        shadow_lk = std::shared_lock<std::shared_mutex>(g_shadow_rw);
    }
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (__builtin_expect(repack_on && g_has_repack_shadows.load(std::memory_order_acquire), 0)) {
            auto rit = g_repack_shadows.find(static_cast<uintptr_t>(w_va));
            if (rit != g_repack_shadows.end() && rit->second.rt == rt &&
                rit->second.raw_stride == stride_b && rit->second.n_rows == N &&
                rit->second.type == static_cast<int>(W->type) &&
                rit->second.padded_stride <= 0xfffffu) {
                w_va = rit->second.alloc.va;
                stride_b = static_cast<uint32_t>(rit->second.padded_stride);
            }
        }
        // 1. Zero-alloc O(1) lookup with pre-resolved kernel handle!
        if (K > 0xfffffu || stride_b > 0xfffffu) return false;
        if (__builtin_expect(!g_fast_winners.empty(), 1)) {
            skey = pack_shape_id(v2_fmt_id(static_cast<int>(W->type)), K, stride_b);
            auto it = g_fast_winners.find(skey);
            if (it != g_fast_winners.end()) {
                kh = it->second.kh;
                use_waves = it->second.waves;
                use_rpw = it->second.rpw;
                use_coop = it->second.coop;
                hit_fast = true;
                if (__builtin_expect(log_on || prof_on, 0)) sym_copy = it->second.symbol;
            }
        }
    }
    if (__builtin_expect(hit_fast && g_at_probing.load(std::memory_order_relaxed), 0)) {
        std::lock_guard<std::mutex> at_lock(g_at_mu);
        if (g_at_phase == 1) {
            g_at_live_bytes[skey] += uint64_t(N) * uint64_t(stride_b);
        }
    }
    const char* log_sym = sym_copy.empty() ? nullptr : sym_copy.c_str();
    // 2. Fallback to model overlay symbol
    char sym[160];
    if (__builtin_expect(!kh, 0)) {
        std::snprintf(sym, sizeof(sym), "k2_gemv_%s_stream_cold_k%u_s%u_m0_sr", fmt, K, stride_b);
        kh = rt->find_kernel(sym);
        if (!kh) {
            std::snprintf(sym, sizeof(sym), "k2_gemv_%s_mall_pin_k%u_s%u_m0_sr", fmt, K, stride_b);
            kh = rt->find_kernel(sym);
        }
        static const uint32_t env_waves = []() {
            const char* e = std::getenv("GGML_KFD_V2_WAVES");
            int v = e ? std::atoi(e) : 4;
            return uint32_t((v >= 1 && v <= 8) ? v : 4);
        }();
        use_waves = env_waves;
        log_sym = sym;
    }
    if (!kh) return false;

    struct __attribute__((packed)) GemvArgs {
        uint64_t w;
        uint64_t x;
        uint64_t y;
        uint64_t add_p;
        uint32_t n;
    } args{
        w_va,
        reinterpret_cast<uint64_t>(X->data),
        reinterpret_cast<uint64_t>(Y->data),
        reinterpret_cast<uint64_t>(add_ptr),
        N
    };
    const uint32_t gx = use_coop ? N : ((N + use_waves * use_rpw - 1u) / (use_waves * use_rpw));
    const uint32_t bx = use_waves * 32u;
    const uint64_t rbytes = uint64_t(N) * uint64_t(stride_b);
    if (!v2_launch_prof(rt, kh, gx, 1, 1, bx, 1, 1, &args, sizeof(args), log_sym, rbytes)) return false;
    st.dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(log_on && (st.dispatched_ops.load(std::memory_order_relaxed) == 1 || (st.dispatched_ops.load(std::memory_order_relaxed) % 5000) == 0), 0)) {
        std::fprintf(stderr, "[kfd-v2] live dispatched %llu ops (latest: %s N=%u)\n",
                     static_cast<unsigned long long>(st.dispatched_ops.load(std::memory_order_relaxed)), log_sym ? log_sym : "?", N);
    }
    return true;
}

bool bridge_try_dispatch_swiglu(void* runtime_ptr,
                                const ggml_tensor* Wg,
                                const ggml_tensor* Wu,
                                const ggml_tensor* X,
                                const ggml_tensor* Y) {
    static const bool dispatch_on = (std::getenv("GGML_KFD_V2_DISPATCH") != nullptr);
    static const bool sw_env = (std::getenv("GGML_KFD_V2_SWIGLU") != nullptr);
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    if (!dispatch_on || !(sw_env || g_swiglu_active.load(std::memory_order_acquire)) || !runtime_ptr || !Wg || !Wu || !X || !Y) return false;
    auto& st = bridge_state();
    if (Wg->type != Wu->type || X->type != GGML_TYPE_F32 || Y->type != GGML_TYPE_F32) return false;
    if (Wg->nb[1] != Wu->nb[1] || Wg->ne[0] != Wu->ne[0] || Wg->ne[1] != Wu->ne[1]) return false;
    if (Wg->ne[0] <= 0 || Wg->ne[0] > 16384 || (Wg->ne[0] % 32) != 0 ||
        Wg->ne[1] <= 0 || static_cast<uint64_t>(Wg->ne[1]) > UINT32_MAX ||
        Wg->nb[1] <= 0 || static_cast<uint64_t>(Wg->nb[1]) > 0xfffffu) return false;
    const uint32_t K = static_cast<uint32_t>(Wg->ne[0]);
    const uint32_t N = static_cast<uint32_t>(Wg->ne[1]);
    const uint32_t S = static_cast<uint32_t>(Wg->nb[1]);
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);

    const uint64_t key = pack_shape_id(v2_fmt_id(static_cast<int>(Wg->type)), K, S);
    KfdRuntime::KernelHandle kh = nullptr;
    uint32_t sw_w = 0;
    std::string sym_copy;
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (st.loaded_overlay_hsaco.empty()) return false;
        auto swit = g_swiglu_winners.find(key);
        if (__builtin_expect(swit == g_swiglu_winners.end() || !swit->second.kh, 0)) return false;
        kh = swit->second.kh;
        sw_w = swit->second.waves;
        if (__builtin_expect(prof_on, 0)) sym_copy = swit->second.symbol;
    }
    struct __attribute__((packed)) SwArgs {
        uint64_t wg, wu, x, y;
        uint32_t n;
    } args{
        reinterpret_cast<uint64_t>(Wg->data),
        reinterpret_cast<uint64_t>(Wu->data),
        reinterpret_cast<uint64_t>(X->data),
        reinterpret_cast<uint64_t>(Y->data),
        N
    };
    const uint32_t sw_gx = (sw_w == 1u) ? ((N + 3u) >> 2) : N;
    const uint32_t sw_bx = (sw_w == 1u) ? 128u : (sw_w * 32u);
    const uint64_t sw_bytes = 2ULL * uint64_t(N) * uint64_t(S);
    if (!v2_launch_prof(rt, kh, sw_gx, 1, 1, sw_bx, 1, 1, &args, sizeof(args), sym_copy.c_str(), sw_bytes)) return false;
    st.dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool bridge_try_dispatch_moe_glu_m1(void* runtime_ptr,
                                    const void* ag, const void* au,
                                    const void* x, void* y,
                                    const void* ids, const void* bg, const void* bu,
                                    int ggml_type_id,
                                    uint32_t N, uint32_t K, uint32_t n_slots, uint32_t x_ne1,
                                    uint32_t glu_op, float alpha, float limit,
                                    uint64_t ids_nb0, uint64_t ag_nb1, uint64_t ag_nb2,
                                    uint64_t au_nb2, uint64_t x_nb1,
                                    uint64_t y_nb0, uint64_t y_nb1,
                                    uint64_t bg_nb1, uint64_t bu_nb1) {
    static const bool env_on = (std::getenv("GGML_KFD_V2_MOE") != nullptr) ||
                               (std::getenv("GGML_KFD_V2_MOE_GLU") != nullptr);
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    if (!(env_on || g_moe_glu_active.load(std::memory_order_acquire)) || !runtime_ptr || !ag || !au || !x || !y || !ids ||
        K > 0xfffffu || ag_nb1 > 0xfffffu) return false;
    KfdRuntime::KernelHandle kh = nullptr;
    uint32_t w = 0, rpw = 1;
    std::string sym_copy;
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (g_moe_glu_winners.empty()) return false;
        auto it = g_moe_glu_winners.find(pack_shape_id(v2_fmt_id(ggml_type_id), K, static_cast<uint32_t>(ag_nb1)));
        if (__builtin_expect(it == g_moe_glu_winners.end() || !it->second.kh, 0)) return false;
        kh = it->second.kh;
        w = it->second.waves;
        rpw = std::max(1u, it->second.rpw);
        if (__builtin_expect(prof_on, 0)) sym_copy = it->second.symbol;
    }
    struct __attribute__((packed)) Args {
        uint64_t ag, au, x, y, ids, bg, bu;
        uint32_t N, n_slots, x_ne1, glu_op;
        float alpha, limit;
        uint64_t ids_nb0, ag_nb2, au_nb2, x_nb1, y_nb0, y_nb1, bg_nb1, bu_nb1;
    } args{
        reinterpret_cast<uint64_t>(ag), reinterpret_cast<uint64_t>(au),
        reinterpret_cast<uint64_t>(x), reinterpret_cast<uint64_t>(y),
        reinterpret_cast<uint64_t>(ids), reinterpret_cast<uint64_t>(bg),
        reinterpret_cast<uint64_t>(bu),
        N, n_slots, x_ne1, glu_op, alpha, limit,
        ids_nb0, ag_nb2, au_nb2, x_nb1, y_nb0, y_nb1, bg_nb1, bu_nb1
    };
    const uint32_t gx = (N + w * rpw - 1u) / (w * rpw);
    if (!v2_launch_prof(static_cast<KfdRuntime*>(runtime_ptr), kh, gx, n_slots, 1, w * 32u, 1, 1, &args, sizeof(args),
                        sym_copy.c_str(), 2ULL * uint64_t(N) * uint64_t(n_slots) * ag_nb1)) {
        return false;
    }
    bridge_state().dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool bridge_try_dispatch_moe_down_m1(void* runtime_ptr,
                                     const void* as, const void* x,
                                     const void* probs, void* y,
                                     const void* ids, const void* bd, const void* sa,
                                     int ggml_type_id,
                                     uint32_t N, uint32_t K, uint32_t n_slots,
                                     uint32_t x_ne1, uint32_t sa_m,
                                     uint64_t ids_nb0, uint64_t as_nb1, uint64_t as_nb2,
                                     uint64_t x_nb1, uint64_t y_nb0,
                                     uint64_t bd_nb1, uint64_t sa_nb0, uint64_t sa_nb1) {
    static const bool env_on = (std::getenv("GGML_KFD_V2_MOE") != nullptr) ||
                               (std::getenv("GGML_KFD_V2_MOE_DOWN") != nullptr);
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    if (!(env_on || g_moe_down_active.load(std::memory_order_acquire)) || !runtime_ptr || !as || !x || !probs || !y || !ids ||
        K > 0xfffffu || as_nb1 > 0xfffffu) return false;
    KfdRuntime::KernelHandle kh = nullptr;
    uint32_t w = 0, rpw = 1;
    std::string sym_copy;
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (g_moe_down_winners.empty()) return false;
        auto it = g_moe_down_winners.find(pack_shape_id(v2_fmt_id(ggml_type_id), K, static_cast<uint32_t>(as_nb1)));
        if (__builtin_expect(it == g_moe_down_winners.end() || !it->second.kh, 0)) return false;
        kh = it->second.kh;
        w = it->second.waves;
        rpw = std::max(1u, it->second.rpw);
        if (__builtin_expect(prof_on, 0)) sym_copy = it->second.symbol;
    }
    struct __attribute__((packed)) Args {
        uint64_t as, x, probs, y, ids, bd, sa;
        uint32_t N, n_slots, x_ne1, sa_m;
        uint64_t ids_nb0, as_nb2, x_nb1, y_nb0, bd_nb1, sa_nb0, sa_nb1;
    } args{
        reinterpret_cast<uint64_t>(as), reinterpret_cast<uint64_t>(x),
        reinterpret_cast<uint64_t>(probs), reinterpret_cast<uint64_t>(y),
        reinterpret_cast<uint64_t>(ids), reinterpret_cast<uint64_t>(bd),
        reinterpret_cast<uint64_t>(sa),
        N, n_slots, x_ne1, sa_m,
        ids_nb0, as_nb2, x_nb1, y_nb0, bd_nb1, sa_nb0, sa_nb1
    };
    const uint32_t gx = (N + w * rpw - 1u) / (w * rpw);
    if (!v2_launch_prof(static_cast<KfdRuntime*>(runtime_ptr), kh, gx, 1, 1, w * 32u, 1, 1, &args, sizeof(args),
                        sym_copy.c_str(), uint64_t(N) * uint64_t(n_slots) * as_nb1)) {
        return false;
    }
    bridge_state().dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    return true;
}

static KfdRuntime::KernelHandle g_rms_1024_kh = nullptr;
static KfdRuntime::KernelHandle g_rms_w8_kh = nullptr;
static bool g_elem_hsaco_tried = false;

static void maybe_load_elem_hsaco(KfdRuntime* rt) {
    static const bool enabled = (std::getenv("GGML_KFD_V2_ELEM") != nullptr);
    if (!enabled || !rt || g_elem_hsaco_tried) return;
    g_elem_hsaco_tried = true;
    const char* ep = std::getenv("GGML_KFD_V2_ELEM_HSACO");
    const char* path = (ep && ep[0]) ? ep : "/tmp/kfd-v2-elem-cache/decode_ops.hsaco";
    if (rt->load_hsaco(path)) {
        g_rms_1024_kh = rt->find_kernel("k2_rms_norm_mul_1024");
        g_rms_w8_kh = rt->find_kernel("k2_rms_norm_mul_w8");
        std::fprintf(stderr, "[kfd-v2] loaded decode_ops from %s (1024=%d w8=%d)\n",
                     path, int(g_rms_1024_kh != nullptr), int(g_rms_w8_kh != nullptr));
    }
}

bool bridge_try_dispatch_rms_norm(void* runtime_ptr,
                                  const void* x, const void* w, void* y,
                                  uint32_t cols, uint32_t rows,
                                  float eps, float inv_cols,
                                  uint64_t x_nb1, uint64_t y_nb1) {
    static const bool enabled = (std::getenv("GGML_KFD_V2_ELEM") != nullptr);
    if (!enabled || !runtime_ptr || !x || !w || !y) return false;
    if ((cols & 3u) != 0u || rows == 0u) return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (__builtin_expect(!g_elem_hsaco_tried, 0)) maybe_load_elem_hsaco(rt);
    const bool use_1024 = (cols == 1024u) && g_rms_1024_kh != nullptr;
    KfdRuntime::KernelHandle kh = use_1024 ? g_rms_1024_kh : g_rms_w8_kh;
    if (__builtin_expect(!kh, 0)) return false;
    struct __attribute__((packed)) RmsArgs {
        uint64_t x, w, y;
        uint32_t cols, rows;
        float eps, inv_cols;
        uint64_t x_nb1, y_nb1;
    } args{
        reinterpret_cast<uint64_t>(x),
        reinterpret_cast<uint64_t>(w),
        reinterpret_cast<uint64_t>(y),
        cols, rows, eps, inv_cols, x_nb1, y_nb1
    };
    if (!v2_launch_prof(rt, kh, rows, 1, 1, 256u, 1, 1, &args, sizeof(args),
                        use_1024 ? "k2_rms_norm_mul_1024" : "k2_rms_norm_mul_w8",
                        uint64_t(rows) * uint64_t(cols) * 8ULL)) return false;
    bridge_state().dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool bridge_try_dispatch_mm(void* runtime_ptr,
                            const ggml_tensor* W,
                            const ggml_tensor* X,
                            const ggml_tensor* Y) {
    static const bool enabled = (std::getenv("GGML_KFD_V2_MM") != nullptr);
    if (!enabled || !runtime_ptr || !W || !X || !Y) return false;
    auto& st = bridge_state();
    {
        std::lock_guard<std::mutex> lock(g_win_mu);
        if (st.loaded_overlay_hsaco.empty()) return false;
    }
    if (X->type != GGML_TYPE_F32 || Y->type != GGML_TYPE_F32) return false;
    if (X->nb[0] != sizeof(float) || Y->nb[0] != sizeof(float)) return false;
    if (W->ne[0] <= 0 || W->ne[0] > 16384 || (W->ne[0] % 32) != 0 ||
        W->ne[1] <= 0 || static_cast<uint64_t>(W->ne[1]) > UINT32_MAX ||
        X->ne[1] < 2 || X->ne[1] > 8 ||
        W->nb[1] <= 0 || static_cast<uint64_t>(W->nb[1]) > 0xfffffu) return false;
    const uint32_t K = static_cast<uint32_t>(W->ne[0]);
    const uint32_t N = static_cast<uint32_t>(W->ne[1]);
    const uint32_t M = static_cast<uint32_t>(X->ne[1]);
    const uint32_t S = static_cast<uint32_t>(W->nb[1]);
    if (X->ne[0] != static_cast<int64_t>(K) || Y->ne[0] != static_cast<int64_t>(N) || Y->ne[1] != static_cast<int64_t>(M)) return false;
    if (W->ne[2] != 1 || W->ne[3] != 1 || X->ne[2] != 1 || X->ne[3] != 1) return false;
    const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(W->type));
    if (fmt[0] == '\0') return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    const uint64_t key = pack_shape_id(v2_fmt_id(static_cast<int>(W->type)), K, S);
    KfdRuntime::KernelHandle kh = nullptr;
    bool found = false;
    {
        std::lock_guard<std::mutex> mm4_lock(g_mm4_mu);
        auto it = g_mm4_handles.find(key);
        if (it != g_mm4_handles.end()) {
            kh = it->second;
            found = true;
        }
    }
    if (!found) {
        char sym[160];
        std::snprintf(sym, sizeof(sym), "k2s_mm4_%s_stream_dlc_k%u_s%u_w4", fmt, K, S);
        kh = rt->find_kernel(sym);
        std::lock_guard<std::mutex> mm4_lock(g_mm4_mu);
        g_mm4_handles[key] = kh;
    }
    if (!kh) return false;
    struct __attribute__((packed)) MmArgs {
        uint64_t w, x, y;
        uint32_t N, M;
        uint64_t x_nb1, y_nb1;
    } args{
        reinterpret_cast<uint64_t>(W->data),
        reinterpret_cast<uint64_t>(X->data),
        reinterpret_cast<uint64_t>(Y->data),
        N, M,
        static_cast<uint64_t>(X->nb[1]),
        static_cast<uint64_t>(Y->nb[1])
    };
    const uint32_t gx = (N + 3u) >> 2;
    const uint32_t gy = (M + 3u) >> 2;
    if (!rt->launch_handle(kh, gx, gy, 1, 128u, 1, 1, &args, sizeof(args))) return false;
    st.dispatched_ops.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool bridge_autotune_probing() noexcept {
    // Only pause PM4 replay for GGML_KFD_V2_PROF=1! AUTOTUNE=1 KEEPS PM4 replay ON
    // (invalidating via bridge_autotune_gen() on mode switch) so it measures TRUE
    // bubble-free GPU ms/tok instead of 14.5 ms CPU graph-building overhead!
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    return __builtin_expect(prof_on && !g_prof_dumped, 0);
}

uint64_t bridge_autotune_gen() noexcept {
    return g_at_gen.load(std::memory_order_acquire);
}

void bridge_autotune_begin_graph(void* runtime_ptr, const ggml_cgraph* cgraph) {
    static const bool prof_on = (std::getenv("GGML_KFD_V2_PROF") != nullptr);
    if (__builtin_expect(prof_on && !g_prof_dumped && cgraph && is_decode_m1_graph(cgraph), 0)) {
        ++g_prof_graph;
        g_prof_active = (g_prof_graph == 6);
        if (g_prof_active) g_prof_recs.clear();
    }
    static const bool enabled = (std::getenv("GGML_KFD_V2_AUTOTUNE") != nullptr) &&
                                (std::getenv("GGML_KFD_V2_DISPATCH") != nullptr);
    g_at_graph_active = false;
    if (!enabled || __builtin_expect(g_at_done.load(std::memory_order_acquire), 1) || !runtime_ptr || !cgraph) return;
    if (!is_decode_m1_graph(cgraph)) return;

    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    std::lock_guard<std::mutex> at_lock(g_at_mu);
    if (g_at_done.load(std::memory_order_relaxed)) return;
    {
        std::lock_guard<std::mutex> win_lock(g_win_mu);
        if (!g_winners_loaded || g_fast_winners.empty()) return;
        if (!g_at_inited) {
            g_at_inited = true;
            if (try_load_autotune_cache_locked(rt)) return;
            if (v2_autotune_readonly()) {
                g_at_done.store(true, std::memory_order_release);
                g_at_probing.store(false, std::memory_order_release);
                return;
            }
            const auto base_tbl = g_fast_winners;
            const auto mall_tbl = build_role_table(rt, base_tbl, "mall_pin");
            const auto dlc_tbl = build_role_table(rt, base_tbl, "stream_dlc");
            const auto stream_tbl = build_role_table(rt, base_tbl, "stream_cold");
            const bool has_dlc = [&]() {
                for (const auto& kv : dlc_tbl) {
                    if (kv.second.symbol.find("_stream_dlc_") != std::string::npos) return true;
                }
                return false;
            }();
            const bool has_sw = !g_swiglu_winners.empty();
            auto add_modes = [&](const char* name, const std::unordered_map<uint64_t, ScannedWinner>& tbl) {
                g_at_modes.push_back(AutotuneMode{name, tbl, false, 0, {}, 1e12});
                if (has_sw) {
                    g_at_modes.push_back(AutotuneMode{std::string(name) + "+swiglu", tbl, true, 0, {}, 1e12});
                }
            };
            add_modes("base", base_tbl);
            add_modes("mall_pin", mall_tbl);
            if (has_dlc) add_modes("stream_dlc", dlc_tbl);
            add_modes("stream_cold", stream_tbl);
            g_at_rt = rt;
            g_at_phase = 1;
            g_at_live_bytes.clear();
            g_at_flips.clear();
            g_at_flip_idx = 0;
            g_at_flip_samples.clear();
            g_at_warmup_left = 3;
            g_at_mode_idx = 0;
            g_at_mode_skip = 2; // 1 capture + 1 warm replay
            g_at_probing.store(true, std::memory_order_release);
            apply_autotune_mode_locked(g_at_modes[0]);
            g_at_gen.fetch_add(1, std::memory_order_release);
        }
    }
    if (g_at_warmup_left > 0) {
        --g_at_warmup_left;
        return;
    }
    g_at_graph_active = true;
    g_at_t0 = std::chrono::steady_clock::now();
}

void bridge_autotune_end_graph(bool graph_ok) {
    if (__builtin_expect(!graph_ok, 0)) {
        g_at_graph_active = false;
        if (g_prof_active) {
            g_prof_active = false;
            g_prof_recs.clear();
        }
        return;
    }
    if (__builtin_expect(g_prof_active && !g_prof_dumped, 0)) {
        g_prof_active = false;
        g_prof_dumped = true;
        if (g_prof_rt && g_prof_ts.va && !g_prof_recs.empty()) {
            g_prof_rt->finish();
            const uint64_t* tsp = static_cast<const uint64_t*>(g_prof_rt->address(g_prof_ts));
            struct Agg { double us = 0; uint64_t bytes = 0; uint32_t calls = 0; };
            std::unordered_map<std::string, Agg> agg;
            double total_us = 0.0;
            uint64_t total_b = 0;
            for (const auto& r : g_prof_recs) {
                const uint64_t t0 = tsp[r.slot * 2u], t1 = tsp[r.slot * 2u + 1u];
                const double us = double(t1 - t0) * 0.01;
                auto& a = agg[r.name];
                a.us += us; a.bytes += r.bytes; a.calls += 1;
                total_us += us; total_b += r.bytes;
            }
            std::vector<std::pair<std::string, Agg>> rows(agg.begin(), agg.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b){ return a.second.us > b.second.us; });
            std::fprintf(stderr, "=== [kfd-v2-prof] %zu launches, total=%.3f ms, %.1f MB (%.1f GB/s avg) ===\n",
                         g_prof_recs.size(), total_us / 1000.0, double(total_b) / 1e6,
                         total_us > 0 ? (double(total_b) / 1e9) / (total_us / 1e6) : 0.0);
            for (const auto& kv : rows) {
                const auto& a = kv.second;
                const double gbs = a.us > 0 ? (double(a.bytes) / 1e9) / (a.us / 1e6) : 0.0;
                std::fprintf(stderr, "  %6.3f ms (%4.1f%%) %4u calls %6.2f us/c %6.1f MB %6.1f GB/s  %s\n",
                             a.us / 1000.0, 100.0 * a.us / std::max(1.0, total_us), a.calls,
                             a.us / a.calls, double(a.bytes) / 1e6, gbs, kv.first.c_str());
            }
        }
    }
    if (__builtin_expect(!g_at_graph_active, 1)) return;
    g_at_graph_active = false;
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - g_at_t0).count();
    std::lock_guard<std::mutex> at_lock(g_at_mu);
    if (g_at_done.load(std::memory_order_relaxed)) return;
    if (g_at_mode_skip > 0) {
        --g_at_mode_skip;
        return;
    }
    std::lock_guard<std::mutex> win_lock(g_win_mu);
    if (g_at_phase == 1 || g_at_phase == 12) {
        if (g_at_mode_idx >= g_at_modes.size()) return;
        auto& m = g_at_modes[g_at_mode_idx];
        m.samples_ms.push_back(ms);
        if (static_cast<int>(m.samples_ms.size()) < kAtSamplesPerMode) return;

        std::sort(m.samples_ms.begin(), m.samples_ms.end());
        m.median_ms = m.samples_ms[m.samples_ms.size() / 2];
        std::fprintf(stderr, "[kfd-v2-autotune] %s model=%s cfg=%-24s -> %.3f ms/tok (%.2f t/s)\n",
                     (g_at_phase == 12) ? "P1b" : "P1", g_loaded_model_key.c_str(), m.label.c_str(), m.median_ms,
                     m.median_ms > 0.0 ? (1000.0 / m.median_ms) : 0.0);

        ++g_at_mode_idx;
        if (g_at_mode_idx < g_at_modes.size()) {
            g_at_mode_skip = 2; // 1 capture + 1 warm replay
            apply_autotune_mode_locked(g_at_modes[g_at_mode_idx]);
            g_at_gen.fetch_add(1, std::memory_order_release);
            return;
        }
        size_t best_i = 0;
        for (size_t i = 1; i < g_at_modes.size(); ++i) {
            if (g_at_modes[i].median_ms < g_at_modes[best_i].median_ms) best_i = i;
        }
        const auto& best = g_at_modes[best_i];
        apply_autotune_mode_locked(best);
        g_at_gen.fetch_add(1, std::memory_order_release);
        g_at_best_label = best.label;
        g_at_best_ms = best.median_ms;
        g_at_modes.clear();

        // Phase 1b: decouple MOE_GLU and MOE_DOWN on the winning role+swiglu!
        if (g_at_phase == 1 && (!g_moe_glu_winners.empty() || !g_moe_down_winners.empty())) {
            const auto wt = g_fast_winners;
            const bool sw_w = g_swiglu_active.load(std::memory_order_relaxed);
            g_at_modes.push_back(AutotuneMode{g_at_best_label, wt, sw_w, 0, {}, 1e12});
            if (!g_moe_glu_winners.empty()) {
                g_at_modes.push_back(AutotuneMode{g_at_best_label + "+moe_g", wt, sw_w, 1, {}, 1e12});
            }
            if (!g_moe_down_winners.empty()) {
                g_at_modes.push_back(AutotuneMode{g_at_best_label + "+moe_d", wt, sw_w, 2, {}, 1e12});
            }
            if (!g_moe_glu_winners.empty() && !g_moe_down_winners.empty()) {
                g_at_modes.push_back(AutotuneMode{g_at_best_label + "+moe_gd", wt, sw_w, 3, {}, 1e12});
            }
            if (g_at_modes.size() > 1) {
                g_at_phase = 12; // Phase 1b: decoupled MoE sweep
                g_at_mode_idx = 0;
                g_at_mode_skip = 2;
                apply_autotune_mode_locked(g_at_modes[0]);
                g_at_gen.fetch_add(1, std::memory_order_release);
                return;
            }
            g_at_modes.clear();
        }

        // Build Phase-2 per-shape live role-flip queue (sorted by live bytes descending!)
        std::vector<std::pair<uint64_t, uint64_t>> live(g_at_live_bytes.begin(), g_at_live_bytes.end());
        std::sort(live.begin(), live.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
        g_at_flips.push_back(RoleFlipCand{}); // index 0 = Phase-2 baseline re-measure
        for (const auto& lv : live) {
            auto it = g_fast_winners.find(lv.first);
            if (it == g_fast_winners.end() || !g_at_rt) continue;
            for (const char* alt_role : {"mall_pin", "stream_dlc", "stream_cold"}) {
                std::string opp = replace_role_sym(it->second.symbol, alt_role);
                if (opp.empty() || opp == it->second.symbol) continue;
                auto okh = g_at_rt->find_kernel(opp.c_str());
                if (!okh) continue;
                g_at_flips.push_back(RoleFlipCand{lv.first, it->second.symbol, it->second.kh, std::move(opp), okh});
            }
        }
        if (g_at_flips.size() > 1) {
            g_at_phase = 2;
            g_at_flip_idx = 0;
            g_at_flip_samples.clear();
            g_at_mode_skip = 2;
            return;
        }
    } else {
        if (g_at_flip_idx >= g_at_flips.size()) return;
        g_at_flip_samples.push_back(ms);
        if (static_cast<int>(g_at_flip_samples.size()) < kAtSamplesPerFlip) return;
        std::sort(g_at_flip_samples.begin(), g_at_flip_samples.end());
        const double med = g_at_flip_samples[g_at_flip_samples.size() / 2];
        g_at_flip_samples.clear();
        auto& fc = g_at_flips[g_at_flip_idx];
        if (fc.key == 0) {
            g_at_best_ms = med;
            std::fprintf(stderr, "[kfd-v2-autotune] P2 base=%s -> %.3f ms/tok (%.2f t/s)\n",
                         g_at_best_label.c_str(), med, med > 0.0 ? (1000.0 / med) : 0.0);
        } else {
            const bool keep = (med < g_at_best_ms - 0.015);
            std::fprintf(stderr, "[kfd-v2-autotune] P2 flip %-48s -> %.3f ms/tok (%.2f t/s)%s\n",
                         fc.opp_sym.c_str(), med, med > 0.0 ? (1000.0 / med) : 0.0, keep ? " *KEEP*" : "");
            auto it = g_fast_winners.find(fc.key);
            if (keep) {
                g_at_best_ms = med;
            } else if (it != g_fast_winners.end()) {
                it->second.symbol = fc.orig_sym;
                it->second.kh = fc.orig_kh;
            }
        }
        ++g_at_flip_idx;
        if (g_at_flip_idx < g_at_flips.size()) {
            auto& nxt = g_at_flips[g_at_flip_idx];
            auto it = g_fast_winners.find(nxt.key);
            if (it != g_fast_winners.end()) {
                // Capture current winning symbol/handle (in case a previous flip for this key was kept!)
                nxt.orig_sym = it->second.symbol;
                nxt.orig_kh = it->second.kh;
                it->second.symbol = nxt.opp_sym;
                it->second.kh = nxt.opp_kh;
            }
            g_at_gen.fetch_add(1, std::memory_order_release);
            g_at_mode_skip = 2;
            return;
        }
        g_at_flips.clear();
        g_at_live_bytes.clear();
        g_at_gen.fetch_add(1, std::memory_order_release);
    }

    save_autotune_cache_final_locked();
    std::fprintf(stderr, "[kfd-v2-autotune] WINNER model=%s cfg=%s swiglu=%d moe_glu=%d moe_down=%d (%.3f ms/tok = %.2f t/s) saved -> %s\n",
                 g_loaded_model_key.c_str(), g_at_best_label.c_str(),
                 int(g_swiglu_active.load(std::memory_order_relaxed)),
                 int(g_moe_glu_active.load(std::memory_order_relaxed)),
                 int(g_moe_down_active.load(std::memory_order_relaxed)),
                 g_at_best_ms, g_at_best_ms > 0.0 ? (1000.0 / g_at_best_ms) : 0.0,
                 autotune_cache_path_locked().c_str());
    g_at_done.store(true, std::memory_order_release);
    g_at_probing.store(false, std::memory_order_release);
}

// ============================================================================
// Dynamic kfd-v2 prefill overlay loader & O(1) GPU-autotuned dispatch
// (GGML_KFD_V2_PREFILL_HSACO=/path/to/prefill_v2_overlay_*.hsaco)
// ============================================================================
namespace {

constexpr int kPfGrp[4] = {8, 12, 16, 20};
constexpr const char* kPfKoff[2] = {"none", "m7"};
constexpr const char* kPfWmmaFmt[4] = {"f16", "bf16", "q8_0", "mxfp4"};
constexpr const char* kPfHcFmt[2] = {"q8_0", "bf16"};
constexpr const char* kPfSlc[3] = {"auto", "cached", "slc"};

struct PrefillOverlay {
    std::mutex mu;
    bool tried = false;
    bool loaded = false;
    KfdRuntime::KernelHandle wmma[4][4][2] = {}; // [fmt][grp_idx][koff_idx]
    KfdRuntime::KernelHandle hc_pre[2][2] = {};  // [fmt][tt_idx]
    KfdRuntime::KernelHandle hc_post[3][3] = {}; // [slc][nt_pad]
    KfdRuntime::KernelHandle moe_glu[2][2] = {}; // [koff][sb]
    KfdRuntime::KernelHandle moe_dn[2][2] = {};  // [koff][sb]
};
static PrefillOverlay g_pf;

static bool ensure_prefill_overlay(KfdRuntime* rt) {
    if (!rt) return false;
    const char* env_hsaco = kfd_config().v2_prefill_hsaco;
    if (!env_hsaco || !env_hsaco[0]) return false;
    if (__builtin_expect(g_pf.tried, 1)) return g_pf.loaded;
    std::lock_guard<std::mutex> lk(g_pf.mu);
    if (g_pf.tried) return g_pf.loaded;
    g_pf.tried = true;
    if (!rt->load_hsaco(env_hsaco)) {
        std::fprintf(stderr, "[kfd-v2-prefill] failed to load %s\n", env_hsaco);
        return false;
    }
    int n_found = 0;
    char sym[96];
    for (int f = 0; f < 4; ++f) {
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 2; ++k) {
                std::snprintf(sym, sizeof(sym), "k2p_wmma128x256_dba64_%s_g%d_%s",
                              kPfWmmaFmt[f], kPfGrp[g], kPfKoff[k]);
                g_pf.wmma[f][g][k] = rt->find_kernel(sym);
                if (g_pf.wmma[f][g][k]) ++n_found;
            }
        }
    }
    for (int f = 0; f < 2; ++f) {
        for (int t = 0; t < 2; ++t) {
            std::snprintf(sym, sizeof(sym), "k2p_hc_pre_%s_tt%d_auto", kPfHcFmt[f], t + 1);
            g_pf.hc_pre[f][t] = rt->find_kernel(sym);
            if (g_pf.hc_pre[f][t]) ++n_found;
        }
    }
    for (int s = 0; s < 3; ++s) {
        for (int p = 0; p < 3; ++p) {
            std::snprintf(sym, sizeof(sym), "k2p_hc_post_pack_%s_p%s", kPfSlc[s], kPfSlc[p]);
            g_pf.hc_post[s][p] = rt->find_kernel(sym);
            if (g_pf.hc_post[s][p]) ++n_found;
        }
    }
    static constexpr const char* kMoeKoff[2] = {"none", "exp11"};
    for (int ko = 0; ko < 2; ++ko) {
        for (int sb = 0; sb < 2; ++sb) {
            std::snprintf(sym, sizeof(sym), "k2p_moe128_glu_db64_q8_0_%s_sb%d", kMoeKoff[ko], sb);
            g_pf.moe_glu[ko][sb] = rt->find_kernel(sym);
            if (g_pf.moe_glu[ko][sb]) ++n_found;
            std::snprintf(sym, sizeof(sym), "k2p_moe128_down_db64_q8_0_%s_sb%d", kMoeKoff[ko], sb);
            g_pf.moe_dn[ko][sb] = rt->find_kernel(sym);
            if (g_pf.moe_dn[ko][sb]) ++n_found;
        }
    }
    g_pf.loaded = (n_found > 0);
    std::fprintf(stderr, "[kfd-v2-prefill] loaded %d/53 dynamic kernels from %s\n", n_found, env_hsaco);
    return g_pf.loaded;
}

} // namespace

bool bridge_try_dispatch_wmma_dba64(void* runtime_ptr,
                                    void* ts_alloc_ptr,
                                    int ggml_type_id,
                                    bool is_bf16_eff,
                                    const void* a_ptr, const void* b_ptr, void* c_ptr,
                                    uint32_t n, uint32_t m, uint32_t k,
                                    uint32_t batch2, uint32_t r2, uint32_t r3, uint32_t n_tiles,
                                    uint64_t a_nb1, uint64_t a_nb2, uint64_t a_nb3,
                                    uint64_t b_nb1, uint64_t b_nb2, uint64_t b_nb3,
                                    uint64_t c_nb0, uint64_t c_nb1, uint64_t c_nb2, uint64_t c_nb3,
                                    const void* sa_ptr,
                                    uint32_t gx, uint32_t bz) {
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!ensure_prefill_overlay(rt)) return false;
    if (((n & 127u) != 0u) || ((m & 255u) != 0u) || ((k & 63u) != 0u) || k < 128u) return false;
    if (((reinterpret_cast<uintptr_t>(b_ptr) | b_nb1) & 15u) != 0ULL) return false;
    int fmt_idx = -1;
    if (ggml_type_id == GGML_TYPE_F16 && !is_bf16_eff) fmt_idx = 0;
    else if (ggml_type_id == GGML_TYPE_BF16 || is_bf16_eff) fmt_idx = 1;
    else if (ggml_type_id == GGML_TYPE_Q8_0) fmt_idx = 2;
    else if (ggml_type_id == GGML_TYPE_MXFP4) fmt_idx = 3;
    else return false;
    if (fmt_idx < 2 && ((reinterpret_cast<uintptr_t>(a_ptr) | a_nb1) & 15u) != 0ULL) return false;

    KfdRuntime::KernelHandle cands[8];
    bool any = false;
    for (int i = 0; i < 8; ++i) {
        cands[i] = g_pf.wmma[fmt_idx][i >> 1][i & 1];
        if (cands[i]) any = true;
    }
    if (!any) return false;

    struct WmmaArgs {
        const void* a; const void* b; void* c;
        uint32_t n, m, k, batch2, r2, r3, n_tiles;
        uint64_t a_nb1, a_nb2, a_nb3;
        uint64_t b_nb1, b_nb2, b_nb3;
        uint64_t c_nb0, c_nb1, c_nb2, c_nb3;
        const void* sa;
    };
    const WmmaArgs wa{
        a_ptr, b_ptr, c_ptr,
        n, m, k, batch2, r2, r3, n_tiles,
        a_nb1, a_nb2, a_nb3,
        b_nb1, b_nb2, b_nb3,
        c_nb0, c_nb1, c_nb2, c_nb3,
        sa_ptr,
    };

    if (const char* ov = std::getenv("GGML_KFD_V2_WMMA_AUX_SFX"); ov && ov[0]) {
        char sym_ov[128];
        const char* ko = (fmt_idx < 2) ? "m7" : "none";
        std::snprintf(sym_ov, sizeof(sym_ov), "k2p_wmma128x256_dba64_%s_g16_%s_%s",
                      kPfWmmaFmt[fmt_idx], ko, ov);
        KfdRuntime::KernelHandle kh = rt->find_kernel(sym_ov);
        if (kh) return rt->launch_handle(kh, gx, 1, bz, 256, 1, 1, &wa, sizeof(wa));
    }
    const int def_idx = (fmt_idx < 2) ? (2 * 2 + 1) : (2 * 2 + 0); // grp=16, m7 for fp16/bf16, none for quant
    const kfd_backend::KfdTuneKey key{
        kfd_backend::TUNE_V2_WMMA_CFG, static_cast<uint32_t>(fmt_idx), m, n, k};
    int sel = def_idx;
    if (!kfd_backend::KfdAutotuneCache::instance().lookup(key, sel) || sel < 0 || sel >= 8 || !cands[sel]) {
        if (kfd_backend::kfd_autotune_probing() && ts_alloc_ptr) {
            auto* ts = static_cast<KfdAllocation*>(ts_alloc_ptr);
            const int win = kfd_backend::kfd_autotune_probe_multi(
                *rt, *ts, key, 8, def_idx,
                [&](int ci) {
                    if (!cands[ci]) return false;
                    return rt->launch_handle(cands[ci], gx, 1, bz, 256, 1, 1, &wa, sizeof(wa));
                });
            if (win >= 0) {
                std::fprintf(stderr, "[kfd-v2-prefill] WMMA_CFG fmt=%s m=%u n=%u k=%u -> g%d_%s\n",
                             kPfWmmaFmt[fmt_idx], m, n, k, kPfGrp[win >> 1], kPfKoff[win & 1]);
                return true;
            }
            return false;
        }
        sel = def_idx;
    }
    if (!cands[sel]) return false;
    return rt->launch_handle(cands[sel], gx, 1, bz, 256, 1, 1, &wa, sizeof(wa));
}

bool bridge_try_dispatch_hc_pre_pack(void* runtime_ptr,
                                     void* ts_alloc_ptr,
                                     int ggml_type_id,
                                     const void* w_up, const void* lo, const void* x_hc,
                                     void* dst, void* pad_bf16, void* pad_f16,
                                     uint32_t n_embd, uint32_t nt, float scale,
                                     uint64_t w_nb1, uint64_t lo_nb1, uint64_t x_nb1, uint64_t x_nb2,
                                     uint64_t d_nb1, uint64_t pad_bf16_nb1, uint64_t pad_f16_nb1) {
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!ensure_prefill_overlay(rt)) return false;
    const int fmt_idx = (ggml_type_id == GGML_TYPE_Q8_0) ? 0 : (ggml_type_id == GGML_TYPE_BF16 ? 1 : -1);
    if (fmt_idx < 0 || nt < 2u) return false;
    KfdRuntime::KernelHandle kh0 = g_pf.hc_pre[fmt_idx][0];
    KfdRuntime::KernelHandle kh1 = g_pf.hc_pre[fmt_idx][1];
    if (!kh0 && !kh1) return false;

    struct HcPreArgs {
        const void* w_up; const void* lo; const void* x_hc;
        void* dst; void* pad_bf16; void* pad_f16;
        uint32_t n_embd, nt; float scale;
        uint64_t w_nb1, lo_nb1, x_nb1, x_nb2;
        uint64_t d_nb1, pad_bf16_nb1, pad_f16_nb1;
    };
    const HcPreArgs fa{
        w_up, lo, x_hc, dst, pad_bf16, pad_f16,
        n_embd, nt, scale, w_nb1, lo_nb1, x_nb1, x_nb2,
        d_nb1, pad_bf16_nb1, pad_f16_nb1,
    };
    const uint32_t mt = (n_embd + 63u) / 64u;
    const uint32_t g0 = mt * ((nt + 31u) / 32u);
    const uint32_t g1 = mt * ((nt + 63u) / 64u);
    const int def_idx = (nt >= 64u && kh1) ? 1 : 0;
    const kfd_backend::KfdTuneKey key{
        kfd_backend::TUNE_V2_HC_PRE_TT, static_cast<uint32_t>(fmt_idx), nt, n_embd, 4u};
    int sel = def_idx;
    if (!kfd_backend::KfdAutotuneCache::instance().lookup(key, sel) || sel < 0 || sel > 1) {
        if (kfd_backend::kfd_autotune_probing() && ts_alloc_ptr && kh0 && kh1 && nt >= 32u) {
            auto* ts = static_cast<KfdAllocation*>(ts_alloc_ptr);
            const int win = kfd_backend::kfd_autotune_probe_multi(
                *rt, *ts, key, 2, 0,
                [&](int ci) {
                    return rt->launch_handle(ci == 1 ? kh1 : kh0, ci == 1 ? g1 : g0, 1, 1, 256, 1, 1, &fa, sizeof(fa));
                });
            if (win >= 0) {
                std::fprintf(stderr, "[kfd-v2-prefill] HC_PRE_TT fmt=%s nt=%u n_embd=%u -> tt%d\n",
                             kPfHcFmt[fmt_idx], nt, n_embd, win + 1);
                return true;
            }
            return false;
        }
        sel = def_idx;
    }
    KfdRuntime::KernelHandle kh = (sel == 1 && kh1) ? kh1 : kh0;
    const uint32_t gx = (kh == kh1) ? g1 : g0;
    return kh ? rt->launch_handle(kh, gx, 1, 1, 256, 1, 1, &fa, sizeof(fa)) : false;
}

bool bridge_try_dispatch_hc_post_pack(void* runtime_ptr,
                                      void* ts_alloc_ptr,
                                      const void* args_ptr, size_t args_sz,
                                      uint32_t mode, uint32_t n_embd, uint32_t nt,
                                      bool is_inplace) {
    if (mode != 3u && mode != 6u) return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!ensure_prefill_overlay(rt)) return false;
    KfdRuntime::KernelHandle cands[9];
    bool any = false;
    for (int i = 0; i < 9; ++i) {
        cands[i] = g_pf.hc_post[i / 3][i % 3];
        if (cands[i]) any = true;
    }
    if (!any) return false;

    if (kfd_config().v2_prefill_hsaco && kfd_config().v2_prefill_hsaco[0]) {
        // Test override: GGML_KFD_V2_HC_POST_SYM=<sym> GGML_KFD_V2_HC_POST_GRID=<ctas>
        if (const char* ov = std::getenv("GGML_KFD_V2_HC_POST_SYM"); ov && ov[0]) {
            KfdRuntime::KernelHandle kh = rt->find_kernel(ov);
            if (kh) {
                uint32_t gx = nt;
                if (const char* gs = std::getenv("GGML_KFD_V2_HC_POST_GRID"); gs && gs[0]) {
                    const uint32_t g_ov = static_cast<uint32_t>(std::atoi(gs));
                    if (g_ov > 0u) gx = std::min(g_ov, nt);
                }
                return rt->launch_handle(kh, gx, 1, 1, 256, 1, 1, args_ptr, args_sz);
            }
        }
    }
    const kfd_backend::KfdTuneKey key{kfd_backend::TUNE_V2_HC_POST, mode, nt, n_embd, 4u};
    int sel = 0;
    if (!kfd_backend::KfdAutotuneCache::instance().lookup(key, sel) || sel < 0 || sel >= 9 || !cands[sel]) {
        if (kfd_backend::kfd_autotune_probing() && ts_alloc_ptr && !is_inplace && nt >= 64u) {
            auto* ts = static_cast<KfdAllocation*>(ts_alloc_ptr);
            const int win = kfd_backend::kfd_autotune_probe_multi(
                *rt, *ts, key, 9, 0,
                [&](int ci) {
                    if (!cands[ci]) return false;
                    return rt->launch_handle(cands[ci], nt, 1, 1, 256, 1, 1, args_ptr, args_sz);
                });
            if (win >= 0) {
                std::fprintf(stderr, "[kfd-v2-prefill] HC_POST mode=%u nt=%u n_embd=%u -> %s_p%s\n",
                             mode, nt, n_embd, kPfSlc[win / 3], kPfSlc[win % 3]);
                return true;
            }
            return false;
        }
        sel = 0;
    }
    if (!cands[sel]) return false;
    return rt->launch_handle(cands[sel], nt, 1, 1, 256, 1, 1, args_ptr, args_sz);
}

bool bridge_try_dispatch_moe_glu_db64(void* runtime_ptr,
                                      void* ts_alloc_ptr,
                                      int ggml_type_id,
                                      const void* args_ptr, size_t args_sz,
                                      uint32_t gx, uint32_t n, uint32_t k, uint32_t tile_bn,
                                      const char* static_fallback_sym) {
    if (ggml_type_id != GGML_TYPE_Q8_0 || tile_bn != 128u || (k & 63u) != 0u || k < 64u) return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!ensure_prefill_overlay(rt)) return false;
    KfdRuntime::KernelHandle cands[5];
    for (int i = 0; i < 4; ++i) cands[i] = g_pf.moe_glu[i >> 1][i & 1];
    cands[4] = static_fallback_sym ? rt->find_kernel(static_fallback_sym) : nullptr;
    if (!cands[0] && !cands[1] && !cands[2] && !cands[3]) return false;

    const kfd_backend::KfdTuneKey key{
        kfd_backend::TUNE_V2_MOE_GLU_DB64, static_cast<uint32_t>(ggml_type_id), gx, n, k};
    int sel = -1;
    if (!kfd_backend::KfdAutotuneCache::instance().lookup(key, sel) || sel < 0 || sel >= 5 || !cands[sel]) {
        if (kfd_backend::kfd_autotune_probing() && ts_alloc_ptr && cands[4]) {
            auto* ts = static_cast<KfdAllocation*>(ts_alloc_ptr);
            const int win = kfd_backend::kfd_autotune_probe_multi(
                *rt, *ts, key, 5, 4,
                [&](int ci) {
                    if (!cands[ci]) return false;
                    return rt->launch_handle(cands[ci], gx, 1, 1, 256, 1, 1, args_ptr, args_sz);
                });
            if (win >= 0) {
                std::fprintf(stderr, "[kfd-v2-prefill] MOE_GLU_DB64 n=%u k=%u -> %s\n",
                             n, k, win == 4 ? "static_bk32" :
                             (win == 0 ? "none_sb0" : (win == 1 ? "none_sb1" : (win == 2 ? "exp11_sb0" : "exp11_sb1"))));
                return true;
            }
            return false;
        }
        return false; // default to static bk32 when unprobed
    }
    if (sel == 4) return false;
    return rt->launch_handle(cands[sel], gx, 1, 1, 256, 1, 1, args_ptr, args_sz);
}

bool bridge_try_dispatch_moe_down_db64(void* runtime_ptr,
                                       int ggml_type_id,
                                       const void* args_ptr, size_t args_sz,
                                       uint32_t gx, uint32_t n, uint32_t k, uint32_t tile_bn) {
    if (ggml_type_id != GGML_TYPE_Q8_0 || tile_bn != 128u || (k & 63u) != 0u || k < 64u) return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!ensure_prefill_overlay(rt)) return false;
    static const char* env_dn = std::getenv("GGML_KFD_V2_MOE_DOWN_CFG");
    int sel = -1;
    if (env_dn && env_dn[0]) {
        sel = std::atoi(env_dn);
    } else {
        const kfd_backend::KfdTuneKey key{
            kfd_backend::TUNE_V2_MOE_DOWN_DB64, static_cast<uint32_t>(ggml_type_id), 0u, n, k};
        if (!kfd_backend::KfdAutotuneCache::instance().lookup(key, sel)) return false;
    }
    if (sel < 0 || sel >= 4) return false;
    KfdRuntime::KernelHandle kh = g_pf.moe_dn[sel >> 1][sel & 1];
    if (!kh) return false;
    return rt->launch_handle(kh, gx, 1, 1, 256, 1, 1, args_ptr, args_sz);
}

} // namespace kfd_v2
