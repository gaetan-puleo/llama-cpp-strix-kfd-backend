#include "kfd_v2_bridge.h"

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "kfd_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <vector>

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
static std::unordered_map<std::string, ScannedWinner> g_scanned_winners;
static std::unordered_map<uint64_t, ScannedWinner> g_fast_winners; // zero-alloc, pre-resolved handle!
static std::unordered_map<uint64_t, ScannedWinner> g_swiglu_winners; // scanned (waves, aux) SwiGLU!
static std::unordered_map<uint64_t, ScannedWinner> g_moe_glu_winners; // scanned MoE GLU M=1!
static std::unordered_map<uint64_t, ScannedWinner> g_moe_down_winners; // scanned MoE DOWN+WSUM M=1!
static bool g_winners_loaded = false;
static bool g_has_repack_shadows = false;
static std::string g_loaded_model_key;

// Optional hardware timestamp profiler (GGML_KFD_V2_PROF=1, 0 ns overhead when unset!)
struct V2ProfRec {
    const char* name;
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
    bool moe = false;
    std::vector<double> samples_ms;
    double median_ms = 1e12;
};
static std::atomic<bool> g_at_probing{false};
static std::atomic<uint64_t> g_at_gen{0};
static bool g_at_done = false;
static bool g_at_inited = false;
static bool g_at_graph_active = false;
static bool g_swiglu_active = false;
static bool g_moe_active = false;
static int g_at_warmup_left = 2;
static size_t g_at_mode_idx = 0;
static int g_at_mode_skip = 1;
static std::chrono::steady_clock::time_point g_at_t0{};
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

static std::string autotune_cache_path() {
    const auto& wp = bridge_state().loaded_winners_path;
    return wp.empty() ? std::string() : (wp + ".best_cfg");
}

static void apply_autotune_mode(const AutotuneMode& m) {
    g_fast_winners = m.gemv_table;
    g_swiglu_active = m.swiglu;
    g_moe_active = m.moe;
}

static bool try_load_autotune_cache(KfdRuntime* rt) {
    const std::string cp = autotune_cache_path();
    if (cp.empty()) return false;
    std::ifstream in(cp);
    if (!in) return false;
    std::string fp, mk, hsaco, label;
    int sw = 0, moe = 0;
    double med = 0.0;
    if (!(in >> fp >> mk >> hsaco >> label >> sw >> med)) return false;
    if (in >> moe) {} // optional 7th field for backward-compatible cache read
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
    std::string line;
    std::getline(in, line);
    uint32_t overrides = 0;
    while (in >> fp >> mk) {
        const uint64_t key = static_cast<uint64_t>(std::strtoull(fp.c_str(), nullptr, 16));
        auto it = g_fast_winners.find(key);
        if (it != g_fast_winners.end()) {
            auto kh = rt->find_kernel(mk.c_str());
            if (kh) {
                it->second.symbol = mk;
                it->second.kh = kh;
                ++overrides;
            }
        }
    }
    g_swiglu_active = (sw != 0) && !g_swiglu_winners.empty();
    g_moe_active = (moe != 0) && (!g_moe_glu_winners.empty() || !g_moe_down_winners.empty());
    g_at_done = true;
    g_at_probing.store(false, std::memory_order_release);
    std::fprintf(stderr, "[kfd-v2-autotune] cache hit model=%s cfg=%s swiglu=%d moe=%d flips=%u (%.3f ms/tok = %.2f t/s)\n",
                 g_loaded_model_key.c_str(), label.c_str(), int(g_swiglu_active), int(g_moe_active), overrides, med, med > 0.0 ? (1000.0 / med) : 0.0);
    return true;
}

static void save_autotune_cache_final() {
    const std::string cp = autotune_cache_path();
    if (cp.empty()) return;
    std::ofstream out(cp, std::ios::trunc);
    if (!out) return;
    const auto& st = bridge_state();
    out << st.hw.fingerprint_hex() << "\t" << g_loaded_model_key << "\t" << st.loaded_overlay_hsaco
        << "\t" << g_at_best_label << "\t" << int(g_swiglu_active) << "\t" << g_at_best_ms
        << "\t" << int(g_moe_active) << "\n";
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
    uint64_t raw_stride = 0;
    uint64_t padded_stride = 0;
    uint64_t n_rows = 0;
    int type = 0;
};
static std::unordered_map<uintptr_t, RepackShadow> g_repack_shadows;
static uint64_t g_repack_total_bytes = 0;
static constexpr uint64_t kRepackBudgetBytes = 16ULL << 30; // 16 GiB cap on 124 GiB GTT

static void maybe_repack_alias_weights(kfd_backend::KfdBackend* bctx, const ggml_cgraph* cgraph) {
    static const bool repack_on = (std::getenv("GGML_KFD_V2_REPACK") != nullptr);
    if (!repack_on || !bctx || !bctx->registry || !cgraph) return;
    auto& st = bridge_state();
    if (st.loaded_winners_path.empty()) return;
    if (!bctx->registry->ensure_ready()) return;
    KfdRuntime& rt = bctx->registry->runtime;

    std::lock_guard<std::mutex> lock(g_win_mu);
    uint32_t added = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor* n = cgraph->nodes[i];
        if (!n || n->op != GGML_OP_MUL_MAT || !n->src[0]) continue;
        const ggml_tensor* w = n->src[0];
        if (!w->data || w->ne[2] != 1 || w->ne[3] != 1) continue;
        const bool is_weight = (w->flags & GGML_TENSOR_FLAG_PARAM) != 0 ||
                               (w->buffer != nullptr && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (!is_weight) continue;
        const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(w->type));
        if (fmt[0] == '\0' || w->ne[0] <= 0 || (w->ne[0] % 32 != 0) || w->ne[0] > 16384) continue;
        const uint64_t raw_s = static_cast<uint64_t>(w->nb[1]);
        const uint64_t n_rows = static_cast<uint64_t>(w->ne[1]);
        if (n_rows < 4 || !st.hw.is_alias_hazard_stride(raw_s)) continue;
        const uint64_t safe_s = st.hw.safe_row_stride(raw_s, 128);
        if (safe_s <= raw_s || n_rows * safe_s > 0xffffffffULL) continue;

        char skey[128];
        std::snprintf(skey, sizeof(skey), "gemv|%s|K=%u|S=%u",
                      fmt, static_cast<uint32_t>(w->ne[0]), static_cast<uint32_t>(safe_s));
        if (g_scanned_winners.find(skey) == g_scanned_winners.end()) continue;

        const uintptr_t va = reinterpret_cast<uintptr_t>(w->data);
        auto it = g_repack_shadows.find(va);
        if (it != g_repack_shadows.end() && it->second.rt == &rt &&
            it->second.raw_stride == raw_s && it->second.n_rows == n_rows &&
            it->second.type == static_cast<int>(w->type)) {
            continue;
        }
        const KfdTensorLayout L = compute_repack_layout(
            st.hw, raw_s, n_rows, static_cast<uint32_t>(w->type), true, 128);
        if (!L.is_padded() || g_repack_total_bytes + L.alloc_bytes > kRepackBudgetBytes) continue;
        KfdAllocation a = rt.alloc(L.alloc_bytes, false);
        if (!a.va) continue;
        auto* dst = static_cast<uint8_t*>(rt.address(a));
        if (!dst) {
            rt.release(a);
            continue;
        }
        pack_rows_padded(static_cast<const uint8_t*>(w->data), dst, raw_s, L.padded_row_bytes, n_rows);
        g_repack_shadows[va] = RepackShadow{&rt, a, raw_s, L.padded_row_bytes, n_rows, static_cast<int>(w->type)};
        st.layouts.register_layout(va, L);
        g_repack_total_bytes += L.alloc_bytes;
        g_has_repack_shadows = true;
        ++added;
    }
    if (added > 0) {
        rt.mark_host_written();
        static const bool log_on = (std::getenv("GGML_KFD_V2_LOG") != nullptr);
        if (log_on) {
            std::fprintf(stderr, "[kfd-v2] KFD_REPACK padded %u alias_4kb weight tensors (total shadow=%llu MiB)\n",
                         added, static_cast<unsigned long long>(g_repack_total_bytes >> 20));
        }
    }
}

static void maybe_load_scanned_winners(kfd_backend::KfdBackend* bctx) {
    const char* wpath = std::getenv("GGML_KFD_V2_WINNERS");
    if (!wpath || !wpath[0] || !bctx || !bctx->registry) return;
    std::lock_guard<std::mutex> lock(g_win_mu);
    if (g_winners_loaded && bridge_state().loaded_winners_path == wpath) return;
    g_scanned_winners.clear();
    g_fast_winners.clear();
    g_swiglu_winners.clear();
    g_moe_glu_winners.clear();
    g_moe_down_winners.clear();
    std::ifstream f(wpath);
    if (!f) return;
    std::string tag, fp, mk, hsaco;
    if (!(f >> tag >> fp >> mk >> hsaco) || tag != "HEADER") return;
    if (fp != bridge_state().hw.fingerprint_hex()) {
        std::fprintf(stderr, "[kfd-v2] winners file %s hw_fingerprint mismatch (%s != %s) -> ignoring!\n",
                     wpath, fp.c_str(), bridge_state().hw.fingerprint_hex().c_str());
        return;
    }
    if (!bctx->registry->ensure_ready() || !bctx->registry->runtime.load_hsaco(hsaco)) {
        std::fprintf(stderr, "[kfd-v2] failed to load scanned hsaco %s\n", hsaco.c_str());
        return;
    }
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
            g_scanned_winners[skey] = sw;
            // Parse "gemv|<fmt>|K=<K>|S=<S>" into packed uint64_t key for zero-alloc dispatch!
            size_t b1 = skey.find('|');
            size_t b2 = (b1 == std::string::npos) ? b1 : skey.find('|', b1 + 1);
            size_t pk = skey.find("|K=");
            size_t ps = skey.find("|S=");
            if (sw.kh && b1 != std::string::npos && b2 != std::string::npos &&
                pk != std::string::npos && ps != std::string::npos) {
                const uint32_t fid = v2_fmt_name_id(skey.substr(b1 + 1, b2 - b1 - 1));
                const uint32_t K = static_cast<uint32_t>(std::strtoul(skey.c_str() + pk + 3, nullptr, 10));
                const uint32_t S = static_cast<uint32_t>(std::strtoul(skey.c_str() + ps + 3, nullptr, 10));
                if (fid != 0xffu) {
                    if (skey.rfind("swiglu|", 0) == 0) g_swiglu_winners[pack_shape_id(fid, K, S)] = sw;
                    else if (skey.rfind("moe_glu|", 0) == 0) g_moe_glu_winners[pack_shape_id(fid, K, S)] = sw;
                    else if (skey.rfind("moe_down|", 0) == 0) g_moe_down_winners[pack_shape_id(fid, K, S)] = sw;
                    else g_fast_winners[pack_shape_id(fid, K, S)] = sw;
                }
            }
        }
    }
    bridge_state().loaded_overlay_hsaco = hsaco;
    bridge_state().loaded_winners_path = wpath;
    g_loaded_model_key = mk;
    g_winners_loaded = true;
    g_at_done = false;
    g_at_inited = false;
    g_at_modes.clear();
    g_at_probing.store(false, std::memory_order_release);
    g_swiglu_active = (std::getenv("GGML_KFD_V2_SWIGLU") != nullptr);
    g_moe_active = (std::getenv("GGML_KFD_V2_MOE") != nullptr);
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

static void maybe_compile_and_load_overlay(ggml_backend* backend, const KfdModelSpec& ms) {
    static const bool do_compile = (std::getenv("GGML_KFD_V2_COMPILE") != nullptr);
    if (!do_compile || !backend || !backend->context) return;
    auto* bctx = static_cast<kfd_backend::KfdBackend*>(backend->context);
    if (!bctx->registry || !bctx->registry->ensure_ready()) return;

    const std::string mk = ms.model_key_hex();
    const char* env_cache = std::getenv("GGML_KFD_V2_CACHE");
    const std::string cache_dir = (env_cache && env_cache[0]) ? env_cache : "/tmp/kfd_v2_model_cache";
    const std::string spec_path = cache_dir + "/spec_" + mk + ".json";
    const std::string mkdir_cmd = "mkdir -p '" + cache_dir + "'";
    (void)std::system(mkdir_cmd.c_str());

    {
        std::ofstream f(spec_path, std::ios::trunc);
        if (!f) return;
        f << ms.to_json();
    }

    // Locate kernels/model_compiler.py relative to backend .so or build tree.
    const char* env_py = std::getenv("GGML_KFD_V2_COMPILER");
    std::string compiler_py = (env_py && env_py[0]) ? env_py : "kernels/model_compiler.py";
    const std::string out_json = cache_dir + "/out_" + mk + ".json";
    const std::string cmd = "python3 '" + compiler_py + "' '" + spec_path + "' '" + cache_dir + "' > '" + out_json + "'";
    if (std::system(cmd.c_str()) != 0) {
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
        bridge_state().loaded_overlay_hsaco = hsaco_path;
        std::fprintf(stderr, "[kfd-v2] loaded model overlay: %s (key=%s)\n", hsaco_path.c_str(), mk.c_str());
    }
}

void bridge_optimize_graph(ggml_backend* backend,
                           ggml_cgraph* cgraph,
                           ggml_backend_graph_optimize_params* /*params*/) {
    if (!cgraph || cgraph->n_nodes <= 0) return;

    auto& st = bridge_state();
    ++st.optimize_calls;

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
    const bool new_model = (mk != st.last_model_key);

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
            static_cast<unsigned long long>(st.optimize_calls),
            cgraph->n_nodes,
            descs.size(),
            ms.model_key_hex().c_str(),
            ms.specs().size(),
            static_cast<unsigned long long>(st.last_summary.mall_pinned_bytes >> 20),
            static_cast<unsigned long long>(st.last_summary.stream_bypass_bytes >> 20),
            st.last_summary.alias_hazards_fixed);
    }

    if (new_model) {
        st.last_model_key = mk;
        if (backend && backend->context) {
            maybe_load_scanned_winners(static_cast<kfd_backend::KfdBackend*>(backend->context));
            maybe_repack_alias_weights(static_cast<kfd_backend::KfdBackend*>(backend->context), cgraph);
        }
        if (st.loaded_winners_path.empty() && !ms.specs().empty()) {
            maybe_compile_and_load_overlay(backend, ms);
        }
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
    if (st.loaded_overlay_hsaco.empty()) return false;
    if (X->type != GGML_TYPE_F32 || Y->type != GGML_TYPE_F32) return false;
    if (X->nb[0] != sizeof(float) || Y->nb[0] != sizeof(float)) return false;
    if (W->ne[2] != 1 || W->ne[3] != 1 || X->ne[2] != 1 || X->ne[3] != 1) return false;

    const char* fmt = ggml_type_to_v2_fmt(static_cast<int>(W->type));
    if (fmt[0] == '\0') return false;
    const uint32_t K = static_cast<uint32_t>(W->ne[0]);
    const uint32_t N = static_cast<uint32_t>(W->ne[1]);
    if (K == 0 || N == 0 || (K % 32u) != 0u || K > 16384u) return false;
    uint32_t stride_b = static_cast<uint32_t>(W->nb[1]);
    uint64_t w_va = reinterpret_cast<uint64_t>(W->data);
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);

    // Optional KFD_REPACK shadow lookup (1 bool check when empty -> 0 ns!).
    static const bool repack_on = (std::getenv("GGML_KFD_V2_REPACK") != nullptr);
    if (__builtin_expect(repack_on && g_has_repack_shadows, 0)) {
        auto rit = g_repack_shadows.find(static_cast<uintptr_t>(w_va));
        if (rit != g_repack_shadows.end() && rit->second.rt == rt &&
            rit->second.raw_stride == stride_b && rit->second.n_rows == N &&
            rit->second.type == static_cast<int>(W->type)) {
            w_va = rit->second.alloc.va;
            stride_b = static_cast<uint32_t>(rit->second.padded_stride);
        }
    }
    uint32_t use_waves = 4u;
    uint32_t use_rpw = 1u;
    uint32_t use_coop = 0u;
    KfdRuntime::KernelHandle kh = nullptr;
    const char* log_sym = nullptr;

    // 1. Zero-alloc O(1) lookup with pre-resolved kernel handle!
    if (__builtin_expect(!g_fast_winners.empty(), 1)) {
        const uint64_t skey = pack_shape_id(v2_fmt_id(static_cast<int>(W->type)), K, stride_b);
        auto it = g_fast_winners.find(skey);
        if (it != g_fast_winners.end()) {
            kh = it->second.kh;
            use_waves = it->second.waves;
            use_rpw = it->second.rpw;
            use_coop = it->second.coop;
            log_sym = it->second.symbol.c_str();
            if (__builtin_expect(g_at_probing.load(std::memory_order_relaxed) && g_at_phase == 1, 0)) {
                g_at_live_bytes[skey] += uint64_t(N) * uint64_t(stride_b);
            }
        }
    }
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
    ++st.dispatched_ops;
    static const bool log_on = (std::getenv("GGML_KFD_V2_LOG") != nullptr);
    if (__builtin_expect(log_on && (st.dispatched_ops == 1 || (st.dispatched_ops % 5000) == 0), 0)) {
        std::fprintf(stderr, "[kfd-v2] live dispatched %llu ops (latest: %s N=%u)\n",
                     static_cast<unsigned long long>(st.dispatched_ops), log_sym ? log_sym : "?", N);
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
    if (!dispatch_on || !(sw_env || g_swiglu_active) || !runtime_ptr || !Wg || !Wu || !X || !Y) return false;
    auto& st = bridge_state();
    if (st.loaded_overlay_hsaco.empty()) return false;
    if (Wg->type != Wu->type || X->type != GGML_TYPE_F32 || Y->type != GGML_TYPE_F32) return false;
    if (Wg->nb[1] != Wu->nb[1] || Wg->ne[0] != Wu->ne[0] || Wg->ne[1] != Wu->ne[1]) return false;
    const uint32_t K = static_cast<uint32_t>(Wg->ne[0]);
    const uint32_t N = static_cast<uint32_t>(Wg->ne[1]);
    const uint32_t S = static_cast<uint32_t>(Wg->nb[1]);
    if (K == 0 || N == 0 || (K % 32u) != 0u || K > 16384u) return false;
    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);

    const uint64_t key = pack_shape_id(v2_fmt_id(static_cast<int>(Wg->type)), K, S);
    auto swit = g_swiglu_winners.find(key);
    if (__builtin_expect(swit == g_swiglu_winners.end() || !swit->second.kh, 0)) return false;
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
    const uint32_t sw_w = swit->second.waves;
    const uint32_t sw_gx = (sw_w == 1u) ? ((N + 3u) >> 2) : N;
    const uint32_t sw_bx = (sw_w == 1u) ? 128u : (sw_w * 32u);
    const uint64_t sw_bytes = 2ULL * uint64_t(N) * uint64_t(S);
    if (!v2_launch_prof(rt, swit->second.kh, sw_gx, 1, 1, sw_bx, 1, 1, &args, sizeof(args), swit->second.symbol.c_str(), sw_bytes)) return false;
    ++st.dispatched_ops;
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
    if (!(env_on || g_moe_active) || !runtime_ptr || !ag || !au || !x || !y || !ids || g_moe_glu_winners.empty()) return false;
    auto it = g_moe_glu_winners.find(pack_shape_id(v2_fmt_id(ggml_type_id), K, static_cast<uint32_t>(ag_nb1)));
    if (__builtin_expect(it == g_moe_glu_winners.end() || !it->second.kh, 0)) return false;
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
    const uint32_t w = it->second.waves;
    const uint32_t rpw = std::max(1u, it->second.rpw);
    const uint32_t gx = (N + w * rpw - 1u) / (w * rpw);
    if (!v2_launch_prof(static_cast<KfdRuntime*>(runtime_ptr), it->second.kh, gx, n_slots, 1, w * 32u, 1, 1, &args, sizeof(args),
                        it->second.symbol.c_str(), 2ULL * uint64_t(N) * uint64_t(n_slots) * ag_nb1)) {
        return false;
    }
    ++bridge_state().dispatched_ops;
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
    if (!(env_on || g_moe_active) || !runtime_ptr || !as || !x || !probs || !y || !ids || g_moe_down_winners.empty()) return false;
    auto it = g_moe_down_winners.find(pack_shape_id(v2_fmt_id(ggml_type_id), K, static_cast<uint32_t>(as_nb1)));
    if (__builtin_expect(it == g_moe_down_winners.end() || !it->second.kh, 0)) return false;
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
    const uint32_t w = it->second.waves;
    const uint32_t rpw = std::max(1u, it->second.rpw);
    const uint32_t gx = (N + w * rpw - 1u) / (w * rpw);
    if (!v2_launch_prof(static_cast<KfdRuntime*>(runtime_ptr), it->second.kh, gx, 1, 1, w * 32u, 1, 1, &args, sizeof(args),
                        it->second.symbol.c_str(), uint64_t(N) * uint64_t(n_slots) * as_nb1)) {
        return false;
    }
    ++bridge_state().dispatched_ops;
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
    ++bridge_state().dispatched_ops;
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
    if (!enabled || __builtin_expect(g_at_done, 1) || !runtime_ptr || !cgraph) return;
    if (!g_winners_loaded || g_fast_winners.empty()) return;
    if (!is_decode_m1_graph(cgraph)) return;

    auto* rt = static_cast<KfdRuntime*>(runtime_ptr);
    if (!g_at_inited) {
        g_at_inited = true;
        if (try_load_autotune_cache(rt)) return;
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
        const bool has_moe = !g_moe_glu_winners.empty() || !g_moe_down_winners.empty();
        auto add_modes = [&](const char* name, const std::unordered_map<uint64_t, ScannedWinner>& tbl) {
            g_at_modes.push_back(AutotuneMode{name, tbl, false, false, {}, 1e12});
            if (has_sw) {
                g_at_modes.push_back(AutotuneMode{std::string(name) + "+swiglu", tbl, true, false, {}, 1e12});
            }
            if (has_moe) {
                g_at_modes.push_back(AutotuneMode{std::string(name) + (has_sw ? "+sw+moe" : "+moe"), tbl, has_sw, true, {}, 1e12});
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
        apply_autotune_mode(g_at_modes[0]);
        g_at_gen.fetch_add(1, std::memory_order_release);
    }
    if (g_at_warmup_left > 0) {
        --g_at_warmup_left;
        return;
    }
    g_at_graph_active = true;
    g_at_t0 = std::chrono::steady_clock::now();
}

void bridge_autotune_end_graph() {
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
    if (g_at_mode_skip > 0) {
        --g_at_mode_skip;
        return;
    }
    if (g_at_phase == 1) {
        auto& m = g_at_modes[g_at_mode_idx];
        m.samples_ms.push_back(ms);
        if (static_cast<int>(m.samples_ms.size()) < kAtSamplesPerMode) return;

        std::sort(m.samples_ms.begin(), m.samples_ms.end());
        m.median_ms = m.samples_ms[m.samples_ms.size() / 2];
        std::fprintf(stderr, "[kfd-v2-autotune] P1 model=%s cfg=%-18s -> %.3f ms/tok (%.2f t/s)\n",
                     g_loaded_model_key.c_str(), m.label.c_str(), m.median_ms,
                     m.median_ms > 0.0 ? (1000.0 / m.median_ms) : 0.0);

        ++g_at_mode_idx;
        if (g_at_mode_idx < g_at_modes.size()) {
            g_at_mode_skip = 2; // 1 capture + 1 warm replay
            apply_autotune_mode(g_at_modes[g_at_mode_idx]);
            g_at_gen.fetch_add(1, std::memory_order_release);
            return;
        }
        size_t best_i = 0;
        for (size_t i = 1; i < g_at_modes.size(); ++i) {
            if (g_at_modes[i].median_ms < g_at_modes[best_i].median_ms) best_i = i;
        }
        const auto& best = g_at_modes[best_i];
        apply_autotune_mode(best);
        g_at_gen.fetch_add(1, std::memory_order_release);
        g_at_best_label = best.label;
        g_at_best_ms = best.median_ms;
        g_at_modes.clear();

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

    save_autotune_cache_final();
    std::fprintf(stderr, "[kfd-v2-autotune] WINNER model=%s cfg=%s swiglu=%d moe=%d (%.3f ms/tok = %.2f t/s) saved -> %s\n",
                 g_loaded_model_key.c_str(), g_at_best_label.c_str(), int(g_swiglu_active), int(g_moe_active),
                 g_at_best_ms, g_at_best_ms > 0.0 ? (1000.0 / g_at_best_ms) : 0.0,
                 autotune_cache_path().c_str());
    g_at_done = true;
    g_at_probing.store(false, std::memory_order_release);
}

} // namespace kfd_v2
