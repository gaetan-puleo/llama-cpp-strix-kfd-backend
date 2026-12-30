#include "kfd_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Real-N cold-ring live GPU scanner for manifests produced by kernels/scanner.py.
// Scans GEMV, SwiGLU, MOE_GLU, and MOE_DOWN at the model's EXACT (N, K, S, n_slots)
// while streaming across a >= 64 MiB ring of distinct slices so grid/CU wave geometry
// AND DRAM residency match the live model!
namespace {
enum ShapeKind { K_GEMV = 0, K_SWIGLU = 1, K_MOE_GLU = 2, K_MOE_DOWN = 3 };

struct Cand {
    std::string symbol;
    std::string role;
    uint32_t waves = 4;
    uint32_t unroll = 1;
    uint32_t rpw = 1;
    uint32_t coop = 0;
};
struct Shape {
    std::string shape_key;
    std::string fmt;
    uint32_t K = 0;
    uint32_t stride_b = 0;
    uint32_t probe_N = 4096;
    uint32_t n_slots = 8;
    ShapeKind kind = K_GEMV;
    std::vector<Cand> cands;
};

std::string find_str(const std::string& s, const std::string& key, size_t start = 0) {
    std::string pat = "\"" + key + "\": \"";
    size_t p = s.find(pat, start);
    if (p == std::string::npos) return "";
    p += pat.size();
    size_t e = s.find('"', p);
    return (e == std::string::npos) ? "" : s.substr(p, e - p);
}
uint32_t find_u32(const std::string& s, const std::string& key, size_t start = 0) {
    std::string pat = "\"" + key + "\": ";
    size_t p = s.find(pat, start);
    if (p == std::string::npos) return 0;
    return uint32_t(std::strtoul(s.c_str() + p + pat.size(), nullptr, 10));
}

bool parse_manifest(const std::string& path,
                    std::string& hw_fp,
                    std::string& model_key,
                    std::string& hsaco,
                    std::vector<Shape>& shapes) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    const std::string txt = ss.str();
    hw_fp = find_str(txt, "hw_fingerprint");
    model_key = find_str(txt, "model_key");
    hsaco = find_str(txt, "hsaco");

    size_t pos = txt.find("\"shapes\":");
    if (pos == std::string::npos) return false;
    size_t sw_pos = txt.find("\"swiglu_shapes\":");
    size_t moe_pos = txt.find("\"moe_shapes\":");
    size_t sw_end = (moe_pos == std::string::npos) ? txt.size() : moe_pos;

    auto parse_list = [&](size_t start_p, size_t end_p, ShapeKind def_kind) {
        size_t p = start_p;
        while ((p = txt.find("\"shape_key\":", p)) != std::string::npos && p < end_p) {
            size_t next_s = txt.find("\"shape_key\":", p + 12);
            if (next_s == std::string::npos || next_s > end_p) next_s = end_p;
            std::string block = txt.substr(p, next_s - p);
            Shape sh;
            sh.shape_key = find_str(block, "shape_key");
            sh.fmt = find_str(block, "fmt");
            sh.K = find_u32(block, "K");
            sh.stride_b = find_u32(block, "row_stride_b");
            sh.probe_N = find_u32(block, "probe_N");
            sh.n_slots = std::max(1u, find_u32(block, "n_slots"));
            if (def_kind == K_MOE_GLU) {
                std::string op = find_str(block, "op");
                sh.kind = (op == "moe_down") ? K_MOE_DOWN : K_MOE_GLU;
            } else {
                sh.kind = def_kind;
            }
            size_t cp = block.find("\"candidates\":");
            if (cp != std::string::npos) {
                while ((cp = block.find("\"symbol\":", cp)) != std::string::npos) {
                    size_t ne = block.find("\"symbol\":", cp + 9);
                    std::string cb = (ne == std::string::npos) ? block.substr(cp) : block.substr(cp, ne - cp);
                    Cand c;
                    c.symbol = find_str(cb, "symbol");
                    c.role = find_str(cb, "role");
                    c.waves = find_u32(cb, "waves");
                    c.unroll = find_u32(cb, "unroll");
                    c.rpw = std::max(1u, find_u32(cb, "rpw"));
                    c.coop = find_u32(cb, "coop");
                    if (!c.symbol.empty()) sh.cands.push_back(c);
                    cp += 9;
                }
            }
            if (!sh.cands.empty()) shapes.push_back(std::move(sh));
            p += 12;
        }
    };
    parse_list(pos, (sw_pos == std::string::npos) ? sw_end : sw_pos, K_GEMV);
    if (sw_pos != std::string::npos) parse_list(sw_pos, sw_end, K_SWIGLU);
    if (moe_pos != std::string::npos) parse_list(moe_pos, txt.size(), K_MOE_GLU);
    return !shapes.empty();
}

void fill_bytes(uint8_t* p, uint64_t n, uint32_t mul, uint32_t add) {
    for (uint64_t i = 0; i < n; ++i) p[i] = uint8_t((i * mul + add) & 0x3fu);
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <scan_manifest.json> <out_winners.tsv> [probe_N_override]\n", argv[0]);
        return 1;
    }
    std::string hw_fp, model_key, hsaco;
    std::vector<Shape> shapes;
    if (!parse_manifest(argv[1], hw_fp, model_key, hsaco, shapes)) {
        std::fprintf(stderr, "Failed to parse manifest: %s\n", argv[1]);
        return 1;
    }
    uint32_t n_override = (argc >= 4) ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 0u;

    KfdRuntime rt;
    if (!rt.initialize() || !rt.load_hsaco(hsaco)) {
        std::fprintf(stderr, "KFD init/load failed: %s\n", rt.last_error().c_str());
        return 2;
    }
    KfdAllocation ts = rt.alloc(64, true);
    volatile uint64_t* tsp = ts.va ? static_cast<volatile uint64_t*>(rt.address(ts)) : nullptr;
    if (!ts.va || !tsp) {
        std::fprintf(stderr, "KFD timestamp allocation failed: %s\n", rt.last_error().c_str());
        if (ts.va) rt.release(ts);
        return 2;
    }

    std::ofstream out(argv[2], std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Failed to open output file: %s\n", argv[2]);
        rt.release(ts);
        return 2;
    }
    out << "HEADER " << hw_fp << " " << model_key << " " << hsaco << "\n";

    static constexpr uint64_t kMinRingBytes  = 128ULL << 20; // >= 4x 32 MiB MALL for guaranteed cold DRAM
    static constexpr uint64_t kMinBurstBytes =  32ULL << 20; // burst >= 32 MiB per timing sample (zero jitter!)
    std::printf("=== kfd-v2 REAL-N COLD-BURST GPU SCAN (model=%s, %zu shapes) ===\n", model_key.c_str(), shapes.size());

    for (const auto& sh : shapes) {
        const uint32_t N = n_override ? n_override : std::max(64u, sh.probe_N);
        const bool is_moe = (sh.kind == K_MOE_GLU || sh.kind == K_MOE_DOWN);
        const bool is_dual = (sh.kind == K_SWIGLU || sh.kind == K_MOE_GLU);
        const uint32_t n_slots = is_moe ? std::max(1u, sh.n_slots) : 1u;

        // Slice size = ONE real launch's matrix bytes (for MoE: n_slots active experts per launch)
        const uint64_t mat_bytes = uint64_t(N) * uint64_t(sh.stride_b);
        const uint64_t slice_bytes = is_moe ? (mat_bytes * n_slots) : mat_bytes;
        const uint32_t n_slices = (slice_bytes > 0 && slice_bytes < kMinRingBytes)
            ? uint32_t(std::min<uint64_t>(128, (kMinRingBytes + slice_bytes - 1) / slice_bytes))
            : 1u;
        const uint32_t burst = (slice_bytes > 0 && slice_bytes < kMinBurstBytes)
            ? uint32_t(std::min<uint64_t>(n_slices, std::max<uint64_t>(1, (kMinBurstBytes + slice_bytes - 1) / slice_bytes)))
            : 1u;
        const uint64_t ring_bytes = slice_bytes * n_slices;

        KfdAllocation aW = rt.alloc(ring_bytes, false);
        KfdAllocation aWu = is_dual ? rt.alloc(ring_bytes, false) : KfdAllocation{};
        const uint32_t x_ne1 = (sh.kind == K_MOE_DOWN) ? n_slots : 1u;
        const uint32_t y_ne1 = (sh.kind == K_MOE_GLU) ? n_slots : 1u;
        KfdAllocation aX = rt.alloc(uint64_t(sh.K) * x_ne1 * 4u, false);
        KfdAllocation aY = rt.alloc(uint64_t(N) * y_ne1 * 4u, false);
        KfdAllocation aAdd = (sh.kind == K_GEMV) ? rt.alloc(uint64_t(N) * 4u, false) : KfdAllocation{};
        KfdAllocation aIds = is_moe ? rt.alloc(uint64_t(n_slots) * 4u, false) : KfdAllocation{};
        KfdAllocation aProbs = (sh.kind == K_MOE_DOWN) ? rt.alloc(uint64_t(n_slots) * 4u, false) : KfdAllocation{};

        auto release_shape_allocs = [&]() {
            if (aProbs.va) rt.release(aProbs);
            if (aIds.va) rt.release(aIds);
            if (aAdd.va) rt.release(aAdd);
            if (aY.va) rt.release(aY);
            if (aX.va) rt.release(aX);
            if (aWu.va) rt.release(aWu);
            if (aW.va) rt.release(aW);
        };
        auto* pW = aW.va ? static_cast<uint8_t*>(rt.address(aW)) : nullptr;
        auto* pWu = is_dual ? (aWu.va ? static_cast<uint8_t*>(rt.address(aWu)) : nullptr) : nullptr;
        auto* hx = aX.va ? static_cast<float*>(rt.address(aX)) : nullptr;
        auto* hy_init = aY.va ? rt.address(aY) : nullptr;
        auto* ha = (sh.kind == K_GEMV) ? (aAdd.va ? static_cast<float*>(rt.address(aAdd)) : nullptr) : nullptr;
        auto* hi = is_moe ? (aIds.va ? static_cast<int32_t*>(rt.address(aIds)) : nullptr) : nullptr;
        auto* hp = (sh.kind == K_MOE_DOWN) ? (aProbs.va ? static_cast<float*>(rt.address(aProbs)) : nullptr) : nullptr;
        if (!pW || (is_dual && !pWu) || !hx || !hy_init ||
            (sh.kind == K_GEMV && !ha) || (is_moe && !hi) || (sh.kind == K_MOE_DOWN && !hp)) {
            std::fprintf(stderr, "KFD buffer allocation failed for %s: %s\n",
                         sh.shape_key.c_str(), rt.last_error().c_str());
            release_shape_allocs();
            rt.release(ts);
            return 2;
        }

        fill_bytes(pW, ring_bytes, 17u, 3u);
        if (is_dual) fill_bytes(pWu, ring_bytes, 13u, 5u);
        for (uint32_t i = 0; i < sh.K * x_ne1; ++i) hx[i] = float(int((i * 5u + 1u) % 13u) - 6) * 0.25f;
        if (sh.kind == K_GEMV) {
            for (uint32_t i = 0; i < N; ++i) ha[i] = float(int((i * 3u + 2u) % 11u) - 5) * 0.125f;
        }
        if (is_moe) {
            for (uint32_t s = 0; s < n_slots; ++s) hi[s] = int32_t(s);
        }
        if (sh.kind == K_MOE_DOWN) {
            for (uint32_t s = 0; s < n_slots; ++s) hp[s] = 1.0f / float(n_slots);
        }
        if (!rt.mark_host_written()) {
            std::fprintf(stderr, "KFD mark_host_written failed for %s: %s\n",
                         sh.shape_key.c_str(), rt.last_error().c_str());
            release_shape_allocs();
            rt.release(ts);
            return 2;
        }

        struct __attribute__((packed)) GemvArgs { uint64_t w, x, y, add_p; uint32_t n; };
        struct __attribute__((packed)) SwArgs { uint64_t wg, wu, x, y; uint32_t n; };
        struct __attribute__((packed)) MoeGluArgs {
            uint64_t ag, au, x, y, ids, bg, bu;
            uint32_t N, n_slots, x_ne1, glu_op;
            float alpha, limit;
            uint64_t ids_nb0, ag_nb2, au_nb2, x_nb1, y_nb0, y_nb1, bg_nb1, bu_nb1;
        };
        struct __attribute__((packed)) MoeDownArgs {
            uint64_t as, x, probs, y, ids, bd, sa;
            uint32_t N, n_slots, x_ne1, sa_m;
            uint64_t ids_nb0, as_nb2, x_nb1, y_nb0, bd_nb1, sa_nb0, sa_nb1;
        };

        uint32_t iter_ctr = 0;
        auto encode_launch = [&](KfdRuntime::KernelHandle kh, const Cand& c, uint32_t sl, bool test_add) -> bool {
            if (c.waves == 0u || c.rpw == 0u) return false;
            const uint64_t off = uint64_t(sl) * slice_bytes;
            const uint64_t w_va = aW.va + off;
            const uint64_t wu_va = aWu.va + off;
            uint32_t gx = 1, gy = 1, bx = c.waves * 32u;
            GemvArgs ga{}; SwArgs sa{}; MoeGluArgs mga{}; MoeDownArgs mda{};
            const void* ap = nullptr; size_t asz = 0;
            if (sh.kind == K_GEMV) {
                ga = GemvArgs{w_va, aX.va, aY.va, test_add ? aAdd.va : 0ULL, N};
                gx = c.coop ? N : ((N + c.waves * c.rpw - 1u) / (c.waves * c.rpw));
                ap = &ga; asz = sizeof(ga);
            } else if (sh.kind == K_SWIGLU) {
                sa = SwArgs{w_va, wu_va, aX.va, aY.va, N};
                gx = (c.waves == 1u) ? ((N + 3u) >> 2) : N;
                bx = (c.waves == 1u) ? 128u : (c.waves * 32u);
                ap = &sa; asz = sizeof(sa);
            } else if (sh.kind == K_MOE_GLU) {
                mga = MoeGluArgs{
                    w_va, wu_va, aX.va, aY.va, aIds.va, 0ULL, 0ULL,
                    N, n_slots, 1u, 2u, 0.0f, 0.0f,
                    4ULL, mat_bytes, mat_bytes, uint64_t(sh.K) * 4ULL,
                    4ULL, uint64_t(N) * 4ULL, 0ULL, 0ULL
                };
                gx = (N + c.waves * c.rpw - 1u) / (c.waves * c.rpw);
                gy = n_slots;
                ap = &mga; asz = sizeof(mga);
            } else {
                mda = MoeDownArgs{
                    w_va, aX.va, aProbs.va, aY.va, aIds.va, 0ULL, 0ULL,
                    N, n_slots, n_slots, 0u,
                    4ULL, mat_bytes, uint64_t(sh.K) * 4ULL, 4ULL, 0ULL, 0ULL, 0ULL
                };
                gx = (N + c.waves * c.rpw - 1u) / (c.waves * c.rpw);
                ap = &mda; asz = sizeof(mda);
            }
            return rt.launch_handle(kh, gx, gy, 1, bx, 1, 1, ap, asz);
        };
        auto launch_timed = [&](const Cand& c, bool use_slice0, bool test_add = false) -> double {
            if (c.waves == 0u || c.rpw == 0u) return 1e12;
            auto kh = rt.find_kernel(c.symbol.c_str());
            if (!kh) return 1e12;
            const uint32_t reps = use_slice0 ? 1u : burst;
            tsp[0] = 0; tsp[1] = 0;
            if (!rt.barrier()) return 1e12;
            rt.record_timestamp(ts.va);
            for (uint32_t b = 0; b < reps; ++b) {
                const uint32_t sl = use_slice0 ? 0u : (iter_ctr++ % n_slices);
                if (!encode_launch(kh, c, sl, test_add)) return 1e12;
                if (reps > 1u && b + 1u < reps && !rt.barrier()) return 1e12;
            }
            if (!rt.barrier()) return 1e12;
            rt.record_timestamp(ts.va + 8);
            if (!rt.finish()) return 1e12;
            return double(tsp[1] - tsp[0]) * 0.01 / double(reps);
        };

        const size_t nc = sh.cands.size();
        // Choose a non-cooperative, single-wave reference (never trust coop=1 as ground truth).
        size_t ref_idx = 0;
        for (size_t i = 0; i < nc; ++i) {
            if (sh.cands[i].coop == 0 && sh.cands[i].waves == 1 && sh.cands[i].rpw == 1) {
                ref_idx = i;
                break;
            }
        }
        if (sh.cands[ref_idx].coop != 0) {
            for (size_t i = 0; i < nc; ++i) {
                if (sh.cands[i].coop == 0) { ref_idx = i; break; }
            }
        }
        for (int w = 0; w < 6; ++w) (void)launch_timed(sh.cands[ref_idx], false);

        const uint32_t out_elems = N * y_ne1;
        const bool check_add = (sh.kind == K_GEMV);
        auto poison_y = [&]() {
            auto* py = static_cast<uint32_t*>(rt.address(aY));
            for (uint32_t k = 0; k < out_elems; ++k) py[k] = 0x7fc00000u; // quiet NaN
            rt.mark_host_written();
        };
        std::vector<float> ref(out_elems, 0.0f);
        poison_y();
        (void)launch_timed(sh.cands[ref_idx], true, check_add);
        std::memcpy(ref.data(), rt.address(aY), size_t(out_elems) * 4u);
        std::vector<uint8_t> cand_ok(nc, 1);
        for (uint32_t k = 0; k < out_elems; ++k) {
            if (!std::isfinite(ref[k])) { cand_ok[ref_idx] = 0; break; }
        }
        uint32_t n_fail = 0;
        for (size_t i = 0; i < nc; ++i) {
            if (i == ref_idx) continue;
            // Poison aY with NaN before each candidate so partial/skipped writes cannot pass!
            poison_y();
            double tu = launch_timed(sh.cands[i], true, check_add);
            if (tu >= 1e11) { cand_ok[i] = 0; ++n_fail; continue; }
            auto* hy = static_cast<const float*>(rt.address(aY));
            bool finite_ok = true;
            float max_diff = 0.0f;
            float scale = 1.0f;
            for (uint32_t k = 0; k < out_elems; ++k) {
                if (!std::isfinite(hy[k]) || !std::isfinite(ref[k])) { finite_ok = false; break; }
                scale = std::max(scale, std::fabs(ref[k]));
                max_diff = std::max(max_diff, std::fabs(hy[k] - ref[k]));
            }
            if (!finite_ok || max_diff > 1e-4f * scale) {
                cand_ok[i] = 0;
                ++n_fail;
                if (n_fail <= 5) {
                    std::fprintf(stderr, "[scan-parity-FAIL] %s: finite=%d max_diff=%.3e scale=%.3e\n",
                                 sh.cands[i].symbol.c_str(), int(finite_ok), double(max_diff), double(scale));
                }
            }
        }
        if (n_fail > 0) {
            std::fprintf(stderr, "[scan-parity] %s: rejected %u/%zu candidates (tol=1e-4, add_p=%d)\n",
                         sh.shape_key.c_str(), n_fail, nc, int(check_add));
        }
        // Reject impossible >800 GB/s phantom timings (e.g., silent driver skip or bad timestamp)
        const double min_sane_us = double(is_dual ? 2ULL * slice_bytes : slice_bytes) / 1e12 * 1e6; // 1000 GB/s ceiling

        // Flush MALL after slice-0 parity checks, then interleave round-robin across cold bursts!
        for (int w = 0; w < 2; ++w) (void)launch_timed(sh.cands[0], false);
        constexpr int kRounds = 5;
        std::vector<std::vector<double>> times(nc);
        for (int r = 0; r < kRounds; ++r) {
            iter_ctr = (iter_ctr + 3u) % n_slices; // shift ring start across rounds
            for (size_t j = 0; j < nc; ++j) {
                size_t i = (r & 1) ? (nc - 1 - j) : j;
                if (!cand_ok[i]) continue;
                double tu = launch_timed(sh.cands[i], false);
                if (tu >= min_sane_us && tu < 1e11) times[i].push_back(tu);
            }
        }
        auto med_of = [](std::vector<double>& v) -> double {
            if (v.empty()) return 1e12;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        double base_us = med_of(times[ref_idx]);
        size_t best_i = ref_idx;
        double best_us = base_us;
        for (size_t i = 0; i < nc; ++i) {
            if (!cand_ok[i]) continue;
            double u = med_of(times[i]);
            if (u < best_us) { best_us = u; best_i = i; }
        }
        if (!cand_ok[best_i]) {
            std::fprintf(stderr, "[scan-parity] ERROR: no valid candidate for %s!\n", sh.shape_key.c_str());
            return 3;
        }
        const auto& w = sh.cands[best_i];
        const double active_b = double(is_dual ? 2ULL * slice_bytes : slice_bytes);
        const double gbs = (active_b / 1e9) / (best_us / 1e6);
        std::printf("  %-28s N=%6u x%2u (%5.1f MiB) | %2zu cands | WINNER: %-48s | %6.1f us (%5.1f GB/s) [%.2fx]\n",
                    sh.shape_key.c_str(), N, n_slices, active_b / 1048576.0, nc,
                    w.symbol.c_str(), best_us, gbs, base_us / std::max(0.1, best_us));
        out << sh.shape_key << "\t" << w.symbol << "\t" << w.waves << "\t" << w.unroll
            << "\t" << w.rpw << "\t" << w.role << "\t" << best_us << "\t" << base_us << "\t" << w.coop << "\n";

        if (sh.kind == K_MOE_DOWN) rt.release(aProbs);
        if (is_moe) rt.release(aIds);
        if (sh.kind == K_GEMV) rt.release(aAdd);
        rt.release(aY); rt.release(aX); if (is_dual) rt.release(aWu); rt.release(aW);
    }
    rt.release(ts);
    return 0;
}
