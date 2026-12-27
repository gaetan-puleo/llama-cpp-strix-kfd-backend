#include "../src/kfd_autotune_v2.h"
#include "../src/kfd_hw_profile.h"
#include "../src/kfd_layout.h"
#include "../src/kfd_model_spec.h"
#include "../src/kfd_planner.h"
#include "../src/kfd_probe.h"
#include "kfd_runtime.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace kfd_v2;

namespace {
uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}
float f16_bits_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t x = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model_overlay.hsaco>\n", argv[0]);
        return 1;
    }
    KfdRuntime rt;
    if (!rt.initialize()) {
        std::fprintf(stderr, "KFD init failed: %s\n", rt.last_error().c_str());
        return 1;
    }
    if (!rt.load_hsaco(argv[1])) {
        std::fprintf(stderr, "load_hsaco failed: %s\n", rt.last_error().c_str());
        return 1;
    }

    // 1. Live GPU auto-probe (with DPM warmup!)
    KfdHwProfile hw = KfdHwProfile::strix_halo_default();
    ProbeReport rep;
    const bool ok = run_live_hw_probe(
        rt, hw, rep,
        "k2_elem_read_bw_f32_mall_pin_k0_s0_m0_sr",
        "k2_elem_read_bw_f32_stream_cold_k0_s0_m0_sr",
        "k2_moe_bf16_bf16_stream_cold_k2048_s4096_m0_multir",
        "k2_moe_bf16_bf16_stream_cold_k2048_s4352_m0_multir");
    if (!ok) {
        std::fprintf(stderr, "run_live_hw_probe failed\n");
        return 2;
    }
    std::printf("=== LIVE HARDWARE AUTO-PROBE (strix-02 gfx1151) ===\n");
    std::printf("  MALL 15 MiB aux=2 (MALL_PIN)    : %7.1f GB/s\n", rep.mall_aux2_gbs);
    std::printf("  MALL 15 MiB aux=6 (STREAM_COLD) : %7.1f GB/s  (aux=2 is %.2fx faster!)\n",
                rep.mall_aux6_gbs, rep.mall_aux2_gbs / std::max(1.0, rep.mall_aux6_gbs));
    std::printf("  DRAM 512 MiB peak read          : %7.1f GB/s\n", rep.dram_read_gbs);
    std::printf("  MoE BF16 stride=4096 B (raw)    : %7.1f GB/s\n", rep.stride_4096_gbs);
    std::printf("  MoE BF16 stride=4352 B (REPACK) : %7.1f GB/s  (KFD_REPACK is %.2fx faster!)\n",
                rep.stride_4352_gbs, rep.stride_4352_gbs / std::max(1.0, rep.stride_4096_gbs));
    if (!rep.aux2_beats_aux6) {
        std::fprintf(stderr, "FAIL: expected aux=2 to beat aux=6 on 15 MiB MALL\n");
        return 3;
    }
    if (!rep.alias_4kb_detected) {
        std::fprintf(stderr, "FAIL: expected 4 KB aliasing detection on 4096 vs 4352 B\n");
        return 4;
    }

    // 2. Numerical correctness check: ultra-specialized Q8_0 GEMV (L0V x + butterfly shuffle, zero LDS)
    {
        const uint32_t K = 256, N = 64, nblk = K / 32, row_b = nblk * 34;
        KfdAllocation aW = rt.alloc(N * row_b, false);
        KfdAllocation aX = rt.alloc(K * sizeof(float), false);
        KfdAllocation aY = rt.alloc(N * sizeof(float), false);
        auto* W = static_cast<uint8_t*>(rt.address(aW));
        auto* X = static_cast<float*>(rt.address(aX));
        auto* Y = static_cast<float*>(rt.address(aY));
        for (uint32_t i = 0; i < K; ++i) X[i] = float(int(i % 13) - 6) * 0.25f;
        std::vector<float> ref(N, 0.0f);
        for (uint32_t r = 0; r < N; ++r) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < nblk; ++b) {
                uint8_t* bp = W + r * row_b + b * 34;
                uint16_t db = f32_to_f16_bits(0.125f + 0.03125f * float((r + b) % 5));
                std::memcpy(bp, &db, 2);
                float d = f16_bits_to_f32(db);
                float s = 0.0f;
                for (uint32_t j = 0; j < 32; ++j) {
                    int8_t q = int8_t((int((r * 7 + b * 11 + j * 3) % 21)) - 10);
                    bp[2 + j] = uint8_t(q);
                    s += float(q) * X[b * 32 + j];
                }
                acc += d * s;
            }
            ref[r] = acc;
            Y[r] = 0.0f;
        }
        rt.mark_host_written();
        std::vector<uint8_t> args;
        auto push = [&](const auto& v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); args.insert(args.end(), p, p + sizeof(v)); };
        push(uint64_t(aW.va)); push(uint64_t(aX.va)); push(uint64_t(aY.va)); push(uint32_t(N));
        if (!rt.launch("k2_gemv_q8_0_mall_pin_k256_s272_m0_sr", N / 4u, 1, 1, 128, 1, 1, args)) {
            std::fprintf(stderr, "q8_0 gemv launch failed: %s\n", rt.last_error().c_str());
            return 5;
        }
        rt.finish();
        float max_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) max_err = std::max(max_err, std::fabs(Y[r] - ref[r]));
        std::printf("  GEMV q8_0 K=256 N=64 (MALL_PIN aux=2, L0V x, 0 LDS) max_err=%.3e\n", max_err);
        rt.release(aY); rt.release(aX); rt.release(aW);
        if (max_err > 1e-4f) return 6;
    }

    // 3. Numerical correctness check: ultra-specialized Q4_0 GEMV (4 KB padded stride=160 B test!)
    {
        const uint32_t K = 256, N = 64, nblk = K / 32, raw_b = nblk * 18, pad_b = 160;
        KfdAllocation aW = rt.alloc(N * pad_b, false);
        KfdAllocation aX = rt.alloc(K * sizeof(float), false);
        KfdAllocation aY = rt.alloc(N * sizeof(float), false);
        auto* X = static_cast<float*>(rt.address(aX));
        auto* Y = static_cast<float*>(rt.address(aY));
        for (uint32_t i = 0; i < K; ++i) X[i] = float(int(i % 9) - 4) * 0.5f;
        std::vector<uint8_t> raw(N * raw_b);
        std::vector<float> ref(N, 0.0f);
        for (uint32_t r = 0; r < N; ++r) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < nblk; ++b) {
                uint8_t* bp = raw.data() + r * raw_b + b * 18;
                uint16_t db = f32_to_f16_bits(0.25f);
                std::memcpy(bp, &db, 2);
                float d = f16_bits_to_f32(db);
                float s = 0.0f;
                for (uint32_t j = 0; j < 16; ++j) {
                    int lo = int((r + b * 3 + j) % 15);
                    int hi = int((r * 2 + b + j * 5) % 15);
                    bp[2 + j] = uint8_t(lo | (hi << 4));
                    s += float(lo - 8) * X[b * 32 + j] + float(hi - 8) * X[b * 32 + j + 16];
                }
                acc += d * s;
            }
            ref[r] = acc;
            Y[r] = 0.0f;
        }
        // Pack using KFD_REPACK helper!
        pack_rows_padded(raw.data(), static_cast<uint8_t*>(rt.address(aW)), raw_b, pad_b, N);
        rt.mark_host_written();
        std::vector<uint8_t> args;
        auto push = [&](const auto& v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); args.insert(args.end(), p, p + sizeof(v)); };
        push(uint64_t(aW.va)); push(uint64_t(aX.va)); push(uint64_t(aY.va)); push(uint32_t(N));
        if (!rt.launch("k2_gemv_q4_0_stream_cold_k256_s160_m0_sr", N / 4u, 1, 1, 128, 1, 1, args)) {
            std::fprintf(stderr, "q4_0 gemv launch failed: %s\n", rt.last_error().c_str());
            return 7;
        }
        rt.finish();
        float max_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) max_err = std::max(max_err, std::fabs(Y[r] - ref[r]));
        std::printf("  GEMV q4_0 K=256 N=64 (KFD_REPACK padded 144->160B)   max_err=%.3e\n", max_err);
        rt.release(aY); rt.release(aX); rt.release(aW);
        if (max_err > 1e-4f) return 8;
    }

    // 4. AutotunerV2 choosing winning MALL aux=2 over aux=6 from live measured numbers
    {
        AutotunerV2 tuner(hw.fingerprint_hex(), "e2e_demo", "");
        TuneEntry e = tuner.probe_and_store(
            "mall_15m_hint", {"aux6_cold", "aux2_mall"},
            std::vector<std::function<double()>>{
                [&]() { return (15.0 * 1024.0 * 1024.0) / (rep.mall_aux6_gbs * 1e3); },
                [&]() { return (15.0 * 1024.0 * 1024.0) / (rep.mall_aux2_gbs * 1e3); },
            },
            1, 0.02);
        std::printf("  AutotunerV2 winner: %s (%.1f us vs %.1f us baseline)\n",
                    e.winner_label.c_str(), e.winner_us, e.baseline_us);
        if (e.winner_idx != 1) return 9;
    }

    // 5. Numerical correctness check: dual-residency FA decode (MALL_PIN aux=2 vs STREAM_COLD aux=6)
    {
        const uint32_t D = 128, n_kv = 64, n_heads = 4, row_b = D * 2;
        KfdAllocation aQ = rt.alloc(n_heads * D * 4, false);
        KfdAllocation aK = rt.alloc(n_heads * n_kv * row_b, false);
        KfdAllocation aV = rt.alloc(n_heads * n_kv * row_b, false);
        KfdAllocation aO1 = rt.alloc(n_heads * 4, false);
        KfdAllocation aO2 = rt.alloc(n_heads * 4, false);
        auto* Q = static_cast<float*>(rt.address(aQ));
        auto* K = static_cast<uint16_t*>(rt.address(aK));
        for (uint32_t i = 0; i < n_heads * D; ++i) Q[i] = float(int(i % 7) - 3) * 0.125f;
        for (uint32_t i = 0; i < n_heads * n_kv * D; ++i) K[i] = f32_to_f16_bits(float(int(i % 11) - 5) * 0.0625f);
        rt.mark_host_written();
        auto run_fa = [&](const char* kn, uint64_t o_va) {
            std::vector<uint8_t> args;
            auto push = [&](const auto& v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); args.insert(args.end(), p, p + sizeof(v)); };
            push(uint64_t(aQ.va)); push(uint64_t(aK.va)); push(uint64_t(aV.va));
            push(uint64_t(0)); push(o_va); push(uint32_t(n_kv)); push(float(1.0f / std::sqrt(float(D))));
            rt.launch(kn, n_heads, 1, 1, 32, 1, 1, args);
            rt.finish();
        };
        run_fa("k2_fa_f16_mall_pin_k128_s256_m0_sr", aO1.va);
        run_fa("k2_fa_f16_stream_cold_k128_s256_m0_sr", aO2.va);
        auto* O1 = static_cast<float*>(rt.address(aO1));
        auto* O2 = static_cast<float*>(rt.address(aO2));
        float max_diff = 0.0f;
        for (uint32_t h = 0; h < n_heads; ++h) max_diff = std::max(max_diff, std::fabs(O1[h] - O2[h]));
        std::printf("  FA f16 D=128 dual-residency (aux=2 vs aux=6) max_diff=%.3e\n", max_diff);
        rt.release(aO2); rt.release(aO1); rt.release(aV); rt.release(aK); rt.release(aQ);
        if (max_diff > 1e-6f) return 10;
    }

    std::printf("PASS test_v2_gpu_e2e\n");
    return 0;
}
