#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

struct BenchResult {
    std::string group;
    std::string name;
    double us;
    double flops;   // 0 if bandwidth-bound
    double bytes;
    bool compute_bound;
};

static void fill_random_f32(std::vector<float>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

static void init_tensor_random(ggml_tensor* t, uint32_t seed, float lo = -0.5f, float hi = 0.5f) {
    const int64_t ne = ggml_nelements(t);
    const size_t nb = ggml_nbytes(t);
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> buf(ne);
        fill_random_f32(buf, seed, lo, hi);
        ggml_backend_tensor_set(t, buf.data(), 0, nb);
    } else if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> buf(ne);
        std::mt19937 rng(seed);
        int32_t hi_i = std::max(1, static_cast<int32_t>(hi));
        std::uniform_int_distribution<int32_t> dist(static_cast<int32_t>(lo), hi_i - 1);
        for (int32_t& x : buf) x = dist(rng);
        ggml_backend_tensor_set(t, buf.data(), 0, nb);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<float> fbuf(ne);
        fill_random_f32(fbuf, seed, lo, hi);
        std::vector<ggml_fp16_t> hbuf(ne);
        ggml_fp32_to_fp16_row(fbuf.data(), hbuf.data(), ne);
        ggml_backend_tensor_set(t, hbuf.data(), 0, nb);
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<float> fbuf(ne);
        fill_random_f32(fbuf, seed, lo, hi);
        std::vector<ggml_bf16_t> bbuf(ne);
        ggml_fp32_to_bf16_row(fbuf.data(), bbuf.data(), ne);
        ggml_backend_tensor_set(t, bbuf.data(), 0, nb);
    } else {
        // Fill quantized weights with realistic valid non-zero bit patterns via CPU quantizer on 1 row, tiled across rows
        const int64_t row_elems = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, row_elems);
        const int64_t n_rows = ne / row_elems;
        std::vector<float> frow(row_elems);
        std::vector<uint8_t> qbuf(nb);
        const int64_t unique_rows = std::min<int64_t>(n_rows, 64);
        std::vector<uint8_t> qsample(unique_rows * row_bytes);
        const auto* traits = ggml_get_type_traits(t->type);
        if (traits && traits->from_float_ref) {
            ggml_quantize_init(t->type);
            for (int64_t r = 0; r < unique_rows; ++r) {
                fill_random_f32(frow, seed + static_cast<uint32_t>(r * 17), lo, hi);
                traits->from_float_ref(frow.data(), qsample.data() + r * row_bytes, row_elems);
            }
            for (int64_t r = 0; r < n_rows; ++r) {
                std::memcpy(qbuf.data() + r * row_bytes,
                            qsample.data() + (r % unique_rows) * row_bytes, row_bytes);
            }
        } else {
            // Fallback: deterministic non-zero pseudo-random bytes
            std::mt19937 rng(seed);
            for (size_t i = 0; i < nb; ++i) qbuf[i] = static_cast<uint8_t>(rng() & 0x7fu);
        }
        ggml_backend_tensor_set(t, qbuf.data(), 0, nb);
    }
}

struct GraphRunner {
    ggml_backend_t backend;
    std::string filter;
    double min_sec = 0.25;
    std::vector<BenchResult> results;

    void run(const std::string& group,
             const std::string& name,
             bool compute_bound,
             double flops,
             double bytes,
             const std::function<ggml_tensor*(ggml_context*, std::vector<std::pair<ggml_tensor*, int>>&)>& build) {
        if (!filter.empty() && name.find(filter) == std::string::npos && group.find(filter) == std::string::npos) {
            return;
        }
        const size_t ctx_mem = ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false);
        std::vector<uint8_t> mem(ctx_mem);
        ggml_init_params p{ctx_mem, mem.data(), true};
        ggml_context* ctx = ggml_init(p);
        if (!ctx) return;

        std::vector<std::pair<ggml_tensor*, int>> inputs;
        ggml_tensor* out = build(ctx, inputs);
        if (!out) {
            ggml_free(ctx);
            return;
        }
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
        ggml_build_forward_expand(gf, out);

        // Verify all non-view ops are supported by backend
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor* nd = ggml_graph_node(gf, i);
            if (!ggml_backend_supports_op(backend, nd)) {
                std::printf("  [SKIP unsupported %s] %s\n", ggml_op_name(nd->op), name.c_str());
                ggml_free(ctx);
                return;
            }
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            std::printf("  [SKIP alloc failed] %s\n", name.c_str());
            ggml_free(ctx);
            return;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto* t = inputs[i].first;
            int mode = inputs[i].second;
            if (mode == 0) init_tensor_random(t, 1337u + static_cast<uint32_t>(i * 97), -0.5f, 0.5f);
            else if (mode == 1) init_tensor_random(t, 4242u + static_cast<uint32_t>(i * 53), 0.05f, 1.0f);
            else if (mode == 2) init_tensor_random(t, 7777u + static_cast<uint32_t>(i * 31), 0.0f, static_cast<float>(mode));
            else if (mode < 0) init_tensor_random(t, 9999u + static_cast<uint32_t>(i * 19), 0.0f, static_cast<float>(-mode));
        }

        // Warmup (2 runs)
        for (int w = 0; w < 2; ++w) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::printf("  [FAIL compute] %s\n", name.c_str());
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return;
            }
        }
        ggml_backend_synchronize(backend);

        // Adaptive iteration count to hit >= min_sec
        if (!std::isfinite(min_sec) || min_sec <= 0.0) min_sec = 0.20;
        auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL compute] %s\n", name.c_str());
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return;
        }
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::steady_clock::now();
        double one_sec = std::chrono::duration<double>(t1 - t0).count();
        int iters = std::max(3, std::min(500, static_cast<int>(min_sec / std::max(one_sec, 1e-6))));

        auto ts = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::printf("  [FAIL compute] %s\n", name.c_str());
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return;
            }
        }
        ggml_backend_synchronize(backend);
        auto te = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(te - ts).count() / iters;

        results.push_back({group, name, us, flops, bytes, compute_bound});

        const double sec = std::max(us, 1e-9) * 1e-6;
        const double gbps = (bytes / sec) / 1e9;
        const double tflops = (flops / sec) / 1e12;
        const char* tag = "OK";
        if (compute_bound) {
            if (tflops >= 45.0) tag = "PEAK>=45T";
            else if (tflops >= 30.0) tag = "GOOD";
            else if (tflops >= 15.0) tag = "GAP";
            else tag = "HUGE_GAP!";
            std::printf("  %-14s | %-38s | %9.1f us | %6.2f TFLOPS (%5.1f%% of 50T) | %6.1f GB/s | %-10s\n",
                        group.c_str(), name.c_str(), us, tflops, 100.0 * tflops / 50.0, gbps, tag);
        } else {
            if (gbps >= 245.0) tag = "BEYOND_BUS!";
            else if (gbps >= 210.0) tag = "NEAR_BUS";
            else if (gbps >= 140.0) tag = "GAP";
            else tag = "HUGE_GAP!";
            std::printf("  %-14s | %-38s | %9.1f us | %6.2f TFLOPS                  | %6.1f GB/s (%5.1f%%) | %-11s\n",
                        group.c_str(), name.c_str(), us, tflops, gbps, 100.0 * gbps / 242.0, tag);
        }
        std::fflush(stdout);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string backend_path = "";
    std::string filter = "";
    double min_sec = 0.20;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) filter = argv[++i];
        else if (std::strcmp(argv[i], "--sec") == 0 && i + 1 < argc) min_sec = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) backend_path = argv[++i];
    }

    ggml_backend_load_all();
    if (!backend_path.empty()) {
        ggml_backend_load(backend_path.c_str());
    } else if (const char* envp = std::getenv("GGML_BACKEND_PATH")) {
        ggml_backend_load(envp);
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("KFD0");
    if (!dev) {
        std::fprintf(stderr, "ERROR: KFD0 device not found (set GGML_BACKEND_PATH or --lib)\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::fprintf(stderr, "ERROR: failed to init KFD0\n");
        return 1;
    }

    std::printf("=====================================================================================================================\n");
    std::printf(" KFD0 Universal All-Kernels Roofline Suite (Strix Halo gfx1151: 50.0 TFLOPS WMMA / 242 GB/s DRAM / 900 GB/s MALL)\n");
    std::printf("=====================================================================================================================\n");
    std::printf("  %-14s | %-38s | %12s | %-30s | %-19s | %s\n",
                "Family", "Benchmark", "Latency", "Compute (vs 50 TFLOPS)", "Bandwidth (vs 242)", "Verdict");
    std::printf("---------------------------------------------------------------------------------------------------------------------\n");

    GraphRunner R{backend, filter, min_sec, {}};

    // -------------------------------------------------------------------------
    // 1. COMPUTE-BOUND GEMM (4096^3 peak & 4096x512x14336 LLM prefill) - ALL KEY TYPES
    // -------------------------------------------------------------------------
    const ggml_type gemm_types[] = {
        GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32,
        GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_MXFP4, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3,
        GGML_TYPE_Q1_0, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S,
    };
    for (ggml_type t : gemm_types) {
        const int64_t K = 4096, N = 4096, M = 4096;
        const double flops = 2.0 * K * N * M;
        const double bytes = static_cast<double>(ggml_row_size(t, K)) * N +
                             static_cast<double>(K) * M * 4.0 +
                             static_cast<double>(N) * M * 4.0;
        std::string nm = std::string("GEMM_4096^3_") + ggml_type_name(t);
        R.run("GEMM_PEAK", nm, true, flops, bytes, [&](ggml_context* ctx, auto& ins) {
            ggml_tensor* a = ggml_new_tensor_2d(ctx, t, K, N);
            ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            ins.push_back({a, 0}); ins.push_back({b, 0});
            if (t == GGML_TYPE_NVFP4 || t == GGML_TYPE_F8_E4M3) {
                ggml_tensor* sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ins.push_back({sa, 1});
                return ggml_mul_mat_ext(ctx, a, b, sa, nullptr);
            }
            return ggml_mul_mat(ctx, a, b);
        });
    }
    // Also explicitly test F16 B (caught 45x gap when B is F16!)
    R.run("GEMM_PEAK", "GEMM_4096^3_f16_x_f16B", true, 2.0 * 4096 * 4096 * 4096,
          4096.0 * 4096 * 8.0, [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4096, 4096);
              ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4096, 4096);
              ins.push_back({a, 0}); ins.push_back({b, 0});
              return ggml_mul_mat(ctx, a, b);
          });
    for (ggml_type t : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        const int64_t K = 4096, N = 14336, M = 512;
        const double flops = 2.0 * K * N * M;
        const double bytes = static_cast<double>(ggml_row_size(t, K)) * N + K * M * 4.0 + N * M * 4.0;
        R.run("GEMM_PP512", std::string("PP512_4096x14336_") + ggml_type_name(t), true, flops, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* a = ggml_new_tensor_2d(ctx, t, K, N);
                  ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                  ins.push_back({a, 0}); ins.push_back({b, 0});
                  return ggml_mul_mat(ctx, a, b);
              });
    }

    // -------------------------------------------------------------------------
    // 2. DECODE MATVEC (m=1) & MULTI-ROW BATCH DECODE (m=4)
    // -------------------------------------------------------------------------
    for (ggml_type t : {GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
                        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS}) {
        const int64_t K = 4096, N = 14336;
        const double bytes = static_cast<double>(ggml_row_size(t, K)) * N + K * 4.0 + N * 4.0;
        R.run("MATVEC_M1", std::string("MV1_4096x14336_") + ggml_type_name(t), false, 2.0 * K * N, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* a = ggml_new_tensor_2d(ctx, t, K, N);
                  ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
                  ins.push_back({a, 0}); ins.push_back({b, 0});
                  return ggml_mul_mat(ctx, a, b);
              });
    }
    for (ggml_type t : {GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        const int64_t K = 4096, N = 14336, M = 4;
        // Effective bytes if weights were read M times (measures batching amplification!)
        const double eff_bytes = static_cast<double>(ggml_row_size(t, K)) * N * M;
        R.run("MATVEC_M4", std::string("MV4_effBW_4096x14336_") + ggml_type_name(t), false, 2.0 * K * N * M, eff_bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* a = ggml_new_tensor_2d(ctx, t, K, N);
                  ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                  ins.push_back({a, 0}); ins.push_back({b, 0});
                  return ggml_mul_mat(ctx, a, b);
              });
    }

    // Fused FFN micro-model (RMS_NORM + MUL -> Gate + Up + SwiGLU -> Down + Add)
    for (ggml_type t : {GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        const int64_t D = 4096, FF = 11008;
        const double bytes = static_cast<double>(ggml_row_size(t, D)) * FF * 2.0 +
                             static_cast<double>(ggml_row_size(t, FF)) * D;
        R.run("FFN_DECODE", std::string("FFN_block_m1_") + ggml_type_name(t), false, 6.0 * D * FF, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
                  ggml_tensor* nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                  ggml_tensor* wg = ggml_new_tensor_2d(ctx, t, D, FF);
                  ggml_tensor* wu = ggml_new_tensor_2d(ctx, t, D, FF);
                  ggml_tensor* wd = ggml_new_tensor_2d(ctx, t, FF, D);
                  ins.push_back({x, 0}); ins.push_back({nw, 1});
                  ins.push_back({wg, 0}); ins.push_back({wu, 0}); ins.push_back({wd, 0});
                  ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), nw);
                  ggml_tensor* g = ggml_mul_mat(ctx, wg, xn);
                  ggml_tensor* u = ggml_mul_mat(ctx, wu, xn);
                  ggml_tensor* h = ggml_mul(ctx, ggml_silu(ctx, g), u);
                  ggml_tensor* d = ggml_mul_mat(ctx, wd, h);
                  return ggml_add(ctx, d, x);
              });
    }

    // -------------------------------------------------------------------------
    // 3. MoE MUL_MAT_ID (Qwen4-35B exact 256x8 & 128x8, decode n=1 & prefill n=512)
    // -------------------------------------------------------------------------
    for (ggml_type t : {GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}) {
        // Decode n=1 (256 experts, 8 active, m=512, k=2048 -> Qwen4-35B exact!)
        const int64_t E = 256, U = 8, K = 2048, N = 512;
        const double bytes_d = static_cast<double>(ggml_row_size(t, K)) * N * U;
        R.run("MOE_DEC", std::string("MoE_n1_256e8u_2048x512_") + ggml_type_name(t), false, 2.0 * K * N * U, bytes_d,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* as = ggml_new_tensor_3d(ctx, t, K, N, E);
                  ggml_tensor* b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                  ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, 1);
                  ins.push_back({as, 0}); ins.push_back({b, 0}); ins.push_back({ids, -static_cast<int>(E)});
                  return ggml_mul_mat_id(ctx, as, b, ids);
              });
        // Prefill n=512 (256 experts, 8 active -> avg 16 tok/expert!)
        const int64_t T = 512;
        const double flops_p = 2.0 * K * N * U * T;
        const double bytes_p = static_cast<double>(ggml_row_size(t, K)) * N * E + K * T * 4.0 + N * U * T * 4.0;
        R.run("MOE_PP512", std::string("MoE_n512_256e8u_2048x512_") + ggml_type_name(t), true, flops_p, bytes_p,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* as = ggml_new_tensor_3d(ctx, t, K, N, E);
                  ggml_tensor* b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
                  ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
                  ins.push_back({as, 0}); ins.push_back({b, 0}); ins.push_back({ids, -static_cast<int>(E)});
                  return ggml_mul_mat_id(ctx, as, b, ids);
              });
    }

    // -------------------------------------------------------------------------
    // 4. FLASH ATTENTION (D=128 & D=256, prefill & decode, F16 & Q8_0 KV)
    // -------------------------------------------------------------------------
    for (int D : {128, 256}) {
        const int64_t H = 16, HKV = 2, NQ = 512, NKV = 4096;
        const double flops = 4.0 * H * NQ * NKV * D;
        const double bytes = (2.0 * HKV * NKV * D * 2.0) + (H * NQ * D * 8.0);
        R.run("FA_PREFILL", "FA_pp512_kv4096_D" + std::to_string(D) + "_f16", true, flops, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NQ, H, 1);
                  ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, HKV, 1);
                  ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, NKV, HKV, 1);
                  ins.push_back({q, 0}); ins.push_back({k, 0}); ins.push_back({v, 0});
                  return ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / std::sqrt((float)D), 0.0f, 0.0f);
              });
        for (ggml_type kvt : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            const int64_t NKV_D = 16384;
            const double bytes_d = 2.0 * HKV * NKV_D * ggml_row_size(kvt, D);
            R.run("FA_DECODE", "FA_dec_kv16k_D" + std::to_string(D) + "_" + ggml_type_name(kvt), false,
                  4.0 * H * NKV_D * D, bytes_d, [&](ggml_context* ctx, auto& ins) {
                      ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, H, 1);
                      ggml_tensor* k = ggml_new_tensor_4d(ctx, kvt, D, NKV_D, HKV, 1);
                      ggml_tensor* v = ggml_new_tensor_4d(ctx, kvt, D, NKV_D, HKV, 1);
                      ins.push_back({q, 0}); ins.push_back({k, 0}); ins.push_back({v, 0});
                      return ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / std::sqrt((float)D), 0.0f, 0.0f);
                  });
        }
    }

    // -------------------------------------------------------------------------
    // 5. RECURRENT / LINEAR ATTN: GATED_DELTA_NET, SSM_CONV, SSM_SCAN, RWKV6/7, GLA
    // -------------------------------------------------------------------------
    for (int64_t T : {1, 512}) {
        const int64_t S = 128, H = 32;
        const double bytes = (S * S * H * 8.0) + (T * S * H * 16.0);
        R.run("GDN", "GATED_DELTA_NET_S128_H32_T" + std::to_string(T), false, 6.0 * T * S * S * H, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
                  ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
                  ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
                  ggml_tensor* g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
                  ggml_tensor* beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
                  ggml_tensor* state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);
                  ins.push_back({q, 0}); ins.push_back({k, 0}); ins.push_back({v, 0});
                  ins.push_back({g, 0}); ins.push_back({beta, 1}); ins.push_back({state, 0});
                  return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
              });
    }
    {
        const int64_t D = 8192, K = 4, T = 512;
        R.run("SSM", "SSM_CONV_d8192_k4_T512", false, 2.0 * D * K * T, D * (T + K) * 8.0,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T + K - 1, D, 1);
                  ggml_tensor* c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, D);
                  ins.push_back({sx, 0}); ins.push_back({c, 0});
                  return ggml_ssm_conv(ctx, sx, c);
              });
        const int64_t DS = 128, NH = 16, HD = 64, L = 512;
        R.run("SSM", "SSM_SCAN_ds128_h16_T512", false, 6.0 * DS * NH * HD * L,
              (DS * HD * NH * 8.0) + (L * NH * HD * 16.0), [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* s0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DS, HD, NH, 1);
                  ggml_tensor* x  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HD, NH, L, 1);
                  ggml_tensor* dt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NH, L, 1);
                  ggml_tensor* A  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, NH);
                  ggml_tensor* B  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DS, 1, L, 1);
                  ggml_tensor* C  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DS, 1, L, 1);
                  ggml_tensor* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
                  ins.push_back({s0, 0}); ins.push_back({x, 0}); ins.push_back({dt, 1});
                  ins.push_back({A, 0}); ins.push_back({B, 0}); ins.push_back({C, 0}); ins.push_back({ids, -1});
                  return ggml_ssm_scan(ctx, s0, x, dt, A, B, C, ids, 1);
              });
        // RWKV_WKV6 & RWKV_WKV7 & GLA
        const int64_t RW_S = 64, RW_H = 32, RW_T = 512;
        R.run("RWKV_GLA", "RWKV_WKV6_S64_H32_T512", false, 6.0 * RW_S * RW_S * RW_H * RW_T,
              RW_T * RW_H * RW_S * 24.0 + RW_H * RW_S * RW_S * 8.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* tf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, RW_S, RW_H);
                  ggml_tensor* td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* st = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, RW_S * RW_S * RW_H);
                  ins.push_back({k,0}); ins.push_back({v,0}); ins.push_back({r,0});
                  ins.push_back({tf,0}); ins.push_back({td,0}); ins.push_back({st,0});
                  return ggml_rwkv_wkv6(ctx, k, v, r, tf, td, st);
              });
        R.run("RWKV_GLA", "RWKV_WKV7_S64_H32_T512", false, 8.0 * RW_S * RW_S * RW_H * RW_T,
              RW_T * RW_H * RW_S * 28.0 + RW_H * RW_S * RW_S * 8.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, RW_S, RW_H, RW_T);
                  ggml_tensor* st = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, RW_S * RW_S * RW_H);
                  ins.push_back({r,0}); ins.push_back({w,1}); ins.push_back({k,0});
                  ins.push_back({v,0}); ins.push_back({a,0}); ins.push_back({b,0}); ins.push_back({st,0});
                  return ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, st);
              });
        R.run("RWKV_GLA", "GLA_S128_H16_T512", false, 6.0 * 128 * 128 * 16 * 512,
              512.0 * 16 * 128 * 20.0 + 16.0 * 128 * 128 * 8.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 512, 1);
                  ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 512, 1);
                  ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 512, 1);
                  ggml_tensor* g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, 512, 1);
                  ggml_tensor* st = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128 * 128 * 16);
                  ins.push_back({k,0}); ins.push_back({v,0}); ins.push_back({q,0});
                  ins.push_back({g,0}); ins.push_back({st,0});
                  return ggml_gated_linear_attn(ctx, k, v, q, g, st, 0.1f);
              });
    }

    // -------------------------------------------------------------------------
    // 6. VISION / CONV: CONV_2D, CONV_3D, CONV_TRANSPOSE_1D/2D, IM2COL
    // -------------------------------------------------------------------------
    R.run("CONV", "CONV_2D_128x128_c128_to_256_k3", true,
          2.0 * 128 * 128 * 256 * 128 * 9, (128*128*128 + 128*128*256 + 128*256*9) * 4.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* ker = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 128, 256);
              ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, 128, 1);
              ins.push_back({ker,0}); ins.push_back({inp,0});
              return ggml_conv_2d(ctx, ker, inp, 1, 1, 1, 1, 1, 1);
          });
    R.run("CONV", "CONV_3D_32x32x16_c64_to_128_k3", true,
          2.0 * 32 * 32 * 16 * 128 * 64 * 27, (32*32*16*64 + 32*32*16*128) * 4.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* ker = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, 64 * 128);
              ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 32, 16, 64);
              ins.push_back({ker,0}); ins.push_back({inp,0});
              return ggml_conv_3d(ctx, ker, inp, 64, 1, 1, 1, 1, 1, 1, 1, 1, 1);
          });
    R.run("CONV", "CONV_TRANSPOSE_2D_256x256_c256_to_16", true,
          2.0 * 258 * 258 * 16 * 256 * 9, (256*256*256 + 258*258*16) * 4.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* ker = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 16, 256);
              ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 256, 256, 1);
              ins.push_back({ker,0}); ins.push_back({inp,0});
              return ggml_conv_transpose_2d_p0(ctx, ker, inp, 1);
          });
    R.run("CONV", "IM2COL_32x32_c2560_k3", false, 0.0, 32.0 * 32 * 2560 * 9 * 4.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* ker = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 2560, 1);
              ggml_tensor* inp = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 32, 2560, 1);
              ins.push_back({ker,0}); ins.push_back({inp,0});
              return ggml_im2col(ctx, ker, inp, 1, 1, 1, 1, 1, 1, true, GGML_TYPE_F32);
          });

    // -------------------------------------------------------------------------
    // 7. QWEN4 SPARSE INDEXING & HYPER-CONNECTIONS
    // -------------------------------------------------------------------------
    for (int64_t T : {1, 512}) {
        const int64_t NKV = 8192, HSK = 128, NH = 4;
        R.run("QWEN4_OPS", "LIGHTNING_INDEXER_kv8k_T" + std::to_string(T), false,
              2.0 * NKV * T * NH * HSK, (NKV * HSK + T * NH * HSK + NKV * T) * 4.0,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HSK, NH, T, 1);
                  ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HSK, 1, NKV, 1);
                  ggml_tensor* w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, NH, T, 1, 1);
                  ggml_tensor* m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, T, 1, 1);
                  ins.push_back({q,0}); ins.push_back({k,0}); ins.push_back({w,0}); ins.push_back({m,0});
                  return ggml_lightning_indexer(ctx, q, k, w, m);
              });
        R.run("QWEN4_OPS", "TOP_K_MASK_kv8k_top2k_T" + std::to_string(T), false, 0.0,
              NKV * T * 4.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, NKV, T, 1, 1);
                  ggml_tensor* topk = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2048, T, 1, 1);
                  ggml_tensor* score = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, NKV, T, 1, 1);
                  ins.push_back({mask,0}); ins.push_back({topk,-static_cast<int>(NKV)}); ins.push_back({score,1});
                  return ggml_top_k_mask(ctx, mask, topk, score, nullptr, nullptr);
              });
        R.run("QWEN4_OPS", "DSV4_HC_PRE_2048x4_T" + std::to_string(T), false, 0.0,
              2048.0 * 4 * T * 8.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T);
                  ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T);
                  ins.push_back({x,0}); ins.push_back({w,0});
                  return ggml_dsv4_hc_pre_gated(ctx, x, w, 1.0f);
              });
        R.run("QWEN4_OPS", "DSV4_HC_POST_2048x4_T" + std::to_string(T), false, 0.0,
              2048.0 * 4 * T * 8.0, [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, T);
                  ggml_tensor* res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, T);
                  ggml_tensor* p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, T);
                  ins.push_back({x,0}); ins.push_back({res,0}); ins.push_back({p,0});
                  return ggml_dsv4_hc_post(ctx, x, res, p, nullptr);
              });
    }

    // -------------------------------------------------------------------------
    // 8. QUANTIZERS, ELEMENTWISE, SORT, NORMS
    // -------------------------------------------------------------------------
    for (ggml_type qt : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
        const int64_t N = 4096, K = 4096;
        const double bytes = K * N * 4.0 + static_cast<double>(ggml_row_size(qt, K)) * N;
        R.run("QUANT", std::string("QUANT_16M_f32_to_") + ggml_type_name(qt), false, 0.0, bytes,
              [&](ggml_context* ctx, auto& ins) {
                  ggml_tensor* src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                  ggml_tensor* dst = ggml_new_tensor_2d(ctx, qt, K, N);
                  ins.push_back({src, 0});
                  return ggml_cpy(ctx, src, dst);
              });
    }
    R.run("ELEM", "BINARY_BCAST_add_4096x512_bcast1", false, 0.0, 4096.0 * 512 * 8.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 512);
              ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
              ins.push_back({a,0}); ins.push_back({b,0});
              return ggml_add(ctx, a, b);
          });
    R.run("ELEM", "ARGSORT_8192x64", false, 0.0, 8192.0 * 64 * 8.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 64);
              ins.push_back({a,0});
              return ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC);
          });
    R.run("ELEM", "RMS_NORM_4096x512", false, 0.0, 4096.0 * 512 * 8.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 512);
              ins.push_back({a,0});
              return ggml_rms_norm(ctx, a, 1e-6f);
          });
    R.run("ELEM", "SOFT_MAX_8192x512", false, 0.0, 8192.0 * 512 * 8.0,
          [&](ggml_context* ctx, auto& ins) {
              ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 512);
              ins.push_back({a,0});
              return ggml_soft_max(ctx, a);
          });

    std::printf("---------------------------------------------------------------------------------------------------------------------\n");
    std::printf("Completed %zu benchmarks.\n", R.results.size());
    ggml_backend_free(backend);
    return 0;
}
