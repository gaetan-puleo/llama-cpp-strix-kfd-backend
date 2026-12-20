#include "kfd_runtime.h"
#include "kfd_tuning.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string hsaco;
    uint32_t elem_n = 1u << 20;
    uint32_t matmul_n = 256;
    uint32_t matmul_m = 64;
    uint32_t matmul_k = 512;
    int warmup = -1;
    int iters = -1;
    std::string write_config;
};

bool path_exists(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

std::string find_hsaco(const std::string& requested) {
    if (!requested.empty() && path_exists(requested.c_str())) return requested;
    if (const char* env = std::getenv("GGML_KFD_HSACO")) {
        if (env[0] && path_exists(env)) return env;
    }
#ifdef KFD_HSACO_PATH
    if (path_exists(KFD_HSACO_PATH)) return KFD_HSACO_PATH;
#endif
    for (const char* candidate : {"build/kfd_kernels.hsaco", "kfd_kernels.hsaco",
                                  "kernels/kfd_kernels.hsaco"}) {
        if (path_exists(candidate)) return candidate;
    }
    return requested;
}

bool parse_u32(const char* text, uint32_t& out) {
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (!end || *end != '\0' || value > 0xffffffffUL) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

void build_copy_args(std::vector<uint8_t>& args, uint64_t src, uint64_t dst, uint32_t n) {
    args.assign(32, 0);
    std::memcpy(args.data() + 0, &src, sizeof(src));
    std::memcpy(args.data() + 8, &dst, sizeof(dst));
    std::memcpy(args.data() + 16, &n, sizeof(n));
}

void build_binary_args(std::vector<uint8_t>& args, uint64_t a, uint64_t b,
                       uint64_t dst, uint32_t n) {
    args.assign(32, 0);
    std::memcpy(args.data() + 0, &a, sizeof(a));
    std::memcpy(args.data() + 8, &b, sizeof(b));
    std::memcpy(args.data() + 16, &dst, sizeof(dst));
    std::memcpy(args.data() + 24, &n, sizeof(n));
}

void build_scale_args(std::vector<uint8_t>& args, uint64_t src, uint64_t dst,
                      float scale, uint32_t n) {
    args.assign(32, 0);
    std::memcpy(args.data() + 0, &src, sizeof(src));
    std::memcpy(args.data() + 8, &dst, sizeof(dst));
    std::memcpy(args.data() + 16, &scale, sizeof(scale));
    std::memcpy(args.data() + 20, &n, sizeof(n));
}

template <typename Fn>
double time_us(KfdRuntime& runtime, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        if (!fn()) return -1.0;
    }
    if (!runtime.finish()) return -1.0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!fn()) return -1.0;
    }
    if (!runtime.finish()) return -1.0;
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(end - start).count() / iters;
}

double bench_one(KfdRuntime& runtime, int warmup, int iters,
                 const char* name, uint32_t gx, uint32_t gy,
                 uint32_t bx, uint32_t by, const std::vector<uint8_t>& args) {
    return time_us(runtime, warmup, iters, [&]() {
        return runtime.launch(name, gx, gy, 1, bx, by, 1, args);
    });
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    KfdTuning tuning = KfdTuning::load();
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> const char* {
            return (i + 1 < argc) ? argv[++i] : nullptr;
        };
        if (arg == "--hsaco") {
            const char* v = next(); if (!v) return 2; opt.hsaco = v;
        } else if (arg == "--elem") {
            const char* v = next(); if (!v || !parse_u32(v, opt.elem_n)) return 2;
        } else if (arg == "--matmul") {
            const char* n = next(); const char* m = next(); const char* k = next();
            if (!n || !m || !k || !parse_u32(n, opt.matmul_n) ||
                !parse_u32(m, opt.matmul_m) || !parse_u32(k, opt.matmul_k)) return 2;
        } else if (arg == "--warmup") {
            const char* v = next(); if (!v) return 2; opt.warmup = std::atoi(v);
        } else if (arg == "--iters") {
            const char* v = next(); if (!v) return 2; opt.iters = std::atoi(v);
        } else if (arg == "--write-config") {
            const char* v = next(); if (!v) return 2; opt.write_config = v;
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "usage: kfd-bench [--hsaco FILE] [--elem N] [--matmul N M K] "
                         "[--warmup W] [--iters I] [--write-config FILE]\n";
            return 0;
        } else {
            std::cerr << "unknown option: " << arg << '\n';
            return 2;
        }
    }
    if (opt.warmup < 0) opt.warmup = tuning.bench_warmup;
    if (opt.iters <= 0) opt.iters = tuning.bench_iters;
    if (opt.elem_n < 1024) opt.elem_n = 1024;
    opt.elem_n = (opt.elem_n / 1024u) * 1024u; // multiple of 4 and of 256*4

    const std::string hsaco = find_hsaco(opt.hsaco);
    KfdRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "initialize: " << runtime.last_error() << '\n';
        return 1;
    }
    if (!runtime.load_hsaco(hsaco)) {
        std::cerr << "load_hsaco(" << hsaco << "): " << runtime.last_error() << '\n';
        return 1;
    }

    const uint32_t n = opt.elem_n;
    KfdAllocation a = runtime.alloc(n * sizeof(float));
    KfdAllocation b = runtime.alloc(n * sizeof(float));
    KfdAllocation out = runtime.alloc(n * sizeof(float));
    if (!a.va || !b.va || !out.va) {
        std::cerr << "elem allocation failed: " << runtime.last_error() << '\n';
        return 1;
    }
    float* av = static_cast<float*>(runtime.address(a));
    float* bv = static_cast<float*>(runtime.address(b));
    float* ov = static_cast<float*>(runtime.address(out));
    for (uint32_t i = 0; i < n; ++i) {
        av[i] = static_cast<float>(i % 17) * 0.25f;
        bv[i] = static_cast<float>(i % 13) * 0.5f;
        ov[i] = 0.0f;
    }
    runtime.mark_host_written();

    const uint32_t g_scalar = (n + 255u) / 256u;
    const uint32_t g_v4 = ((n / 4u) + 255u) / 256u;
    std::vector<uint8_t> args_copy_s, args_copy_v, args_bin_s, args_bin_v, args_scale_s, args_scale_v;
    build_copy_args(args_copy_s, a.va, out.va, n);
    build_copy_args(args_copy_v, a.va, out.va, n);
    build_binary_args(args_bin_s, a.va, b.va, out.va, n);
    build_binary_args(args_bin_v, a.va, b.va, out.va, n);
    build_scale_args(args_scale_s, a.va, out.va, 1.5f, n);
    build_scale_args(args_scale_v, a.va, out.va, 1.5f, n);

    std::cout << "KFD kernel benchmark (iters=" << opt.iters << ", warmup=" << opt.warmup
              << ", elem_n=" << n << ")\n";
    const double gb = static_cast<double>(n) * sizeof(float) / 1e9;
    auto report_elem = [&](const char* op, const char* scalar_name, const char* v4_name,
                           const std::vector<uint8_t>& s_args,
                           const std::vector<uint8_t>& v_args,
                           double bytes_factor) {
        const double us_s = bench_one(runtime, opt.warmup, opt.iters, scalar_name,
                                      g_scalar, 1, 256, 1, s_args);
        const double us_v = bench_one(runtime, opt.warmup, opt.iters, v4_name,
                                      g_v4, 1, 256, 1, v_args);
        const double gbs_s = (bytes_factor * gb) / (us_s * 1e-6);
        const double gbs_v = (bytes_factor * gb) / (us_v * 1e-6);
        std::printf("  %-6s scalar: %8.2f us (%6.1f GB/s) | vec4: %8.2f us (%6.1f GB/s) | speedup %.2fx\n",
                    op, us_s, gbs_s, us_v, gbs_v, us_s / us_v);
    };
    report_elem("copy", "k_copy_f32", "k_copy_f32_v4", args_copy_s, args_copy_v, 2.0);
    report_elem("scale", "k_scale_f32", "k_scale_f32_v4", args_scale_s, args_scale_v, 2.0);
    report_elem("add", "k_add_f32", "k_add_f32_v4", args_bin_s, args_bin_v, 3.0);
    report_elem("sub", "k_sub_f32", "k_sub_f32_v4", args_bin_s, args_bin_v, 3.0);
    report_elem("mul", "k_mul_f32", "k_mul_f32_v4", args_bin_s, args_bin_v, 3.0);

    // Matmul benchmark.
    const uint32_t N = opt.matmul_n, M = opt.matmul_m, K = opt.matmul_k;
    KfdAllocation ma = runtime.alloc(static_cast<size_t>(K) * N * sizeof(float));
    KfdAllocation mb = runtime.alloc(static_cast<size_t>(K) * M * sizeof(float));
    KfdAllocation mc = runtime.alloc(static_cast<size_t>(N) * M * sizeof(float));
    if (!ma.va || !mb.va || !mc.va) {
        std::cerr << "matmul allocation failed: " << runtime.last_error() << '\n';
        return 1;
    }
    float* mav = static_cast<float*>(runtime.address(ma));
    float* mbv = static_cast<float*>(runtime.address(mb));
    for (size_t i = 0; i < static_cast<size_t>(K) * N; ++i) mav[i] = static_cast<float>(i % 19) * 0.125f;
    for (size_t i = 0; i < static_cast<size_t>(K) * M; ++i) mbv[i] = static_cast<float>(i % 23) * 0.0625f;
    runtime.mark_host_written();

    std::vector<uint8_t> margs(64, 0);
    std::memcpy(margs.data() + 0, &ma.va, sizeof(ma.va));
    std::memcpy(margs.data() + 8, &mb.va, sizeof(mb.va));
    std::memcpy(margs.data() + 16, &mc.va, sizeof(mc.va));
    std::memcpy(margs.data() + 24, &N, sizeof(N));
    std::memcpy(margs.data() + 28, &M, sizeof(M));
    std::memcpy(margs.data() + 32, &K, sizeof(K));

    const double flops = 2.0 * static_cast<double>(N) * M * K;
    const double us_w = bench_one(runtime, opt.warmup, opt.iters, "k_mul_mat_f32",
                                  N, M, 32, 1, margs);
    const double us_l = bench_one(runtime, opt.warmup, opt.iters, "k_mul_mat_f32_lane0",
                                  N, M, 32, 1, margs);
    const double gf_w = flops / (us_w * 1e-6) / 1e9;
    const double gf_l = flops / (us_l * 1e-6) / 1e9;
    std::printf("  matmul %ux%ux%u wave32: %8.2f us (%6.3f GFLOP/s) | lane0: %8.2f us (%6.3f GFLOP/s) | speedup %.2fx\n",
                N, M, K, us_w, gf_w, us_l, gf_l, us_l / us_w);

    // Deterministic recommendation from measured copy speed:
    const double copy_s = bench_one(runtime, opt.warmup, opt.iters, "k_copy_f32",
                                    g_scalar, 1, 256, 1, args_copy_s);
    const double copy_v = bench_one(runtime, opt.warmup, opt.iters, "k_copy_f32_v4",
                                    g_v4, 1, 256, 1, args_copy_v);
    const char* recommended_elem = (copy_v < copy_s) ? "v4" : "scalar";
    const char* recommended_mm = (us_w <= us_l) ? "wave32" : "lane0";
    std::cout << "\nRecommended config:\n"
              << "  elem = " << recommended_elem << "\n"
              << "  matmul = " << recommended_mm << "\n"
              << "  bench_warmup = " << opt.warmup << "\n"
              << "  bench_iters = " << opt.iters << "\n";

    if (!opt.write_config.empty()) {
        std::ofstream cfg(opt.write_config);
        cfg << "elem = " << recommended_elem << "\n"
            << "matmul = " << recommended_mm << "\n"
            << "bench_warmup = " << opt.warmup << "\n"
            << "bench_iters = " << opt.iters << "\n";
        std::cout << "wrote config: " << opt.write_config << "\n";
    }

    runtime.release(a);
    runtime.release(b);
    runtime.release(out);
    runtime.release(ma);
    runtime.release(mb);
    runtime.release(mc);
    runtime.close();
    return 0;
}
