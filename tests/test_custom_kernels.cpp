#include "kfd_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

bool launch1d(KfdRuntime& runtime,
              const char* name,
              uint32_t n,
              uint32_t block,
              uint32_t gy,
              const std::vector<uint8_t>& args) {
    const uint32_t gx = (n + block - 1) / block;
    if (!runtime.launch(name, gx, gy, 1, block, 1, 1, args) || !runtime.finish()) {
        std::cerr << name << ": " << runtime.last_error() << '\n';
        return false;
    }
    return true;
}

bool check_close(const char* label,
                 const float* got,
                 const float* expected,
                 uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        if (std::fabs(got[i] - expected[i]) > 1e-5f * std::max(1.0f, std::fabs(expected[i]))) {
            std::cerr << label << " mismatch at " << i << ": " << got[i]
                      << " != " << expected[i] << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: kfd-custom-test kfd_kernels.hsaco\n";
        return 2;
    }

    KfdRuntime runtime;
    if (!runtime.initialize() || !runtime.load_hsaco(argv[1])) {
        std::cerr << "initialization: " << runtime.last_error() << '\n';
        return 1;
    }

    constexpr uint32_t n = 1000; // not a multiple of 256: exercises tail masking
    KfdAllocation a = runtime.alloc(n * sizeof(float));
    KfdAllocation b = runtime.alloc(n * sizeof(float));
    KfdAllocation out = runtime.alloc(n * sizeof(float));
    if (!a.va || !b.va || !out.va) {
        std::cerr << "allocation: " << runtime.last_error() << '\n';
        return 1;
    }

    float* av = static_cast<float*>(runtime.address(a));
    float* bv = static_cast<float*>(runtime.address(b));
    float* ov = static_cast<float*>(runtime.address(out));
    for (uint32_t i = 0; i < n; ++i) {
        av[i] = static_cast<float>(i + 1);
        bv[i] = static_cast<float>(2 * i);
        ov[i] = 0.0f;
    }

    std::vector<uint8_t> args(32, 0);
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 16, &n, sizeof(n));
    if (!launch1d(runtime, "k_copy_f32", n, 256, 1, args)) return 1;
    if (!check_close("copy", ov, av, n)) return 1;

    const float scale = 2.0f;
    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 16, &scale, sizeof(scale));
    std::memcpy(args.data() + 20, &n, sizeof(n));
    if (!launch1d(runtime, "k_scale_f32", n, 256, 1, args)) return 1;
    std::vector<float> expected(n);
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] * scale;
    if (!check_close("scale", ov, expected.data(), n)) return 1;

    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &b.va, sizeof(b.va));
    std::memcpy(args.data() + 16, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 24, &n, sizeof(n));
    if (!launch1d(runtime, "k_add_f32", n, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] + bv[i];
    if (!check_close("add", ov, expected.data(), n)) return 1;

    if (!launch1d(runtime, "k_sub_f32", n, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] - bv[i];
    if (!check_close("sub", ov, expected.data(), n)) return 1;

    if (!launch1d(runtime, "k_mul_f32", n, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] * bv[i];
    if (!check_close("mul", ov, expected.data(), n)) return 1;

    // Vectorized 4-wide variants.
    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 16, &n, sizeof(n));
    if (!launch1d(runtime, "k_copy_f32_v4", n / 4, 256, 1, args)) return 1;
    if (!check_close("copy_v4", ov, av, n)) return 1;

    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 16, &scale, sizeof(scale));
    std::memcpy(args.data() + 20, &n, sizeof(n));
    if (!launch1d(runtime, "k_scale_f32_v4", n / 4, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] * scale;
    if (!check_close("scale_v4", ov, expected.data(), n)) return 1;

    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &a.va, sizeof(a.va));
    std::memcpy(args.data() + 8, &b.va, sizeof(b.va));
    std::memcpy(args.data() + 16, &out.va, sizeof(out.va));
    std::memcpy(args.data() + 24, &n, sizeof(n));
    if (!launch1d(runtime, "k_add_f32_v4", n / 4, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] + bv[i];
    if (!check_close("add_v4", ov, expected.data(), n)) return 1;
    if (!launch1d(runtime, "k_sub_f32_v4", n / 4, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] - bv[i];
    if (!check_close("sub_v4", ov, expected.data(), n)) return 1;
    if (!launch1d(runtime, "k_mul_f32_v4", n / 4, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] * bv[i];
    if (!check_close("mul_v4", ov, expected.data(), n)) return 1;

    const float fill_value = 3.25f;
    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &out.va, sizeof(out.va));
    std::memcpy(args.data() + 8, &fill_value, sizeof(fill_value));
    std::memcpy(args.data() + 12, &n, sizeof(n));
    if (!launch1d(runtime, "k_fill_f32", n, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < n; ++i) expected[i] = fill_value;
    if (!check_close("fill", ov, expected.data(), n)) return 1;

    // Smoke tests for k_fill/k_inc.
    KfdAllocation smoke = runtime.alloc(4096 * sizeof(uint32_t));
    if (!smoke.va) {
        std::cerr << "smoke allocation failed: " << runtime.last_error() << '\n';
        return 1;
    }
    uint32_t* sv = static_cast<uint32_t*>(runtime.address(smoke));
    std::memset(sv, 0, 4096 * sizeof(uint32_t));
    std::memset(args.data(), 0, args.size());
    const uint32_t smoke_n = 4096;
    const uint32_t smoke_v = 100;
    std::memcpy(args.data(), &smoke.va, sizeof(smoke.va));
    std::memcpy(args.data() + 8, &smoke_v, sizeof(smoke_v));
    std::memcpy(args.data() + 12, &smoke_n, sizeof(smoke_n));
    if (!launch1d(runtime, "k_fill", smoke_n, 256, 1, args)) return 1;
    std::memset(args.data(), 0, args.size());
    std::memcpy(args.data(), &smoke.va, sizeof(smoke.va));
    std::memcpy(args.data() + 8, &smoke_n, sizeof(smoke_n));
    if (!launch1d(runtime, "k_inc", smoke_n, 256, 1, args)) return 1;
    for (uint32_t i = 0; i < smoke_n; ++i) {
        if (sv[i] != smoke_v + i + 1) {
            std::cerr << "fill/inc mismatch at " << i << '\n';
            return 1;
        }
    }

    // F32 mul_mat: C[N, M] = A[K, N]^T * B[K, M].
    constexpr uint32_t K = 7, N = 5, M = 3;
    KfdAllocation ma = runtime.alloc(K * N * sizeof(float));
    KfdAllocation mb = runtime.alloc(K * M * sizeof(float));
    KfdAllocation mc = runtime.alloc(N * M * sizeof(float));
    if (!ma.va || !mb.va || !mc.va) {
        std::cerr << "matmul allocation failed: " << runtime.last_error() << '\n';
        return 1;
    }
    float* mav = static_cast<float*>(runtime.address(ma));
    float* mbv = static_cast<float*>(runtime.address(mb));
    float* mcv = static_cast<float*>(runtime.address(mc));
    for (uint32_t i = 0; i < K * N; ++i) mav[i] = static_cast<float>((i * 3 + 1) % 11) * 0.25f;
    for (uint32_t i = 0; i < K * M; ++i) mbv[i] = static_cast<float>((i * 5 + 2) % 13) * 0.25f;
    for (uint32_t i = 0; i < N * M; ++i) mcv[i] = 0.0f;

    std::vector<uint8_t> margs(64, 0);
    const uint32_t k32 = K, n32 = N, m32 = M;
    std::memcpy(margs.data() + 0, &ma.va, sizeof(ma.va));
    std::memcpy(margs.data() + 8, &mb.va, sizeof(mb.va));
    std::memcpy(margs.data() + 16, &mc.va, sizeof(mc.va));
    std::memcpy(margs.data() + 24, &n32, sizeof(n32));
    std::memcpy(margs.data() + 28, &m32, sizeof(m32));
    std::memcpy(margs.data() + 32, &k32, sizeof(k32));
    for (const char* kernel_name : {"k_mul_mat_f32", "k_mul_mat_f32_lane0"}) {
        for (uint32_t i = 0; i < N * M; ++i) mcv[i] = 0.0f;
        if (!runtime.launch(kernel_name, N, M, 1, 32, 1, 1, margs) ||
            !runtime.finish()) {
            std::cerr << kernel_name << ": " << runtime.last_error() << '\n';
            return 1;
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t ni = 0; ni < N; ++ni) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    sum += mav[k + ni * K] * mbv[k + m * K];
                }
                const float got = mcv[ni + m * N];
                if (std::fabs(got - sum) > 1e-5f) {
                    std::cerr << kernel_name << " mismatch [" << ni << "," << m << "]: "
                              << got << " != " << sum << '\n';
                    return 1;
                }
            }
        }
    }

    runtime.release(a);
    runtime.release(b);
    runtime.release(out);
    runtime.release(smoke);
    runtime.release(ma);
    runtime.release(mb);
    runtime.release(mc);
    runtime.close();
    std::cout << "Custom KFD kernels passed: fill/inc, copy, scale, add, sub, mul, fill_f32, mul_mat_f32\n";
    return 0;
}
