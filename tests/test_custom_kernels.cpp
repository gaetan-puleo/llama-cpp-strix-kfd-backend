#include "kfd_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

struct ArgBuf {
    std::vector<uint8_t> data;
    void align(size_t a) {
        while (data.size() % a != 0) data.push_back(0);
    }
    void u64(uint64_t v) {
        align(8);
        const size_t off = data.size();
        data.resize(off + 8);
        std::memcpy(data.data() + off, &v, 8);
    }
    void u32(uint32_t v) {
        align(4);
        const size_t off = data.size();
        data.resize(off + 4);
        std::memcpy(data.data() + off, &v, 4);
    }
    void f32(float v) {
        align(4);
        const size_t off = data.size();
        data.resize(off + 4);
        std::memcpy(data.data() + off, &v, 4);
    }
};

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
        if (!std::isfinite(got[i]) || std::fabs(got[i] - expected[i]) > 1e-5f * std::max(1.0f, std::fabs(expected[i]))) {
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

    constexpr uint32_t n = 1000; // multiple of 4, not a multiple of 256: exercises tail masking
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
    std::vector<float> expected(n);

    // 1. Copy via k_copy_contig0_u32_v4
    {
        ArgBuf args;
        args.u64(a.va); args.u64(out.va);
        args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
        args.u64(0u); args.u64(0u); args.u64(0u);
        args.u64(0u); args.u64(0u); args.u64(0u);
        if (!launch1d(runtime, "k_copy_contig0_u32_v4", n / 4, 256, 1, args.data)) return 1;
        if (!check_close("copy_v4", ov, av, n)) return 1;
    }

    // 2. Scale via k_unary_contig_f32_v4 (op=29: x * p0 + p1)
    const float scale = 2.0f;
    {
        ArgBuf args;
        args.u64(a.va); args.u64(out.va);
        args.u32(29u);
        args.f32(scale); args.f32(0.0f); args.f32(0.0f); args.f32(0.0f);
        args.u32(n);
        if (!launch1d(runtime, "k_unary_contig_f32_v4", n / 4, 256, 1, args.data)) return 1;
        for (uint32_t i = 0; i < n; ++i) expected[i] = av[i] * scale;
        if (!check_close("scale_v4", ov, expected.data(), n)) return 1;
    }

    // 3. Binary add / sub / mul via k_bin_f32_v4x4
    for (uint32_t op = 0; op < 3; ++op) {
        ArgBuf args;
        args.u64(a.va); args.u64(b.va); args.u64(out.va);
        args.u32(n / 4); args.u32(op); args.u32(0u);
        const uint32_t gx = ((n / 4) + 1023u) / 1024u;
        if (!runtime.launch("k_bin_f32_v4x4", gx, 1, 1, 256, 1, 1, args.data) || !runtime.finish()) {
            std::cerr << "k_bin_f32_v4x4: " << runtime.last_error() << '\n';
            return 1;
        }
        for (uint32_t i = 0; i < n; ++i) {
            expected[i] = (op == 0u) ? (av[i] + bv[i]) : (op == 1u ? (av[i] - bv[i]) : (av[i] * bv[i]));
        }
        const char* lbl = (op == 0u) ? "add_v4x4" : (op == 1u ? "sub_v4x4" : "mul_v4x4");
        if (!check_close(lbl, ov, expected.data(), n)) return 1;
    }

    // 4. Fill via k_fill_f32 (mode=0 scalar, mode=1 v4, mode=2 v4x4)
    for (uint32_t mode = 0; mode < 3; ++mode) {
        const float fv = 3.25f + static_cast<float>(mode);
        ArgBuf args;
        args.u64(out.va);
        args.f32(fv);
        args.u32(mode == 2u ? (n / 4) : n);
        args.u32(mode);
        const uint32_t gx = (mode == 0u) ? ((n + 255u) / 256u)
                          : (mode == 1u) ? (((n / 4) + 255u) / 256u)
                                         : (((n / 4) + 1023u) / 1024u);
        if (!runtime.launch("k_fill_f32", gx, 1, 1, 256, 1, 1, args.data) || !runtime.finish()) {
            std::cerr << "k_fill_f32: " << runtime.last_error() << '\n';
            return 1;
        }
        for (uint32_t i = 0; i < n; ++i) expected[i] = fv;
        if (!check_close("fill_f32", ov, expected.data(), n)) return 1;
    }

    // 5. F32 mul_mat via k_mm_generic: C[N, M] = A[K, N]^T * B[K, M]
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

    {
        ArgBuf margs;
        margs.u64(ma.va); margs.u64(mb.va); margs.u64(mc.va); margs.u64(0u);
        margs.u32(N); margs.u32(M); margs.u32(K);
        margs.u32(0u); margs.u32(0u);             // btype=f32, dtype=f32
        margs.u32(1u); margs.u32(1u); margs.u32(1u); margs.u32(1u); // batch2,batch3,a_ne2,a_ne3
        margs.u32(4u);                            // be=4 (F32)
        margs.u32(1u); margs.u32(1u); margs.u32(1u); margs.u32(1u); // sa_ne0..3
        margs.u64(K * sizeof(float)); margs.u64(0u); margs.u64(0u); // a_nb1..3
        margs.u64(K * sizeof(float)); margs.u64(0u); margs.u64(0u); // b_nb1..3
        margs.u64(sizeof(float)); margs.u64(N * sizeof(float)); margs.u64(0u); margs.u64(0u); // c_nb0..3
        margs.u64(0u); margs.u64(0u); margs.u64(0u); margs.u64(0u); // sa_nb0..3
        margs.u32(0u);                            // atype=0 (f32)
        const uint32_t total_wgs = ((N + 7u) / 8u) * ((M + 3u) / 4u);
        if (!runtime.launch("k_mm_generic", total_wgs, 1, 1, 256, 1, 1, margs.data) ||
            !runtime.finish()) {
            std::cerr << "k_mm_generic: " << runtime.last_error() << '\n';
            return 1;
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t ni = 0; ni < N; ++ni) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    sum += mav[k + ni * K] * mbv[k + m * K];
                }
                const float got = mcv[ni + m * N];
                if (!std::isfinite(got) || std::fabs(got - sum) > 1e-5f) {
                    std::cerr << "k_mm_generic mismatch [" << ni << "," << m << "]: "
                              << got << " != " << sum << '\n';
                    return 1;
                }
            }
        }
    }

    runtime.release(a);
    runtime.release(b);
    runtime.release(out);
    runtime.release(ma);
    runtime.release(mb);
    runtime.release(mc);
    runtime.close();
    std::cout << "Custom KFD kernels passed: copy_v4, scale_v4, bin_v4x4(add/sub/mul), fill_f32(0..2), mm_generic\n";
    return 0;
}
