#include "kfd_runtime.h"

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

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: kfd-runtime-test kfd_kernels.hsaco\n";
        return 2;
    }

    KfdRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "initialize: " << runtime.last_error() << '\n';
        return 1;
    }
    if (!runtime.load_hsaco(argv[1])) {
        std::cerr << "load_hsaco: " << runtime.last_error() << '\n';
        return 1;
    }

    constexpr uint32_t n = 4096;
    KfdAllocation output = runtime.alloc(n * sizeof(float));
    if (!output.va) {
        std::cerr << "alloc: " << runtime.last_error() << '\n';
        return 1;
    }
    float* values = static_cast<float*>(runtime.address(output));
    for (uint32_t i = 0; i < n; ++i) {
        values[i] = 0.0f;
    }

    // k_fill_f32(float * out, float value, u32 n, u32 mode=0)
    const float init_val = 100.0f;
    ArgBuf fill_args;
    fill_args.u64(output.va);
    fill_args.f32(init_val);
    fill_args.u32(n);
    fill_args.u32(0u);

    if (!runtime.launch("k_fill_f32", n / 256, 1, 1, 256, 1, 1, fill_args.data) ||
        !runtime.finish()) {
        std::cerr << "k_fill_f32: " << runtime.last_error() << '\n';
        return 1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(values[i]) || std::fabs(values[i] - init_val) > 1e-5f) {
            std::cerr << "k_fill_f32 mismatch at " << i << ": " << values[i] << '\n';
            return 1;
        }
    }

    // 10x in-place increment via k_unary_contig_f32_v4 (op=29: x * p0 + p1, p0=1.0, p1=1.0)
    ArgBuf inc_args;
    inc_args.u64(output.va);
    inc_args.u64(output.va);
    inc_args.u32(29u);
    inc_args.f32(1.0f);
    inc_args.f32(1.0f);
    inc_args.f32(0.0f);
    inc_args.f32(0.0f);
    inc_args.u32(n);

    for (int iteration = 0; iteration < 10; ++iteration) {
        if (!runtime.launch("k_unary_contig_f32_v4", (n / 4) / 256, 1, 1, 256, 1, 1, inc_args.data) ||
            !runtime.barrier()) {
            std::cerr << "k_unary_contig_f32_v4 launch/barrier: " << runtime.last_error() << '\n';
            return 1;
        }
    }
    if (!runtime.finish()) {
        std::cerr << "k_unary_contig_f32_v4 finish: " << runtime.last_error() << '\n';
        return 1;
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(values[i]) || std::fabs(values[i] - (init_val + 10.0f)) > 1e-5f) {
            std::cerr << "inc mismatch at " << i << ": " << values[i] << '\n';
            return 1;
        }
    }

    runtime.release(output);
    runtime.close();
    std::cout << "KFD smoke test passed: k_fill_f32 + 10x k_unary_contig_f32_v4\n";
    return 0;
}
