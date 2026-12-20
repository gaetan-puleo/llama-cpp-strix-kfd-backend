#include "kfd_runtime.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: kfd-runtime-test smoke.hsaco\n";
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
    KfdAllocation output = runtime.alloc(n * sizeof(uint32_t));
    if (!output.va) {
        std::cerr << "alloc: " << runtime.last_error() << '\n';
        return 1;
    }
    uint32_t* values = static_cast<uint32_t*>(runtime.address(output));
    for (uint32_t i = 0; i < n; ++i) {
        values[i] = 0;
    }

    std::vector<uint8_t> fill_args(16, 0);
    const uint64_t output_va = output.va;
    const uint32_t value = 100;
    std::memcpy(fill_args.data(), &output_va, sizeof(output_va));
    std::memcpy(fill_args.data() + 8, &value, sizeof(value));
    std::memcpy(fill_args.data() + 12, &n, sizeof(n));

    if (!runtime.launch("k_fill", n / 256, 1, 1, 256, 1, 1, fill_args) ||
        !runtime.finish()) {
        std::cerr << "k_fill: " << runtime.last_error() << '\n';
        return 1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (values[i] != value + i) {
            std::cerr << "k_fill mismatch at " << i << ": " << values[i] << '\n';
            return 1;
        }
    }

    for (int iteration = 0; iteration < 10; ++iteration) {
        std::vector<uint8_t> args(16, 0);
        std::memcpy(args.data(), &output_va, sizeof(output_va));
        std::memcpy(args.data() + 8, &n, sizeof(n));
        if (!runtime.launch("k_inc", n / 256, 1, 1, 256, 1, 1, args) ||
            !runtime.barrier()) {
            std::cerr << "k_inc launch/barrier: " << runtime.last_error() << '\n';
            return 1;
        }
    }
    if (!runtime.finish()) {
        std::cerr << "k_inc finish: " << runtime.last_error() << '\n';
        return 1;
    }

    for (uint32_t i = 0; i < n; ++i) {
        if (values[i] != value + i + 10) {
            std::cerr << "k_inc mismatch at " << i << ": " << values[i] << '\n';
            return 1;
        }
    }

    runtime.release(output);
    runtime.close();
    std::cout << "KFD smoke test passed: k_fill + 10x k_inc\n";
    return 0;
}
