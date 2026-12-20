#include "kfd_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct ArgBuf {
    std::vector<uint8_t> data;
    void align(size_t a) { while (data.size() % a) data.push_back(0); }
    void ptr(const void* p) { uint64_t v = (uint64_t)(uintptr_t)p; align(8); data.insert(data.end(), (uint8_t*)&v, (uint8_t*)&v + 8); }
    void u64(uint64_t v) { align(8); data.insert(data.end(), (uint8_t*)&v, (uint8_t*)&v + 8); }
    void u32(uint32_t v) { align(4); data.insert(data.end(), (uint8_t*)&v, (uint8_t*)&v + 4); }
};
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s hsaco kernel out tok k [iters] [n]\n", argv[0]);
        return 2;
    }
    KfdRuntime rt;
    if (!rt.initialize() || !rt.load_hsaco(argv[1])) {
        std::fprintf(stderr, "init failed: %s\n", rt.last_error().c_str());
        return 1;
    }
    const std::string kernel = argv[2];
    const uint32_t out = (uint32_t)std::strtoul(argv[3], nullptr, 10);
    const uint32_t tok = (uint32_t)std::strtoul(argv[4], nullptr, 10);
    const uint32_t k   = (uint32_t)std::strtoul(argv[5], nullptr, 10);
    const int iters = argc > 6 ? std::atoi(argv[6]) : 20;
    const bool is_mv = kernel.rfind("k_mv_", 0) == 0;
    const bool is_q8 = kernel.find("q8_0") != std::string::npos;
    const uint32_t blk = 32;
    const uint64_t row_bytes = is_q8 ? (uint64_t)(k / blk) * 34u : (uint64_t)k * 2u;
    const size_t a_bytes = (size_t)out * row_bytes;
    const size_t b_bytes = (size_t)tok * k * 4u;
    const size_t c_bytes = (size_t)out * tok * 4u;
    KfdAllocation a = rt.alloc(a_bytes);
    KfdAllocation b = rt.alloc(b_bytes);
    KfdAllocation c = rt.alloc(c_bytes);
    if (!a.va || !b.va || !c.va) { std::fprintf(stderr, "alloc fail\n"); return 1; }
    uint8_t* av = (uint8_t*)rt.address(a);
    // fill with plausible q8/f16 bit patterns (non-zero, finite)
    std::memset(av, 0x38, a_bytes);
    if (is_q8) {
        for (size_t i = 0; i < a_bytes; i += 34) {
            uint16_t h = 0x3c00; // 1.0 fp16 scale at block start
            std::memcpy(av + i, &h, 2);
        }
    }
    float* bv = (float*)rt.address(b);
    for (size_t i = 0; i < (size_t)tok * k; ++i) bv[i] = (float)((int)(i % 13) - 6) * 0.03125f;
    float* cv = (float*)rt.address(c);
    std::memset(cv, 0, c_bytes);
    if (std::getenv("FLUSH")) {
        static std::vector<char> junk(128u << 20);
        std::memset(junk.data(), 1, junk.size());
        volatile char acc = 0;
        for (size_t i = 0; i < junk.size(); i += 64) acc += junk[i];
        (void) acc;
    }
    rt.mark_host_written();

    ArgBuf args;
    args.ptr(av); args.ptr(bv); args.ptr(cv);
    args.u32(out); args.u32(k);
    if (is_mv) {
        args.u64(row_bytes);
        args.u64(4u);
    } else {
        args.u64(row_bytes);
        args.u64((uint64_t)k * 4u);
        args.u64(4u);
        args.u64((uint64_t)out * 4u);
    }
    if (std::getenv("PREWRITE") && kernel.rfind("k_gemm", 0) == 0) {
        ArgBuf ta;
        ta.ptr(bv); float one = 0.125f; ta.u32(0); std::memcpy(ta.data.data() + ta.data.size() - 4, &one, 4); ta.u32(tok * k);
        if (!rt.launch("k_fill_f32", ((uint32_t)(tok * k) + 255u) / 256u, 1, 1, 256, 1, 1, ta.data)) {
            std::fprintf(stderr, "touch fail: %s\n", rt.last_error().c_str()); return 1;
        }
        rt.barrier();
    }
    uint32_t gx;
    const bool is_128x64 = kernel.find("128x64_") != std::string::npos;
    const bool is_128 = kernel.find("gemm128_") != std::string::npos;
    if (is_mv) gx = out / 16u;
    else if (is_128) gx = (out / 128u) * (tok / 128u);
    else if (is_128x64) gx = (out / 128u) * (tok / 64u);
    else gx = (out / 64u) * (tok / 64u);
    const uint32_t bx = is_mv ? 128u : (is_128 ? 512u : 256u);
    for (int i = 0; i < 3; ++i) if (!rt.launch(kernel, gx, 1, 1, bx, 1, 1, args.data)) {
        std::fprintf(stderr, "launch fail: %s\n", rt.last_error().c_str()); return 1;
    }
    rt.finish();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!rt.launch(kernel, gx, 1, 1, bx, 1, 1, args.data)) {
            std::fprintf(stderr, "launch fail: %s\n", rt.last_error().c_str()); return 1;
        }
        if (!rt.barrier()) {
            std::fprintf(stderr, "barrier fail: %s\n", rt.last_error().c_str()); return 1;
        }
    }
    rt.finish();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double flop = 2.0 * (double)out * (double)tok * (double)k;
    const double bytes = (double)a_bytes + (double)b_bytes + (double)c_bytes;
    std::printf("%-12s out=%u tok=%u k=%u gx=%u : %.3f ms  %.2f TFLOPS  %.1f GB/s\n",
                kernel.c_str(), out, tok, k, gx, ms, flop / (ms * 1e9), bytes / (ms * 1e6));
    return 0;
}
