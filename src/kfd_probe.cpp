#include "kfd_probe.h"
#include "kfd_runtime.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace kfd_v2 {

namespace {
struct ArgBuf {
    std::vector<uint8_t> b;
    void align(size_t a) { while (b.size() % a) b.push_back(0); }
    template <typename T> void push(T v) {
        align(alignof(T));
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void ptr(uint64_t v) { push<uint64_t>(v); }
    void u32(uint32_t v) { push<uint32_t>(v); }
};

double measure_us(KfdRuntime& rt,
                  KfdAllocation& ts,
                  const char* kname,
                  uint32_t gx,
                  const ArgBuf& a,
                  int warm = 2,
                  int reps = 5) {
    volatile uint64_t* tsp = static_cast<volatile uint64_t*>(rt.address(ts));
    for (int i = 0; i < warm; ++i) {
        rt.barrier();
        if (!rt.launch(kname, gx, 1, 1, 256, 1, 1, a.b)) return 0.0;
        rt.finish();
    }
    std::vector<double> samples;
    samples.reserve(size_t(reps));
    for (int i = 0; i < reps; ++i) {
        tsp[0] = 0;
        tsp[1] = 0;
        rt.barrier();
        rt.record_timestamp(ts.va);
        rt.launch(kname, gx, 1, 1, 256, 1, 1, a.b);
        rt.barrier();
        rt.record_timestamp(ts.va + 8);
        rt.finish();
        samples.push_back(double(tsp[1] - tsp[0]) * 0.01); // 100 MHz KFD hw tick -> us
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
} // namespace

bool warmup_gpu_clocks(KfdRuntime& rt,
                       const char* read_kernel_name,
                       uint64_t buf_va,
                       uint64_t sink_va,
                       uint32_t buf_bytes,
                       uint32_t grid_x,
                       int iters) {
    ArgBuf a;
    a.ptr(buf_va);
    a.ptr(sink_va);
    a.u32(buf_bytes);
    a.u32(grid_x);
    a.u32(uint32_t(iters));
    for (int i = 0; i < 6; ++i) {
        rt.barrier();
        if (!rt.launch(read_kernel_name, grid_x, 1, 1, 256, 1, 1, a.b)) return false;
        rt.finish();
    }
    return true;
}

bool run_live_hw_probe(KfdRuntime& rt,
                       KfdHwProfile& hw,
                       ProbeReport& report,
                       const char* mall_read_kname,
                       const char* cold_read_kname,
                       const char* stride_4096_kname,
                       const char* stride_4352_kname) {
    const uint32_t B512 = 512u << 20;
    const uint32_t B16  = 16u << 20;
    KfdAllocation src  = rt.alloc(B512, false);
    KfdAllocation sink = rt.alloc(4096, false);
    KfdAllocation ts   = rt.alloc(64, true);
    if (!src.va || !sink.va || !ts.va) {
        if (ts.va) rt.release(ts);
        if (sink.va) rt.release(sink);
        if (src.va) rt.release(src);
        return false;
    }

    // 1. Warm up DPM clocks (`auto` -> 1000 MHz mclk, 2000 MHz fclk, 2900 MHz sclk)
    warmup_gpu_clocks(rt, cold_read_kname, src.va, sink.va, B512, 1280, 4);

    // 2. MALL 15 MiB probe: aux=2 (MALL_PIN) vs aux=6 (STREAM_COLD)
    {
        const uint32_t gx = 320u;
        const uint32_t stride = gx * 256u * 16u;
        const uint32_t steps = (B16 > 3u * stride) ? ((B16 - 1u - 3u * stride) / (4u * stride) + 1u) : 0u;
        const uint32_t iters = 32u;
        const double bytes = double(steps) * 4.0 * double(stride) * double(iters);
        ArgBuf a;
        a.ptr(src.va);
        a.ptr(sink.va);
        a.u32(B16);
        a.u32(gx);
        a.u32(iters);
        double u2 = measure_us(rt, ts, mall_read_kname, gx, a);
        double u6 = measure_us(rt, ts, cold_read_kname, gx, a);
        if (u2 > 0.0) report.mall_aux2_gbs = (bytes / 1e9) / (u2 / 1e6);
        if (u6 > 0.0) report.mall_aux6_gbs = (bytes / 1e9) / (u6 / 1e6);
        report.aux2_beats_aux6 = (report.mall_aux2_gbs > report.mall_aux6_gbs * 1.5);
        hw.mall_read_aux2_gbs = report.mall_aux2_gbs;
        hw.mall_read_aux6_gbs = report.mall_aux6_gbs;
    }

    // 3. DRAM 512 MiB peak read probe (cold stream)
    {
        const uint32_t gx = 1280u;
        const uint32_t stride = gx * 256u * 16u;
        const uint32_t steps = (B512 > 3u * stride) ? ((B512 - 1u - 3u * stride) / (4u * stride) + 1u) : 0u;
        const double bytes = double(steps) * 4.0 * double(stride);
        ArgBuf a;
        a.ptr(src.va);
        a.ptr(sink.va);
        a.u32(B512);
        a.u32(gx);
        a.u32(1u);
        double u = measure_us(rt, ts, cold_read_kname, gx, a);
        if (u > 0.0) report.dram_read_gbs = (bytes / 1e9) / (u / 1e6);
        hw.dram_read_gbs = report.dram_read_gbs;
    }

    // 4. Stride aliasing probe (4096 B vs 4352 B, MoE BF16 multi-row pattern)
    if (stride_4096_kname && stride_4352_kname) {
        auto probe_s = [&](const char* kn, uint32_t s, uint32_t payload_s) -> double {
            const uint32_t n_rows = (B512 / s) & ~127u;
            const uint32_t gx = n_rows / 128u;
            ArgBuf a;
            a.ptr(src.va);
            a.ptr(sink.va);
            a.u32(n_rows);
            double u = measure_us(rt, ts, kn, gx, a);
            return (u > 0.0) ? ((double(n_rows) * double(payload_s) / 1e9) / (u / 1e6)) : 0.0;
        };
        report.stride_4096_gbs = probe_s(stride_4096_kname, 4096u, 4096u);
        report.stride_4352_gbs = probe_s(stride_4352_kname, 4352u, 4096u); // useful payload bytes only
        report.alias_4kb_detected = (report.stride_4352_gbs > report.stride_4096_gbs * 1.25);
        if (report.stride_4352_gbs > hw.dram_read_gbs) {
            hw.dram_read_gbs = report.stride_4352_gbs;
        }
    }

    rt.release(ts);
    rt.release(sink);
    rt.release(src);
    return true;
}

} // namespace kfd_v2
