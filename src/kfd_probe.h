#pragma once

#include "kfd_hw_profile.h"

class KfdRuntime;

namespace kfd_v2 {

// Live ~1s hardware auto-probe run once per machine (after DPM clock warmup).
// Populates `out_profile` with empirically measured MALL (aux=2 vs aux=6),
// DRAM, and 4 KB stride-aliasing behavior using a loaded model/probe overlay.
struct ProbeReport {
    double mall_aux2_gbs = 0.0;
    double mall_aux6_gbs = 0.0;
    double dram_read_gbs = 0.0;
    double stride_4096_gbs = 0.0;
    double stride_4352_gbs = 0.0;
    bool aux2_beats_aux6 = false;
    bool alias_4kb_detected = false;
};

// Warm up GPU DPM clocks (`auto` takes ~1s for mclk and ~2-3s for fclk on gfx1151).
bool warmup_gpu_clocks(KfdRuntime& rt,
                       const char* read_kernel_name,
                       uint64_t buf_va,
                       uint64_t sink_va,
                       uint32_t buf_bytes,
                       uint32_t grid_x = 320,
                       int iters = 16);

// Runs the live probe against kernels emitted by model_compiler.py and updates `hw`.
bool run_live_hw_probe(KfdRuntime& rt,
                       KfdHwProfile& hw,
                       ProbeReport& report,
                       const char* mall_read_kname,
                       const char* cold_read_kname,
                       const char* stride_4096_kname,
                       const char* stride_4352_kname);

} // namespace kfd_v2
