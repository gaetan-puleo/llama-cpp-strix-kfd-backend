#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct KfdAllocation {
    uint64_t va = 0;
    uint64_t handle = 0;
    size_t size = 0;
    bool uncached = false;
};

class KfdRuntime {
public:
    KfdRuntime() = default;
    ~KfdRuntime();

    KfdRuntime(const KfdRuntime&) = delete;
    KfdRuntime& operator=(const KfdRuntime&) = delete;

    static bool available();
    static bool memory_info(size_t* free_bytes, size_t* total_bytes);

    bool open();
    bool initialize();
    void close();

    // Allocates CPU/GPU-shared GTT memory (the default on Strix Halo).
    // `uncached` selects coherent uncached GTT for ring/fence buffers.
    KfdAllocation alloc(size_t size, bool uncached = false);
    // Allocates cached host-visible VRAM carveout (L2 write-back), falling back to cached GTT.
    KfdAllocation alloc_vram(size_t size);
    void release(const KfdAllocation& allocation);
    void* address(const KfdAllocation& allocation) const;

    bool load_hsaco(const std::string& path);
    using KernelHandle = const void*;
    KernelHandle find_kernel(const char* name) const;
    bool launch(const char* name,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                const void* args, size_t args_size);
    bool launch_static(const char* static_name,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       const void* args, size_t args_size);
    bool launch_handle(KernelHandle handle,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz,
                       const void* args, size_t args_size);
    bool launch(const std::string& name,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                const std::vector<uint8_t>& args);
    bool barrier();
    bool barrier_flush_only();
    uint64_t barrier_count() const;
    void flush();
    void record_timestamp(uint64_t gpu_va);
    bool finish();

    // Holds the runtime mutex across a batch of launch/barrier/flush calls on
    // the current thread to avoid per-kernel mutex lock/unlock overhead.
    class BatchGuard {
    public:
        explicit BatchGuard(KfdRuntime& rt);
        ~BatchGuard();
        BatchGuard(const BatchGuard&) = delete;
        BatchGuard& operator=(const BatchGuard&) = delete;
    private:
        KfdRuntime& rt_;
        KfdRuntime* prev_;
    };

    // Call after the host writes to mapped GPU memory so the next stream
    // invalidates GPU read caches before consuming the new contents.
    bool mark_host_written();

    // PM4 ring-image graph capture & replay (zero-overhead repeated decode graphs).
    bool begin_capture();
    bool end_capture(std::vector<uint32_t>& out_pm4, std::vector<uint8_t>& out_karg, uint64_t& out_karg_gen);
    void abort_capture();
    bool replay(const std::vector<uint32_t>& pm4_words,
                const std::vector<uint8_t>& karg_backup,
                uint64_t expected_karg_gen,
                uint64_t& out_karg_gen);

    const std::string& last_error() const { return last_error_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    mutable std::recursive_mutex mutex_;
    std::string last_error_;
};
