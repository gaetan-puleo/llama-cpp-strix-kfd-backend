#include "kfd_config.h"
#include "kfd_runtime.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <elf.h>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <new>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr size_t PAGE_SIZE = 4096;
constexpr size_t HUGE_PAGE_SIZE = 2 << 20;
constexpr size_t RING_BYTES = 1 << 20;
constexpr size_t KARG_BYTES = 8 << 20;
constexpr uint32_t GFX1151_TARGET_VERSION = 110501;
constexpr uint32_t GFX1151_CU = 40;
constexpr uint32_t GFX1151_LDS_BYTES = 65536;

constexpr unsigned long IOC_GET_VERSION = 0x80084b01;
constexpr unsigned long IOC_CREATE_QUEUE = 0xc0604b02;
constexpr unsigned long IOC_DESTROY_QUEUE = 0xc0084b03;
constexpr unsigned long IOC_ACQUIRE_VM = 0x40084b15;
constexpr unsigned long IOC_RUNTIME_ENABLE = 0xc0104b25;
constexpr unsigned long IOC_ALLOC_MEMORY_OF_GPU = 0xc0284b16;
constexpr unsigned long IOC_FREE_MEMORY_OF_GPU = 0x40084b17;
constexpr unsigned long IOC_MAP_MEMORY_TO_GPU = 0xc0184b18;
constexpr unsigned long IOC_UNMAP_MEMORY_FROM_GPU = 0xc0184b19;

constexpr uint32_t FLAG_VRAM = 0x00000001;
constexpr uint32_t FLAG_GTT = 0x00000002;
constexpr uint32_t FLAG_WRITABLE = 0x80000000;
constexpr uint32_t FLAG_EXECUTABLE = 0x40000000;
constexpr uint32_t FLAG_PUBLIC = 0x20000000;
constexpr uint32_t FLAG_NO_SUBSTITUTE = 0x10000000;
constexpr uint32_t FLAG_COHERENT = 0x04000000;
constexpr uint32_t FLAG_UNCACHED = 0x02000000;

constexpr uint32_t PKT3_EVENT_WRITE = 0x46;
constexpr uint32_t PKT3_WAIT_REG_MEM = 0x3C;
constexpr uint32_t PKT3_DISPATCH_DIRECT = 0x15;
constexpr uint32_t PKT3_RELEASE_MEM = 0x49;
constexpr uint32_t PKT3_ACQUIRE_MEM = 0x58;
constexpr uint32_t PKT3_SET_SH_REG = 0x76;
// GFX11 WAIT_REG_MEM word 1: FUNC=5(>=), MEM_SPACE=1(memory), CACHE_POLICY=3(BYPASS) at bits [26:25].
constexpr uint32_t WRM_GE_MEM_BYP = 5u | (1u << 4) | (3u << 25);
constexpr uint32_t WRM_POLL_INT   = 16u;
constexpr uint32_t SH_REG_BASE = 0x2c00;
constexpr uint32_t R_COMPUTE_START_X = 0x2e04;
constexpr uint32_t R_COMPUTE_NUM_THREAD_X = 0x2e07;
constexpr uint32_t R_COMPUTE_PGM_LO = 0x2e0c;
constexpr uint32_t R_COMPUTE_PGM_RSRC1 = 0x2e12;
constexpr uint32_t R_COMPUTE_RESOURCE_LIMITS = 0x2e15;
constexpr uint32_t R_COMPUTE_RESTART_X = 0x2e1b;
constexpr uint32_t R_COMPUTE_PGM_RSRC3 = 0x2e28;
constexpr uint32_t R_COMPUTE_USER_DATA_0 = 0x2e40;
constexpr uint32_t DISPATCH_INIT_W32 = (1u << 0) | (1u << 2) | (1u << 15);
constexpr uint32_t EV_CS_PARTIAL_FLUSH = 7;
constexpr uint32_t EV_INDEX_PARTIAL_FLUSH = 4;
constexpr uint32_t EV_INDEX_END_OF_PIPE = 5;
constexpr uint32_t EV_CACHE_FLUSH_AND_INV_TS = 20;
constexpr uint32_t RM_GCR_ALL = (1u << 12) | (1u << 13) | (1u << 14) |
                                (1u << 15) | (1u << 20) | (1u << 21) | (1u << 22);
constexpr uint32_t AM_READ_INV = (1u << 7) | (1u << 8) | (1u << 9);
constexpr uint32_t AM_GL2_INV = (1u << 14);
constexpr uint32_t AM_BARRIER_INV = (1u << 7) | (1u << 8) | (1u << 9);
constexpr uint32_t AM_CODE_INV = (1u << 0) | (1u << 14) | (1u << 15);
constexpr uint32_t KCP_BAD = (1u << 0) | (1u << 2) | (1u << 4) |
                             (1u << 5) | (1u << 6) | (1u << 11);
constexpr uint32_t KCP_DISPATCH_PTR = 1u << 1;
constexpr uint32_t KCP_KERNARG_PTR = 1u << 3;
constexpr uint32_t KCP_WAVE32 = 1u << 10;
constexpr uint32_t RSRC1_PRIV = 1u << 20;

inline size_t rup(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

inline uint32_t pkt3(uint32_t op, uint32_t count) {
    return (3u << 30) | ((op & 0xffu) << 8) | ((count & 0x3fffu) << 16);
}

#pragma pack(push, 1)
struct CreateQueueArgs {
    uint64_t ring_base;
    uint64_t write_pointer_address;
    uint64_t read_pointer_address;
    uint64_t doorbell_offset;
    uint32_t ring_size;
    uint32_t gpu_id;
    uint32_t field6;
    uint32_t field7;
    uint32_t field8;
    uint32_t queue_id;
    uint64_t eop_address;
    uint64_t eop_size;
    uint64_t cwsr_address;
    uint32_t cwsr_size;
    uint32_t ctl_stack_size;
    uint32_t field15;
    uint32_t field16;
};

struct AllocMemoryArgs {
    uint64_t va;
    uint64_t size;
    uint64_t handle;
    uint64_t mmap_offset;
    uint32_t gpu_id;
    uint32_t flags;
};

struct MapMemoryArgs {
    uint64_t handle;
    uint64_t gpu_ids_ptr;
    uint32_t count;
    uint32_t flags;
};
#pragma pack(pop)

struct KfdKernelInfo {
    uint64_t pgm = 0;
    uint32_t pgm_lo = 0;
    uint32_t pgm_hi = 0;
    uint32_t rsrc1 = 0;
    uint32_t rsrc2 = 0;
    uint32_t rsrc2_eff = 0;
    uint32_t rsrc3 = 0;
    uint32_t lds = 0;
    uint32_t kernarg_size = 0;
    uint32_t kcp = 0;
};

struct QueueState {
    uint64_t pgm = 0;
    uint32_t rsrc1 = 0;
    uint32_t rsrc2 = 0;
    uint32_t rsrc3 = 0;
    uint32_t rlimits = 0;
    uint32_t bx = 0;
    uint32_t by = 0;
    uint32_t bz = 0;
    bool valid = false;
};

template <typename T>
inline void store_value(void* destination, const T& value) {
    std::memcpy(destination, &value, sizeof(value));
}

static inline bool kfd_simd_dest_cntl_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GGML_KFD_NO_SIMD_DEST_CNTL");
        return !(e && e[0] && std::strcmp(e, "0") != 0);
    }();
    return on;
}
static inline bool kfd_sync_each_enabled() {
    static const bool on = (std::getenv("GGML_KFD_SYNC_EACH") != nullptr);
    return on;
}

} // namespace

struct KfdRuntime::Impl {
    struct Allocation {
        uint64_t va = 0;
        uint64_t handle = 0;
        size_t size = 0;
        bool uncached = false;
    };

    int kfd = -1;
    int drm = -1;
    uint32_t gpu_id = 0;
    int queue_id = -1;
    uint32_t cwsr_size = 0;
    uint32_t ctl_stack_size = 0;
    uint32_t debug_mem = 0;
    std::string error;

    std::vector<Allocation> allocations;

    uint64_t ring_va = 0;
    uint64_t gart_va = 0;
    uint64_t eop_va = 0;
    uint64_t cwsr_va = 0;
    uint64_t karg_va = 0;
    uint64_t karg_size = KARG_BYTES;
    uint64_t sig_va = 0;
    uint32_t* ring = nullptr;
    volatile uint64_t* rptr = nullptr;
    volatile uint64_t* wptr = nullptr;
    volatile uint64_t* doorbell = nullptr;
    volatile uint64_t* fence_mem = nullptr;
    void* db_page = nullptr;

    uint64_t put = 0;
    uint64_t committed = 0;
    uint64_t cached_rptr = 0;
    uint64_t fence = 0;
    uint64_t barrier_seq = 0;
    uint64_t fence_put = 0;
    size_t koff = 0;
    bool stream_is_open = false;
    bool code_dirty = false;
    bool host_dirty = true;
    bool gl2_clean = false;
    bool capturing = false;
    bool capture_overflow = false;
    uint64_t karg_gen = 0;
    uint64_t next_karg_gen = 1;
    std::vector<uint32_t> capture_words;
    std::vector<KfdCaptureEvent> capture_events;
    bool patching = false;
    bool patch_failed = false;
    const KfdCaptureEvent* patch_events = nullptr;
    size_t patch_event_count = 0;
    size_t patch_cursor = 0;
    size_t patch_end = 0;
    std::vector<KfdKargPatch>* patch_out = nullptr;
    std::vector<uint8_t>* patch_bytes = nullptr;
    QueueState state;
    std::deque<std::string> kernel_names;
    std::deque<KfdKernelInfo> kernel_infos;
    struct FlatSlot {
        uint64_t hash = 0;
        const char* key = nullptr;
        uint32_t len = 0;
        const KfdKernelInfo* info = nullptr;
    };
    std::vector<FlatSlot> flat_kernels;
    size_t flat_mask = 0;
    struct StaticPtrSlot {
        const char* ptr = nullptr;
        const KfdKernelInfo* info = nullptr;
    };
    StaticPtrSlot static_ptr_cache[2048];

    // Lazy second KFD hardware queue (side_stream) for overlapping independent GPU work.
    static constexpr size_t SIDE_RING_BYTES = 1u << 18;
    static constexpr size_t SIDE_KARG_BYTES = 1u << 20;
    struct SideQueue {
        int queue_id = -1;
        uint64_t ring_va = 0, gart_va = 0, eop_va = 0, cwsr_va = 0, karg_va = 0, sig_va = 0;
        uint32_t* ring = nullptr;
        volatile uint64_t* rptr = nullptr;
        volatile uint64_t* wptr = nullptr;
        volatile uint64_t* doorbell = nullptr;
        volatile uint64_t* fence_mem = nullptr;
        void* db_page = nullptr;
        uint64_t put = 0, committed = 0, cached_rptr = 0, fence = 0, fence_put = 0;
        size_t koff = 0;
        bool stream_is_open = false;
        bool code_dirty = false;
        QueueState state;
    } side_q;
    uint64_t xq_sig_va = 0;
    uint64_t xq_main_val = 0;
    uint64_t xq_side_val = 0;
    bool side_ro_joined = true;
    bool side_init_failed = false;
    bool gpu_hung = false;
    bool side_capturing = false;
    bool side_capture_failed = false;
    std::vector<uint32_t> side_capture_words;
    std::vector<uint32_t> side_q0_fork_offs;
    std::vector<uint32_t> side_s1_fork_offs;
    uint32_t side_s1_join_off = UINT32_MAX;
    uint32_t side_q0_join_off = UINT32_MAX;
    uint32_t side_fork_count = 0u;
    uint32_t side_open_forks = 0u;
    const char* side_wait_tag = "none";

    static bool side_queue_disabled() {
        static const bool dis = []() {
            const char* e = std::getenv("GGML_KFD_NO_SIDE_QUEUE");
            return e && e[0] && std::strcmp(e, "0") != 0;
        }();
        return dis;
    }

    inline const KfdKernelInfo* find_kernel_static(const char* lit) {
        const size_t idx = (reinterpret_cast<uintptr_t>(lit) >> 3) & 2047u;
        if (__builtin_expect(static_ptr_cache[idx].ptr == lit, 1)) {
            return static_ptr_cache[idx].info;
        }
        const KfdKernelInfo* info = find_kernel_info(lit);
        if (info) {
            static_ptr_cache[idx] = {lit, info};
        }
        return info;
    }

    static inline uint64_t fnv1a_cstr(const char* s, uint32_t& out_len) {
        uint64_t h = 14695981039346656037ULL;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
        while (*p) {
            h ^= static_cast<uint64_t>(*p++);
            h *= 1099511628211ULL;
        }
        out_len = static_cast<uint32_t>(p - reinterpret_cast<const unsigned char*>(s));
        return h ? h : 1ULL;
    }

    void rebuild_flat_table() {
        for (auto& sp : static_ptr_cache) sp = {nullptr, nullptr};
        size_t cap = 256;
        while (cap < kernel_infos.size() * 4u) cap <<= 1;
        flat_kernels.assign(cap, FlatSlot{});
        flat_mask = cap - 1u;
        for (size_t i = 0; i < kernel_infos.size(); ++i) {
            const char* k = kernel_names[i].c_str();
            uint32_t len = 0;
            uint64_t h = fnv1a_cstr(k, len);
            size_t pos = static_cast<size_t>(h) & flat_mask;
            while (flat_kernels[pos].info != nullptr) {
                if (flat_kernels[pos].hash == h && flat_kernels[pos].len == len &&
                    std::memcmp(flat_kernels[pos].key, k, len) == 0) {
                    break;
                }
                pos = (pos + 1u) & flat_mask;
            }
            flat_kernels[pos] = {h, k, len, &kernel_infos[i]};
        }
    }

    inline const KfdKernelInfo* find_kernel_info(const char* name) const {
        if (__builtin_expect(flat_kernels.empty() || !name, 0)) return nullptr;
        uint32_t len = 0;
        const uint64_t h = fnv1a_cstr(name, len);
        size_t pos = static_cast<size_t>(h) & flat_mask;
        for (;;) {
            const FlatSlot& sl = flat_kernels[pos];
            if (!sl.info) return nullptr;
            if (sl.hash == h && sl.len == len && std::memcmp(sl.key, name, len) == 0) {
                return sl.info;
            }
            pos = (pos + 1u) & flat_mask;
        }
    }

    bool fail(const std::string& message) {
        error = message;
        return false;
    }

    int xioctl(unsigned long request, void* argument) {
        int result;
        do {
            result = ::ioctl(kfd, request, argument);
        } while (result < 0 && errno == EINTR);
        return result;
    }

    bool open_device() {
        bool found = false;
        uint32_t simd_count = 0;
        uint32_t simd_per_cu = 1;
        uint32_t max_waves_per_simd = 1;
        uint32_t render_minor = 0;

        for (int node = 0; node < 16; ++node) {
            const std::string base = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node);
            std::ifstream properties(base + "/properties");
            if (!properties) {
                break;
            }

            std::map<std::string, uint32_t> values;
            std::string key;
            std::string value;
            while (properties >> key >> value) {
                try {
                    values[key] = static_cast<uint32_t>(std::stoul(value));
                } catch (...) {
                }
            }

            auto it = values.find("gfx_target_version");
            if (it == values.end() || it->second != GFX1151_TARGET_VERSION) {
                continue;
            }

            found = true;
            simd_count = values["simd_count"];
            simd_per_cu = values["simd_per_cu"] ? values["simd_per_cu"] : 1;
            max_waves_per_simd = values["max_waves_per_simd"] ? values["max_waves_per_simd"] : 1;
            cwsr_size = values["cwsr_size"];
            ctl_stack_size = values["ctl_stack_size"];
            render_minor = values["drm_render_minor"];

            std::ifstream gpu_id_file(base + "/gpu_id");
            gpu_id_file >> gpu_id;
            break;
        }

        if (!found) {
            return fail("no gfx1151 GPU found in KFD topology");
        }
        if (simd_per_cu == 0 || simd_count / simd_per_cu != GFX1151_CU) {
            return fail("unexpected CU count for gfx1151");
        }

        const uint64_t waves = static_cast<uint64_t>(simd_count) * max_waves_per_simd;
        debug_mem = static_cast<uint32_t>(rup(waves * 32, 64));

        kfd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd < 0) {
            return fail(std::string("cannot open /dev/kfd: ") + std::strerror(errno));
        }

        const std::string drm_path = "/dev/dri/renderD" + std::to_string(render_minor);
        drm = ::open(drm_path.c_str(), O_RDWR | O_CLOEXEC);
        if (drm < 0) {
            return fail("cannot open " + drm_path + ": " + std::strerror(errno));
        }

        uint32_t version[2] = {0, 0};
        if (xioctl(IOC_GET_VERSION, version) < 0) {
            return fail(std::string("IOC_GET_VERSION failed: ") + std::strerror(errno));
        }
        if (version[0] != 1 || version[1] < 14) {
            return fail("unsupported KFD version");
        }

        uint32_t acquire[2] = {static_cast<uint32_t>(drm), gpu_id};
        if (xioctl(IOC_ACQUIRE_VM, acquire) < 0) {
            return fail(std::string("IOC_ACQUIRE_VM failed: ") + std::strerror(errno));
        }

        uint64_t runtime_enable[2] = {0, 0};
        xioctl(IOC_RUNTIME_ENABLE, runtime_enable); // optional on older kernels
        return true;
    }

    uint64_t alloc_raw(size_t size, bool uncached, bool prefer_vram = false, bool executable = false) {
        if (size > SIZE_MAX - HUGE_PAGE_SIZE - PAGE_SIZE) {
            fail("allocation size overflow");
            return 0;
        }
        size = rup(std::max<size_t>(size, 64), PAGE_SIZE);
        const size_t alignment = size >= HUGE_PAGE_SIZE ? HUGE_PAGE_SIZE : PAGE_SIZE;
        void* reserved = ::mmap(nullptr, size + alignment, PROT_NONE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (reserved == MAP_FAILED) {
            fail(std::string("mmap reservation failed: ") + std::strerror(errno));
            return 0;
        }

        uintptr_t address = reinterpret_cast<uintptr_t>(reserved);
        const uintptr_t aligned = (address + alignment - 1) & ~(alignment - 1);
        if (aligned > address) {
            ::munmap(reserved, aligned - address);
        }
        const uintptr_t tail = address + size + alignment - (aligned + size);
        if (tail) {
            ::munmap(reinterpret_cast<void*>(aligned + size), tail);
        }

        const uint64_t va = aligned;
        // Strix Halo exposes a small VRAM carveout (~1 GiB) and a large GTT
        // window (~124 GiB) over unified memory. Model/tensor buffers must use
        // GTT; `uncached` selects coherent uncached GTT for ring/fence pages.
        uint32_t base_flags = FLAG_WRITABLE | FLAG_EXECUTABLE | FLAG_NO_SUBSTITUTE | FLAG_PUBLIC;
        (void)executable;
        uint32_t flags = (prefer_vram && !uncached ? FLAG_VRAM : FLAG_GTT) | base_flags;
        if (uncached) {
            flags |= FLAG_COHERENT | FLAG_UNCACHED;
        }

        AllocMemoryArgs args{};
        args.va = va;
        args.size = size;
        args.gpu_id = gpu_id;
        args.flags = flags;
        if (xioctl(IOC_ALLOC_MEMORY_OF_GPU, &args) < 0) {
            if (prefer_vram && !uncached) {
                args = AllocMemoryArgs{};
                args.va = va;
                args.size = size;
                args.gpu_id = gpu_id;
                args.flags = FLAG_GTT | base_flags;
                if (xioctl(IOC_ALLOC_MEMORY_OF_GPU, &args) < 0) {
                    fail(std::string("IOC_ALLOC_MEMORY_OF_GPU failed: ") + std::strerror(errno));
                    ::munmap(reinterpret_cast<void*>(va), size);
                    return 0;
                }
            } else {
                fail(std::string("IOC_ALLOC_MEMORY_OF_GPU failed: ") + std::strerror(errno));
                ::munmap(reinterpret_cast<void*>(va), size);
                return 0;
            }
        }

        void* mapped = ::mmap(reinterpret_cast<void*>(va), size,
                              PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                              drm, static_cast<off_t>(args.mmap_offset));
        if (mapped != reinterpret_cast<void*>(va)) {
            fail(std::string("GPU mmap failed: ") + std::strerror(errno));
            uint64_t handle = args.handle;
            xioctl(IOC_FREE_MEMORY_OF_GPU, &handle);
            ::munmap(reinterpret_cast<void*>(va), size);
            return 0;
        }

        uint32_t gpu_ids = gpu_id;
        MapMemoryArgs map{};
        map.handle = args.handle;
        map.gpu_ids_ptr = reinterpret_cast<uint64_t>(&gpu_ids);
        map.count = 1;
        if (xioctl(IOC_MAP_MEMORY_TO_GPU, &map) < 0) {
            fail(std::string("IOC_MAP_MEMORY_TO_GPU failed: ") + std::strerror(errno));
            xioctl(IOC_FREE_MEMORY_OF_GPU, &args.handle);
            ::munmap(reinterpret_cast<void*>(va), size);
            return 0;
        }

        allocations.push_back({va, args.handle, size, uncached});
        return va;
    }

    void free_raw(uint64_t va) {
        auto it = std::find_if(allocations.begin(), allocations.end(),
                               [va](const Allocation& item) { return item.va == va; });
        if (it == allocations.end()) {
            return;
        }
        // Synchronize pending GPU work before unmapping/freeing any GPU VA
        // (skip only during teardown when queue is already destroyed).
        if (!gpu_hung && queue_id >= 0 && put != fence_put) {
            if (capturing) capture_overflow = true;
            wait(submit());
        }
        if (!gpu_hung && side_q.queue_id >= 0 && side_q.put != side_q.fence_put) {
            side_wait_tag = "free_raw";
            wait_side(submit_side());
        }

        uint32_t gpu_ids = gpu_id;
        MapMemoryArgs unmap{};
        unmap.handle = it->handle;
        unmap.gpu_ids_ptr = reinterpret_cast<uint64_t>(&gpu_ids);
        unmap.count = 1;
        xioctl(IOC_UNMAP_MEMORY_FROM_GPU, &unmap);
        uint64_t handle = it->handle;
        xioctl(IOC_FREE_MEMORY_OF_GPU, &handle);
        ::munmap(reinterpret_cast<void*>(it->va), it->size);
        allocations.erase(it);
    }

    bool create_queue() {
        ring_va = alloc_raw(RING_BYTES, true, false, true);
        gart_va = alloc_raw(PAGE_SIZE, true);
        eop_va = alloc_raw(PAGE_SIZE, false);
        cwsr_va = alloc_raw(rup(cwsr_size + debug_mem, PAGE_SIZE), false, false, true);
        karg_va = alloc_raw(KARG_BYTES, false);
        sig_va = alloc_raw(PAGE_SIZE, true);
        if (!ring_va || !gart_va || !eop_va || !cwsr_va || !karg_va || !sig_va) {
            return fail("failed to allocate KFD queue memory: " + error);
        }

        std::memset(reinterpret_cast<void*>(ring_va), 0, RING_BYTES);
        std::memset(reinterpret_cast<void*>(gart_va), 0, PAGE_SIZE);
        std::memset(reinterpret_cast<void*>(sig_va), 0, PAGE_SIZE);

        ring = reinterpret_cast<uint32_t*>(ring_va);
        rptr = reinterpret_cast<volatile uint64_t*>(gart_va);
        wptr = reinterpret_cast<volatile uint64_t*>(gart_va + 64);
        fence_mem = reinterpret_cast<volatile uint64_t*>(sig_va);

        CreateQueueArgs args{};
        args.ring_base = ring_va;
        args.write_pointer_address = gart_va + 64;
        args.read_pointer_address = gart_va;
        args.ring_size = RING_BYTES;
        args.gpu_id = gpu_id;
        args.field7 = 100;
        args.field8 = 15;
        args.eop_address = eop_va;
        args.eop_size = PAGE_SIZE;
        args.cwsr_address = cwsr_va;
        args.cwsr_size = cwsr_size;
        args.ctl_stack_size = ctl_stack_size;

        if (xioctl(IOC_CREATE_QUEUE, &args) < 0) {
            return fail(std::string("IOC_CREATE_QUEUE failed: ") + std::strerror(errno));
        }
        queue_id = static_cast<int>(args.queue_id);

        const uint64_t db_base = args.doorbell_offset & ~0x1fffULL;
        db_page = ::mmap(nullptr, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED,
                         kfd, static_cast<off_t>(db_base));
        if (db_page == MAP_FAILED) {
            db_page = nullptr;
            return fail(std::string("doorbell mmap failed: ") + std::strerror(errno));
        }
        doorbell = reinterpret_cast<volatile uint64_t*>(
            static_cast<uint8_t*>(db_page) + (args.doorbell_offset - db_base));

        // Startup probe: the queue must answer a release-memory fence.
        barrier();
        const uint64_t probe = submit();
        const auto start = std::chrono::steady_clock::now();
        while (*fence_mem < probe) {
            if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(500)) {
                gpu_hung = true;
                return fail("GPU queue did not answer startup probe");
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
        koff = 0;
        stream_is_open = false;
        gl2_clean = true;
        state.valid = false;
        return true;
    }

    void kick_side() {
        if (side_q.queue_id < 0 || side_q.committed == side_q.put) return;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
        *side_q.wptr = side_q.put;
        __builtin_ia32_sfence();
        *side_q.doorbell = side_q.put;
#else
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        *side_q.wptr = side_q.put;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        *side_q.doorbell = side_q.put;
#endif
        side_q.committed = side_q.put;
    }

    bool emit_side_raw(const uint32_t* words, size_t count) {
        if (gpu_hung) return fail("GPU is hung (prior fence timeout)");
        constexpr size_t capacity = SIDE_RING_BYTES / sizeof(uint32_t);
        constexpr size_t mask = capacity - 1;
        if (count > capacity - 64) {
            return fail("side PM4 packet stream exceeds ring capacity");
        }
        if ((((side_q.put - side_q.cached_rptr) & mask) + count) > capacity - 64) {
            side_q.cached_rptr = *side_q.rptr;
            while ((((side_q.put - side_q.cached_rptr) & mask) + count) > capacity - 64) {
                if (side_q.committed != side_q.put) kick_side();
                const auto start = std::chrono::steady_clock::now();
                while ((((side_q.put - side_q.cached_rptr) & mask) + count) > capacity - 64) {
                    side_q.cached_rptr = *side_q.rptr;
                    if ((((side_q.put - side_q.cached_rptr) & mask) + count) <= capacity - 64) break;
                    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                        gpu_hung = true;
                        return fail("side GPU ring buffer stuck");
                    }
                    std::this_thread::yield();
                }
            }
        }
        const size_t index = side_q.put & mask;
        if (index + count <= capacity) {
            std::memcpy(side_q.ring + index, words, count * sizeof(uint32_t));
        } else {
            const size_t first = capacity - index;
            std::memcpy(side_q.ring + index, words, first * sizeof(uint32_t));
            std::memcpy(side_q.ring, words + first, (count - first) * sizeof(uint32_t));
        }
        side_q.put += count;
        if (side_capturing && !side_capture_failed) {
            side_capture_words.insert(side_capture_words.end(), words, words + count);
        }
        return true;
    }

    void open_side_stream() {
        if (side_q.stream_is_open && !side_q.code_dirty) return;
        const uint32_t gcr = side_q.stream_is_open
            ? AM_CODE_INV
            : (AM_READ_INV | AM_GL2_INV | (side_q.code_dirty ? AM_CODE_INV : 0u));
        const uint32_t w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0, gcr};
        if (emit_side_raw(w, 8)) {
            side_q.stream_is_open = true;
            side_q.code_dirty = false;
        }
    }

    bool barrier_side() {
        if (!ensure_side_queue()) return false;
        open_side_stream();
        const uint32_t w[10] = {
            pkt3(PKT3_EVENT_WRITE, 0),
            EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8),
            pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0, AM_BARRIER_INV
        };
        return emit_side_raw(w, 10);
    }

    uint64_t submit_side() {
        if (gpu_hung || side_q.queue_id < 0 || side_q.put == side_q.fence_put) return side_q.fence;
        if (side_q.stream_is_open && !barrier_side()) return side_q.fence;
        const uint64_t current = side_q.fence + 1;
        const uint64_t address = side_q.sig_va;
        const uint32_t event = EV_CACHE_FLUSH_AND_INV_TS | (EV_INDEX_END_OF_PIPE << 8) | RM_GCR_ALL;
        const uint32_t w[8] = {pkt3(PKT3_RELEASE_MEM, 6), event, 2u << 29,
                               static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32),
                               static_cast<uint32_t>(current), static_cast<uint32_t>(current >> 32), 0};
        if (!emit_side_raw(w, 8)) return side_q.fence;
        side_q.fence = current;
        side_q.fence_put = side_q.put;
        kick_side();
        side_q.stream_is_open = false;
        side_q.state.valid = false;
        return current;
    }

    bool is_gpu_mapped_locked(uint64_t va, size_t bytes) const {
        if (!va || bytes == 0u || va > UINT64_MAX - bytes) return false;
        const uint64_t end = va + bytes;
        for (const auto& a : allocations) {
            if (va >= a.va && end <= a.va + a.size) return true;
        }
        return false;
    }

    bool wait_side(uint64_t target) {
        if (side_q.queue_id < 0) return true;
        if (gpu_hung) return false;
        const auto start = std::chrono::steady_clock::now();
        uint32_t spins = 0u;
        while (*side_q.fence_mem < target) {
            ++spins;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
            if ((spins & 16383u) == 0u &&
                std::chrono::steady_clock::now() - start > std::chrono::seconds(15)) {
                const uint64_t r = *side_q.rptr;
                const uint64_t xq0 = xq_sig_va ? *reinterpret_cast<volatile uint64_t*>(xq_sig_va) : 0ULL;
                const uint64_t xq1 = xq_sig_va ? *reinterpret_cast<volatile uint64_t*>(xq_sig_va + 64u) : 0ULL;
                std::fprintf(stderr, "ggml-kfd: wait_side timeout tag=%s q0_id=%d s1_id=%d target=%llu fm=%llu xq=(%llu/%llu vs %llu/%llu) s1(r=%llu w=%llu p=%llu f=%llu fp=%llu open=%d koff=%zu)\n",
                             side_wait_tag, queue_id, side_q.queue_id,
                             (unsigned long long)target, (unsigned long long)*side_q.fence_mem,
                             (unsigned long long)xq0, (unsigned long long)xq_main_val,
                             (unsigned long long)xq1, (unsigned long long)xq_side_val,
                             (unsigned long long)r, (unsigned long long)*side_q.wptr,
                             (unsigned long long)side_q.put, (unsigned long long)side_q.fence,
                             (unsigned long long)side_q.fence_put, side_q.stream_is_open ? 1 : 0, side_q.koff);
                constexpr size_t cap = SIDE_RING_BYTES / sizeof(uint32_t);
                constexpr size_t mask = cap - 1;
                std::fprintf(stderr, "ggml-kfd: s1@r-44..r+17:");
                for (int d = -44; d < 18; ++d) {
                    const uint64_t idx = (r + static_cast<uint64_t>(static_cast<int64_t>(d))) & mask;
                    std::fprintf(stderr, " %08x", side_q.ring[idx]);
                }
                std::fprintf(stderr, "\n");
                if (const KfdKernelInfo* pk = find_kernel_info("k_prefetch_64b")) {
                    std::fprintf(stderr, "ggml-kfd: pf_ki pgm=0x%llx r1=0x%x r2=0x%x r3=0x%x kcp=0x%x lds=%u\n",
                                 (unsigned long long)pk->pgm, pk->rsrc1, pk->rsrc2_eff, pk->rsrc3, pk->kcp, pk->lds);
                }
                uint64_t a_min = UINT64_MAX, a_max = 0u;
                for (const auto& al : allocations) {
                    a_min = std::min(a_min, al.va);
                    a_max = std::max(a_max, al.va + al.size);
                }
                std::fprintf(stderr, "ggml-kfd: allocs=%zu span=[0x%llx..0x%llx) s1_karg_va=0x%llx\n",
                             allocations.size(), (unsigned long long)a_min, (unsigned long long)a_max,
                             (unsigned long long)side_q.karg_va);
                if (side_q.karg_va && side_q.koff >= 128u) {
                    const size_t n_k = std::min<size_t>(side_q.koff / 128u, 16u);
                    std::fprintf(stderr, "ggml-kfd: s1 kargs(%zu):", n_k);
                    for (size_t ki = 0u; ki < n_k; ++ki) {
                        const uint8_t* kp = reinterpret_cast<const uint8_t*>(side_q.karg_va + ki * 128u);
                        const uint64_t p_va = *reinterpret_cast<const uint64_t*>(kp);
                        const uint32_t nl = *reinterpret_cast<const uint32_t*>(kp + 8);
                        const uint32_t nw = *reinterpret_cast<const uint32_t*>(kp + 12);
                        const int ok_m = is_gpu_mapped_locked(p_va, static_cast<size_t>(nl) * 64u) ? 1 : 0;
                        std::fprintf(stderr, " [%zu]=(0x%llx,%u,%u,m=%d)", ki,
                                     (unsigned long long)p_va, nl, nw, ok_m);
                    }
                    std::fprintf(stderr, "\n");
                }
                std::fflush(stderr);
                gpu_hung = true;
                return fail("side GPU hang while waiting for fence");
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (target >= side_q.fence && side_q.put == side_q.fence_put) {
            side_q.cached_rptr = side_q.put;
            side_q.koff = 0;
        }
        return true;
    }

    bool ensure_side_queue() {
        if (side_q.queue_id >= 0) return true;
        if (side_init_failed || side_queue_disabled() || kfd < 0 || queue_id < 0) return false;
        side_q.ring_va = alloc_raw(SIDE_RING_BYTES, true, false, true);
        side_q.gart_va = alloc_raw(PAGE_SIZE, true);
        side_q.eop_va  = alloc_raw(PAGE_SIZE, false);
        side_q.cwsr_va = alloc_raw(rup(cwsr_size + debug_mem, PAGE_SIZE), false, false, true);
        // Coherent uncached GTT for side_q kernargs/dispatch packets so ro=true forks
        // (which skip AM_READ_INV|AM_GL2_INV) never read stale n_wg==0 or ptr!
        side_q.karg_va = alloc_raw(SIDE_KARG_BYTES, true);
        side_q.sig_va  = alloc_raw(PAGE_SIZE, true);
        xq_sig_va      = alloc_raw(PAGE_SIZE, true);
        if (!side_q.ring_va || !side_q.gart_va || !side_q.eop_va || !side_q.cwsr_va ||
            !side_q.karg_va || !side_q.sig_va || !xq_sig_va) {
            side_init_failed = true;
            return false;
        }
        std::memset(reinterpret_cast<void*>(side_q.ring_va), 0, SIDE_RING_BYTES);
        std::memset(reinterpret_cast<void*>(side_q.gart_va), 0, PAGE_SIZE);
        std::memset(reinterpret_cast<void*>(side_q.sig_va), 0, PAGE_SIZE);
        std::memset(reinterpret_cast<void*>(xq_sig_va), 0, PAGE_SIZE);
        side_q.ring = reinterpret_cast<uint32_t*>(side_q.ring_va);
        side_q.rptr = reinterpret_cast<volatile uint64_t*>(side_q.gart_va);
        side_q.wptr = reinterpret_cast<volatile uint64_t*>(side_q.gart_va + 64);
        side_q.fence_mem = reinterpret_cast<volatile uint64_t*>(side_q.sig_va);

        CreateQueueArgs args{};
        args.ring_base = side_q.ring_va;
        args.write_pointer_address = side_q.gart_va + 64;
        args.read_pointer_address = side_q.gart_va;
        args.ring_size = SIDE_RING_BYTES;
        args.gpu_id = gpu_id;
        args.field7 = 100;
        args.field8 = 15;
        args.eop_address = side_q.eop_va;
        args.eop_size = PAGE_SIZE;
        args.cwsr_address = side_q.cwsr_va;
        args.cwsr_size = cwsr_size;
        args.ctl_stack_size = ctl_stack_size;
        if (xioctl(IOC_CREATE_QUEUE, &args) < 0) {
            side_init_failed = true;
            return false;
        }
        side_q.queue_id = static_cast<int>(args.queue_id);
        const uint64_t db_base = args.doorbell_offset & ~0x1fffULL;
        side_q.db_page = ::mmap(nullptr, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED,
                                kfd, static_cast<off_t>(db_base));
        if (side_q.db_page == MAP_FAILED) {
            side_q.db_page = nullptr;
            uint32_t destroy[2] = {static_cast<uint32_t>(side_q.queue_id), 0};
            xioctl(IOC_DESTROY_QUEUE, destroy);
            side_q.queue_id = -1;
            side_init_failed = true;
            return false;
        }
        side_q.doorbell = reinterpret_cast<volatile uint64_t*>(
            static_cast<uint8_t*>(side_q.db_page) + (args.doorbell_offset - db_base));
        barrier_side();
        const uint64_t probe = submit_side();
        const auto start = std::chrono::steady_clock::now();
        while (*side_q.fence_mem < probe) {
            if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(500)) {
                ::munmap(side_q.db_page, 0x2000);
                side_q.db_page = nullptr;
                side_q.doorbell = nullptr;
                uint32_t destroy[2] = {static_cast<uint32_t>(side_q.queue_id), 0};
                xioctl(IOC_DESTROY_QUEUE, destroy);
                side_q.queue_id = -1;
                side_init_failed = true;
                return false;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
        side_q.koff = 0;
        side_q.stream_is_open = false;
        side_q.code_dirty = false;
        side_q.state.valid = false;
        return true;
    }

    bool ensure_ring_space(size_t count) {
        if (gpu_hung) return fail("GPU is hung (prior fence timeout)");
        constexpr size_t capacity = RING_BYTES / sizeof(uint32_t);
        constexpr size_t mask = capacity - 1;
        if (count > capacity - 64) {
            return fail("PM4 packet stream exceeds ring capacity");
        }
        if ((((put - cached_rptr) & mask) + count) <= capacity - 64) return true;
        cached_rptr = *rptr;
        while ((((put - cached_rptr) & mask) + count) > capacity - 64) {
            if (committed != put) kick();
            const auto start = std::chrono::steady_clock::now();
            while ((((put - cached_rptr) & mask) + count) > capacity - 64) {
                cached_rptr = *rptr;
                if ((((put - cached_rptr) & mask) + count) <= capacity - 64) break;
                if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                    gpu_hung = true;
                    return fail("GPU ring buffer stuck");
                }
                std::this_thread::yield();
            }
        }
        return true;
    }

    bool ensure_side_ring_space(size_t count) {
        if (gpu_hung) return fail("GPU is hung (prior fence timeout)");
        constexpr size_t capacity = SIDE_RING_BYTES / sizeof(uint32_t);
        constexpr size_t mask = capacity - 1;
        if (count > capacity - 64) {
            return fail("side PM4 packet stream exceeds ring capacity");
        }
        if ((((side_q.put - side_q.cached_rptr) & mask) + count) <= capacity - 64) return true;
        side_q.cached_rptr = *side_q.rptr;
        while ((((side_q.put - side_q.cached_rptr) & mask) + count) > capacity - 64) {
            if (side_q.committed != side_q.put) kick_side();
            const auto start = std::chrono::steady_clock::now();
            while ((((side_q.put - side_q.cached_rptr) & mask) + count) > capacity - 64) {
                side_q.cached_rptr = *side_q.rptr;
                if ((((side_q.put - side_q.cached_rptr) & mask) + count) <= capacity - 64) break;
                if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                    gpu_hung = true;
                    return fail("side GPU ring buffer stuck");
                }
                std::this_thread::yield();
            }
        }
        return true;
    }

    bool fork_side(uint64_t* token, bool ro = false) {
        if (token) *token = 0;
        if (patching || !ensure_side_queue()) return false;
        if (capturing) {
            if (!ro || capture_overflow || side_capture_failed || side_s1_join_off != UINT32_MAX) return false;
            if (!side_capturing) {
                if (side_q.put != side_q.committed || side_q.koff != 0 || side_q.stream_is_open) return false;
                side_capturing = true;
                side_capture_words.clear();
                side_q0_fork_offs.clear();
                side_s1_fork_offs.clear();
                side_s1_join_off = UINT32_MAX;
                side_q0_join_off = UINT32_MAX;
                side_fork_count = 0u;
                side_open_forks = 0u;
            }
        }
        // Always emit full GCR on RELEASE_MEM + ACQUIRE_MEM(AM_READ_INV|AM_GL2_INV) across
        // q0 <-> s1 sync: gfx1151 MEC hangs when ro=true skips GCR around back-to-back dispatches.
        const uint32_t event = EV_CACHE_FLUSH_AND_INV_TS | (EV_INDEX_END_OF_PIPE << 8) | RM_GCR_ALL;
        open_stream();
        const uint32_t side_gcr = AM_READ_INV | AM_GL2_INV | (side_q.code_dirty ? AM_CODE_INV : 0u);
        const size_t side_need = side_gcr ? 15u : 7u;
        if (!ensure_ring_space(8u) || !ensure_side_ring_space(side_need)) return false;

        // Monotonic 64-bit signal on dedicated cacheline xq_sig_va + 0 (never wraps per pass).
        const uint64_t saved_q0_put = put;
        const size_t saved_cap_sz = capture_words.size();
        const uint64_t saved_xq_main = xq_main_val;
        const uint64_t val = ++xq_main_val;
        const uint64_t va  = xq_sig_va;
        const uint32_t q0_off = (capturing && !capture_overflow)
            ? static_cast<uint32_t>(capture_words.size() + 5u) : UINT32_MAX;
        const uint32_t sig_w[8] = {pkt3(PKT3_RELEASE_MEM, 6), event, 2u << 29,
                                   static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                                   static_cast<uint32_t>(val), static_cast<uint32_t>(val >> 32), 0u};
        if (!emit_raw(sig_w, 8)) {
            xq_main_val = saved_xq_main;
            return false;
        }
        const uint32_t s1_off = (side_capturing && !side_capture_failed)
            ? static_cast<uint32_t>(side_capture_words.size() + 4u) : UINT32_MAX;
        (void)ro;
        bool side_ok = false;
        if (side_gcr) {
            const uint32_t wait_w[15] = {
                pkt3(PKT3_WAIT_REG_MEM, 5), WRM_GE_MEM_BYP,
                static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                static_cast<uint32_t>(val), 0xffffffffu, WRM_POLL_INT,
                pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0,
                side_gcr
            };
            side_ok = emit_side_raw(wait_w, 15);
        } else {
            const uint32_t wait_w[7] = {
                pkt3(PKT3_WAIT_REG_MEM, 5), WRM_GE_MEM_BYP,
                static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                static_cast<uint32_t>(val), 0xffffffffu, WRM_POLL_INT
            };
            side_ok = emit_side_raw(wait_w, 7);
        }
        if (!side_ok) {
            put = saved_q0_put;
            if (capturing && capture_words.size() > saved_cap_sz) capture_words.resize(saved_cap_sz);
            xq_main_val = saved_xq_main;
            return false;
        }
        kick();
        side_q.code_dirty = false;
        if (side_capturing && !side_capture_failed) {
            if (q0_off == UINT32_MAX || s1_off == UINT32_MAX) {
                side_capture_failed = true;
            } else {
                side_q0_fork_offs.push_back(q0_off);
                side_s1_fork_offs.push_back(s1_off);
                ++side_fork_count;
            }
        }
        ++side_open_forks;
        side_ro_joined = false;
        side_q.stream_is_open = true;
        if (token) *token = val;
        return true;
    }

    bool join_side(uint64_t token, bool ro = false) {
        if (token == 0) return true;
        if (side_q.queue_id < 0) return true;
        const uint32_t main_gcr = AM_READ_INV | AM_GL2_INV | (code_dirty ? AM_CODE_INV : 0u);
        const size_t main_need = main_gcr ? 15u : 7u;
        const size_t side_need = (side_q.stream_is_open ? 10u : 0u) + (side_q.code_dirty ? 8u : 0u) + 8u;
        if (!ensure_side_ring_space(side_need) || !ensure_ring_space(main_need)) return false;

        // Monotonic 64-bit signal on dedicated cacheline xq_sig_va + 64 (single end-of-pass join).
        const uint64_t saved_s1_put = side_q.put;
        const size_t saved_side_cap_sz = side_capture_words.size();
        const uint64_t saved_xq_side = xq_side_val;
        const bool saved_code_dirty = side_q.code_dirty;
        auto rollback_side = [&]() {
            if (side_q.committed <= saved_s1_put) {
                side_q.put = saved_s1_put;
                if (side_capturing && side_capture_words.size() > saved_side_cap_sz) {
                    side_capture_words.resize(saved_side_cap_sz);
                }
                side_q.code_dirty = saved_code_dirty;
                xq_side_val = saved_xq_side;
            } else {
                // Already kicked to hardware during emit_side_raw; never rewind put past committed
                // or reuse a signal value that may already be in flight.
                if (side_capturing) side_capture_failed = true;
                if (side_q.committed != side_q.put) kick_side();
            }
        };
        const uint64_t val = ++xq_side_val;
        const uint64_t va  = xq_sig_va + 64u;
        // Flush in-flight side dispatches (CS_PARTIAL_FLUSH + AM_BARRIER_INV + RM_GCR_ALL) before signaling q0.
        if (side_q.stream_is_open && !barrier_side()) {
            rollback_side();
            return false;
        }
        const uint32_t event = EV_CACHE_FLUSH_AND_INV_TS | (EV_INDEX_END_OF_PIPE << 8) | RM_GCR_ALL;
        const uint32_t s1_off = (side_capturing && !side_capture_failed)
            ? static_cast<uint32_t>(side_capture_words.size() + 5u) : UINT32_MAX;
        const uint32_t sig_w[8] = {pkt3(PKT3_RELEASE_MEM, 6), event, 2u << 29,
                                   static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                                   static_cast<uint32_t>(val), static_cast<uint32_t>(val >> 32), 0u};
        if (!emit_side_raw(sig_w, 8)) {
            rollback_side();
            return false;
        }
        (void)ro;
        const uint32_t q0_off = (capturing && !capture_overflow)
            ? static_cast<uint32_t>(capture_words.size() + 4u) : UINT32_MAX;
        bool main_ok = false;
        if (main_gcr) {
            const uint32_t wait_w[15] = {
                pkt3(PKT3_WAIT_REG_MEM, 5), WRM_GE_MEM_BYP,
                static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                static_cast<uint32_t>(val), 0xffffffffu, WRM_POLL_INT,
                pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff, 0, 0, 0,
                main_gcr
            };
            main_ok = emit_raw(wait_w, 15);
        } else {
            const uint32_t wait_w[7] = {
                pkt3(PKT3_WAIT_REG_MEM, 5), WRM_GE_MEM_BYP,
                static_cast<uint32_t>(va), static_cast<uint32_t>(va >> 32),
                static_cast<uint32_t>(val), 0xffffffffu, WRM_POLL_INT
            };
            main_ok = emit_raw(wait_w, 7);
        }
        if (!main_ok) {
            rollback_side();
            return false;
        }
        kick_side();
        side_q.stream_is_open = false;
        side_q.state.valid = false;
        code_dirty = false;
        if (side_capturing && !side_capture_failed) {
            if (q0_off == UINT32_MAX || s1_off == UINT32_MAX) {
                side_capture_failed = true;
            } else {
                side_s1_join_off = s1_off;
                side_q0_join_off = q0_off;
            }
        }
        side_open_forks = 0u;
        side_ro_joined = true;
        stream_is_open = true;
        gl2_clean = false;
        return true;
    }

    bool launch_side(const char* name,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz,
                     const void* args_ptr, size_t args_size) {
        if (!ensure_side_queue()) return fail("side queue unavailable");
        const KfdKernelInfo* kernel = find_kernel_info(name);
        if (!kernel) return fail(std::string("kernel not found in HSACO: ") + name);
        const bool dispatch_ptr = (kernel->kcp & KCP_DISPATCH_PTR) != 0;
        if (args_size > SIDE_KARG_BYTES || kernel->kernarg_size > SIDE_KARG_BYTES) {
            return fail("side kernel arguments exceed karg buffer capacity");
        }
        const size_t kernel_args_size = std::max<size_t>(kernel->kernarg_size, args_size);
        const size_t align64 = rup(kernel_args_size, 64);
        const size_t dp_pad = dispatch_ptr ? 64u : 0u;
        if (align64 < kernel_args_size || align64 > SIDE_KARG_BYTES - dp_pad) {
            return fail("side kernel arguments exceed karg buffer capacity");
        }
        const size_t allocation_size = rup(align64 + dp_pad, 128);
        if (allocation_size < align64 + dp_pad || allocation_size > SIDE_KARG_BYTES) {
            return fail("side kernel arguments exceed karg buffer capacity");
        }
        open_side_stream();
        if (side_q.koff > SIDE_KARG_BYTES - allocation_size) {
            if (side_capturing) side_capture_failed = true;
            if (!wait_side(submit_side())) return false;
            side_q.koff = 0;
            open_side_stream();
        }
        const uint64_t kernel_args = side_q.karg_va + side_q.koff;
        side_q.koff += allocation_size;
        uint8_t* kernarg = reinterpret_cast<uint8_t*>(kernel_args);
        if (args_size > 0 && args_ptr != nullptr) std::memcpy(kernarg, args_ptr, args_size);
        if (kernel_args_size > args_size) std::memset(kernarg + args_size, 0, kernel_args_size - args_size);
        const bool side_dbg = (kfd_config().side_pf_limit <= 4u);
        if (__builtin_expect(side_dbg && args_size >= 16u, 0)) {
            const volatile uint32_t* kv = reinterpret_cast<const volatile uint32_t*>(kernel_args);
            std::fprintf(stderr, "[side-launch] %s g=(%u,%u,%u) b=(%u,%u,%u) karg_va=0x%llx k=[%08x %08x %08x %08x] pgm=0x%llx r1=0x%x r2=0x%x kcp=0x%x\n",
                         name, gx, gy, gz, bx, by, bz, (unsigned long long)kernel_args,
                         kv[0], kv[1], kv[2], kv[3], (unsigned long long)kernel->pgm,
                         kernel->rsrc1, kernel->rsrc2_eff, kernel->kcp);
        }
        uint32_t user_data[4];
        size_t n_ud = 0;
        if (dispatch_ptr) {
            const uint64_t packet = kernel_args + rup(kernel_args_size, 64);
            std::memset(reinterpret_cast<void*>(packet), 0, 64);
            uint8_t* p = reinterpret_cast<uint8_t*>(packet);
            const uint16_t header[6] = {0, 3, static_cast<uint16_t>(bx),
                                        static_cast<uint16_t>(by), static_cast<uint16_t>(bz), 0};
            std::memcpy(p, header, sizeof(header));
            const uint32_t grid[3] = {gx * bx, gy * by, gz * bz};
            std::memcpy(p + 12, grid, sizeof(grid));
            store_value(p + 28, kernel->lds);
            store_value(p + 40, kernel_args);
            user_data[n_ud++] = static_cast<uint32_t>(packet);
            user_data[n_ud++] = static_cast<uint32_t>(packet >> 32);
        }
        if ((kernel->kcp & KCP_KERNARG_PTR) != 0) {
            user_data[n_ud++] = static_cast<uint32_t>(kernel_args);
            user_data[n_ud++] = static_cast<uint32_t>(kernel_args >> 32);
        }
        const bool simd_dest_cntl = kfd_simd_dest_cntl_enabled();
        const uint32_t rlimits = (simd_dest_cntl && (bx * by * bz >= 128u)) ? (1u << 22) : 0u;
        uint32_t words[48];
        size_t nw = 0;
        const bool first = !side_q.state.valid;
        if (first || side_q.state.pgm != kernel->pgm) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 2);
            words[nw++] = R_COMPUTE_PGM_LO - SH_REG_BASE;
            words[nw++] = kernel->pgm_lo; words[nw++] = kernel->pgm_hi;
        }
        if (first || side_q.state.rsrc1 != kernel->rsrc1 || side_q.state.rsrc2 != kernel->rsrc2_eff) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 2);
            words[nw++] = R_COMPUTE_PGM_RSRC1 - SH_REG_BASE;
            words[nw++] = kernel->rsrc1; words[nw++] = kernel->rsrc2_eff;
        }
        if (first || side_q.state.rsrc3 != kernel->rsrc3) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 1);
            words[nw++] = R_COMPUTE_PGM_RSRC3 - SH_REG_BASE;
            words[nw++] = kernel->rsrc3;
        }
        if (first || side_q.state.rlimits != rlimits) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 1);
            words[nw++] = R_COMPUTE_RESOURCE_LIMITS - SH_REG_BASE;
            words[nw++] = rlimits;
        }
        if (first) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 3);
            words[nw++] = R_COMPUTE_RESTART_X - SH_REG_BASE;
            words[nw++] = 0; words[nw++] = 0; words[nw++] = 0;
        }
        if (n_ud > 0) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, static_cast<uint32_t>(n_ud));
            words[nw++] = R_COMPUTE_USER_DATA_0 - SH_REG_BASE;
            for (size_t i = 0; i < n_ud; ++i) words[nw++] = user_data[i];
        }
        if (first) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 6);
            words[nw++] = R_COMPUTE_START_X - SH_REG_BASE;
            words[nw++] = 0; words[nw++] = 0; words[nw++] = 0;
            words[nw++] = bx; words[nw++] = by; words[nw++] = bz;
        } else if (side_q.state.bx != bx || side_q.state.by != by || side_q.state.bz != bz) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 3);
            words[nw++] = R_COMPUTE_NUM_THREAD_X - SH_REG_BASE;
            words[nw++] = bx; words[nw++] = by; words[nw++] = bz;
        }
        words[nw++] = pkt3(PKT3_DISPATCH_DIRECT, 3);
        words[nw++] = gx; words[nw++] = gy; words[nw++] = gz;
        words[nw++] = DISPATCH_INIT_W32;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        if (!emit_side_raw(words, nw)) return false;
        side_q.state.pgm = kernel->pgm;
        side_q.state.rsrc1 = kernel->rsrc1;
        side_q.state.rsrc2 = kernel->rsrc2_eff;
        side_q.state.rsrc3 = kernel->rsrc3;
        side_q.state.rlimits = rlimits;
        side_q.state.bx = bx; side_q.state.by = by; side_q.state.bz = bz;
        side_q.state.valid = true;
        return true;
    }
    void clear_side_capture() {
        side_capturing = false;
        side_capture_failed = false;
        side_capture_words.clear();
        side_q0_fork_offs.clear();
        side_s1_fork_offs.clear();
        side_s1_join_off = UINT32_MAX;
        side_q0_join_off = UINT32_MAX;
        side_fork_count = 0u;
        side_open_forks = 0u;
    }

    bool emit_replay_stream(const std::vector<uint32_t>& pm4_words, const KfdSideCapture* side_cap) {
        if (!side_cap || side_cap->pm4.empty()) {
            return emit_raw(pm4_words.data(), pm4_words.size());
        }
        if (!side_cap->valid() || side_q.code_dirty || side_cap->karg.size() > SIDE_KARG_BYTES ||
            side_cap->pm4.size() > (SIDE_RING_BYTES / sizeof(uint32_t)) - 128u ||
            !ensure_side_queue()) {
            return fail("side replay stream invalid or side code cache dirty");
        }
        static thread_local std::vector<uint32_t> tl_q0, tl_s1;
        tl_q0 = pm4_words;
        tl_s1 = side_cap->pm4;
        const uint64_t base_main = xq_main_val;
        xq_main_val += side_cap->fork_count;
        const uint64_t join_val = ++xq_side_val;
        for (uint32_t fi = 0u; fi < side_cap->fork_count; ++fi) {
            const uint32_t qo = side_cap->q0_fork_offs[fi];
            const uint32_t so = side_cap->s1_fork_offs[fi];
            if (qo + 1u >= tl_q0.size() || so >= tl_s1.size()) {
                return fail("side replay fork offset out of bounds");
            }
            const uint64_t fv = base_main + fi + 1u;
            tl_q0[qo]      = static_cast<uint32_t>(fv);
            tl_q0[qo + 1u] = static_cast<uint32_t>(fv >> 32);
            tl_s1[so]      = static_cast<uint32_t>(fv);
        }
        if (side_cap->s1_join_off + 1u >= tl_s1.size() || side_cap->q0_join_off >= tl_q0.size()) {
            return fail("side replay join offset out of bounds");
        }
        tl_s1[side_cap->s1_join_off]      = static_cast<uint32_t>(join_val);
        tl_s1[side_cap->s1_join_off + 1u] = static_cast<uint32_t>(join_val >> 32);
        tl_q0[side_cap->q0_join_off]      = static_cast<uint32_t>(join_val);
        if (!side_cap->karg.empty()) {
            std::memcpy(reinterpret_cast<void*>(side_q.karg_va), side_cap->karg.data(), side_cap->karg.size());
        }
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        const auto saved_s1_put = side_q.put;
        if (!emit_side_raw(tl_s1.data(), tl_s1.size())) return false;
        if (!emit_raw(tl_q0.data(), tl_q0.size())) {
            side_q.put = saved_s1_put;
            return false;
        }
        kick_side();
        side_q.koff = side_cap->karg.size();
        side_q.stream_is_open = false;
        side_q.state.valid = false;
        side_ro_joined = true;
        kick();
        return true;
    }

    bool begin_capture_check_side() {
        clear_side_capture();
        return true;
    }

    bool wait_mem_u64_timeout(volatile uint64_t* p, uint64_t target, int ms) const {
        const auto start = std::chrono::steady_clock::now();
        while (*p < target) {
            if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(ms)) {
                return false;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return true;
    }

    void dump_side_state(const char* tag, int iter, uint64_t exp_m, uint64_t exp_s) const {
        const uint64_t ms = xq_sig_va ? *reinterpret_cast<volatile uint64_t*>(xq_sig_va) : 0;
        const uint64_t ss = xq_sig_va ? *reinterpret_cast<volatile uint64_t*>(xq_sig_va + 64u) : 0;
        std::fprintf(stderr,
            "[side-smoke] %s iter=%d exp_m=%llu got_m=%llu exp_s=%llu got_s=%llu "
            "q0(r=%llu w=%llu p=%llu f=%llu) s1(r=%llu w=%llu p=%llu f=%llu) err=%s\n",
            tag, iter, (unsigned long long)exp_m, (unsigned long long)ms,
            (unsigned long long)exp_s, (unsigned long long)ss,
            rptr ? (unsigned long long)*rptr : 0ULL, wptr ? (unsigned long long)*wptr : 0ULL,
            (unsigned long long)put, (unsigned long long)(fence_mem ? *fence_mem : 0ULL),
            side_q.rptr ? (unsigned long long)*side_q.rptr : 0ULL,
            side_q.wptr ? (unsigned long long)*side_q.wptr : 0ULL,
            (unsigned long long)side_q.put,
            (unsigned long long)(side_q.fence_mem ? *side_q.fence_mem : 0ULL),
            error.c_str());
        if (side_q.ring && side_q.rptr) {
            constexpr size_t smask = (SIDE_RING_BYTES / sizeof(uint32_t)) - 1u;
            const size_t sr = static_cast<size_t>(*side_q.rptr);
            std::fprintf(stderr, "[side-smoke] s1@r-8:");
            for (int i = -8; i < 0; ++i) std::fprintf(stderr, " %08x", side_q.ring[(sr + static_cast<size_t>(i)) & smask]);
            std::fprintf(stderr, " | s1@r:");
            for (size_t i = 0; i < 8; ++i) std::fprintf(stderr, " %08x", side_q.ring[(sr + i) & smask]);
            std::fprintf(stderr, "\n");
        }
        std::fflush(stderr);
    }

    bool run_side_smoke(KfdRuntime& rt) {
        if (!ensure_side_queue()) {
            std::fprintf(stderr, "[side-smoke] ensure_side_queue FAIL err=%s\n", error.c_str());
            return false;
        }
        const KfdKernelInfo* ki = find_kernel_info("k_prefetch_64b");
        std::fprintf(stderr, "[side-smoke] init q0=%d s1=%d xq_sig=0x%llx s1_karg=0x%llx pf=%s",
                     queue_id, side_q.queue_id, (unsigned long long)xq_sig_va,
                     (unsigned long long)side_q.karg_va, ki ? "OK" : "MISSING");
        if (ki) {
            std::fprintf(stderr, " kcp=0x%x lds=%u karg=%u r1=0x%x r2=0x%x r3=0x%x",
                         ki->kcp, ki->lds, ki->kernarg_size, ki->rsrc1, ki->rsrc2_eff, ki->rsrc3);
        }
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
        if (!ki) return false;

        bool all_ok = true;
        // Stage A: side_q empty fence x10
        for (int it = 0; it < 10; ++it) {
            barrier_side();
            const uint64_t f = submit_side();
            if (!wait_mem_u64_timeout(side_q.fence_mem, f, 500)) {
                dump_side_state("A_EMPTY_TIMEOUT", it, 0, f);
                return false;
            }
        }
        side_q.koff = 0;
        std::fprintf(stderr, "[side-smoke] A_EMPTY PASS (10/10)\n");
        std::fflush(stderr);

        // Stage B: side_q k_prefetch_64b standalone x10
        const uint64_t buf_va = alloc_raw(1u << 20, false);
        if (!buf_va) return false;
        std::memset(reinterpret_cast<void*>(buf_va), 0x5a, 1u << 20);
        uint8_t pfa[16];
        std::memcpy(pfa + 0, &buf_va, 8);
        const uint32_t n_lines = (1u << 20) >> 6;
        const uint32_t n_wg = 6u;
        std::memcpy(pfa + 8, &n_lines, 4);
        std::memcpy(pfa + 12, &n_wg, 4);
        for (int it = 0; it < 10; ++it) {
            if (!launch_side("k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa, sizeof(pfa))) {
                dump_side_state("B_LAUNCH_FAIL", it, 0, 0);
                free_raw(buf_va);
                return false;
            }
            const uint64_t f = submit_side();
            if (!wait_mem_u64_timeout(side_q.fence_mem, f, 500)) {
                dump_side_state("B_PREFETCH_TIMEOUT", it, 0, f);
                free_raw(buf_va);
                return false;
            }
            side_q.koff = 0;
        }
        std::fprintf(stderr, "[side-smoke] B_PREFETCH PASS (10/10)\n");
        std::fflush(stderr);

        // Stage B2: 500x (4x back-to-back k_prefetch_64b on s1 ONLY, no q0 cross-sync, no barrier_side)
        for (int it = 0; it < 500; ++it) {
            for (int k = 0; k < 4; ++k) {
                if (!launch_side("k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa, sizeof(pfa))) {
                    dump_side_state("B2_LAUNCH_FAIL", it, 0, 0);
                    free_raw(buf_va);
                    return false;
                }
            }
            const uint64_t f = submit_side();
            if (!wait_mem_u64_timeout(side_q.fence_mem, f, 500)) {
                dump_side_state("B2_4DISP_SOLO_TIMEOUT", it, 0, f);
                free_raw(buf_va);
                return false;
            }
            side_q.koff = 0;
        }
        std::fprintf(stderr, "[side-smoke] B2_4DISP_SOLO PASS (500/500)\n");
        std::fflush(stderr);

        // Stage C: q0 RELEASE_MEM -> side_q WAIT_REG_MEM (variants C1=ro/LRU, C2=GCR/BYPASS, C3=GCR/EQ)
        auto run_c = [&](const char* name, uint32_t rm_flags, uint32_t wrm_flags, int iters) -> bool {
            for (int it = 0; it < iters; ++it) {
                const uint64_t v = ++xq_main_val;
                const uint32_t sig_w[8] = {
                    pkt3(PKT3_RELEASE_MEM, 6),
                    EV_CACHE_FLUSH_AND_INV_TS | (EV_INDEX_END_OF_PIPE << 8) | rm_flags,
                    2u << 29,
                    static_cast<uint32_t>(xq_sig_va), static_cast<uint32_t>(xq_sig_va >> 32),
                    static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32), 0u
                };
                const uint32_t wait_w[7] = {
                    pkt3(PKT3_WAIT_REG_MEM, 5), wrm_flags,
                    static_cast<uint32_t>(xq_sig_va), static_cast<uint32_t>(xq_sig_va >> 32),
                    static_cast<uint32_t>(v), 0xffffffffu, 4u
                };
                emit_side_raw(wait_w, 7);
                const uint64_t sf = submit_side();
                emit_raw(sig_w, 8);
                const uint64_t qf = submit();
                const bool q_ok = wait_mem_u64_timeout(fence_mem, qf, 500);
                const bool s_ok = q_ok && wait_mem_u64_timeout(side_q.fence_mem, sf, 500);
                if (!q_ok || !s_ok) {
                    dump_side_state(name, it, v, sf);
                    return false;
                }
            }
            std::fprintf(stderr, "[side-smoke] %s PASS (%d/%d)\n", name, iters, iters);
            std::fflush(stderr);
            return true;
        };
        const bool c1 = run_c("C1_RO_GE_BYP", 0u, WRM_GE_MEM_BYP, 200);
        all_ok = all_ok && c1;
        if (!c1) {
            const bool c2 = run_c("C2_GCR_GE_BYP", RM_GCR_ALL, WRM_GE_MEM_BYP, 20);
            if (!c2) run_c("C3_GCR_EQ_BYP", RM_GCR_ALL, 3u | (1u << 4) | (3u << 25), 10);
            free_raw(buf_va);
            return false;
        }

        // Stage D: fork_side(ro=true) -> k_prefetch_64b -> kick_side -> join_side(ro=true) x100
        for (int it = 0; it < 100; ++it) {
            uint64_t tok = 0;
            if (!fork_side(&tok, true)) {
                dump_side_state("D_FORK_FAIL", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            if (!launch_side("k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa, sizeof(pfa))) {
                dump_side_state("D_LAUNCH_FAIL", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            kick_side();
            if (!join_side(tok, true)) {
                dump_side_state("D_JOIN_FAIL", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            const uint64_t qf = submit();
            if (!wait_mem_u64_timeout(fence_mem, qf, 500)) {
                dump_side_state("D_PINGPONG_TIMEOUT", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            side_q.koff = 0;
        }
        std::fprintf(stderr, "[side-smoke] D_PINGPONG PASS (100/100)\n");
        std::fflush(stderr);

        // Stage E0: isolate 4x fork+join (no dispatch) vs 1x fork + 4x dispatch vs 4x fork + 4x dispatch + barrier/RM_GCR
        auto run_e_variant = [&](const char* tag, bool do_forks, bool do_disp, bool do_bar, bool use_ro, int iters) -> bool {
            for (int it = 0; it < iters; ++it) {
                uint64_t tok = 0;
                for (int k = 0; k < 4; ++k) {
                    if (do_forks || k == 0) {
                        if (!fork_side(&tok, use_ro)) {
                            dump_side_state(tag, it, xq_main_val, xq_side_val);
                            return false;
                        }
                    }
                    if (do_disp) {
                        if (!launch_side("k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa, sizeof(pfa))) {
                            dump_side_state(tag, it, xq_main_val, xq_side_val);
                            return false;
                        }
                    }
                    kick_side();
                }
                if (do_bar) barrier_side();
                if (!join_side(tok, use_ro)) {
                    dump_side_state(tag, it, xq_main_val, xq_side_val);
                    return false;
                }
                const uint64_t qf = submit();
                if (!wait_mem_u64_timeout(fence_mem, qf, 500)) {
                    dump_side_state(tag, it, xq_main_val, xq_side_val);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    const uint64_t sf_chk = submit_side();
                    const bool s_un = wait_mem_u64_timeout(side_q.fence_mem, sf_chk, 500);
                    dump_side_state(s_un ? "E_VAR_AFTER_SUB_OK" : "E_VAR_AFTER_SUB_TIMEOUT", it, xq_main_val, xq_side_val);
                    return false;
                }
                side_q.koff = 0;
            }
            std::fprintf(stderr, "[side-smoke] %s PASS (%d/%d)\n", tag, iters, iters);
            std::fflush(stderr);
            return true;
        };
        if (!run_e_variant("E1_4FORK_NODISP_RO", true, false, false, true, 200)) {
            free_raw(buf_va);
            return false;
        }
        if (!run_e_variant("E2B_1FORK_4DISP_BAR_GCR", false, true, true, false, 500)) {
            free_raw(buf_va);
            return false;
        }
        if (!run_e_variant("E3_4FORK_4DISP_BAR_GCR", true, true, true, false, 500)) {
            free_raw(buf_va);
            return false;
        }

        // Stage E: KfdSideCapture (4x fork+prefetch -> join -> end_capture -> 20x replay)
        stream_is_open = false;
        code_dirty = false;
        koff = 0;
        if (!rt.begin_capture()) {
            std::fprintf(stderr, "[side-smoke] E_BEGIN_CAPTURE FAIL\n");
            free_raw(buf_va);
            return false;
        }
        uint64_t last_tok = 0;
        for (int k = 0; k < 4; ++k) {
            uint64_t tok = 0;
            if (!fork_side(&tok, true) ||
                !launch_side("k_prefetch_64b", n_wg, 1, 1, 256, 1, 1, pfa, sizeof(pfa))) {
                rt.abort_capture();
                dump_side_state("E_CAP_FAIL", k, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            kick_side();
            last_tok = tok;
        }
        barrier_side();
        join_side(last_tok, false);
        std::vector<uint32_t> pm4;
        std::vector<uint8_t> karg;
        KfdSideCapture sc;
        uint64_t kgen = 0;
        if (!rt.end_capture(pm4, karg, kgen, nullptr, &sc) || !sc.valid()) {
            std::fprintf(stderr, "[side-smoke] E_END_CAPTURE FAIL valid=%d s1_words=%zu\n",
                         sc.valid() ? 1 : 0, sc.pm4.size());
            free_raw(buf_va);
            return false;
        }
        std::fprintf(stderr, "[side-smoke] E_CAP shape q0_w=%zu s1_w=%zu s1_karg=%zu forks=%u s1_join_off=%u q0_join_off=%u\n",
                     pm4.size(), sc.pm4.size(), sc.karg.size(), sc.fork_count, sc.s1_join_off, sc.q0_join_off);
        std::fflush(stderr);
        const uint64_t cap_f = submit();
        if (!wait_mem_u64_timeout(fence_mem, cap_f, 500)) {
            dump_side_state("E_CAP_RUN_TIMEOUT", 0, xq_main_val, xq_side_val);
            free_raw(buf_va);
            return false;
        }
        side_q.koff = 0;
        for (int it = 0; it < 500; ++it) {
            uint64_t ngen = 0;
            if (!rt.replay(pm4, karg, kgen, ngen, &sc)) {
                dump_side_state("E_REPLAY_FAIL", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            kgen = ngen;
            const uint64_t rf = submit();
            if (!wait_mem_u64_timeout(fence_mem, rf, 500)) {
                dump_side_state("E_REPLAY_TIMEOUT", it, xq_main_val, xq_side_val);
                // Re-sample after 50ms + dump s1 join packet words + test submit_side() unstick
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                const uint32_t j = sc.s1_join_off;
                if (j >= 5u && j + 2u < sc.pm4.size()) {
                    std::fprintf(stderr,
                        "[side-smoke] E_JOIN_PKT hdr=0x%x ev=0x%x dsel=0x%x lo=0x%x hi=0x%x v_lo=%u v_hi=%u\n",
                        sc.pm4[j - 5u], sc.pm4[j - 4u], sc.pm4[j - 3u],
                        sc.pm4[j - 2u], sc.pm4[j - 1u], sc.pm4[j], sc.pm4[j + 1u]);
                }
                const uint64_t sf_chk = submit_side();
                const bool s_un = wait_mem_u64_timeout(side_q.fence_mem, sf_chk, 500);
                dump_side_state(s_un ? "E_AFTER_SUB_SIDE_OK" : "E_AFTER_SUB_SIDE_TIMEOUT", it, xq_main_val, xq_side_val);
                free_raw(buf_va);
                return false;
            }
            side_q.koff = 0;
        }
        std::fprintf(stderr, "[side-smoke] E_REPLAY PASS (500/500)\n");
        std::fflush(stderr);
        free_raw(buf_va);
        return all_ok;
    }
    void kick() {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
        *wptr = put;
        __builtin_ia32_sfence();
        *doorbell = put;
#else
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        *wptr = put;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        *doorbell = put;
#endif
        committed = put;
    }

    bool emit_raw(const uint32_t* words, size_t count) {
        if (gpu_hung) return fail("GPU is hung (prior fence timeout)");
        constexpr size_t capacity = RING_BYTES / sizeof(uint32_t);
        constexpr size_t mask = capacity - 1;
        if (__builtin_expect(count > capacity - 64, 0)) {
            error = "PM4 packet stream exceeds ring capacity";
            return false;
        }

        if (__builtin_expect((((put - cached_rptr) & mask) + count) > capacity - 64, 0)) {
            cached_rptr = *rptr;
            while ((((put - cached_rptr) & mask) + count) > capacity - 64) {
                if (committed != put) {
                    kick();
                }
                const auto start = std::chrono::steady_clock::now();
                while ((((put - cached_rptr) & mask) + count) > capacity - 64) {
                    cached_rptr = *rptr;
                    if ((((put - cached_rptr) & mask) + count) <= capacity - 64) break;
                    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                        gpu_hung = true;
                        error = "GPU ring buffer stuck";
                        return false;
                    }
                    std::this_thread::yield();
                }
            }
        }

        const size_t index = put & mask;
        if (__builtin_expect(index + count <= capacity, 1)) {
            std::memcpy(ring + index, words, count * sizeof(uint32_t));
        } else {
            const size_t first = capacity - index;
            std::memcpy(ring + index, words, first * sizeof(uint32_t));
            std::memcpy(ring, words + first, (count - first) * sizeof(uint32_t));
        }
        put += count;
        if (capturing && !capture_overflow) {
            capture_words.insert(capture_words.end(), words, words + count);
        }
        return true;
    }

    bool emit(std::initializer_list<uint32_t> words) {
        return emit_raw(words.begin(), words.size());
    }

    void open_stream_slow() {
        if (stream_is_open) {
            const uint32_t w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                                   0, 0, 0, AM_CODE_INV};
            if (emit_raw(w, 8)) code_dirty = false;
            return;
        }
        const uint32_t gcr = AM_READ_INV | ((host_dirty && !gl2_clean) ? AM_GL2_INV : 0u) | (code_dirty ? AM_CODE_INV : 0u);
        const uint32_t w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                               0, 0, 0, gcr};
        if (emit_raw(w, 8)) {
            stream_is_open = true;
            code_dirty = false;
            host_dirty = false;
        }
    }

    inline void open_stream() {
        if (__builtin_expect(!stream_is_open || code_dirty, 0)) {
            open_stream_slow();
        }
    }

    bool barrier() {
        if (__builtin_expect(patching, 0)) {
            if (patch_failed || patch_cursor >= patch_end ||
                patch_events[patch_cursor].kind != KfdCaptureEvent::Barrier) {
                patch_failed = true;
                return false;
            }
            ++patch_cursor;
            return true;
        }
        if (__builtin_expect(!error.empty(), 0)) error.clear();
        open_stream();
        const uint32_t w[10] = {
            pkt3(PKT3_EVENT_WRITE, 0),
            EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8),
            pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
            0, 0, 0, AM_BARRIER_INV
        };
        emit_raw(w, 10);
        if (capturing && !capture_overflow && error.empty()) {
            KfdCaptureEvent ev{};
            ev.kind = KfdCaptureEvent::Barrier;
            capture_events.push_back(ev);
        }
        ++barrier_seq;
        return error.empty();
    }

    bool barrier_flush_only() {
        if (__builtin_expect(patching, 0)) {
            if (patch_failed || patch_cursor >= patch_end ||
                patch_events[patch_cursor].kind != KfdCaptureEvent::BarrierFlush) {
                patch_failed = true;
                return false;
            }
            ++patch_cursor;
            return true;
        }
        if (__builtin_expect(!error.empty(), 0)) error.clear();
        open_stream();
        const uint32_t w[2] = {
            pkt3(PKT3_EVENT_WRITE, 0),
            EV_CS_PARTIAL_FLUSH | (EV_INDEX_PARTIAL_FLUSH << 8)
        };
        emit_raw(w, 2);
        if (capturing && !capture_overflow && error.empty()) {
            KfdCaptureEvent ev{};
            ev.kind = KfdCaptureEvent::BarrierFlush;
            capture_events.push_back(ev);
        }
        return error.empty();
    }

    uint64_t submit() {
        if (gpu_hung || put == fence_put) {
            return fence;
        }
        if (capturing) {
            capture_overflow = true;
        }

        const uint64_t current = fence + 1;
        const uint64_t address = sig_va;
        const uint32_t event = EV_CACHE_FLUSH_AND_INV_TS |
                               (EV_INDEX_END_OF_PIPE << 8) | RM_GCR_ALL;
        if (!emit({pkt3(PKT3_RELEASE_MEM, 6), event, 2u << 29,
                   static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32),
                   static_cast<uint32_t>(current), static_cast<uint32_t>(current >> 32), 0})) {
            return fence;
        }
        fence = current;
        fence_put = put;
        kick();
        stream_is_open = false;
        state.valid = false;
        return current;
    }

    bool wait(uint64_t target) {
        if (gpu_hung) {
            if (error.empty()) error = "GPU is hung (prior fence timeout)";
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        uint32_t spins = 0u;
        uint32_t mode = 0u; // 0: zero-latency spin (<50ms), 1: yield (50-250ms), 2: sleep (>250ms)
        while (*fence_mem < target) {
            ++spins;
            if (__builtin_expect(mode == 0u, 1)) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#else
                std::this_thread::yield();
#endif
                if (__builtin_expect((spins & 16383u) == 0u, 0)) {
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    if (elapsed > std::chrono::milliseconds(50)) mode = 1u;
                }
            } else if (mode == 1u) {
                std::this_thread::yield();
                if ((spins & 1023u) == 0u) {
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    if (elapsed > std::chrono::milliseconds(250)) mode = 2u;
                }
            } else {
                if ((spins & 63u) == 0u &&
                    std::chrono::steady_clock::now() - start > std::chrono::seconds(30)) {
                    gpu_hung = true;
                    return fail("GPU hang while waiting for fence");
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (target >= fence && put == fence_put) {
            cached_rptr = put;
            koff = 0;
            gl2_clean = true;
            if (side_q.queue_id >= 0 && side_ro_joined && side_q.put == side_q.committed && !side_capturing) {
                side_q.koff = 0;
            }
        }
        return true;
    }

    bool load_hsaco(const std::string& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            return fail("cannot open HSACO: " + path);
        }
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
        if (data.size() < sizeof(Elf64_Ehdr)) {
            return fail("HSACO file is too small");
        }

        Elf64_Ehdr header{};
        std::memcpy(&header, data.data(), sizeof(header));
        if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
            header.e_ident[EI_CLASS] != ELFCLASS64 ||
            header.e_ident[EI_DATA] != ELFDATA2LSB ||
            header.e_machine != EM_AMDGPU || header.e_type != ET_DYN ||
            (header.e_flags & 0xff) != 0x4a) {
            return fail("HSACO is not a gfx1151 AMDGPU code object");
        }
        const uint64_t ph_bytes = static_cast<uint64_t>(header.e_phnum) * header.e_phentsize;
        const uint64_t sh_bytes = static_cast<uint64_t>(header.e_shnum) * header.e_shentsize;
        if ((header.e_phnum > 0 && header.e_phentsize < sizeof(Elf64_Phdr)) ||
            (header.e_shnum > 0 && header.e_shentsize < sizeof(Elf64_Shdr)) ||
            header.e_phoff > data.size() || ph_bytes > data.size() - header.e_phoff ||
            header.e_shoff > data.size() || sh_bytes > data.size() - header.e_shoff) {
            return fail("invalid HSACO header offsets");
        }

        std::vector<Elf64_Phdr> phdrs(header.e_phnum);
        for (size_t i = 0; i < phdrs.size(); ++i) {
            std::memcpy(&phdrs[i], data.data() + header.e_phoff + i * header.e_phentsize,
                        sizeof(Elf64_Phdr));
        }
        std::vector<Elf64_Shdr> shdrs(header.e_shnum);
        for (size_t i = 0; i < shdrs.size(); ++i) {
            std::memcpy(&shdrs[i], data.data() + header.e_shoff + i * header.e_shentsize,
                        sizeof(Elf64_Shdr));
        }

        uint64_t span = 0;
        for (const auto& ph : phdrs) {
            if (ph.p_type == PT_LOAD) {
                if (ph.p_memsz > UINT64_MAX - ph.p_vaddr) {
                    return fail("HSACO segment virtual range overflow");
                }
                if (ph.p_filesz > ph.p_memsz) {
                    return fail("HSACO segment filesz exceeds memsz");
                }
                span = std::max(span, ph.p_vaddr + ph.p_memsz);
            }
        }
        if (span == 0) {
            return fail("HSACO has no PT_LOAD segments");
        }

        const uint64_t base = alloc_raw(span, false, false, true);
        if (!base) {
            return false;
        }
        auto fail_hsaco = [&](const std::string& msg) -> bool {
            free_raw(base);
            return fail(msg);
        };
        uint8_t* code = reinterpret_cast<uint8_t*>(base);
        std::memset(code, 0, span);

        for (const auto& ph : phdrs) {
            if (ph.p_type == PT_LOAD && ph.p_filesz) {
                if (ph.p_offset > data.size() || ph.p_filesz > data.size() - ph.p_offset ||
                    ph.p_vaddr > span || ph.p_filesz > span - ph.p_vaddr) {
                    return fail_hsaco("invalid HSACO segment");
                }
                std::memcpy(code + ph.p_vaddr, data.data() + ph.p_offset, ph.p_filesz);
            }
        }

        const Elf64_Shdr* symbol_section = nullptr;
        for (const auto& section : shdrs) {
            if (section.sh_type == SHT_RELA) {
                if (section.sh_entsize < sizeof(Elf64_Rela) ||
                    section.sh_offset > data.size() ||
                    section.sh_size > data.size() - section.sh_offset) {
                    return fail_hsaco("invalid HSACO relocation section");
                }
                const size_t rela_end = static_cast<size_t>(section.sh_offset + section.sh_size);
                for (size_t offset = static_cast<size_t>(section.sh_offset);
                     rela_end - offset >= sizeof(Elf64_Rela);
                     offset += static_cast<size_t>(section.sh_entsize)) {
                    Elf64_Rela rela{};
                    std::memcpy(&rela, data.data() + offset, sizeof(rela));
                    if (ELF64_R_TYPE(rela.r_info) != 13) { // R_AMDGPU_RELATIVE64
                        return fail_hsaco("unsupported HSACO relocation");
                    }
                    if (rela.r_offset > span || span - rela.r_offset < sizeof(uint64_t)) {
                        return fail_hsaco("HSACO relocation offset out of bounds");
                    }
                    store_value(code + rela.r_offset,
                                static_cast<uint64_t>(base + static_cast<uint64_t>(rela.r_addend)));
                    if (rela_end - offset < static_cast<size_t>(section.sh_entsize)) {
                        break;
                    }
                }
            } else if ((section.sh_type == SHT_SYMTAB || section.sh_type == SHT_DYNSYM) &&
                       (!symbol_section || section.sh_size > symbol_section->sh_size)) {
                // upstream clang leaves some kernels out of .dynsym: keep the larger table
                symbol_section = &section;
            }
        }
        if (!symbol_section || symbol_section->sh_entsize < sizeof(Elf64_Sym) ||
            symbol_section->sh_offset > data.size() ||
            symbol_section->sh_size > data.size() - symbol_section->sh_offset ||
            symbol_section->sh_link >= shdrs.size()) {
            return fail_hsaco("HSACO has invalid or missing symbol table");
        }

        const size_t symbol_count = static_cast<size_t>(symbol_section->sh_size / symbol_section->sh_entsize);
        const Elf64_Shdr& strings = shdrs[symbol_section->sh_link];
        if (strings.sh_offset > data.size() ||
            strings.sh_size > data.size() - strings.sh_offset) {
            return fail_hsaco("HSACO has invalid string table");
        }
        const uint8_t* strtab = data.data() + strings.sh_offset;
        const size_t strtab_size = strings.sh_size;

        for (size_t i = 0; i < symbol_count; ++i) {
            Elf64_Sym symbol{};
            std::memcpy(&symbol, data.data() + symbol_section->sh_offset +
                        i * symbol_section->sh_entsize, sizeof(symbol));
            if (symbol.st_name >= strtab_size) {
                continue;
            }
            const char* name = reinterpret_cast<const char*>(strtab + symbol.st_name);
            const size_t max_len = strtab_size - symbol.st_name;
            const void* nul = std::memchr(name, '\0', max_len);
            if (!nul) {
                continue;
            }
            const std::string kernel_name(name, static_cast<const char*>(nul) - name);
            if (kernel_name.size() < 3 || kernel_name.compare(kernel_name.size() - 3, 3, ".kd") != 0) {
                continue;
            }
            if (symbol.st_value > span || span - symbol.st_value < 64u) {
                continue;
            }

            const uint64_t kd_address = base + symbol.st_value;
            (void)kd_address;
            uint8_t* kd = code + symbol.st_value;
            uint32_t lds = 0, priv = 0, kernarg_size = 0;
            int64_t entry_offset = 0;
            uint32_t rsrc3 = 0, rsrc1 = 0, rsrc2 = 0;
            uint16_t kcp = 0;
            std::memcpy(&lds, kd + 0, sizeof(lds));
            std::memcpy(&priv, kd + 4, sizeof(priv));
            std::memcpy(&kernarg_size, kd + 8, sizeof(kernarg_size));
            std::memcpy(&entry_offset, kd + 16, sizeof(entry_offset));
            std::memcpy(&rsrc3, kd + 44, sizeof(rsrc3));
            std::memcpy(&rsrc1, kd + 48, sizeof(rsrc1));
            std::memcpy(&rsrc2, kd + 52, sizeof(rsrc2));
            std::memcpy(&kcp, kd + 56, sizeof(kcp));

            uint64_t pgm_off = 0;
            bool pgm_ok = false;
            if (entry_offset >= 0) {
                const uint64_t eo = static_cast<uint64_t>(entry_offset);
                if (eo < span - symbol.st_value) {
                    pgm_off = symbol.st_value + eo;
                    pgm_ok = true;
                }
            } else {
                const uint64_t mag = static_cast<uint64_t>(-(entry_offset + 1)) + 1u;
                if (mag <= symbol.st_value) {
                    pgm_off = symbol.st_value - mag;
                    pgm_ok = (pgm_off < span);
                }
            }
            const uint64_t pgm = pgm_ok ? (base + pgm_off) : 0u;
            if (!pgm_ok || priv || (kcp & KCP_BAD) || !(kcp & KCP_WAVE32) ||
                lds > GFX1151_LDS_BYTES || (pgm & 0xff)) {
                std::fprintf(stderr, "kfd-runtime: WARNING skipped kernel %s (priv=%u lds=%u kcp=0x%x pgm=0x%llx)\n",
                             kernel_name.c_str(), priv, lds, static_cast<unsigned>(kcp),
                             static_cast<unsigned long long>(pgm));
                continue;
            }

            KfdKernelInfo info;
            info.pgm = pgm;
            info.pgm_lo = static_cast<uint32_t>((pgm >> 8) & 0xffffffff);
            info.pgm_hi = static_cast<uint32_t>((pgm >> 40) & 0xffffffff);
            info.rsrc1 = rsrc1 | RSRC1_PRIV;
            info.rsrc2 = rsrc2;
            info.rsrc2_eff = (rsrc2 & ~(0x1ffu << 15)) | ((lds ? ((lds + 511u) / 512u) : 0u) << 15);
            info.rsrc3 = rsrc3;
            info.lds = lds;
            info.kernarg_size = kernarg_size;
            info.kcp = kcp;
            kernel_names.push_back(kernel_name.substr(0, kernel_name.size() - 3));
            kernel_infos.push_back(info);
        }

        rebuild_flat_table();
        code_dirty = true;
        side_q.code_dirty = true;
        karg_gen = 0;
        return true;
    }

    bool launch_info(const KfdKernelInfo& kernel,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t bx, uint32_t by, uint32_t bz,
                     const void* args_ptr, size_t args_size) {
        if (__builtin_expect(gx == 0 || gy == 0 || gz == 0, 0)) {
            return true;
        }
        const bool dispatch_ptr = (kernel.kcp & KCP_DISPATCH_PTR) != 0;
        const size_t kernel_args_size = kernel.kernarg_size > args_size ? kernel.kernarg_size : args_size;
        if (__builtin_expect(patching, 0)) {
            if (patch_failed || patch_cursor >= patch_end) {
                patch_failed = true;
                return false;
            }
            const KfdCaptureEvent& ev = patch_events[patch_cursor++];
            if (ev.kind != KfdCaptureEvent::Launch ||
                ev.kernel != static_cast<const void*>(&kernel) ||
                ev.gx != gx || ev.gy != gy || ev.gz != gz ||
                ev.bx != bx || ev.by != by || ev.bz != bz ||
                ev.args_size != args_size ||
                ev.kernel_args_size != kernel_args_size ||
                ev.dispatch_ptr != dispatch_ptr) {
                patch_failed = true;
                return false;
            }
            if (args_size > 0 && args_ptr != nullptr) {
                const uint32_t data_off = static_cast<uint32_t>(patch_bytes->size());
                const uint8_t* src = static_cast<const uint8_t*>(args_ptr);
                patch_bytes->insert(patch_bytes->end(), src, src + args_size);
                patch_out->push_back({ev.karg_off, static_cast<uint32_t>(args_size), data_off});
            }
            return true;
        }
        if (__builtin_expect(!error.empty(), 0)) error.clear();
        if (__builtin_expect(args_size > karg_size || kernel.kernarg_size > karg_size, 0)) {
            return fail("kernel arguments exceed karg buffer capacity");
        }
        const size_t align64 = rup(kernel_args_size, 64);
        const size_t dp_pad = dispatch_ptr ? 64u : 0u;
        if (__builtin_expect(align64 < kernel_args_size || align64 > karg_size - dp_pad, 0)) {
            return fail("kernel arguments exceed karg buffer capacity");
        }
        const size_t allocation_size = rup(align64 + dp_pad, 128);
        if (__builtin_expect(allocation_size < align64 + dp_pad || allocation_size > karg_size, 0)) {
            return fail("kernel arguments exceed karg buffer capacity");
        }
        open_stream();

        if (__builtin_expect(koff > karg_size - allocation_size, 0)) {
            if (capturing) capture_overflow = true;
            if (!wait(submit())) {
                return false;
            }
            koff = 0;
            open_stream();
        }
        if (!capturing) {
            karg_gen = 0; // non-captured launch mutated karg_va
        }

        const size_t koff_this = koff;
        const uint64_t kernel_args = karg_va + koff_this;
        koff += allocation_size;
        uint8_t* kernarg = reinterpret_cast<uint8_t*>(kernel_args);
        if (__builtin_expect(args_size > 0 && args_ptr != nullptr, 1)) {
            std::memcpy(kernarg, args_ptr, args_size);
        }
        if (__builtin_expect(kernel_args_size > args_size, 0)) {
            std::memset(kernarg + args_size, 0, kernel_args_size - args_size);
        }

        uint32_t user_data[4];
        size_t n_ud = 0;
        if (__builtin_expect(dispatch_ptr, 0)) {
            const uint64_t packet = kernel_args + rup(kernel_args_size, 64);
            std::memset(reinterpret_cast<void*>(packet), 0, 64);
            uint8_t* p = reinterpret_cast<uint8_t*>(packet);
            const uint16_t header[6] = {0, 3, static_cast<uint16_t>(bx),
                                        static_cast<uint16_t>(by), static_cast<uint16_t>(bz), 0};
            std::memcpy(p, header, sizeof(header));
            const uint32_t grid[3] = {gx * bx, gy * by, gz * bz};
            std::memcpy(p + 12, grid, sizeof(grid));
            store_value(p + 28, kernel.lds);
            store_value(p + 40, kernel_args);
            user_data[n_ud++] = static_cast<uint32_t>(packet);
            user_data[n_ud++] = static_cast<uint32_t>(packet >> 32);
        }
        if (__builtin_expect((kernel.kcp & KCP_KERNARG_PTR) != 0, 1)) {
            user_data[n_ud++] = static_cast<uint32_t>(kernel_args);
            user_data[n_ud++] = static_cast<uint32_t>(kernel_args >> 32);
        }

        const bool simd_dest_cntl = kfd_simd_dest_cntl_enabled();
        const uint32_t rlimits = (simd_dest_cntl && (bx * by * bz >= 128u)) ? (1u << 22) : 0u;

        uint32_t words[48];
        size_t nw = 0;
        const bool first = !state.valid;
        if (first || state.pgm != kernel.pgm) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 2);
            words[nw++] = R_COMPUTE_PGM_LO - SH_REG_BASE;
            words[nw++] = kernel.pgm_lo;
            words[nw++] = kernel.pgm_hi;
        }
        if (first || state.rsrc1 != kernel.rsrc1 || state.rsrc2 != kernel.rsrc2_eff) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 2);
            words[nw++] = R_COMPUTE_PGM_RSRC1 - SH_REG_BASE;
            words[nw++] = kernel.rsrc1;
            words[nw++] = kernel.rsrc2_eff;
        }
        if (first || state.rsrc3 != kernel.rsrc3) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 1);
            words[nw++] = R_COMPUTE_PGM_RSRC3 - SH_REG_BASE;
            words[nw++] = kernel.rsrc3;
        }
        if (first || state.rlimits != rlimits) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 1);
            words[nw++] = R_COMPUTE_RESOURCE_LIMITS - SH_REG_BASE;
            words[nw++] = rlimits;
        }
        if (__builtin_expect(first, 0)) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 3);
            words[nw++] = R_COMPUTE_RESTART_X - SH_REG_BASE;
            words[nw++] = 0;
            words[nw++] = 0;
            words[nw++] = 0;
        }
        if (n_ud > 0) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, static_cast<uint32_t>(n_ud));
            words[nw++] = R_COMPUTE_USER_DATA_0 - SH_REG_BASE;
            for (size_t i = 0; i < n_ud; ++i) words[nw++] = user_data[i];
        }
        if (__builtin_expect(first, 0)) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 6);
            words[nw++] = R_COMPUTE_START_X - SH_REG_BASE;
            words[nw++] = 0;
            words[nw++] = 0;
            words[nw++] = 0;
            words[nw++] = bx;
            words[nw++] = by;
            words[nw++] = bz;
        } else if (state.bx != bx && state.by == by && state.bz == bz) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 1);
            words[nw++] = R_COMPUTE_NUM_THREAD_X - SH_REG_BASE;
            words[nw++] = bx;
        } else if (state.bx != bx || state.by != by || state.bz != bz) {
            words[nw++] = pkt3(PKT3_SET_SH_REG, 3);
            words[nw++] = R_COMPUTE_NUM_THREAD_X - SH_REG_BASE;
            words[nw++] = bx;
            words[nw++] = by;
            words[nw++] = bz;
        }
        words[nw++] = pkt3(PKT3_DISPATCH_DIRECT, 3);
        words[nw++] = gx;
        words[nw++] = gy;
        words[nw++] = gz;
        words[nw++] = DISPATCH_INIT_W32;
        gl2_clean = false;
        if (!emit_raw(words, nw)) {
            return false;
        }
        if (capturing && !capture_overflow) {
            KfdCaptureEvent ev{};
            ev.kind = KfdCaptureEvent::Launch;
            ev.dispatch_ptr = dispatch_ptr;
            ev.gx = gx; ev.gy = gy; ev.gz = gz;
            ev.bx = bx; ev.by = by; ev.bz = bz;
            ev.karg_off = static_cast<uint32_t>(koff_this);
            ev.args_size = static_cast<uint32_t>(args_size);
            ev.kernel_args_size = static_cast<uint32_t>(kernel_args_size);
            ev.kernel = static_cast<const void*>(&kernel);
            capture_events.push_back(ev);
        }

        state.pgm = kernel.pgm;
        state.rsrc1 = kernel.rsrc1;
        state.rsrc2 = kernel.rsrc2_eff;
        state.rsrc3 = kernel.rsrc3;
        state.rlimits = rlimits;
        state.bx = bx;
        state.by = by;
        state.bz = bz;
        state.valid = true;
        return error.empty();
    }

    bool launch(const char* name,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                const void* args_ptr, size_t args_size) {
        const KfdKernelInfo* kernel = find_kernel_info(name);
        if (__builtin_expect(!kernel, 0)) {
            return fail(std::string("kernel not found in HSACO: ") + name);
        }
        return launch_info(*kernel, gx, gy, gz, bx, by, bz, args_ptr, args_size);
    }

    void shutdown() {
        if (!gpu_hung && queue_id >= 0 && kfd >= 0 && put != fence_put) {
            wait(submit());
        }
        if (side_q.queue_id >= 0 && kfd >= 0) {
            if (!gpu_hung && side_q.put != side_q.fence_put) wait_side(submit_side());
            uint32_t destroy[2] = {static_cast<uint32_t>(side_q.queue_id), 0};
            xioctl(IOC_DESTROY_QUEUE, destroy);
            side_q.queue_id = -1;
        }
        if (side_q.db_page) {
            ::munmap(side_q.db_page, 0x2000);
            side_q.db_page = nullptr;
            side_q.doorbell = nullptr;
        }
        if (queue_id >= 0 && kfd >= 0) {
            if (!gpu_hung) {
                const uint64_t current = submit();
                wait(current);
            }
            uint32_t destroy[2] = {static_cast<uint32_t>(queue_id), 0};
            xioctl(IOC_DESTROY_QUEUE, destroy);
            queue_id = -1;
        }
        if (db_page) {
            ::munmap(db_page, 0x2000);
            db_page = nullptr;
            doorbell = nullptr;
        }
        while (!allocations.empty()) {
            free_raw(allocations.back().va);
        }
        if (drm >= 0) {
            ::close(drm);
            drm = -1;
        }
        if (kfd >= 0) {
            ::close(kfd);
            kfd = -1;
        }
    }
};

KfdRuntime::~KfdRuntime() {
    close();
}

bool KfdRuntime::available() {
    return ::access("/dev/kfd", R_OK | W_OK) == 0;
}

bool KfdRuntime::memory_info(size_t* free_bytes, size_t* total_bytes) {
    unsigned long long mem_total_kb = 0;
    unsigned long long mem_avail_kb = 0;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        unsigned long long value = 0;
        if (std::sscanf(line.c_str(), "MemTotal: %llu kB", &value) == 1) {
            mem_total_kb = value;
        } else if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &value) == 1) {
            mem_avail_kb = value;
        }
    }

    unsigned long long gtt_total = 0;
    unsigned long long gtt_used = 0;
    for (int card = 0; card < 16; ++card) {
        const std::string base = "/sys/class/drm/card" + std::to_string(card) + "/device/";
        std::ifstream total_file(base + "mem_info_gtt_total");
        std::ifstream used_file(base + "mem_info_gtt_used");
        if (!total_file || !used_file) {
            continue;
        }
        unsigned long long total_value = 0;
        unsigned long long used_value = 0;
        if ((total_file >> total_value) && total_value > 0 &&
            (used_file >> used_value)) {
            gtt_total = total_value;
            gtt_used = used_value;
            break;
        }
    }

    size_t mem_total = static_cast<size_t>(mem_total_kb) * 1024u;
    size_t mem_available = static_cast<size_t>(mem_avail_kb) * 1024u;
    size_t total = mem_total;
    size_t available = mem_available;
    if (gtt_total > 0) {
        total = static_cast<size_t>(gtt_total);
        size_t gtt_free = gtt_used < gtt_total
            ? static_cast<size_t>(gtt_total - gtt_used)
            : 0;
        if (available == 0 || gtt_free < available) {
            available = gtt_free;
        }
    }

    if (free_bytes) {
        *free_bytes = available;
    }
    if (total_bytes) {
        *total_bytes = total;
    }
    return total != 0;
}

bool KfdRuntime::open() {
    return initialize();
}

bool KfdRuntime::initialize() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (impl_) {
        return true;
    }

    impl_ = new (std::nothrow) Impl;
    if (!impl_) {
        last_error_ = "out of memory";
        return false;
    }
    if (!impl_->open_device() || !impl_->create_queue()) {
        last_error_ = impl_->error;
        close();
        return false;
    }
    last_error_.clear();
    return true;
}

void KfdRuntime::close() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        return;
    }
    impl_->shutdown();
    delete impl_;
    impl_ = nullptr;
}

KfdAllocation KfdRuntime::alloc(size_t size, bool uncached) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return {};
    }
    const uint64_t va = impl_->alloc_raw(size, uncached);
    if (!va) {
        last_error_ = impl_->error;
        return {};
    }
    const auto& allocation = impl_->allocations.back();
    return {allocation.va, allocation.handle, allocation.size, allocation.uncached};
}

KfdAllocation KfdRuntime::alloc_vram(size_t size) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return {};
    }
    const uint64_t va = impl_->alloc_raw(size, false, true);
    if (!va) {
        last_error_ = impl_->error;
        return {};
    }
    const auto& allocation = impl_->allocations.back();
    return {allocation.va, allocation.handle, allocation.size, allocation.uncached};
}

void KfdRuntime::release(const KfdAllocation& allocation) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (impl_) {
        impl_->free_raw(allocation.va);
    }
}

void* KfdRuntime::address(const KfdAllocation& allocation) const {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(allocation.va));
}

bool KfdRuntime::is_gpu_mapped(const void* ptr, size_t bytes) const {
    const uint64_t va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ && impl_->is_gpu_mapped_locked(va, bytes);
}

void KfdRuntime::dump_gpu_ptr_info(const void* ptr, size_t bytes, const char* tag) const {
    const uint64_t va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) return;
    uint64_t ava = 0u, asz = 0u;
    int hit = 0;
    for (const auto& a : impl_->allocations) {
        if (va >= a.va && bytes <= a.size && va - a.va <= a.size - bytes) {
            ava = a.va; asz = a.size; hit = 1; break;
        }
    }
    std::fprintf(stderr, "[side-sync] %s ptr=0x%llx bytes=%zu mapped=%d alloc=[0x%llx..0x%llx) q0_karg_va=0x%llx s1_karg_va=0x%llx\n",
                 tag ? tag : "", (unsigned long long)va, bytes, hit,
                 (unsigned long long)ava, (unsigned long long)(ava + asz),
                 (unsigned long long)impl_->karg_va, (unsigned long long)impl_->side_q.karg_va);
    std::fflush(stderr);
}

bool KfdRuntime::load_hsaco(const std::string& path) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->load_hsaco(path);
    if (!result) {
        last_error_ = impl_->error;
    } else if (const char* sm = std::getenv("GGML_KFD_SIDE_SMOKE"); sm && sm[0] && std::strcmp(sm, "0") != 0) {
        const bool ok = impl_->run_side_smoke(*this);
        if (std::strcmp(sm, "exit") == 0) {
            std::_Exit(ok ? 0 : 2);
        }
    }
    return result;
}

namespace {
thread_local KfdRuntime* g_tl_batch_rt = nullptr;
}

KfdRuntime::BatchGuard::BatchGuard(KfdRuntime& rt) : rt_(rt), prev_(g_tl_batch_rt) {
    rt_.mutex_.lock();
    g_tl_batch_rt = &rt_;
}

KfdRuntime::BatchGuard::~BatchGuard() {
    g_tl_batch_rt = prev_;
    rt_.mutex_.unlock();
}

KfdRuntime::KernelHandle KfdRuntime::find_kernel(const char* name) const {
    if (g_tl_batch_rt == this) {
        return impl_ ? impl_->find_kernel_info(name) : nullptr;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ ? impl_->find_kernel_info(name) : nullptr;
}

bool KfdRuntime::launch_handle(KernelHandle handle,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const void* args, size_t args_size) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_ || !handle, 0)) {
            last_error_ = !impl_ ? "KFD runtime is not initialized" : "null kernel handle";
            return false;
        }
        const bool result = impl_->launch_info(*static_cast<const KfdKernelInfo*>(handle),
                                               gx, gy, gz, bx, by, bz, args, args_size);
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || !handle) {
        last_error_ = !impl_ ? "KFD runtime is not initialized" : "null kernel handle";
        return false;
    }
    const bool result = impl_->launch_info(*static_cast<const KfdKernelInfo*>(handle),
                                           gx, gy, gz, bx, by, bz, args, args_size);
    if (!result) last_error_ = impl_->error;
    return result;
}

bool KfdRuntime::launch_static(const char* static_name,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t bx, uint32_t by, uint32_t bz,
                               const void* args, size_t args_size) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        const KfdKernelInfo* kernel = impl_->find_kernel_static(static_name);
        if (__builtin_expect(!kernel, 0)) {
            last_error_ = std::string("kernel not found in HSACO: ") + static_name;
            return false;
        }
        const bool result = impl_->launch_info(*kernel, gx, gy, gz, bx, by, bz, args, args_size);
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        const bool sync_each = kfd_sync_each_enabled();
        if (__builtin_expect(sync_each && result, 0)) {
            std::fprintf(stderr, "[SYNC] %s g=(%u,%u,%u) b=(%u,%u,%u)\n", static_name, gx, gy, gz, bx, by, bz);
            std::fflush(stderr);
            return finish();
        }
        return result;
    }
    return launch(static_name, gx, gy, gz, bx, by, bz, args, args_size);
}

bool KfdRuntime::launch(const char* name,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const void* args, size_t args_size) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        const bool result = impl_->launch(name, gx, gy, gz, bx, by, bz, args, args_size);
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        const bool sync_each = kfd_sync_each_enabled();
        if (__builtin_expect(sync_each && result, 0)) {
            std::fprintf(stderr, "[SYNC] %s g=(%u,%u,%u) b=(%u,%u,%u)\n", name, gx, gy, gz, bx, by, bz);
            std::fflush(stderr);
            return finish();
        }
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->launch(name, gx, gy, gz, bx, by, bz, args, args_size);
    if (!result) {
        last_error_ = impl_->error;
    }
    return result;
}

bool KfdRuntime::launch(const std::string& name,
                        uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t bx, uint32_t by, uint32_t bz,
                        const std::vector<uint8_t>& args) {
    return launch(name.c_str(), gx, gy, gz, bx, by, bz, args.data(), args.size());
}

bool KfdRuntime::barrier() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        const bool result = impl_->barrier();
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->barrier();
    if (!result) {
        last_error_ = impl_->error;
    }
    return result;
}

bool KfdRuntime::barrier_flush_only() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        const bool result = impl_->barrier_flush_only();
        if (__builtin_expect(!result, 0)) {
            last_error_ = impl_->error;
        }
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->barrier_flush_only();
    if (!result) {
        last_error_ = impl_->error;
    }
    return result;
}

uint64_t KfdRuntime::barrier_count() const {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        return impl_ ? impl_->barrier_seq : 0u;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ ? impl_->barrier_seq : 0u;
}

void KfdRuntime::flush() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (impl_ && impl_->committed != impl_->put) {
            impl_->kick();
        }
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (impl_ && impl_->committed != impl_->put) {
        impl_->kick();
    }
}

void KfdRuntime::record_timestamp(uint64_t gpu_va) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_ || impl_->patching) return;
        impl_->open_stream();
        const uint32_t event = 40u | (EV_INDEX_END_OF_PIPE << 8);
        const uint32_t w[8] = {pkt3(PKT3_RELEASE_MEM, 6), event, 3u << 29,
                               static_cast<uint32_t>(gpu_va), static_cast<uint32_t>(gpu_va >> 32),
                               0u, 0u, 0u};
        impl_->emit_raw(w, 8);
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || impl_->patching) return;
    impl_->open_stream();
    // EV_BOTTOM_OF_PIPE_TS (40), index=5 (EOP), data_sel=3 (64-bit GPU clock counter) -> ZERO stall!
    const uint32_t event = 40u | (EV_INDEX_END_OF_PIPE << 8);
    impl_->emit({pkt3(PKT3_RELEASE_MEM, 6), event, 3u << 29,
                 static_cast<uint32_t>(gpu_va), static_cast<uint32_t>(gpu_va >> 32),
                 0u, 0u, 0u});
}

bool KfdRuntime::finish() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        // Always submit & wait q0 BEFORE wait_side(): s1 may be waiting on a q0 RELEASE_MEM!
        // (When join_side() is in q0, join_side() already called kick_side() so s1 is live.)
        const bool ok_main = impl_->wait(impl_->submit());
        bool ok_side = true;
        if (__builtin_expect(impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put, 0)) {
            impl_->side_wait_tag = "finish_tl";
            ok_side = impl_->wait_side(impl_->submit_side());
        }
        const bool result = ok_main && ok_side;
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool ok_main = impl_->wait(impl_->submit());
    bool ok_side = true;
    if (impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put) {
        impl_->side_wait_tag = "finish_lk";
        ok_side = impl_->wait_side(impl_->submit_side());
    }
    const bool result = ok_main && ok_side;
    if (!result) {
        last_error_ = impl_->error;
    }
    return result;
}

bool KfdRuntime::has_side_queue() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ && impl_->ensure_side_queue();
}

bool KfdRuntime::fork_side(uint64_t* token, bool ro) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        return impl_ && impl_->fork_side(token, ro);
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ && impl_->fork_side(token, ro);
}

bool KfdRuntime::join_side(uint64_t token, bool ro) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_) return false;
        const bool ok = impl_->join_side(token, ro);
        if (!ok) last_error_ = impl_->error;
        return ok;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) return false;
    const bool ok = impl_->join_side(token, ro);
    if (!ok) last_error_ = impl_->error;
    return ok;
}

void KfdRuntime::kick_side() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (impl_) impl_->kick_side();
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (impl_) impl_->kick_side();
}

bool KfdRuntime::launch_on(int qid, const char* name,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz,
                           const void* args, size_t args_size) {
    if (qid == 0) return launch(name, gx, gy, gz, bx, by, bz, args, args_size);
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        const bool ok = impl_->launch_side(name, gx, gy, gz, bx, by, bz, args, args_size);
        if (!ok) last_error_ = impl_->error;
        return ok;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool ok = impl_->launch_side(name, gx, gy, gz, bx, by, bz, args, args_size);
    if (!ok) last_error_ = impl_->error;
    return ok;
}

bool KfdRuntime::barrier_on(int qid) {
    if (qid == 0) return barrier();
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_) return false;
        const bool ok = impl_->barrier_side();
        if (!ok) last_error_ = impl_->error;
        return ok;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) return false;
    const bool ok = impl_->barrier_side();
    if (!ok) last_error_ = impl_->error;
    return ok;
}

bool KfdRuntime::mark_host_written() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        if (__builtin_expect(impl_->put != impl_->fence_put, 0)) {
            if (impl_->capturing) {
                impl_->capture_overflow = true;
                impl_->side_capture_failed = true;
            }
            if (!impl_->wait(impl_->submit())) {
                last_error_ = impl_->error;
                return false;
            }
        }
        if (__builtin_expect(impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put, 0)) {
            if (!impl_->wait_side(impl_->submit_side())) {
                last_error_ = impl_->error;
                return false;
            }
        }
        impl_->side_q.stream_is_open = false;
        impl_->stream_is_open = false;
        impl_->host_dirty = true;
        return true;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    if (impl_->put != impl_->fence_put) {
        if (impl_->capturing) {
            impl_->capture_overflow = true;
            impl_->side_capture_failed = true;
        }
        if (!impl_->wait(impl_->submit())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    if (impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put) {
        if (!impl_->wait_side(impl_->submit_side())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    // Force open_stream() to emit ACQUIRE_MEM/AM_READ_INV before the next launch.
    impl_->side_q.stream_is_open = false;
    impl_->stream_is_open = false;
    impl_->host_dirty = true;
    return true;
}


bool KfdRuntime::is_capturing() const {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        return impl_ && (impl_->capturing || impl_->patching);
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ && (impl_->capturing || impl_->patching);
}

bool KfdRuntime::begin_capture() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || impl_->patching) return false;
    if (impl_->put != impl_->fence_put || impl_->stream_is_open || impl_->koff != 0 || impl_->code_dirty) {
        return false;
    }
    impl_->capturing = true;
    impl_->capture_overflow = false;
    impl_->capture_words.clear();
    impl_->capture_words.reserve(16384);
    impl_->capture_events.clear();
    impl_->capture_events.reserve(1024);
    impl_->clear_side_capture();
    impl_->karg_gen = 0;
    return true;
}

bool KfdRuntime::end_capture(std::vector<uint32_t>& out_pm4,
                             std::vector<uint8_t>& out_karg,
                             uint64_t& out_karg_gen,
                             std::vector<KfdCaptureEvent>* out_events,
                             KfdSideCapture* out_side) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || !impl_->capturing) return false;
    impl_->capturing = false;
    if (out_side) out_side->clear();
    const bool had_side = impl_->side_capturing;
    const size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    const size_t max_side_words = (Impl::SIDE_RING_BYTES / sizeof(uint32_t)) - 128u;
    const bool side_bad = had_side && (
        !out_side || impl_->side_capture_failed || !impl_->side_ro_joined ||
        impl_->side_q.code_dirty ||
        impl_->side_s1_join_off == UINT32_MAX || impl_->side_q0_join_off == UINT32_MAX ||
        impl_->side_capture_words.empty() || impl_->side_capture_words.size() > max_side_words ||
        impl_->side_q.koff > Impl::SIDE_KARG_BYTES ||
        impl_->side_q0_fork_offs.size() != impl_->side_fork_count ||
        impl_->side_s1_fork_offs.size() != impl_->side_fork_count);
    if (impl_->capture_overflow || side_bad || impl_->capture_words.empty() ||
        impl_->capture_words.size() > max_ring_words || impl_->koff > impl_->karg_size) {
        impl_->capture_words.clear();
        impl_->capture_events.clear();
        impl_->clear_side_capture();
        impl_->karg_gen = 0;
        return false;
    }
    if (had_side && out_side) {
        out_side->pm4 = std::move(impl_->side_capture_words);
        out_side->karg.resize(impl_->side_q.koff);
        if (impl_->side_q.koff > 0) {
            std::memcpy(out_side->karg.data(), reinterpret_cast<const void*>(impl_->side_q.karg_va), impl_->side_q.koff);
        }
        out_side->q0_fork_offs = std::move(impl_->side_q0_fork_offs);
        out_side->s1_fork_offs = std::move(impl_->side_s1_fork_offs);
        out_side->s1_join_off  = impl_->side_s1_join_off;
        out_side->q0_join_off  = impl_->side_q0_join_off;
        out_side->fork_count   = impl_->side_fork_count;
    }
    impl_->clear_side_capture();
    out_pm4 = std::move(impl_->capture_words);
    if (out_events) {
        *out_events = std::move(impl_->capture_events);
    } else {
        impl_->capture_events.clear();
    }
    out_karg.resize(impl_->koff);
    if (impl_->koff > 0) {
        std::memcpy(out_karg.data(), reinterpret_cast<const void*>(impl_->karg_va), impl_->koff);
    }
    impl_->karg_gen = ++impl_->next_karg_gen;
    out_karg_gen = impl_->karg_gen;
    return true;
}

void KfdRuntime::abort_capture() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) return;
    impl_->capturing = false;
    impl_->capture_overflow = false;
    impl_->capture_words.clear();
    impl_->capture_events.clear();
    impl_->clear_side_capture();
    impl_->karg_gen = 0;
}

size_t KfdRuntime::capture_event_count() const {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        return impl_ ? impl_->capture_events.size() : 0u;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ ? impl_->capture_events.size() : 0u;
}

bool KfdRuntime::begin_patch(const KfdCaptureEvent* events, size_t event_count,
                             std::vector<KfdKargPatch>* out_patches,
                             std::vector<uint8_t>* out_patch_bytes) {
    std::unique_lock<std::recursive_mutex> lock(mutex_, std::defer_lock);
    if (__builtin_expect(g_tl_batch_rt != this, 0)) {
        lock.lock();
    }
    if (!impl_ || impl_->capturing || !events || !out_patches || !out_patch_bytes) {
        return false;
    }
    impl_->patching = true;
    impl_->patch_failed = false;
    impl_->patch_events = events;
    impl_->patch_event_count = event_count;
    impl_->patch_cursor = 0;
    impl_->patch_end = 0;
    impl_->patch_out = out_patches;
    impl_->patch_bytes = out_patch_bytes;
    out_patches->clear();
    out_patch_bytes->clear();
    return true;
}

void KfdRuntime::set_patch_range(size_t begin_idx, size_t end_idx) {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_ || !impl_->patching) return;
        if (begin_idx > end_idx || end_idx > impl_->patch_event_count) {
            impl_->patch_failed = true;
            return;
        }
        impl_->patch_cursor = begin_idx;
        impl_->patch_end = end_idx;
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || !impl_->patching) return;
    if (begin_idx > end_idx || end_idx > impl_->patch_event_count) {
        impl_->patch_failed = true;
        return;
    }
    impl_->patch_cursor = begin_idx;
    impl_->patch_end = end_idx;
}

bool KfdRuntime::finish_patch_range() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        return impl_ && impl_->patching && !impl_->patch_failed && impl_->patch_cursor == impl_->patch_end;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return impl_ && impl_->patching && !impl_->patch_failed && impl_->patch_cursor == impl_->patch_end;
}

void KfdRuntime::end_patch() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (!impl_) return;
        impl_->patching = false;
        impl_->patch_failed = false;
        impl_->patch_events = nullptr;
        impl_->patch_event_count = 0;
        impl_->patch_cursor = 0;
        impl_->patch_end = 0;
        impl_->patch_out = nullptr;
        impl_->patch_bytes = nullptr;
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) return;
    impl_->patching = false;
    impl_->patch_failed = false;
    impl_->patch_events = nullptr;
    impl_->patch_event_count = 0;
    impl_->patch_cursor = 0;
    impl_->patch_end = 0;
    impl_->patch_out = nullptr;
    impl_->patch_bytes = nullptr;
}

bool KfdRuntime::replay_patched(const std::vector<uint32_t>& pm4_words,
                                std::vector<uint8_t>& karg_backup,
                                const std::vector<KfdKargPatch>& patches,
                                const std::vector<uint8_t>& patch_bytes,
                                uint64_t expected_karg_gen,
                                uint64_t& out_karg_gen,
                                const KfdSideCapture* side_cap) {
    std::unique_lock<std::recursive_mutex> lock(mutex_, std::defer_lock);
    if (__builtin_expect(g_tl_batch_rt != this, 0)) {
        lock.lock();
    }
    if (!impl_ || impl_->capturing || impl_->patching) {
        last_error_ = !impl_ ? "KFD runtime is not initialized" : "replay_patched invalid state";
        return false;
    }
    constexpr size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    if (impl_->code_dirty || (side_cap && !side_cap->pm4.empty() && impl_->side_q.code_dirty) ||
        pm4_words.empty() || pm4_words.size() > max_ring_words ||
        karg_backup.size() > impl_->karg_size) {
        return false;
    }
    if (side_cap && !side_cap->pm4.empty() && !side_cap->valid()) {
        return false;
    }
    for (const auto& p : patches) {
        if (p.offset > karg_backup.size() || p.size > karg_backup.size() - p.offset ||
            p.data_off > patch_bytes.size() || p.size > patch_bytes.size() - p.data_off) {
            return false;
        }
    }
    if (impl_->put != impl_->fence_put) {
        if (!impl_->wait(impl_->submit())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    if (impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put) {
        impl_->side_wait_tag = "replay_patched";
        if (!impl_->wait_side(impl_->submit_side())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    const bool delta_only = (expected_karg_gen != 0 && impl_->karg_gen == expected_karg_gen && impl_->koff == 0);
    for (const auto& p : patches) {
        if (p.size > 0) {
            std::memcpy(karg_backup.data() + p.offset, patch_bytes.data() + p.data_off, p.size);
        }
    }
    if (delta_only) {
        uint8_t* karg_dst = reinterpret_cast<uint8_t*>(impl_->karg_va);
        for (const auto& p : patches) {
            if (p.size > 0) {
                std::memcpy(karg_dst + p.offset, patch_bytes.data() + p.data_off, p.size);
            }
        }
    } else {
        if (!karg_backup.empty()) {
            std::memcpy(reinterpret_cast<void*>(impl_->karg_va), karg_backup.data(), karg_backup.size());
        }
        impl_->karg_gen = ++impl_->next_karg_gen;
    }
    out_karg_gen = impl_->karg_gen;
    impl_->koff = karg_backup.size();
    impl_->stream_is_open = true;
    impl_->state.valid = false;
    impl_->error.clear();
    if (impl_->host_dirty) {
        impl_->host_dirty = false;
        if (!impl_->gl2_clean) {
            const uint32_t inv_w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                                       0, 0, 0, AM_READ_INV | AM_GL2_INV};
            if (!impl_->emit_raw(inv_w, 8)) {
                impl_->koff = 0;
                impl_->stream_is_open = false;
                impl_->karg_gen = 0;
                last_error_ = impl_->error;
                return false;
            }
        }
    }

    impl_->gl2_clean = false;
    if (!impl_->emit_replay_stream(pm4_words, side_cap) || !impl_->error.empty()) {
        impl_->koff = 0;
        impl_->stream_is_open = false;
        impl_->karg_gen = 0;
        last_error_ = impl_->error;
        return false;
    }
    return true;
}

bool KfdRuntime::replay(const std::vector<uint32_t>& pm4_words,
                        const std::vector<uint8_t>& karg_backup,
                        uint64_t expected_karg_gen,
                        uint64_t& out_karg_gen,
                        const KfdSideCapture* side_cap) {
    std::unique_lock<std::recursive_mutex> lock(mutex_, std::defer_lock);
    if (__builtin_expect(g_tl_batch_rt != this, 0)) {
        lock.lock();
    }
    if (!impl_ || impl_->capturing || impl_->patching) {
        last_error_ = !impl_ ? "KFD runtime is not initialized" : "replay invalid state";
        return false;
    }
    constexpr size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    if (impl_->code_dirty || (side_cap && !side_cap->pm4.empty() && impl_->side_q.code_dirty) ||
        pm4_words.empty() || pm4_words.size() > max_ring_words ||
        karg_backup.size() > impl_->karg_size) {
        return false;
    }
    if (side_cap && !side_cap->pm4.empty() && !side_cap->valid()) {
        return false;
    }
    if (impl_->put != impl_->fence_put) {
        if (!impl_->wait(impl_->submit())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    if (impl_->side_q.queue_id >= 0 && impl_->side_q.put != impl_->side_q.fence_put) {
        impl_->side_wait_tag = "replay";
        if (!impl_->wait_side(impl_->submit_side())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    if (expected_karg_gen == 0 || impl_->karg_gen != expected_karg_gen || impl_->koff != 0) {
        if (!karg_backup.empty()) {
            std::memcpy(reinterpret_cast<void*>(impl_->karg_va), karg_backup.data(), karg_backup.size());
        }
        impl_->karg_gen = ++impl_->next_karg_gen;
    }
    out_karg_gen = impl_->karg_gen;
    impl_->koff = karg_backup.size();
    impl_->stream_is_open = true;
    impl_->state.valid = false;
    impl_->error.clear();
    if (impl_->host_dirty) {
        impl_->host_dirty = false;
        if (!impl_->gl2_clean) {
            const uint32_t inv_w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                                       0, 0, 0, AM_READ_INV | AM_GL2_INV};
            if (!impl_->emit_raw(inv_w, 8)) {
                impl_->koff = 0;
                impl_->stream_is_open = false;
                impl_->karg_gen = 0;
                last_error_ = impl_->error;
                return false;
            }
        }
    }

    // Single-shot packet-boundary-safe WC memcpy of entire cached PM4 stream (fits in 1 MiB ring).
    impl_->gl2_clean = false;
    if (!impl_->emit_replay_stream(pm4_words, side_cap) || !impl_->error.empty()) {
        impl_->koff = 0;
        impl_->stream_is_open = false;
        impl_->karg_gen = 0;
        last_error_ = impl_->error;
        return false;
    }
    return true;
}
