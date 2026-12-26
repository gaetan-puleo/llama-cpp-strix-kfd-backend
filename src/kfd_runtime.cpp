#include "kfd_runtime.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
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
constexpr uint32_t PKT3_DISPATCH_DIRECT = 0x15;
constexpr uint32_t PKT3_RELEASE_MEM = 0x49;
constexpr uint32_t PKT3_ACQUIRE_MEM = 0x58;
constexpr uint32_t PKT3_SET_SH_REG = 0x76;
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
        if (queue_id >= 0 && put != fence_put) {
            if (capturing) capture_overflow = true;
            wait(submit());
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
            code_dirty = false;
            const uint32_t w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                                   0, 0, 0, AM_CODE_INV};
            emit_raw(w, 8);
            return;
        }
        stream_is_open = true;
        const uint32_t gcr = AM_READ_INV | ((host_dirty && !gl2_clean) ? AM_GL2_INV : 0u) | (code_dirty ? AM_CODE_INV : 0u);
        code_dirty = false;
        host_dirty = false;
        const uint32_t w[8] = {pkt3(PKT3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffff,
                               0, 0, 0, gcr};
        emit_raw(w, 8);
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
        if (put == fence_put) {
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
        if (!error.empty()) {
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
        if (header.e_machine != EM_AMDGPU || header.e_type != ET_DYN ||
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
                if (ph.p_offset + ph.p_filesz > data.size()) {
                    return fail_hsaco("invalid HSACO segment");
                }
                std::memcpy(code + ph.p_vaddr, data.data() + ph.p_offset, ph.p_filesz);
            }
        }

        const Elf64_Shdr* symbol_section = nullptr;
        for (const auto& section : shdrs) {
            if (section.sh_type == SHT_RELA) {
                if (section.sh_entsize == 0 || section.sh_offset + section.sh_size > data.size()) {
                    return fail_hsaco("invalid HSACO relocation section");
                }
                for (size_t offset = section.sh_offset;
                     offset < section.sh_offset + section.sh_size;
                     offset += section.sh_entsize) {
                    Elf64_Rela rela{};
                    std::memcpy(&rela, data.data() + offset, sizeof(rela));
                    if (ELF64_R_TYPE(rela.r_info) != 13) { // R_AMDGPU_RELATIVE64
                        return fail_hsaco("unsupported HSACO relocation");
                    }
                    if (rela.r_offset > span || span - rela.r_offset < sizeof(uint64_t)) {
                        return fail_hsaco("HSACO relocation offset out of bounds");
                    }
                    store_value(code + rela.r_offset,
                                static_cast<uint64_t>(base + rela.r_addend));
                }
            } else if ((section.sh_type == SHT_SYMTAB || section.sh_type == SHT_DYNSYM) &&
                       (!symbol_section || section.sh_size > symbol_section->sh_size)) {
                // upstream clang leaves some kernels out of .dynsym: keep the larger table
                symbol_section = &section;
            }
        }
        if (!symbol_section || symbol_section->sh_entsize < sizeof(Elf64_Sym) ||
            symbol_section->sh_offset + symbol_section->sh_size > data.size() ||
            symbol_section->sh_link >= shdrs.size()) {
            return fail_hsaco("HSACO has invalid or missing symbol table");
        }

        const size_t symbol_count = symbol_section->sh_size / symbol_section->sh_entsize;
        const Elf64_Shdr& strings = shdrs[symbol_section->sh_link];
        if (strings.sh_offset + strings.sh_size > data.size()) {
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

            const uint64_t pgm = kd_address + entry_offset;
            if (priv || (kcp & KCP_BAD) || !(kcp & KCP_WAVE32) ||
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
            info.rsrc2_eff = rsrc2 | ((lds ? ((lds + 511) / 512) : 0) << 15);
            info.rsrc3 = rsrc3;
            info.lds = lds;
            info.kernarg_size = kernarg_size;
            info.kcp = kcp;
            kernel_names.push_back(kernel_name.substr(0, kernel_name.size() - 3));
            kernel_infos.push_back(info);
        }

        rebuild_flat_table();
        code_dirty = true;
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
        open_stream();

        const size_t allocation_size = rup(rup(kernel_args_size, 64) + (dispatch_ptr ? 64 : 0), 128);
        if (__builtin_expect(koff + allocation_size > karg_size, 0)) {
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

        static const bool simd_dest_cntl = []() {
            const char* e = std::getenv("GGML_KFD_NO_SIMD_DEST_CNTL");
            return !(e && e[0] && std::strcmp(e, "0") != 0);
        }();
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
        if (queue_id >= 0 && kfd >= 0) {
            const uint64_t current = submit();
            wait(current);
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

bool KfdRuntime::load_hsaco(const std::string& path) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->load_hsaco(path);
    if (!result) {
        last_error_ = impl_->error;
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
        static const bool sync_each = (std::getenv("GGML_KFD_SYNC_EACH") != nullptr);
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
        static const bool sync_each = (std::getenv("GGML_KFD_SYNC_EACH") != nullptr);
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
        const bool result = impl_->wait(impl_->submit());
        if (__builtin_expect(!result, 0)) last_error_ = impl_->error;
        return result;
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_) {
        last_error_ = "KFD runtime is not initialized";
        return false;
    }
    const bool result = impl_->wait(impl_->submit());
    if (!result) {
        last_error_ = impl_->error;
    }
    return result;
}

bool KfdRuntime::mark_host_written() {
    if (__builtin_expect(g_tl_batch_rt == this, 1)) {
        if (__builtin_expect(!impl_, 0)) {
            last_error_ = "KFD runtime is not initialized";
            return false;
        }
        if (__builtin_expect(impl_->put != impl_->fence_put, 0)) {
            if (impl_->capturing) impl_->capture_overflow = true;
            if (!impl_->wait(impl_->submit())) {
                last_error_ = impl_->error;
                return false;
            }
        }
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
        if (impl_->capturing) impl_->capture_overflow = true;
        if (!impl_->wait(impl_->submit())) {
            last_error_ = impl_->error;
            return false;
        }
    }
    // Force open_stream() to emit ACQUIRE_MEM/AM_READ_INV before the next launch.
    impl_->stream_is_open = false;
    impl_->host_dirty = true;
    return true;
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
    impl_->karg_gen = 0;
    return true;
}

bool KfdRuntime::end_capture(std::vector<uint32_t>& out_pm4,
                             std::vector<uint8_t>& out_karg,
                             uint64_t& out_karg_gen,
                             std::vector<KfdCaptureEvent>* out_events) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!impl_ || !impl_->capturing) return false;
    impl_->capturing = false;
    const size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    if (impl_->capture_overflow || impl_->capture_words.empty() ||
        impl_->capture_words.size() > max_ring_words || impl_->koff > impl_->karg_size) {
        impl_->capture_words.clear();
        impl_->capture_events.clear();
        impl_->karg_gen = 0;
        return false;
    }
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
                                uint64_t& out_karg_gen) {
    std::unique_lock<std::recursive_mutex> lock(mutex_, std::defer_lock);
    if (__builtin_expect(g_tl_batch_rt != this, 0)) {
        lock.lock();
    }
    if (!impl_ || impl_->capturing || impl_->patching) {
        last_error_ = !impl_ ? "KFD runtime is not initialized" : "replay_patched invalid state";
        return false;
    }
    constexpr size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    if (impl_->code_dirty || pm4_words.empty() || pm4_words.size() > max_ring_words ||
        karg_backup.size() > impl_->karg_size) {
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
    impl_->emit_raw(pm4_words.data(), pm4_words.size());
    if (!impl_->error.empty()) {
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
                        uint64_t& out_karg_gen) {
    std::unique_lock<std::recursive_mutex> lock(mutex_, std::defer_lock);
    if (__builtin_expect(g_tl_batch_rt != this, 0)) {
        lock.lock();
    }
    if (!impl_ || impl_->capturing || impl_->patching) {
        last_error_ = !impl_ ? "KFD runtime is not initialized" : "replay invalid state";
        return false;
    }
    constexpr size_t max_ring_words = (RING_BYTES / sizeof(uint32_t)) - 128u;
    if (impl_->code_dirty || pm4_words.empty() || pm4_words.size() > max_ring_words ||
        karg_backup.size() > impl_->karg_size) {
        return false;
    }
    if (impl_->put != impl_->fence_put) {
        if (!impl_->wait(impl_->submit())) {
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
    impl_->emit_raw(pm4_words.data(), pm4_words.size());
    if (!impl_->error.empty()) {
        impl_->koff = 0;
        impl_->stream_is_open = false;
        impl_->karg_gen = 0;
        last_error_ = impl_->error;
        return false;
    }
    return true;
}
