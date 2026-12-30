#include "kfd_internal.h"
#include "kfd_kernel_abi.h"
#include "kfd_v2_bridge.h"

namespace kfd_backend {

thread_local std::vector<TsRec>* g_ts_recs = nullptr;
thread_local uint64_t g_ts_va = 0;
thread_local uint32_t g_ts_idx = 0;
KfdProfileData& kfd_profile_data() { static KfdProfileData d; return d; }
bool kfd_profile_enabled() { static bool on = std::getenv("GGML_KFD_PROFILE") != nullptr; return on; }

thread_local bool g_nt_graph_large = false;
thread_local bool g_nt_m8_graph_large = false;
thread_local bool g_nt_gdn_large = false;
thread_local bool g_nt_ssm_large = false;
thread_local size_t g_kv_active_bytes = 0;
thread_local bool g_kv_all_fit = true;
thread_local std::vector<const void*> g_mall_pinned_ptrs;

bool path_exists(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

bool find_kernels_hsaco(std::string& out_path) {
    const char* env_path = std::getenv("GGML_KFD_HSACO");
    if (env_path && env_path[0] && path_exists(env_path)) {
        out_path = env_path;
        return true;
    }
    std::vector<std::string> candidates;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&ggml_backend_init), &info) != 0 &&
        info.dli_fname && info.dli_fname[0]) {
        const std::string so_path(info.dli_fname);
        const std::string dir = dirname_of(so_path);
        candidates.push_back(dir + "/kfd_kernels.hsaco");
        candidates.push_back(dir + "/kernels/kfd_kernels.hsaco");
        candidates.push_back(dir + "/../kernels/kfd_kernels.hsaco");
    }
#ifdef KFD_HSACO_PATH
    candidates.push_back(KFD_HSACO_PATH);
#endif
    candidates.push_back("kfd_kernels.hsaco");
    candidates.push_back("kernels/kfd_kernels.hsaco");
    for (const std::string& candidate : candidates) {
        if (path_exists(candidate)) {
            out_path = candidate;
            return true;
        }
    }
    return false;
}

bool KfdRegistry::ensure_ready() {
    std::lock_guard<std::mutex> lock(mutex);
    if (ready_attempted) return ready;
    ready_attempted = true;
    if (!runtime.initialize()) {
        error = "cannot initialize KFD runtime: " + runtime.last_error();
        return false;
    }
    std::string hsaco_path;
    if (!find_kernels_hsaco(hsaco_path)) {
        error = "cannot locate kfd_kernels.hsaco (set GGML_KFD_HSACO or build the project)";
        runtime.close();
        return false;
    }
    if (!runtime.load_hsaco(hsaco_path)) {
        error = "cannot load HSACO " + hsaco_path + ": " + runtime.last_error();
        runtime.close();
        return false;
    }
    ready = true;
    return true;
}

KfdRegistry* registry_from_dev(ggml_backend_dev_t dev) {
    return static_cast<KfdRegistry*>(dev->context);
}
KfdRegistry* registry_from_buft(ggml_backend_buffer_type_t buft) {
    return static_cast<KfdRegistry*>(buft->context);
}
KfdBuffer* buffer_from(ggml_backend_buffer_t buffer) {
    return static_cast<KfdBuffer*>(buffer->context);
}

bool buffer_range_valid(KfdBuffer* ctx, const ggml_tensor* tensor, size_t offset, size_t size) {
    if (size == 0) return true;
    if (!ctx || !ctx->allocation.va || !tensor || !tensor->data) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->registry->runtime.address(ctx->allocation));
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(tensor->data);
    if (ptr < base || ptr - base > ctx->size) return false;
    const size_t tensor_offset = static_cast<size_t>(ptr - base);
    return offset <= ctx->size - tensor_offset && size <= ctx->size - tensor_offset - offset;
}

void buffer_free(ggml_backend_buffer_t buffer) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx) return;
    if (ctx->allocation.va) {
        ctx->registry->runtime.finish();
        const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->registry->runtime.address(ctx->allocation));
        ctx->registry->invalidate_zip_range(base, base + ctx->size);
        ctx->registry->drop_soa_range(base, base + ctx->size);
        ctx->registry->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        ctx->registry->runtime.release(ctx->allocation);
    }
    delete ctx;
}
void* buffer_get_base(ggml_backend_buffer_t buffer) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !ctx->allocation.va) return nullptr;
    return ctx->registry->runtime.address(ctx->allocation);
}
void buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, uint8_t value, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid memset range\n");
        return;
    }
    if (size != 0) {
        if (!ctx->registry->runtime.finish()) {
            std::fprintf(stderr, "ggml-kfd: memset finish failed\n");
            return;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        if (offset == 0 && size == ggml_nbytes(tensor)) ctx->registry->drop_soa_range(lo, lo + size);
        else ctx->registry->restore_aos_range(lo, lo + size, false, false);
        std::memset(static_cast<uint8_t*>(tensor->data) + offset, value, size);
        if (!ctx->registry->runtime.mark_host_written()) {
            std::fprintf(stderr, "ggml-kfd: memset mark_host_written failed\n");
            return;
        }
    }
}
void buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid set_tensor range\n");
        return;
    }
    if (size != 0) {
        if (!ctx->registry->runtime.finish()) {
            std::fprintf(stderr, "ggml-kfd: set_tensor finish failed\n");
            return;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        if (offset == 0 && size == ggml_nbytes(tensor)) ctx->registry->drop_soa_range(lo, lo + size);
        else ctx->registry->restore_aos_range(lo, lo + size, false, false);
        nt_memcpy_to_gtt(static_cast<uint8_t*>(tensor->data) + offset, data, size);
        if (!ctx->registry->runtime.mark_host_written()) {
            std::fprintf(stderr, "ggml-kfd: set_tensor mark_host_written failed\n");
            return;
        }
    }
}
void buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid get_tensor range\n");
        return;
    }
    if (size != 0) {
        if (!ctx->registry->runtime.finish()) {
            std::fprintf(stderr, "ggml-kfd: get_tensor finish failed\n");
            return;
        }
        if (!ctx->registry->try_get_soa_tensor(tensor, data, offset, size)) {
            std::memcpy(data, static_cast<const uint8_t*>(tensor->data) + offset, size);
        }
    }
}
bool buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* src, ggml_tensor* dst) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !src || !dst || !src->data || !dst->data) return false;
    if (!src->buffer || (!ggml_backend_buffer_is_host(src->buffer) && src->buffer->buft != buffer->buft)) return false;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes != ggml_nbytes(dst)) return false;
    if (nbytes != 0 && !buffer_range_valid(ctx, dst, 0, nbytes)) return false;
    if (nbytes != 0) {
        if (src->data == dst->data) return true;
        if (!ctx->registry->runtime.finish()) return false;
        const uintptr_t src_lo = reinterpret_cast<uintptr_t>(src->data);
        const uintptr_t src_hi = src_lo + nbytes;
        const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst->data);
        const uintptr_t dst_hi = dst_lo + nbytes;
        const bool overlaps = (src_lo < dst_hi && dst_lo < src_hi);
        if (overlaps) {
            ctx->registry->restore_aos_range(src_lo, src_hi, false, false);
        }
        ctx->registry->invalidate_zip_range(dst_lo, dst_hi);
        ctx->registry->drop_soa_range(dst_lo, dst_hi);
        if (overlaps) {
            std::memmove(dst->data, src->data, nbytes);
        } else if (!ctx->registry->try_get_soa_tensor(src, dst->data, 0, nbytes)) {
            std::memcpy(dst->data, src->data, nbytes);
        }
        if (!ctx->registry->runtime.mark_host_written()) return false;
    }
    return true;
}
void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!ctx || !ctx->allocation.va) return;
    void* base = ctx->registry->runtime.address(ctx->allocation);
    if (ctx->size != 0) {
        if (!ctx->registry->runtime.finish()) {
            std::fprintf(stderr, "ggml-kfd: buffer_clear finish failed\n");
            return;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        ctx->registry->invalidate_zip_range(lo, lo + ctx->size);
        ctx->registry->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
        kfd_v2::bridge_clear_shadows(&ctx->registry->runtime, &ctx->registry->zip_epoch);
        ctx->registry->drop_soa_range(lo, lo + ctx->size);
        std::memset(base, value, ctx->size);
        if (!ctx->registry->runtime.mark_host_written()) {
            std::fprintf(stderr, "ggml-kfd: buffer_clear mark_host_written failed\n");
            return;
        }
    }
}

const char* buft_get_name(ggml_backend_buffer_type_t) { return "KFD"; }
ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    KfdRegistry* registry = registry_from_buft(buft);
    if (!registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", registry->error.c_str());
        return nullptr;
    }
    KfdBuffer* ctx = new (std::nothrow) KfdBuffer;
    if (!ctx) return nullptr;
    ctx->registry_ref = registry->shared_from_this();
    ctx->registry = registry;
    ctx->size = size;
    if (size != 0) {
        if (size > std::numeric_limits<size_t>::max() - KFD_BUFFER_ALIGNMENT) {
            std::fprintf(stderr, "ggml-kfd: allocation size overflow (%zu bytes)\n", size);
            delete ctx;
            return nullptr;
        }
        const size_t alloc_size = ((size + KFD_BUFFER_ALIGNMENT - 1) / KFD_BUFFER_ALIGNMENT) * KFD_BUFFER_ALIGNMENT;
        ctx->allocation = registry->runtime.alloc(alloc_size);
        if (!ctx->allocation.va) {
            std::fprintf(stderr, "ggml-kfd: allocation of %zu bytes failed: %s\n", size, registry->runtime.last_error().c_str());
            delete ctx;
            return nullptr;
        }
    }
    ggml_backend_buffer_i iface{};
    iface.free_buffer = buffer_free;
    iface.get_base = buffer_get_base;
    iface.memset_tensor = buffer_memset_tensor;
    iface.set_tensor = buffer_set_tensor;
    iface.get_tensor = buffer_get_tensor;
    iface.cpy_tensor = buffer_cpy_tensor;
    iface.clear = buffer_clear;
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, iface, ctx, size);
    if (!buffer) {
        if (ctx->allocation.va) registry->runtime.release(ctx->allocation);
        delete ctx;
    }
    return buffer;
}
size_t buft_get_alignment(ggml_backend_buffer_type_t) { return KFD_BUFFER_ALIGNMENT; }
size_t buft_get_max_size(ggml_backend_buffer_type_t) { return std::numeric_limits<size_t>::max(); }
bool buft_is_host(ggml_backend_buffer_type_t) {
    // Unified GTT memory is mapped into the host address space with standard
    // ggml layout. llama.cpp writes graph inputs/masks and loads weights
    // directly through this mapping; all graph compute is dispatched on KFD.
    return true;
}
const char* dev_get_name(ggml_backend_dev_t) { return "KFD0"; }
const char* dev_get_description(ggml_backend_dev_t) { return "Direct /dev/kfd backend (gfx1151/GTT)"; }
void dev_get_memory(ggml_backend_dev_t, size_t* free_mem, size_t* total_mem) {
    size_t free_bytes = 0, total_bytes = 0;
    KfdRuntime::memory_info(&free_bytes, &total_bytes);
    if (free_mem) *free_mem = free_bytes;
    if (total_mem) *total_mem = total_bytes;
}
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; }
struct KfdEvent {
    KfdRegistry* registry = nullptr;
};

ggml_backend_event_t dev_event_new(ggml_backend_dev_t dev) {
    if (!dev) return nullptr;
    auto* ev = new ggml_backend_event{};
    ev->device = dev;
    ev->context = new KfdEvent{registry_from_dev(dev)};
    return ev;
}
void dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    if (!event) return;
    delete static_cast<KfdEvent*>(event->context);
    delete event;
}
void dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    KfdRegistry* reg = event && event->context ? static_cast<KfdEvent*>(event->context)->registry
                                               : registry_from_dev(dev);
    if (!reg) return;
    if (!reg->runtime.finish()) {
        std::fprintf(stderr, "ggml-kfd: event_synchronize failed: %s\n", reg->runtime.last_error().c_str());
    }
}

void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    if (!props) return;
    *props = {};
    props->name = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
    props->caps.events = true;
}

// ---------------------------------------------------------------------------
// Helpers for op support / dispatch
// ---------------------------------------------------------------------------

bool launch_args_impl(KfdRuntime& runtime, const char* name, bool is_static,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      const ArgBuf& args) {
    const bool kfd_ts = (kfd_config().ts_target >= 0);
    if (__builtin_expect(kfd_ts, 0)) {
        if (g_ts_recs && g_ts_va && g_ts_idx < 8190u) {
            runtime.record_timestamp(g_ts_va + static_cast<uint64_t>(g_ts_idx) * 8u);
            bool ok = is_static
                ? runtime.launch_static(name, gx, gy, gz, bx, by, bz, args.data, args.size)
                : runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
            runtime.record_timestamp(g_ts_va + static_cast<uint64_t>(g_ts_idx + 1u) * 8u);
            g_ts_recs->push_back({name, gx, bx});
            g_ts_idx += 2u;
            return ok;
        }
    }
    if (__builtin_expect(!kfd_profile_enabled(), 1)) {
        return is_static
            ? runtime.launch_static(name, gx, gy, gz, bx, by, bz, args.data, args.size)
            : runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = runtime.launch(name, gx, gy, gz, bx, by, bz, args.data, args.size);
    if (ok) ok = runtime.finish();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto& prof = kfd_profile_data();
    std::string key(name);
    if (std::getenv("GGML_KFD_PROFILE_DETAIL")) {
        if (std::strncmp(name, "k_mm_", 5) == 0 ||
            std::strncmp(name, "k_mv_", 5) == 0 ||
            std::strncmp(name, "k_wmma_", 7) == 0 ||
            std::strncmp(name, "k_moe_wmma_", 11) == 0 ||
            std::strncmp(name, "k_hc_post_", 10) == 0 ||
            std::strncmp(name, "k_dsv4_hc_op", 12) == 0 ||
            std::strncmp(name, "k_decode_fused_op", 17) == 0) {
            key += " gx=" + std::to_string(gx) + " gy=" + std::to_string(gy) + " bx=" + std::to_string(bx);
        }
    }
    std::lock_guard<std::mutex> lock(prof.mu);
    prof.total_ms[key] += ms;
    prof.counts[key] += 1;
    return ok;
}

bool launch_copy(KfdRuntime& runtime, const void* src, void* dst, uint32_t n, const char* /*unused*/) {
    if (n == 0) return true;
    const bool vec4 = (n & 3u) == 0u &&
                      (reinterpret_cast<uintptr_t>(src) & 15u) == 0u &&
                      (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
    if (vec4) {
        ArgBuf args;
        args.ptr(src); args.ptr(dst);
        args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
        args.u64(0u); args.u64(0u); args.u64(0u);
        args.u64(0u); args.u64(0u); args.u64(0u);
        return launch_args(runtime, "k_copy_contig0_u32_v4", grid_for(n >> 2, 256), 1, 1, 256, 1, 1, args);
    }
    ArgBuf args;
    args.ptr(src); args.ptr(dst);
    args.u32(4u); args.u32(0u);
    args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
    args.u32(n); args.u32(1u); args.u32(1u); args.u32(1u);
    args.u64(4u); args.u64(0u); args.u64(0u); args.u64(0u);
    args.u64(4u); args.u64(0u); args.u64(0u); args.u64(0u);
    args.u32(2u);
    return launch_args(runtime, "k_copy_generic", grid_for(n, 256), 1, 1, 256, 1, 1, args);
}

bool launch_fill_f32(KfdRuntime& runtime, void* dst, float value, uint32_t n) {
    if (n == 0) return true;
    if ((n & 3u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0 && n >= 4096u) {
        const uint32_t n4 = n >> 2;
        ArgBuf args;
        args.ptr(dst); args.f32(value); args.u32(n4); args.u32(2u);
        return launch_args(runtime, "k_fill_f32", grid_for(n4, 1024u), 1, 1, 256, 1, 1, args);
    }
    ArgBuf args;
    args.ptr(dst); args.f32(value); args.u32(n);
    if ((n & 3u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        args.u32(1u);
        return launch_args(runtime, "k_fill_f32", grid_for(n / 4u, 256), 1, 1, 256, 1, 1, args);
    }
    args.u32(0u);
    return launch_args(runtime, "k_fill_f32", grid_for(n, 256), 1, 1, 256, 1, 1, args);
}

static inline bool mul_fits_u32(int64_t a, int64_t b, int64_t c = 1, int64_t d = 1) {
    if (a < 0 || b < 0 || c < 0 || d < 0) return false;
    uint64_t p = static_cast<uint64_t>(a);
    if (p > 0xffffffffULL) return false;
    const int64_t rest[3] = {b, c, d};
    for (int64_t v : rest) {
        if (static_cast<uint64_t>(v) > 0xffffffffULL) return false;
        p *= static_cast<uint64_t>(v);
        if (p > 0xffffffffULL) return false;
    }
    return true;
}

static inline bool tensors_may_overlap(const ggml_tensor* a, const ggml_tensor* b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    const size_t an = ggml_nbytes(a);
    const size_t bn = ggml_nbytes(b);
    if (an == 0u || bn == 0u) return a0 == b0;
    if (a0 > UINTPTR_MAX - an || b0 > UINTPTR_MAX - bn) return true;
    return a0 < b0 + bn && b0 < a0 + an;
}

bool supports_op(const ggml_tensor* op) {
    if (!op) return false;
    const ggml_tensor* src0 = op->src[0];
    const ggml_tensor* src1 = op->src[1];
    const ggml_tensor* src2 = op->src[2];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT: {
            if (!src0) return false;
            if (ggml_nelements(src0) != ggml_nelements(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(op)) return false;
            if (src0->data != nullptr && src0->data == op->data) {
                if (src0->nb[0] != op->nb[0] || src0->nb[1] != op->nb[1] ||
                    src0->nb[2] != op->nb[2] || src0->nb[3] != op->nb[3]) return false;
            }
            const bool s_q = ggml_is_quantized(src0->type);
            const bool d_q = ggml_is_quantized(op->type);
            if (!s_q && !d_q) {
                return copy_convert_ok(src0->type, op->type);
            }
            if (s_q && d_q) {
                if (src0->type != op->type || !quant_dequant_ok(src0->type)) return false;
                const int64_t blk = ggml_blck_size(src0->type);
                if (src0->nb[0] != ggml_type_size(src0->type) ||
                    op->nb[0] != ggml_type_size(op->type)) return false;
                if (src0->ne[0] % blk != 0 || op->ne[0] % blk != 0) return false;
                if (static_cast<uint64_t>(ggml_nelements(src0) / blk) > 0xffffffffULL) return false;
                return true;
            }
            if (s_q && !d_q) {
                if (op->type != GGML_TYPE_F32 || !quant_dequant_ok(src0->type)) return false;
                const int64_t blk = ggml_blck_size(src0->type);
                if (src0->nb[0] != ggml_type_size(src0->type)) return false;
                if (src0->ne[0] % blk != 0) return false;
                if (static_cast<uint64_t>(ggml_nelements(src0) / blk) > 0xffffffffULL) return false;
                return true;
            }
            if (!s_q && d_q) {
                if (!quant_from_float_ok(op->type)) return false;
                if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                      src0->type == GGML_TYPE_BF16)) return false;
                if (!ggml_are_same_shape(src0, op)) return false;
                if (!ggml_is_contiguous(op)) return false;
                if (src0->nb[0] != ggml_type_size(src0->type)) return false;
                const int64_t blk = ggml_blck_size(op->type);
                if (op->ne[0] % blk != 0) return false;
                if (static_cast<uint64_t>(ggml_nelements(op) / blk) > 0xffffffffULL) return false;
                return true;
            }
            return false;
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            if (!src0 || !src1) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_can_repeat(src1, src0)) return false;
            if (!is_binary_float(src0->type) || !is_binary_float(src1->type) || !is_binary_float(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_SCALE: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_FILL: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            return dims_fit_u32(op) && static_cast<uint64_t>(ggml_nelements(op)) <= 0xffffffffULL;
        }
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_UNARY: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            const int32_t uop = op_i32(op, 0);
            if (uop < 0 || uop >= GGML_UNARY_OP_COUNT) return false;
            return unary_generic_code(uop) != 0xffffffffu && dims_fit_u32(op);
        }
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS: {
            if (!src0 || !ggml_are_same_shape(src0, op)) return false;
            if (!same_type_float(src0, op)) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(op);
        }
        case GGML_OP_GLU: {
            if (!src0) return false;
            if (!same_type_float(src0, op)) return false;
            if (src1 && (src1->type != src0->type || !ggml_are_same_shape(src0, src1))) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            if (src1 && src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (src1) {
                if (!ggml_are_same_shape(src0, op)) return false;
            } else {
                if (op->ne[0] != src0->ne[0] / 2 || op->ne[1] != src0->ne[1] ||
                    op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            }
            const int32_t gop = op_i32(op, 0);
            if (gop < 0 || gop >= GGML_GLU_OP_COUNT) return false;
            return dims_fit_u32(op) && dims_fit_u32(src0) && mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_ADD_ID: {
            const ggml_tensor* ids = op->src[2];
            if (!src0 || !src1 || !ids) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            if (!ggml_are_same_shape(src0, op) || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
            if (src0->ne[0] != src1->ne[0] || src0->ne[1] != ids->ne[0] ||
                src0->ne[2] != ids->ne[1] || src0->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_MUL_MAT: {
            if (!src0 || !src1) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (!is_float_io(src1->type)) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) return false;
            if (!can_mul_mat(src0, src1)) return false;
            const int32_t hint = op_i32(op, 1);
            if (hint != 0 && hint != GGML_HINT_SRC0_IS_HADAMARD) return false;
            if (hint == GGML_HINT_SRC0_IS_HADAMARD) {
                if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) return false;
                if (op->type == GGML_TYPE_F32) {
                    if (op->ne[0] != src1->ne[0]) return false;
                    if (src1->ne[0] <= 0 || (src1->ne[0] & (src1->ne[0] - 1)) != 0) return false;
                    if (src1->nb[0] != ggml_type_size(src1->type) || op->nb[0] != sizeof(float)) return false;
                }
                if (!mul_fits_u32(src1->ne[1], src1->ne[2], src1->ne[3])) return false;
            }
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(op)) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
                src1->ne[1] <= 0 || src1->ne[2] <= 0 || src1->ne[3] <= 0) return false;
            if (src0->ne[0] % ggml_blck_size(src0->type) != 0) return false;
            if (op->ne[0] != src0->ne[1] || op->ne[1] != src1->ne[1] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            const ggml_tensor* sa = op->src[2];
            const ggml_tensor* sb = op->src[3];
            if (sa) {
                if (sa->type != GGML_TYPE_F32) return false;
                if (!(sa->ne[0] == 1 || sa->ne[0] == src0->ne[1]) || sa->ne[1] != 1 ||
                    sa->ne[2] != 1 || sa->ne[3] != 1) return false;
            }
            if (sb) return false;
            if (type_needs_scale(src0->type) && !sa) return false;
            if (!mul_fits_u32(op->ne[2], op->ne[3]) ||
                !mul_fits_u32((op->ne[0] + 7) / 8, (op->ne[1] + 3) / 4, op->ne[2], op->ne[3])) return false;
            return true;
        }
        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor* ids = op->src[2];
            if (!src0 || !src1 || !ids) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (!is_float_io(src1->type)) return false;
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) return false;
            if (ids->type != GGML_TYPE_I32) return false;
            if (src0->ne[3] != 1 || src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            if (src0->ne[0] != src1->ne[0]) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0) return false;
            if (src1->ne[1] <= 0 || ids->ne[0] % src1->ne[1] != 0) return false;
            if (ids->ne[1] != src1->ne[2]) return false;
            if (op->ne[0] != src0->ne[1] || op->ne[1] != ids->ne[0] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != 1) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (src1->nb[0] != ggml_type_size(src1->type)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(ids) || !dims_fit_u32(op)) return false;
            if (!mul_fits_u32(op->ne[0], ids->ne[0], ids->ne[1])) return false;
            if (tensors_may_overlap(src0, op) || tensors_may_overlap(src1, op) || tensors_may_overlap(ids, op)) return false;
            const ggml_tensor* sa = op->src[3];
            const ggml_tensor* sb = op->src[4];
            if (sa) {
                if (sa->type != GGML_TYPE_F32) return false;
                const bool per_tensor = ggml_is_scalar(sa);
                const bool per_expert = (sa->ne[0] == src0->ne[2] && sa->ne[1] == 1 &&
                                         sa->ne[2] == 1 && sa->ne[3] == 1 &&
                                         sa->nb[0] == sizeof(float));
                const bool per_ch_exp = sa->ne[0] == src0->ne[1] && sa->ne[1] == src0->ne[2] &&
                                        sa->ne[2] == 1 && sa->ne[3] == 1;
                if (!per_tensor && !per_expert && !per_ch_exp) return false;
            }
            if (sb) return false;
            if (type_needs_scale(src0->type) && !sa) return false;
            return true;
        }
        case GGML_OP_GET_ROWS: {
            if (!src0 || !src1) return false;
            if (src1->type != GGML_TYPE_I32) return false;
            if (src0->ne[2] != src1->ne[1] || src0->ne[3] != src1->ne[2] || src1->ne[3] != 1) return false;
            if (src1->ne[0] < 0 || src0->ne[0] <= 0) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[0] ||
                op->ne[2] != src1->ne[1] || op->ne[3] != src1->ne[2]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            if (src0->type == GGML_TYPE_I32) {
                if (op->type != GGML_TYPE_I32) return false;
            } else {
                const char* suffix = type_suffix(src0->type);
                if (!suffix || op->type != GGML_TYPE_F32) return false;
                if (!is_float_io(src0->type) && !ggml_is_quantized(src0->type)) {
                    if (src0->type != GGML_TYPE_F8_E4M3) return false;
                }
                if (ggml_blck_size(src0->type) > 1 && src0->ne[0] % ggml_blck_size(src0->type) != 0) return false;
            }
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(op)) return false;
            if (!mul_fits_u32(src1->ne[0], src1->ne[1], src1->ne[2])) return false;
            {
                const int64_t col_tiles = (src0->ne[0] + 255) / 256;
                if (!mul_fits_u32(src1->ne[0], src1->ne[1], src1->ne[2], col_tiles)) return false;
            }
            return true;
        }
        case GGML_OP_SET_ROWS: {
            const ggml_tensor* c = op->src[1];
            const ggml_tensor* a = op->src[2];
            if (!src0 || !c || !a) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                  src0->type == GGML_TYPE_BF16)) return false;
            const bool aq = ggml_is_quantized(a->type);
            if (!aq && !is_known_raw_type(a->type)) return false;
            if (aq && !quant_from_float_ok(a->type)) return false;
            if (c->type != GGML_TYPE_I32 && c->type != GGML_TYPE_I64) return false;
            if (a->ne[0] != src0->ne[0] || a->ne[2] != src0->ne[2] || a->ne[3] != src0->ne[3]) return false;
            if (src0->ne[1] != c->ne[0]) return false;
            if (c->ne[1] <= 0 || c->ne[2] <= 0 || c->ne[3] != 1) return false;
            if (src0->ne[2] % c->ne[1] != 0 || src0->ne[3] % c->ne[2] != 0) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (a->nb[0] != ggml_type_size(a->type)) return false;
            if (c->nb[0] != ggml_type_size(c->type)) return false;
            if (op->type != a->type) return false;
            if (aq && a->ne[0] % ggml_blck_size(a->type) != 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(a) && dims_fit_u32(c) &&
                   mul_fits_u32(src0->ne[1], src0->ne[2], src0->ne[3]);
        }
        case GGML_OP_SOFT_MAX: {
            const ggml_tensor* mask = op->src[1];
            const ggml_tensor* sinks = op->src[2];
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (mask) {
                if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) return false;
                if (mask->ne[0] != src0->ne[0] || mask->ne[1] < src0->ne[1] ||
                    mask->ne[2] <= 0 || mask->ne[3] <= 0) return false;
                if (mask->nb[0] != ggml_type_size(mask->type)) return false;
            }
            if (sinks) {
                if (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != src0->ne[2] || sinks->nb[0] != sizeof(float)) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            const ggml_tensor* pos = src1;
            const ggml_tensor* freq = op->src[2];
            if (!src0 || !pos || !is_float_io(src0->type)) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op)) return false;
            if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos)) return false;
            if (freq && (freq->type != GGML_TYPE_F32 || !ggml_is_contiguous(freq))) return false;
            const int n_dims = op_i32(op, 1);
            const int mode = op_i32(op, 2);
            const int n_offs = op_i32(op, 15);
            if (n_dims < 0 || (n_dims & 1) || n_dims > src0->ne[0]) return false;
            if (n_offs < 0 || (n_offs & 1) || n_offs + n_dims > src0->ne[0]) return false;
            if (!(mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
                  mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE ||
                  mode == GGML_ROPE_TYPE_VISION)) return false;
            if (mode == GGML_ROPE_TYPE_VISION && (n_dims != src0->ne[0] / 2 || n_offs != 0)) return false;
            if ((mode & 8) != 0) {
                const int64_t sect_dims = static_cast<int64_t>(op_i32(op, 11)) + op_i32(op, 12) +
                                          op_i32(op, 13) + op_i32(op, 14);
                if (sect_dims <= 0 || pos->ne[0] < 4 * src0->ne[2]) return false;
            }
            const int64_t npairs = (mode == GGML_ROPE_TYPE_VISION) ? n_dims : n_dims / 2;
            if (npairs * 2 > 1280) return false;
            if (n_dims > 0 && op_f32(op, 7) != 0.0f && (op_f32(op, 5) <= 0.0f || op_f32(op, 5) == 1.0f)) return false;
            if (freq && freq->ne[0] < npairs) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_FLASH_ATTN_BACK: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = op->src[2];
            const ggml_tensor* dgrad = op->src[3];
            if (!q || !k || !v || !dgrad) return false;
            if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
                v->type != GGML_TYPE_F32 || dgrad->type != GGML_TYPE_F32 ||
                op->type != GGML_TYPE_F32) return false;
            const int64_t D = q->ne[0];
            const int64_t N = q->ne[1];
            const int64_t M = k->ne[1];
            if (D <= 0 || N <= 0 || M < N) return false;
            if (k->ne[0] != D || v->ne[0] != M || v->ne[1] != D ||
                dgrad->ne[0] != D || dgrad->ne[1] != N) return false;
            if (k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || k->ne[2] != v->ne[2]) return false;
            if (dgrad->ne[2] != q->ne[2] || dgrad->ne[3] != q->ne[3]) return false;
            if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3] || q->ne[3] <= 0) return false;
            if (q->nb[0] != 4 || k->nb[0] != 4 || v->nb[0] != 4 ||
                dgrad->nb[0] != 4 || op->nb[0] != 4) return false;
            const uint64_t elem_q = static_cast<uint64_t>(ggml_nelements(q));
            const uint64_t elem_k = static_cast<uint64_t>(ggml_nelements(k));
            const uint64_t elem_v = static_cast<uint64_t>(ggml_nelements(v));
            const uint64_t off_k = GGML_PAD(elem_q * 4u, GGML_MEM_ALIGN);
            const uint64_t off_v = off_k + GGML_PAD(elem_k * 4u, GGML_MEM_ALIGN);
            const uint64_t need = off_v + GGML_PAD(elem_v * 4u, GGML_MEM_ALIGN);
            if (static_cast<uint64_t>(ggml_nelements(op)) * 4u < need) return false;
            if (!dims_fit_u32(q) || !dims_fit_u32(k) || !dims_fit_u32(v) ||
                !dims_fit_u32(dgrad) || !dims_fit_u32(op)) return false;
            if (!mul_fits_u32(op->ne[0], op->ne[1], op->ne[2], op->ne[3])) return false;
            return true;
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* v = op->src[2];
            const ggml_tensor* mask = op->src[3];
            const ggml_tensor* sinks = op->src[4];
            const ggml_tensor* kv_rows = op->src[5];
            const ggml_tensor* bias = op->src[6];
            const ggml_tensor* bias_idxs = op->src[7];
            if (!q || !k || !v) return false;
            if (q->type != GGML_TYPE_F32) return false;
            const int ktid = kv_type_id(k->type);
            const int vtid = kv_type_id(v->type);
            if (ktid < 0 || vtid < 0) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (k->ne[0] != q->ne[0] || v->ne[0] != op->ne[0]) return false;
            if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3]) return false;
            if (k->ne[2] <= 0 || k->ne[3] <= 0) return false;
            if (q->ne[2] % k->ne[2] != 0 || q->ne[3] % k->ne[3] != 0) return false;
            if (op->ne[0] != v->ne[0] || op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1] || op->ne[3] != q->ne[3]) return false;
            if (q->ne[0] <= 0 || op->ne[0] <= 0) return false;
            if (q->ne[0] > 2048 || op->ne[0] > 2048) return false;
            if (q->nb[0] != sizeof(float) || k->nb[0] != ggml_type_size(k->type) ||
                v->nb[0] != ggml_type_size(v->type) || op->nb[0] != sizeof(float)) return false;
            if (ggml_blck_size(k->type) > 1 && k->ne[0] % ggml_blck_size(k->type) != 0) return false;
            if (ggml_blck_size(v->type) > 1 && v->ne[0] % ggml_blck_size(v->type) != 0) return false;
            const int32_t prec = op_i32(op, 3);
            if (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32 && prec != GGML_PREC_BF16) return false;
            if (mask) {
                if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) return false;
                if (mask->nb[0] != ggml_type_size(mask->type)) return false;
                if (mask->ne[1] < q->ne[1] || mask->ne[2] <= 0 || mask->ne[3] <= 0) return false;
                if (kv_rows) {
                    if (mask->ne[0] != kv_rows->ne[0]) return false;
                } else if (mask->ne[0] < k->ne[1]) return false;
            }
            if (kv_rows) {
                if (!mask) return false;
                if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
                    !ggml_is_matrix(kv_rows) || kv_rows->ne[1] != q->ne[3]) return false;
                if (k->ne[3] != 1 || v->ne[3] != 1) return false;
            }
            if (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[2] || sinks->nb[0] != sizeof(float))) return false;
            if (bias || bias_idxs) {
                if (!bias || !bias_idxs || !mask) return false;
                if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) return false;
                if (bias_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_idxs) || !ggml_is_matrix(bias_idxs)) return false;
                if (bias->ne[0] <= 0 || bias->ne[1] != q->ne[2] || bias->ne[3] != 1) return false;
                if (bias->ne[2] != q->ne[1] * q->ne[3]) return false;
                if (bias_idxs->ne[0] != mask->ne[0] || bias_idxs->ne[1] != bias->ne[2]) return false;
            }
            const float max_bias = op_f32(op, 1);
            if (max_bias > 0.0f && !mask) return false;
            if (kv_rows && kv_rows->ne[0] <= 0) return false;
            if (!dims_fit_u32(q) || !dims_fit_u32(k) || !dims_fit_u32(v) ||
                !dims_fit_u32(op) || (kv_rows && !dims_fit_u32(kv_rows))) return false;
            {
                static const bool no_fa_wmma = std::getenv("GGML_KFD_NO_FA_WMMA") != nullptr;
                static const bool no_fa_anykv = std::getenv("GGML_KFD_NO_FA_ANYKV") != nullptr;
                static const bool no_fa_wmma_anykv = std::getenv("GGML_KFD_NO_FA_WMMA_ANYKV") != nullptr;
                const bool anykv_nb_u32 =
                    q->nb[1] <= 0xffffffffULL && q->nb[2] <= 0xffffffffULL && q->nb[3] <= 0xffffffffULL &&
                    k->nb[1] <= 0xffffffffULL && k->nb[2] <= 0xffffffffULL && k->nb[3] <= 0xffffffffULL &&
                    v->nb[1] <= 0xffffffffULL && v->nb[2] <= 0xffffffffULL && v->nb[3] <= 0xffffffffULL &&
                    op->nb[1] <= 0xffffffffULL && op->nb[2] <= 0xffffffffULL && op->nb[3] <= 0xffffffffULL &&
                    (!mask || (mask->nb[1] <= 0xffffffffULL && mask->nb[2] <= 0xffffffffULL && mask->nb[3] <= 0xffffffffULL)) &&
                    (!bias || (bias->nb[1] <= 0xffffffffULL && bias->nb[2] <= 0xffffffffULL)) &&
                    (!bias_idxs || bias_idxs->nb[1] <= 0xffffffffULL) &&
                    (!kv_rows || kv_rows->nb[1] <= 0xffffffffULL);
                const bool anykv_wmma_k = (ktid >= 0 && ktid <= 7) || ktid == 13 || ktid == 17;
                const bool anykv_wmma_v = (vtid >= 0 && vtid <= 7) || vtid == 13 || vtid == 17;
                const bool strict_f32_kv = (k->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F32) &&
                                           (prec == GGML_PREC_F32);
                const int64_t dk_s = q->ne[0], dv_s = op->ne[0];
                const bool is_gt512 = (dk_s > 512 || dv_s > 512);
                const bool is_512 = (dk_s > 256 || dv_s > 256);
                const int64_t rows_group = (q->ne[2] / k->ne[2]) * q->ne[1];
                const bool wmma_anykv_ok = !no_fa_wmma && !no_fa_wmma_anykv && !strict_f32_kv && anykv_nb_u32 &&
                                           anykv_wmma_k && anykv_wmma_v && q->ne[1] >= 8 &&
                                           rows_group >= (is_512 ? 16 : 48);
                const bool dec_anykv_ok = !no_fa_anykv && anykv_nb_u32;
                if (is_gt512) {
                    if (!dec_anykv_ok && !wmma_anykv_ok) return false;
                } else if (!dec_anykv_ok && !wmma_anykv_ok && (dk_s + dv_s + 32 > 1280)) {
                    return false;
                }
            }
            if (!mul_fits_u32(q->ne[1], q->ne[2], q->ne[3])) return false;
            return true;
        }
        case GGML_OP_RMS_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->ne[0] != 1 || op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_ARGMAX: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[2] != 1 || src0->ne[3] != 1 || op->ne[0] != src0->ne[1]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ARGSORT: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[0] <= 0 || src0->ne[0] > (1 << 24)) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            if (tensors_may_overlap(src0, op)) return false;
            if (static_cast<uint64_t>(src0->ne[1]) * static_cast<uint64_t>(src0->ne[2]) * static_cast<uint64_t>(src0->ne[3]) > 0xffffffffULL) return false;
            if ((src0->ne[2] > 1 || src0->ne[3] > 1) && src0->ne[0] > 8192) {
                if (src0->nb[2] != src0->nb[1] * static_cast<size_t>(src0->ne[1]) ||
                    src0->nb[3] != src0->nb[2] * static_cast<size_t>(src0->ne[2]) ||
                    op->nb[2] != op->nb[1] * static_cast<size_t>(op->ne[1]) ||
                    op->nb[3] != op->nb[2] * static_cast<size_t>(op->ne[2])) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TOP_K: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) return false;
            if (src0->ne[0] <= 0 || src0->ne[0] > (1 << 24)) return false;
            if (op->ne[0] <= 0 || op->ne[0] > src0->ne[0]) return false;
            if (op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(int32_t)) return false;
            if (tensors_may_overlap(src0, op)) return false;
            if (static_cast<uint64_t>(src0->ne[1]) * static_cast<uint64_t>(src0->ne[2]) * static_cast<uint64_t>(src0->ne[3]) > 0xffffffffULL) return false;
            const bool uses_w12_3d =
                (src0->ne[0] >= 256 && op->ne[0] < src0->ne[0]) || (src0->ne[0] <= 8192);
            if ((src0->ne[2] > 1 || src0->ne[3] > 1) && !uses_w12_3d) {
                if (src0->nb[2] != src0->nb[1] * static_cast<size_t>(src0->ne[1]) ||
                    src0->nb[3] != src0->nb[2] * static_cast<size_t>(src0->ne[2]) ||
                    op->nb[2] != op->nb[1] * static_cast<size_t>(op->ne[1]) ||
                    op->nb[3] != op->nb[2] * static_cast<size_t>(op->ne[2])) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_CONCAT: {
            if (!src0 || !src1) return false;
            if (src0->type != src1->type || op->type != src0->type) return false;
            const int dim = op_i32(op, 0);
            if (dim < 0 || dim >= GGML_MAX_DIMS) return false;
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                if (d == dim) {
                    if (op->ne[d] != src0->ne[d] + src1->ne[d]) return false;
                } else if (op->ne[d] != src0->ne[d] || src0->ne[d] != src1->ne[d]) {
                    return false;
                }
            }
            if (ggml_is_quantized(src0->type)) {
                if (type_suffix(src0->type) == nullptr) return false;
                const size_t ts = ggml_type_size(src0->type);
                if (src0->nb[0] != ts || src1->nb[0] != ts || op->nb[0] != ts) return false;
                if (dim == 0) {
                    const int64_t bs = ggml_blck_size(src0->type);
                    if (src0->ne[0] % bs != 0 || src1->ne[0] % bs != 0) return false;
                }
            } else {
                if (!is_known_raw_type(src0->type)) return false;
                const size_t es = ggml_type_size(src0->type);
                if (op->nb[0] != es) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_ACC: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1)) return false;
            if (op_i32(op, 0) < 0 || op_i32(op, 1) < 0 || op_i32(op, 2) < 0 || op_i32(op, 3) < 0) return false;
            return true;
        }
        case GGML_OP_SET: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32)) return false;
            if (src1->type != src0->type || op->type != src0->type) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1)) return false;
            if (op_i32(op, 0) < 0 || op_i32(op, 1) < 0 || op_i32(op, 2) < 0 || op_i32(op, 3) < 0) return false;
            return true;
        }
        case GGML_OP_SUM: {
            if (!src0) return false;
            if (!is_float_io(src0->type) || op->type != src0->type) return false;
            if (!ggml_is_scalar(op)) return false;
            return dims_fit_u32(src0);
        }
        case GGML_OP_CUMSUM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (src0->nb[0] != 4 || op->nb[0] != 4) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_COUNT_EQUAL: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_I32 || src1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I64) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_is_scalar(op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1);
        }
        case GGML_OP_REPEAT: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 &&
                src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_I16) return false;
            if (op->type != src0->type || !ggml_can_repeat(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_REPEAT_BACK: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->ne[0] <= 0 || op->ne[1] <= 0 || op->ne[2] <= 0 || op->ne[3] <= 0) return false;
            if (!ggml_can_repeat(op, src0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK: {
            if (!src0 || !src1) return false;
            if (!is_float_io(src0->type) || src0->type != src1->type || op->type != src0->type) return false;
            if (!ggml_are_same_shape(src0, op) || !ggml_are_same_shape(src1, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_RMS_NORM_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_GROUP_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            const int32_t ng = op_i32(op, 0);
            if (ng <= 0 || (src0->ne[2] % ng) != 0) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(ng, op->ne[3]);
        }
        case GGML_OP_L2_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_OUT_PROD: {
            if (!src0 || !src1) return false;
            const char* suffix = type_suffix(src0->type);
            if (!suffix) return false;
            if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0 || src1->ne[0] <= 0) return false;
            if (src0->ne[1] != src1->ne[1]) return false;
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) return false;
            if (src0->type != GGML_TYPE_F32 && (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3])) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[0] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            if (src0->nb[0] != ggml_type_size(src0->type)) return false;
            if (op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_GET_ROWS_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) return false;
            if (src1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || !ggml_is_contiguous(op)) return false;
            if (src0->ne[0] != op->ne[0]) return false;
            if (src0->ne[2] != 1 || src0->ne[3] != 1 || op->ne[2] != 1 || op->ne[3] != 1) return false;
            if (src1->ne[2] != 1 || src1->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op) &&
                   mul_fits_u32(src1->ne[0], src1->ne[1]);
        }
        case GGML_OP_DIAG: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type) return false;
            if (src0->ne[1] != 1 || src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3]) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[0]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SOFT_MAX_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) return false;
            if (op_f32(op, 1) != 0.0f) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_PAD: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            const bool pad_circular = (op_i32(op, 8) != 0);
            for (int d = 0; d < 4; ++d) {
                const int64_t lp = op_i32(op, 2 * d);
                const int64_t rp = op_i32(op, 2 * d + 1);
                if (lp < 0 || rp < 0) return false;
                if (pad_circular && src0->ne[d] <= 0) return false;
                if (op->ne[d] != src0->ne[d] + lp + rp) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_PAD_REFLECT_1D: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t p0 = op_i32(op, 0), p1 = op_i32(op, 1);
            if (p0 < 0 || p1 < 0 || p0 >= src0->ne[0] || p1 >= src0->ne[0]) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (op->ne[0] != src0->ne[0] + p0 + p1 || op->ne[1] != src0->ne[1] ||
                op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ROLL: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op) || src0->nb[0] != 4 || !ggml_is_contiguous(op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ARANGE: {
            if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
            return dims_fit_u32(op) && static_cast<uint64_t>(ggml_nelements(op)) <= 0xffffffffULL;
        }
        case GGML_OP_TIMESTEP_EMBEDDING: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            const int32_t dim = op_i32(op, 0);
            if (dim <= 0 || op->ne[0] != dim || op->ne[1] != src0->ne[0]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TRI: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op) || !ggml_is_contiguous(src0)) return false;
            const int32_t tt = op_i32(op, 0);
            return tt >= 0 && tt < 4 && dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SOLVE_TRI: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous_2(src0) || !ggml_is_contiguous_2(src1) || !ggml_is_contiguous_2(op)) return false;
            if (src0->ne[0] != src0->ne[1] || src1->ne[1] != src0->ne[0]) return false;
            if (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3]) return false;
            if (op->ne[0] != src1->ne[0] || op->ne[1] != src1->ne[1] ||
                op->ne[2] != src1->ne[2] || op->ne[3] != src1->ne[3]) return false;
            if (tensors_may_overlap(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_PART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || src0->ne[3] != 1) return false;
            if (!ggml_is_contiguous(op)) return false;
            if (op_i32(op, 0) <= 0 || op_i32(op, 2) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_UNPART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            if (op_i32(op, 0) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GET_REL_POS: {
            if (!src0 || src0->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F16) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != op->ne[2] || op->ne[3] != 1) return false;
            if (op->ne[1] * 2 - 1 != src0->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_ADD_REL_POS: {
            if (!src0 || !src1 || !src2) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32 || !ggml_are_same_shape(src0, op)) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(src2) || !ggml_is_contiguous(op)) return false;
            if (src1->ne[0] != src2->ne[0] || src1->ne[1] != src2->ne[1] || src1->ne[2] != src2->ne[2]) return false;
            if (src1->ne[3] != src0->ne[2] || src1->ne[0] * src1->ne[0] != src0->ne[0]) return false;
            if (src1->ne[1] * src1->ne[2] != src0->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(src1->ne[1], src1->ne[2], src1->ne[3]);
        }
        case GGML_OP_UPSCALE: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0) return false;
            if (!ggml_is_contiguous(op)) return false;
            const int32_t flags = op_i32(op, 0);
            const int32_t mode = flags & 0xFF;
            if (mode >= 3) return false;
            if (mode == 2 && (flags & 512) != 0) return false; // bicubic antialias not implemented
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SLEEP: {
            return src0 != nullptr;
        }
        case GGML_OP_CONV_TRANSPOSE_1D: {
            if (!src0 || !src1) return false;
            if (op_i32(op, 0) <= 0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_TRANSPOSE_2D: {
            if (!src0 || !src1) return false;
            if (op_i32(op, 0) <= 0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!mul_fits_u32(op->ne[0], op->ne[1]) ||
                !mul_fits_u32(src0->ne[3], src0->ne[1], src0->ne[0]) ||
                !mul_fits_u32(src0->ne[2], src0->ne[1], src0->ne[0])) return false;
            if (op_i32(op, 0) > 1 && src0->ne[0] == op_i32(op, 0) && src0->ne[1] == op_i32(op, 0) &&
                !mul_fits_u32(src0->ne[2], src0->ne[0], src0->ne[0])) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_COL2IM_1D: {
            if (!src0 || op->ne[1] <= 0) return false;
            if (op_i32(op, 0) <= 0 || op_i32(op, 1) <= 0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16)) return false;
            if (op->type != src0->type) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL: {
            if (!src0 || !src1) return false;
            const bool ok_type =
                (op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) ||
                (op->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16)) ||
                (op->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32);
            if (!ok_type) return false;
            const bool is_2d = (op_i32(op, 6) == 1);
            if (src0->ne[0] <= 0 || op_i32(op, 0) <= 0 || op_i32(op, 4) <= 0) return false;
            if (is_2d && (src0->ne[1] <= 0 || op_i32(op, 1) <= 0 || op_i32(op, 5) <= 0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 ||
                (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16)) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_is_contiguous(src0)) return false;
            const bool is_2d = (op_i32(op, 6) == 1);
            if (src1->ne[0] <= 0 || op_i32(op, 0) <= 0 || op_i32(op, 4) <= 0) return false;
            if (is_2d && (src1->ne[1] <= 0 || op_i32(op, 1) <= 0 || op_i32(op, 5) <= 0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_3D: {
            if (!src0 || !src1) return false;
            if (!(op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) || src1->type != GGML_TYPE_F32) return false;
            if (ggml_nelements(op) != 0) {
                const int32_t ic = op_i32(op, 9);
                if (ic <= 0 || src1->ne[3] < ic || (src1->ne[3] % ic) != 0) return false;
                if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 ||
                    op_i32(op, 0) <= 0 || op_i32(op, 1) <= 0 || op_i32(op, 2) <= 0 ||
                    op_i32(op, 6) <= 0 || op_i32(op, 7) <= 0 || op_i32(op, 8) <= 0) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D: {
            if (!src0 || !src1) return false;
            if (!ggml_is_contiguous(src0)) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 ||
                op_i32(op, 0) <= 0 || op_i32(op, 1) <= 0 ||
                op_i32(op, 4) <= 0 || op_i32(op, 5) <= 0) return false;
            if (!mul_fits_u32(src0->ne[0], src0->ne[1], src0->ne[2]) ||
                !mul_fits_u32(op->ne[0], op->ne[1])) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D_DW: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) ||
                src0->ne[0] <= 0 || src0->ne[1] <= 0 ||
                op_i32(op, 0) <= 0 || op_i32(op, 1) <= 0 ||
                op_i32(op, 4) <= 0 || op_i32(op, 5) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_3D: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            const int32_t ic = op_i32(op, 9), oc = op_i32(op, 11);
            if (ic <= 0 || oc <= 0 || op->ne[3] % oc != 0) return false;
            if (op_i32(op, 0) <= 0 || op_i32(op, 1) <= 0 || op_i32(op, 2) <= 0 ||
                op_i32(op, 6) <= 0 || op_i32(op, 7) <= 0 || op_i32(op, 8) <= 0) return false;
            if (!mul_fits_u32(src0->ne[0], src0->ne[1], src0->ne[2], ic) ||
                !mul_fits_u32(op->ne[0], op->ne[1], op->ne[2])) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_1D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            if (op_i32(op, 1) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_POOL_2D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            if (op_i32(op, 1) <= 0 || op_i32(op, 2) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_2D_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) return false;
            if (!(src1->type == GGML_TYPE_F32 || op_i32(op, 0) == GGML_OP_POOL_AVG)) return false;
            if (op_i32(op, 1) <= 0 || op_i32(op, 2) <= 0 ||
                op_i32(op, 3) <= 0 || op_i32(op, 4) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op) &&
                   mul_fits_u32(src1->ne[2], src1->ne[3]);
        }
        case GGML_OP_SSM_CONV: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (op->type != src0->type || src1->type != GGML_TYPE_F32) return false;
            if (src1->ne[0] <= 0 || src0->ne[3] != 1 || src0->ne[0] < src1->ne[0] || src0->ne[1] != src1->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SSM_SCAN: {
            if (!src0 || !src1 || !src2 || !op->src[3] || !op->src[4] || !op->src[5] || !op->src[6]) return false;
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32 || op->src[i]->nb[0] != sizeof(float)) return false;
            }
            if (op->src[6]->type != GGML_TYPE_I32 || op->src[6]->nb[0] != sizeof(int32_t) || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            const int64_t nc = src0->ne[0], nr = src0->ne[1];
            const int64_t nh = src1->ne[1], ng = op->src[4]->ne[1];
            if (nc <= 0 || nr <= 0 || nh <= 0 || ng <= 0 || (nh % ng) != 0) return false;
            if (src1->ne[0] != nr || op->src[4]->ne[0] != nc || op->src[5]->ne[0] != nc || op->src[5]->ne[1] != ng) return false;
            if (src0->nb[1] != static_cast<size_t>(nc) * sizeof(float)) return false;
            if (src1->nb[1] != static_cast<size_t>(nr) * sizeof(float)) return false;
            if (op->src[4]->nb[1] != static_cast<size_t>(nc) * sizeof(float)) return false;
            if (op->src[5]->nb[1] != static_cast<size_t>(nc) * sizeof(float)) return false;
            if (op->src[3]->ne[0] != 1 && op->src[3]->nb[1] != static_cast<size_t>(nc) * sizeof(float)) return false;
            const int32_t K = op_i32(op, 0);
            if (K < 1) return false;
            if (K != 1 && op->src[3]->ne[0] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7: {
            const int req_srcs = (op->op == GGML_OP_GATED_LINEAR_ATTN) ? 5
                               : (op->op == GGML_OP_RWKV_WKV6) ? 6 : 7;
            for (int i = 0; i < req_srcs; ++i) {
                if (!op->src[i] || op->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[i])) return false;
            }
            if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
            const int64_t ns = op->src[req_srcs - 1]->ne[1];
            if (ns <= 0 || (src0->ne[2] % ns) != 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GATED_DELTA_NET: {
            if (!src0 || !src1 || !src2 || !op->src[3] || !op->src[4] || !op->src[5]) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || src2->type != src0->type) return false;
            if (op->src[3]->type != GGML_TYPE_F32 || op->src[4]->type != GGML_TYPE_F32 || op->src[5]->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
            for (int i = 0; i < 5; ++i) {
                if (op->src[i]->nb[0] != ggml_type_size(op->src[i]->type)) return false;
            }
            if (src0->ne[1] <= 0 || src1->ne[1] <= 0) return false;
            if (op->src[5]->nb[0] != sizeof(float) ||
                op->src[5]->nb[1] != static_cast<size_t>(op->src[5]->ne[0]) * sizeof(float) ||
                op->src[5]->nb[2] != static_cast<size_t>(op->src[5]->ne[1]) * op->src[5]->nb[1] ||
                (op->src[5]->nb[3] & 3u) != 0u) return false;
            if (src0->ne[3] <= 0 || src1->ne[3] <= 0 || (src2->ne[3] % src0->ne[3]) != 0 || (src2->ne[3] % src1->ne[3]) != 0) return false;
            const int32_t K = op_i32(op, 0);
            if (K < 1) return false;
            if (op->src[6]) {
                if (!op->src[7] || !op->src[8] || !op->src[9]) return false;
                if (op->src[6]->type != GGML_TYPE_F32 || op->src[7]->type != GGML_TYPE_F32 ||
                    op->src[8]->type != GGML_TYPE_F32 || op->src[9]->type != GGML_TYPE_I32) return false;
                if (K != 1) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src2) && dims_fit_u32(op);
        }
        case GGML_OP_LIGHTNING_INDEXER: {
            if (!src0 || !src1 || !op->src[2] || !op->src[3]) return false;
            const ggml_tensor* q = src0;
            const ggml_tensor* k = src1;
            const ggml_tensor* w = op->src[2];
            const ggml_tensor* m = op->src[3];
            if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16) return false;
            if (!type_suffix(k->type) || op->type != GGML_TYPE_F32) return false;
            if (q->ne[0] != k->ne[0] || m->ne[0] != k->ne[2]) return false;
            if (q->ne[1] != w->ne[0] || k->ne[1] != 1 || m->ne[1] != q->ne[2]) return false;
            if (w->ne[1] != q->ne[2] || w->ne[2] != 1 || m->ne[2] != 1) return false;
            if (q->ne[3] <= 0 || k->ne[3] <= 0 || w->ne[3] <= 0 || m->ne[3] <= 0) return false;
            if (q->ne[3] != k->ne[3] || k->ne[3] != w->ne[3]) return false;
            if (w->ne[3] % m->ne[3] != 0) return false;
            if (q->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || m->nb[0] != 2 || !ggml_is_contiguous(op)) return false;
            if (q->ne[0] + 32 > 1280) return false;
            if (ggml_blck_size(k->type) > 1 && q->ne[0] % ggml_blck_size(k->type) != 0) return false;
            return dims_fit_u32(q) && dims_fit_u32(k) && dims_fit_u32(op) &&
                   mul_fits_u32(k->ne[2], q->ne[2], q->ne[3]);
        }
        case GGML_OP_DSV4_HC_COMB: {
            if (!src0 || !src1 || !src2) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_F32) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] != 24 || src0->ne[2] != 1 || src0->ne[3] != 1) return false;
            if (src2->ne[0] != 24 || src2->ne[1] != 1 || src2->ne[2] != 1 || src2->ne[3] != 1) return false;
            if (src1->ne[0] < 3 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
            if (op->ne[0] != 4 || op->ne[1] != 4 || op->ne[2] != src0->ne[1] || op->ne[3] != 1) return false;
            if (op_i32(op, 1) <= 0) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_DSV4_HC_PRE: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || op->type != src0->type) return false;
            const bool gated = op_i32(op, 1) != 0;
            if (gated) {
                if (src1->ne[0] != src0->ne[0] || src1->ne[1] != src0->ne[1] || src1->ne[2] != src0->ne[2]) return false;
            } else {
                if (src1->ne[0] != src0->ne[1] || src1->ne[1] != src0->ne[2] || src1->ne[2] != 1) return false;
            }
            if (src0->ne[3] != 1 || src1->ne[3] != 1) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[2]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_DSV4_HC_POST: {
            if (!src0 || !src1 || !src2) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (src1->type != src0->type || src2->type != src0->type || op->type != src0->type) return false;
            const ggml_tensor* comb = op->src[3];
            if (comb && comb->type != src0->type) return false;
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[1] || op->ne[2] != src0->ne[1]) return false;
            if (src1->ne[0] != src0->ne[0] || src1->ne[2] != src0->ne[1]) return false;
            if (src2->ne[0] != src1->ne[1] || src2->ne[1] != src0->ne[1]) return false;
            if (comb && (comb->ne[0] != src1->ne[1] || comb->ne[1] != src1->ne[1] || comb->ne[2] != src0->ne[1])) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_TOP_K_MASK: {
            if (!src0 || !src1) return false;
            const ggml_tensor* mask = src0;
            const ggml_tensor* top_k = src1;
            const ggml_tensor* score = op->src[2];
            const ggml_tensor* blocks = op->src[3];
            const ggml_tensor* extra = op->src[4];
            if (!(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32)) return false;
            if (op->type != mask->type || top_k->type != GGML_TYPE_I32) return false;
            if (mask->nb[0] != ggml_type_size(mask->type)) return false;
            for (int d = 1; d < 4; ++d) {
                if (mask->ne[d] <= 0 || top_k->ne[d] % mask->ne[d] != 0) return false;
            }
            if (op->ne[0] != mask->ne[0] || op->ne[1] != top_k->ne[1] ||
                op->ne[2] != top_k->ne[2] || op->ne[3] != top_k->ne[3]) return false;
            if (score) {
                if (score->type != GGML_TYPE_F32 || score->ne[1] != top_k->ne[1] ||
                    score->ne[2] != top_k->ne[2] || score->ne[3] != top_k->ne[3]) return false;
            }
            if (blocks) {
                if (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1) return false;
                if (score && blocks->ne[1] != score->ne[0]) return false;
                if (!mul_fits_u32(top_k->ne[0], blocks->ne[0])) return false;
            }
            if ((score && !dims_fit_u32(score)) || (blocks && !dims_fit_u32(blocks)) || (extra && !dims_fit_u32(extra))) return false;
            if (extra) {
                if (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                    extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3]) return false;
            }
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            if (tensors_may_overlap(top_k, op) || tensors_may_overlap(score, op) ||
                tensors_may_overlap(blocks, op) || tensors_may_overlap(extra, op)) return false;
            if (tensors_may_overlap(mask, op) &&
                (mask->data != op->data || mask->ne[1] != op->ne[1] ||
                 mask->ne[2] != op->ne[2] || mask->ne[3] != op->ne[3] ||
                 mask->nb[1] != op->nb[1] || mask->nb[2] != op->nb[2] || mask->nb[3] != op->nb[3] ||
                 mask->ne[0] > (mask->type == GGML_TYPE_F16 ? 16384 : 8192))) return false;
            return dims_fit_u32(mask) && dims_fit_u32(top_k) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_is_scalar(op)) return false;
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) &&
                   mul_fits_u32(src0->ne[1], src0->ne[2], src0->ne[3]);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
            const ggml_tensor* grad = src0;
            const ggml_tensor* logits = src1;
            const ggml_tensor* labels = op->src[2];
            if (!grad || !logits || !labels) return false;
            if (grad->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 ||
                labels->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_scalar(grad) || !ggml_are_same_shape(logits, labels) ||
                !ggml_are_same_shape(logits, op)) return false;
            if (logits->nb[0] != sizeof(float) || labels->nb[0] != sizeof(float) ||
                op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(logits) && dims_fit_u32(labels) && dims_fit_u32(op) &&
                   mul_fits_u32(op->ne[1], op->ne[2], op->ne[3]);
        }
        case GGML_OP_OPT_STEP_ADAMW: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* m = op->src[2];
            const ggml_tensor* v = op->src[3];
            const ggml_tensor* params = op->src[4];
            if (!src0 || !grad || !m || !v || !params) return false;
            if (src0->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                m->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
                params->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, grad) || !ggml_are_same_shape(src0, m) ||
                !ggml_are_same_shape(src0, v) || ggml_nelements(params) != 7 ||
                !ggml_is_contiguous(params)) return false;
            if (src0->nb[0] != sizeof(float) || grad->nb[0] != sizeof(float) ||
                m->nb[0] != sizeof(float) || v->nb[0] != sizeof(float)) return false;
            for (int d = 1; d < 4; ++d) {
                if (grad->nb[d] != src0->nb[d] || m->nb[d] != src0->nb[d] || v->nb[d] != src0->nb[d]) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_OPT_STEP_SGD: {
            const ggml_tensor* grad = src1;
            const ggml_tensor* params = op->src[2];
            if (!src0 || !grad || !params) return false;
            if (src0->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                params->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, grad) || ggml_nelements(params) != 2 ||
                !ggml_is_contiguous(params)) return false;
            if (src0->nb[0] != sizeof(float) || grad->nb[0] != sizeof(float)) return false;
            for (int d = 1; d < 4; ++d) {
                if (grad->nb[d] != src0->nb[d]) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_CUSTOM: {
            struct CustomParams { void* fun; int32_t n_tasks; void* userdata; };
            CustomParams cp{};
            std::memcpy(&cp, op->op_params, sizeof(cp));
            if (cp.fun != nullptr || cp.userdata == nullptr) return false;
            const char* id = static_cast<const char*>(cp.userdata);
            if (std::strcmp(id, "ggml_internal_saxpy") == 0) {
                if (!src0 || !src1) return false;
                if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
                if (!ggml_are_same_shape(src0, op) || !ggml_are_same_shape(src1, op)) return false;
                if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) return false;
                return dims_fit_u32(op) && static_cast<uint64_t>(ggml_nelements(op)) <= 0xffffffffULL;
            }
            if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                const ggml_tensor* top_k = src0;
                const ggml_tensor* score = src1;
                const ggml_tensor* blocks = src2;
                const ggml_tensor* extra = op->src[3];
                if (!top_k || top_k->type != GGML_TYPE_I32) return false;
                if (!(op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32)) return false;
                if (op->nb[0] != ggml_type_size(op->type)) return false;
                if (op_i32(op, 8) <= 0) return false;
                if (top_k->ne[1] <= 0 || top_k->ne[2] <= 0 || top_k->ne[3] <= 0) return false;
                const int32_t n_group = op_i32(op, 9);
                if (n_group <= 0 || n_group > 32) return false;
                const int64_t n_grp1_i64 = (top_k->ne[1] + n_group - 1) / n_group;
                const int64_t exp_ne1 = (op->type == GGML_TYPE_I32) ? n_grp1_i64 : top_k->ne[1];
                if (op->ne[1] != exp_ne1 || op->ne[2] != top_k->ne[2] || op->ne[3] != top_k->ne[3]) return false;
                if (score && (score->type != GGML_TYPE_F32 || score->ne[1] != top_k->ne[1] ||
                              score->ne[2] != top_k->ne[2] || score->ne[3] != top_k->ne[3])) return false;
                if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1)) return false;
                if (blocks && score && blocks->ne[1] != score->ne[0]) return false;
                if (blocks && !mul_fits_u32(top_k->ne[0], blocks->ne[0])) return false;
                if ((score && !dims_fit_u32(score)) || (blocks && !dims_fit_u32(blocks)) || (extra && !dims_fit_u32(extra))) return false;
                if (tensors_may_overlap(top_k, op) || tensors_may_overlap(score, op) ||
                    tensors_may_overlap(blocks, op) || tensors_may_overlap(extra, op)) return false;
                if (extra && (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                              extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3])) return false;
            if (n_group > 1 && (src0->nb[0] > 0xffffULL || src0->nb[1] > 0xffffffffULL || op->nb[1] > 0xffffffffULL ||
                (src1 && (src1->nb[0] > 0xffffULL || src1->nb[1] > 0xffffffffULL)) ||
                (op->src[2] && (op->src[2]->nb[0] > 0xffffULL || op->src[2]->nb[1] > 0xffffffffULL)) ||
                (op->src[3] && (op->src[3]->nb[0] > 0xffffULL || op->src[3]->nb[1] > 0xffffffffULL)))) return false;
                if (n_group <= 1 && top_k->ne[0] > 2048) return false;
                if (n_group <= 1) {
                    if (!mul_fits_u32(top_k->ne[1], top_k->ne[2], top_k->ne[3])) return false;
                } else {
                    if (!mul_fits_u32(n_grp1_i64, op->ne[2], op->ne[3])) return false;
                }
                return dims_fit_u32(top_k) && dims_fit_u32(op);
            }
            return false;
        }
        default:
            return false;
    }
}

const char* backend_get_name(ggml_backend_t) { return "KFD"; }
void backend_free(ggml_backend_t backend) {
    KfdBackend* ctx = backend_from(backend);
    delete ctx;
}
void backend_synchronize(ggml_backend_t backend) {
    KfdBackend* ctx = backend_from(backend);
    if (!ctx || !ctx->registry) return;
    if (!ctx->registry->runtime.finish()) {
        std::fprintf(stderr, "ggml-kfd: synchronize failed: %s\n", ctx->registry->runtime.last_error().c_str());
    }
}
void backend_event_record(ggml_backend_t backend, ggml_backend_event_t) {
    backend_synchronize(backend);
}
void backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    backend_synchronize(backend);
    if (event && event->device) dev_event_synchronize(event->device, event);
}

// ---------------------------------------------------------------------------
// Op dispatch
// ---------------------------------------------------------------------------

ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    KfdRegistry* registry = registry_from_dev(dev);
    if (!registry->ensure_ready()) {
        std::fprintf(stderr, "ggml-kfd: %s\n", registry->error.c_str());
        return nullptr;
    }
    KfdBackend* ctx = new (std::nothrow) KfdBackend;
    if (!ctx) return nullptr;
    ctx->registry_ref = registry->shared_from_this();
    ctx->registry = registry;
    ctx->backend.device = dev;
    ctx->backend.context = ctx;
    ctx->backend.guid = &ctx->guid;
    static const uint8_t prefix[4] = {'K', 'F', 'D', 0};
    std::memcpy(ctx->guid, prefix, sizeof(prefix));
    const uintptr_t id = reinterpret_cast<uintptr_t>(ctx);
    std::memcpy(ctx->guid + sizeof(prefix), &id, sizeof(id));
    ctx->backend.iface = {};
    ctx->backend.iface.get_name = backend_get_name;
    ctx->backend.iface.free = backend_free;
    ctx->backend.iface.synchronize = backend_synchronize;
    ctx->backend.iface.graph_compute = backend_graph_compute;
    ctx->backend.iface.event_record = backend_event_record;
    ctx->backend.iface.event_wait = backend_event_wait;
    ctx->backend.iface.graph_optimize = kfd_v2::bridge_optimize_graph;
    return &ctx->backend;
}

ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t dev) {
    return &registry_from_dev(dev)->buft;
}
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) { return supports_op(op); }
bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == &registry_from_dev(dev)->buft;
}
bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor*) { return false; }

const char* reg_get_name(ggml_backend_reg_t) { return "kfd"; }
size_t reg_get_device_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (index != 0) return nullptr;
    return &static_cast<KfdRegistry*>(reg->context)->dev;
}
const char* repack_buft_get_name(ggml_backend_buffer_type_t) { return "KFD_REPACK"; }
bool repack_buft_is_host(ggml_backend_buffer_type_t) { return false; }
size_t repack_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* tensor) {
    return kfd_v2::repack_get_alloc_size(tensor);
}

static ggml_backend_buffer_type_t* dev_get_extra_bufts(ggml_backend_dev_t dev) {
    static thread_local ggml_backend_buffer_type repack_buft{};
    static thread_local ggml_backend_buffer_type_t list[2] = {nullptr, nullptr};
    KfdRegistry* registry = registry_from_dev(dev);
    if (!registry) return nullptr;
    repack_buft = registry->buft;
    repack_buft.iface.get_name = repack_buft_get_name;
    repack_buft.iface.is_host = repack_buft_is_host;
    repack_buft.iface.get_alloc_size = repack_buft_get_alloc_size;
    // Enable KFD_REPACK exposure only when explicitly opted in until all 36 legacy kernels consume padded nb1.
    if (std::getenv("GGML_KFD_V2_REPACK") != nullptr) {
        list[0] = &repack_buft;
        list[1] = nullptr;
    } else {
        list[0] = nullptr;
    }
    return list;
}

void* reg_get_proc_address(ggml_backend_reg_t, const char* name) {
    if (name && std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return reinterpret_cast<void*>(dev_get_extra_bufts);
    }
    return nullptr;
}

ggml_backend_reg_t make_registry() {
    static std::once_flag init_once;
    static std::shared_ptr<KfdRegistry> singleton;
    std::call_once(init_once, []() {
        auto ctx = std::make_shared<KfdRegistry>();
        ctx->tuning = KfdTuning::load();
        ctx->reg.api_version = GGML_BACKEND_API_VERSION;
        ctx->reg.context = ctx.get();
        ctx->reg.iface = {};
        ctx->reg.iface.get_name = reg_get_name;
        ctx->reg.iface.get_device_count = reg_get_device_count;
        ctx->reg.iface.get_device = reg_get_device;
        ctx->reg.iface.get_proc_address = reg_get_proc_address;
        ctx->dev.reg = &ctx->reg;
        ctx->dev.context = ctx.get();
        ctx->dev.iface = {};
        ctx->dev.iface.get_name = dev_get_name;
        ctx->dev.iface.get_description = dev_get_description;
        ctx->dev.iface.get_memory = dev_get_memory;
        ctx->dev.iface.get_type = dev_get_type;
        ctx->dev.iface.get_props = dev_get_props;
        ctx->dev.iface.init_backend = dev_init_backend;
        ctx->dev.iface.get_buffer_type = dev_get_buffer_type;
        ctx->dev.iface.supports_op = dev_supports_op;
        ctx->dev.iface.supports_buft = dev_supports_buft;
        ctx->dev.iface.offload_op = dev_offload_op;
        ctx->dev.iface.event_new = dev_event_new;
        ctx->dev.iface.event_free = dev_event_free;
        ctx->dev.iface.event_synchronize = dev_event_synchronize;
        ctx->buft.device = &ctx->dev;
        ctx->buft.context = ctx.get();
        ctx->buft.iface = {};
        ctx->buft.iface.get_name = buft_get_name;
        ctx->buft.iface.alloc_buffer = buft_alloc_buffer;
        ctx->buft.iface.get_alignment = buft_get_alignment;
        ctx->buft.iface.get_max_size = buft_get_max_size;
        ctx->buft.iface.is_host = buft_is_host;
        singleton = std::move(ctx);
    });
    return singleton ? &singleton->reg : nullptr;
}


namespace {
std::atomic<bool>     g_vtrim_on{false};
std::atomic<uint64_t> g_vtrim_gen{0u};
std::mutex            g_vtrim_mu;
std::vector<KfdRegistry*> g_vtrim_regs;
const void*           g_vtrim_w_ptr = nullptr;
std::vector<uint32_t> g_vtrim_ids;
kfd_tree_ctx::KfdTreeState g_tree_state;
std::atomic<uint64_t> g_tree_gen{0u};
std::atomic<KfdRegistry*> g_tree_reg{nullptr};
} // namespace

bool kfd_vocab_trim_enabled() noexcept {
    return g_vtrim_on.load(std::memory_order_acquire);
}

uint64_t kfd_vocab_trim_gen() noexcept {
    return g_vtrim_gen.load(std::memory_order_acquire);
}

void register_vtrim_reg_locked(KfdRegistry* reg) {
    if (std::find(g_vtrim_regs.begin(), g_vtrim_regs.end(), reg) == g_vtrim_regs.end()) {
        g_vtrim_regs.push_back(reg);
    }
}

void bump_vtrim_regs_locked() {
    for (KfdRegistry* reg : g_vtrim_regs) {
        if (reg) reg->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void kfd_vtrim_detach_registry(KfdRegistry* reg) noexcept {
    std::lock_guard<std::mutex> lk(g_vtrim_mu);
    g_vtrim_regs.erase(std::remove(g_vtrim_regs.begin(), g_vtrim_regs.end(), reg), g_vtrim_regs.end());
}

bool kfd_vocab_trim_sync_gpu(KfdRuntime& rt, KfdRegistry* reg, const void* w_ptr,
                             const uint32_t** out_ids, uint32_t* out_n) {
    if (!reg || !out_ids || !out_n || !kfd_vocab_trim_enabled()) return false;
    if (g_vtrim_gen.load(std::memory_order_acquire) == 0u) return false;
    std::lock_guard<std::mutex> lk(g_vtrim_mu);
    const uint64_t cur_gen = g_vtrim_gen.load(std::memory_order_acquire);
    if (cur_gen == 0u || !g_vtrim_on.load(std::memory_order_acquire)) return false;
    register_vtrim_reg_locked(reg);
    if (g_vtrim_ids.empty() || (g_vtrim_w_ptr != nullptr && g_vtrim_w_ptr != w_ptr)) return false;
    const uint32_t n_sub = static_cast<uint32_t>(g_vtrim_ids.size());
    if (reg->vocab_trim_gen != cur_gen || !reg->vocab_trim_buf.va) {
        const size_t bytes = static_cast<size_t>(n_sub) * sizeof(uint32_t);
        const size_t need = (bytes + 4095u) & ~size_t(4095u);
        if (reg->vocab_trim_buf.size < need) {
            KfdAllocation next = rt.alloc(need, false);
            if (!next.va) return false;
            if (reg->vocab_trim_buf.va) reg->retired_scratch.push_back(reg->vocab_trim_buf);
            reg->vocab_trim_buf = next;
        }
        uint8_t* dst = static_cast<uint8_t*>(rt.address(reg->vocab_trim_buf));
        std::memcpy(dst, g_vtrim_ids.data(), bytes);
#if defined(__x86_64__)
        for (size_t off = 0u; off < bytes; off += 64u) _mm_clflush(dst + off);
        _mm_sfence();
#endif
        rt.mark_host_written();
        reg->vocab_trim_w_ptr = g_vtrim_w_ptr;
        reg->vocab_trim_gen = cur_gen;
        reg->vocab_trim_n = n_sub;
        reg->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
    }
    *out_ids = static_cast<const uint32_t*>(rt.address(reg->vocab_trim_buf));
    *out_n = reg->vocab_trim_n;
    return true;
}

bool kfd_vocab_trim_resync_if_dirty(KfdRuntime& rt, KfdRegistry* reg) {
    if (!reg || !kfd_vocab_trim_enabled()) return true;
    const uint64_t cur_gen = g_vtrim_gen.load(std::memory_order_acquire);
    if (cur_gen == 0u) return false;
    if (reg->vocab_trim_buf.va && reg->vocab_trim_gen == cur_gen) return true;
    std::lock_guard<std::mutex> lk(g_vtrim_mu);
    register_vtrim_reg_locked(reg);
    if (g_vtrim_ids.empty() || !reg->vocab_trim_buf.va) return false;
    if (g_vtrim_w_ptr != nullptr && g_vtrim_w_ptr != reg->vocab_trim_w_ptr) return false;
    const uint32_t n_sub = static_cast<uint32_t>(g_vtrim_ids.size());
    if (n_sub != reg->vocab_trim_n) return false;
    const size_t bytes = static_cast<size_t>(n_sub) * sizeof(uint32_t);
    if (reg->vocab_trim_buf.size < bytes) return false;
    uint8_t* dst = static_cast<uint8_t*>(rt.address(reg->vocab_trim_buf));
    std::memcpy(dst, g_vtrim_ids.data(), bytes);
#if defined(__x86_64__)
    for (size_t off = 0u; off < bytes; off += 64u) _mm_clflush(dst + off);
    _mm_sfence();
#endif
    rt.mark_host_written();
    reg->vocab_trim_gen = cur_gen;
    reg->zip_epoch.fetch_add(1u, std::memory_order_acq_rel);
    return true;
}

kfd_tree_ctx::KfdTreeState& kfd_tree_state() noexcept {
    return g_tree_state;
}

uint64_t kfd_tree_gen() noexcept {
    return g_tree_gen.load(std::memory_order_acquire);
}

void kfd_tree_set_registry(KfdRegistry* reg) noexcept {
    if (reg) g_tree_reg.store(reg, std::memory_order_release);
}

const void* kfd_tree_rope_pos_ptr(KfdRegistry* reg, const ggml_tensor* pos, uint32_t B) {
    if (!reg || !pos || !g_tree_state.active || B != g_tree_state.B) return pos ? pos->data : nullptr;
    if (!reg->ensure_tree_meta_synced(g_tree_state, kfd_tree_gen())) return pos->data;
    const uint8_t* base = static_cast<const uint8_t*>(reg->runtime.address(reg->tree_meta_buf));
    if (pos->ne[0] == static_cast<int64_t>(B)) return base + 768u;
    if (pos->ne[0] == static_cast<int64_t>(4u) * B) return base + 1024u;
    return pos->data;
}

bool kfd_tree_apply_mask_patch(KfdRuntime& rt, KfdRegistry* reg, const ggml_tensor* mask,
                               uint32_t n_q, uint32_t n_cols, const void** out_ptr) {
    if (!reg || !mask || !mask->data || !out_ptr || !g_tree_state.active) return false;
    if (n_q != g_tree_state.B || mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    if (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) return false;
    const uint64_t gen = kfd_tree_gen();
    const size_t elem_sz = (mask->type == GGML_TYPE_F16) ? 2u : 4u;
    const size_t row_bytes = static_cast<size_t>(mask->nb[1]);
    if (row_bytes < static_cast<size_t>(n_cols) * elem_sz) return false;
    const size_t total_bytes = row_bytes * static_cast<size_t>(n_q);
    if (reg->tree_last_mask_src == mask->data && reg->tree_mask_gen == gen &&
        reg->tree_last_mask_bytes == total_bytes && reg->tree_mask_scratch.va &&
        reg->tree_last_mask_raw.size() == total_bytes &&
        (total_bytes == 0u || std::memcmp(reg->tree_last_mask_raw.data(), mask->data, total_bytes) == 0)) {
        *out_ptr = rt.address(reg->tree_mask_scratch);
        return true;
    }
    if (reg->tree_kv_recs.empty()) return false;
    const auto& kv0 = reg->tree_kv_recs.back();
    if (kv0.B != n_q || kv0.idxs_i64 == 0u) return false;
    // Wait for GPU to finish prior idxs snapshot copy AND any prior FA reading tree_mask_scratch.
    if (!rt.finish()) return false;
    const size_t snap_off = static_cast<size_t>(kv0.idxs_slot) * (kfd_tree_ctx::kMaxTreeBatch * sizeof(int64_t));
    if (!reg->tree_kv_idxs_buf.va ||
        snap_off + static_cast<size_t>(n_q) * sizeof(int64_t) > reg->tree_kv_idxs_buf.size) return false;
    uint8_t* dst = static_cast<uint8_t*>(reg->ensure_tree_mask_scratch(total_bytes));
    if (!dst) return false;
    std::memcpy(dst, mask->data, total_bytes);
    int64_t slots[kfd_tree_ctx::kMaxTreeBatch] = {};
    const int64_t* ip = reinterpret_cast<const int64_t*>(
        static_cast<const uint8_t*>(rt.address(reg->tree_kv_idxs_buf)) + snap_off);
    for (uint32_t u = 0u; u < n_q; ++u) {
        slots[u] = ip[u];
        if (slots[u] < 0 || static_cast<uint64_t>(slots[u]) >= n_cols) return false;
    }
    const uint16_t neg_inf_f16 = 0xfc00u;
    const uint32_t neg_inf_f32 = 0xff800000u;
    for (uint32_t q_u = 0u; q_u < n_q; ++q_u) {
        uint8_t* row = dst + static_cast<size_t>(q_u) * row_bytes;
        for (uint32_t k_u = 0u; k_u < n_q; ++k_u) {
            if (!g_tree_state.anc_allows(q_u, k_u)) {
                const size_t col = static_cast<size_t>(slots[k_u]);
                if (elem_sz == 2u) std::memcpy(row + col * 2u, &neg_inf_f16, 2u);
                else std::memcpy(row + col * 4u, &neg_inf_f32, 4u);
            }
        }
    }
#if defined(__x86_64__)
    for (size_t off = 0u; off < total_bytes; off += 64u) _mm_clflush(dst + off);
    _mm_sfence();
#endif
    if (!rt.mark_host_written()) return false;
    const uint8_t* raw_src = static_cast<const uint8_t*>(mask->data);
    reg->tree_last_mask_raw.assign(raw_src, raw_src + total_bytes);
    reg->tree_last_mask_src = mask->data;
    reg->tree_last_mask_bytes = total_bytes;
    reg->tree_mask_gen = gen;
    *out_ptr = dst;
    return true;
}

void kfd_tree_record_kv(KfdRegistry* reg, const ggml_tensor* sr, uint32_t B) {
    if (!reg || !sr || sr->op != GGML_OP_SET_ROWS || !sr->src[0] || !sr->src[1] || !sr->src[2]) return;
    if (B == 0u || B > kfd_tree_ctx::kMaxTreeBatch) return;
    const ggml_tensor* idxs = sr->src[1];
    const ggml_tensor* dst  = sr->src[2];
    if (!dst->data || !idxs->data) return;
    if (dst->ne[2] != 1 || dst->ne[3] != 1) return;
    if (static_cast<uint32_t>(idxs->ne[0]) != B || idxs->ne[1] != 1 || idxs->ne[2] != 1) return;
    if (idxs->type != GGML_TYPE_I64 || idxs->nb[0] != sizeof(int64_t)) return;
    if ((reinterpret_cast<uintptr_t>(idxs->data) & 3u) != 0u) return;
    const uint32_t row_bytes = static_cast<uint32_t>(ggml_row_size(dst->type, dst->ne[0]));
    if (row_bytes == 0u || dst->nb[1] < row_bytes) return;
    for (const auto& rec : reg->tree_kv_recs) {
        if (rec.kv_data == dst->data && rec.kv_nb1 == dst->nb[1]) return;
    }
    // Snapshot slot indices on GPU queue 0 in-order before ggml_gallocr can reuse idxs->data.
    const uint32_t slot_idx = static_cast<uint32_t>(reg->tree_kv_recs.size());
    int64_t* snap = reg->ensure_tree_kv_idxs_slot(slot_idx);
    if (!snap) return;
    if (!launch_copy(reg->runtime, idxs->data, snap, B * 2u) || !reg->runtime.barrier()) return;
    reg->tree_kv_recs.push_back({dst->data, dst->nb[1], static_cast<uint64_t>(dst->ne[1]), row_bytes,
                                 idxs->data, slot_idx, 1u, idxs->nb[0], B});
}

bool kfd_tree_dispatch_gdn_verify(KfdRuntime& rt, KfdRegistry* reg,
                                  const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                                  const ggml_tensor* g, const ggml_tensor* beta, const ggml_tensor* state,
                                  void* dst, void* state_out,
                                  uint32_t H, uint32_t B, uint32_t ns,
                                  uint32_t neq1, uint32_t nek1, uint32_t rq3, uint32_t rk3,
                                  float q_eps, float q_sc, float k_eps, float k_sc,
                                  const void* tail_lo, const void* tail_hi) {
    if (!reg || !g_tree_state.active || B != g_tree_state.B) return false;
    if (!reg->ensure_tree_meta_synced(g_tree_state, kfd_tree_gen())) return false;
    const uint32_t pidx = static_cast<uint32_t>(reg->tree_gdn_recs.size());
    auto* slot = reg->ensure_tree_gdn_slot(pidx, B, H, ns, nek1);
    if (!slot) return false;
    const uint8_t* meta = static_cast<const uint8_t*>(rt.address(reg->tree_meta_buf));
    const int32_t* parent_gpu = reinterpret_cast<const int32_t*>(meta + 0u);
    const uint64_t* anc_gpu   = reinterpret_cast<const uint64_t*>(meta + 256u);
    const uint64_t st_stride_f = static_cast<uint64_t>(state->nb[3] / sizeof(float));
    if (!kfd_gdn_tree_wy_verify(rt, q->data, k->data, v->data, g->data, beta->data, state->data,
                                parent_gpu, anc_gpu, dst,
                                rt.address(slot->u), rt.address(slot->kn), rt.address(slot->g),
                                st_stride_f,
                                q->nb[1], q->nb[2], q->nb[3],
                                k->nb[1], k->nb[2], k->nb[3],
                                v->nb[1], v->nb[2], v->nb[3],
                                g->nb[1], g->nb[2], g->nb[3],
                                beta->nb[1], beta->nb[2], beta->nb[3],
                                H, B, ns, neq1, nek1, rq3, rk3,
                                q_eps, q_sc, k_eps, k_sc, 0u, 0)) {
        return false;
    }
    reg->tree_gdn_recs.push_back({state->data, state_out, tail_lo, tail_hi, nullptr, 0u, st_stride_f, H, B, ns, nek1, pidx});
    g_tree_state.n_gdn_seen = static_cast<uint32_t>(reg->tree_gdn_recs.size());
    return true;
}

bool kfd_tree_try_capture_gdn_cpy(KfdRegistry* reg, const ggml_tensor* src0, const ggml_tensor* dst) {
    if (!reg || !src0 || !dst || !src0->data || !dst->data) return false;
    const uintptr_t sp = reinterpret_cast<uintptr_t>(src0->data);
    for (auto it = reg->tree_gdn_recs.rbegin(); it != reg->tree_gdn_recs.rend(); ++it) {
        if (!it->tail_lo || !it->tail_hi) continue;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(it->tail_lo);
        const uintptr_t hi = reinterpret_cast<uintptr_t>(it->tail_hi);
        if (sp >= lo && sp < hi) {
            it->state_base = static_cast<uint8_t*>(dst->data);
            it->state_row_stride = (dst->ne[2] > 1) ? dst->nb[2] : dst->nb[1];
            return true;
        }
    }
    // Capture [nr, 3+B] conv history tape CPY (paired with conv_input [3+B, nr, 1]).
    if (g_tree_state.active && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        dst->ne[0] > 0 && dst->ne[1] == static_cast<int64_t>(3u + g_tree_state.B) &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src0->ne[0] == dst->ne[0] && src0->ne[1] == dst->ne[1] &&
        dst->nb[0] == sizeof(float)) {
        const ggml_tensor* root = src0;
        while (root && root->view_src) root = root->view_src;
        reg->tree_conv_slot_recs.push_back({static_cast<uint8_t*>(dst->data), dst->nb[1],
                                            static_cast<uint32_t>(dst->ne[0]),
                                            static_cast<uint32_t>(dst->ne[1]), root, true});
        return false; // Let verify write tape; commit overwrites rows [path_len..path_len+2].
    }
    return false;
}

bool kfd_tree_dispatch_conv_verify(KfdRuntime& rt, KfdRegistry* reg,
                                   const ggml_tensor* si, const ggml_tensor* qv, const ggml_tensor* cf,
                                   const ggml_tensor* fuse_out2, const ggml_tensor* fuse_out,
                                   uint32_t nr, uint32_t B, uint32_t ns, uint64_t sd_nb2,
                                   bool apply_silu, bool cat_mode) {
    if (!reg || !g_tree_state.active || B != g_tree_state.B || ns != 1u || nr == 0u) return false;
    if (!si || (!cat_mode && !qv) || !cf || !fuse_out) return false;
    if (si->type != GGML_TYPE_F32 || (!cat_mode && qv->type != GGML_TYPE_F32) ||
        cf->type != GGML_TYPE_F32 || fuse_out->type != GGML_TYPE_F32) return false;
    const uint32_t pidx = static_cast<uint32_t>(reg->tree_conv_recs.size());
    auto* slot = reg->ensure_tree_conv_slot(pidx, B, nr, ns);
    if (!slot) return false;
    float* pre_p = static_cast<float*>(rt.address(slot->pre_state));
    float* x_p   = static_cast<float*>(rt.address(slot->x_tokens));
    float* gat_p = static_cast<float*>(rt.address(slot->gather));
    const uint64_t nr_b = static_cast<uint64_t>(nr) * sizeof(float);
    // 1. Transpose pre-tree conv_state [3, nr] -> pre_p[3][nr]
    {
        ArgBuf a;
        a.ptr(si->data); a.ptr(pre_p);
        a.u32(0u); a.u32(0u);
        a.u32(3u); a.u32(nr); a.u32(1u); a.u32(1u);
        a.u32(3u); a.u32(nr); a.u32(1u); a.u32(1u);
        a.u64(si->nb[0]); a.u64(si->nb[1]); a.u64(0u); a.u64(0u);
        a.u64(nr_b); a.u64(4u); a.u64(0u); a.u64(0u);
        a.u32(1u);
        if (!launch_args(rt, "k_copy_generic", grid_for(static_cast<uint64_t>(3u) * nr, 256u), 1, 1, 256, 1, 1, a)) return false;
    }
    // 2. Snapshot tokens [B, nr] -> x_p[B][nr]
    const void* x_src = cat_mode ? (static_cast<const uint8_t*>(si->data) + 3u * si->nb[0]) : qv->data;
    const uint64_t x_nb0 = cat_mode ? si->nb[0] : qv->nb[0];
    const uint64_t x_nb1 = cat_mode ? si->nb[1] : qv->nb[1];
    if (!cat_mode && x_nb0 == nr_b && x_nb1 == 4u) {
        if (!launch_copy(rt, x_src, x_p, B * nr)) return false;
    } else {
        ArgBuf a;
        a.ptr(x_src); a.ptr(x_p);
        a.u32(0u); a.u32(0u);
        a.u32(B); a.u32(nr); a.u32(1u); a.u32(1u);
        a.u32(B); a.u32(nr); a.u32(1u); a.u32(1u);
        a.u64(x_nb0); a.u64(x_nb1); a.u64(0u); a.u64(0u);
        a.u64(nr_b); a.u64(4u); a.u64(0u); a.u64(0u);
        a.u32(1u);
        if (!launch_args(rt, "k_copy_generic", grid_for(static_cast<uint64_t>(B) * nr, 256u), 1, 1, 256, 1, 1, a)) return false;
    }
    if (!rt.barrier()) return false;
    // 3. Gather [nr, 4, B] ancestor slices into gat_p in ONE launch (replaces 4*B launch_copy calls).
    if (!reg->ensure_tree_meta_synced(g_tree_state, kfd_tree_gen())) return false;
    {
        const uint8_t* meta = static_cast<const uint8_t*>(rt.address(reg->tree_meta_buf));
        const int32_t* cs_gpu = reinterpret_cast<const int32_t*>(meta + 1536u);
        static_assert(kfd_abi::k_tree_conv_gather_nargs == 6u && kfd_abi::k_tree_conv_gather_bytes == 40u);
        ArgBuf ga;
        ga.ptr(pre_p); ga.ptr(x_p); ga.ptr(cs_gpu); ga.ptr(gat_p);
        ga.u32(nr); ga.u32(B);
        if (!launch_args_static(rt, "k_tree_conv_gather", grid_for(nr, 256u), B, 4u, 256u, 1u, 1u, ga)) return false;
    }
    if (!rt.barrier()) return false;
    // 4. Run k_ssm_conv mode=0u over [nr, 1, B] reading [nr, 4, B]
    if (!launch_ssm_conv_op(rt, grid_for(static_cast<uint64_t>(nr) * B, 256u), 1u, 1u, 256u,
                            gat_p, cf->data, fuse_out->data, 0u,
                            4u, nr, 1u, B,
                            nr_b, 4u, 4u * nr_b,
                            cf->nb[0], cf->nb[1],
                            4u, fuse_out->nb[1], fuse_out->nb[1], 0u)) {
        return false;
    }
    if (apply_silu) {
        if (!rt.barrier()) return false;
        // 5. Apply SiLU in-place on fuse_out
        const uint32_t silu_code = unary_generic_code(GGML_UNARY_OP_SILU);
        if (!ggml_is_contiguous(fuse_out)) {
            if (!launch_unary_generic(rt, fuse_out, silu_code, 0.0f, 0.0f, 0.0f, 0.0f)) return false;
        } else {
            if (!launch_unary_contig(rt, fuse_out, silu_code, 0.0f, 0.0f, 0.0f, 0.0f)) return false;
        }
    }
    // Leave conv_state untouched until kfd_tree_commit.
    reg->tree_conv_recs.push_back({si->data, fuse_out2 ? fuse_out2->data : nullptr,
                                   cat_mode ? static_cast<const void*>(si) : nullptr,
                                   si->nb[1], si->nb[2], sd_nb2, nr, ns, B, pidx});
    return true;
}

bool kfd_tree_commit_impl(uint32_t path_len, const int32_t* path_ids) {
    if (!g_tree_state.validate_commit_path(path_ids, path_len)) {
        std::fprintf(stderr, "[kfd-tree] commit fail: validate_commit_path active=%d B=%u path_len=%u\n",
                     g_tree_state.active ? 1 : 0, g_tree_state.B, path_len);
        return false;
    }
    KfdRegistry* reg = g_tree_reg.load(std::memory_order_acquire);
    if (!reg || path_len == 0u) {
        if (reg) reg->reset_tree_round();
        g_tree_state.reset();
        return true;
    }
    KfdRuntime& rt = reg->runtime;
    if (!rt.finish()) {
        std::fprintf(stderr, "[kfd-tree] commit fail: pre-commit rt.finish() failed\n");
        return false;
    }
    if (!reg->ensure_tree_meta_synced(g_tree_state, kfd_tree_gen())) {
        std::fprintf(stderr, "[kfd-tree] commit fail: ensure_tree_meta_synced failed\n");
        return false;
    }
    const uint32_t rollback = (path_len < g_tree_state.B) ? (g_tree_state.B - path_len) : 0u;
    uint8_t* meta = static_cast<uint8_t*>(rt.address(reg->tree_meta_buf));
    int32_t* path_gpu = reinterpret_cast<int32_t*>(meta + 512u);
    std::memcpy(path_gpu, path_ids, static_cast<size_t>(path_len) * sizeof(int32_t));
#if defined(__x86_64__)
    for (size_t off = 512u; off < 640u; off += 64u) _mm_clflush(meta + off);
    _mm_sfence();
#endif
    rt.mark_host_written();
    for (size_t gi = 0u; gi < reg->tree_gdn_recs.size(); ++gi) {
        const auto& r = reg->tree_gdn_recs[gi];
        if (r.pool_idx >= reg->tree_gdn_pool.size()) {
            std::fprintf(stderr, "[kfd-tree] commit fail: gdn[%zu] pool_idx=%u >= %zu\n",
                         gi, r.pool_idx, reg->tree_gdn_pool.size());
            return false;
        }
        const auto& sl = reg->tree_gdn_pool[r.pool_idx];
        void* st_out = r.state_base
            ? static_cast<void*>(r.state_base + static_cast<size_t>(rollback) * r.state_row_stride)
            : r.state_out;
        if (!st_out) {
            std::fprintf(stderr, "[kfd-tree] commit fail: gdn[%zu] st_out=null (base=%p out=%p rb=%u)\n",
                         gi, static_cast<const void*>(r.state_base), r.state_out, rollback);
            return false;
        }
        if (!kfd_gdn_tree_commit(rt, r.state_in, st_out,
                                 rt.address(sl.u), rt.address(sl.kn), rt.address(sl.g),
                                 path_gpu, r.st_stride_f,
                                 r.H, r.B, r.ns, r.nek1, path_len, 0u, 0)) {
            std::fprintf(stderr, "[kfd-tree] commit fail: kfd_gdn_tree_commit gdn[%zu/%zu] H=%u B=%u ns=%u nek1=%u path_len=%u rb=%u st_in=%p st_out=%p\n",
                         gi, reg->tree_gdn_recs.size(), r.H, r.B, r.ns, r.nek1, path_len, rollback, r.state_in, st_out);
            return false;
        }
    }
    if (!rt.finish()) {
        std::fprintf(stderr, "[kfd-tree] commit fail: post-gdn rt.finish() failed\n");
        return false;
    }
    int32_t hist[kfd_tree_ctx::kMaxConvHist] = {};
    if (!g_tree_state.build_commit_conv_src(path_ids, path_len, hist)) {
        std::fprintf(stderr, "[kfd-tree] commit fail: build_commit_conv_src failed path_len=%u\n", path_len);
        return false;
    }
    std::vector<uint8_t> slot_claimed(reg->tree_conv_slot_recs.size(), 0u);
    static bool s_warned_extra_conv_slots = false;
    if (!s_warned_extra_conv_slots && reg->tree_conv_slot_recs.size() > reg->tree_conv_recs.size()) {
        s_warned_extra_conv_slots = true;
        std::fprintf(stderr, "[kfd-tree] note: conv_slot_recs=%zu > conv_recs=%zu (matching by conv_input_ptr/nr; non-SSM conv states stay linear)\n",
                     reg->tree_conv_slot_recs.size(), reg->tree_conv_recs.size());
    }
    for (size_t ci = 0u; ci < reg->tree_conv_recs.size(); ++ci) {
        const auto& c = reg->tree_conv_recs[ci];
        if (c.pool_idx >= reg->tree_conv_pool.size()) {
            std::fprintf(stderr, "[kfd-tree] commit fail: conv[%zu] pool_idx=%u >= %zu\n",
                         ci, c.pool_idx, reg->tree_conv_pool.size());
            return false;
        }
        const auto& sl = reg->tree_conv_pool[c.pool_idx];
        const float* pre_p = static_cast<const float*>(rt.address(sl.pre_state));
        const float* x_p   = static_cast<const float*>(rt.address(sl.x_tokens));
        int match_si = -1;
        if (c.conv_input_ptr != nullptr) {
            for (size_t si_i = 0u; si_i < reg->tree_conv_slot_recs.size(); ++si_i) {
                if (!slot_claimed[si_i] &&
                    reg->tree_conv_slot_recs[si_i].conv_input_ptr == c.conv_input_ptr &&
                    reg->tree_conv_slot_recs[si_i].nr == c.nr) {
                    match_si = static_cast<int>(si_i);
                    break;
                }
            }
        }
        if (match_si < 0) {
            if (c.conv_input_ptr == nullptr) {
                for (size_t si_i = 0u; si_i < reg->tree_conv_slot_recs.size(); ++si_i) {
                    const auto& sr = reg->tree_conv_slot_recs[si_i];
                    if (!slot_claimed[si_i] && !sr.is_tape && sr.nr == c.nr && rollback < sr.max_rows) {
                        match_si = static_cast<int>(si_i);
                        break;
                    }
                }
            } else {
                int cand = -1;
                size_t cand_cnt = 0u;
                for (size_t si_i = 0u; si_i < reg->tree_conv_slot_recs.size(); ++si_i) {
                    const auto& sr = reg->tree_conv_slot_recs[si_i];
                    if (!slot_claimed[si_i] && sr.nr == c.nr &&
                        (sr.is_tape ? (path_len + kfd_tree_ctx::kMaxConvHist <= sr.max_rows) : (rollback < sr.max_rows))) {
                        cand = static_cast<int>(si_i);
                        ++cand_cnt;
                    }
                }
                if (cand_cnt == 1u) match_si = cand;
            }
        }
        float* dst_p = nullptr;
        bool is_tape = false;
        uint64_t tape_stride = 0u;
        uint32_t slot_max_rows = 0u;
        if (match_si >= 0) {
            const auto& sr_rec = reg->tree_conv_slot_recs[static_cast<size_t>(match_si)];
            slot_claimed[static_cast<size_t>(match_si)] = 1u;
            is_tape = sr_rec.is_tape;
            tape_stride = sr_rec.slot_stride;
            slot_max_rows = sr_rec.max_rows;
            if (!is_tape && rollback >= slot_max_rows) {
                std::fprintf(stderr, "[kfd-tree] commit fail: conv[%zu] rollback=%u >= slot_max_rows=%u\n",
                             ci, rollback, slot_max_rows);
                return false;
            }
            dst_p = is_tape
                ? reinterpret_cast<float*>(sr_rec.base)
                : reinterpret_cast<float*>(sr_rec.base + static_cast<size_t>(rollback) * sr_rec.slot_stride);
        } else {
            dst_p = static_cast<float*>(c.state_out);
        }
        if (!dst_p || !pre_p || !x_p) {
            std::fprintf(stderr, "[kfd-tree] commit fail: conv[%zu/%zu] null ptr (dst_p=%p pre=%p x=%p nr=%u conv_in=%p state_out=%p slot_recs=%zu rb=%u)\n",
                         ci, reg->tree_conv_recs.size(), static_cast<const void*>(dst_p),
                         static_cast<const void*>(pre_p), static_cast<const void*>(x_p),
                         c.nr, c.conv_input_ptr, c.state_out, reg->tree_conv_slot_recs.size(), rollback);
            return false;
        }
        const float* hs[kfd_tree_ctx::kMaxConvHist];
        for (uint32_t h = 0u; h < kfd_tree_ctx::kMaxConvHist; ++h) {
            hs[h] = (hist[h] >= 0) ? (x_p + static_cast<size_t>(hist[h]) * c.nr)
                                   : (pre_p + static_cast<size_t>(3 + hist[h]) * c.nr);
        }
        if (is_tape) {
            // [nr, 3+B] tape: next round reads rows [path_len, path_len+1, path_len+2] after rolling back B-path_len.
            uint8_t* tb = reinterpret_cast<uint8_t*>(dst_p);
            const size_t row_b = static_cast<size_t>(c.nr) * sizeof(float);
            if (tape_stride < row_b || path_len + kfd_tree_ctx::kMaxConvHist > slot_max_rows) {
                std::fprintf(stderr, "[kfd-tree] commit fail: conv[%zu] tape OOB (path_len=%u max_rows=%u row_b=%zu stride=%llu)\n",
                             ci, path_len, slot_max_rows, row_b, static_cast<unsigned long long>(tape_stride));
                return false;
            }
            for (uint32_t h = 0u; h < kfd_tree_ctx::kMaxConvHist; ++h) {
                uint8_t* dp = tb + static_cast<size_t>(path_len + h) * tape_stride;
                std::memcpy(dp, hs[h], row_b);
#if defined(__x86_64__)
                for (size_t off = 0u; off < row_b; off += 64u) _mm_clflush(dp + off);
#endif
            }
        } else {
            for (uint32_t r_i = 0u; r_i < c.nr; ++r_i) {
                dst_p[static_cast<size_t>(r_i) * 3u + 0u] = hs[0][r_i];
                dst_p[static_cast<size_t>(r_i) * 3u + 1u] = hs[1][r_i];
                dst_p[static_cast<size_t>(r_i) * 3u + 2u] = hs[2][r_i];
            }
#if defined(__x86_64__)
            const size_t cbytes = static_cast<size_t>(c.nr) * 3u * sizeof(float);
            uint8_t* dp = reinterpret_cast<uint8_t*>(dst_p);
            for (size_t off = 0u; off < cbytes; off += 64u) _mm_clflush(dp + off);
#endif
        }
    }
    const uint8_t* kv_snap_base = reg->tree_kv_idxs_buf.va
        ? static_cast<const uint8_t*>(rt.address(reg->tree_kv_idxs_buf))
        : nullptr;
    for (size_t kvi = 0u; kvi < reg->tree_kv_recs.size(); ++kvi) {
        const auto& kv = reg->tree_kv_recs[kvi];
        const size_t snap_off = static_cast<size_t>(kv.idxs_slot) * kfd_tree_ctx::kMaxTreeBatch * sizeof(int64_t);
        if (!kv.kv_data || !kv_snap_base || snap_off + static_cast<size_t>(kv.B) * sizeof(int64_t) > reg->tree_kv_idxs_buf.size ||
            kv.B > kfd_tree_ctx::kMaxTreeBatch || kv.row_bytes > kv.kv_nb1) {
            std::fprintf(stderr, "[kfd-tree] commit fail: kv[%zu] invalid rec (data=%p slot=%u buf_sz=%zu B=%u row_b=%u nb1=%llu)\n",
                         kvi, kv.kv_data, kv.idxs_slot, reg->tree_kv_idxs_buf.size, kv.B, kv.row_bytes,
                         static_cast<unsigned long long>(kv.kv_nb1));
            return false;
        }
        int64_t slots[kfd_tree_ctx::kMaxTreeBatch] = {};
        std::memcpy(slots, kv_snap_base + snap_off, static_cast<size_t>(kv.B) * sizeof(int64_t));
        uint8_t* kb = static_cast<uint8_t*>(kv.kv_data);
        for (uint32_t i = 0u; i < path_len; ++i) {
            const int64_t src_s = slots[static_cast<uint32_t>(path_ids[i])];
            const int64_t dst_s = slots[i];
            if (src_s != dst_s && src_s >= 0 && dst_s >= 0) {
                if (static_cast<uint64_t>(src_s) >= kv.max_rows || static_cast<uint64_t>(dst_s) >= kv.max_rows) {
                    std::fprintf(stderr, "[kfd-tree] commit fail: kv[%zu] OOB slot (src=%lld dst=%lld max_rows=%llu row_b=%u nb1=%llu B=%u path_len=%u)\n",
                                 kvi, static_cast<long long>(src_s), static_cast<long long>(dst_s),
                                 static_cast<unsigned long long>(kv.max_rows), kv.row_bytes,
                                 static_cast<unsigned long long>(kv.kv_nb1), kv.B, path_len);
                    return false;
                }
                uint8_t* dp = kb + static_cast<size_t>(dst_s) * kv.kv_nb1;
                std::memcpy(dp, kb + static_cast<size_t>(src_s) * kv.kv_nb1, kv.row_bytes);
#if defined(__x86_64__)
                for (size_t off = 0u; off < kv.row_bytes; off += 64u) _mm_clflush(dp + off);
#endif
            }
        }
    }
#if defined(__x86_64__)
    _mm_sfence();
#endif
    rt.mark_host_written();
    reg->reset_tree_round();
    g_tree_state.reset();
    return true;
}

} // namespace kfd_backend


#if defined(__GNUC__)
#define KFD_EXPORT __attribute__((visibility("default")))
#else
#define KFD_EXPORT
#endif

extern "C" KFD_EXPORT ggml_backend_reg_t ggml_backend_init(void) {
    return kfd_backend::make_registry();
}
extern "C" KFD_EXPORT int ggml_backend_score(void) {
    return KfdRuntime::available() ? 100 : 0;
}
extern "C" KFD_EXPORT int kfd_drafter_set_vocab_trim(const void* w_ptr, const uint32_t* ids_u32, uint32_t n_sub) {
    std::lock_guard<std::mutex> lk(kfd_backend::g_vtrim_mu);
    if (n_sub == 0u || !ids_u32) {
        const bool prev_on = kfd_backend::g_vtrim_on.load(std::memory_order_relaxed);
        const bool changed = prev_on || kfd_backend::g_vtrim_w_ptr != nullptr || !kfd_backend::g_vtrim_ids.empty();
        kfd_backend::g_vtrim_w_ptr = nullptr;
        kfd_backend::g_vtrim_ids.clear();
        kfd_backend::g_vtrim_gen.fetch_add(1u, std::memory_order_release);
        if (changed) kfd_backend::bump_vtrim_regs_locked();
        kfd_backend::g_vtrim_on.store(false, std::memory_order_release);
        return 1;
    }
    const bool prev_on = kfd_backend::g_vtrim_on.load(std::memory_order_relaxed);
    const bool changed = (!prev_on) || kfd_backend::g_vtrim_w_ptr != w_ptr ||
                         kfd_backend::g_vtrim_ids.size() != n_sub ||
                         std::memcmp(kfd_backend::g_vtrim_ids.data(), ids_u32,
                                     static_cast<size_t>(n_sub) * sizeof(uint32_t)) != 0;
    kfd_backend::g_vtrim_w_ptr = w_ptr;
    kfd_backend::g_vtrim_ids.assign(ids_u32, ids_u32 + n_sub);
    kfd_backend::g_vtrim_gen.fetch_add(1u, std::memory_order_release);
    if (changed) kfd_backend::bump_vtrim_regs_locked();
    kfd_backend::g_vtrim_on.store(true, std::memory_order_release);
    if (changed) kfd_backend::bump_vtrim_regs_locked();
    return 1;
}
extern "C" KFD_EXPORT int kfd_drafter_set_vocab_trim_enabled(int on) {
    const bool want = (on != 0);
    std::lock_guard<std::mutex> lk(kfd_backend::g_vtrim_mu);
    const bool prev = kfd_backend::g_vtrim_on.load(std::memory_order_relaxed);
    if (prev != want) {
        kfd_backend::bump_vtrim_regs_locked();
        kfd_backend::g_vtrim_on.store(want, std::memory_order_release);
        if (want) kfd_backend::bump_vtrim_regs_locked();
    }
    return 1;
}
extern "C" KFD_EXPORT int kfd_tree_begin(uint32_t b, const int32_t* parents, const uint64_t* anc_mask,
                                         const uint32_t* depths, int32_t pos_base) {
    if (auto* reg = kfd_backend::g_tree_reg.load(std::memory_order_acquire)) {
        reg->reset_tree_round();
    }
    const bool ok = kfd_backend::g_tree_state.validate_and_build(b, parents, anc_mask, depths, pos_base);
    if (ok) kfd_backend::g_tree_gen.fetch_add(1u, std::memory_order_release);
    return ok ? 1 : 0;
}
extern "C" KFD_EXPORT void kfd_tree_end(void) {
    if (auto* reg = kfd_backend::g_tree_reg.load(std::memory_order_acquire)) {
        reg->reset_tree_round();
    }
    kfd_backend::g_tree_state.reset();
}
extern "C" KFD_EXPORT int kfd_tree_validate_commit(uint32_t path_len, const int32_t* path_ids) {
    return kfd_backend::g_tree_state.validate_commit_path(path_ids, path_len) ? 1 : 0;
}
extern "C" KFD_EXPORT int kfd_tree_commit(uint32_t path_len, const int32_t* path_ids) {
    return kfd_backend::kfd_tree_commit_impl(path_len, path_ids) ? 1 : 0;
}
