#include "kfd_internal.h"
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
        ctx->registry->runtime.finish();
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        if (offset == 0 && size == ggml_nbytes(tensor)) ctx->registry->drop_soa_range(lo, lo + size);
        else ctx->registry->restore_aos_range(lo, lo + size, false, false);
        std::memset(static_cast<uint8_t*>(tensor->data) + offset, value, size);
        ctx->registry->runtime.mark_host_written();
    }
}
void buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor* tensor, const void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid set_tensor range\n");
        return;
    }
    if (size != 0) {
        ctx->registry->runtime.finish();
        const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor->data) + offset;
        ctx->registry->invalidate_zip_range(lo, lo + size);
        if (offset == 0 && size == ggml_nbytes(tensor)) ctx->registry->drop_soa_range(lo, lo + size);
        else ctx->registry->restore_aos_range(lo, lo + size, false, false);
        nt_memcpy_to_gtt(static_cast<uint8_t*>(tensor->data) + offset, data, size);
        ctx->registry->runtime.mark_host_written();
    }
}
void buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    KfdBuffer* ctx = buffer_from(buffer);
    if (!buffer_range_valid(ctx, tensor, offset, size)) {
        std::fprintf(stderr, "ggml-kfd: invalid get_tensor range\n");
        return;
    }
    if (size != 0) {
        ctx->registry->runtime.finish();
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
        ctx->registry->runtime.finish();
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        ctx->registry->invalidate_zip_range(lo, lo + ctx->size);
        ctx->registry->drop_soa_range(lo, lo + ctx->size);
        std::memset(base, value, ctx->size);
        ctx->registry->runtime.mark_host_written();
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
void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    if (!props) return;
    *props = {};
    props->name = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
}

// ---------------------------------------------------------------------------
// Helpers for op support / dispatch
// ---------------------------------------------------------------------------

bool launch_args_impl(KfdRuntime& runtime, const char* name, bool is_static,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz,
                      const ArgBuf& args) {
    static const bool kfd_ts = std::getenv("GGML_KFD_TS") != nullptr;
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
    if ((std::strncmp(name, "k_mm_", 5) == 0 ||
         std::strncmp(name, "k_mv_", 5) == 0) && std::getenv("GGML_KFD_PROFILE_DETAIL")) {
        key += " gx=" + std::to_string(gx) + " bx=" + std::to_string(bx);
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
                return true;
            }
            if (s_q && !d_q) {
                if (op->type != GGML_TYPE_F32 || !quant_dequant_ok(src0->type)) return false;
                const int64_t blk = ggml_blck_size(src0->type);
                if (src0->nb[0] != ggml_type_size(src0->type)) return false;
                if (src0->ne[0] % blk != 0) return false;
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
            return dims_fit_u32(op) && dims_fit_u32(src0);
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
            }
            if (!dims_fit_u32(src0) || !dims_fit_u32(src1) || !dims_fit_u32(op)) return false;
            if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) return false;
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
            const ggml_tensor* sa = op->src[3];
            const ggml_tensor* sb = op->src[4];
            if (sa) {
                if (sa->type != GGML_TYPE_F32) return false;
                const int64_t sne = ggml_nelements(sa);
                const bool per_tensor = ggml_is_scalar(sa);
                const bool per_expert = sne == src0->ne[2];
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
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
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
            return dims_fit_u32(src0) && dims_fit_u32(a) && dims_fit_u32(c);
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
                if (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != src0->ne[2]) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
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
            if (freq && freq->ne[0] < npairs) return false;
            if (src0->nb[0] != ggml_type_size(src0->type) || op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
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
            if (q->ne[2] % k->ne[2] != 0 || q->ne[3] % k->ne[3] != 0) return false;
            if (op->ne[0] != v->ne[0] || op->ne[1] != q->ne[2] || op->ne[2] != q->ne[1] || op->ne[3] != q->ne[3]) return false;
            if (q->ne[0] <= 0 || op->ne[0] <= 0) return false;
            if (q->ne[0] + op->ne[0] + 32 > 1280) return false;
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
            if (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[2])) return false;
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
            return dims_fit_u32(q) && dims_fit_u32(k) && dims_fit_u32(v) &&
                   dims_fit_u32(op) && (!kv_rows || dims_fit_u32(kv_rows));
        }
        case GGML_OP_RMS_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) return false;
            if (op->type != src0->type || !ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != ggml_type_size(op->type)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            if (op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (op->ne[0] != 1 || op->ne[1] != src0->ne[1] || op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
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
            return dims_fit_u32(src0) && dims_fit_u32(op);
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
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GROUP_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            const int32_t ng = op_i32(op, 0);
            if (ng <= 0 || (src0->ne[2] % ng) != 0) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_L2_NORM: {
            if (!src0) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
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
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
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
            if (!ggml_are_same_shape(src0, src1) || !ggml_are_same_shape(src0, op)) return false;
            if (op_f32(op, 1) != 0.0f) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_PAD: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            for (int d = 0; d < 4; ++d) {
                const int64_t lp = op_i32(op, 2 * d);
                const int64_t rp = op_i32(op, 2 * d + 1);
                if (lp < 0 || rp < 0) return false;
                if (op->ne[d] != src0->ne[d] + lp + rp) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_PAD_REFLECT_1D: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            const int32_t p0 = op_i32(op, 0), p1 = op_i32(op, 1);
            if (p0 < 0 || p1 < 0 || p0 >= src0->ne[0] || p1 >= src0->ne[0]) return false;
            if (!ggml_is_contiguous(src0)) return false;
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
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_PART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || src0->ne[3] != 1) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_WIN_UNPART: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_GET_REL_POS: {
            if (!src0 || src0->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F16) return false;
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
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_UPSCALE: {
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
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
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_TRANSPOSE_2D: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_COL2IM_1D: {
            if (!src0 || op->ne[1] <= 0) return false;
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
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 ||
                (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16)) return false;
            if (op->type != GGML_TYPE_F32) return false;
            if (src0->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) return false;
            if (!ggml_is_contiguous(src0)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_IM2COL_3D: {
            if (!src0 || !src1) return false;
            if (!(op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) || src1->type != GGML_TYPE_F32) return false;
            if (ggml_nelements(op) != 0) {
                const int32_t ic = op_i32(op, 9);
                if (ic <= 0 || src1->ne[3] < ic || (src1->ne[3] % ic) != 0) return false;
            }
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D: {
            if (!src0 || !src1) return false;
            if (!ggml_is_contiguous(src0)) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_CONV_2D_DW: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) ||
                src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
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
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_1D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_2D: {
            if (!src0) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(op);
        }
        case GGML_OP_POOL_2D_BACK: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_is_contiguous(op)) return false;
            if (!(src1->type == GGML_TYPE_F32 || op_i32(op, 0) == GGML_OP_POOL_AVG)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SSM_CONV: {
            if (!src0 || !src1) return false;
            if (!(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16)) return false;
            if (op->type != src0->type || src1->type != GGML_TYPE_F32) return false;
            if (src0->ne[3] != 1 || src0->ne[0] < src1->ne[0] || src0->ne[1] != src1->ne[1]) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1) && dims_fit_u32(op);
        }
        case GGML_OP_SSM_SCAN: {
            if (!src0 || !src1 || !src2 || !op->src[3] || !op->src[4] || !op->src[5] || !op->src[6]) return false;
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->src[6]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) return false;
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
            if (op->src[5]->nb[0] != sizeof(float) ||
                op->src[5]->nb[1] != static_cast<size_t>(op->src[5]->ne[0]) * sizeof(float) ||
                op->src[5]->nb[2] != static_cast<size_t>(op->src[5]->ne[1]) * op->src[5]->nb[1]) return false;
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
            if (q->ne[3] != k->ne[3] || k->ne[3] != w->ne[3]) return false;
            if (w->ne[3] % m->ne[3] != 0) return false;
            if (q->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || m->nb[0] != 2 || !ggml_is_contiguous(op)) return false;
            if (q->ne[0] + 32 > 1280) return false;
            if (ggml_blck_size(k->type) > 1 && q->ne[0] % ggml_blck_size(k->type) != 0) return false;
            return dims_fit_u32(q) && dims_fit_u32(k) && dims_fit_u32(op);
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
            }
            if (extra) {
                if (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                    extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3]) return false;
            }
            return dims_fit_u32(mask) && dims_fit_u32(top_k) && dims_fit_u32(op);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (!src0 || !src1) return false;
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (!ggml_are_same_shape(src0, src1) || !ggml_is_scalar(op)) return false;
            if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float)) return false;
            return dims_fit_u32(src0) && dims_fit_u32(src1);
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
            return dims_fit_u32(logits) && dims_fit_u32(labels) && dims_fit_u32(op);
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
                return dims_fit_u32(op);
            }
            if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                const ggml_tensor* top_k = src0;
                const ggml_tensor* score = src1;
                const ggml_tensor* blocks = src2;
                const ggml_tensor* extra = op->src[3];
                if (!top_k || top_k->type != GGML_TYPE_I32) return false;
                if (!(op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32)) return false;
                if (op->nb[0] != ggml_type_size(op->type)) return false;
                if (score && (score->type != GGML_TYPE_F32 || score->ne[1] != top_k->ne[1] ||
                              score->ne[2] != top_k->ne[2] || score->ne[3] != top_k->ne[3])) return false;
                if (blocks && (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1)) return false;
                if (extra && (extra->type != GGML_TYPE_I32 || extra->ne[1] != top_k->ne[1] ||
                              extra->ne[2] != top_k->ne[2] || extra->ne[3] != top_k->ne[3])) return false;
                const int32_t n_group = op_i32(op, 9);
                if (n_group <= 0 || n_group > 32) return false;
            if (n_group > 1 && (src0->nb[0] > 0xffffULL || src0->nb[1] > 0xffffffffULL || op->nb[1] > 0xffffffffULL ||
                (src1 && (src1->nb[0] > 0xffffULL || src1->nb[1] > 0xffffffffULL)) ||
                (op->src[2] && (op->src[2]->nb[0] > 0xffffULL || op->src[2]->nb[1] > 0xffffffffULL)) ||
                (op->src[3] && (op->src[3]->nb[0] > 0xffffULL || op->src[3]->nb[1] > 0xffffffffULL)))) return false;
                if (n_group <= 1 && top_k->ne[0] > 2048) return false;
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
