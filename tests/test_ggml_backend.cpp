#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

bool compute_and_check(ggml_backend_t backend,
                       ggml_context* ctx,
                       ggml_tensor* out) {
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::cerr << "graph_compute failed for " << ggml_op_name(out->op)
                  << " status=" << static_cast<int>(status) << '\n';
        return false;
    }
    return true;
}

bool check_f32(const char* label,
               const ggml_tensor* tensor,
               const std::vector<float>& expected) {
    const size_t n = expected.size();
    if (ggml_nelements(tensor) != static_cast<int64_t>(n)) {
        std::cerr << label << ": bad element count\n";
        return false;
    }
    std::vector<float> got(n);
    ggml_backend_tensor_get(tensor, got.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || std::fabs(got[i] - expected[i]) > 1e-5f * std::max(1.0f, std::fabs(expected[i]))) {
            std::cerr << label << " mismatch at " << i << ": " << got[i]
                      << " != " << expected[i] << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_ggml_kfd /path/to/libggml-kfd.so\n";
        return 2;
    }

    ggml_backend_reg_t reg = ggml_backend_load(argv[1]);
    if (!reg) {
        std::cerr << "failed to load backend " << argv[1] << '\n';
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("KFD0");
    if (!dev) {
        std::cerr << "KFD0 device not found\n";
        return 1;
    }
    std::cout << "device: " << ggml_backend_dev_name(dev) << " — "
              << ggml_backend_dev_description(dev) << '\n';
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    std::cout << "memory: free=" << free_mem << " total=" << total_mem << '\n';

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::cerr << "failed to initialize KFD backend\n";
        return 1;
    }

    const size_t mem_size = 16u * 1024u * 1024u;
    ggml_init_params params{mem_size, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        std::cerr << "ggml_init failed\n";
        return 1;
    }

    constexpr int64_t n = 1000;
    ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor* t_fill = ggml_fill(ctx, a, 3.5f);
    ggml_tensor* t_dup = ggml_dup(ctx, a);
    ggml_tensor* t_add = ggml_add(ctx, a, b);
    ggml_tensor* t_sub = ggml_sub(ctx, a, b);
    ggml_tensor* t_mul = ggml_mul(ctx, a, b);
    ggml_tensor* t_scale = ggml_scale(ctx, a, 2.0f);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::cerr << "ggml_backend_alloc_ctx_tensors failed\n";
        return 1;
    }
    if (!ggml_backend_buffer_is_host(buf)) {
        std::cerr << "unified KFD GTT buffer should be host-accessible\n";
        return 1;
    }

    std::vector<float> av(n), bv(n), expected(n);
    for (int64_t i = 0; i < n; ++i) {
        av[i] = static_cast<float>(i + 1) * 0.5f;
        bv[i] = static_cast<float>(i % 7) - 2.0f;
    }
    ggml_backend_tensor_set(a, av.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, n * sizeof(float));

    if (!compute_and_check(backend, ctx, t_fill)) return 1;
    expected.assign(n, 3.5f);
    if (!check_f32("fill", t_fill, expected)) return 1;

    if (!compute_and_check(backend, ctx, t_dup)) return 1;
    if (!check_f32("dup", t_dup, av)) return 1;

    if (!compute_and_check(backend, ctx, t_add)) return 1;
    for (int64_t i = 0; i < n; ++i) expected[i] = av[i] + bv[i];
    if (!check_f32("add", t_add, expected)) return 1;

    if (!compute_and_check(backend, ctx, t_sub)) return 1;
    for (int64_t i = 0; i < n; ++i) expected[i] = av[i] - bv[i];
    if (!check_f32("sub", t_sub, expected)) return 1;

    if (!compute_and_check(backend, ctx, t_mul)) return 1;
    for (int64_t i = 0; i < n; ++i) expected[i] = av[i] * bv[i];
    if (!check_f32("mul", t_mul, expected)) return 1;

    if (!compute_and_check(backend, ctx, t_scale)) return 1;
    for (int64_t i = 0; i < n; ++i) expected[i] = av[i] * 2.0f;
    if (!check_f32("scale", t_scale, expected)) return 1;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    // F32 matmul through the GGML graph API.
    params = {mem_size, nullptr, true};
    ctx = ggml_init(params);
    if (!ctx) {
        std::cerr << "ggml_init (matmul) failed\n";
        return 1;
    }
    constexpr int64_t K = 7, N = 5, M = 3;
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!mbuf) {
        std::cerr << "matmul buffer allocation failed\n";
        return 1;
    }

    std::vector<float> wv(K * N), xv(K * M);
    for (int64_t i = 0; i < K * N; ++i) wv[i] = static_cast<float>((i * 3 + 1) % 11) * 0.25f;
    for (int64_t i = 0; i < K * M; ++i) xv[i] = static_cast<float>((i * 5 + 2) % 13) * 0.25f;
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));

    if (!compute_and_check(backend, ctx, y)) return 1;
    std::vector<float> yv(N * M);
    ggml_backend_tensor_get(y, yv.data(), 0, yv.size() * sizeof(float));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t nn = 0; nn < N; ++nn) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                sum += wv[k + nn * K] * xv[k + m * K];
            }
            if (!std::isfinite(yv[nn + m * N]) || std::fabs(yv[nn + m * N] - sum) > 1e-5f) {
                std::cerr << "mul_mat mismatch [" << nn << "," << m << "]: "
                          << yv[nn + m * N] << " != " << sum << '\n';
                return 1;
            }
        }
    }

    ggml_backend_buffer_free(mbuf);
    ggml_free(ctx);

    // Scheduler test: llama.cpp requires a CPU backend as the terminal
    // scheduler entry, but every node of the graph must be assigned to KFD.
    ggml_backend_t cpu_backend = ggml_backend_cpu_init();
    if (!cpu_backend) {
        std::cerr << "failed to initialize terminal scheduler backend\n";
        return 1;
    }
    ggml_backend_t sched_backends[2] = {backend, cpu_backend};
    ggml_backend_buffer_type_t sched_bufts[2] = {
        ggml_backend_dev_buffer_type(dev),
        ggml_backend_cpu_buffer_type(),
    };
    ggml_backend_sched_t sched = ggml_backend_sched_new(
        sched_backends, sched_bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!sched) {
        std::cerr << "failed to create scheduler\n";
        return 1;
    }

    params = {mem_size, nullptr, true};
    ctx = ggml_init(params);
    if (!ctx) {
        std::cerr << "ggml_init (scheduler) failed\n";
        return 1;
    }
    constexpr int64_t ns = 512;
    ggml_tensor* sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ns);
    ggml_tensor* sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ns);
    ggml_tensor* sadd = ggml_add(ctx, sa, sb);
    ggml_tensor* ssqrt = ggml_sqrt(ctx, sadd);
    ggml_cgraph* sgraph = ggml_new_graph(ctx);
    ggml_build_forward_expand(sgraph, ssqrt);
    if (!ggml_backend_sched_alloc_graph(sched, sgraph)) {
        std::cerr << "scheduler allocation failed\n";
        return 1;
    }
    for (int i = 0; i < ggml_graph_n_nodes(sgraph); ++i) {
        ggml_tensor* node = ggml_graph_node(sgraph, i);
        if (ggml_backend_sched_get_tensor_backend(sched, node) != backend) {
            std::cerr << "node " << ggml_op_name(node->op)
                      << " was not assigned to KFD\n";
            return 1;
        }
    }
    std::vector<float> sav(ns), sbv(ns), sexp(ns);
    for (int64_t i = 0; i < ns; ++i) {
        sav[i] = static_cast<float>(i + 1);
        sbv[i] = static_cast<float>(i % 5);
        sexp[i] = std::sqrt(sav[i] + sbv[i]);
    }
    ggml_backend_tensor_set(sa, sav.data(), 0, sav.size() * sizeof(float));
    ggml_backend_tensor_set(sb, sbv.data(), 0, sbv.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, sgraph) != GGML_STATUS_SUCCESS) {
        std::cerr << "scheduler graph_compute failed\n";
        return 1;
    }
    std::vector<float> sgot(ns);
    ggml_backend_tensor_get(ssqrt, sgot.data(), 0, sgot.size() * sizeof(float));
    for (int64_t i = 0; i < ns; ++i) {
        if (!std::isfinite(sgot[i]) || std::fabs(sgot[i] - sexp[i]) > 1e-5f) {
            std::cerr << "scheduler mismatch at " << i << ": " << sgot[i]
                      << " != " << sexp[i] << '\n';
            return 1;
        }
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(backend);
    ggml_backend_unload(reg);
    std::cout << "GGML KFD backend test passed: fill, dup, add, sub, mul, scale, mul_mat, KFD-only scheduler graph\n";
    return 0;
}
