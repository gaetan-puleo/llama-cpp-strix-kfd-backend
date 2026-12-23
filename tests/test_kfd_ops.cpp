#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Input {
    ggml_tensor* tensor;
    std::vector<uint8_t> bytes;
};

using AddInputFn = std::function<void(ggml_tensor*, const void*, size_t)>;
using BuilderFn = std::function<ggml_tensor*(ggml_context*, AddInputFn)>;

bool run_graph(ggml_backend_t backend,
               const BuilderFn& build,
               std::vector<float>& output,
               std::string& error) {
    ggml_init_params params{32u * 1024u * 1024u, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        error = "ggml_init failed";
        return false;
    }
    std::vector<Input> inputs;
    AddInputFn add_input = [&](ggml_tensor* t, const void* data, size_t bytes) {
        Input in;
        in.tensor = t;
        in.bytes.resize(bytes);
        std::memcpy(in.bytes.data(), data, bytes);
        inputs.push_back(std::move(in));
    };
    ggml_tensor* out = build(ctx, add_input);
    if (!out) {
        error = "graph builder returned null";
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        error = "backend buffer allocation failed";
        ggml_free(ctx);
        return false;
    }
    for (auto& in : inputs) {
        ggml_backend_tensor_set(in.tensor, in.bytes.data(), 0, in.bytes.size());
    }
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        error = "graph compute failed for " + std::string(ggml_op_name(out->op));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    const size_t n = static_cast<size_t>(ggml_nelements(out));
    output.resize(n);
    ggml_backend_tensor_get(out, output.data(), 0, n * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

bool compare_close(const char* name,
                   const std::vector<float>& got,
                   const std::vector<float>& expected,
                   float tol) {
    if (got.size() != expected.size()) {
        std::cerr << name << ": size mismatch\n";
        return false;
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(expected[i])) {
            std::cerr << name << ": non-finite at " << i << ": " << got[i]
                      << " vs " << expected[i] << '\n';
            return false;
        }
        const double d = static_cast<double>(got[i]) - expected[i];
        num += d * d;
        den += static_cast<double>(expected[i]) * expected[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));
    if (rel > tol) {
        std::cerr << name << ": relative L2 error " << rel << " > " << tol << '\n';
        return false;
    }
    return true;
}

struct TestContext {
    ggml_backend_t kfd = nullptr;
    ggml_backend_t cpu = nullptr;
};

bool check_op(TestContext& tc, const char* name, const BuilderFn& build, float tol = 1e-4f) {
    std::vector<float> got, expected;
    std::string error;
    if (!run_graph(tc.kfd, build, got, error)) {
        std::cerr << name << ": " << error << '\n';
        return false;
    }
    if (!run_graph(tc.cpu, build, expected, error)) {
        std::cerr << name << " (CPU): " << error << '\n';
        return false;
    }
    return compare_close(name, got, expected, tol);
}

std::vector<float> deterministic_floats(size_t n, float scale = 0.25f, int seed = 1) {
    std::vector<float> v(n);
    uint32_t x = 123456789u + static_cast<uint32_t>(seed) * 2654435761u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        const float u = static_cast<float>((x >> 8) & 0xffffu) / 32768.0f - 1.0f;
        v[i] = u * scale * static_cast<float>(1 + (i % 5));
    }
    return v;
}

bool test_elementwise_and_unary(TestContext& tc) {
    const int64_t n = 256;
    const auto a = deterministic_floats(n, 1.0f, 3);
    const auto b = deterministic_floats(n, 0.5f, 4);
    const BuilderFn build = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor* tb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        add(ta, a.data(), a.size() * 4);
        add(tb, b.data(), b.size() * 4);
        ggml_tensor* t = ggml_add(ctx, ta, tb);
        ggml_tensor* half = ggml_scale(ctx, tb, 0.5f);
        t = ggml_sub(ctx, t, half);
        t = ggml_silu(ctx, t);
        t = ggml_mul(ctx, t, ggml_gelu(ctx, ta));
        t = ggml_scale_bias(ctx, t, 1.5f, -0.25f);
        t = ggml_clamp(ctx, t, -2.0f, 2.0f);
        return t;
    };
    return check_op(tc, "elementwise/unary", build, 1e-3f);
}

bool test_glu_softmax_norm(TestContext& tc) {
    const int64_t d = 64;
    const int64_t rows = 4;
    const auto x = deterministic_floats(d * rows, 0.8f, 7);
    const auto w = deterministic_floats(d, 0.5f, 8);
    const auto g = deterministic_floats(d * rows, 0.8f, 9);
    const BuilderFn build_norm_glu = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, rows);
        ggml_tensor* tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
        ggml_tensor* tg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, rows);
        add(tx, x.data(), x.size() * 4);
        add(tw, w.data(), w.size() * 4);
        add(tg, g.data(), g.size() * 4);
        ggml_tensor* n = ggml_mul(ctx, ggml_rms_norm(ctx, tx, 1e-5f), tw);
        return ggml_swiglu_split(ctx, n, tg);
    };
    if (!check_op(tc, "rms_norm/mul/swiglu_split", build_norm_glu, 2e-4f)) return false;

    const int64_t d2 = 128;
    const auto xc = deterministic_floats(d2 * rows, 0.8f, 11);
    const BuilderFn build_glu = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d2, rows);
        add(tx, xc.data(), xc.size() * 4);
        return ggml_swiglu(ctx, tx);
    };
    if (!check_op(tc, "swiglu", build_glu, 2e-4f)) return false;

    const int64_t sw = 17;
    const int64_t sh = 2;
    const int64_t sb = 2;
    const auto sv = deterministic_floats(sw * sh * sb, 2.0f, 12);
    std::vector<uint16_t> smask(sw * sh * sb);
    for (int64_t i = 0; i < sw * sh * sb; ++i) {
        smask[i] = ggml_fp32_to_fp16((i % 5 == 0) ? -1e4f : 0.25f);
    }
    const auto sinks = deterministic_floats(sh, 0.3f, 13);
    const BuilderFn build_sm = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, sw, sh, sb);
        ggml_tensor* tm = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, sw, sh, sb);
        ggml_tensor* ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sh);
        add(ta, sv.data(), sv.size() * 4);
        add(tm, smask.data(), smask.size() * 2);
        add(ts, sinks.data(), sinks.size() * 4);
        ggml_tensor* out = ggml_soft_max_ext(ctx, ta, tm, 0.5f, 0.0f);
        ggml_soft_max_add_sinks(out, ts);
        return out;
    };
    if (!check_op(tc, "softmax", build_sm, 2e-4f)) return false;

    const BuilderFn build_norm = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, rows);
        add(tx, x.data(), x.size() * 4);
        return ggml_norm(ctx, tx, 1e-5f);
    };
    if (!check_op(tc, "norm", build_norm, 2e-4f)) return false;
    return true;
}

bool test_rope(TestContext& tc) {
    const int64_t ne0 = 128, nh = 2, nt = 4;
    const auto x = deterministic_floats(ne0 * nh * nt, 1.0f, 14);
    std::vector<int32_t> pos(nt);
    for (int64_t i = 0; i < nt; ++i) pos[i] = static_cast<int32_t>(10 + i);
    const BuilderFn build = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, nh, nt);
        ggml_tensor* tp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
        add(tx, x.data(), x.size() * 4);
        add(tp, pos.data(), pos.size() * 4);
        return ggml_rope_ext(ctx, tx, tp, nullptr, ne0, GGML_ROPE_TYPE_NEOX, 0,
                             10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    if (!check_op(tc, "rope_neox", build, 1e-4f)) return false;
    const BuilderFn build_normal = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, nh, nt);
        ggml_tensor* tp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
        add(tx, x.data(), x.size() * 4);
        add(tp, pos.data(), pos.size() * 4);
        return ggml_rope_ext(ctx, tx, tp, nullptr, ne0, GGML_ROPE_TYPE_NORMAL, 0,
                             10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    return check_op(tc, "rope_normal", build_normal, 1e-4f);
}

bool test_get_rows_set_rows(TestContext& tc) {
    const int64_t n_embd = 96, n_rows = 8, n_tok = 3;
    const auto table = deterministic_floats(n_embd * n_rows, 1.0f, 15);
    std::vector<int32_t> idx = {2, 0, 7};
    const BuilderFn build_get = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
        ggml_tensor* ti = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
        add(ta, table.data(), table.size() * 4);
        add(ti, idx.data(), idx.size() * 4);
        return ggml_get_rows(ctx, ta, ti);
    };
    if (!check_op(tc, "get_rows", build_get, 1e-6f)) return false;

    const auto src = deterministic_floats(n_embd * n_tok, 1.0f, 16);
    const auto dst_init = deterministic_floats(n_embd * n_rows, 1.0f, 17);
    std::vector<int64_t> idx64 = {3, 5, 1};
    const BuilderFn build_set = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* td = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_rows);
        ggml_tensor* ts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
        ggml_tensor* ti = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok);
        add(td, dst_init.data(), dst_init.size() * 4);
        add(ts, src.data(), src.size() * 4);
        add(ti, idx64.data(), idx64.size() * 8);
        return ggml_set_rows(ctx, td, ts, ti);
    };
    return check_op(tc, "set_rows", build_set, 1e-6f);
}

bool test_flash_attn(TestContext& tc) {
    const int64_t dk = 64;
    const int64_t nq = 3;
    const int64_t nkv = 5;
    const int64_t nh = 2;
    const auto q = deterministic_floats(dk * nq * nh, 0.5f, 18);
    const auto k = deterministic_floats(dk * nkv * nh, 0.5f, 19);
    const auto v = deterministic_floats(dk * nkv * nh, 0.5f, 20);
    std::vector<uint16_t> mask(nkv * nq);
    for (int64_t t = 0; t < nq; ++t) {
        for (int64_t j = 0; j < nkv; ++j) {
            mask[t * nkv + j] = ggml_fp32_to_fp16(j <= t + 1 ? 0.0f : -1e4f);
        }
    }
    const BuilderFn build = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nq, nh);
        ggml_tensor* tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nkv, nh);
        ggml_tensor* tv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nkv, nh);
        ggml_tensor* tm = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, nkv, nq, 1);
        add(tq, q.data(), q.size() * 4);
        add(tk, k.data(), k.size() * 4);
        add(tv, v.data(), v.size() * 4);
        add(tm, mask.data(), mask.size() * 2);
        return ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1.0f / std::sqrt(static_cast<float>(dk)), 0.0f, 0.0f);
    };
    return check_op(tc, "flash_attn_ext", build, 1e-3f);
}

bool test_moe_ops(TestContext& tc) {
    const int64_t k = 64, n = 16, n_expert = 3, n_used = 2, n_tok = 2;
    const auto a = deterministic_floats(k * n * n_expert, 0.5f, 21);
    const auto b = deterministic_floats(k * n_used * n_tok, 0.5f, 22);
    std::vector<int32_t> ids = {0, 2, 1, 1}; // [n_used][n_tok] contiguous
    const BuilderFn build_mm_id = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* tas = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, n_expert);
        ggml_tensor* tb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n_tok);
        ggml_tensor* ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        add(tas, a.data(), a.size() * 4);
        add(tb, b.data(), b.size() * 4);
        add(ti, ids.data(), ids.size() * 4);
        return ggml_mul_mat_id(ctx, tas, tb, ti);
    };
    if (!check_op(tc, "mul_mat_id", build_mm_id, 2e-4f)) return false;

    const auto av = deterministic_floats(k * n_used * n_tok, 0.5f, 23);
    const auto bv = deterministic_floats(k * n_expert, 0.5f, 24);
    const BuilderFn build_add_id = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used, n_tok);
        ggml_tensor* tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_expert);
        ggml_tensor* ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        add(ta, av.data(), av.size() * 4);
        add(tb, bv.data(), bv.size() * 4);
        add(ti, ids.data(), ids.size() * 4);
        return ggml_add_id(ctx, ta, tb, ti);
    };
    if (!check_op(tc, "add_id", build_add_id, 1e-6f)) return false;

    const auto logits = deterministic_floats(32 * n_tok, 1.0f, 25);
    const BuilderFn build_topk = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, n_tok);
        add(ta, logits.data(), logits.size() * 4);
        return ggml_soft_max(ctx, ta);
    };
    return check_op(tc, "soft_max_simple", build_topk, 2e-4f);
}

bool test_quant_matmul(TestContext& tc, ggml_type type, const char* name) {
    const int64_t k = 256, n = 16, m = 8;
    auto src = deterministic_floats(static_cast<size_t>(k * n), 0.7f, 31);
    const size_t row_size = ggml_row_size(type, k);
    std::vector<uint8_t> qdata(static_cast<size_t>(n) * row_size);
    if (ggml_quantize_requires_imatrix(type)) {
        return true; // exotic IQ types validated by llama.cpp test-backend-ops
    }
    const size_t written = ggml_quantize_chunk(type, src.data(), qdata.data(), 0, n, k, nullptr);
    if (written == 0) {
        std::cerr << name << ": ggml_quantize_chunk returned 0 bytes\n";
        return false;
    }
    const auto b = deterministic_floats(static_cast<size_t>(k * m), 0.5f, 32);
    const BuilderFn build = [&](ggml_context* ctx, AddInputFn add) -> ggml_tensor* {
        ggml_tensor* ta = ggml_new_tensor_2d(ctx, type, k, n);
        ggml_tensor* tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        add(ta, qdata.data(), qdata.size());
        add(tb, b.data(), b.size() * 4);
        return ggml_mul_mat(ctx, ta, tb);
    };
    return check_op(tc, name, build, 1e-2f);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_kfd_ops /path/to/libggml-kfd.so\n";
        return 2;
    }
    ggml_backend_reg_t reg = ggml_backend_load(argv[1]);
    if (!reg) {
        std::cerr << "failed to load KFD backend: " << argv[1] << '\n';
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("KFD0");
    if (!dev) {
        std::cerr << "KFD0 device not found\n";
        return 1;
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        std::cerr << "CPU device not found\n";
        ggml_backend_unload(reg);
        return 1;
    }
    TestContext tc;
    tc.kfd = ggml_backend_dev_init(dev, nullptr);
    tc.cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!tc.kfd || !tc.cpu) {
        std::cerr << "backend init failed\n";
        return 1;
    }

    bool ok = true;
    ok = ok && test_elementwise_and_unary(tc);
    ok = ok && test_glu_softmax_norm(tc);
    ok = ok && test_rope(tc);
    ok = ok && test_get_rows_set_rows(tc);
    ok = ok && test_flash_attn(tc);
    ok = ok && test_moe_ops(tc);
    const ggml_type quant_types[] = {
        GGML_TYPE_F16, GGML_TYPE_BF16,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,
    };
    for (ggml_type type : quant_types) {
        std::string name = std::string("mul_mat_") + ggml_type_name(type);
        ok = ok && test_quant_matmul(tc, type, name.c_str());
    }

    ggml_backend_free(tc.kfd);
    ggml_backend_free(tc.cpu);
    ggml_backend_unload(reg);
    if (!ok) {
        std::cerr << "KFD ops test FAILED\n";
        return 1;
    }
    std::cout << "KFD ops test passed: elementwise, unary, glu, norm, softmax, rope, "
                 "get_rows, flash_attn, moe, quantized mul_mat\n";
    return 0;
}
