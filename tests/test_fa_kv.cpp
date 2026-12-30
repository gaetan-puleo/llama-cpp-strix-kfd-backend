// Standalone FlashAttention KV-cache correctness + timing harness for KFD0.
// Computes an exact self-contained FP32 reference directly from the quantized K/V
// bytes via ggml_get_type_traits(t)->to_float (independent of CPU/KFD fast paths).

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

enum class GateKind : uint8_t {
    None    = 0,
    Sigmoid = 1,
    Silu    = 2,
};

struct FaCase {
    std::string name;
    int         tier          = 1; // 1 = dec512/f16/q8/q4, 2 = full f16/q8/q4 matrix, 3 = anykv/mixed
    ggml_type   kt            = GGML_TYPE_F16;
    ggml_type   vt            = GGML_TYPE_F16;
    int64_t     dk            = 128;
    int64_t     dv            = 128;
    int64_t     n_q           = 1;
    int64_t     n_h           = 4;
    int64_t     n_hkv         = 1;
    int64_t     n_cols        = 257;
    int64_t     n_rows_buf    = 0;    // 0 -> n_cols (or > n_cols when kv_rows is used)
    int64_t     n_batch       = 1;
    bool        causal_mask   = false;
    bool        use_sinks     = false;
    bool        use_kv_rows   = false;
    bool        use_fa_sparse = false;
    int64_t     sparse_top_k  = 32;
    GateKind    gate          = GateKind::None;
    float       max_bias      = 0.0f;
    float       logit_softcap = 0.0f;
    float       tol_abs       = 5e-3f;
    float       tol_rel       = 5e-2f;
    float       tol_cos       = 0.9995f;
};

struct Metrics {
    bool   finite  = true;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double cos_sim = 1.0;
};

ggml_type find_ggml_type_by_name(const char* target) {
    if (!target) return GGML_TYPE_COUNT;
    for (int i = 0; i < static_cast<int>(GGML_TYPE_COUNT); ++i) {
        const ggml_type t = static_cast<ggml_type>(i);
        const char* nm = ggml_type_name(t);
        if (nm && std::strcmp(nm, target) == 0) return t;
    }
    return GGML_TYPE_COUNT;
}

float det_val(uint64_t idx, uint64_t seed, float scale) {
    uint64_t x = idx * 0x9e3779b97f4a7c15ULL + seed * 0xbf58476d1ce4e5b9ULL + 0x94d049bb133111ebULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    const double u = static_cast<double>(x & 0xffffffULL) / static_cast<double>(0x1000000ULL);
    return static_cast<float>((u * 2.0 - 1.0) * scale);
}

std::vector<float> make_floats(size_t n, uint64_t seed, float scale) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = det_val(i, seed, scale);
    return out;
}

// Fallback IEEE-like E4M3FN encoder/decoder when ggml_type_traits lacks callbacks.
uint8_t fp32_to_f8_e4m3fn(float f) {
    if (!std::isfinite(f)) return 0x7eu;
    const uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    const float a = std::min(std::fabs(f), 448.0f);
    if (a == 0.0f) return sign;
    int exp = 0;
    const float frac = std::frexp(a, &exp); // a = frac * 2^exp, frac in [0.5, 1)
    int e_unb = exp - 1;
    int e_bias = e_unb + 7;
    if (e_bias <= 0) {
        const int m = static_cast<int>(std::lrintf(a * 512.0f)); // subnormal step 2^-9
        return static_cast<uint8_t>(sign | std::clamp(m, 0, 7));
    }
    if (e_bias >= 15) {
        const int m = static_cast<int>(std::lrintf((frac * 2.0f - 1.0f) * 8.0f));
        return static_cast<uint8_t>(sign | (15u << 3) | std::clamp(m, 0, 6));
    }
    int m = static_cast<int>(std::lrintf((frac * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) {
        m = 0;
        ++e_bias;
        if (e_bias > 15) return static_cast<uint8_t>(sign | 0x7eu);
        if (e_bias == 15) m = 0;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_bias) << 3) | static_cast<uint8_t>(m));
}

float f8_e4m3fn_to_fp32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint8_t e = (b >> 3) & 0x0fu;
    const uint8_t m = b & 0x07u;
    if (e == 0u) return sign * std::ldexp(static_cast<float>(m), -9);
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
}

bool encode_kv_buffer(ggml_type t,
                      const std::vector<float>& src_f32,
                      int64_t nrows,
                      int64_t d,
                      std::vector<uint8_t>& out_bytes,
                      std::vector<float>& out_deq,
                      std::string& why_skip) {
    if (t == GGML_TYPE_COUNT) {
        why_skip = "type unavailable in linked ggml";
        return false;
    }
    const int64_t blck = ggml_blck_size(t);
    if (blck <= 0 || (d % blck) != 0) {
        why_skip = "head_dim not divisible by block size";
        return false;
    }
    const size_t row_bytes = ggml_row_size(t, d);
    const size_t total_elems = static_cast<size_t>(nrows) * static_cast<size_t>(d);
    if (src_f32.size() != total_elems || row_bytes == 0u) {
        why_skip = "bad buffer dimensions";
        return false;
    }
    out_bytes.assign(static_cast<size_t>(nrows) * row_bytes, 0u);
    out_deq.assign(total_elems, 0.0f);

    const ggml_type_traits* tr = ggml_get_type_traits(t);
    const bool is_f8 = (ggml_type_name(t) && std::strcmp(ggml_type_name(t), "f8_e4m3") == 0);

    if (t == GGML_TYPE_F32) {
        std::memcpy(out_bytes.data(), src_f32.data(), total_elems * sizeof(float));
        out_deq = src_f32;
        return true;
    }
    if (t == GGML_TYPE_F16) {
        auto* dst = reinterpret_cast<ggml_fp16_t*>(out_bytes.data());
        for (size_t i = 0; i < total_elems; ++i) {
            dst[i] = ggml_fp32_to_fp16(src_f32[i]);
            out_deq[i] = ggml_fp16_to_fp32(dst[i]);
        }
        return true;
    }
    if (t == GGML_TYPE_BF16) {
        auto* dst = reinterpret_cast<ggml_bf16_t*>(out_bytes.data());
        for (size_t i = 0; i < total_elems; ++i) {
            dst[i] = ggml_fp32_to_bf16(src_f32[i]);
            out_deq[i] = ggml_bf16_to_fp32(dst[i]);
        }
        return true;
    }

    if (tr && tr->from_float_ref && tr->to_float) {
        for (int64_t r = 0; r < nrows; ++r) {
            const float* sp = src_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(d);
            uint8_t* dp = out_bytes.data() + static_cast<size_t>(r) * row_bytes;
            float* qp = out_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(d);
            tr->from_float_ref(sp, dp, d);
            tr->to_float(dp, qp, d);
        }
        return true;
    }
    if (is_f8 && tr && tr->type_size == 1u && blck == 1) {
        for (size_t i = 0; i < total_elems; ++i) {
            const uint8_t b = fp32_to_f8_e4m3fn(src_f32[i]);
            out_bytes[i] = b;
            out_deq[i] = tr->to_float ? 0.0f : f8_e4m3fn_to_fp32(b);
        }
        if (tr->to_float) {
            tr->to_float(out_bytes.data(), out_deq.data(), static_cast<int64_t>(total_elems));
        }
        return true;
    }
    if (ggml_is_quantized(t) && tr && tr->to_float) {
        const size_t wrote = ggml_quantize_chunk(t, src_f32.data(), out_bytes.data(), 0, nrows, d, nullptr);
        if (wrote != out_bytes.size()) {
            why_skip = "ggml_quantize_chunk size mismatch";
            return false;
        }
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* dp = out_bytes.data() + static_cast<size_t>(r) * row_bytes;
            float* qp = out_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(d);
            tr->to_float(dp, qp, d);
        }
        return true;
    }
    why_skip = "missing quantize/to_float callbacks";
    return false;
}

std::vector<float> compute_fa_ref(const FaCase& c,
                                  const std::vector<float>& q,
                                  const std::vector<float>& k_deq,
                                  const std::vector<float>& v_deq,
                                  const std::vector<uint16_t>* mask_f16,
                                  const std::vector<int32_t>* kv_rows,
                                  const std::vector<int32_t>* sparse_idx,
                                  const std::vector<float>* sinks,
                                  const std::vector<float>* gate_in) {
    const int64_t dk = c.dk;
    const int64_t dv = c.dv;
    const int64_t n_q = c.n_q;
    const int64_t n_h = c.n_h;
    const int64_t n_hkv = c.n_hkv;
    const int64_t n_cols = c.n_cols;
    const int64_t n_rows_buf = c.n_rows_buf > 0 ? c.n_rows_buf : n_cols;
    const int64_t n_batch = c.n_batch;
    const int64_t rk2 = n_h / n_hkv;

    float scale = 1.0f / std::sqrt(static_cast<float>(dk));
    if (c.logit_softcap != 0.0f) scale /= c.logit_softcap;

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(n_h))));
    const float m0 = std::pow(2.0f, -c.max_bias / static_cast<float>(n_head_log2));
    const float m1 = std::pow(2.0f, -(c.max_bias * 0.5f) / static_cast<float>(n_head_log2));

    std::vector<float> out(static_cast<size_t>(dv * n_h * n_q * n_batch), 0.0f);
    std::vector<float> acc(static_cast<size_t>(dv), 0.0f);

    for (int64_t ib = 0; ib < n_batch; ++ib) {
        const int64_t k_b = c.use_kv_rows ? 0 : ib;
        for (int64_t iq = 0; iq < n_q; ++iq) {
            for (int64_t h = 0; h < n_h; ++h) {
                const int64_t hkv = h / rk2;
                const float slope = (c.max_bias > 0.0f)
                    ? ((static_cast<uint32_t>(h) < n_head_log2)
                        ? std::pow(m0, static_cast<float>(h + 1))
                        : std::pow(m1, static_cast<float>(2 * (h - static_cast<int64_t>(n_head_log2)) + 1)))
                    : 1.0f;

                const float* qp = q.data() + ((ib * n_h + h) * n_q + iq) * dk;
                std::fill(acc.begin(), acc.end(), 0.0f);
                double m_val = -std::numeric_limits<double>::infinity();
                double s_sum = 0.0;

                auto attend_col = [&](int64_t ic) {
                    float mv = 0.0f;
                    if (mask_f16) {
                        const uint16_t mh = (*mask_f16)[static_cast<size_t>(iq * n_cols + ic)];
                        const ggml_fp16_t h16 = static_cast<ggml_fp16_t>(mh);
                        mv = slope * ggml_fp16_to_fp32(h16);
                        if (mv == -std::numeric_limits<float>::infinity()) return;
                    }
                    const int64_t ik1 = kv_rows ? (*kv_rows)[static_cast<size_t>(ib * n_cols + ic)] : ic;
                    if (ik1 < 0 || ik1 >= n_rows_buf) return;
                    const float* kp = k_deq.data() + ((k_b * n_hkv + hkv) * n_rows_buf + ik1) * dk;
                    const float* vp = v_deq.data() + ((k_b * n_hkv + hkv) * n_rows_buf + ik1) * dv;

                    double dot = 0.0;
                    for (int64_t d = 0; d < dk; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                    double sc = dot * static_cast<double>(scale);
                    if (c.logit_softcap != 0.0f) sc = static_cast<double>(c.logit_softcap) * std::tanh(sc);
                    sc += static_cast<double>(mv);

                    double ms = 1.0, vs = 1.0;
                    if (sc > m_val) {
                        ms = std::exp(m_val - sc);
                        m_val = sc;
                        for (int64_t d = 0; d < dv; ++d) acc[static_cast<size_t>(d)] = static_cast<float>(acc[static_cast<size_t>(d)] * ms);
                    } else {
                        vs = std::exp(sc - m_val);
                    }
                    for (int64_t d = 0; d < dv; ++d) acc[static_cast<size_t>(d)] += static_cast<float>(vs * vp[d]);
                    s_sum = s_sum * ms + vs;
                };

                if (sparse_idx) {
                    const int64_t k_top = c.sparse_top_k;
                    for (int64_t j = 0; j < k_top; ++j) {
                        const int64_t ic = (*sparse_idx)[static_cast<size_t>(iq * k_top + j)];
                        if (ic >= 0 && ic < n_cols) attend_col(ic);
                    }
                } else {
                    for (int64_t ic = 0; ic < n_cols; ++ic) attend_col(ic);
                }

                if (sinks) {
                    const double sv = static_cast<double>((*sinks)[static_cast<size_t>(h)]);
                    double ms = 1.0, vs = 1.0;
                    if (sv > m_val) {
                        ms = std::exp(m_val - sv);
                        m_val = sv;
                        for (int64_t d = 0; d < dv; ++d) acc[static_cast<size_t>(d)] = static_cast<float>(acc[static_cast<size_t>(d)] * ms);
                    } else {
                        vs = std::exp(sv - m_val);
                    }
                    s_sum = s_sum * ms + vs;
                }

                const float inv_s = (s_sum > 0.0) ? static_cast<float>(1.0 / s_sum) : 0.0f;
                const size_t out_off = static_cast<size_t>(((ib * n_q + iq) * n_h + h) * dv);
                for (int64_t d = 0; d < dv; ++d) {
                    float val = acc[static_cast<size_t>(d)] * inv_s;
                    if (gate_in && c.gate != GateKind::None) {
                        const float gv = (*gate_in)[out_off + static_cast<size_t>(d)];
                        const float sig = 1.0f / (1.0f + std::exp(-gv));
                        const float act = (c.gate == GateKind::Sigmoid) ? sig : (gv * sig);
                        val *= act;
                    }
                    out[out_off + static_cast<size_t>(d)] = val;
                }
            }
        }
    }
    return out;
}

Metrics compare_outputs(const std::vector<float>& got, const std::vector<float>& ref) {
    Metrics m;
    if (got.size() != ref.size() || got.empty()) {
        m.finite = false;
        m.cos_sim = 0.0;
        return m;
    }
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = got[i];
        const double b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            m.finite = false;
            return m;
        }
        const double d = std::fabs(a - b);
        m.max_abs = std::max(m.max_abs, d);
        const double denom = std::max(std::fabs(b), 1e-4);
        m.max_rel = std::max(m.max_rel, d / denom);
        dot += a * b;
        ng += a * a;
        nr += b * b;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    m.cos_sim = (den > 1e-24) ? (dot / den) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    return m;
}

struct InputBind {
    ggml_tensor* t = nullptr;
    const void*  data = nullptr;
    size_t       bytes = 0;
};

bool run_kfd_case(ggml_backend_t kfd_be,
                  ggml_backend_dev_t kfd_dev,
                  const FaCase& c,
                  const std::vector<float>& q,
                  const std::vector<uint8_t>& k_bytes,
                  const std::vector<uint8_t>& v_bytes,
                  const std::vector<uint16_t>* mask_f16,
                  const std::vector<int32_t>* kv_rows,
                  const std::vector<float>* sparse_scores,
                  const std::vector<float>* sinks,
                  const std::vector<float>* gate_in,
                  int iters,
                  std::vector<float>& out,
                  double& avg_ms,
                  std::string& skip_or_err,
                  bool& is_skip) {
    is_skip = false;
    const int64_t n_rows_buf = c.n_rows_buf > 0 ? c.n_rows_buf : c.n_cols;
    const int64_t kv_batch = c.use_kv_rows ? 1 : c.n_batch;

    // Metadata arena sized generously for tensors + ggml_cgraph (no_alloc = true).
    const size_t meta_bytes = std::max<size_t>(2u * 1024u * 1024u, ggml_tensor_overhead() * 64u + ggml_graph_overhead());
    ggml_init_params gp{meta_bytes, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    if (!ctx) {
        skip_or_err = "ggml_init failed";
        return false;
    }

    std::vector<InputBind> binds;
    ggml_tensor* tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dk, c.n_q, c.n_h, c.n_batch);
    ggml_tensor* tk = ggml_new_tensor_4d(ctx, c.kt, c.dk, n_rows_buf, c.n_hkv, kv_batch);
    ggml_tensor* tv = ggml_new_tensor_4d(ctx, c.vt, c.dv, n_rows_buf, c.n_hkv, kv_batch);
    binds.push_back({tq, q.data(), q.size() * sizeof(float)});
    binds.push_back({tk, k_bytes.data(), k_bytes.size()});
    binds.push_back({tv, v_bytes.data(), v_bytes.size()});

    ggml_tensor* tm = nullptr;
    if (mask_f16) {
        ggml_tensor* tbase = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_cols, c.n_q, 1, 1);
        binds.push_back({tbase, mask_f16->data(), mask_f16->size() * sizeof(uint16_t)});
        if (c.use_fa_sparse && sparse_scores) {
            ggml_tensor* ts = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.n_cols, c.n_q, 1, 1);
            binds.push_back({ts, sparse_scores->data(), sparse_scores->size() * sizeof(float)});
            ggml_tensor* tk_idx = ggml_top_k(ctx, ts, static_cast<int>(c.sparse_top_k));
            tm = ggml_top_k_mask(ctx, tbase, tk_idx, nullptr, nullptr, nullptr);
        } else {
            tm = tbase;
        }
    }

    ggml_tensor* trows = nullptr;
    ggml_tensor* fa = nullptr;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.dk));
    if (c.use_kv_rows && kv_rows) {
        trows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_cols, c.n_batch);
        binds.push_back({trows, kv_rows->data(), kv_rows->size() * sizeof(int32_t)});
        fa = ggml_flash_attn_ext_rows(ctx, tq, tk, tv, tm, trows, scale, c.max_bias, c.logit_softcap);
    } else {
        fa = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, scale, c.max_bias, c.logit_softcap);
    }

    if (sinks) {
        ggml_tensor* tsink = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_h);
        binds.push_back({tsink, sinks->data(), sinks->size() * sizeof(float)});
        // Keep ggml_flash_attn_ext_add_sinks for compatibility with older llama.cpp trees.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        ggml_flash_attn_ext_add_sinks(fa, tsink);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
    }

    ggml_tensor* dst = fa;
    if (gate_in && c.gate != GateKind::None) {
        ggml_tensor* tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dv, c.n_h, c.n_q, c.n_batch);
        binds.push_back({tg, gate_in->data(), gate_in->size() * sizeof(float)});
        ggml_tensor* ga = (c.gate == GateKind::Sigmoid) ? ggml_sigmoid(ctx, tg) : ggml_silu(ctx, tg);
        dst = ggml_mul(ctx, fa, ga);
    }

    if (!ggml_backend_dev_supports_op(kfd_dev, fa)) {
        is_skip = true;
        skip_or_err = "KFD0 supports_op=false for this K/V combo";
        ggml_free(ctx);
        return false;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, kfd_be);
    if (!buf) {
        skip_or_err = "ggml_backend_alloc_ctx_tensors failed";
        ggml_free(ctx);
        return false;
    }
    for (const auto& b : binds) {
        ggml_backend_tensor_set(b.t, b.data, 0, b.bytes);
    }

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);

    // Warmup 1 pass.
    if (ggml_backend_graph_compute(kfd_be, graph) != GGML_STATUS_SUCCESS) {
        skip_or_err = "ggml_backend_graph_compute failed";
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_synchronize(kfd_be);

    const int n_it = std::max(1, iters);
    const auto t0 = Clock::now();
    for (int i = 0; i < n_it; ++i) {
        if (ggml_backend_graph_compute(kfd_be, graph) != GGML_STATUS_SUCCESS) {
            skip_or_err = "ggml_backend_graph_compute failed (timed)";
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
    }
    ggml_backend_synchronize(kfd_be);
    const auto t1 = Clock::now();
    avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(n_it);

    out.resize(static_cast<size_t>(ggml_nelements(dst)));
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

std::vector<FaCase> build_suite(int tier_mode) {
    std::vector<FaCase> cases;
    const ggml_type t_f32    = GGML_TYPE_F32;
    const ggml_type t_f16    = GGML_TYPE_F16;
    const ggml_type t_bf16   = find_ggml_type_by_name("bf16");
    const ggml_type t_q8_0   = GGML_TYPE_Q8_0;
    const ggml_type t_q4_0   = GGML_TYPE_Q4_0;
    const ggml_type t_q4_1   = find_ggml_type_by_name("q4_1");
    const ggml_type t_q5_0   = find_ggml_type_by_name("q5_0");
    const ggml_type t_q5_1   = find_ggml_type_by_name("q5_1");
    const ggml_type t_iq4_nl = find_ggml_type_by_name("iq4_nl");
    const ggml_type t_f8     = find_ggml_type_by_name("f8_e4m3");

    auto add_12 = [&](const char* kvs, ggml_type kvt, int64_t d, int64_t gqa, int64_t nq, int64_t nc,
                      int tier, bool causal, bool sinks, bool kvr, GateKind gate,
                      float max_bias = 0.0f, float softcap = 0.0f,
                      bool fa_sparse = false, int64_t sp_k = 32) {
        FaCase c;
        c.tier = tier;
        c.kt = kvt;
        c.vt = kvt;
        c.dk = d;
        c.dv = d;
        c.n_q = nq;
        c.n_hkv = (gqa == 1) ? 2 : 1;
        c.n_h = c.n_hkv * gqa;
        c.n_cols = nc;
        c.n_rows_buf = kvr ? (nc + 19) : nc;
        c.causal_mask = causal || kvr || fa_sparse;
        c.use_sinks = sinks;
        c.use_kv_rows = kvr;
        c.use_fa_sparse = fa_sparse;
        c.sparse_top_k = sp_k;
        c.gate = gate;
        c.max_bias = max_bias;
        c.logit_softcap = softcap;
        const bool is_q4 = (kvt == GGML_TYPE_Q4_0);
        c.tol_abs = (kvt == GGML_TYPE_F16) ? 3e-3f : (is_q4 ? 6e-3f : 4e-3f);
        c.tol_rel = (kvt == GGML_TYPE_F16) ? 5e-2f : 1e-1f;
        c.tol_cos = (kvt == GGML_TYPE_F16) ? 0.9999f : 0.9995f;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "t%d_%s_d%lld_gqa%lld_q%lld_kv%lld%s%s%s%s%s%s%s",
                      tier, kvs,
                      static_cast<long long>(d), static_cast<long long>(gqa),
                      static_cast<long long>(nq), static_cast<long long>(nc),
                      causal ? "_msk" : "",
                      sinks ? "_snk" : "",
                      kvr ? "_kvr" : "",
                      gate == GateKind::Sigmoid ? "_gsig" : (gate == GateKind::Silu ? "_gsil" : ""),
                      max_bias > 0.0f ? "_alibi" : "",
                      softcap > 0.0f ? "_cap" : "",
                      fa_sparse ? "_sp" : "");
        c.name = buf;
        cases.push_back(std::move(c));
    };

    if (tier_mode == 12 || tier_mode == 0) {
        const struct { const char* s; ggml_type t; } kv12[3] = {
            {"f16", t_f16}, {"q8_0", t_q8_0}, {"q4_0", t_q4_0},
        };
        // Core grid: d in {64,128,256,512}, GQA in {1,3,4,8,16}, n_q in {1,4,8,64}, n_cols in {33,257,1025,2048}.
        for (const auto& kv : kv12) {
            for (int64_t d : {64, 128, 256, 512}) {
                const int t_lvl = (d == 512) ? 1 : 2;
                // Decode + multi-token across all GQA & split-KV boundaries.
                for (int64_t gqa : {1, 3, 4, 8, 16}) {
                    add_12(kv.s, kv.t, d, gqa, 1, 257, t_lvl, true, false, false, GateKind::None);
                }
                for (int64_t nc : {33, 257, 1025, 2048}) {
                    add_12(kv.s, kv.t, d, 8, 1, nc, t_lvl, true, false, false, GateKind::None);
                }
                for (int64_t nq : {4, 8, 64}) {
                    const int64_t nc = (nq == 64 && d == 512) ? 1025 : 257;
                    add_12(kv.s, kv.t, d, 4, nq, nc, t_lvl, true, false, false, GateKind::None);
                }
                // Extra long prefill check (d=256/128/64 at n_q=64, n_cols=2048).
                if (d != 512) {
                    add_12(kv.s, kv.t, d, 4, 64, 2048, 2, true, false, false, GateKind::None);
                }
                // Orthogonal feature flags per (kv, d).
                add_12(kv.s, kv.t, d, 8, 1, 1025, t_lvl, true, true,  false, GateKind::None);
                add_12(kv.s, kv.t, d, 8, 1, 257,  t_lvl, true, false, true,  GateKind::None);
                add_12(kv.s, kv.t, d, 4, 8, 257,  t_lvl, true, false, false, GateKind::Sigmoid);
                add_12(kv.s, kv.t, d, 4, 1, 1025, t_lvl, true, false, false, GateKind::Silu);
                add_12(kv.s, kv.t, d, 4, 4, 257,  t_lvl, true, false, false, GateKind::None, 8.0f, 0.0f);
                add_12(kv.s, kv.t, d, 4, 4, 257,  t_lvl, true, false, false, GateKind::None, 0.0f, 30.0f);
                if (d == 256) {
                    add_12(kv.s, kv.t, d, 8, 16, 256, 2, true, false, false, GateKind::None, 0.0f, 0.0f, true, 32);
                    add_12(kv.s, kv.t, d, 8, 64, 512, 2, true, false, false, GateKind::None, 0.0f, 0.0f, true, 64);
                }
            }
        }
    }

    if (tier_mode == 3 || tier_mode == 0) {
        auto add_t3 = [&](const char* label, ggml_type kt, ggml_type vt, int64_t d, int64_t gqa,
                          int64_t nq, int64_t nc, bool causal, bool sinks, bool kvr,
                          GateKind gate = GateKind::None) {
            FaCase c;
            c.tier = 3;
            c.kt = kt;
            c.vt = vt;
            c.dk = d;
            c.dv = d;
            c.n_q = nq;
            c.n_hkv = (gqa == 1) ? 2 : 1;
            c.n_h = c.n_hkv * gqa;
            c.n_cols = nc;
            c.n_rows_buf = kvr ? (nc + 19) : nc;
            c.causal_mask = causal || kvr;
            c.use_sinks = sinks;
            c.use_kv_rows = kvr;
            c.gate = gate;
            const bool has_f8 = (kt != GGML_TYPE_COUNT && ggml_type_name(kt) && std::strcmp(ggml_type_name(kt), "f8_e4m3") == 0) ||
                                (vt != GGML_TYPE_COUNT && ggml_type_name(vt) && std::strcmp(ggml_type_name(vt), "f8_e4m3") == 0);
            c.tol_abs = has_f8 ? 1.5e-2f : 8e-3f;
            c.tol_rel = has_f8 ? 2e-1f : 1e-1f;
            c.tol_cos = has_f8 ? 0.998f : 0.999f;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "t3_%s_d%lld_gqa%lld_q%lld_kv%lld%s%s%s",
                          label, static_cast<long long>(d), static_cast<long long>(gqa),
                          static_cast<long long>(nq), static_cast<long long>(nc),
                          causal ? "_msk" : "", sinks ? "_snk" : "", kvr ? "_kvr" : "");
            c.name = buf;
            cases.push_back(std::move(c));
        };

        const struct { const char* s; ggml_type t; } homo[] = {
            {"f32", t_f32}, {"bf16", t_bf16}, {"q4_1", t_q4_1},
            {"q5_0", t_q5_0}, {"q5_1", t_q5_1}, {"iq4_nl", t_iq4_nl}, {"f8_e4m3", t_f8},
        };
        for (const auto& h : homo) {
            for (int64_t d : {64, 128, 256, 512}) {
                for (int64_t nq : {1, 8, 64}) {
                    const int64_t nc = (nq == 1) ? 1025 : ((nq == 8) ? 257 : 33);
                    add_t3(h.s, h.t, h.t, d, 4, nq, nc, true, false, false);
                }
            }
            add_t3(h.s, h.t, h.t, 128, 8, 1, 257, true, true, false);
            add_t3(h.s, h.t, h.t, 128, 4, 4, 257, true, false, true);
        }

        const struct { const char* s; ggml_type kt; ggml_type vt; } mixed[] = {
            {"q8_0_q4_0",   t_q8_0, t_q4_0},
            {"f16_q4_0",    t_f16,  t_q4_0},
            {"q5_1_iq4_nl", t_q5_1, t_iq4_nl},
            {"f32_q8_0",    t_f32,  t_q8_0},
            {"q4_1_q5_0",   t_q4_1, t_q5_0},
            {"bf16_q8_0",   t_bf16, t_q8_0},
        };
        for (const auto& m : mixed) {
            for (int64_t d : {64, 128, 256, 512}) {
                for (int64_t nq : {1, 8, 64}) {
                    const int64_t nc = (nq == 1) ? 1025 : ((nq == 8) ? 257 : 33);
                    add_t3(m.s, m.kt, m.vt, d, 4, nq, nc, true, false, false);
                }
            }
            add_t3(m.s, m.kt, m.vt, 256, 8, 1, 257, true, true, true);
        }

        // Non-multiple-of-32 head_dim sanity for unquantized anykv path (blck_size == 1).
        add_t3("f32_f16_d80", t_f32, t_f16, 80, 4, 1, 257, true, false, false);
        add_t3("f16_bf16_d80", t_f16, t_bf16, 80, 4, 8, 257, true, false, false);
    }

    if (tier_mode == 4) {
        auto add_dyn = [&](const char* label, ggml_type kt, ggml_type vt, int64_t dk, int64_t dv,
                           int64_t gqa, int64_t nq, int64_t nc, bool causal, bool sinks, bool kvr,
                           GateKind gate = GateKind::None) {
            FaCase c;
            c.tier = 4;
            c.kt = kt;
            c.vt = vt;
            c.dk = dk;
            c.dv = dv;
            c.n_q = nq;
            c.n_hkv = (gqa == 1) ? 2 : 1;
            c.n_h = c.n_hkv * gqa;
            c.n_cols = nc;
            c.n_rows_buf = kvr ? (nc + 19) : nc;
            c.causal_mask = causal || kvr;
            c.use_sinks = sinks;
            c.use_kv_rows = kvr;
            c.gate = gate;
            const bool is_f16 = (kt == GGML_TYPE_F16 && vt == GGML_TYPE_F16);
            const bool is_q8  = (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0);
            c.tol_abs = is_f16 ? 4e-3f : (is_q8 ? 5e-3f : 8e-3f);
            c.tol_rel = is_f16 ? 5e-2f : 1e-1f;
            c.tol_cos = is_f16 ? 0.9999f : (is_q8 ? 0.9995f : 0.999f);
            char dbuf[32];
            if (dk == dv) std::snprintf(dbuf, sizeof(dbuf), "d%lld", static_cast<long long>(dk));
            else std::snprintf(dbuf, sizeof(dbuf), "dk%llddv%lld", static_cast<long long>(dk), static_cast<long long>(dv));
            char buf[160];
            std::snprintf(buf, sizeof(buf), "dyn_%s_%s_gqa%lld_q%lld_kv%lld%s%s%s%s",
                          label, dbuf, static_cast<long long>(gqa),
                          static_cast<long long>(nq), static_cast<long long>(nc),
                          causal ? "_msk" : "", sinks ? "_snk" : "", kvr ? "_kvr" : "",
                          gate == GateKind::Sigmoid ? "_gsig" : (gate == GateKind::Silu ? "_gsil" : ""));
            c.name = buf;
            cases.push_back(std::move(c));
        };

        // MLA shape: dk=576, dv=512 (Hy4.1-flash / DeepSeek).
        const struct { const char* s; ggml_type kt; ggml_type vt; } mla_kv[] = {
            {"f16",       t_f16,    t_f16},
            {"q8_0",      t_q8_0,   t_q8_0},
            {"q4_0",      t_q4_0,   t_q4_0},
            {"q4_1",      t_q4_1,   t_q4_1},
            {"iq4_nl",    t_iq4_nl, t_iq4_nl},
            {"bf16",      t_bf16,   t_bf16},
            {"q8_0_q4_0", t_q8_0,   t_q4_0},
        };
        for (const auto& kv : mla_kv) {
            for (int64_t gqa : {1, 4, 8}) {
                add_dyn(kv.s, kv.kt, kv.vt, 576, 512, gqa, 1, 257, true, false, false);
            }
            for (int64_t nc : {33, 1025}) {
                add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 1, nc, true, false, false);
            }
            for (int64_t nq : {8, 64}) {
                add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, nq, 257, true, false, false);
            }
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 8, 8,  1025, true, false, false);
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 64, 1025, true, false, false);
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 1,  257,  true, true,  false);
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 1,  257,  true, false, true);
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 8,  257,  true, false, false, GateKind::Sigmoid);
            add_dyn(kv.s, kv.kt, kv.vt, 576, 512, 4, 1,  1025, true, false, false, GateKind::Silu);
        }

        // Large symmetric shapes: dk=dv=768 and dk=dv=1024 (SKIP loudly if supports_op=false).
        const struct { const char* s; ggml_type kt; ggml_type vt; } d768_kv[] = {
            {"f16",       t_f16,  t_f16},
            {"q8_0",      t_q8_0, t_q8_0},
            {"q4_0",      t_q4_0, t_q4_0},
            {"q8_0_q4_0", t_q8_0, t_q4_0},
        };
        for (const auto& kv : d768_kv) {
            for (int64_t nq : {1, 64}) {
                add_dyn(kv.s, kv.kt, kv.vt, 768, 768, 4, nq, 257, true, false, false);
            }
        }
        const struct { const char* s; ggml_type kt; ggml_type vt; } d1024_kv[] = {
            {"f16",  t_f16,  t_f16},
            {"q8_0", t_q8_0, t_q8_0},
        };
        for (const auto& kv : d1024_kv) {
            for (int64_t nq : {1, 64}) {
                add_dyn(kv.s, kv.kt, kv.vt, 1024, 1024, 4, nq, 257, true, false, false);
            }
        }
    }

    return cases;
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --backend <path>   Explicit libggml-kfd.so path (or GGML_BACKEND_PATH env)\n"
        "  --tier <12|3|all|dyn> Select KV tier suite (default: all = 12+3; dyn = dk/dv>512)\n"
        "  --filter <substr>  Run only cases whose name contains substr\n"
        "  --iters <N>        Timed iterations per case after 1 warmup (default: 3)\n"
        "  --strict           Exit non-zero on any FAIL (default: true; --no-strict disables)\n"
        "  --no-strict        Always exit 0 after printing report\n",
        argv0);
}

} // namespace

int main(int argc, char** argv) {
    std::string be_path;
    int tier_mode = 0; // 0 = all (12+3), 12 = tier 1+2, 3 = tier 3, 4 = dyn (dk/dv>512)
    std::string filter;
    int iters = 3;
    bool strict = true;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %.*s\n", static_cast<int>(arg.size()), arg.data());
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--backend") be_path = need();
        else if (arg == "--tier") {
            const std::string_view v = need();
            if (v == "12" || v == "1" || v == "2") tier_mode = 12;
            else if (v == "3") tier_mode = 3;
            else if (v == "dyn") tier_mode = 4;
            else if (v == "all") tier_mode = 0;
            else {
                std::fprintf(stderr, "invalid --tier: %.*s\n", static_cast<int>(v.size()), v.data());
                return 2;
            }
        } else if (arg == "--filter") filter = need();
        else if (arg == "--iters") iters = std::max(1, std::atoi(need()));
        else if (arg == "--strict") strict = true;
        else if (arg == "--no-strict") strict = false;
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "unknown arg: %.*s\n", static_cast<int>(arg.size()), arg.data());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (be_path.empty()) {
        if (const char* env = std::getenv("GGML_BACKEND_PATH")) be_path = env;
    }
    if (be_path.empty()) be_path = "libggml-kfd.so";

    ggml_backend_reg_t reg = ggml_backend_load(be_path.c_str());
    if (!reg) {
        std::fprintf(stderr, "failed to load KFD backend: %s\n", be_path.c_str());
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("KFD0");
    if (!dev) {
        std::fprintf(stderr, "KFD0 device not found\n");
        ggml_backend_unload(reg);
        return 1;
    }
    ggml_backend_t kfd_be = ggml_backend_dev_init(dev, nullptr);
    if (!kfd_be) {
        std::fprintf(stderr, "failed to init KFD0 backend\n");
        ggml_backend_unload(reg);
        return 1;
    }

    const auto suite = build_suite(tier_mode);
    int n_pass = 0, n_fail = 0, n_skip = 0;

    std::printf("%-48s  %-6s  %9s  %9s  %10s  %8s\n",
                "case", "status", "max_abs", "max_rel", "cos", "ms");
    for (const auto& c : suite) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;

        const int64_t n_rows_buf = c.n_rows_buf > 0 ? c.n_rows_buf : c.n_cols;
        const int64_t kv_batch = c.use_kv_rows ? 1 : c.n_batch;

        const auto q = make_floats(static_cast<size_t>(c.dk * c.n_q * c.n_h * c.n_batch), 11u, 0.35f);
        const auto k_src = make_floats(static_cast<size_t>(c.dk * n_rows_buf * c.n_hkv * kv_batch), 23u, 0.35f);
        const auto v_src = make_floats(static_cast<size_t>(c.dv * n_rows_buf * c.n_hkv * kv_batch), 37u, 0.35f);

        std::vector<uint8_t> k_bytes, v_bytes;
        std::vector<float> k_deq, v_deq;
        std::string reason;
        if (!encode_kv_buffer(c.kt, k_src, n_rows_buf * c.n_hkv * kv_batch, c.dk, k_bytes, k_deq, reason) ||
            !encode_kv_buffer(c.vt, v_src, n_rows_buf * c.n_hkv * kv_batch, c.dv, v_bytes, v_deq, reason)) {
            std::printf("%-48s  %-6s  %s\n", c.name.c_str(), "SKIP", reason.c_str());
            ++n_skip;
            continue;
        }

        std::vector<uint16_t> mask_f16;
        if (c.causal_mask) {
            mask_f16.resize(static_cast<size_t>(c.n_cols * c.n_q));
            for (int64_t iq = 0; iq < c.n_q; ++iq) {
                const int64_t allow_hi = (c.n_cols - c.n_q) + iq;
                for (int64_t ic = 0; ic < c.n_cols; ++ic) {
                    const bool ok = (ic == 0) || (ic <= allow_hi);
                    mask_f16[static_cast<size_t>(iq * c.n_cols + ic)] =
                        static_cast<uint16_t>(ggml_fp32_to_fp16(ok ? 0.0f : -std::numeric_limits<float>::infinity()));
                }
            }
        }

        std::vector<int32_t> kv_rows;
        if (c.use_kv_rows) {
            kv_rows.resize(static_cast<size_t>(c.n_cols * c.n_batch));
            for (int64_t ib = 0; ib < c.n_batch; ++ib) {
                for (int64_t ic = 0; ic < c.n_cols; ++ic) {
                    // Non-contiguous + duplicate index test; keep all rows valid in [0, n_rows_buf).
                    const int64_t src_r = (ic == 0) ? 0 : ((ic * 7 + ib * 3 + 5) % n_rows_buf);
                    kv_rows[static_cast<size_t>(ib * c.n_cols + ic)] = static_cast<int32_t>(src_r);
                }
            }
        }

        std::vector<float> sparse_scores;
        std::vector<int32_t> sparse_idx;
        if (c.use_fa_sparse) {
            sparse_scores.resize(static_cast<size_t>(c.n_cols * c.n_q));
            sparse_idx.resize(static_cast<size_t>(c.sparse_top_k * c.n_q));
            for (int64_t iq = 0; iq < c.n_q; ++iq) {
                std::vector<std::pair<float, int32_t>> ranked;
                ranked.reserve(static_cast<size_t>(c.n_cols));
                for (int64_t ic = 0; ic < c.n_cols; ++ic) {
                    // Strictly distinct deterministic scores so top_k picks are unique.
                    const float sc = (ic == 0) ? 100.0f : det_val(static_cast<uint64_t>(iq * c.n_cols + ic), 91u, 1.0f);
                    sparse_scores[static_cast<size_t>(iq * c.n_cols + ic)] = sc;
                    ranked.emplace_back(sc, static_cast<int32_t>(ic));
                }
                std::partial_sort(ranked.begin(), ranked.begin() + c.sparse_top_k, ranked.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int64_t j = 0; j < c.sparse_top_k; ++j) {
                    sparse_idx[static_cast<size_t>(iq * c.sparse_top_k + j)] = ranked[static_cast<size_t>(j)].second;
                }
            }
        }

        std::vector<float> sinks;
        if (c.use_sinks) {
            sinks.resize(static_cast<size_t>(c.n_h));
            for (int64_t h = 0; h < c.n_h; ++h) sinks[static_cast<size_t>(h)] = -0.5f + 0.25f * static_cast<float>(h % 6);
        }

        std::vector<float> gate_in;
        if (c.gate != GateKind::None) {
            gate_in = make_floats(static_cast<size_t>(c.dv * c.n_h * c.n_q * c.n_batch), 53u, 1.25f);
        }

        std::vector<float> got;
        double avg_ms = 0.0;
        bool is_skip = false;
        if (!run_kfd_case(kfd_be, dev, c, q, k_bytes, v_bytes,
                          c.causal_mask ? &mask_f16 : nullptr,
                          c.use_kv_rows ? &kv_rows : nullptr,
                          c.use_fa_sparse ? &sparse_scores : nullptr,
                          c.use_sinks ? &sinks : nullptr,
                          c.gate != GateKind::None ? &gate_in : nullptr,
                          iters, got, avg_ms, reason, is_skip)) {
            if (is_skip) {
                std::printf("%-48s  %-6s  %s\n", c.name.c_str(), "SKIP", reason.c_str());
                ++n_skip;
            } else {
                std::printf("%-48s  %-6s  %s\n", c.name.c_str(), "FAIL", reason.c_str());
                ++n_fail;
            }
            continue;
        }

        const auto ref = compute_fa_ref(c, q, k_deq, v_deq,
                                        c.causal_mask ? &mask_f16 : nullptr,
                                        c.use_kv_rows ? &kv_rows : nullptr,
                                        c.use_fa_sparse ? &sparse_idx : nullptr,
                                        c.use_sinks ? &sinks : nullptr,
                                        c.gate != GateKind::None ? &gate_in : nullptr);
        const Metrics met = compare_outputs(got, ref);
        const bool pass = met.finite && met.max_abs <= c.tol_abs && met.cos_sim >= c.tol_cos &&
                          (met.max_rel <= c.tol_rel || met.max_abs <= c.tol_abs * 0.5);
        std::printf("%-48s  %-6s  %9.3e  %9.3e  %10.7f  %8.3f\n",
                    c.name.c_str(), pass ? "PASS" : "FAIL",
                    met.max_abs, met.max_rel, met.cos_sim, avg_ms);
        if (pass) ++n_pass;
        else ++n_fail;
    }

    ggml_backend_free(kfd_be);
    ggml_backend_unload(reg);

    std::printf("SUMMARY: pass=%d fail=%d skip=%d\n", n_pass, n_fail, n_skip);
    return (strict && n_fail > 0) ? 1 : 0;
}
