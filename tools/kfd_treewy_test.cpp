// Standalone GPU/CPU parity test for TreeWY Gated DeltaNet kernels:
//   - k_gdn_tree_wy_verify (40 args / 272 B)
//   - k_gdn_tree_commit    (13 args /  80 B)
// Zero llama.h / ggml dependencies. Build & run on gfx1151:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc tools/kfd_treewy_test.cpp src/kfd_runtime.cpp -lpthread -ldl -o /tmp/kfd_treewy_test
//   /tmp/kfd_treewy_test <path-to-kfd_kernels_ssm_gdn.hsaco>

#include "kfd_kernel_abi.h"
#include "kfd_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kD = 128u;
constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kMaxOTol = 1e-6f;
constexpr float kMaxSTol = 1e-5f;

#pragma pack(push, 1)
struct VerifyArgs {
    uint64_t q, k, v, g, beta, state_in;
    uint64_t parent, anc_mask;
    uint64_t dst, u_out, k_norm_out, g_out;
    uint64_t state_seq_stride;
    uint64_t q_nb1, q_nb2, q_nb3;
    uint64_t k_nb1, k_nb2, k_nb3;
    uint64_t v_nb1, v_nb2, v_nb3;
    uint64_t g_nb1, g_nb2, g_nb3;
    uint64_t b_nb1, b_nb2, b_nb3;
    uint32_t H, B, ns, neq1, nek1, rq3, rk3;
    float q_eps, q_sc, k_eps, k_sc;
    uint32_t flags;
};

struct CommitArgs {
    uint64_t state_in, state_out;
    uint64_t u_buf, k_norm_buf, g_buf, path_ids;
    uint64_t state_seq_stride;
    uint32_t H, B, ns, nek1, path_len, flags;
};
#pragma pack(pop)

static_assert(kfd_abi::k_gdn_tree_wy_verify_nargs == 40u);
static_assert(kfd_abi::k_gdn_tree_wy_verify_bytes == 272u);
static_assert(sizeof(VerifyArgs) == 272u);
static_assert(kfd_abi::k_gdn_tree_commit_nargs == 13u);
static_assert(kfd_abi::k_gdn_tree_commit_bytes == 80u);
static_assert(sizeof(CommitArgs) == 80u);

enum class TreeMode { Chain, Binary, Spec };

struct CaseSpec {
    const char* name;
    uint32_t B;
    TreeMode mode;
    bool use_norm;
    bool collinear;
    float g_lo, g_hi;
    float beta_hi;
    uint32_t seed;
    bool null_opt_outs;
};

void build_tree(uint32_t B, TreeMode mode, uint32_t seed,
                std::vector<int32_t>& parent, std::vector<uint64_t>& anc) {
    std::mt19937 rng(seed);
    parent.assign(B, -1);
    for (uint32_t i = 1u; i < B; ++i) {
        if (mode == TreeMode::Chain) {
            parent[i] = static_cast<int32_t>(i - 1u);
        } else if (mode == TreeMode::Binary) {
            parent[i] = static_cast<int32_t>((i - 1u) / 2u);
        } else {
            if (i < 6u) {
                parent[i] = static_cast<int32_t>(i - 1u);
            } else {
                std::uniform_int_distribution<uint32_t> dist(0u, i - 1u);
                parent[i] = static_cast<int32_t>(dist(rng));
            }
        }
    }
    anc.assign(B, 0ULL);
    for (uint32_t i = 0u; i < B; ++i) {
        uint64_t m = 1ULL << i;
        if (parent[i] >= 0) m |= anc[static_cast<size_t>(parent[i])];
        anc[i] = m;
    }
}

void norm_vec(const float* src, float* dst, float sc, float eps, bool apply_q_scale) {
    double sq = 0.0;
    for (uint32_t d = 0u; d < kD; ++d) sq += static_cast<double>(src[d]) * src[d];
    const double mult = (sc != 0.0f)
        ? (static_cast<double>(sc) * (apply_q_scale ? kScale : 1.0) / std::sqrt(sq / kD + eps))
        : (apply_q_scale ? kScale : 1.0);
    for (uint32_t d = 0u; d < kD; ++d) dst[d] = static_cast<float>(src[d] * mult);
}

void unit_l2(std::vector<float>& v) {
    double sq = 0.0;
    for (float x : v) sq += static_cast<double>(x) * x;
    const double inv = 1.0 / std::sqrt(sq + 1e-6);
    for (float& x : v) x = static_cast<float>(x * inv);
}

struct DevBuf {
    KfdAllocation alloc{};
    void* host = nullptr;
    bool init(KfdRuntime& rt, size_t bytes) {
        alloc = rt.alloc(std::max<size_t>(bytes, 256u));
        if (!alloc.va) return false;
        host = rt.address(alloc);
        std::memset(host, 0, alloc.size);
        return true;
    }
    void free(KfdRuntime& rt) {
        if (alloc.va) rt.release(alloc);
        alloc = {};
        host = nullptr;
    }
};

void cpu_ref_tree(uint32_t H, uint32_t B, uint32_t neq1, uint32_t nek1,
                  const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, const std::vector<float>& g,
                  const std::vector<float>& beta, const std::vector<float>& s_in,
                  const std::vector<int32_t>& parent,
                  float q_eps, float q_sc, float k_eps, float k_sc,
                  std::vector<float>& o_ref,
                  std::vector<std::vector<float>>& s_nodes) {
    o_ref.assign(static_cast<size_t>(B) * H * kD, 0.0f);
    s_nodes.assign(static_cast<size_t>(B) * H, std::vector<float>(kD * kD, 0.0f));
    std::vector<double> qn(kD), kn(kD), dm(kD);
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t iq1 = h % neq1;
        const uint32_t ik1 = h % nek1;
        for (uint32_t i = 0u; i < B; ++i) {
            const float* qp = q.data() + (static_cast<size_t>(i) * neq1 + iq1) * kD;
            const float* kp = k.data() + (static_cast<size_t>(i) * nek1 + ik1) * kD;
            const float* vp = v.data() + (static_cast<size_t>(i) * H + h) * kD;
            const double gi = g[static_cast<size_t>(i) * H + h];
            const double bi = beta[static_cast<size_t>(i) * H + h];
            const double eg = std::exp(gi);
            std::vector<float> qf(kD), kf(kD);
            norm_vec(qp, qf.data(), q_sc, q_eps, true);
            norm_vec(kp, kf.data(), k_sc, k_eps, false);
            for (uint32_t d = 0u; d < kD; ++d) { qn[d] = qf[d]; kn[d] = kf[d]; }

            const float* sp = (parent[i] < 0)
                ? (s_in.data() + static_cast<size_t>(h) * kD * kD)
                : s_nodes[static_cast<size_t>(parent[i]) * H + h].data();
            std::vector<float>& sn = s_nodes[static_cast<size_t>(i) * H + h];
            for (uint32_t dv = 0u; dv < kD; ++dv) {
                double s_k = 0.0;
                const float* sr = sp + static_cast<size_t>(dv) * kD;
                for (uint32_t dk = 0u; dk < kD; ++dk) s_k += static_cast<double>(sr[dk]) * kn[dk];
                dm[dv] = bi * (static_cast<double>(vp[dv]) - eg * s_k);
            }
            float* op = o_ref.data() + (static_cast<size_t>(i) * H + h) * kD;
            for (uint32_t dv = 0u; dv < kD; ++dv) {
                const float* sr = sp + static_cast<size_t>(dv) * kD;
                float* nr = sn.data() + static_cast<size_t>(dv) * kD;
                double o = 0.0;
                for (uint32_t dk = 0u; dk < kD; ++dk) {
                    const double val = eg * sr[dk] + dm[dv] * kn[dk];
                    nr[dk] = static_cast<float>(val);
                    o += val * qn[dk];
                }
                op[dv] = static_cast<float>(o);
            }
        }
    }
}

bool run_case(KfdRuntime& rt, const CaseSpec& cs) {
    constexpr uint32_t H = 4u, neq1 = 2u, nek1 = 2u, ns = 1u;
    const uint32_t B = cs.B;
    const float q_eps = cs.use_norm ? 1e-6f : 0.0f;
    const float k_eps = cs.use_norm ? 1e-6f : 0.0f;
    const float q_sc = cs.use_norm ? kScale : 0.0f;
    const float k_sc = cs.use_norm ? kScale : 0.0f;

    std::vector<int32_t> parent;
    std::vector<uint64_t> anc;
    build_tree(B, cs.mode, cs.seed, parent, anc);

    std::mt19937 rng(cs.seed + 101u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> sd(0.0f, 0.25f);
    std::uniform_real_distribution<float> gd(cs.g_lo, cs.g_hi);
    std::uniform_real_distribution<float> bd(0.05f, cs.beta_hi);

    std::vector<float> s_in(static_cast<size_t>(H) * kD * kD);
    for (float& x : s_in) x = sd(rng);

    std::vector<float> q(static_cast<size_t>(B) * neq1 * kD);
    std::vector<float> k(static_cast<size_t>(B) * nek1 * kD);
    std::vector<float> v(static_cast<size_t>(B) * H * kD);
    std::vector<float> g(static_cast<size_t>(B) * H);
    std::vector<float> beta(static_cast<size_t>(B) * H);

    std::vector<float> base_k(kD);
    for (float& x : base_k) x = nd(rng);
    std::vector<float> tmp(kD);
    for (uint32_t i = 0u; i < B; ++i) {
        for (uint32_t h = 0u; h < neq1; ++h) {
            for (float& x : tmp) x = nd(rng);
            if (!cs.use_norm) unit_l2(tmp);
            std::memcpy(q.data() + (static_cast<size_t>(i) * neq1 + h) * kD, tmp.data(), kD * sizeof(float));
        }
        for (uint32_t h = 0u; h < nek1; ++h) {
            for (uint32_t d = 0u; d < kD; ++d) {
                tmp[d] = cs.collinear ? (base_k[d] + 0.01f * nd(rng)) : nd(rng);
            }
            if (!cs.use_norm) unit_l2(tmp);
            std::memcpy(k.data() + (static_cast<size_t>(i) * nek1 + h) * kD, tmp.data(), kD * sizeof(float));
        }
        for (uint32_t h = 0u; h < H; ++h) {
            for (uint32_t d = 0u; d < kD; ++d) v[(static_cast<size_t>(i) * H + h) * kD + d] = nd(rng);
            g[static_cast<size_t>(i) * H + h] = gd(rng);
            beta[static_cast<size_t>(i) * H + h] = bd(rng);
        }
    }

    std::vector<float> o_ref;
    std::vector<std::vector<float>> s_nodes;
    cpu_ref_tree(H, B, neq1, nek1, q, k, v, g, beta, s_in, parent, q_eps, q_sc, k_eps, k_sc, o_ref, s_nodes);

    DevBuf dq, dk, dv, dg, db, dsin, dsout, dpar, danc, ddst, du, dkn, dgout, dpath;
    auto cleanup = [&]() {
        dq.free(rt); dk.free(rt); dv.free(rt); dg.free(rt); db.free(rt);
        dsin.free(rt); dsout.free(rt); dpar.free(rt); danc.free(rt);
        ddst.free(rt); du.free(rt); dkn.free(rt); dgout.free(rt); dpath.free(rt);
    };
    const bool ok_alloc =
        dq.init(rt, q.size() * 4u) && dk.init(rt, k.size() * 4u) && dv.init(rt, v.size() * 4u) &&
        dg.init(rt, g.size() * 4u) && db.init(rt, beta.size() * 4u) &&
        dsin.init(rt, s_in.size() * 4u) && dsout.init(rt, s_in.size() * 4u) &&
        dpar.init(rt, parent.size() * 4u) && danc.init(rt, anc.size() * 8u) &&
        ddst.init(rt, o_ref.size() * 4u) &&
        du.init(rt, static_cast<size_t>(ns) * H * B * kD * 4u) &&
        dkn.init(rt, static_cast<size_t>(ns) * nek1 * B * kD * 4u) &&
        dgout.init(rt, static_cast<size_t>(ns) * H * B * 4u) &&
        dpath.init(rt, static_cast<size_t>(B) * 4u);
    if (!ok_alloc) {
        std::fprintf(stderr, "FAIL %s: alloc failed\n", cs.name);
        cleanup();
        return false;
    }

    std::memcpy(dq.host, q.data(), q.size() * 4u);
    std::memcpy(dk.host, k.data(), k.size() * 4u);
    std::memcpy(dv.host, v.data(), v.size() * 4u);
    std::memcpy(dg.host, g.data(), g.size() * 4u);
    std::memcpy(db.host, beta.data(), beta.size() * 4u);
    std::memcpy(dsin.host, s_in.data(), s_in.size() * 4u);
    std::memcpy(dpar.host, parent.data(), parent.size() * 4u);
    std::memcpy(danc.host, anc.data(), anc.size() * 8u);

    VerifyArgs va{};
    va.q = dq.alloc.va;
    va.k = dk.alloc.va;
    va.v = dv.alloc.va;
    va.g = dg.alloc.va;
    va.beta = db.alloc.va;
    va.state_in = dsin.alloc.va;
    va.parent = dpar.alloc.va;
    va.anc_mask = danc.alloc.va;
    va.dst = ddst.alloc.va;
    va.u_out = du.alloc.va;
    va.k_norm_out = cs.null_opt_outs ? 0ULL : dkn.alloc.va;
    va.g_out = cs.null_opt_outs ? 0ULL : dgout.alloc.va;
    va.state_seq_stride = static_cast<uint64_t>(H) * kD * kD;
    va.q_nb1 = static_cast<uint64_t>(kD) * 4u;
    va.q_nb2 = static_cast<uint64_t>(neq1) * kD * 4u;
    va.q_nb3 = static_cast<uint64_t>(B) * va.q_nb2;
    va.k_nb1 = static_cast<uint64_t>(kD) * 4u;
    va.k_nb2 = static_cast<uint64_t>(nek1) * kD * 4u;
    va.k_nb3 = static_cast<uint64_t>(B) * va.k_nb2;
    va.v_nb1 = static_cast<uint64_t>(kD) * 4u;
    va.v_nb2 = static_cast<uint64_t>(H) * kD * 4u;
    va.v_nb3 = static_cast<uint64_t>(B) * va.v_nb2;
    va.g_nb1 = 4u;
    va.g_nb2 = static_cast<uint64_t>(H) * 4u;
    va.g_nb3 = static_cast<uint64_t>(B) * va.g_nb2;
    va.b_nb1 = 4u;
    va.b_nb2 = static_cast<uint64_t>(H) * 4u;
    va.b_nb3 = static_cast<uint64_t>(B) * va.b_nb2;
    va.H = H; va.B = B; va.ns = ns;
    va.neq1 = neq1; va.nek1 = nek1; va.rq3 = 1u; va.rk3 = 1u;
    va.q_eps = q_eps; va.q_sc = q_sc; va.k_eps = k_eps; va.k_sc = k_sc;
    va.flags = 0u;

    if (!rt.mark_host_written() ||
        !rt.launch_static("k_gdn_tree_wy_verify", 4u, H, ns, 128u, 1u, 1u, &va, sizeof(va)) ||
        !rt.finish()) {
        std::fprintf(stderr, "FAIL %s: verify launch failed\n", cs.name);
        cleanup();
        return false;
    }

    const float* o_got = static_cast<const float*>(ddst.host);
    float max_o = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        const float err = std::fabs(o_got[i] - o_ref[i]);
        if (err > max_o) max_o = err;
    }

    float max_s = 0.0f;
    bool ok = (max_o < kMaxOTol);
    if (!cs.null_opt_outs) {
        // Test in-place path_len=0 (no-op), out-of-place path_len=0 (exact copy),
        // root leaf, mid node, and deepest leaf (in-place state_out == state_in).
        auto run_commit = [&](const std::vector<int32_t>& path, bool inplace, int32_t ref_leaf) -> bool {
            std::memcpy(dsin.host, s_in.data(), s_in.size() * 4u);
            if (!inplace) std::memset(dsout.host, 0, s_in.size() * 4u);
            if (!path.empty()) std::memcpy(dpath.host, path.data(), path.size() * 4u);
            CommitArgs ca{};
            ca.state_in = dsin.alloc.va;
            ca.state_out = inplace ? dsin.alloc.va : dsout.alloc.va;
            ca.u_buf = du.alloc.va;
            ca.k_norm_buf = dkn.alloc.va;
            ca.g_buf = dgout.alloc.va;
            ca.path_ids = dpath.alloc.va;
            ca.state_seq_stride = static_cast<uint64_t>(H) * kD * kD;
            ca.H = H; ca.B = B; ca.ns = ns; ca.nek1 = nek1;
            ca.path_len = static_cast<uint32_t>(path.size());
            ca.flags = 0u;
            if (!rt.mark_host_written() ||
                !rt.launch_static("k_gdn_tree_commit", 8u, H, ns, 128u, 1u, 1u, &ca, sizeof(ca)) ||
                !rt.finish()) {
                std::fprintf(stderr, "FAIL %s: commit launch failed (len=%zu)\n", cs.name, path.size());
                return false;
            }
            const float* s_got = static_cast<const float*>(inplace ? dsin.host : dsout.host);
            for (uint32_t h = 0u; h < H; ++h) {
                const float* s_ref = (ref_leaf < 0)
                    ? (s_in.data() + static_cast<size_t>(h) * kD * kD)
                    : s_nodes[static_cast<size_t>(ref_leaf) * H + h].data();
                for (size_t idx = 0; idx < static_cast<size_t>(kD) * kD; ++idx) {
                    const float err = std::fabs(s_got[static_cast<size_t>(h) * kD * kD + idx] - s_ref[idx]);
                    if (err > max_s) max_s = err;
                }
            }
            return true;
        };

        auto path_to = [&](uint32_t leaf) {
            std::vector<int32_t> p;
            for (int32_t cur = static_cast<int32_t>(leaf); cur >= 0; cur = parent[static_cast<size_t>(cur)]) {
                p.push_back(cur);
            }
            std::reverse(p.begin(), p.end());
            return p;
        };

        uint32_t deep_leaf = 0u, deep_len = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t len = static_cast<uint32_t>(path_to(i).size());
            if (len > deep_len) { deep_len = len; deep_leaf = i; }
        }
        const bool ok_c =
            run_commit({}, true, -1) &&
            run_commit({}, false, -1) &&
            run_commit(path_to(0u), true, 0) &&
            run_commit(path_to(B / 2u), true, static_cast<int32_t>(B / 2u)) &&
            run_commit(path_to(deep_leaf), true, static_cast<int32_t>(deep_leaf));
        if (!ok_c) {
            cleanup();
            return false;
        }
        ok = ok && (max_s < kMaxSTol);
    }

    std::printf("%s %-24s B=%2u norm=%d null_opt=%d max_O=%.3e max_S=%.3e\n",
                ok ? "PASS" : "FAIL", cs.name, B, cs.use_norm ? 1 : 0, cs.null_opt_outs ? 1 : 0,
                max_o, max_s);
    cleanup();
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    const char* hsaco = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (!hsaco) hsaco = argv[i];
    }
    if (!hsaco) hsaco = std::getenv("KFD_HSACO_PATH");
    if (!hsaco || hsaco[0] == '\0') {
        std::fprintf(stderr, "Usage: %s [--bench] <path-to-kfd_kernels_ssm_gdn.hsaco>\n", argv[0]);
        return 2;
    }
    KfdRuntime rt;
    if (!rt.initialize() || !rt.load_hsaco(hsaco)) {
        std::fprintf(stderr, "FAIL: KfdRuntime init/load_hsaco(%s) failed\n", hsaco);
        return 2;
    }
    if (!rt.find_kernel("k_gdn_tree_wy_verify") || !rt.find_kernel("k_gdn_tree_commit")) {
        std::fprintf(stderr, "FAIL: missing k_gdn_tree_wy_verify or k_gdn_tree_commit in %s\n", hsaco);
        return 2;
    }

    if (do_bench) {
        // Real Qwen4 GDN dimensions: H=32, neq1=16, nek1=16, ns=1, 200 iters across B in {1,2,4,8,16,32}.
        constexpr uint32_t H = 32u, neq1 = 16u, nek1 = 16u, ns = 1u;
        constexpr uint32_t kWarmup = 20u, kIters = 200u;
        constexpr uint32_t kBs[] = {1u, 2u, 4u, 8u, 16u, 32u};
        const size_t state_floats = static_cast<size_t>(H) * kD * kD;
        DevBuf dq, dk, dv, dg, db, dsin, dpar, danc, ddst, du, dkn, dgout, dpath;
        auto cleanup = [&]() {
            dq.free(rt); dk.free(rt); dv.free(rt); dg.free(rt); db.free(rt);
            dsin.free(rt); dpar.free(rt); danc.free(rt);
            ddst.free(rt); du.free(rt); dkn.free(rt); dgout.free(rt); dpath.free(rt);
        };
        const uint32_t Bmax = 32u;
        if (!dq.init(rt, static_cast<size_t>(Bmax) * neq1 * kD * 4u) ||
            !dk.init(rt, static_cast<size_t>(Bmax) * nek1 * kD * 4u) ||
            !dv.init(rt, static_cast<size_t>(Bmax) * H * kD * 4u) ||
            !dg.init(rt, static_cast<size_t>(Bmax) * H * 4u) ||
            !db.init(rt, static_cast<size_t>(Bmax) * H * 4u) ||
            !dsin.init(rt, state_floats * 4u) ||
            !dpar.init(rt, static_cast<size_t>(Bmax) * 4u) ||
            !danc.init(rt, static_cast<size_t>(Bmax) * 8u) ||
            !ddst.init(rt, static_cast<size_t>(Bmax) * H * kD * 4u) ||
            !du.init(rt, static_cast<size_t>(ns) * H * Bmax * kD * 4u) ||
            !dkn.init(rt, static_cast<size_t>(ns) * nek1 * Bmax * kD * 4u) ||
            !dgout.init(rt, static_cast<size_t>(ns) * H * Bmax * 4u) ||
            !dpath.init(rt, static_cast<size_t>(Bmax) * 4u)) {
            std::fprintf(stderr, "FAIL: bench alloc failed\n");
            cleanup();
            return 2;
        }
        std::mt19937 rng(7u);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        auto fill_rand = [&](DevBuf& buf, size_t nf) {
            float* p = static_cast<float*>(buf.host);
            for (size_t i = 0; i < nf; ++i) p[i] = nd(rng);
        };
        fill_rand(dq, static_cast<size_t>(Bmax) * neq1 * kD);
        fill_rand(dk, static_cast<size_t>(Bmax) * nek1 * kD);
        fill_rand(dv, static_cast<size_t>(Bmax) * H * kD);
        fill_rand(dsin, state_floats);
        for (size_t i = 0; i < static_cast<size_t>(Bmax) * H; ++i) {
            static_cast<float*>(dg.host)[i] = -0.1f;
            static_cast<float*>(db.host)[i] = 0.5f;
        }
        std::printf("TREEWY_BENCH H=%u neq1=%u nek1=%u ns=%u warmup=%u iters=%u (state=%.2f MiB/layer)\n",
                    H, neq1, nek1, ns, kWarmup, kIters, static_cast<double>(state_floats * 4u) / (1024.0 * 1024.0));
        for (uint32_t B : kBs) {
            std::vector<int32_t> parent;
            std::vector<uint64_t> anc;
            build_tree(B, (B <= 4u) ? TreeMode::Chain : TreeMode::Spec, 123u + B, parent, anc);
            std::memcpy(dpar.host, parent.data(), parent.size() * 4u);
            std::memcpy(danc.host, anc.data(), anc.size() * 8u);
            // Representative accepted path: deepest root->leaf path capped to min(B, 6).
            std::vector<int32_t> best_path;
            for (uint32_t i = 0u; i < B; ++i) {
                std::vector<int32_t> p;
                for (int32_t cur = static_cast<int32_t>(i); cur >= 0; cur = parent[static_cast<size_t>(cur)]) p.push_back(cur);
                std::reverse(p.begin(), p.end());
                if (p.size() > best_path.size()) best_path = std::move(p);
            }
            const uint32_t L = std::min<uint32_t>(static_cast<uint32_t>(best_path.size()), 6u);
            std::memcpy(dpath.host, best_path.data(), L * 4u);

            VerifyArgs va{};
            va.q = dq.alloc.va; va.k = dk.alloc.va; va.v = dv.alloc.va;
            va.g = dg.alloc.va; va.beta = db.alloc.va; va.state_in = dsin.alloc.va;
            va.parent = dpar.alloc.va; va.anc_mask = danc.alloc.va;
            va.dst = ddst.alloc.va; va.u_out = du.alloc.va; va.k_norm_out = dkn.alloc.va; va.g_out = dgout.alloc.va;
            va.state_seq_stride = state_floats;
            va.q_nb1 = kD * 4u; va.q_nb2 = neq1 * kD * 4u; va.q_nb3 = static_cast<uint64_t>(B) * va.q_nb2;
            va.k_nb1 = kD * 4u; va.k_nb2 = nek1 * kD * 4u; va.k_nb3 = static_cast<uint64_t>(B) * va.k_nb2;
            va.v_nb1 = kD * 4u; va.v_nb2 = H * kD * 4u;    va.v_nb3 = static_cast<uint64_t>(B) * va.v_nb2;
            va.g_nb1 = 4u;      va.g_nb2 = H * 4u;         va.g_nb3 = static_cast<uint64_t>(B) * va.g_nb2;
            va.b_nb1 = 4u;      va.b_nb2 = H * 4u;         va.b_nb3 = static_cast<uint64_t>(B) * va.b_nb2;
            va.H = H; va.B = B; va.ns = ns; va.neq1 = neq1; va.nek1 = nek1; va.rq3 = 1u; va.rk3 = 1u;
            va.q_eps = 1e-6f; va.q_sc = kScale; va.k_eps = 1e-6f; va.k_sc = kScale; va.flags = 0u;

            CommitArgs ca{};
            ca.state_in = dsin.alloc.va; ca.state_out = dsin.alloc.va;
            ca.u_buf = du.alloc.va; ca.k_norm_buf = dkn.alloc.va; ca.g_buf = dgout.alloc.va; ca.path_ids = dpath.alloc.va;
            ca.state_seq_stride = state_floats;
            ca.H = H; ca.B = B; ca.ns = ns; ca.nek1 = nek1; ca.path_len = L; ca.flags = 0u;

            rt.mark_host_written();
            auto time_op = [&](auto fn) -> double {
                for (uint32_t i = 0u; i < kWarmup; ++i) { fn(); rt.barrier(); }
                rt.finish();
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0u; i < kIters; ++i) { fn(); rt.barrier(); }
                rt.finish();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
            };
            const double ver_us = time_op([&]() {
                rt.launch_static("k_gdn_tree_wy_verify", 4u, H, ns, 128u, 1u, 1u, &va, sizeof(va));
            });
            const double com_us = time_op([&]() {
                rt.launch_static("k_gdn_tree_commit", 8u, H, ns, 128u, 1u, 1u, &ca, sizeof(ca));
            });
            const double tot_us = ver_us + com_us;
            const double scratch_kib = static_cast<double>((static_cast<size_t>(H) * B * kD + static_cast<size_t>(H) * B + static_cast<size_t>(nek1) * B * kD) * 4u) / 1024.0;
            std::printf("  B=%2u L=%u | verify=%7.2f us | commit=%6.2f us | total=%7.2f us | per_tok=%6.2f us | scratch=%6.1f KiB\n",
                        B, L, ver_us, com_us, tot_us, tot_us / static_cast<double>(B), scratch_kib);
        }
        cleanup();
        return 0;
    }

    const std::vector<CaseSpec> cases = {
        {"chain_b16_nonorm",      16u, TreeMode::Chain,  false, false, -0.5f, -0.01f, 0.95f, 11u, false},
        {"chain_b16_norm",        16u, TreeMode::Chain,  true,  false, -0.5f, -0.01f, 0.95f, 13u, false},
        {"chain_b16_norm_nullopt",16u, TreeMode::Chain,  true,  false, -0.5f, -0.01f, 0.95f, 17u, true},
        {"binary_b16_norm",       16u, TreeMode::Binary, true,  false, -0.5f, -0.01f, 0.95f, 19u, false},
        {"spec_b32_nonorm",       32u, TreeMode::Spec,   false, false, -0.5f, -0.01f, 0.95f, 23u, false},
        {"spec_b32_norm",         32u, TreeMode::Spec,   true,  false, -0.5f, -0.01f, 0.95f, 29u, false},
        {"collinear_b32_norm",    32u, TreeMode::Spec,   true,  true,  -0.5f, -0.01f, 0.95f, 31u, false},
        {"deep_decay_b32_norm",   32u, TreeMode::Spec,   true,  false, -3.0f, -0.20f, 0.95f, 37u, false},
        {"beta2_b32_norm",        32u, TreeMode::Spec,   true,  false, -0.5f, -0.01f, 1.95f, 41u, false},
        {"chain_beta2_col_b32",   32u, TreeMode::Chain,  true,  true,  -0.05f, -0.001f, 1.95f, 43u, false},
    };

    bool all_ok = true;
    for (const CaseSpec& cs : cases) {
        if (!run_case(rt, cs)) all_ok = false;
    }
    std::printf("TREEWY_TEST_PASS=%d (%zu cases)\n", all_ok ? 1 : 0, cases.size());
    return all_ok ? 0 : 1;
}
