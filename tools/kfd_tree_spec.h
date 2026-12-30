#pragma once

// Standalone header-only C++17 tree-speculation toolkit for tools/kfd_spec.cpp.
// Zero llama.h or GPU dependencies; builds cleanly on tools/kfd_sam.h.
// Algorithms:
//   - DDTree best-first prefix tree over block-diffusion marginals (arXiv:2604.12989)
//   - DForkTree fork-aware PMI re-anchoring over target n-grams (arXiv:2611.12356)
//   - Graft retrieval-chain injection into neural tree budget (arXiv:2605.20104)
//   - Cascade MoE-cost-aware utility gate extending Dinkelbach (arXiv:2506.20675)
//   - Exact greedy + TVD=0 set-acceptance & bottom-up traversal verification (arXiv:2505.12398)

#include "kfd_sam.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kfd_tree_spec {

inline constexpr uint32_t kMaxTreeNodes = 64; // Matches uint64_t causal ancestor mask.
inline constexpr int32_t  kNoParent     = -1;

// ---------------------------------------------------------------------------
// Flat CSR DraftTree (zero heap allocations on hot drafting path)
// ---------------------------------------------------------------------------
struct DraftTree {
    uint32_t n_nodes = 0; // Includes root node 0 (last committed/bonus token).
    std::array<int32_t,  kMaxTreeNodes> token{};
    std::array<int32_t,  kMaxTreeNodes> parent{};
    std::array<uint8_t,  kMaxTreeNodes> depth{};
    std::array<uint8_t,  kMaxTreeNodes> from_retrieval{};
    std::array<float,    kMaxTreeNodes> prob{};     // Conditional marginal p_d(tok) or draft q.
    std::array<float,    kMaxTreeNodes> cum_prob{}; // Joint path probability Π prob along root -> i.
    std::array<uint64_t, kMaxTreeNodes> mask{};     // Ancestor bitmask incl. self (1-pass verify).
    // Flat CSR adjacency (rebuilt by finalize()).
    std::array<uint32_t, kMaxTreeNodes + 1> child_off{};
    std::array<uint32_t, kMaxTreeNodes>     children{};

    void reset(int32_t root_token = 0) noexcept {
        n_nodes = 1;
        token[0] = root_token;
        parent[0] = kNoParent;
        depth[0] = 0;
        from_retrieval[0] = 0;
        prob[0] = 1.0f;
        cum_prob[0] = 1.0f;
        mask.fill(0);
        mask[0] = 1ULL;
        child_off.fill(0);
    }

    // Recomputes ancestor masks and flat CSR child arrays in O(n_nodes).
    void finalize() noexcept {
        if (n_nodes == 0) return;
        std::array<uint32_t, kMaxTreeNodes> cnt{};
        mask[0] = 1ULL;
        depth[0] = 0;
        for (uint32_t i = 1; i < n_nodes; ++i) {
            const uint32_t p = static_cast<uint32_t>(parent[i]);
            depth[i] = static_cast<uint8_t>(depth[p] + 1u);
            mask[i] = mask[p] | (1ULL << i);
            ++cnt[p];
        }
        child_off[0] = 0;
        for (uint32_t i = 0; i < n_nodes; ++i) {
            child_off[i + 1] = child_off[i] + cnt[i];
        }
        std::array<uint32_t, kMaxTreeNodes> cur = {};
        std::copy_n(child_off.begin(), n_nodes, cur.begin());
        for (uint32_t i = 1; i < n_nodes; ++i) {
            const uint32_t p = static_cast<uint32_t>(parent[i]);
            children[cur[p]++] = i;
        }
    }

    bool is_valid() const noexcept {
        if (n_nodes == 0 || n_nodes > kMaxTreeNodes) return false;
        if (parent[0] != kNoParent || depth[0] != 0 || mask[0] != 1ULL) return false;
        for (uint32_t i = 1; i < n_nodes; ++i) {
            if (parent[i] < 0 || static_cast<uint32_t>(parent[i]) >= i) return false;
            const uint32_t p = static_cast<uint32_t>(parent[i]);
            if (depth[i] != depth[p] + 1u) return false;
            if (mask[i] != (mask[p] | (1ULL << i))) return false;
        }
        return true;
    }

    uint32_t find_child(uint32_t u, int32_t tok) const noexcept {
        if (u >= n_nodes) return UINT32_MAX;
        for (uint32_t e = child_off[u]; e < child_off[u + 1]; ++e) {
            const uint32_t c = children[e];
            if (token[c] == tok) return c;
        }
        return UINT32_MAX;
    }

    double expected_accepted_tokens() const noexcept {
        double s = 1.0; // Guaranteed bonus token at root verify.
        for (uint32_t i = 1; i < n_nodes; ++i) s += static_cast<double>(cum_prob[i]);
        return s;
    }

    // Bottom-up leaf-to-root exact DP value V(u) = 1 + sum_c prob(c) * V(c).
    void compute_subtree_values(std::array<float, kMaxTreeNodes>& val) const noexcept {
        for (int32_t i = static_cast<int32_t>(n_nodes) - 1; i >= 0; --i) {
            const uint32_t u = static_cast<uint32_t>(i);
            float v = 1.0f;
            for (uint32_t e = child_off[u]; e < child_off[u + 1]; ++e) {
                const uint32_t c = children[e];
                v += prob[c] * val[c];
            }
            val[u] = v;
        }
    }
};

// ---------------------------------------------------------------------------
// 1. DDTree (arXiv:2604.12989): best-first heap over block-diffusion marginals
// ---------------------------------------------------------------------------
struct MarginalCand {
    int32_t token = 0;
    float   prob  = 0.0f; // Conditional marginal in (0, 1].
};

// Builds an optimal prefix-closed tree maximizing E[accepted] = 1 + Σ cum_prob(i).
// `marginals[d]` must be sorted descending by `prob` (unique tokens per position).
inline DraftTree build_ddtree(int32_t root_token,
                              const std::vector<std::vector<MarginalCand>>& marginals,
                              uint32_t max_budget = 16,
                              uint32_t max_depth  = 8) {
    DraftTree tree;
    tree.reset(root_token);
    const uint32_t budget = std::min<uint32_t>(std::max<uint32_t>(1, max_budget), kMaxTreeNodes);
    const uint32_t depth_lim = std::min<uint32_t>(static_cast<uint32_t>(marginals.size()), max_depth);
    if (budget <= 1 || depth_lim == 0 || marginals[0].empty()) {
        tree.finalize();
        return tree;
    }

    struct HeapEntry {
        float    cum_prob;
        uint32_t parent_idx;
        uint32_t rank; // Index into marginals[depth[parent_idx]].
        bool operator<(const HeapEntry& o) const noexcept {
            if (cum_prob != o.cum_prob) return cum_prob < o.cum_prob;
            if (parent_idx != o.parent_idx) return parent_idx > o.parent_idx;
            return rank > o.rank;
        }
    };

    std::priority_queue<HeapEntry> pq;
    if (marginals[0][0].prob > 0.0f) {
        pq.push(HeapEntry{marginals[0][0].prob, 0u, 0u});
    }

    while (!pq.empty() && tree.n_nodes < budget) {
        const HeapEntry top = pq.top();
        pq.pop();
        const uint32_t p = top.parent_idx;
        const uint32_t d = tree.depth[p];
        const auto& cands = marginals[d];
        const MarginalCand& mc = cands[top.rank];

        const uint32_t u = tree.n_nodes++;
        tree.token[u] = mc.token;
        tree.parent[u] = static_cast<int32_t>(p);
        tree.depth[u] = static_cast<uint8_t>(d + 1u);
        tree.from_retrieval[u] = 0u;
        tree.prob[u] = mc.prob;
        tree.cum_prob[u] = top.cum_prob;

        // Next sibling of u under parent p.
        if (top.rank + 1u < cands.size() && cands[top.rank + 1u].prob > 0.0f) {
            pq.push(HeapEntry{tree.cum_prob[p] * cands[top.rank + 1u].prob, p, top.rank + 1u});
        }
        // First child of u at depth d + 1.
        if (d + 1u < depth_lim && !marginals[d + 1u].empty() && marginals[d + 1u][0].prob > 0.0f) {
            pq.push(HeapEntry{top.cum_prob * marginals[d + 1u][0].prob, u, 0u});
        }
    }

    tree.finalize();
    return tree;
}

// ---------------------------------------------------------------------------
// 1b. DForkTree (arXiv:2611.12356): fork-aware PMI re-anchoring (training-free)
// ---------------------------------------------------------------------------
// Block-diffusion drafters condition every position on a single greedy spine.
// On branches that fork off that spine, drafter marginals drift toward the stale
// spine prefix. DForkTree adjusts forked-branch child scores using Bayes-rule
// pointwise mutual information from target-generated n-gram statistics:
//   log p_tilde(y | h) = log p_d(y) + lambda(fork_dist) * PMI(h, y)
//   PMI(h, y)          = log P_ng(y | h) - log P_uni(y)
// Unseen contexts satisfy P_ng(y | h) = P_uni(y) => PMI = 0 (no drift), and
// subtracting log P_uni(y) prevents double-counting raw token frequencies.
class DForkNgramStats {
public:
    static constexpr size_t kMaxOrder = 4u; // unigram + up to 3-token context (4-gram)
    static constexpr size_t kMaxCtx   = kMaxOrder - 1u;

    struct CtxKey {
        std::array<int32_t, kMaxCtx> t{};
        uint8_t len = 0u;
        bool operator==(const CtxKey& o) const noexcept {
            if (len != o.len) return false;
            for (uint8_t i = 0u; i < len; ++i) {
                if (t[i] != o.t[i]) return false;
            }
            return true;
        }
    };

    struct CtxKeyHash {
        size_t operator()(const CtxKey& k) const noexcept {
            uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(k.len);
            for (uint8_t i = 0u; i < k.len; ++i) {
                uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(k.t[i])) + 0x517cc1b727220a95ULL * (i + 1u);
                x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
                x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
                h ^= x ^ (x >> 31);
                h *= 0x9e3779b97f4a7c15ULL;
            }
            return static_cast<size_t>(h);
        }
    };

    struct CtxEntry {
        uint32_t total = 0u;
        std::unordered_map<int32_t, uint32_t> next;
    };

    explicit DForkNgramStats(size_t vocab_hint = 0u, size_t max_contexts = 262144u)
        : vocab_hint_(vocab_hint), max_contexts_(max_contexts) {}

    void clear() {
        uni_.clear();
        ctxs_.clear();
        total_tokens_ = 0u;
        reset_context();
    }

    void reset_context() noexcept {
        hist_len_ = 0u;
    }

    bool empty() const noexcept { return total_tokens_ == 0u; }
    uint64_t total_tokens() const noexcept { return total_tokens_; }
    size_t num_contexts() const noexcept { return ctxs_.size(); }

    void set_vocab_hint(size_t vocab_hint) noexcept { vocab_hint_ = vocab_hint; }

    void observe_token(int32_t tok) {
        if (tok < 0) {
            reset_context();
            return;
        }
        ++uni_[tok];
        ++total_tokens_;

        const size_t max_len = std::min(hist_len_, kMaxCtx);
        for (size_t clen = 1u; clen <= max_len; ++clen) {
            CtxKey key{};
            key.len = static_cast<uint8_t>(clen);
            for (size_t i = 0u; i < clen; ++i) {
                key.t[i] = hist_[hist_len_ - clen + i];
            }
            auto it = ctxs_.find(key);
            if (it == ctxs_.end()) {
                if (ctxs_.size() >= max_contexts_) continue;
                it = ctxs_.emplace(key, CtxEntry{}).first;
            }
            ++it->second.total;
            ++it->second.next[tok];
        }

        if (hist_len_ < kMaxCtx) {
            hist_[hist_len_++] = tok;
        } else {
            for (size_t i = 1u; i < kMaxCtx; ++i) hist_[i - 1u] = hist_[i];
            hist_[kMaxCtx - 1u] = tok;
        }
    }

    void observe_sequence(const int32_t* toks, size_t n, bool reset_before = true) {
        if (reset_before) reset_context();
        if (!toks) return;
        for (size_t i = 0u; i < n; ++i) observe_token(toks[i]);
    }

    void observe_sequence(const std::vector<int32_t>& toks, bool reset_before = true) {
        observe_sequence(toks.data(), toks.size(), reset_before);
    }

    double unigram_prob(int32_t tok, double alpha_uni = 0.5) const noexcept {
        if (total_tokens_ == 0u) return 0.0;
        const double alpha = std::max(1e-6, alpha_uni);
        const double v_eff = static_cast<double>(std::max<size_t>(vocab_hint_, uni_.size() + 1u));
        uint32_t c_y = 0u;
        const auto it = uni_.find(tok);
        if (it != uni_.end()) c_y = it->second;
        return (static_cast<double>(c_y) + alpha) / (static_cast<double>(total_tokens_) + alpha * v_eff);
    }

    // Returns true iff a matching context of length in [1..min(hist_len, kMaxCtx)]
    // with total count >= min_ctx_count was found.
    bool query_cond_prob(const int32_t* hist,
                         size_t hist_len,
                         int32_t tok,
                         double& out_p_cond,
                         double& out_p_uni,
                         uint32_t& out_ctx_count,
                         size_t& out_order,
                         double dirichlet_prior = 4.0,
                         double alpha_uni = 0.5,
                         uint32_t min_ctx_count = 1u) const noexcept {
        out_p_uni = unigram_prob(tok, alpha_uni);
        out_p_cond = out_p_uni;
        out_ctx_count = 0u;
        out_order = 0u;
        if (!hist || hist_len == 0u || total_tokens_ == 0u || out_p_uni <= 0.0) return false;
        const double kappa = std::max(0.0, dirichlet_prior);
        const size_t max_len = std::min(hist_len, kMaxCtx);
        for (size_t clen = max_len; clen >= 1u; --clen) {
            CtxKey key{};
            key.len = static_cast<uint8_t>(clen);
            for (size_t i = 0u; i < clen; ++i) {
                key.t[i] = hist[hist_len - clen + i];
            }
            const auto it = ctxs_.find(key);
            if (it == ctxs_.end() || it->second.total < min_ctx_count) continue;
            uint32_t c_xy = 0u;
            const auto nit = it->second.next.find(tok);
            if (nit != it->second.next.end()) c_xy = nit->second;
            const double c_x = static_cast<double>(it->second.total);
            out_p_cond = (static_cast<double>(c_xy) + kappa * out_p_uni) / (c_x + kappa);
            out_ctx_count = it->second.total;
            out_order = clen + 1u;
            return true;
        }
        return false;
    }

    double query_pmi(const int32_t* hist,
                     size_t hist_len,
                     int32_t tok,
                     double dirichlet_prior = 4.0,
                     double alpha_uni = 0.5,
                     uint32_t min_ctx_count = 1u,
                     double pmi_clip = 4.0) const noexcept {
        double p_cond = 0.0, p_uni = 0.0;
        uint32_t c_x = 0u;
        size_t ord = 0u;
        if (!query_cond_prob(hist, hist_len, tok, p_cond, p_uni, c_x, ord,
                             dirichlet_prior, alpha_uni, min_ctx_count)) {
            return 0.0;
        }
        if (p_cond <= 0.0 || p_uni <= 0.0) return 0.0;
        const double raw = std::log(p_cond) - std::log(p_uni);
        const double clip = std::max(0.0, pmi_clip);
        return (clip > 0.0) ? std::clamp(raw, -clip, clip) : raw;
    }

    std::vector<int32_t> top_continuations(const int32_t* hist,
                                           size_t hist_len,
                                           size_t max_k,
                                           uint32_t min_ctx_count = 1u) const {
        std::vector<int32_t> out;
        if (!hist || hist_len == 0u || max_k == 0u || total_tokens_ == 0u) return out;
        const size_t max_len = std::min(hist_len, kMaxCtx);
        for (size_t clen = max_len; clen >= 1u; --clen) {
            CtxKey key{};
            key.len = static_cast<uint8_t>(clen);
            for (size_t i = 0u; i < clen; ++i) {
                key.t[i] = hist[hist_len - clen + i];
            }
            const auto it = ctxs_.find(key);
            if (it == ctxs_.end() || it->second.total < min_ctx_count || it->second.next.empty()) continue;
            std::vector<std::pair<int32_t, uint32_t>> items(it->second.next.begin(), it->second.next.end());
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
            const size_t take = std::min(max_k, items.size());
            out.reserve(take);
            for (size_t i = 0u; i < take; ++i) out.push_back(items[i].first);
            return out;
        }
        return out;
    }

private:
    size_t vocab_hint_ = 0u;
    size_t max_contexts_ = 262144u;
    uint64_t total_tokens_ = 0u;
    std::array<int32_t, kMaxCtx> hist_{};
    size_t hist_len_ = 0u;
    std::unordered_map<int32_t, uint32_t> uni_;
    std::unordered_map<CtxKey, CtxEntry, CtxKeyHash> ctxs_;
};

struct DForkConfig {
    float    lambda_base      = 1.0f;  // PMI weight at first step after a fork (fork_dist == 1).
    float    lambda_step      = 0.25f; // Additional weight per deeper step on a forked branch.
    float    lambda_max       = 1.5f;  // Maximum PMI weight.
    float    pmi_clip         = 4.0f;  // Clamp PMI(h, y) to [-pmi_clip, +pmi_clip] nats.
    double   dirichlet_prior  = 4.0;   // Dirichlet pseudo-count toward unigram prior.
    double   unigram_alpha    = 0.5;   // Add-alpha unigram smoothing.
    uint32_t min_ctx_count    = 1u;    // Min context observations before applying PMI.
    uint32_t max_ngram_inject = 2u;    // Max OOV n-gram continuations injected per forked parent.
    float    inject_prior     = 0.02f; // Drafter prior cap for injected branch continuations.
    bool     inject_on_fork   = true;  // Re-anchor forks with positive-PMI n-gram continuations.
    bool     use_spine_pmi    = false; // Spine stays exact (already validly conditioned) by default.
};

// Opt-in fork-aware best-first draft tree builder (100% target-exact under verify_tree_*).
// Reduces bit-identically to build_ddtree when stats == nullptr, stats->empty(), or lambda <= 0.
inline DraftTree build_dfork_tree(int32_t root_token,
                                  const std::vector<std::vector<MarginalCand>>& marginals,
                                  uint32_t max_budget = 16,
                                  uint32_t max_depth  = 8,
                                  const DForkNgramStats* stats = nullptr,
                                  const int32_t* prefix_history = nullptr,
                                  size_t prefix_history_len = 0,
                                  const DForkConfig& cfg = DForkConfig{}) {
    if (!stats || stats->empty() || (cfg.lambda_base <= 0.0f && cfg.lambda_max <= 0.0f)) {
        return build_ddtree(root_token, marginals, max_budget, max_depth);
    }

    DraftTree tree;
    tree.reset(root_token);
    const uint32_t budget = std::min<uint32_t>(std::max<uint32_t>(1u, max_budget), kMaxTreeNodes);
    const uint32_t depth_lim = std::min<uint32_t>(static_cast<uint32_t>(marginals.size()), max_depth);
    if (budget <= 1u || depth_lim == 0u || marginals[0].empty()) {
        tree.finalize();
        return tree;
    }

    // Track per-node rescored children and fork distance from the greedy spine.
    std::array<std::vector<MarginalCand>, kMaxTreeNodes> node_cands;
    std::array<uint8_t, kMaxTreeNodes> fork_dist{};
    fork_dist[0] = 0u;

    auto extract_hist = [&](uint32_t node_u, std::array<int32_t, DForkNgramStats::kMaxCtx>& hist) -> size_t {
        std::array<int32_t, DForkNgramStats::kMaxCtx> rev{};
        size_t n = 0u;
        int32_t cur = static_cast<int32_t>(node_u);
        while (cur >= 0 && n < DForkNgramStats::kMaxCtx) {
            rev[n++] = tree.token[static_cast<uint32_t>(cur)];
            cur = tree.parent[static_cast<uint32_t>(cur)];
        }
        size_t out_n = 0u;
        if (n < DForkNgramStats::kMaxCtx && prefix_history && prefix_history_len > 0u) {
            const size_t need = std::min(DForkNgramStats::kMaxCtx - n, prefix_history_len);
            for (size_t i = 0u; i < need; ++i) {
                hist[out_n++] = prefix_history[prefix_history_len - need + i];
            }
        }
        for (size_t i = 0u; i < n; ++i) {
            hist[out_n++] = rev[n - 1u - i];
        }
        return out_n;
    };

    auto build_node_cands = [&](uint32_t p) {
        const uint32_t d = tree.depth[p];
        if (d >= depth_lim || marginals[d].empty()) return;
        const auto& base = marginals[d];
        const bool is_forked = (fork_dist[p] > 0u);
        const bool apply_pmi = is_forked || cfg.use_spine_pmi;
        if (!apply_pmi) {
            node_cands[p].reserve(base.size());
            for (const auto& mc : base) {
                if (mc.prob > 0.0f) node_cands[p].push_back(mc);
            }
            return;
        }

        const float lam_raw = is_forked
            ? (cfg.lambda_base + cfg.lambda_step * static_cast<float>(fork_dist[p] - 1u))
            : cfg.lambda_base;
        const float lam = std::clamp(lam_raw, 0.0f, std::max(0.0f, cfg.lambda_max));

        std::array<int32_t, DForkNgramStats::kMaxCtx> hist{};
        const size_t hlen = extract_hist(p, hist);

        struct ScoredCand {
            int32_t token;
            double  q0;
            double  pmi;
        };
        std::vector<ScoredCand> scored;
        scored.reserve(base.size() + static_cast<size_t>(cfg.max_ngram_inject));

        double sum_m = 0.0;
        for (const auto& mc : base) {
            if (mc.prob <= 0.0f) continue;
            const double pmi = (lam > 0.0f)
                ? stats->query_pmi(hist.data(), hlen, mc.token,
                                   cfg.dirichlet_prior, cfg.unigram_alpha,
                                   cfg.min_ctx_count, static_cast<double>(cfg.pmi_clip))
                : 0.0;
            const double q0 = static_cast<double>(mc.prob);
            sum_m += q0;
            scored.push_back({mc.token, q0, pmi});
        }

        // On forked nodes, allow positive-PMI n-gram continuations missing from marginals[d].
        if (is_forked && cfg.inject_on_fork && cfg.max_ngram_inject > 0u && cfg.inject_prior > 0.0f && lam > 0.0f) {
            const auto extras = stats->top_continuations(
                hist.data(), hlen,
                static_cast<size_t>(cfg.max_ngram_inject) + base.size(),
                cfg.min_ctx_count);
            std::vector<std::pair<int32_t, double>> inject_list;
            inject_list.reserve(cfg.max_ngram_inject);
            for (int32_t tk : extras) {
                if (tk < 0) continue;
                bool exists = false;
                for (const auto& mc : base) {
                    if (mc.token == tk) { exists = true; break; }
                }
                if (exists) continue;
                const double pmi = stats->query_pmi(
                    hist.data(), hlen, tk,
                    cfg.dirichlet_prior, cfg.unigram_alpha,
                    cfg.min_ctx_count, static_cast<double>(cfg.pmi_clip));
                if (pmi <= 0.0) continue;
                inject_list.emplace_back(tk, pmi);
                if (inject_list.size() >= static_cast<size_t>(cfg.max_ngram_inject)) break;
            }
            if (!inject_list.empty()) {
                const double rem = std::max(0.0, 1.0 - sum_m);
                const double cap = static_cast<double>(cfg.inject_prior);
                const double q_inj = (rem > 1e-6) ? std::min(cap, rem / static_cast<double>(inject_list.size())) : cap;
                for (const auto& [tk, pmi] : inject_list) {
                    scored.push_back({tk, q_inj, pmi});
                }
            }
        }

        if (scored.empty()) return;

        double total_q0 = 0.0;
        for (const auto& sc : scored) total_q0 += sc.q0;
        const double scale_q = (total_q0 > 1.0) ? (1.0 / total_q0) : 1.0;
        const double r_unscored = std::max(0.0, 1.0 - total_q0);

        double denom = r_unscored;
        std::vector<double> ws(scored.size());
        for (size_t i = 0u; i < scored.size(); ++i) {
            const double w = (scored[i].q0 * scale_q) * std::exp(static_cast<double>(lam) * scored[i].pmi);
            ws[i] = w;
            denom += w;
        }
        if (denom <= 0.0) return;

        node_cands[p].reserve(scored.size());
        for (size_t i = 0u; i < scored.size(); ++i) {
            const float pr = static_cast<float>(ws[i] / denom);
            if (pr > 0.0f) node_cands[p].push_back({scored[i].token, pr});
        }
        std::sort(node_cands[p].begin(), node_cands[p].end(), [](const auto& a, const auto& b) {
            if (a.prob != b.prob) return a.prob > b.prob;
            return a.token < b.token;
        });
    };

    struct HeapEntry {
        float    cum_prob;
        uint32_t parent_idx;
        uint32_t rank; // Index into node_cands[parent_idx].
        bool operator<(const HeapEntry& o) const noexcept {
            if (cum_prob != o.cum_prob) return cum_prob < o.cum_prob;
            if (parent_idx != o.parent_idx) return parent_idx > o.parent_idx;
            return rank > o.rank;
        }
    };

    build_node_cands(0u);
    std::priority_queue<HeapEntry> pq;
    if (!node_cands[0].empty() && node_cands[0][0].prob > 0.0f) {
        pq.push(HeapEntry{node_cands[0][0].prob, 0u, 0u});
    }

    while (!pq.empty() && tree.n_nodes < budget) {
        const HeapEntry top = pq.top();
        pq.pop();
        const uint32_t p = top.parent_idx;
        const uint32_t d = tree.depth[p];
        const auto& cands = node_cands[p];
        const MarginalCand& mc = cands[top.rank];

        const uint32_t u = tree.n_nodes++;
        tree.token[u] = mc.token;
        tree.parent[u] = static_cast<int32_t>(p);
        tree.depth[u] = static_cast<uint8_t>(d + 1u);
        tree.from_retrieval[u] = 0u;
        tree.prob[u] = mc.prob;
        tree.cum_prob[u] = top.cum_prob;

        // Track fork distance: 0 while following the drafter's greedy spine token;
        // increments at each step once diverged onto a non-spine branch.
        const int32_t spine_tok = marginals[d][0].token;
        if (fork_dist[p] == 0u && mc.token == spine_tok) {
            fork_dist[u] = 0u;
        } else {
            fork_dist[u] = static_cast<uint8_t>(std::min<uint32_t>(255u, static_cast<uint32_t>(fork_dist[p]) + 1u));
        }

        // Next sibling of u under parent p.
        if (top.rank + 1u < cands.size() && cands[top.rank + 1u].prob > 0.0f) {
            pq.push(HeapEntry{tree.cum_prob[p] * cands[top.rank + 1u].prob, p, top.rank + 1u});
        }
        // First child of u at depth d + 1.
        if (d + 1u < depth_lim && !marginals[d + 1u].empty()) {
            build_node_cands(u);
            if (!node_cands[u].empty() && node_cands[u][0].prob > 0.0f) {
                pq.push(HeapEntry{top.cum_prob * node_cands[u][0].prob, u, 0u});
            }
        }
    }

    tree.finalize();
    return tree;
}

// ---------------------------------------------------------------------------
// 2. Graft (arXiv:2605.20104): inject retrieved suffix chain into tree budget
// ---------------------------------------------------------------------------
struct GraftResult {
    uint32_t matched_prefix = 0; // Tokens already present in DDTree (0 waste).
    uint32_t grafted_nodes  = 0; // New nodes added from retrieval.
    uint32_t pruned_leaves  = 0; // Low-prob neural leaves replaced.
};

// Reuses any matching prefix already in `tree`, then appends/replaces lowest-prob
// neural leaves with retrieved continuation tokens iff net expected gain > 0.
inline GraftResult graft_suffix_chain(DraftTree& tree,
                                      const std::vector<int32_t>& retrieval_toks,
                                      float step_conf,
                                      uint32_t max_budget,
                                      uint32_t max_graft = 8) {
    GraftResult res;
    if (tree.n_nodes == 0 || retrieval_toks.empty() || max_graft == 0) return res;
    const uint32_t budget = std::min<uint32_t>(std::max<uint32_t>(1, max_budget), kMaxTreeNodes);
    const float conf = std::clamp(step_conf, 0.0f, 1.0f);

    // Follow longest prefix already present in the neural tree.
    uint32_t anchor = 0;
    uint32_t matched = 0;
    while (matched < retrieval_toks.size()) {
        const uint32_t c = tree.find_child(anchor, retrieval_toks[matched]);
        if (c == UINT32_MAX) break;
        anchor = c;
        ++matched;
    }
    res.matched_prefix = matched;
    if (matched >= retrieval_toks.size()) return res;

    const uint32_t rem_avail = static_cast<uint32_t>(retrieval_toks.size() - matched);
    const uint32_t want = std::min(rem_avail, max_graft);
    const float anchor_cum = tree.cum_prob[anchor];

    // Precompute marginal gain of each grafted token in the chain.
    std::vector<float> chain_gain(want);
    float running = anchor_cum;
    for (uint32_t j = 0; j < want; ++j) {
        running *= conf;
        chain_gain[j] = running;
    }

    // Free slots take chain nodes immediately with zero pruning.
    uint32_t added = 0;
    while (added < want && tree.n_nodes < budget) {
        const uint32_t u = tree.n_nodes++;
        tree.token[u] = retrieval_toks[matched + added];
        tree.parent[u] = static_cast<int32_t>(anchor);
        tree.depth[u] = static_cast<uint8_t>(tree.depth[anchor] + 1u);
        tree.mask[u] = tree.mask[static_cast<uint32_t>(tree.parent[u])] | (1ULL << u);
        tree.from_retrieval[u] = 1u;
        tree.prob[u] = conf;
        tree.cum_prob[u] = chain_gain[added];
        anchor = u;
        ++added;
    }
    res.grafted_nodes = added;
    if (added == want) {
        tree.finalize();
        return res;
    }

    // Tree is full: iteratively pick lowest-cum_prob non-retrieval leaf (never pruning anchor's path!).
    const uint32_t need = want - added;
    std::array<uint8_t, kMaxTreeNodes> dead{};
    std::array<uint32_t, kMaxTreeNodes> child_cnt{};
    for (uint32_t i = 1; i < tree.n_nodes; ++i) ++child_cnt[static_cast<uint32_t>(tree.parent[i])];
    const uint64_t protected_mask = tree.mask[anchor];

    // Select candidate victim leaves in ascending cum_prob order.
    std::vector<uint32_t> victims;
    std::vector<uint32_t> sim_cnt(child_cnt.begin(), child_cnt.begin() + tree.n_nodes);
    double gain_sum = 0.0, loss_sum = 0.0;
    uint32_t accept_len = 0;
    for (uint32_t step = 0; step < need; ++step) {
        uint32_t best_leaf = UINT32_MAX;
        float best_cp = std::numeric_limits<float>::infinity();
        for (uint32_t i = 1; i < tree.n_nodes; ++i) {
            if (dead[i] || tree.from_retrieval[i] || sim_cnt[i] != 0u) continue;
            if ((protected_mask >> i) & 1ULL) continue;
            if (tree.cum_prob[i] < best_cp) {
                best_cp = tree.cum_prob[i];
                best_leaf = i;
            }
        }
        if (best_leaf == UINT32_MAX) break;
        dead[best_leaf] = 1u;
        --sim_cnt[static_cast<uint32_t>(tree.parent[best_leaf])];
        victims.push_back(best_leaf);
        loss_sum += static_cast<double>(best_cp);
        gain_sum += static_cast<double>(chain_gain[added + step]);
        if (gain_sum > loss_sum) accept_len = step + 1u;
    }

    if (accept_len == 0u) {
        tree.finalize();
        return res;
    }

    // Compact live nodes (preserving topological parent < child order) and append grafted suffix.
    std::array<uint8_t, kMaxTreeNodes> drop{};
    for (uint32_t k = 0; k < accept_len; ++k) drop[victims[k]] = 1u;
    res.pruned_leaves = accept_len;

    DraftTree next;
    next.reset(tree.token[0]);
    std::array<int32_t, kMaxTreeNodes> remap;
    remap.fill(-1);
    remap[0] = 0;
    for (uint32_t i = 1; i < tree.n_nodes; ++i) {
        if (drop[i]) continue;
        const uint32_t ni = next.n_nodes++;
        remap[i] = static_cast<int32_t>(ni);
        next.token[ni] = tree.token[i];
        next.parent[ni] = remap[static_cast<uint32_t>(tree.parent[i])];
        next.from_retrieval[ni] = tree.from_retrieval[i];
        next.prob[ni] = tree.prob[i];
        next.cum_prob[ni] = tree.cum_prob[i];
    }

    uint32_t cur_anchor = static_cast<uint32_t>(remap[anchor]);
    for (uint32_t k = 0; k < accept_len; ++k) {
        const uint32_t ni = next.n_nodes++;
        next.token[ni] = retrieval_toks[matched + added + k];
        next.parent[ni] = static_cast<int32_t>(cur_anchor);
        next.from_retrieval[ni] = 1u;
        next.prob[ni] = conf;
        next.cum_prob[ni] = chain_gain[added + k];
        cur_anchor = ni;
    }
    res.grafted_nodes += accept_len;
    next.finalize();
    tree = next;
    return res;
}

inline GraftResult graft_sam(DraftTree& tree,
                             kfd_sam::AgSpecLookup& sam,
                             uint32_t max_budget,
                             uint32_t max_graft = 8,
                             bool greedy = true) {
    auto d = sam.draft_next(max_graft, greedy, true);
    if (d.tokens.empty()) return {};
    const auto& bs = sam.bucket_stats(d.bucket);
    const float conf = std::clamp(static_cast<float>(bs.samples > 0 ? bs.ema_rate : 0.85), 0.1f, 0.99f);
    return graft_suffix_chain(tree, d.tokens, conf, max_budget, max_graft);
}

// ---------------------------------------------------------------------------
// 3. Cascade (arXiv:2506.20675): MoE-cost-aware utility gate extending Dinkelbach
// ---------------------------------------------------------------------------
struct MoECostParams {
    double   base_step_ms          = 19.0;  // Target M=1 verify latency.
    double   draft_ms              = 4.0;   // Draft forward pass latency (0 for pure SAM).
    double   per_node_extra_ms     = 0.45;  // Dense + attn + launch marginal ms per extra node.
    double   unique_expert_cost_ms = 0.14;  // Marginal DRAM ms per additional unique active expert.
    uint32_t n_experts             = 256;
    uint32_t top_k                 = 8;
    double   min_utility           = 1.0;   // Disable SD when speedup ratio < 1.0.
};

struct CascadeDecision {
    bool     use_sd      = false;
    uint32_t best_budget = 1;     // Includes root node 0.
    double   utility     = 1.0;   // Predicted speedup ratio vs M=1 AR.
    double   est_step_ms = 0.0;
    double   est_tokens  = 1.0;
};

// Coupon-collector exact expected unique experts across batch size B.
inline double expected_unique_experts(uint32_t batch_size, uint32_t n_experts, uint32_t top_k) noexcept {
    if (batch_size == 0 || n_experts == 0 || top_k == 0) return 0.0;
    if (top_k >= n_experts) return static_cast<double>(n_experts);
    const double miss = 1.0 - static_cast<double>(top_k) / static_cast<double>(n_experts);
    return static_cast<double>(n_experts) * (1.0 - std::pow(miss, static_cast<double>(batch_size)));
}

inline double estimate_step_ms(uint32_t batch_size, const MoECostParams& p) noexcept {
    if (batch_size <= 1u) return p.base_step_ms;
    const double du = std::max(0.0, expected_unique_experts(batch_size, p.n_experts, p.top_k)
                                    - static_cast<double>(p.top_k));
    return p.base_step_ms + p.draft_ms
         + static_cast<double>(batch_size - 1u) * p.per_node_extra_ms
         + du * p.unique_expert_cost_ms;
}

// Evaluates every prefix budget B in [2 .. tree.n_nodes] (optimal order since DDTree is heap-sorted).
inline CascadeDecision cascade_select_budget(const DraftTree& tree, const MoECostParams& p) noexcept {
    CascadeDecision dec;
    dec.est_step_ms = p.base_step_ms;
    if (tree.n_nodes <= 1u || p.base_step_ms <= 0.0) return dec;

    double best_u = 1.0;
    uint32_t best_b = 1;
    double best_t = p.base_step_ms;
    double best_e = 1.0;

    double cum_e = 1.0;
    for (uint32_t b = 2u; b <= tree.n_nodes; ++b) {
        cum_e += static_cast<double>(tree.cum_prob[b - 1u]);
        const double step_ms = estimate_step_ms(b, p);
        const double util = (cum_e * p.base_step_ms) / step_ms;
        if (util > best_u) {
            best_u = util;
            best_b = b;
            best_t = step_ms;
            best_e = cum_e;
        }
    }
    if (best_b > 1u && best_u >= p.min_utility) {
        dec.use_sd = true;
        dec.best_budget = best_b;
        dec.utility = best_u;
        dec.est_step_ms = best_t;
        dec.est_tokens = best_e;
    }
    return dec;
}

// Dinkelbach linear-chain helper (width W in 1..max_w, batch B = W + 1) when no tree is built yet.
inline CascadeDecision cascade_dinkelbach_width(double accept_alpha, uint32_t max_w, const MoECostParams& p) noexcept {
    DraftTree chain;
    chain.reset(0);
    const uint32_t wlim = std::min<uint32_t>(max_w, kMaxTreeNodes - 1u);
    const float a = std::clamp(static_cast<float>(accept_alpha), 0.0f, 1.0f);
    float cp = 1.0f;
    for (uint32_t w = 1u; w <= wlim; ++w) {
        cp *= a;
        const uint32_t u = chain.n_nodes++;
        chain.token[u] = static_cast<int32_t>(w);
        chain.parent[u] = static_cast<int32_t>(u - 1u);
        chain.prob[u] = a;
        chain.cum_prob[u] = cp;
    }
    chain.finalize();
    return cascade_select_budget(chain, p);
}

// ---------------------------------------------------------------------------
// 4. Exact Tree Verification (greedy T=0 + TVD=0 sampling + bottom-up traversal)
// ---------------------------------------------------------------------------
struct VerifyResult {
    std::vector<int32_t>  accepted_tokens; // Accepted draft tokens + 1 final bonus token.
    std::vector<uint32_t> accepted_nodes;  // Tree node indices (subset of [1..n_nodes-1]).
};

// Exact greedy (T == 0) longest-match path verification. 100% identical to AR greedy.
inline VerifyResult verify_tree_greedy(const DraftTree& tree,
                                       const int32_t* target_argmax) {
    VerifyResult res;
    if (tree.n_nodes == 0 || !target_argmax) return res;
    uint32_t u = 0;
    while (true) {
        const int32_t next_tok = target_argmax[u];
        res.accepted_tokens.push_back(next_tok);
        const uint32_t c = tree.find_child(u, next_tok);
        if (c == UINT32_MAX) break;
        res.accepted_nodes.push_back(c);
        u = c;
    }
    return res;
}

// Exact TVD=0 sampling verification for deterministic DDTree/Graft trees (T > 0).
// Achieves the Bayes-optimal maximum acceptance probability P(accept S_u) = Σ_{c∈S_u} p_u(t_c)
// with zero dependence on draft q (no q≈0 division artifacts).
// `target_probs[u]` has length `vocab_size` (normalized simplex over vocab).
template <typename Uniform01Fn>
inline VerifyResult verify_tree_exact_sampling(const DraftTree& tree,
                                               const float* const* target_probs,
                                               size_t vocab_size,
                                               Uniform01Fn&& rng_u01) {
    VerifyResult res;
    if (tree.n_nodes == 0 || !target_probs || vocab_size == 0) return res;
    uint32_t u = 0;
    while (true) {
        const float* pu = target_probs[u];
        const uint32_t e0 = tree.child_off[u];
        const uint32_t e1 = tree.child_off[u + 1];
        if (e0 == e1) {
            // Leaf: draw final bonus token directly from p_u.
            const double r = static_cast<double>(rng_u01());
            double acc = 0.0;
            int32_t pick = static_cast<int32_t>(vocab_size - 1u);
            for (size_t v = 0; v < vocab_size; ++v) {
                acc += static_cast<double>(pu[v]);
                if (r < acc) { pick = static_cast<int32_t>(v); break; }
            }
            res.accepted_tokens.push_back(pick);
            break;
        }

        // Exact partition of vocab into tree-children S_u vs outside V \ S_u.
        double z_in = 0.0;
        for (uint32_t e = e0; e < e1; ++e) {
            const int32_t tk = tree.token[tree.children[e]];
            if (tk >= 0 && static_cast<size_t>(tk) < vocab_size) {
                z_in += static_cast<double>(pu[tk]);
            }
        }
        const double r = static_cast<double>(rng_u01());
        if (z_in > 0.0 && r < z_in) {
            // Landed inside S_u -> accept child c with exact conditional p_u(t_c) / z_in.
            double acc = 0.0;
            uint32_t picked_c = tree.children[e1 - 1u];
            for (uint32_t e = e0; e < e1; ++e) {
                const uint32_t c = tree.children[e];
                const int32_t tk = tree.token[c];
                if (tk >= 0 && static_cast<size_t>(tk) < vocab_size) {
                    acc += static_cast<double>(pu[tk]);
                }
                if (r < acc) { picked_c = c; break; }
            }
            res.accepted_tokens.push_back(tree.token[picked_c]);
            res.accepted_nodes.push_back(picked_c);
            u = picked_c;
        } else {
            // Landed outside S_u -> sample bonus token from p_u restricted to V \ S_u.
            const double r_out = std::max(0.0, r - z_in);
            double acc = 0.0;
            int32_t pick = -1;
            int32_t last_out = -1;
            for (size_t v = 0; v < vocab_size; ++v) {
                if (tree.find_child(u, static_cast<int32_t>(v)) != UINT32_MAX) continue;
                last_out = static_cast<int32_t>(v);
                acc += static_cast<double>(pu[v]);
                if (r_out < acc) { pick = static_cast<int32_t>(v); break; }
            }
            if (pick < 0) pick = (last_out >= 0) ? last_out : static_cast<int32_t>(vocab_size - 1u);
            res.accepted_tokens.push_back(pick);
            break;
        }
    }
    return res;
}

// Bottom-up leaf-to-root Traversal Verification (arXiv:2505.12398) for stochastic
// sibling proposals under each parent u drawn from draft distribution draft_probs[u].
// When without_replacement==true (default, matching unique-sibling prefix trees),
// child tokens are conditioned sequentially on v not in previously rejected siblings:
// q_cond(v) = q_rem(v) / sum(q_rem), with exact residual update p' = norm(max(0, p - q_cond)).
// When without_replacement==false, children must be ALL i.i.d. draws from draft_probs[u]
// (including duplicates; never drop duplicate siblings before calling).
// Both modes achieve exact analytic TVD = 0.
template <typename Uniform01Fn>
inline VerifyResult verify_tree_traversal_stochastic(const DraftTree& tree,
                                                     const float* const* target_probs,
                                                     const float* const* draft_probs,
                                                     size_t vocab_size,
                                                     Uniform01Fn&& rng_u01,
                                                     bool without_replacement = true) {
    VerifyResult res;
    if (tree.n_nodes == 0 || !target_probs || !draft_probs || vocab_size == 0) return res;

    // Bottom-up decision array: chosen_child[u] = accepted child idx or UINT32_MAX (stop & bonus).
    std::array<uint32_t, kMaxTreeNodes> chosen_child;
    chosen_child.fill(UINT32_MAX);
    std::array<int32_t, kMaxTreeNodes> bonus_tok;
    bonus_tok.fill(0);

    std::vector<double> residual(vocab_size);
    std::vector<double> q_rem(vocab_size);
    for (int32_t ni = static_cast<int32_t>(tree.n_nodes) - 1; ni >= 0; --ni) {
        const uint32_t u = static_cast<uint32_t>(ni);
        const float* pu = target_probs[u];
        const float* qu = draft_probs[u];
        const uint32_t e0 = tree.child_off[u];
        const uint32_t e1 = tree.child_off[u + 1];

        double res_sum = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            const double pv = static_cast<double>(pu[v]);
            residual[v] = pv;
            res_sum += pv;
        }
        double q_sum = 0.0;
        if (qu) {
            for (size_t v = 0; v < vocab_size; ++v) {
                const double qv = static_cast<double>(qu[v]);
                q_rem[v] = qv;
                q_sum += qv;
            }
        }

        bool accepted = false;
        for (uint32_t e = e0; e < e1; ++e) {
            const uint32_t c = tree.children[e];
            const int32_t tk = tree.token[c];
            if (tk < 0 || static_cast<size_t>(tk) >= vocab_size || !qu || q_sum <= 0.0) continue;
            const size_t tku = static_cast<size_t>(tk);
            if (without_replacement && q_rem[tku] <= 0.0) continue;
            const double q_c = q_rem[tku] / q_sum;
            const double p_c = (res_sum > 0.0) ? (residual[tku] / res_sum) : 0.0;
            const double acc_prob = (q_c > 0.0) ? std::min(1.0, p_c / q_c) : 0.0;
            if (static_cast<double>(rng_u01()) < acc_prob) {
                chosen_child[u] = c;
                accepted = true;
                break;
            }
            // Reject c: subtract the exact proposal distribution q_step from cur_p.
            double nsum = 0.0;
            for (size_t v = 0; v < vocab_size; ++v) {
                const double cur_p = (res_sum > 0.0) ? (residual[v] / res_sum) : 0.0;
                const double q_v = q_rem[v] / q_sum;
                const double nv = std::max(0.0, cur_p - q_v);
                residual[v] = nv;
                nsum += nv;
            }
            res_sum = nsum;
            if (without_replacement) {
                q_sum = std::max(0.0, q_sum - q_rem[tku]);
                q_rem[tku] = 0.0;
            }
        }
        if (!accepted) {
            double draw_sum = res_sum;
            if (draw_sum <= 0.0) {
                draw_sum = 0.0;
                for (size_t v = 0; v < vocab_size; ++v) draw_sum += static_cast<double>(pu[v]);
            }
            const double r = static_cast<double>(rng_u01()) * draw_sum;
            double acc = 0.0;
            int32_t pick = static_cast<int32_t>(vocab_size - 1u);
            for (size_t v = 0; v < vocab_size; ++v) {
                acc += (res_sum > 0.0) ? residual[v] : static_cast<double>(pu[v]);
                if (r < acc) { pick = static_cast<int32_t>(v); break; }
            }
            bonus_tok[u] = pick;
        }
    }

    // Emit root-to-leaf accepted path.
    uint32_t u = 0;
    while (chosen_child[u] != UINT32_MAX) {
        const uint32_t c = chosen_child[u];
        res.accepted_tokens.push_back(tree.token[c]);
        res.accepted_nodes.push_back(c);
        u = c;
    }
    res.accepted_tokens.push_back(bonus_tok[u]);
    return res;
}

} // namespace kfd_tree_spec
