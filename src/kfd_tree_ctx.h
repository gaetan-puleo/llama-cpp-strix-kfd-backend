#pragma once

// Standalone Wave 18 tree-speculative verification context & validators.
// Zero llama.h or GPU dependencies; shared by libggml-kfd.so and tools/kfd_spec.cpp.
// Matches k_gdn_tree_wy_verify / k_gdn_tree_commit (B <= 32, topological parent[u] < u).

#include <cstdint>

namespace kfd_tree_ctx {

inline constexpr uint32_t kMaxTreeBatch = 32u;
inline constexpr uint32_t kMaxConvHist  = 3u; // nc = 4 -> 3 ancestor history rows

struct KfdTreeState {
    bool     active    = false;
    uint32_t B         = 0u;
    int32_t  pos_base  = 0;
    int32_t  parent[kMaxTreeBatch]                = {};
    uint64_t anc_mask[kMaxTreeBatch]              = {};
    uint32_t depth[kMaxTreeBatch]                 = {};
    int32_t  rope_pos[kMaxTreeBatch]              = {};
    // For each tree node u and history slot h in [0..2] (0=oldest, 2=parent(u)):
    //   v >= 0  -> tree node index v (< u)
    //   v <  0  -> pre-tree conv_state column (kMaxConvHist + v), i.e. -1=newest, -3=oldest
    int32_t  conv_src[kMaxTreeBatch][kMaxConvHist] = {};
    uint32_t n_gdn_seen = 0u;
    uint32_t n_kv_seen  = 0u;

    void reset() noexcept {
        active     = false;
        B          = 0u;
        pos_base   = 0;
        n_gdn_seen = 0u;
        n_kv_seen  = 0u;
    }

    // Validates topological order (parent[0]==-1, 0<=parent[u]<u), builds canonical
    // ancestor bitmasks, depths, RoPE positions, and nc=4 conv ancestor gather indices.
    // Optional anc_in / depths_in (when non-null) are strictly checked against canonical values.
    bool validate_and_build(uint32_t b,
                            const int32_t*  parents,
                            const uint64_t* anc_in,
                            const uint32_t* depths_in,
                            int32_t         pos0) noexcept {
        reset();
        if (b == 0u || b > kMaxTreeBatch || !parents || pos0 < 0) return false;
        if (parents[0] != -1) return false;
        if (pos0 > INT32_MAX - static_cast<int32_t>(b)) return false;

        for (uint32_t u = 0u; u < b; ++u) {
            const int32_t p = parents[u];
            uint64_t am = 0ULL;
            uint32_t dp = 0u;
            if (u == 0u) {
                if (p != -1) return false;
                am = 1ULL;
                dp = 0u;
            } else {
                if (p < 0 || static_cast<uint32_t>(p) >= u) return false;
                am = anc_mask[static_cast<uint32_t>(p)] | (1ULL << u);
                dp = depth[static_cast<uint32_t>(p)] + 1u;
            }
            if (anc_in && anc_in[u] != am) return false;
            if (depths_in && depths_in[u] != dp) return false;

            parent[u]   = p;
            anc_mask[u] = am;
            depth[u]    = dp;
            rope_pos[u] = pos0 + static_cast<int32_t>(dp);

            int32_t cur = p;
            int32_t hist_off = 0;
            for (int32_t step = 0; step < static_cast<int32_t>(kMaxConvHist); ++step) {
                const uint32_t slot = kMaxConvHist - 1u - static_cast<uint32_t>(step);
                if (cur >= 0) {
                    conv_src[u][slot] = cur;
                    cur = parent[static_cast<uint32_t>(cur)];
                } else {
                    --hist_off;
                    conv_src[u][slot] = hist_off;
                }
            }
        }

        B        = b;
        pos_base = pos0;
        active   = true;
        return true;
    }

    bool anc_allows(uint32_t q_u, uint32_t k_u) const noexcept {
        return active && q_u < B && k_u < B && ((anc_mask[q_u] >> k_u) & 1ULL) != 0ULL;
    }

    // Guarantees sequential copy slot[i] <- slot[path_ids[i]] for i=0..path_len-1
    // never clobbers a source slot before it is read.
    static bool verify_in_place_kv_order(const int32_t* path_ids,
                                         uint32_t       path_len,
                                         uint32_t       b) noexcept {
        if (b == 0u || b > kMaxTreeBatch || path_len > b) return false;
        if (path_len == 0u) return true;
        if (!path_ids) return false;
        for (uint32_t i = 0u; i < path_len; ++i) {
            const int32_t id = path_ids[i];
            if (id < 0 || static_cast<uint32_t>(id) >= b) return false;
            if (static_cast<uint32_t>(id) < i) return false;
            if (i > 0u && id <= path_ids[i - 1u]) return false;
        }
        return true;
    }

    bool validate_commit_path(const int32_t* path_ids, uint32_t path_len) const noexcept {
        if (!active || !verify_in_place_kv_order(path_ids, path_len, B)) return false;
        if (path_len == 0u) return true;
        if (path_ids[0] != 0) return false;
        for (uint32_t i = 1u; i < path_len; ++i) {
            if (parent[static_cast<uint32_t>(path_ids[i])] != path_ids[i - 1u]) return false;
        }
        return true;
    }

    // Builds ascending root-to-node_u path (safe for KV compaction and k_gdn_tree_commit).
    bool build_path_slots(uint32_t  node_u,
                          int32_t*  out_path,
                          uint32_t  max_len,
                          uint32_t& out_len) const noexcept {
        out_len = 0u;
        if (!active || node_u >= B || !out_path) return false;
        int32_t rev[kMaxTreeBatch];
        uint32_t len = 0u;
        int32_t cur = static_cast<int32_t>(node_u);
        while (cur >= 0) {
            if (len >= B) return false;
            rev[len++] = cur;
            cur = parent[static_cast<uint32_t>(cur)];
        }
        if (len > max_len) return false;
        for (uint32_t i = 0u; i < len; ++i) {
            out_path[i] = rev[len - 1u - i];
        }
        if (!verify_in_place_kv_order(out_path, len, B)) return false;
        out_len = len;
        return true;
    }

    // Computes post-commit nc=4 conv_state history indices after accepting path_ids[0..path_len-1].
    // Same encoding as conv_src: >=0 is accepted tree node, <0 is pre-tree conv_state (kMaxConvHist + v).
    bool build_commit_conv_src(const int32_t* path_ids,
                               uint32_t       path_len,
                               int32_t        out_hist[kMaxConvHist]) const noexcept {
        if (!out_hist || !validate_commit_path(path_ids, path_len)) return false;
        int32_t hist_off = 0;
        for (int32_t step = 0; step < static_cast<int32_t>(kMaxConvHist); ++step) {
            const uint32_t slot = kMaxConvHist - 1u - static_cast<uint32_t>(step);
            if (step < static_cast<int32_t>(path_len)) {
                out_hist[slot] = path_ids[path_len - 1u - static_cast<uint32_t>(step)];
            } else {
                --hist_off;
                out_hist[slot] = hist_off;
            }
        }
        return true;
    }
};

} // namespace kfd_tree_ctx
