#pragma once

// Standalone header-only C++17 active-vocabulary trimmer for speculative drafters (VocabTrim).
// Zero llama.h or GPU dependencies. Target always verifies full vocab -> 100% target-exact.
// Priority: (1) pinned special/EOG/control tokens (never evicted),
//           (2) dynamic prompt + committed output + recent target-reject tokens (FIFO ring),
//           (3) optional custom prior or lowest-ID BPE frequent tokens filling up to capacity K.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace kfd_vocab_trim {

class VocabTrimTable {
public:
    VocabTrimTable() = default;
    VocabTrimTable(uint32_t n_vocab, uint32_t capacity) {
        reset(n_vocab, capacity);
    }

    void reset(uint32_t n_vocab, uint32_t capacity) {
        n_vocab_      = n_vocab;
        eff_cap_      = std::min(capacity, n_vocab);
        active_count_ = 0u;
        pending_      = 0u;
        generation_   = 0u;
        needs_build_  = (eff_cap_ > 0u);
        state_.assign(n_vocab_, kAbsent);
        pinned_.clear();
        base_stack_.clear();
        dyn_ring_.clear();
        ids_.clear();
        pinned_.reserve(std::min<uint32_t>(eff_cap_, 256u));
        base_stack_.reserve(eff_cap_);
        ids_.reserve(eff_cap_);
    }

    // Tier 1: pinned special / EOG / control tokens (never evicted).
    bool add_special(int32_t tok) {
        if (!in_range(tok)) return false;
        const uint32_t u = static_cast<uint32_t>(tok);
        if (state_[u] == kPinned) return false;
        if (state_[u] == kBase) {
            remove_from_vec(base_stack_, u);
            state_[u] = kPinned;
            pinned_.push_back(u);
            return true;
        }
        if (state_[u] == kDynamic) {
            // Leave tombstone in dyn_ring_? Keep exact by compacting only if needed.
            state_[u] = kPinned;
            pinned_.push_back(u);
            return true;
        }
        // Absent: evict base, then oldest dynamic, if at capacity.
        if (active_count_ >= eff_cap_ && !evict_one_non_pinned()) return false;
        state_[u] = kPinned;
        pinned_.push_back(u);
        ++active_count_;
        mark_dirty();
        return true;
    }

    void add_specials(const int32_t* toks, size_t n) {
        if (!toks) return;
        for (size_t i = 0; i < n; ++i) add_special(toks[i]);
    }

    // Tier 3 (optional): custom frequency-ordered prior (most frequent first).
    void add_base_prior(const uint32_t* prior_ids, size_t n) {
        if (!prior_ids) return;
        for (size_t i = 0; i < n && active_count_ < eff_cap_; ++i) {
            const uint32_t u = prior_ids[i];
            if (u >= n_vocab_ || state_[u] != kAbsent) continue;
            state_[u] = kBase;
            base_stack_.push_back(u);
            ++active_count_;
            mark_dirty();
        }
    }

    // Fill remaining slots up to capacity with lowest-ID BPE frequent tokens.
    void fill_lowest_ids() {
        for (uint32_t u = 0u; u < n_vocab_ && active_count_ < eff_cap_; ++u) {
            if (state_[u] != kAbsent) continue;
            state_[u] = kBase;
            base_stack_.push_back(u);
            ++active_count_;
            mark_dirty();
        }
    }

    // Tier 2: live prompt / committed output / target-reject tokens (O(1) fast path if present).
    bool add_session_token(int32_t tok) {
        if (!in_range(tok)) return false;
        const uint32_t u = static_cast<uint32_t>(tok);
        const uint8_t cur = state_[u];
        if (cur == kPinned || cur == kDynamic) return false;
        if (cur == kBase) {
            // Promote base token into dynamic ring so it resists base eviction.
            // (Keep slot in base_stack_ lazily skipped during rebuild/evict.)
            state_[u] = kDynamic;
            push_dyn(u);
            return false; // Already in ids_, no GPU re-upload needed.
        }
        // Completely absent: evict rarest base token first, else oldest dynamic token.
        if (active_count_ >= eff_cap_ && !evict_one_non_pinned()) return false;
        state_[u] = kDynamic;
        push_dyn(u);
        ++active_count_;
        mark_dirty();
        return true;
    }

    bool add_reject_token(int32_t tok) { return add_session_token(tok); }

    size_t add_tokens(const int32_t* toks, size_t n) {
        if (!toks) return 0u;
        size_t added = 0u;
        for (size_t i = 0; i < n; ++i) {
            if (add_session_token(toks[i])) ++added;
        }
        return added;
    }

    // Returns sorted unique active token IDs iff changed since last take_dirty_ids() call
    // (and at least `min_changes` new IDs were added, or initial build pending).
    // Steady state with no new tokens returns nullptr with 0 allocations.
    const std::vector<uint32_t>* take_dirty_ids(size_t min_changes = 1u) {
        if (!needs_build_) return nullptr;
        if (generation_ > 0u && pending_ < min_changes) return nullptr;
        rebuild_sorted();
        return &ids_;
    }

    const std::vector<uint32_t>& ids() const noexcept { return ids_; }
    uint64_t generation() const noexcept { return generation_; }
    size_t   pending_changes() const noexcept { return pending_; }
    size_t   size() const noexcept { return active_count_; }
    uint32_t capacity() const noexcept { return eff_cap_; }
    uint32_t n_vocab() const noexcept { return n_vocab_; }

    bool contains(int32_t tok) const noexcept {
        return in_range(tok) && state_[static_cast<uint32_t>(tok)] != kAbsent;
    }

private:
    static constexpr uint8_t kAbsent  = 0u;
    static constexpr uint8_t kBase    = 1u;
    static constexpr uint8_t kDynamic = 2u;
    static constexpr uint8_t kPinned  = 3u;

    bool in_range(int32_t tok) const noexcept {
        return tok >= 0 && static_cast<uint32_t>(tok) < n_vocab_;
    }

    void mark_dirty() noexcept {
        needs_build_ = true;
        ++pending_;
    }

    static void remove_from_vec(std::vector<uint32_t>& v, uint32_t target) noexcept {
        for (size_t i = v.size(); i > 0u; --i) {
            if (v[i - 1u] == target) {
                v.erase(v.begin() + static_cast<ptrdiff_t>(i - 1u));
                return;
            }
        }
    }

    void push_dyn(uint32_t u) {
        dyn_ring_.push_back(u);
        if (dyn_ring_.size() > static_cast<size_t>(eff_cap_) * 2u) {
            std::deque<uint32_t> tmp;
            for (uint32_t v : dyn_ring_) {
                if (state_[v] == kDynamic) tmp.push_back(v);
            }
            dyn_ring_.swap(tmp);
        }
    }

    bool evict_one_non_pinned() noexcept {
        // Evict rarest remaining base token first (skip tokens promoted to dynamic/pinned).
        while (!base_stack_.empty()) {
            const uint32_t cand = base_stack_.back();
            base_stack_.pop_back();
            if (state_[cand] == kBase) {
                state_[cand] = kAbsent;
                --active_count_;
                return true;
            }
        }
        // All remaining non-pinned tokens are dynamic: evict oldest live dynamic entry.
        while (!dyn_ring_.empty()) {
            const uint32_t cand = dyn_ring_.front();
            dyn_ring_.pop_front();
            if (state_[cand] == kDynamic) {
                state_[cand] = kAbsent;
                --active_count_;
                return true;
            }
        }
        return false;
    }

    void rebuild_sorted() {
        ids_.clear();
        for (uint32_t u : pinned_) {
            if (state_[u] == kPinned) ids_.push_back(u);
        }
        for (uint32_t u : base_stack_) {
            if (state_[u] == kBase) ids_.push_back(u);
        }
        for (uint32_t u : dyn_ring_) {
            if (state_[u] == kDynamic) ids_.push_back(u);
        }
        std::sort(ids_.begin(), ids_.end());
        ids_.erase(std::unique(ids_.begin(), ids_.end()), ids_.end());
        needs_build_ = false;
        pending_ = 0u;
        ++generation_;
    }

    uint32_t              n_vocab_      = 0u;
    uint32_t              eff_cap_      = 0u;
    size_t                active_count_ = 0u;
    size_t                pending_      = 0u;
    uint64_t              generation_   = 0u;
    bool                  needs_build_  = false;
    std::vector<uint8_t>  state_;
    std::vector<uint32_t> pinned_;
    std::vector<uint32_t> base_stack_;
    std::deque<uint32_t>  dyn_ring_;
    std::vector<uint32_t> ids_;
};

} // namespace kfd_vocab_trim
