#pragma once

// Standalone header-only C++17 Suffix Automaton + AgSpec multi-corpus retrieval drafter.
// Zero llama.h or GPU dependencies; designed for tools/kfd_spec.cpp.
// Algorithms:
//   - O(1) incremental Suffix Automaton matching: SAM Decoding (arXiv:2411.10666)
//   - Multi-corpus session/workspace/stripped priority + online adaptive cap: AgSpec (arXiv:2610.01108)
//   - Numbered-line stripping & kResumeMinMatch=5 continuation adapted from MIT-licensed gufo.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kfd_sam {

inline constexpr int32_t  kSentinelToken = -1;
inline constexpr uint32_t kNoState       = UINT32_MAX;
inline constexpr uint32_t kNoPos         = UINT32_MAX;

// ---------------------------------------------------------------------------
// StripNumberedLines (cat -n, "00001| ", "12\u2192") — MIT gufo C++17 port
// ---------------------------------------------------------------------------
struct NumberedLine {
    bool        numbered = false;
    std::string_view content;
};

inline NumberedLine parse_numbered_line(std::string_view line) {
    size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    const size_t d0 = i;
    while (i < line.size() && line[i] >= '0' && line[i] <= '9') ++i;
    if (i == d0) return {};
    if (i < line.size() && (line[i] == '\t' || line[i] == '|')) {
        size_t j = i + 1;
        if (line[i] == '|' && j < line.size() && line[j] == ' ') ++j;
        return {true, line.substr(j)};
    }
    // UTF-8 right arrow U+2192: E2 86 92
    if (i + 3 <= line.size() &&
        static_cast<unsigned char>(line[i])     == 0xE2u &&
        static_cast<unsigned char>(line[i + 1]) == 0x86u &&
        static_cast<unsigned char>(line[i + 2]) == 0x92u) {
        return {true, line.substr(i + 3)};
    }
    return {};
}

inline std::vector<std::string> strip_numbered_lines(std::string_view text) {
    constexpr size_t kMinNumberedLines = 3;
    std::vector<std::string> blocks;
    std::string block;
    size_t run = 0;
    auto flush = [&]() {
        if (run >= kMinNumberedLines && !block.empty()) blocks.push_back(std::move(block));
        block.clear();
        run = 0;
    };
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        const bool has_nl = (nl != std::string_view::npos);
        const std::string_view line = has_nl ? text.substr(pos, nl - pos) : text.substr(pos);
        const NumberedLine parsed = parse_numbered_line(line);
        if (parsed.numbered) {
            block.append(parsed.content.data(), parsed.content.size());
            if (has_nl) block.push_back('\n');
            ++run;
        } else {
            flush();
        }
        if (!has_nl) break;
        pos = nl + 1;
    }
    flush();
    return blocks;
}

// ---------------------------------------------------------------------------
// O(1) amortized incremental Suffix Automaton over int32_t token IDs
// ---------------------------------------------------------------------------
class SuffixAutomaton {
public:
    static constexpr uint32_t kLinkUpdateCap = 2; // Bounded O(1) recency propagation.

    struct State {
        int32_t  link     = -1;
        uint32_t len      = 0;
        uint32_t last_pos = kNoPos; // Most recent endpos in tokens_.
        uint32_t prev_pos = kNoPos; // Previous endpos (guarantees strictly earlier match if last_pos+1==size).
        int32_t  t0       = 0;
        uint32_t n0       = kNoState;
        int32_t  t1       = 0;
        uint32_t n1       = kNoState;
        uint32_t extra    = kNoState;
        uint8_t  deg      = 0;      // 0, 1, 2 inline; 3 = overflow_[extra]
    };

    struct Cursor {
        uint32_t state = 0;
        uint32_t len   = 0;
    };

    SuffixAutomaton() { clear(); }

    void reserve(size_t n_tokens) {
        tokens_.reserve(n_tokens);
        states_.reserve(n_tokens * 2u + 2u);
    }

    void clear() {
        tokens_.clear();
        states_.clear();
        overflow_.clear();
        states_.emplace_back(); // state 0 = root
        last_state_ = 0;
        cursor_ = {};
    }

    size_t size() const noexcept { return tokens_.size(); }
    size_t num_states() const noexcept { return states_.size(); }
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }
    Cursor cursor() const noexcept { return cursor_; }
    void set_cursor(Cursor c) noexcept { cursor_ = c; }
    void reset_cursor() noexcept { cursor_ = {}; }

    // Advance only the matching cursor against the current automaton (O(1) amortized).
    void match_step(int32_t tok) {
        if (tok < 0) { cursor_ = {}; return; }
        uint32_t s = cursor_.state;
        uint32_t len = cursor_.len;
        if (s >= states_.size()) { s = 0; len = 0; }
        while (s != 0u && find_edge(s, tok) == kNoState) {
            const int32_t lnk = states_[s].link;
            s = (lnk >= 0) ? static_cast<uint32_t>(lnk) : 0u;
            len = states_[s].len;
        }
        const uint32_t nx = find_edge(s, tok);
        if (nx != kNoState) {
            cursor_.state = nx;
            cursor_.len = len + 1u;
        } else {
            cursor_.state = 0;
            cursor_.len = 0;
        }
    }

    // Append token into the corpus & automaton (O(1) amortized).
    // If advance_cursor is true, matches against prior tokens FIRST so live-session
    // queries always point to a strictly earlier occurrence.
    void extend(int32_t tok, bool advance_cursor = true) {
        if (advance_cursor) match_step(tok);
        const uint32_t pos = static_cast<uint32_t>(tokens_.size());
        tokens_.push_back(tok);

        const uint32_t cur = static_cast<uint32_t>(states_.size());
        states_.emplace_back();
        states_[cur].len = states_[last_state_].len + 1u;
        states_[cur].last_pos = pos;
        states_[cur].prev_pos = kNoPos;

        int32_t p = static_cast<int32_t>(last_state_);
        while (p != -1 && find_edge(static_cast<uint32_t>(p), tok) == kNoState) {
            set_edge(static_cast<uint32_t>(p), tok, cur);
            p = states_[static_cast<uint32_t>(p)].link;
        }

        if (p == -1) {
            states_[cur].link = 0;
        } else {
            const uint32_t pu = static_cast<uint32_t>(p);
            const uint32_t q = find_edge(pu, tok);
            if (states_[pu].len + 1u == states_[q].len) {
                states_[cur].link = static_cast<int32_t>(q);
            } else {
                const uint32_t clone = static_cast<uint32_t>(states_.size());
                State q_copy = states_[q];
                q_copy.len = states_[pu].len + 1u;
                if (q_copy.deg == 3u) {
                    const uint32_t ex_id = static_cast<uint32_t>(overflow_.size());
                    overflow_.push_back(overflow_[q_copy.extra]); // Copy before push invalidates refs.
                    q_copy.extra = ex_id;
                }
                states_.push_back(q_copy);
                while (p != -1 && find_edge(static_cast<uint32_t>(p), tok) == q) {
                    set_edge(static_cast<uint32_t>(p), tok, clone);
                    p = states_[static_cast<uint32_t>(p)].link;
                }
                states_[q].link = static_cast<int32_t>(clone);
                states_[cur].link = static_cast<int32_t>(clone);
            }
        }

        // Bounded O(1) recency refresh on closest link ancestors (keeps recent hits first).
        int32_t anc = states_[cur].link;
        for (uint32_t k = 0; k < kLinkUpdateCap && anc > 0; ++k) {
            State& st = states_[static_cast<uint32_t>(anc)];
            if (st.last_pos != pos) {
                st.prev_pos = st.last_pos;
                st.last_pos = pos;
            }
            anc = st.link;
        }
        last_state_ = cur;
        if (cursor_.state < states_.size() && cursor_.len > states_[cursor_.state].len) {
            cursor_.len = states_[cursor_.state].len;
        }
    }

    // Append a document/file separated by kSentinelToken so matches never cross boundaries.
    void add_block(const int32_t* toks, size_t count) {
        if (!toks || count == 0) return;
        if (!tokens_.empty() && tokens_.back() != kSentinelToken) {
            extend(kSentinelToken, false);
        }
        for (size_t i = 0; i < count; ++i) {
            if (toks[i] >= 0) extend(toks[i], false);
        }
    }

    // Returns valid continuation start index in tokens_ (i.e. endpos + 1 < tokens_.size()),
    // preferring the most recent occurrence and never falling below `min_len`.
    // If `matched_len` is non-null, writes the actual matched length of the hit state (`min(cursor_.len, st.len)`).
    uint32_t best_next_pos(uint32_t min_len = 1u, uint32_t* matched_len = nullptr) const noexcept {
        if (matched_len) *matched_len = 0u;
        if (cursor_.state == 0u || cursor_.len < min_len || cursor_.state >= states_.size()) {
            return kNoPos;
        }
        const uint32_t n = static_cast<uint32_t>(tokens_.size());
        uint32_t s = cursor_.state;
        for (uint32_t hops = 0; hops < 4u && s != 0u; ++hops) {
            const State& st = states_[s];
            if (st.len < min_len) break;
            if (st.last_pos != kNoPos && st.last_pos + 1u < n && tokens_[st.last_pos + 1u] >= 0) {
                if (matched_len) *matched_len = std::min(cursor_.len, st.len);
                return st.last_pos + 1u;
            }
            if (st.prev_pos != kNoPos && st.prev_pos + 1u < n && tokens_[st.prev_pos + 1u] >= 0) {
                if (matched_len) *matched_len = std::min(cursor_.len, st.len);
                return st.prev_pos + 1u;
            }
            const int32_t lnk = st.link;
            s = (lnk >= 0) ? static_cast<uint32_t>(lnk) : 0u;
        }
        return kNoPos;
    }

    // Check if an exact trailing match of `min_match` tokens holds right before `next_pos`.
    bool verify_suffix_before(uint32_t next_pos, const std::vector<int32_t>& history, size_t min_match) const noexcept {
        if (min_match == 0 || next_pos < min_match || next_pos >= tokens_.size() || history.size() < min_match) {
            return false;
        }
        const size_t h_off = history.size() - min_match;
        const size_t c_off = static_cast<size_t>(next_pos) - min_match;
        for (size_t i = 0; i < min_match; ++i) {
            const int32_t tk = tokens_[c_off + i];
            if (tk < 0 || tk != history[h_off + i]) return false;
        }
        return true;
    }

    // Draft up to max_k contiguous non-sentinel tokens starting at `next_pos`.
    size_t copy_draft(uint32_t next_pos, size_t max_k, std::vector<int32_t>& out) const {
        out.clear();
        if (next_pos == kNoPos || max_k == 0 || next_pos >= tokens_.size()) return 0;
        const size_t lim = std::min(tokens_.size(), static_cast<size_t>(next_pos) + max_k);
        out.reserve(max_k);
        for (size_t i = next_pos; i < lim; ++i) {
            const int32_t tk = tokens_[i];
            if (tk < 0) break;
            out.push_back(tk);
        }
        return out.size();
    }

    uint32_t match_len() const noexcept { return cursor_.len; }

private:
    uint32_t find_edge(uint32_t s, int32_t tok) const noexcept {
        const State& st = states_[s];
        if (st.deg == 0u) return kNoState;
        if (st.t0 == tok) return st.n0;
        if (st.deg == 1u) return kNoState;
        if (st.t1 == tok) return st.n1;
        if (st.deg == 2u) return kNoState;
        const auto& mp = overflow_[st.extra];
        const auto it = mp.find(tok);
        return (it != mp.end()) ? it->second : kNoState;
    }

    void set_edge(uint32_t s, int32_t tok, uint32_t dst) {
        State& st = states_[s];
        if (st.deg == 0u) {
            st.t0 = tok; st.n0 = dst; st.deg = 1u;
            return;
        }
        if (st.t0 == tok) { st.n0 = dst; return; }
        if (st.deg == 1u) {
            st.t1 = tok; st.n1 = dst; st.deg = 2u;
            return;
        }
        if (st.t1 == tok) { st.n1 = dst; return; }
        if (st.deg == 2u) {
            const uint32_t ex_id = static_cast<uint32_t>(overflow_.size());
            std::unordered_map<int32_t, uint32_t> mp;
            mp.reserve(8);
            mp.emplace(st.t0, st.n0);
            mp.emplace(st.t1, st.n1);
            mp.emplace(tok, dst);
            overflow_.push_back(std::move(mp));
            st.extra = ex_id;
            st.deg = 3u;
            return;
        }
        overflow_[st.extra][tok] = dst;
    }

    std::vector<int32_t> tokens_;
    std::vector<State>   states_;
    std::vector<std::unordered_map<int32_t, uint32_t>> overflow_;
    uint32_t last_state_ = 0;
    Cursor   cursor_{};
};

// ---------------------------------------------------------------------------
// AgSpec multi-corpus priority drafter (session > workspace > stripped)
// with online adaptive match-length bucket cap + kResumeMinMatch=5 continuation.
// ---------------------------------------------------------------------------
class AgSpecLookup {
public:
    static constexpr size_t kMinMatch        = 12; // Parity with PromptLookup::kMinMatch.
    static constexpr size_t kSampledMinMatch = 24;
    static constexpr size_t kResumeMinMatch  = 5;
    static constexpr size_t kNumBuckets      = 8;

    enum class Source : uint8_t {
        None      = 0,
        Session   = 1,
        Workspace = 2,
        Stripped  = 3,
    };

    struct Draft {
        std::vector<int32_t> tokens;
        Source   source    = Source::None;
        uint32_t match_len = 0;
        uint32_t next_pos  = kNoPos;
        uint8_t  bucket    = 0;
        bool     resumed   = false;
    };

    struct BucketStats {
        double   ema_rate   = 0.75;
        double   ema_accept = 6.0;
        uint32_t samples    = 0;
    };

    void clear() {
        session_.clear();
        workspace_.clear();
        stripped_.clear();
        history_.clear();
        buckets_.fill(BucketStats{});
        resume_active_ = false;
        resume_src_ = Source::None;
        resume_pos_ = kNoPos;
        last_src_ = Source::None;
        last_pos_ = kNoPos;
        last_bucket_ = 0;
    }

    void reserve_session(size_t n_tokens) {
        session_.reserve(n_tokens);
        history_.reserve(n_tokens);
    }

    void add_workspace(const std::vector<int32_t>& toks) {
        if (!toks.empty()) workspace_.add_block(toks.data(), toks.size());
    }

    void add_stripped(const std::vector<int32_t>& toks) {
        if (!toks.empty()) stripped_.add_block(toks.data(), toks.size());
    }

    // Feed a newly committed token (prompt token or accepted generated token).
    // Updates session SAM strictly after matching prior history, and advances workspace/stripped cursors.
    void extend(int32_t tok) {
        if (tok < 0) return;
        history_.push_back(tok);
        session_.extend(tok, true);
        workspace_.match_step(tok);
        stripped_.match_step(tok);
    }

    void extend_batch(const int32_t* toks, size_t count) {
        for (size_t i = 0; i < count; ++i) extend(toks[i]);
    }

    static uint8_t bucket_of(uint32_t mlen) noexcept {
        if (mlen < 3u)  return 0;
        if (mlen < 5u)  return 1;
        if (mlen < 8u)  return 2;
        if (mlen < 12u) return 3;
        if (mlen < 16u) return 4;
        if (mlen < 24u) return 5;
        if (mlen < 32u) return 6;
        return 7;
    }

    size_t recommended_width(uint32_t mlen, size_t max_k) const noexcept {
        if (max_k == 0) return 0;
        const BucketStats& bs = buckets_[bucket_of(mlen)];
        // Never permanently lock out real matches (mlen >= kMinMatch); only throttle short/resumed buckets.
        if (bs.samples >= 3u && bs.ema_rate < 0.25) {
            return (mlen >= kMinMatch) ? size_t{1} : size_t{0};
        }
        if (bs.samples < 2u) return max_k;
        const size_t w = static_cast<size_t>(bs.ema_accept + 1.0);
        return std::max<size_t>(1, std::min(max_k, w));
    }

    // Returns best draft choosing longest match first, breaking ties by session > workspace > stripped.
    // Falls back to kResumeMinMatch=5 continuation when prior draft kept >= 50%.
    Draft draft_next(size_t max_k, bool greedy = true, bool allow_resume = true) {
        Draft out;
        if (max_k == 0 || history_.empty()) return out;
        const size_t min_m = greedy ? kMinMatch : kSampledMinMatch;
        const uint32_t min_u = static_cast<uint32_t>(min_m);

        struct Cand { Source src; const SuffixAutomaton* sam; uint32_t mlen; uint32_t pos; };
        uint32_t s_len = 0u, w_len = 0u, st_len = 0u;
        const uint32_t s_pos  = session_.best_next_pos(min_u, &s_len);
        const uint32_t w_pos  = workspace_.best_next_pos(min_u, &w_len);
        const uint32_t st_pos = stripped_.best_next_pos(min_u, &st_len);
        const Cand cands[3] = {
            {Source::Session,   &session_,   s_len,  s_pos},
            {Source::Workspace, &workspace_, w_len,  w_pos},
            {Source::Stripped,  &stripped_,  st_len, st_pos},
        };

        const Cand* best = nullptr;
        for (const auto& c : cands) {
            if (c.pos == kNoPos || c.mlen < min_m) continue;
            if (!best || c.mlen > best->mlen) {
                best = &c;
            }
        }

        if (best) {
            const size_t cap = recommended_width(best->mlen, max_k);
            if (cap == 0) return out;
            if (best->sam->copy_draft(best->pos, cap, out.tokens) > 0) {
                out.source = best->src;
                out.match_len = best->mlen;
                out.next_pos = best->pos;
                out.bucket = bucket_of(best->mlen);
                out.resumed = false;
                last_src_ = out.source;
                last_pos_ = out.next_pos;
                last_bucket_ = out.bucket;
                return out;
            }
        }

        if (allow_resume && resume_active_ && resume_pos_ != kNoPos) {
            const SuffixAutomaton* rsam = sam_for(resume_src_);
            uint32_t rpos = kNoPos;
            if (rsam) {
                if (rsam->verify_suffix_before(resume_pos_, history_, kResumeMinMatch)) {
                    rpos = resume_pos_;
                } else if (resume_pos_ != UINT32_MAX &&
                           rsam->verify_suffix_before(resume_pos_ + 1u, history_, kResumeMinMatch)) {
                    // Bonus token t_next matched tokens_[resume_pos_] after a full-width accept.
                    rpos = resume_pos_ + 1u;
                }
            }
            if (rpos != kNoPos) {
                const uint8_t b = bucket_of(static_cast<uint32_t>(kResumeMinMatch));
                const size_t cap = recommended_width(static_cast<uint32_t>(kResumeMinMatch), max_k);
                if (cap > 0 && rsam->copy_draft(rpos, cap, out.tokens) > 0) {
                    out.source = resume_src_;
                    out.match_len = static_cast<uint32_t>(kResumeMinMatch);
                    out.next_pos = rpos;
                    out.bucket = b;
                    out.resumed = true;
                    last_src_ = out.source;
                    last_pos_ = out.next_pos;
                    last_bucket_ = out.bucket;
                    return out;
                }
            }
            resume_active_ = false;
        }
        return out;
    }

    // Update online adaptive bucket EMA and kResumeMinMatch=5 continuation state.
    // Call BEFORE extending the accepted tokens (or pass accepted count before calling extend).
    void record_outcome(size_t drafted, size_t accepted) noexcept {
        if (drafted == 0 || last_src_ == Source::None || last_pos_ == kNoPos) return;
        BucketStats& bs = buckets_[last_bucket_];
        constexpr double kAlpha = 0.25;
        const double rate = static_cast<double>(std::min(accepted, drafted)) / static_cast<double>(drafted);
        if (bs.samples == 0) {
            bs.ema_rate = rate;
            bs.ema_accept = static_cast<double>(accepted);
        } else {
            bs.ema_rate = (1.0 - kAlpha) * bs.ema_rate + kAlpha * rate;
            bs.ema_accept = (1.0 - kAlpha) * bs.ema_accept + kAlpha * static_cast<double>(accepted);
        }
        ++bs.samples;

        // Keep continuation alive when >= 50% of drafted tokens were accepted.
        if (accepted > 0 && accepted * 2u >= drafted) {
            resume_active_ = true;
            resume_src_ = last_src_;
            resume_pos_ = last_pos_ + static_cast<uint32_t>(accepted);
        } else {
            resume_active_ = false;
            resume_src_ = Source::None;
            resume_pos_ = kNoPos;
        }
    }

    const BucketStats& bucket_stats(uint8_t b) const noexcept {
        return buckets_[std::min<size_t>(b, kNumBuckets - 1u)];
    }

    const SuffixAutomaton& session() const noexcept { return session_; }
    const SuffixAutomaton& workspace() const noexcept { return workspace_; }
    const SuffixAutomaton& stripped() const noexcept { return stripped_; }

private:
    const SuffixAutomaton* sam_for(Source s) const noexcept {
        if (s == Source::Session)   return &session_;
        if (s == Source::Workspace) return &workspace_;
        if (s == Source::Stripped)  return &stripped_;
        return nullptr;
    }

    SuffixAutomaton session_;
    SuffixAutomaton workspace_;
    SuffixAutomaton stripped_;
    std::vector<int32_t> history_;
    std::array<BucketStats, kNumBuckets> buckets_{};
    bool     resume_active_ = false;
    Source   resume_src_    = Source::None;
    uint32_t resume_pos_    = kNoPos;
    Source   last_src_      = Source::None;
    uint32_t last_pos_      = kNoPos;
    uint8_t  last_bucket_   = 0;
};

} // namespace kfd_sam
