#pragma once

// Standalone header-only C++17 structural/JSON constraint drafter + LRU n-gram cache.
// Zero llama.h or GPU dependencies; complements tools/kfd_sam.h & tools/kfd_tree_spec.h.
// Algorithms:
//   - FactorSpec deterministic structural/JSON forced-continuation drafting (arXiv:2611.02297)
//   - Cacheback fixed-budget LRU n-gram continuation cache (arXiv:2511.21699)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kfd_factorspec {

// ---------------------------------------------------------------------------
// 1. FactorSpec (arXiv:2611.02297): deterministic JSON/schema forced drafter
// ---------------------------------------------------------------------------
enum class JsonKind : uint8_t {
    Any    = 0,
    String = 1,
    Number = 2,
    Bool   = 3,
    Null   = 4,
    Enum   = 5,
    Object = 6,
    Array  = 7,
};

struct JsonFieldSpec {
    std::string key;
    JsonKind    kind = JsonKind::Any;
    std::vector<std::string> enum_values;
    bool        required = true;
};

struct JsonObjectSchema {
    std::vector<JsonFieldSpec> fields;
    bool     pretty      = false;
    uint32_t indent_step = 2;

    int find_field(std::string_view key) const noexcept {
        for (size_t i = 0; i < fields.size(); ++i) {
            if (fields[i].key == key) return static_cast<int>(i);
        }
        return -1;
    }

    int find_unique_prefix(std::string_view prefix) const noexcept {
        int hit = -1;
        for (size_t i = 0; i < fields.size(); ++i) {
            const std::string_view k = fields[i].key;
            if (k.size() >= prefix.size() && k.substr(0, prefix.size()) == prefix) {
                if (hit != -1) return -1; // Ambiguous prefix.
                hit = static_cast<int>(i);
            }
        }
        return hit;
    }
};

class JsonSchemaDrafter {
public:
    JsonSchemaDrafter() = default;
    explicit JsonSchemaDrafter(JsonObjectSchema schema) : schema_(std::move(schema)) {}

    void set_schema(JsonObjectSchema schema) {
        schema_ = std::move(schema);
        reset();
    }

    void reset() {
        stack_.clear();
        in_string_ = false;
        escape_ = false;
        str_is_key_ = false;
        cur_str_.clear();
        cur_lit_.clear();
        cur_key_.clear();
        next_field_idx_ = 0;
        seen_.assign(schema_.fields.size(), 0u);
    }

    // Stream decoded UTF-8 text emitted so far (prompt tail + accepted tokens).
    void feed(std::string_view bytes) {
        for (char c : bytes) step(c);
    }

    // Returns guaranteed-schema-valid deterministic continuation text (empty if free-form).
    // Target model still verifies every token -> 100% target-exact.
    std::string propose_text() const {
        if (stack_.empty()) return {};
        const Frame& top = stack_.back();
        const bool is_root_obj = (stack_.size() == 1u && top.kind == FrameKind::Object);

        // 1. Inside a quoted string: complete key name or enum value if prefix is unique.
        if (in_string_) {
            if (escape_) return {};
            if (is_root_obj && str_is_key_ && !schema_.fields.empty()) {
                const int fi = schema_.find_unique_prefix(cur_str_);
                if (fi >= 0) {
                    const auto& fld = schema_.fields[static_cast<size_t>(fi)];
                    std::string out = fld.key.substr(cur_str_.size());
                    out += "\": ";
                    if (fld.kind == JsonKind::String || fld.kind == JsonKind::Enum) out.push_back('"');
                    else if (fld.kind == JsonKind::Object) out.push_back('{');
                    else if (fld.kind == JsonKind::Array)  out.push_back('[');
                    return out;
                }
            } else if (is_root_obj && !str_is_key_ && !cur_key_.empty()) {
                const int fi = schema_.find_field(cur_key_);
                if (fi >= 0) {
                    const auto& fld = schema_.fields[static_cast<size_t>(fi)];
                    if (fld.kind == JsonKind::Enum) {
                        int match = -1;
                        for (size_t i = 0; i < fld.enum_values.size(); ++i) {
                            const std::string_view ev = fld.enum_values[i];
                            if (ev.size() >= cur_str_.size() && ev.substr(0, cur_str_.size()) == cur_str_) {
                                if (match != -1) { match = -2; break; }
                                match = static_cast<int>(i);
                            }
                        }
                        if (match >= 0) {
                            std::string out = fld.enum_values[static_cast<size_t>(match)].substr(cur_str_.size());
                            out.push_back('"');
                            return out;
                        }
                    }
                }
            }
            return {};
        }

        // 2. Partial JSON keyword literal completion (true / false / null).
        if (!cur_lit_.empty()) {
            static constexpr std::string_view kLiterals[3] = {"true", "false", "null"};
            for (std::string_view lit : kLiterals) {
                if (lit.size() > cur_lit_.size() && lit.substr(0, cur_lit_.size()) == cur_lit_) {
                    return std::string(lit.substr(cur_lit_.size()));
                }
            }
            return {};
        }

        // 3. Structural object punctuation & schema-ordered next key / closing brace.
        if (top.kind == FrameKind::Object) {
            if (top.state == ObjState::AfterKey) {
                std::string out = ": ";
                if (is_root_obj) {
                    const int fi = schema_.find_field(cur_key_);
                    if (fi >= 0) {
                        const JsonKind k = schema_.fields[static_cast<size_t>(fi)].kind;
                        if (k == JsonKind::String || k == JsonKind::Enum) out.push_back('"');
                        else if (k == JsonKind::Object) out.push_back('{');
                        else if (k == JsonKind::Array)  out.push_back('[');
                    }
                }
                return out;
            }
            if (top.state == ObjState::ExpectVal) {
                if (is_root_obj) {
                    const int fi = schema_.find_field(cur_key_);
                    if (fi >= 0) {
                        const JsonKind k = schema_.fields[static_cast<size_t>(fi)].kind;
                        if (k == JsonKind::String || k == JsonKind::Enum) return "\"";
                        if (k == JsonKind::Object) return "{";
                        if (k == JsonKind::Array)  return "[";
                    }
                }
                return {};
            }
            if (is_root_obj && !schema_.fields.empty()) {
                if (top.state == ObjState::ExpectKeyOrEnd) {
                    const int nf = next_unseen_required(0);
                    if (nf >= 0) return format_key_open(nf, false);
                    return schema_.pretty ? "\n}" : "}";
                }
                if (top.state == ObjState::AfterVal) {
                    const int nf = next_unseen_required(next_field_idx_);
                    if (nf >= 0) return format_key_open(nf, true);
                    if (all_required_seen()) return schema_.pretty ? "\n}" : "}";
                }
                if (top.state == ObjState::ExpectKey) {
                    const int nf = next_unseen_required(next_field_idx_);
                    if (nf >= 0) return format_key_bare(nf);
                }
            }
        }
        return {};
    }

    // Tokenize proposed forced continuation using caller's tokenizer callback.
    template <typename TokenizeFn>
    std::vector<int32_t> draft_tokens(TokenizeFn&& tokenize, size_t max_k) const {
        if (max_k == 0) return {};
        const std::string text = propose_text();
        if (text.empty()) return {};
        std::vector<int32_t> toks = tokenize(text);
        if (toks.size() > max_k) toks.resize(max_k);
        return toks;
    }

    bool in_json() const noexcept { return !stack_.empty(); }
    size_t depth() const noexcept { return stack_.size(); }

private:
    enum class FrameKind : uint8_t { Object, Array };
    enum class ObjState  : uint8_t { ExpectKeyOrEnd, ExpectKey, AfterKey, ExpectVal, AfterVal };

    struct Frame {
        FrameKind kind  = FrameKind::Object;
        ObjState  state = ObjState::ExpectKeyOrEnd;
    };

    static bool is_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    }

    void mark_field_seen(std::string_view key) {
        const int fi = schema_.find_field(key);
        if (fi >= 0) {
            const size_t idx = static_cast<size_t>(fi);
            if (seen_.size() < schema_.fields.size()) seen_.resize(schema_.fields.size(), 0u);
            if (idx < seen_.size()) {
                seen_[idx] = 1u;
                next_field_idx_ = std::max(next_field_idx_, idx + 1u);
            }
        }
    }

    int next_unseen_required(size_t from) const noexcept {
        for (size_t i = from; i < schema_.fields.size(); ++i) {
            if (schema_.fields[i].required && (i >= seen_.size() || !seen_[i])) {
                return static_cast<int>(i);
            }
        }
        for (size_t i = 0; i < from && i < schema_.fields.size(); ++i) {
            if (schema_.fields[i].required && (i >= seen_.size() || !seen_[i])) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool all_required_seen() const noexcept {
        for (size_t i = 0; i < schema_.fields.size(); ++i) {
            if (schema_.fields[i].required && (i >= seen_.size() || !seen_[i])) return false;
        }
        return true;
    }

    std::string format_key_bare(int fi) const {
        const auto& fld = schema_.fields[static_cast<size_t>(fi)];
        std::string out = "\"";
        out += fld.key;
        out += "\": ";
        if (fld.kind == JsonKind::String || fld.kind == JsonKind::Enum) out.push_back('"');
        else if (fld.kind == JsonKind::Object) out.push_back('{');
        else if (fld.kind == JsonKind::Array)  out.push_back('[');
        return out;
    }

    std::string format_key_open(int fi, bool with_comma) const {
        std::string out;
        if (with_comma) out.push_back(',');
        if (schema_.pretty) {
            out.push_back('\n');
            out.append(schema_.indent_step, ' ');
        } else if (with_comma) {
            out.push_back(' ');
        }
        out += format_key_bare(fi);
        return out;
    }

    void close_value_on_parent() noexcept {
        if (!stack_.empty()) stack_.back().state = ObjState::AfterVal;
    }

    void step(char c) {
        if (stack_.empty()) {
            if (c == '{') stack_.push_back({FrameKind::Object, ObjState::ExpectKeyOrEnd});
            else if (c == '[') stack_.push_back({FrameKind::Array, ObjState::ExpectVal});
            return;
        }
        if (in_string_) {
            if (escape_) { cur_str_.push_back(c); escape_ = false; return; }
            if (c == '\\') { escape_ = true; return; }
            if (c == '"') {
                in_string_ = false;
                if (str_is_key_) {
                    if (stack_.size() == 1u) {
                        cur_key_ = cur_str_;
                        mark_field_seen(cur_key_);
                    }
                    stack_.back().state = ObjState::AfterKey;
                } else {
                    stack_.back().state = ObjState::AfterVal;
                }
                cur_str_.clear();
                return;
            }
            cur_str_.push_back(c);
            return;
        }

        if ((c >= 'a' && c <= 'z')) {
            cur_lit_.push_back(c);
            if (cur_lit_ == "true" || cur_lit_ == "false" || cur_lit_ == "null") {
                cur_lit_.clear();
                stack_.back().state = ObjState::AfterVal;
            }
            return;
        }
        if (!cur_lit_.empty()) {
            cur_lit_.clear();
            stack_.back().state = ObjState::AfterVal;
        }

        if (is_ws(c)) return;

        Frame& top = stack_.back();
        if (c == '"') {
            in_string_ = true;
            cur_str_.clear();
            str_is_key_ = (top.kind == FrameKind::Object &&
                           (top.state == ObjState::ExpectKeyOrEnd || top.state == ObjState::ExpectKey));
            return;
        }
        if (c == ':') {
            if (top.kind == FrameKind::Object) top.state = ObjState::ExpectVal;
            return;
        }
        if (c == ',') {
            top.state = (top.kind == FrameKind::Object) ? ObjState::ExpectKey : ObjState::ExpectVal;
            return;
        }
        if (c == '{') {
            stack_.push_back({FrameKind::Object, ObjState::ExpectKeyOrEnd});
            return;
        }
        if (c == '[') {
            stack_.push_back({FrameKind::Array, ObjState::ExpectVal});
            return;
        }
        if (c == '}' || c == ']') {
            stack_.pop_back();
            close_value_on_parent();
            return;
        }
        // Digits / '-' / '.' / 'e' / '+' -> numeric value.
        top.state = ObjState::AfterVal;
    }

    JsonObjectSchema   schema_;
    std::vector<Frame> stack_;
    bool        in_string_      = false;
    bool        escape_         = false;
    bool        str_is_key_     = false;
    std::string cur_str_;
    std::string cur_lit_;
    std::string cur_key_;
    size_t      next_field_idx_ = 0;
    std::vector<uint8_t> seen_;
};

// ---------------------------------------------------------------------------
// 2. Cacheback (arXiv:2511.21699): fixed-budget LRU n-gram continuation cache
// ---------------------------------------------------------------------------
class CachebackLru {
public:
    static constexpr size_t   kMinN    = 2;
    static constexpr size_t   kMaxN    = 5;
    static constexpr size_t   kMaxVal  = 8;
    static constexpr uint32_t kNilIdx  = UINT32_MAX;

    struct LookupHit {
        std::vector<int32_t> tokens;
        uint8_t  n_len   = 0;
        uint32_t hits    = 0;
        uint32_t accepts = 0;
        uint16_t fails   = 0;
    };

    explicit CachebackLru(size_t capacity = 16384)
        : cap_(std::max<size_t>(1, capacity)) {
        entries_.reserve(std::min<size_t>(cap_, 4096));
        table_.reserve(std::min<size_t>(cap_, 4096));
    }

    void clear() {
        entries_.clear();
        table_.clear();
        head_ = tail_ = kNilIdx;
        hits_ = evictions_ = 0;
        last_hash_ = 0;
        has_last_ = false;
    }

    size_t size() const noexcept { return entries_.size(); }
    size_t capacity() const noexcept { return cap_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t evictions() const noexcept { return evictions_; }

    // Record continuation tokens following each suffix of length [kMinN..kMaxN] ending at `end_pos - 1`.
    // Specifically, `toks[0..end_pos-1]` is the context and `toks[end_pos..total-1]` is the continuation.
    void record_at(const int32_t* toks, size_t total, size_t end_pos) {
        if (!toks || end_pos < kMinN || end_pos >= total) return;
        const size_t val_len = std::min(kMaxVal, total - end_pos);
        const int32_t* vp = toks + end_pos;
        const size_t max_k = std::min(kMaxN, end_pos);
        for (size_t k = kMinN; k <= max_k; ++k) {
            upsert(toks + (end_pos - k), static_cast<uint8_t>(k), vp, static_cast<uint8_t>(val_len));
        }
    }

    // Scan an entire sequence and populate LRU entries for repeated boilerplate.
    void ingest(const int32_t* toks, size_t count) {
        if (!toks || count <= kMinN) return;
        for (size_t pos = kMinN; pos < count; ++pos) {
            record_at(toks, count, pos);
        }
    }

    // Probe longest matching n-gram (k=5,4,3,2); promotes hit to MRU and skips entries with >=2 consecutive fails.
    LookupHit lookup(const int32_t* history, size_t count, size_t max_k = kMaxVal) {
        LookupHit out;
        has_last_ = false;
        if (!history || count < kMinN || max_k == 0) return out;
        const size_t hi = std::min(kMaxN, count);
        for (size_t k = hi; k >= kMinN; --k) {
            const uint32_t idx = find_entry(history + (count - k), static_cast<uint8_t>(k));
            if (idx != kNilIdx) {
                Entry& e = entries_[idx];
                if (e.fails >= 2u) continue;
                touch_mru(idx);
                ++e.hits;
                ++hits_;
                last_hash_ = e.hash;
                has_last_ = true;
                const size_t n_out = std::min<size_t>(max_k, e.val_len);
                out.tokens.assign(e.val.begin(), e.val.begin() + static_cast<ptrdiff_t>(n_out));
                out.n_len = e.key_len;
                out.hits = e.hits;
                out.accepts = e.accepts;
                out.fails = e.fails;
                return out;
            }
        }
        return out;
    }

    // Track real target verification outcomes so bad n-grams are suppressed after 2 misses.
    void record_outcome(size_t drafted, size_t accepted) noexcept {
        if (!has_last_ || drafted == 0) return;
        has_last_ = false;
        const auto it = table_.find(last_hash_);
        if (it == table_.end()) return;
        Entry& e = entries_[it->second];
        if (accepted > 0 && accepted * 2u >= drafted) {
            ++e.accepts;
            e.fails = 0;
        } else {
            if (e.fails < UINT16_MAX) ++e.fails;
        }
    }

private:
    struct Entry {
        std::array<int32_t, kMaxN>   key{};
        std::array<int32_t, kMaxVal> val{};
        uint64_t hash    = 0;
        uint32_t hits    = 0;
        uint32_t accepts = 0;
        uint32_t prev    = kNilIdx;
        uint32_t next    = kNilIdx;
        uint16_t fails   = 0;
        uint8_t  key_len = 0;
        uint8_t  val_len = 0;
    };

    static uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t hash_key(const int32_t* kp, uint8_t klen) noexcept {
        uint64_t h = splitmix64(static_cast<uint64_t>(klen));
        for (uint8_t i = 0; i < klen; ++i) {
            h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(kp[i])) + 0x517cc1b727220a95ULL * (i + 1u)));
        }
        return h;
    }

    static bool key_eq(const Entry& e, const int32_t* kp, uint8_t klen) noexcept {
        if (e.key_len != klen) return false;
        for (uint8_t i = 0; i < klen; ++i) {
            if (e.key[i] != kp[i]) return false;
        }
        return true;
    }

    void unlink(uint32_t idx) noexcept {
        Entry& e = entries_[idx];
        if (e.prev != kNilIdx) entries_[e.prev].next = e.next;
        else head_ = e.next;
        if (e.next != kNilIdx) entries_[e.next].prev = e.prev;
        else tail_ = e.prev;
        e.prev = e.next = kNilIdx;
    }

    void push_front(uint32_t idx) noexcept {
        Entry& e = entries_[idx];
        e.prev = kNilIdx;
        e.next = head_;
        if (head_ != kNilIdx) entries_[head_].prev = idx;
        head_ = idx;
        if (tail_ == kNilIdx) tail_ = idx;
    }

    void touch_mru(uint32_t idx) noexcept {
        if (idx == head_) return;
        unlink(idx);
        push_front(idx);
    }

    uint32_t find_entry(const int32_t* kp, uint8_t klen) const noexcept {
        const uint64_t h = hash_key(kp, klen);
        const auto it = table_.find(h);
        if (it == table_.end()) return kNilIdx;
        uint32_t idx = it->second;
        // Single-slot-per-hash with exact collision check on lookup.
        return key_eq(entries_[idx], kp, klen) ? idx : kNilIdx;
    }

    void upsert(const int32_t* kp, uint8_t klen, const int32_t* vp, uint8_t vlen) {
        if (vlen == 0) return;
        const uint64_t h = hash_key(kp, klen);
        const auto it = table_.find(h);
        if (it != table_.end()) {
            const uint32_t idx = it->second;
            Entry& e = entries_[idx];
            if (key_eq(e, kp, klen)) {
                e.val_len = vlen;
                for (uint8_t i = 0; i < vlen; ++i) e.val[i] = vp[i];
                touch_mru(idx);
                return;
            }
            // Rare 64-bit hash collision: reuse slot cleanly.
            e.key_len = klen;
            e.val_len = vlen;
            e.hash = h;
            e.hits = 0;
            e.accepts = 0;
            e.fails = 0;
            for (uint8_t i = 0; i < klen; ++i) e.key[i] = kp[i];
            for (uint8_t i = 0; i < vlen; ++i) e.val[i] = vp[i];
            touch_mru(idx);
            return;
        }

        uint32_t idx;
        if (entries_.size() < cap_) {
            idx = static_cast<uint32_t>(entries_.size());
            entries_.emplace_back();
        } else {
            idx = tail_;
            unlink(idx);
            table_.erase(entries_[idx].hash);
            ++evictions_;
        }
        Entry& e = entries_[idx];
        e.hash = h;
        e.hits = 0;
        e.accepts = 0;
        e.fails = 0;
        e.key_len = klen;
        e.val_len = vlen;
        for (uint8_t i = 0; i < klen; ++i) e.key[i] = kp[i];
        for (uint8_t i = 0; i < vlen; ++i) e.val[i] = vp[i];
        push_front(idx);
        table_[h] = idx;
    }

    size_t cap_;
    std::vector<Entry> entries_;
    std::unordered_map<uint64_t, uint32_t> table_;
    uint32_t head_ = kNilIdx;
    uint32_t tail_ = kNilIdx;
    uint64_t hits_ = 0;
    uint64_t evictions_ = 0;
    uint64_t last_hash_ = 0;
    bool     has_last_  = false;
};

} // namespace kfd_factorspec
