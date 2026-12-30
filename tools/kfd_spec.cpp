// Standalone speculative decoding runner built strictly on public llama.h + libggml-kfd.
// Zero llama.cpp source patches. Supports DFlash/DFlash2, MTP, and pure prompt-lookup on any GGUF.
// Adaptive DFlash2 width policy and PromptLookup/StripNumberedLines adapted from MIT-licensed gufo.

#include "llama.h"
#include "ggml-backend.h"
#include "kfd_sam.h"
#include "kfd_tree_spec.h"
#include "kfd_factorspec.h"
#include "kfd_vocab_trim.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint64_t fnv1a_tokens(const std::vector<llama_token>& toks) {
    uint64_t h = 14695981039346656037ULL;
    for (llama_token t : toks) {
        const uint32_t u = static_cast<uint32_t>(t);
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (b * 8)) & 0xffu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

// ---------------------------------------------------------------------------
// Adaptive DFlash2 width policy (MIT gufo dflash2_policy.hpp, C++17 port)
// ---------------------------------------------------------------------------
struct Dflash2PolicyTable {
    std::array<double, 9> one{};
    std::array<double, 14> greedy_prior{};
    std::array<double, 14> sampled_prior{};
    double draft = 1.4;
    bool long_run_rate = true;
};

Dflash2PolicyTable default_policy_table() {
    Dflash2PolicyTable t{};
    t.one = {0.0, 14.0, 17.5, 20.5, 23.0, 25.0, 27.0, 29.0, 31.0};
    t.greedy_prior = {0.08, 0.18, 0.28, 0.38, 0.48, 0.58, 0.68,
                      0.78, 0.87, 0.93, 0.965, 0.985, 0.994, 0.999};
    t.sampled_prior = {0.05, 0.14, 0.24, 0.34, 0.44, 0.54, 0.64,
                       0.74, 0.84, 0.91, 0.955, 0.98, 0.992, 0.998};
    t.draft = 1.4;
    t.long_run_rate = true;
    return t;
}

class Dflash2Calibration {
public:
    static constexpr size_t kBins = 14;

    Dflash2Calibration(const Dflash2PolicyTable& table, bool sampled)
        : Dflash2Calibration(sampled ? table.sampled_prior : table.greedy_prior) {}

    explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
        for (size_t b = 0; b < kBins; ++b) {
            seen_[b] = kPriorWeight;
            hit_[b] = kPriorWeight * prior[b];
        }
    }

    double estimate(float p) const {
        const size_t b = bin(p);
        return hit_[b] / seen_[b];
    }

    void observe(float p, bool accepted) {
        const size_t b = bin(p);
        seen_[b] += 1.0;
        hit_[b] += accepted ? 1.0 : 0.0;
        if (seen_[b] > kWindow) {
            seen_[b] *= 0.5;
            hit_[b] *= 0.5;
        }
    }

private:
    static constexpr double kPriorWeight = 16.0;
    static constexpr double kWindow = 1024.0;

    static size_t bin(float p) {
        if (p != p) p = 0.0f;
        if (p < 0.9f) {
            return static_cast<size_t>(std::clamp(p * 10.0f, 0.0f, 8.0f));
        }
        constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
        size_t b = 9;
        for (float e : edge) b += (p >= e) ? 1u : 0u;
        return b;
    }

    std::array<double, kBins> seen_{};
    std::array<double, kBins> hit_{};
};

class Dflash2Costs {
public:
    explicit Dflash2Costs(const Dflash2PolicyTable& table) : t_(&table) {}

    double verify(int rows, uint32_t context = 0) const {
        rows = std::clamp(rows, 1, 8);
        double ms = t_->one[static_cast<size_t>(rows)];
        const double k = std::min<double>(context, 262144.0) / 4096.0;
        ms += k * (0.1 + 0.02 * static_cast<double>(rows - 1));
        return ms;
    }

    double draft() const { return t_->draft; }
    bool long_run_rate() const { return t_->long_run_rate; }

private:
    const Dflash2PolicyTable* t_;
};

class Dflash2Rate {
public:
    explicit Dflash2Rate(const Dflash2Costs& costs)
        : costs_(costs), rate_(2.0 / (costs.draft() + costs.verify(2))) {}

    double rate() const { return rate_; }

    void observe(uint32_t emitted, uint32_t verified, uint32_t context) {
        const double ms = costs_.draft() + costs_.verify(1 + static_cast<int>(verified), context);
        rate_ += kAlpha * (static_cast<double>(emitted) / ms - rate_);
    }

private:
    static constexpr double kAlpha = 0.05;
    Dflash2Costs costs_;
    double rate_;
};

int choose_dflash2_width_at_rate(const float* p, int n,
                                 const Dflash2Calibration& cal,
                                 const Dflash2Costs& costs,
                                 uint32_t context,
                                 double rate,
                                 bool lookahead) {
    double survive = 1.0;
    double gain = 0.0;
    double best_gain = 0.0;
    int best = 0;
    for (int w = 1; w <= n && w <= 7; ++w) {
        survive *= cal.estimate(p[w - 1]);
        gain += survive - rate * (costs.verify(w + 1, context) - costs.verify(w, context));
        if (gain > best_gain) {
            best_gain = gain;
            best = w;
        } else if (!lookahead) {
            break;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Prompt copy-lookup + StripNumberedLines (MIT gufo, C++17 port)
// ---------------------------------------------------------------------------
struct NumberedLine {
    bool numbered = false;
    uint64_t number = 0;
    size_t text = 0;
};

NumberedLine parse_numbered_line(std::string_view line) {
    size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    const size_t digits = i;
    uint64_t number = 0;
    while (i < line.size() && i - digits < 9 && line[i] >= '0' && line[i] <= '9') {
        number = number * 10u + static_cast<uint64_t>(line[i++] - '0');
    }
    if (i == digits || i == line.size()) return {};
    if (line[i] == '\t') return {true, number, i + 1};
    if (line.substr(i, 3) == "\xE2\x86\x92") return {true, number, i + 3};
    if (line[i] == ':' || line[i] == '|') {
        ++i;
        if (i < line.size() && line[i] == ' ') ++i;
        return {true, number, i};
    }
    return {};
}

std::vector<std::string> strip_numbered_lines(std::string_view text) {
    constexpr size_t kMinNumberedLines = 3;
    std::vector<std::string> blocks;
    std::string block;
    size_t lines = 0;
    uint64_t next = 0;
    auto finish = [&]() {
        if (lines >= kMinNumberedLines) blocks.push_back(std::move(block));
        block.clear();
        lines = 0;
    };
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        const auto parsed = parse_numbered_line(text.substr(start, end - start));
        if (!parsed.numbered || (lines != 0 && parsed.number != next)) finish();
        if (parsed.numbered) {
            if (lines != 0) block += '\n';
            block += text.substr(start + parsed.text, end - (start + parsed.text));
            ++lines;
            next = parsed.number + 1;
        }
        start = end + 1;
    }
    finish();
    return blocks;
}

class PromptLookup {
public:
    static constexpr size_t kKeyTokens = 3;
    static constexpr size_t kMinMatch = 12;
    static constexpr size_t kSampledMinMatch = 24;
    static constexpr size_t kMaxMatch = 64;
    static constexpr size_t kMaxCandidates = 16;
    static constexpr size_t kResumeMinMatch = 5;
    static constexpr size_t kResumeWindow = 512;
    static constexpr size_t kResumeBack = 8;

    struct Match {
        size_t start = 0;
        size_t length = 0;
    };

    void clear() {
        head_.clear();
        prev_.clear();
        resume_ = kNoResume;
        request_start_ = kNoResume;
    }

    void begin_request(size_t prompt_len) {
        resume_ = kNoResume;
        request_start_ = prompt_len;
    }

    void observe(size_t start, size_t proposed, size_t accepted) {
        resume_ = (2u * accepted < proposed) ? kNoResume : (start + accepted);
    }

    void extend(const std::vector<llama_token>& committed, bool prompt_only = false) {
        const size_t limit = (prompt_only && request_start_ != kNoResume)
            ? std::min(committed.size(), request_start_)
            : committed.size();
        if (limit < prev_.size() || (!prev_.empty() && committed[prev_.size() - 1] != last_)) {
            head_.clear();
            prev_.clear();
            resume_ = kNoResume;
        }
        for (size_t end = prev_.size(); end < limit; ++end) {
            uint32_t previous = kNone;
            if (end >= kKeyTokens) {
                previous = head_.exchange(key_of(committed.data() + end - kKeyTokens),
                                          static_cast<uint32_t>(end));
            }
            prev_.push_back(previous);
        }
        if (!prev_.empty()) last_ = committed[prev_.size() - 1];
    }

    Match find_in(const std::vector<llama_token>& source,
                  const std::vector<llama_token>& committed,
                  const llama_token* tail,
                  size_t tail_len,
                  size_t minimum,
                  bool allow_resume = true) const {
        const size_t context = committed.size() + tail_len;
        const size_t available = (!allow_resume || request_start_ == kNoResume)
            ? context
            : (context - std::min(context, request_start_));
        const size_t max_match = std::min(kMaxMatch, available);
        if (max_match < kKeyTokens || prev_.empty() || context < kKeyTokens) return {};

        auto at = [&](size_t i) -> llama_token {
            return (i < committed.size()) ? committed[i] : tail[i - committed.size()];
        };
        llama_token kt[kKeyTokens];
        for (size_t i = 0; i < kKeyTokens; ++i) kt[i] = at(context - kKeyTokens + i);

        Match best{};
        uint32_t end = head_.find(key_of(kt));
        for (size_t n = 0; n < kMaxCandidates && end != kNone; ++n) {
            size_t len = kKeyTokens;
            while (len < max_match && end > len &&
                   end - len - 1 < source.size() &&
                   source[end - len - 1] == at(context - len - 1)) {
                ++len;
            }
            const bool resumes = allow_resume && resume_ != kNoResume &&
                                 end + kResumeBack >= resume_ && end <= resume_ + kResumeWindow;
            const bool allowed = (len >= minimum) || (resumes && len >= kResumeMinMatch);
            if (end < prev_.size() && len > best.length && allowed) {
                best = {end, len};
            }
            end = prev_[end];
        }
        return best;
    }

private:
    static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
    static constexpr size_t kNoResume = std::numeric_limits<size_t>::max();

    class Heads {
    public:
        uint32_t exchange(uint64_t key, uint32_t value) {
            if (2u * (size_ + 1u) > keys_.size()) grow();
            size_t i = slot(key);
            while (keys_[i] != kEmpty && keys_[i] != key) i = (i + 1u) & (keys_.size() - 1u);
            if (keys_[i] == kEmpty) {
                keys_[i] = key;
                values_[i] = value;
                ++size_;
                return kNone;
            }
            const uint32_t prev = values_[i];
            values_[i] = value;
            return prev;
        }

        uint32_t find(uint64_t key) const {
            if (size_ == 0u) return kNone;
            for (size_t i = slot(key);; i = (i + 1u) & (keys_.size() - 1u)) {
                if (keys_[i] == key) return values_[i];
                if (keys_[i] == kEmpty) return kNone;
            }
        }

        void clear() {
            if (size_ != 0u) {
                std::fill(keys_.begin(), keys_.end(), kEmpty);
                size_ = 0u;
            }
        }

    private:
        static constexpr uint64_t kEmpty = ~uint64_t{0};
        size_t slot(uint64_t key) const {
            return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
        }
        void grow() {
            const size_t cap = keys_.empty() ? 1024u : keys_.size() * 2u;
            std::vector<uint64_t> old_k(cap, kEmpty);
            std::vector<uint32_t> old_v(cap);
            keys_.swap(old_k);
            values_.swap(old_v);
            shift_ = 64u;
            for (size_t c = cap; c > 1u; c >>= 1u) --shift_;
            size_ = 0u;
            for (size_t i = 0; i < old_k.size(); ++i) {
                if (old_k[i] == kEmpty) continue;
                size_t j = slot(old_k[i]);
                while (keys_[j] != kEmpty) j = (j + 1u) & (keys_.size() - 1u);
                keys_[j] = old_k[i];
                values_[j] = old_v[i];
                ++size_;
            }
        }
        std::vector<uint64_t> keys_;
        std::vector<uint32_t> values_;
        size_t size_ = 0u;
        unsigned shift_ = 64u;
    };

    static uint64_t key_of(const llama_token* t) {
        uint64_t key = 0;
        for (size_t i = 0; i < kKeyTokens; ++i) {
            key = (key << 21) | (static_cast<uint64_t>(static_cast<uint32_t>(t[i])) & 0x1FFFFFu);
        }
        return key;
    }

    Heads head_;
    std::vector<uint32_t> prev_;
    llama_token last_ = 0;
    size_t resume_ = kNoResume;
    size_t request_start_ = kNoResume;
};

// ---------------------------------------------------------------------------
// RAII wrappers & sampling helpers
// ---------------------------------------------------------------------------
struct BatchExt {
    llama_batch_ext* b = nullptr;
    explicit BatchExt(llama_context* ctx) : b(llama_batch_ext_init(ctx)) {}
    ~BatchExt() { if (b) llama_batch_ext_free(b); }
    BatchExt(const BatchExt&) = delete;
    BatchExt& operator=(const BatchExt&) = delete;
    void clear() { llama_batch_ext_clear(b); }
    int32_t add_tok(llama_token tok, llama_pos pos, llama_seq_id seq, bool logits) {
        const int32_t idx = llama_batch_ext_add_token(b, seq, tok);
        if (idx >= 0) {
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, logits);
        }
        return idx;
    }
    int32_t add_embd(const float* data, size_t n_embd, llama_pos pos, llama_seq_id seq, bool logits) {
        const llama_embd e{data, 1, n_embd};
        const int32_t idx = llama_batch_ext_add_embd(b, seq, e);
        if (idx >= 0) {
            const llama_pos p4[4] = {pos, pos, pos, 0};
            llama_batch_ext_set_pos(b, idx, p4);
            llama_batch_ext_set_output_logits(b, idx, logits);
        }
        return idx;
    }
    int32_t add_embd_row(int32_t row, llama_pos pos, llama_seq_id seq, bool logits) {
        const int32_t idx = llama_batch_ext_add_embd_row(b, seq, row);
        if (idx >= 0) {
            const llama_pos p4[4] = {pos, pos, pos, 0};
            llama_batch_ext_set_pos(b, idx, p4);
            llama_batch_ext_set_output_logits(b, idx, logits);
        }
        return idx;
    }
    bool set_state(int32_t idx, const float* data, size_t n_embd) {
        return llama_batch_ext_set_embd_state(b, idx, {data, 1, n_embd});
    }
    bool set_state_row(int32_t idx, int32_t row) {
        return llama_batch_ext_set_embd_state_row(b, idx, row);
    }
};

llama_token argmax_logits(const float* logits, int32_t n_vocab, float* out_p1 = nullptr) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    if (out_p1) {
        double sum = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float d = logits[i] - best_v;
            if (d > -30.0f) sum += std::exp(static_cast<double>(d));
        }
        *out_p1 = static_cast<float>(sum > 0.0 ? (1.0 / sum) : 1.0);
    }
    return best;
}

llama_token sample_token(const float* logits, int32_t n_vocab, float temp, std::mt19937& rng, float* out_p1 = nullptr) {
    if (temp <= 0.0f) return argmax_logits(logits, n_vocab, out_p1);
    float max_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) max_v = std::max(max_v, logits[i]);
    double sum = 0.0;
    std::vector<double> probs(static_cast<size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double d = static_cast<double>(logits[i] - max_v) / static_cast<double>(temp);
        const double w = (d > -40.0) ? std::exp(d) : 0.0;
        probs[static_cast<size_t>(i)] = w;
        sum += w;
    }
    if (out_p1) {
        double mx = 0.0;
        for (double w : probs) mx = std::max(mx, w);
        *out_p1 = static_cast<float>(sum > 0.0 ? (mx / sum) : 1.0);
    }
    double u = std::uniform_real_distribution<double>(0.0, sum)(rng);
    for (int32_t i = 0; i < n_vocab; ++i) {
        u -= probs[static_cast<size_t>(i)];
        if (u <= 0.0) return i;
    }
    return n_vocab - 1;
}

std::vector<llama_token> tokenize_text(const llama_vocab* vocab, const std::string& text, bool add_special) {
    int32_t n = -llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_special, true);
    if (n <= 0) return {};
    std::vector<llama_token> toks(static_cast<size_t>(n));
    n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), n, add_special, true);
    if (n < 0) return {};
    toks.resize(static_cast<size_t>(n));
    return toks;
}

std::string token_piece(const llama_vocab* vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        n = llama_token_to_piece(vocab, tok, big.data(), -n, 0, true);
        if (n > 0) big.resize(static_cast<size_t>(n));
        return big;
    }
    return std::string(buf, static_cast<size_t>(n));
}

bool parse_csv_costs(const char* s, std::array<double, 9>& one) {
    std::stringstream ss(s);
    std::string tok;
    int idx = 1;
    while (std::getline(ss, tok, ',') && idx <= 8) {
        one[static_cast<size_t>(idx++)] = std::atof(tok.c_str());
    }
    return idx == 9;
}

enum class DraftMode { None, DFlash, DFlash2, Mtp };

struct Args {
    std::string model;
    std::string draft;
    std::string backend;
    std::string prompt = "Write a concise C++ function that computes binary search on a sorted vector.";
    std::string prompt_file;
    int n_predict = 256;
    int n_ctx = 4096;
    int n_batch = 2048;
    int n_draft = 7;
    int n_threads = 8;
    uint32_t seed = 42;
    float temp = 0.0f;
    float draft_cost = -1.0f;
    std::string verify_costs;
    bool use_mtp = false;
    bool mtp_dev = false;
    bool use_lookup = true;
    bool use_sam = true;
    bool use_cacheback = false;
    bool use_factorspec = false;
    bool use_cascade = false;
    bool use_graft = true;
    int tree_budget = 8;
    int ddtree = 0;
    bool ddtree_debug = false;
    bool use_dfork = false;
    float dfork_lambda = -1.0f;
    int vocab_trim = 0;
    bool adaptive = true;
    bool quiet = false;
    bool ignore_eos = false;
    bool load_mtp = false;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "  --draft <path>         DFlash/DFlash2 or standalone MTP draft GGUF\n"
        "  --mtp                  Use embedded MTP head inside target model (sets load_mtp)\n"
        "  --mtp-dev <0|1>        Use device-side MTP state rows (default 0 = host set_embd_state)\n"
        "  --backend <path>       Explicit ggml backend shared lib (or GGML_BACKEND_PATH env)\n"
        "  -p, --prompt <text>    Prompt string\n"
        "  -f, --file <path>      Read prompt from file\n"
        "  -n <int>               Tokens to generate (default 256)\n"
        "  -c <int>               Context size (default 4096)\n"
        "  -b <int>               Batch/ubatch size (default 2048)\n"
        "  --n-draft <1..7>       Max draft tokens per step (default 7)\n"
        "  --temp <float>         Sampling temperature (0 = greedy exact, default 0)\n"
        "  --seed <uint>          RNG seed (default 42)\n"
        "  --draft-cost <ms>      Override fixed DFlash2PolicyTable draft ms\n"
        "  --verify-cost <c1..c8> Override fixed Verify(1..8) ms CSV\n"
        "  --no-lookup            Disable all retrieval (SAM/PromptLookup/Cacheback)\n"
        "  --sam <0|1>            O(1) AgSpec Suffix Automaton (default 1; 0=legacy PromptLookup)\n"
        "  --cacheback <0|1>      Fixed-budget LRU n-gram cache (default 0; 1 for multi-turn)\n"
        "  --factorspec <0|1>     Deterministic JSON structural drafter (default 0)\n"
        "  --cascade <0|1>        MoE-cost-aware Cascade gate vs Dinkelbach (default 0)\n"
        "  --graft <0|1>          Graft SAM continuation onto neural draft tree (default 1)\n"
        "  --tree-budget <1..64>  DDTree node budget (default 8; branching awaits TreeWY)\n"
        "  --ddtree <B>           TreeWY branching verify budget (0=off, 1..32; DFlash/DFlash2 T=0)\n"
        "  --ddtree-debug <0|1>   Print tree nodes/path_len/depth for first 5 rounds\n"
        "  --dfork <0|1>          DForkTree fork-aware PMI re-anchoring (default 0; requires --ddtree)\n"
        "  --dfork-lambda <float> Override DForkTree lambda_base PMI weight (default 1.0; 0=DDTree)\n"
        "  --vocab-trim <K>       Active drafter vocab size (0=off, e.g. 8192/16384/32768)\n"
        "  --no-adaptive          Verify full drafted block instead of adaptive width\n"
        "  --ignore-eos           Do not stop on EOG tokens\n"
        "  -q, --quiet            Suppress generated text output\n",
        argv0);
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %.*s\n", (int)arg.size(), arg.data()); std::exit(2); }
            return argv[++i];
        };
        if (arg == "-m" || arg == "--model") a.model = need();
        else if (arg == "--draft") a.draft = need();
        else if (arg == "--mtp") { a.use_mtp = true; a.load_mtp = true; }
        else if (arg == "--mtp-dev") a.mtp_dev = (std::atoi(need()) != 0);
        else if (arg == "--backend") a.backend = need();
        else if (arg == "-p" || arg == "--prompt") a.prompt = need();
        else if (arg == "-f" || arg == "--file") a.prompt_file = need();
        else if (arg == "-n") a.n_predict = std::max(0, std::atoi(need()));
        else if (arg == "-c") a.n_ctx = std::atoi(need());
        else if (arg == "-b") {
            const int v = std::atoi(need());
            if (v <= 0) {
                std::fprintf(stderr, "kfd-spec: -b must be > 0 (got %d)\n", v);
                return false;
            }
            a.n_batch = v;
        }
        else if (arg == "--n-draft") a.n_draft = std::clamp(std::atoi(need()), 1, 7);
        else if (arg == "-t") a.n_threads = std::max(1, std::atoi(need()));
        else if (arg == "--temp") a.temp = static_cast<float>(std::atof(need()));
        else if (arg == "--seed") a.seed = static_cast<uint32_t>(std::strtoul(need(), nullptr, 10));
        else if (arg == "--draft-cost") a.draft_cost = static_cast<float>(std::atof(need()));
        else if (arg == "--verify-cost") a.verify_costs = need();
        else if (arg == "--no-lookup") { a.use_lookup = false; a.use_sam = false; a.use_cacheback = false; }
        else if (arg == "--sam") a.use_sam = (std::atoi(need()) != 0);
        else if (arg == "--cacheback") a.use_cacheback = (std::atoi(need()) != 0);
        else if (arg == "--factorspec") a.use_factorspec = (std::atoi(need()) != 0);
        else if (arg == "--cascade") a.use_cascade = (std::atoi(need()) != 0);
        else if (arg == "--graft") a.use_graft = (std::atoi(need()) != 0);
        else if (arg == "--tree-budget") a.tree_budget = std::clamp(std::atoi(need()), 1, static_cast<int>(kfd_tree_spec::kMaxTreeNodes));
        else if (arg == "--ddtree") a.ddtree = std::clamp(std::atoi(need()), 0, 32);
        else if (arg == "--ddtree-debug") a.ddtree_debug = (std::atoi(need()) != 0);
        else if (arg == "--dfork") a.use_dfork = (std::atoi(need()) != 0);
        else if (arg == "--dfork-lambda") a.dfork_lambda = static_cast<float>(std::atof(need()));
        else if (arg == "--vocab-trim") a.vocab_trim = std::max(0, std::atoi(need()));
        else if (arg == "--no-adaptive") a.adaptive = false;
        else if (arg == "--ignore-eos") a.ignore_eos = true;
        else if (arg == "-q" || arg == "--quiet") a.quiet = true;
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return false; }
        else { std::fprintf(stderr, "unknown arg: %.*s\n", (int)arg.size(), arg.data()); return false; }
    }
    if (a.model.empty()) {
        print_usage(argv[0]);
        return false;
    }
    if (!a.prompt_file.empty()) {
        std::ifstream ifs(a.prompt_file);
        if (!ifs) {
            std::fprintf(stderr, "failed to open prompt file: %s\n", a.prompt_file.c_str());
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        a.prompt = oss.str();
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) return 1;

    // Load explicit backend library first if requested.
    const char* env_be = std::getenv("GGML_BACKEND_PATH");
    const std::string be_path = !args.backend.empty() ? args.backend : (env_be ? env_be : "");
    llama_backend_init();
    if (!be_path.empty() && !ggml_backend_reg_by_name("KFD0")) {
        if (!ggml_backend_load(be_path.c_str())) {
            std::fprintf(stderr, "kfd-spec: warning: failed to load backend %s\n", be_path.c_str());
        }
    }

    auto mparams_tgt = llama_model_default_params();
    mparams_tgt.n_gpu_layers = 999;
    mparams_tgt.load_mtp = args.load_mtp;

    llama_model* model_tgt = llama_model_load_from_file(args.model.c_str(), mparams_tgt);
    if (!model_tgt) {
        std::fprintf(stderr, "kfd-spec: failed to load target model %s\n", args.model.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model_tgt);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    using ModelNEmbdNextnFn = int32_t (*)(const llama_model*);
    const auto get_n_embd_nextn = reinterpret_cast<ModelNEmbdNextnFn>(dlsym(RTLD_DEFAULT, "llama_model_n_embd_nextn"));
    auto model_n_embd_state = [&](const llama_model* m) -> int32_t {
        if (get_n_embd_nextn) {
            const int32_t v = get_n_embd_nextn(m);
            if (v > 0) return v;
        }
        return llama_model_n_embd_out(m);
    };
    const int32_t n_embd_tgt = llama_model_n_embd(model_tgt);
    const int32_t n_embd_state_tgt = model_n_embd_state(model_tgt);
    int32_t n_embd_state = n_embd_state_tgt;
    int32_t n_embd_state_dft = n_embd_state;
    int32_t n_layer_nextn_dft = 0;

    // Resolve optional libggml-kfd.so hooks before ctx_tgt creation (n_rs_seq=max(1,ddtree-1) satisfies hybrid_idx::seq_rm).
    using SetVocabTrimFn   = int (*)(const void*, const uint32_t*, uint32_t);
    using SetVocabTrimEnFn = int (*)(int);
    using TreeBeginFn      = int (*)(uint32_t, const int32_t*, const uint64_t*, const uint32_t*, int32_t);
    using TreeCommitFn     = int (*)(uint32_t, const int32_t*);
    using TreeEndFn        = void (*)(void);
    void* kfd_dlh = nullptr;
    if (!be_path.empty()) kfd_dlh = dlopen(be_path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (!kfd_dlh) kfd_dlh = dlopen("libggml-kfd.so", RTLD_NOLOAD | RTLD_LAZY);
    if (!kfd_dlh) kfd_dlh = RTLD_DEFAULT;
    TreeBeginFn  tree_begin  = reinterpret_cast<TreeBeginFn>(dlsym(kfd_dlh, "kfd_tree_begin"));
    TreeCommitFn tree_commit = reinterpret_cast<TreeCommitFn>(dlsym(kfd_dlh, "kfd_tree_commit"));
    TreeEndFn    tree_end    = reinterpret_cast<TreeEndFn>(dlsym(kfd_dlh, "kfd_tree_end"));
    bool use_ddtree = (args.ddtree > 0);
    if (use_ddtree && (!tree_begin || !tree_commit || !tree_end)) {
        std::fprintf(stderr, "kfd-spec: warning: --ddtree %d requested but kfd_tree_* hooks not found; falling back\n", args.ddtree);
        use_ddtree = false;
    }
    if (use_ddtree && args.temp != 0.0f) {
        std::fprintf(stderr, "kfd-spec: warning: --ddtree requires --temp 0 (exact T=0 walk); falling back\n");
        use_ddtree = false;
    }
    if (use_ddtree && args.draft.empty()) {
        std::fprintf(stderr, "kfd-spec: warning: --ddtree requires --draft (DFlash/DFlash2); falling back\n");
        use_ddtree = false;
    }

    auto cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx = static_cast<uint32_t>(args.n_ctx);
    const int max_b_req = std::max({std::max(1, args.n_batch), args.n_draft + 1, use_ddtree ? (args.ddtree + 1) : 1});
    cparams_tgt.n_batch = static_cast<uint32_t>(max_b_req);
    cparams_tgt.n_ubatch = cparams_tgt.n_batch;
    cparams_tgt.n_seq_max = 1;
    cparams_tgt.n_rs_seq = use_ddtree ? static_cast<uint32_t>(std::max(1, args.ddtree - 1)) : static_cast<uint32_t>(args.n_draft + 1); // satisfies hybrid_idx::seq_rm while TreeWY writes 1 slot!
    cparams_tgt.n_threads = args.n_threads;
    cparams_tgt.n_threads_batch = args.n_threads;
    cparams_tgt.no_perf = true;

    llama_context* ctx_tgt = llama_init_from_model(model_tgt, cparams_tgt);
    if (!ctx_tgt) {
        std::fprintf(stderr, "kfd-spec: failed to create target context\n");
        llama_model_free(model_tgt);
        llama_backend_free();
        return 1;
    }

    // Optional draft model / context.
    llama_model* model_dft = nullptr;
    llama_context* ctx_dft = nullptr;
    DraftMode mode = DraftMode::None;
    int32_t n_draft_max = args.n_draft;
    int32_t dflash_block_size = 16;
    int32_t dflash_top_k = 0;
    llama_token dflash_mask_tok = LLAMA_TOKEN_NULL;
    bool dflash_causal = false;
    bool dflash_dev_feat = false;
    const int32_t* tgt_layer_ids = nullptr;
    uint32_t tgt_layer_ids_n = 0;
    int32_t n_embd_dec = 0;
    bool mtp_dev_rows = false;
    int32_t last_tgt_h_row = -1;
    std::vector<float> mtp_pending_h;
    std::vector<float> dflash_feat_buf;

    if (!args.draft.empty() || args.use_mtp) {
        llama_model* d_src = model_tgt;
        if (!args.draft.empty()) {
            auto mparams_dft = llama_model_default_params();
            mparams_dft.n_gpu_layers = 999;
            mparams_dft.load_mtp = true;
            model_dft = llama_model_load_from_file(args.draft.c_str(), mparams_dft);
            if (!model_dft) {
                std::fprintf(stderr, "kfd-spec: failed to load draft model %s\n", args.draft.c_str());
                llama_free(ctx_tgt);
                llama_model_free(model_tgt);
                llama_backend_free();
                return 1;
            }
            d_src = model_dft;
        }
        const auto dvar = llama_model_dflash_variant(d_src);
        if (dvar == LLAMA_DFLASH_VARIANT_DFLASH || dvar == LLAMA_DFLASH_VARIANT_DFLASH2) {
            mode = (dvar == LLAMA_DFLASH_VARIANT_DFLASH2) ? DraftMode::DFlash2 : DraftMode::DFlash;
        } else {
            mode = DraftMode::Mtp;
        }

        auto cparams_dft = llama_context_default_params();
        cparams_dft.n_ctx = static_cast<uint32_t>(args.n_ctx);
        cparams_dft.n_batch = static_cast<uint32_t>(std::max(args.n_batch, args.n_draft + 1));
        cparams_dft.n_ubatch = cparams_dft.n_batch;
        cparams_dft.n_seq_max = 1;
        cparams_dft.n_rs_seq = 0;
        cparams_dft.n_threads = args.n_threads;
        cparams_dft.n_threads_batch = args.n_threads;
        cparams_dft.no_perf = true;
        cparams_dft.ctx_other = ctx_tgt;
        if (mode == DraftMode::Mtp) cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;

        ctx_dft = llama_init_from_model(d_src, cparams_dft);
        if (!ctx_dft) {
            std::fprintf(stderr, "kfd-spec: failed to create draft context\n");
            if (model_dft) llama_model_free(model_dft);
            llama_free(ctx_tgt);
            llama_model_free(model_tgt);
            llama_backend_free();
            return 1;
        }

        if (mode == DraftMode::DFlash || mode == DraftMode::DFlash2) {
            tgt_layer_ids = llama_model_target_layer_ids(d_src);
            tgt_layer_ids_n = llama_model_target_layer_ids_n(d_src);
            n_embd_dec = llama_model_n_embd(d_src);
            dflash_mask_tok = llama_vocab_mask(llama_model_get_vocab(d_src));
            dflash_top_k = llama_model_dflash_selector_top_k(d_src);
            char mbuf[32] = {};
            if (llama_model_meta_val_str(d_src, "dflash.block_size", mbuf, sizeof(mbuf)) >= 0) {
                dflash_block_size = std::max(2, std::atoi(mbuf));
            }
            if (llama_model_meta_val_str(d_src, "dflash.attention.causal", mbuf, sizeof(mbuf)) >= 0) {
                dflash_causal = (std::strcmp(mbuf, "true") == 0);
            }
            n_draft_max = std::min(n_draft_max, std::max(1, dflash_block_size - 1));
            for (uint32_t k = 0; k < tgt_layer_ids_n; ++k) {
                llama_set_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(tgt_layer_ids[k]), true);
            }
            const bool ascending = (tgt_layer_ids_n > 0) &&
                std::adjacent_find(tgt_layer_ids, tgt_layer_ids + tgt_layer_ids_n,
                                   [](int32_t a, int32_t b) { return a >= b; }) == tgt_layer_ids + tgt_layer_ids_n;
            if (ascending) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                dflash_dev_feat = llama_supports_embd_row(ctx_dft);
                if (!dflash_dev_feat) llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
            }
            llama_set_embeddings_nextn(ctx_dft, true, false);
            llama_set_causal_attn(ctx_dft, dflash_causal);
        } else {
            n_embd_state_dft = model_n_embd_state(d_src);
            n_layer_nextn_dft = llama_model_n_layer_nextn(d_src);
            if (n_embd_state_dft > 0) n_embd_state = n_embd_state_dft;
            llama_set_embeddings_nextn(ctx_tgt, true, false);
            llama_set_embeddings_nextn(ctx_dft, true, false);
            if (args.mtp_dev) {
                const bool dev_ok = llama_set_embeddings_nextn_dev(ctx_tgt, true);
                const bool src_ok = dev_ok && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
                mtp_dev_rows = dev_ok && src_ok;
                if (!mtp_dev_rows) {
                    std::fprintf(stderr, "[kfd-spec] note: --mtp-dev 1 unavailable (dev_ok=%d src_ok=%d), falling back to host rows\n",
                                 dev_ok ? 1 : 0, src_ok ? 1 : 0);
                    llama_set_ctx_state_src(ctx_dft, nullptr);
                    llama_set_embeddings_nextn_dev(ctx_tgt, false);
                }
            }
            mtp_pending_h.resize(static_cast<size_t>(std::max(n_embd_state, n_embd_state_dft)));
        }
    }

    if (use_ddtree && (mode != DraftMode::DFlash && mode != DraftMode::DFlash2)) {
        std::fprintf(stderr, "kfd-spec: error: --ddtree currently supports DFlash/DFlash2 drafters\n");
        if (ctx_dft) llama_free(ctx_dft);
        if (model_dft) llama_model_free(model_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_tgt);
        llama_backend_free();
        return 1;
    }

    Dflash2PolicyTable policy = default_policy_table();
    if (args.draft_cost > 0.0f) policy.draft = static_cast<double>(args.draft_cost);
    if (!args.verify_costs.empty() && !parse_csv_costs(args.verify_costs.c_str(), policy.one)) {
        std::fprintf(stderr, "kfd-spec: invalid --verify-cost CSV (expected 8 values)\n");
        return 1;
    }
    const bool sampled = (args.temp > 0.0f);
    Dflash2Calibration cal(policy, sampled);
    Dflash2Costs costs(policy);
    Dflash2Rate rate(costs);

    std::vector<llama_token> prompt_toks = tokenize_text(vocab, args.prompt, true);
    if (prompt_toks.empty()) {
        std::fprintf(stderr, "kfd-spec: empty prompt\n");
        return 1;
    }
    if (static_cast<int64_t>(prompt_toks.size()) + static_cast<int64_t>(std::max(0, args.n_predict)) + std::max(args.n_draft, args.ddtree) + 4 > static_cast<int64_t>(args.n_ctx)) {
        std::fprintf(stderr, "kfd-spec: prompt (%zu) + n_predict (%d) exceeds n_ctx (%d)\n",
                     prompt_toks.size(), args.n_predict, args.n_ctx);
        return 1;
    }

    // Optional VocabTrim dlsym hooks into libggml-kfd.so (100% target-exact, opt-in --vocab-trim K).
    SetVocabTrimFn set_vt = nullptr;
    SetVocabTrimEnFn set_vt_en = nullptr;
    kfd_vocab_trim::VocabTrimTable vtrim;
    uint64_t vt_uploads = 0u;
    if (args.vocab_trim > 0 && ctx_dft) {
        set_vt    = reinterpret_cast<SetVocabTrimFn>(dlsym(kfd_dlh, "kfd_drafter_set_vocab_trim"));
        set_vt_en = reinterpret_cast<SetVocabTrimEnFn>(dlsym(kfd_dlh, "kfd_drafter_set_vocab_trim_enabled"));
        if (set_vt && set_vt_en) {
            set_vt_en(0);
            const llama_vocab* dv = llama_model_get_vocab(llama_get_model(ctx_dft));
            const int32_t dn_v = llama_vocab_n_tokens(dv);
            vtrim.reset(static_cast<uint32_t>(dn_v), static_cast<uint32_t>(args.vocab_trim));
            for (int32_t tid = 0; tid < dn_v; ++tid) {
                if (llama_vocab_is_eog(dv, tid) || llama_vocab_is_control(dv, tid)) {
                    vtrim.add_special(tid);
                }
            }
            vtrim.fill_lowest_ids();
        } else {
            set_vt = nullptr;
            set_vt_en = nullptr;
            std::fprintf(stderr, "kfd-spec: warning: --vocab-trim requested but KFD hooks not found\n");
        }
    }
    struct VocabTrimGuard {
        SetVocabTrimEnFn fn = nullptr;
        explicit VocabTrimGuard(SetVocabTrimEnFn f) : fn(f) { if (fn) fn(1); }
        ~VocabTrimGuard() { if (fn) fn(0); }
    };

    const bool dfork_active = args.use_dfork && use_ddtree;
    if (args.use_dfork && !use_ddtree) {
        std::fprintf(stderr, "kfd-spec: warning: --dfork 1 requires --ddtree > 0; ignoring\n");
    }
    const char* mode_str = (mode == DraftMode::DFlash2) ? "dflash2"
                         : (mode == DraftMode::DFlash)  ? "dflash"
                         : (mode == DraftMode::Mtp)     ? "mtp"
                                                        : "lookup_only";
    std::fprintf(stderr, "[kfd-spec] mode=%s n_rs_seq=%u n_draft=%d ddtree=%d dfork=%d dev_feat=%d mtp_dev=%d lookup=%d adaptive=%d temp=%.2f vocab_trim=%d vt_hook=%d n_embd=%d n_out_tgt=%d n_out_dft=%d nextn=%d\n",
                 mode_str, llama_n_rs_seq(ctx_tgt), n_draft_max, use_ddtree ? args.ddtree : 0,
                 dfork_active ? 1 : 0,
                 dflash_dev_feat ? 1 : 0, mtp_dev_rows ? 1 : 0,
                 args.use_lookup ? 1 : 0, args.adaptive ? 1 : 0, args.temp,
                 args.vocab_trim, (set_vt && set_vt_en) ? 1 : 0,
                 n_embd_tgt, n_embd_state, n_embd_state_dft, n_layer_nextn_dft);

    std::mt19937 rng(args.seed);
    BatchExt b_tgt(ctx_tgt);
    BatchExt b_dft(ctx_dft ? ctx_dft : ctx_tgt);

    llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
    llama_memory_t mem_dft = ctx_dft ? llama_get_memory(ctx_dft) : nullptr;

    auto inject_dflash_rows = [&](int32_t row_beg, int32_t n_rows, llama_pos pos0, const int32_t* row_ids = nullptr) -> bool {
        if (n_rows <= 0) return true;
        b_dft.clear();
        if (dflash_dev_feat) {
            for (int32_t i = 0; i < n_rows; ++i) {
                const int32_t ridx = row_ids ? row_ids[i] : (row_beg + i);
                b_dft.add_embd_row(ridx, pos0 + i, 0, false);
            }
        } else {
            const int32_t n_enc = static_cast<int32_t>(tgt_layer_ids_n) * n_embd_tgt;
            dflash_feat_buf.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_enc));
            for (uint32_t k = 0; k < tgt_layer_ids_n; ++k) {
                const float* layer = llama_get_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(tgt_layer_ids[k]));
                if (!layer) return false;
                for (int32_t i = 0; i < n_rows; ++i) {
                    const int32_t ridx = row_ids ? row_ids[i] : (row_beg + i);
                    std::memcpy(dflash_feat_buf.data() + static_cast<size_t>(i) * n_enc + k * static_cast<size_t>(n_embd_tgt),
                                layer + static_cast<size_t>(ridx) * n_embd_tgt,
                                static_cast<size_t>(n_embd_tgt) * sizeof(float));
                }
            }
            for (int32_t i = 0; i < n_rows; ++i) {
                b_dft.add_embd(dflash_feat_buf.data() + static_cast<size_t>(i) * n_enc,
                               static_cast<size_t>(n_enc), pos0 + i, 0, false);
            }
        }
        return llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft.b) == 0;
    };

    auto sync_mtp_rows = [&](const std::vector<llama_token>& toks_in, int32_t n_rows, llama_pos pos0) -> bool {
        if (n_rows <= 0) return true;
        if (!mtp_dev_rows && n_rows >= 2) {
            const float* h0 = llama_get_embeddings_nextn_ith(ctx_tgt, 0);
            const float* h1 = llama_get_embeddings_nextn_ith(ctx_tgt, 1);
            if (h0 && h1 && (h1 - h0) < static_cast<ptrdiff_t>(n_embd_state)) {
                std::fprintf(stderr, "kfd-spec: target nextn row stride %td < n_embd_state %d (n_out_tgt=%d n_out_dft=%d)\n",
                             h1 - h0, n_embd_state, n_embd_state_tgt, n_embd_state_dft);
                return false;
            }
        }
        const int32_t n_batch_tgt = static_cast<int32_t>(llama_n_batch(ctx_tgt));
        if (mtp_dev_rows) {
            llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt, 1, mtp_pending_h.data());
        }
        b_dft.clear();
        for (int32_t i = 0; i < n_rows; ++i) {
            const int32_t idx = b_dft.add_tok(toks_in[static_cast<size_t>(i)], pos0 + i, 0, false);
            if (mtp_dev_rows) {
                if (!b_dft.set_state_row(idx, i == 0 ? n_batch_tgt : (i - 1))) {
                    std::fprintf(stderr, "kfd-spec: set_state_row failed in sync_mtp_rows (i=%d/%d pos0=%d)\n", i, n_rows, pos0);
                    return false;
                }
            } else {
                const float* hr = (i == 0) ? mtp_pending_h.data() : llama_get_embeddings_nextn_ith(ctx_tgt, i - 1);
                if (!hr) {
                    std::fprintf(stderr, "kfd-spec: null nextn row in sync_mtp_rows (i=%d/%d pos0=%d)\n", i, n_rows, pos0);
                    return false;
                }
                if (!b_dft.set_state(idx, hr, static_cast<size_t>(n_embd_state))) {
                    const int32_t dv = ctx_dft ? llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft))) : 0;
                    std::fprintf(stderr, "kfd-spec: set_state failed in sync_mtp_rows (i=%d idx=%d tok=%d n_vocab_dft=%d n_embd_state=%d n_out_dft=%d)\n",
                                 i, idx, toks_in[static_cast<size_t>(i)], dv, n_embd_state, n_embd_state_dft);
                    return false;
                }
            }
        }
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft.b) != 0) return false;
        last_tgt_h_row = n_rows - 1;
        if (mtp_dev_rows) {
            llama_get_embeddings_nextn_rows(ctx_tgt, n_rows - 1, 1, mtp_pending_h.data());
        } else {
            const float* hl = llama_get_embeddings_nextn_ith(ctx_tgt, n_rows - 1);
            if (!hl) return false;
            std::memcpy(mtp_pending_h.data(), hl, static_cast<size_t>(n_embd_state) * sizeof(float));
        }
        return true;
    };

    // Prompt lookup / AgSpec SAM + StripNumberedLines + Cacheback + FactorSpec.
    PromptLookup lookup;
    PromptLookup view_lookup;
    std::vector<llama_token> view_src;
    kfd_sam::AgSpecLookup sam;
    kfd_factorspec::CachebackLru cacheback;
    kfd_factorspec::JsonSchemaDrafter json_dr;
    if (args.use_lookup || args.use_sam) {
        const auto blocks = args.use_sam ? kfd_sam::strip_numbered_lines(args.prompt)
                                         : strip_numbered_lines(args.prompt);
        if (!blocks.empty()) {
            std::string joined;
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                if (bi > 0) joined += '\n';
                joined += blocks[bi];
            }
            view_src = tokenize_text(vocab, joined, false);
        }
        if (args.use_sam) {
            sam.reserve_session(prompt_toks.size() + static_cast<size_t>(std::max(0, args.n_predict)) + 16u);
            sam.add_workspace(prompt_toks);
            if (!view_src.empty()) sam.add_stripped(view_src);
            sam.extend_batch(prompt_toks.data(), prompt_toks.size());
        } else if (args.use_lookup) {
            lookup.begin_request(prompt_toks.size());
            if (!view_src.empty()) {
                view_lookup.begin_request(0);
                view_lookup.extend(view_src, false);
            }
        }
    }
    if (args.use_cacheback && !prompt_toks.empty()) {
        cacheback.ingest(prompt_toks.data(), prompt_toks.size());
    }
    if (args.use_factorspec) {
        json_dr.feed(args.prompt);
    }
    if (set_vt && set_vt_en && !prompt_toks.empty()) {
        vtrim.add_tokens(prompt_toks.data(), prompt_toks.size());
    }
    kfd_tree_spec::DForkNgramStats dfork_stats;
    kfd_tree_spec::DForkConfig dfork_cfg{};
    if (args.dfork_lambda >= 0.0f) {
        dfork_cfg.lambda_base = args.dfork_lambda;
        dfork_cfg.lambda_max = (args.dfork_lambda == 0.0f) ? 0.0f : std::max(dfork_cfg.lambda_max, args.dfork_lambda);
    }
    if (dfork_active) {
        dfork_stats.set_vocab_hint(static_cast<size_t>(n_vocab));
        if (!prompt_toks.empty()) dfork_stats.observe_sequence(prompt_toks);
    }

    // Prefill prompt in chunks <= n_batch.
    const auto t_pf0 = Clock::now();
    const int32_t n_prompt = static_cast<int32_t>(prompt_toks.size());
    const int32_t prefill_b = std::max(1, args.n_batch);
    for (int32_t off = 0; off < n_prompt; off += prefill_b) {
        const int32_t chunk = std::min(prefill_b, n_prompt - off);
        b_tgt.clear();
        for (int32_t i = 0; i < chunk; ++i) {
            const bool need_l = (off + i == n_prompt - 1);
            b_tgt.add_tok(prompt_toks[static_cast<size_t>(off + i)], off + i, 0, need_l);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b_tgt.b) != 0) {
            std::fprintf(stderr, "kfd-spec: target prefill failed at off=%d\n", off);
            return 1;
        }
        if (mode == DraftMode::DFlash || mode == DraftMode::DFlash2) {
            if (!inject_dflash_rows(0, chunk, off)) {
                std::fprintf(stderr, "kfd-spec: dflash prefill inject failed at off=%d\n", off);
                return 1;
            }
        } else if (mode == DraftMode::Mtp) {
            if (off == 0) {
                std::fill(mtp_pending_h.begin(), mtp_pending_h.end(), 0.0f);
            }
            std::vector<llama_token> slice(prompt_toks.begin() + off, prompt_toks.begin() + off + chunk);
            if (!sync_mtp_rows(slice, chunk, off)) {
                std::fprintf(stderr, "kfd-spec: mtp prefill sync failed at off=%d\n", off);
                return 1;
            }
        }
    }
    const auto t_pf1 = Clock::now();
    const double prefill_ms = ms_since(t_pf0, t_pf1);

    std::vector<llama_token> committed = prompt_toks;
    std::vector<llama_token> generated;
    generated.reserve(static_cast<size_t>(std::max(0, args.n_predict)));

    const float* l0 = llama_get_logits_ith(ctx_tgt, -1);
    llama_token id_last = sample_token(l0, n_vocab, args.temp, rng);
    llama_pos pos = n_prompt;
    generated.push_back(id_last);
    if (set_vt && set_vt_en) vtrim.add_session_token(static_cast<int32_t>(id_last));
    if (dfork_active) dfork_stats.observe_token(static_cast<int32_t>(id_last));
    // Keep SAM & FactorSpec aligned with id_last so round 1 drafts token_{pos+1}, not token_{pos}.
    if (args.use_sam) sam.extend(static_cast<int32_t>(id_last));
    if (args.use_factorspec) json_dr.feed(token_piece(vocab, id_last));
    if (!args.quiet) {
        const std::string pc = token_piece(vocab, id_last);
        std::fwrite(pc.data(), 1, pc.size(), stdout);
        std::fflush(stdout);
    }

    double tot_draft_ms = 0.0;
    double tot_verify_ms = 0.0;
    double tot_rollback_ms = 0.0;
    double tot_sync_dft_ms = 0.0;
    double tot_host_ms = 0.0;
    uint64_t rounds = 0;
    uint64_t proposed_total = 0;
    uint64_t accepted_total = 0;
    uint64_t lookup_rounds = 0;
    uint64_t lookup_accepted = 0;
    uint64_t sam_rounds = 0;
    uint64_t sam_accepted = 0;
    uint64_t cacheback_rounds = 0;
    uint64_t cacheback_accepted = 0;
    uint64_t factorspec_rounds = 0;
    uint64_t factorspec_accepted = 0;
    uint64_t graft_rounds = 0;
    uint64_t cascade_skips = 0;
    uint64_t width_sum = 0;

    std::vector<llama_token> draft_toks;
    std::vector<float> draft_p1;
    std::vector<llama_token> mtp_sync_toks;
    std::vector<std::vector<kfd_tree_spec::MarginalCand>> dd_marginals;
    kfd_tree_spec::DraftTree dtree;
    draft_toks.reserve(64);
    draft_p1.reserve(64);
    mtp_sync_toks.reserve(16);

    auto tok_fn_cb = [&](const std::string& text) -> std::vector<int32_t> {
        return tokenize_text(vocab, text, false);
    };

    const auto t_dec0 = Clock::now();
    while (static_cast<int>(generated.size()) < args.n_predict) {
        if (!args.ignore_eos && llama_vocab_is_eog(vocab, id_last)) break;
        const auto t_r0 = Clock::now();
        ++rounds;

        if (args.use_lookup && !args.use_sam) lookup.extend(committed, sampled);

        draft_toks.clear();
        draft_p1.clear();
        bool from_lookup = false;
        bool from_sam = false;
        bool from_cacheback = false;
        bool from_factorspec = false;
        size_t lookup_start = 0;
        const int remain = args.n_predict - static_cast<int>(generated.size());
        const int max_d = std::min(n_draft_max, std::max(0, remain));

        // 1. Zero-drafter retrieval / structural fast paths: FactorSpec > SAM > PromptLookup > Cacheback.
        if (args.use_factorspec && json_dr.in_json() && max_d > 0) {
            auto ftoks = json_dr.draft_tokens(tok_fn_cb, static_cast<size_t>(max_d));
            if (!ftoks.empty()) {
                for (int32_t tk : ftoks) {
                    draft_toks.push_back(static_cast<llama_token>(tk));
                    draft_p1.push_back(0.95f);
                }
                from_factorspec = true;
                ++factorspec_rounds;
            }
        }
        if (!from_factorspec && args.use_sam && max_d > 0) {
            auto sd = sam.draft_next(static_cast<size_t>(max_d), !sampled, true);
            if (!sd.tokens.empty()) {
                for (int32_t tk : sd.tokens) {
                    draft_toks.push_back(static_cast<llama_token>(tk));
                    draft_p1.push_back(1.0f);
                }
                from_sam = true;
                ++sam_rounds;
            }
        }
        if (!from_factorspec && !from_sam && args.use_lookup && !args.use_sam && max_d > 0) {
            const size_t min_m = sampled ? PromptLookup::kSampledMinMatch : PromptLookup::kMinMatch;
            auto m = lookup.find_in(committed, committed, &id_last, 1, min_m, true);
            const std::vector<llama_token>* src_vec = &committed;
            if (m.length == 0 && !view_src.empty()) {
                m = view_lookup.find_in(view_src, committed, &id_last, 1, min_m, false);
                src_vec = &view_src;
            }
            if (m.length > 0 && m.start < src_vec->size()) {
                const size_t take = std::min<size_t>(static_cast<size_t>(max_d), src_vec->size() - m.start);
                for (size_t k = 0; k < take; ++k) {
                    draft_toks.push_back((*src_vec)[m.start + k]);
                    draft_p1.push_back(1.0f);
                }
                from_lookup = !draft_toks.empty();
                lookup_start = m.start;
                if (from_lookup) ++lookup_rounds;
            }
        }
        if (!from_factorspec && !from_sam && !from_lookup && args.use_cacheback && max_d > 0) {
            std::array<int32_t, kfd_factorspec::CachebackLru::kMaxN> cb_q{};
            const size_t n_prev = std::min(committed.size(), kfd_factorspec::CachebackLru::kMaxN - 1u);
            for (size_t qi = 0; qi < n_prev; ++qi) {
                cb_q[qi] = committed[committed.size() - n_prev + qi];
            }
            cb_q[n_prev] = id_last;
            auto ch = cacheback.lookup(cb_q.data(), n_prev + 1u, static_cast<size_t>(max_d));
            if (ch.n_len >= 5u && ch.fails < 2u && !ch.tokens.empty()) {
                for (int32_t tk : ch.tokens) {
                    draft_toks.push_back(static_cast<llama_token>(tk));
                    draft_p1.push_back(0.85f);
                }
                from_cacheback = true;
                ++cacheback_rounds;
            }
        }
        const bool from_retrieval = from_factorspec || from_sam || from_lookup || from_cacheback;

        // 2. Neural drafter (DFlash / DFlash2 / MTP) when retrieval did not fire.
        dd_marginals.clear();
        const auto t_d0 = Clock::now();
        if (!from_retrieval && ctx_dft && max_d > 0) {
            if (set_vt && set_vt_en) {
                if (const auto* d_ids = vtrim.take_dirty_ids(16u)) {
                    set_vt(nullptr, d_ids->data(), static_cast<uint32_t>(d_ids->size()));
                    ++vt_uploads;
                }
            }
            VocabTrimGuard vt_guard(set_vt_en);
            if (mode == DraftMode::DFlash2 || mode == DraftMode::DFlash) {
                b_dft.clear();
                const int32_t n_blk = max_d + 1;
                for (int32_t i = 0; i < n_blk; ++i) {
                    b_dft.add_tok(i == 0 ? id_last : dflash_mask_tok, pos + i, 0, mode == DraftMode::DFlash);
                }
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft.b) == 0) {
                    if (mode == DraftMode::DFlash2) {
                        const float* lattice = llama_get_embeddings_nextn(ctx_dft);
                        if (lattice && dflash_top_k > 0) {
                            int32_t pred = 0;
                            for (int32_t i = 1; i < n_blk; ++i) {
                                const float* row = lattice + static_cast<size_t>(i) * static_cast<size_t>(n_embd_dec);
                                const size_t off_sc = static_cast<size_t>(dflash_top_k) + static_cast<size_t>(pred) * static_cast<size_t>(dflash_top_k);
                                if (off_sc + static_cast<size_t>(dflash_top_k) > static_cast<size_t>(n_embd_dec)) break;
                                const float* scores = row + off_sc;
                                pred = static_cast<int32_t>(std::max_element(scores, scores + dflash_top_k) - scores);
                                float s_max = scores[pred];
                                float sum = 0.0f;
                                for (int32_t k = 0; k < dflash_top_k; ++k) sum += std::exp(scores[k] - s_max);
                                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
                                draft_toks.push_back(static_cast<llama_token>(row[pred]));
                                draft_p1.push_back(inv_sum);
                                if (use_ddtree) {
                                    std::vector<kfd_tree_spec::MarginalCand> cands;
                                    cands.reserve(static_cast<size_t>(dflash_top_k));
                                    for (int32_t k = 0; k < dflash_top_k; ++k) {
                                        cands.push_back({static_cast<int32_t>(row[k]), std::exp(scores[k] - s_max) * inv_sum});
                                    }
                                    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.prob > b.prob; });
                                    if (cands.size() > 4u) cands.resize(4u);
                                    dd_marginals.push_back(std::move(cands));
                                }
                            }
                        }
                    } else {
                        const int32_t dn_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                        for (int32_t i = 1; i < n_blk; ++i) {
                            const float* dl = llama_get_logits_ith(ctx_dft, i);
                            if (!dl) break;
                            if (use_ddtree) {
                                const int32_t k_top = std::min<int32_t>(4, dn_vocab);
                                if (dn_vocab <= 0 || k_top <= 0) break;
                                int32_t top_i[4] = {0, 0, 0, 0};
                                float top_v[4] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                                  -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
                                for (int32_t tv = 0; tv < dn_vocab; ++tv) {
                                    const float lv = dl[tv];
                                    if (lv > top_v[k_top - 1]) {
                                        int ins = k_top - 1;
                                        while (ins > 0 && lv > top_v[ins - 1]) {
                                            top_v[ins] = top_v[ins - 1];
                                            top_i[ins] = top_i[ins - 1];
                                            --ins;
                                        }
                                        top_v[ins] = lv;
                                        top_i[ins] = tv;
                                    }
                                }
                                if (!std::isfinite(top_v[0])) {
                                    draft_toks.push_back(static_cast<llama_token>(top_i[0]));
                                    draft_p1.push_back(1.0f);
                                    dd_marginals.push_back({{top_i[0], 1.0f}});
                                } else {
                                    double sum = 0.0;
                                    for (int32_t tv = 0; tv < dn_vocab; ++tv) {
                                        const float d = dl[tv] - top_v[0];
                                        if (d > -30.0f) sum += std::exp(static_cast<double>(d));
                                    }
                                    const double inv_s = sum > 0.0 ? (1.0 / sum) : 1.0;
                                    draft_toks.push_back(static_cast<llama_token>(top_i[0]));
                                    draft_p1.push_back(static_cast<float>(inv_s));
                                    std::vector<kfd_tree_spec::MarginalCand> cands;
                                    cands.reserve(static_cast<size_t>(k_top));
                                    for (int32_t c_i = 0; c_i < k_top; ++c_i) {
                                        const float p = static_cast<float>(std::exp(static_cast<double>(top_v[c_i] - top_v[0])) * inv_s);
                                        if (p > 0.0f) cands.push_back({top_i[c_i], p});
                                    }
                                    dd_marginals.push_back(std::move(cands));
                                }
                            } else {
                                float p1 = 1.0f;
                                draft_toks.push_back(argmax_logits(dl, dn_vocab, &p1));
                                draft_p1.push_back(p1);
                            }
                        }
                    }
                }
            } else if (mode == DraftMode::Mtp) {
                llama_token cur = id_last;
                std::vector<float> chain_h = mtp_pending_h;
                const int32_t n_batch_tgt = static_cast<int32_t>(llama_n_batch(ctx_tgt));
                for (int i = 0; i < max_d; ++i) {
                    b_dft.clear();
                    const int32_t idx = b_dft.add_tok(cur, pos + i, 0, true);
                    if (mtp_dev_rows) {
                        int32_t src_row = n_batch_tgt;
                        if (i == 0 && last_tgt_h_row >= 0) {
                            src_row = last_tgt_h_row;
                        } else {
                            llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt, 1, chain_h.data());
                        }
                        if (!b_dft.set_state_row(idx, src_row)) {
                            std::fprintf(stderr, "kfd-spec: set_state_row failed in mtp draft (pos=%d i=%d row=%d)\n", pos, i, src_row);
                            break;
                        }
                    } else {
                        if (!b_dft.set_state(idx, chain_h.data(), static_cast<size_t>(n_embd_state))) {
                            std::fprintf(stderr, "kfd-spec: set_state failed in mtp draft (pos=%d i=%d n_embd_state=%d)\n", pos, i, n_embd_state);
                            break;
                        }
                    }
                    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft.b) != 0) break;
                    const float* dl = llama_get_logits_ith(ctx_dft, 0);
                    if (!dl) break;
                    float p1 = 1.0f;
                    cur = argmax_logits(dl, n_vocab, &p1);
                    draft_toks.push_back(cur);
                    draft_p1.push_back(p1);
                    const float* hn = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                    if (!hn) break;
                    std::memcpy(chain_h.data(), hn, static_cast<size_t>(n_embd_state) * sizeof(float));
                }
            }
        }
        const auto t_d1 = Clock::now();
        tot_draft_ms += ms_since(t_d0, t_d1);

        // 3. Build DDTree (+ optional Graft chain within linear verify budget)
        //    and select verify width via Cascade (opt-in) or Dinkelbach long-run rate.
        int verify_w = static_cast<int>(draft_toks.size());
        bool tree_active_rnd = false;
        if (use_ddtree) {
            if (from_retrieval || dd_marginals.empty()) {
                // Build a linear chain tree (handles SAM/Lookup/Cacheback cleanly under n_rs_seq=0).
                const int max_lin = std::min<int>(verify_w, std::max(0, args.ddtree - 1));
                dtree.reset(static_cast<int32_t>(id_last));
                for (int j = 0; j < max_lin; ++j) {
                    const uint32_t u = dtree.n_nodes++;
                    dtree.token[u] = static_cast<int32_t>(draft_toks[static_cast<size_t>(j)]);
                    dtree.parent[u] = static_cast<int32_t>(u - 1u);
                    dtree.depth[u] = static_cast<uint8_t>(u);
                    dtree.from_retrieval[u] = from_retrieval ? 1u : 0u;
                    dtree.prob[u] = j < static_cast<int>(draft_p1.size()) ? draft_p1[static_cast<size_t>(j)] : 1.0f;
                    dtree.cum_prob[u] = dtree.cum_prob[u - 1u] * dtree.prob[u];
                }
                dtree.finalize();
                verify_w = static_cast<int>(dtree.n_nodes) - 1;
            } else if (dfork_active) {
                dtree = kfd_tree_spec::build_dfork_tree(
                    static_cast<int32_t>(id_last), dd_marginals,
                    static_cast<uint32_t>(args.ddtree),
                    static_cast<uint32_t>(dd_marginals.size()),
                    &dfork_stats, committed.data(), committed.size(), dfork_cfg);
                verify_w = static_cast<int>(dtree.n_nodes) - 1;
            } else {
                dtree = kfd_tree_spec::build_ddtree(
                    static_cast<int32_t>(id_last), dd_marginals,
                    static_cast<uint32_t>(args.ddtree),
                    static_cast<uint32_t>(dd_marginals.size()));
                verify_w = static_cast<int>(dtree.n_nodes) - 1;
            }
            const bool tree_is_linear = dtree.n_nodes > 0u &&
                                        (dtree.depth[dtree.n_nodes - 1u] + 1u == dtree.n_nodes);
            tree_active_rnd = dtree.is_valid() && dtree.n_nodes >= 1u && dtree.n_nodes <= 32u &&
                              !(from_retrieval && tree_is_linear);
            if (!dtree.is_valid() || dtree.n_nodes == 0u || dtree.n_nodes > 32u) {
                std::fprintf(stderr, "kfd-spec: invalid DDTree (n_nodes=%u)\n", dtree.n_nodes);
                return 1;
            }
        } else if (!from_retrieval && !draft_toks.empty()) {
            dd_marginals.clear();
            dd_marginals.reserve(draft_toks.size());
            for (size_t j = 0; j < draft_toks.size(); ++j) {
                dd_marginals.push_back({kfd_tree_spec::MarginalCand{
                    static_cast<int32_t>(draft_toks[j]),
                    j < draft_p1.size() ? draft_p1[j] : 1.0f}});
            }
            const uint32_t eff_budget = static_cast<uint32_t>(std::min<int>(
                args.tree_budget, static_cast<int>(draft_toks.size()) + 1));
            dtree = kfd_tree_spec::build_ddtree(
                static_cast<int32_t>(id_last), dd_marginals, eff_budget,
                static_cast<uint32_t>(draft_toks.size()));
            if (args.use_graft && args.use_sam && static_cast<int>(dtree.n_nodes) <= max_d) {
                const auto gr = kfd_tree_spec::graft_sam(
                    dtree, sam, static_cast<uint32_t>(max_d + 1),
                    static_cast<uint32_t>(max_d), !sampled);
                if (gr.grafted_nodes > 0 && dtree.n_nodes > 1u &&
                    dtree.depth[dtree.n_nodes - 1u] + 1u == dtree.n_nodes) {
                    draft_toks.clear();
                    draft_p1.clear();
                    for (uint32_t u = 1u; u < dtree.n_nodes; ++u) {
                        draft_toks.push_back(static_cast<llama_token>(dtree.token[u]));
                        draft_p1.push_back(dtree.prob[u]);
                    }
                    verify_w = static_cast<int>(draft_toks.size());
                    ++graft_rounds;
                }
            }
            if (args.use_cascade && verify_w > 0) {
                kfd_tree_spec::MoECostParams mp{};
                const int w_hi = std::min(8, verify_w + 1);
                mp.base_step_ms = costs.verify(1, static_cast<uint32_t>(pos));
                mp.draft_ms = costs.draft();
                // costs.verify(w) already includes active MoE expert marginal DRAM cost; zero out
                // unique_expert_cost_ms to avoid double-counting coupon-collector penalty.
                mp.per_node_extra_ms = std::max(0.05, (costs.verify(w_hi, static_cast<uint32_t>(pos)) - mp.base_step_ms) /
                                                      static_cast<double>(std::max(1, w_hi - 1)));
                mp.unique_expert_cost_ms = 0.0;
                const auto dec = kfd_tree_spec::cascade_select_budget(dtree, mp);
                if (!dec.use_sd) {
                    verify_w = 0;
                    ++cascade_skips;
                } else {
                    verify_w = std::min<int>(verify_w, static_cast<int>(dec.best_budget) - 1);
                }
            } else if (args.adaptive && verify_w > 0) {
                verify_w = choose_dflash2_width_at_rate(
                    draft_p1.data(), verify_w, cal, costs,
                    static_cast<uint32_t>(pos), rate.rate(), !sampled);
            }
        }
        width_sum += static_cast<uint64_t>(verify_w);
        proposed_total += static_cast<uint64_t>(verify_w);

        // 4. Target verify (TreeWY branching batch when --ddtree > 0, else linear anchor + verify_w).
        const auto t_v0 = Clock::now();
        int32_t tree_path_ids[32] = {};
        uint32_t tree_path_len = 0u;
        uint32_t tree_max_depth = 0u;
        if (tree_active_rnd) {
            uint32_t depth_u32[32] = {};
            for (uint32_t u = 0u; u < dtree.n_nodes; ++u) {
                depth_u32[u] = dtree.depth[u];
                tree_max_depth = std::max<uint32_t>(tree_max_depth, depth_u32[u]);
            }
            if (!tree_begin(dtree.n_nodes, dtree.parent.data(), dtree.mask.data(), depth_u32, pos)) {
                std::fprintf(stderr, "kfd-spec: kfd_tree_begin failed at pos=%d n_nodes=%u\n", pos, dtree.n_nodes);
                return 1;
            }
            b_tgt.clear();
            for (uint32_t u = 0u; u < dtree.n_nodes; ++u) {
                b_tgt.add_tok(static_cast<llama_token>(dtree.token[u]), pos + static_cast<llama_pos>(u), 0, true);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b_tgt.b) != 0) {
                tree_end();
                std::fprintf(stderr, "kfd-spec: target tree verify failed at pos=%d n_nodes=%u\n", pos, dtree.n_nodes);
                return 1;
            }
        } else {
            b_tgt.clear();
            b_tgt.add_tok(id_last, pos, 0, true);
            for (int j = 0; j < verify_w; ++j) {
                b_tgt.add_tok(draft_toks[static_cast<size_t>(j)], pos + j + 1, 0, true);
            }
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b_tgt.b) != 0) {
                std::fprintf(stderr, "kfd-spec: target verify failed at pos=%d w=%d\n", pos, verify_w);
                return 1;
            }
        }
        const auto t_v1 = Clock::now();
        tot_verify_ms += ms_since(t_v0, t_v1);
        last_tgt_h_row = -1;

        // 5. Exact acceptance check.
        int n_acc = 0;
        llama_token t_next = id_last;
        if (tree_active_rnd) {
            uint32_t cur = 0u;
            draft_toks.clear();
            while (tree_path_len < dtree.n_nodes) {
                tree_path_ids[tree_path_len++] = static_cast<int32_t>(cur);
                const float* lv = llama_get_logits_ith(ctx_tgt, static_cast<int32_t>(cur));
                const llama_token tok_tgt = argmax_logits(lv, n_vocab);
                const uint32_t child = dtree.find_child(cur, static_cast<int32_t>(tok_tgt));
                if (child == UINT32_MAX) {
                    t_next = tok_tgt;
                    break;
                }
                draft_toks.push_back(tok_tgt);
                cur = child;
            }
            n_acc = static_cast<int>(draft_toks.size());
            if (args.ddtree_debug && rounds <= 5u) {
                std::fprintf(stderr, "[ddtree-dbg] round=%llu nodes=%u path_len=%u depth=%d max_depth=%u\n",
                             static_cast<unsigned long long>(rounds), dtree.n_nodes,
                             tree_path_len, n_acc, tree_max_depth);
            }
        } else {
            for (int j = 0; j < verify_w; ++j) {
                const float* lv = llama_get_logits_ith(ctx_tgt, j);
                const llama_token tok_tgt = sample_token(lv, n_vocab, args.temp, rng);
                const bool ok = (tok_tgt == draft_toks[static_cast<size_t>(j)]);
                if (!from_retrieval && j < static_cast<int>(draft_p1.size())) {
                    cal.observe(draft_p1[static_cast<size_t>(j)], ok);
                }
                if (ok) {
                    ++n_acc;
                } else {
                    t_next = tok_tgt;
                    break;
                }
            }
            if (n_acc == verify_w) {
                const float* lv = llama_get_logits_ith(ctx_tgt, verify_w);
                t_next = sample_token(lv, n_vocab, args.temp, rng);
            }
        }
        accepted_total += static_cast<uint64_t>(n_acc);
        if (from_sam) {
            sam_accepted += static_cast<uint64_t>(n_acc);
            sam.record_outcome(static_cast<size_t>(verify_w), static_cast<size_t>(n_acc));
        } else if (from_lookup) {
            lookup_accepted += static_cast<uint64_t>(n_acc);
            lookup.observe(lookup_start, static_cast<size_t>(verify_w), static_cast<size_t>(n_acc));
        } else if (from_cacheback) {
            cacheback_accepted += static_cast<uint64_t>(n_acc);
            cacheback.record_outcome(static_cast<size_t>(verify_w), static_cast<size_t>(n_acc));
        } else if (from_factorspec) {
            factorspec_accepted += static_cast<uint64_t>(n_acc);
        } else {
            rate.observe(static_cast<uint32_t>(n_acc + 1), static_cast<uint32_t>(verify_w), static_cast<uint32_t>(pos));
        }

        // 6. Commit/rollback rejected tail + sync drafter KV.
        const auto t_rb0 = Clock::now();
        if (tree_active_rnd) {
            if (!tree_commit(tree_path_len, tree_path_ids)) {
                tree_end();
                std::fprintf(stderr, "kfd-spec: kfd_tree_commit failed at pos=%d path_len=%u\n", pos, tree_path_len);
                return 1;
            }
            if (tree_path_len < dtree.n_nodes) {
                if (!llama_memory_seq_rm(mem_tgt, 0, pos + static_cast<llama_pos>(tree_path_len), -1)) {
                    std::fprintf(stderr, "kfd-spec: warning: seq_rm(0, %d, -1) returned false under --ddtree\n",
                                 pos + static_cast<int>(tree_path_len));
                }
            }
        } else if (n_acc < verify_w) {
            llama_memory_seq_rm(mem_tgt, 0, pos + n_acc + 1, -1);
        }
        const auto t_sd0 = Clock::now();
        tot_rollback_ms += ms_since(t_rb0, t_sd0);
        if (ctx_dft) {
            llama_memory_seq_rm(mem_dft, 0, pos, -1);
            if (mode == DraftMode::DFlash || mode == DraftMode::DFlash2) {
                if (!inject_dflash_rows(0, n_acc + 1, pos, tree_active_rnd ? tree_path_ids : nullptr)) {
                    std::fprintf(stderr, "kfd-spec: dflash row inject failed at pos=%d\n", pos);
                    return 1;
                }
            } else if (mode == DraftMode::Mtp) {
                mtp_sync_toks.clear();
                mtp_sync_toks.push_back(id_last);
                for (int j = 0; j < n_acc; ++j) mtp_sync_toks.push_back(draft_toks[static_cast<size_t>(j)]);
                if (!sync_mtp_rows(mtp_sync_toks, n_acc + 1, pos)) {
                    std::fprintf(stderr, "kfd-spec: mtp row sync failed at pos=%d\n", pos);
                    return 1;
                }
            }
        }
        const auto t_rb1 = Clock::now();
        tot_sync_dft_ms += ms_since(t_sd0, t_rb1);

        // 7. Commit accepted tokens + bonus token into history / SAM / Cacheback / FactorSpec.
        bool hit_eog = false;
        const size_t cb_prev = committed.size();
        committed.push_back(id_last);
        for (int j = 0; j < n_acc && static_cast<int>(generated.size()) < args.n_predict; ++j) {
            const llama_token tk = draft_toks[static_cast<size_t>(j)];
            committed.push_back(tk);
            if (args.use_sam) sam.extend(static_cast<int32_t>(tk));
            if (args.use_factorspec) json_dr.feed(token_piece(vocab, tk));
            if (set_vt && set_vt_en) vtrim.add_session_token(static_cast<int32_t>(tk));
            if (dfork_active) dfork_stats.observe_token(static_cast<int32_t>(tk));
            generated.push_back(tk);
            if (!args.quiet) {
                const std::string pc = token_piece(vocab, tk);
                std::fwrite(pc.data(), 1, pc.size(), stdout);
            }
            if (!args.ignore_eos && llama_vocab_is_eog(vocab, tk)) {
                hit_eog = true;
                break;
            }
        }
        if (args.use_cacheback && committed.size() > cb_prev) {
            const size_t p_lo = std::max(cb_prev, kfd_factorspec::CachebackLru::kMinN);
            for (size_t p_i = p_lo; p_i < committed.size(); ++p_i) {
                cacheback.record_at(committed.data(), committed.size(), p_i);
            }
        }
        if (!hit_eog && static_cast<int>(generated.size()) < args.n_predict) {
            generated.push_back(t_next);
            if (args.use_sam) sam.extend(static_cast<int32_t>(t_next));
            if (args.use_factorspec) json_dr.feed(token_piece(vocab, t_next));
            if (set_vt && set_vt_en) vtrim.add_reject_token(static_cast<int32_t>(t_next));
            if (dfork_active) dfork_stats.observe_token(static_cast<int32_t>(t_next));
            if (!args.quiet) {
                const std::string pc = token_piece(vocab, t_next);
                std::fwrite(pc.data(), 1, pc.size(), stdout);
                std::fflush(stdout);
            }
            if (!args.ignore_eos && llama_vocab_is_eog(vocab, t_next)) {
                hit_eog = true;
            }
        }
        pos += n_acc + 1;
        id_last = t_next;

        const auto t_r1 = Clock::now();
        const double r_ms = ms_since(t_r0, t_r1);
        const double known = ms_since(t_d0, t_d1) + ms_since(t_v0, t_v1) + ms_since(t_rb0, t_rb1);
        tot_host_ms += std::max(0.0, r_ms - known);
        if (hit_eog) {
            if (!args.quiet) std::fflush(stdout);
            break;
        }
    }
    const auto t_dec1 = Clock::now();
    const double decode_ms = ms_since(t_dec0, t_dec1);

    if (!args.quiet) std::fprintf(stdout, "\n");
    const double n_gen = static_cast<double>(generated.size());
    const double n_rnd = static_cast<double>(std::max<uint64_t>(rounds, 1));
    const double acc_pct = proposed_total ? (100.0 * static_cast<double>(accepted_total) / static_cast<double>(proposed_total)) : 0.0;
    std::fprintf(stderr,
        "[kfd-spec] prefill=%d tok %.2f ms (%.2f t/s)\n"
        "[kfd-spec] decode=%llu tok %.2f ms (%.2f t/s) rounds=%llu tok/step=%.3f accept=%llu/%llu (%.2f%%) avg_w=%.2f\n"
        "[kfd-spec] breakdown/step: draft=%.3fms verify=%.3fms rollback=%.3fms sync_dft=%.3fms host=%.3fms "
        "(totals: draft=%.1f verify=%.1f rollback=%.1f sync_dft=%.1f host=%.1f ms)\n"
        "[kfd-spec] lookup_rounds=%llu lookup_accepted=%llu sam_rounds=%llu sam_accepted=%llu "
        "cacheback_hits=%llu/%llu factorspec_hits=%llu/%llu graft_rounds=%llu cascade_skips=%llu hash=%016llx\n",
        n_prompt, prefill_ms, prefill_ms > 0.0 ? (1000.0 * n_prompt / prefill_ms) : 0.0,
        static_cast<unsigned long long>(generated.size()), decode_ms,
        decode_ms > 0.0 ? (1000.0 * n_gen / decode_ms) : 0.0,
        static_cast<unsigned long long>(rounds), n_gen / n_rnd,
        static_cast<unsigned long long>(accepted_total),
        static_cast<unsigned long long>(proposed_total), acc_pct,
        static_cast<double>(width_sum) / n_rnd,
        tot_draft_ms / n_rnd, tot_verify_ms / n_rnd, tot_rollback_ms / n_rnd, tot_sync_dft_ms / n_rnd, tot_host_ms / n_rnd,
        tot_draft_ms, tot_verify_ms, tot_rollback_ms, tot_sync_dft_ms, tot_host_ms,
        static_cast<unsigned long long>(lookup_rounds),
        static_cast<unsigned long long>(lookup_accepted),
        static_cast<unsigned long long>(sam_rounds),
        static_cast<unsigned long long>(sam_accepted),
        static_cast<unsigned long long>(cacheback_accepted),
        static_cast<unsigned long long>(cacheback_rounds),
        static_cast<unsigned long long>(factorspec_accepted),
        static_cast<unsigned long long>(factorspec_rounds),
        static_cast<unsigned long long>(graft_rounds),
        static_cast<unsigned long long>(cascade_skips),
        static_cast<unsigned long long>(fnv1a_tokens(generated)));
    if (args.vocab_trim > 0) {
        std::fprintf(stderr, "[kfd-spec] vocab_trim=%d uploads=%llu active=%zu\n",
                     args.vocab_trim, static_cast<unsigned long long>(vt_uploads), vtrim.size());
    }

    if (ctx_dft) {
        if (mtp_dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(ctx_tgt, false);
        }
        llama_free(ctx_dft);
    }
    if (model_dft) llama_model_free(model_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_tgt);
    llama_backend_free();
    return 0;
}
