#include "kfd_c11.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>

namespace kfd_c11 {
namespace {

constexpr unsigned kPairs = 1024;
constexpr unsigned kCodedPairs = 192;
constexpr unsigned kLanes = 32;
constexpr unsigned kSteps = kChunkK / (4 * kLanes); // 16
constexpr int kMaxField = 30;
constexpr int kMaxShift = 8;
constexpr unsigned kShifts = 2 * kMaxShift + 1;
constexpr uint8_t kUnfit = 0xff;

static uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
static float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 float32 -> binary16 (round-to-nearest-even) -> float32 bits (upper 16 bits = exact BF16).
static uint32_t round_bf16_via_f16(uint32_t b) {
    const uint32_t u = b << 16;
    const uint32_t sign = (u >> 31) & 1u;
    const int exp = static_cast<int>((u >> 23) & 0xffu);
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xff) {
        return (sign << 15) | 0x7f80u | (mant ? 0x0040u : 0u);
    }
    const int f16_exp = exp - 127 + 15;
    if (f16_exp >= 31) {
        return (sign << 15) | 0x7f80u;
    }
    if (f16_exp <= 0) {
        if (f16_exp < -10) return sign << 15;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - f16_exp; // 14..24
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t sub = m >> shift;
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        if (sub == 0) return sign << 15;
        float fv = std::ldexp(static_cast<float>(sub), -24);
        uint32_t fu = f32_to_u32(fv);
        return (sign << 15) | ((fu >> 16) & 0x7fffu);
    }
    // Round mantissa from 23 bits to 10 bits (shift 13, RNE)
    uint32_t h_m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_m & 1u))) {
        ++h_m;
        if (h_m == 0x400u) {
            h_m = 0;
            const int ne = exp + 1;
            if (ne - 127 + 15 >= 31) return (sign << 15) | 0x7f80u;
            return (sign << 15) | (static_cast<uint32_t>(ne) << 7);
        }
    }
    return (sign << 15) | (static_cast<uint32_t>(exp) << 7) | (h_m >> 3);
}

static const std::vector<uint16_t>& field_table() {
    static const std::vector<uint16_t> tbl = []() {
        std::vector<uint16_t> table(1u << 16);
        for (uint32_t b = 0; b < table.size(); ++b) {
            const uint32_t r = round_bf16_via_f16(b);
            const int e = static_cast<int>((r >> 7) & 0xffu);
            const int field = (e == 0) ? 0 : (e - 102);
            table[b] = static_cast<uint16_t>(
                ((field > kMaxField || field < 0) ? kUnfit : static_cast<uint8_t>(field)) << 8 |
                ((r & 0x7fu) << 1) | (r >> 15));
        }
        (void)u32_to_f32(0u);
        return table;
    }();
    return tbl;
}

static unsigned shifted_pair(unsigned pair, int shift) {
    unsigned a = pair & 31u;
    unsigned b = pair >> 5;
    a = (a != 0) ? static_cast<unsigned>(static_cast<int>(a) + shift) : 0u;
    b = (b != 0) ? static_cast<unsigned>(static_cast<int>(b) + shift) : 0u;
    return a | (b << 5);
}

static std::vector<unsigned> code_lengths(const std::vector<uint64_t>& weights) {
    struct Item {
        uint64_t weight;
        bool leaf;
    };
    const size_t n = weights.size();
    if (n == 1) return {1};
    std::vector<std::vector<Item>> levels;
    levels.reserve(kTableBits);
    for (unsigned l = 0; l < kTableBits; ++l) {
        std::vector<Item> packages;
        if (l != 0) {
            const auto& below = levels.back();
            for (size_t i = 0; i + 1 < below.size(); i += 2) {
                packages.push_back({below[i].weight + below[i + 1].weight, false});
            }
        }
        std::vector<Item> leaves;
        leaves.reserve(n);
        for (uint64_t w : weights) leaves.push_back({w, true});
        levels.emplace_back(leaves.size() + packages.size());
        auto& level = levels.back();
        std::merge(leaves.begin(), leaves.end(), packages.begin(), packages.end(),
                   level.begin(), [](const Item& a, const Item& b) { return a.weight < b.weight; });
    }
    std::vector<unsigned> lengths(n, 0);
    size_t taken = 2 * n - 2;
    for (size_t l = levels.size(); l-- > 0;) {
        const auto leaves = static_cast<size_t>(std::count_if(
            levels[l].begin(), levels[l].begin() + taken,
            [](const Item& it) { return it.leaf; }));
        for (size_t i = 0; i < leaves; ++i) ++lengths[i];
        taken = 2 * (taken - leaves);
    }
    return lengths;
}

struct ExponentCode {
    std::array<uint32_t, kPairs> bits{};
    std::vector<uint32_t> table;
};

static ExponentCode make_code(const std::vector<uint64_t>& counts) {
    std::vector<unsigned> order(kPairs);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return counts[a] > counts[b];
    });
    struct Symbol {
        uint64_t weight;
        unsigned pair;
    };
    std::vector<Symbol> symbols;
    uint64_t escaped = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
    for (unsigned i = 0; i < kCodedPairs && counts[order[i]] != 0; ++i) {
        symbols.push_back({counts[order[i]], order[i]});
        escaped -= counts[order[i]];
    }
    symbols.push_back({std::max<uint64_t>(escaped, 1), kPairs});
    std::stable_sort(symbols.begin(), symbols.end(), [](const Symbol& a, const Symbol& b) {
        return a.weight < b.weight;
    });
    std::vector<uint64_t> weights;
    weights.reserve(symbols.size());
    for (const auto& s : symbols) weights.push_back(s.weight);
    const auto lengths = code_lengths(weights);

    ExponentCode code;
    code.table.assign(size_t{1} << kTableBits, 0);
    uint32_t next = 0;
    unsigned length = lengths.back();
    uint32_t escape = 0;
    for (size_t i = symbols.size(); i-- > 0;) {
        next <<= (lengths[i] - length);
        length = lengths[i];
        uint32_t reversed = 0;
        for (unsigned b = 0; b < length; ++b) {
            reversed |= ((next >> b) & 1u) << (length - 1 - b);
        }
        ++next;
        const unsigned pair = symbols[i].pair;
        uint32_t entry = length;
        if (pair == kPairs) {
            entry |= 0x80000000u;
            escape = reversed | (length << 26);
        } else {
            entry |= ((pair & 31u) << 16) | ((pair >> 5) << 24);
            code.bits[pair] = reversed | (length << 26);
        }
        for (uint32_t u = reversed; u < code.table.size(); u += (1u << length)) {
            code.table[u] = entry;
        }
    }
    const unsigned escape_length = escape >> 26;
    for (unsigned p = 0; p < kPairs; ++p) {
        if (code.bits[p] == 0) {
            code.bits[p] = (escape & 0x3ffffffu) | (p << escape_length) | ((escape_length + 10) << 26);
        }
    }
    return code;
}

template<typename F>
static void parallel_for(size_t count, F&& body) {
    const size_t workers = std::min<size_t>(
        count, std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 32)));
    std::vector<std::thread> threads;
    threads.reserve(workers > 1 ? workers - 1 : 0);
    for (size_t w = 1; w < workers; ++w) {
        threads.emplace_back([&, w] { body(w, count * w / workers, count * (w + 1) / workers); });
    }
    if (workers != 0) body(size_t{0}, size_t{0}, count / workers);
    for (auto& t : threads) t.join();
}

} // namespace

bool encode_bf16(const uint8_t* base, uint32_t n, uint32_t k, size_t nb1, HostData* out) {
    if (!base || !out) return false;
    const bool small_k = (k == 256u || k == 512u || k == 1024u);
    if (!small_k && k != kChunkK && k != 2u * kChunkK) return false;
    if (n < (small_k ? kMinRowsSmallK : kMinRows)) return false;
    if (nb1 < static_cast<size_t>(k) * 2u ||
        ((reinterpret_cast<uintptr_t>(base) | nb1) & 1u) != 0u) return false;
    const size_t m = n;
    const size_t cols = k;
    const size_t rows_per_chunk = small_k ? (kChunkK / cols) : size_t{1};
    const size_t lanes_per_row = kLanes / rows_per_chunk;
    const size_t per_row = small_k ? size_t{1} : (cols / kChunkK);
    if (small_k && (m % rows_per_chunk) != 0) return false;
    const size_t chunks = small_k ? (m / rows_per_chunk) : (m * per_row);
    if (chunks == 0 || (chunks & 1u) != 0) return false;
    const size_t n_shift = small_k ? chunks : m;

    const auto& kFields = field_table();
    constexpr size_t kWorkers = 32;
    auto row_ptr = [&](size_t r) -> const uint16_t* {
        return reinterpret_cast<const uint16_t*>(base + r * nb1);
    };

    std::vector<std::array<uint32_t, 32>> fields(n_shift);
    std::atomic<bool> fits{true};
    parallel_for(n_shift, [&](size_t, size_t first, size_t last) {
        for (size_t s_id = first; s_id < last; ++s_id) {
            auto& h = fields[s_id];
            h.fill(0);
            bool unfit = false;
            for (size_t sr = 0; sr < rows_per_chunk; ++sr) {
                const uint16_t* rp = row_ptr(small_k ? (s_id * rows_per_chunk + sr) : s_id);
                for (size_t i = 0; i < cols; ++i) {
                    const unsigned f = kFields[rp[i]] >> 8;
                    unfit |= (f == kUnfit);
                    ++h[f & 31u];
                }
            }
            if (unfit) fits.store(false, std::memory_order_relaxed);
        }
    });
    if (!fits.load()) return false;

    std::vector<int8_t> shifts(n_shift, 0);
    for (int pass = 0; pass < 2; ++pass) {
        std::array<double, 32> total{};
        for (size_t s_id = 0; s_id < n_shift; ++s_id) {
            for (int f = 1; f <= kMaxField; ++f) {
                if (fields[s_id][f] != 0) total[f + shifts[s_id]] += fields[s_id][f];
            }
        }
        std::array<double, 32> cost{};
        const double sum = std::accumulate(total.begin(), total.end(), 1.0);
        for (int f = 1; f <= kMaxField; ++f) cost[f] = std::log2(sum / (total[f] + 1.0));
        parallel_for(n_shift, [&](size_t, size_t first, size_t last) {
            for (size_t s_id = first; s_id < last; ++s_id) {
                double best = std::numeric_limits<double>::infinity();
                for (int s = -kMaxShift; s <= kMaxShift; ++s) {
                    double bits = 0.0;
                    for (int f = 1; f <= kMaxField; ++f) {
                        if (fields[s_id][f] == 0) continue;
                        if (f + s < 1 || f + s > kMaxField) {
                            bits = std::numeric_limits<double>::infinity();
                            break;
                        }
                        bits += fields[s_id][f] * cost[f + s];
                    }
                    if (bits < best || (s == 0 && bits <= best)) {
                        best = bits;
                        shifts[s_id] = static_cast<int8_t>(s);
                    }
                }
            }
        });
    }
    fields.clear();
    fields.shrink_to_fit();

    std::vector<std::vector<uint64_t>> counted(kWorkers, std::vector<uint64_t>(kShifts * kPairs, 0));
    parallel_for(n_shift, [&](size_t w, size_t first, size_t last) {
        for (size_t s_id = first; s_id < last; ++s_id) {
            uint64_t* row = counted[w].data() + (shifts[s_id] + kMaxShift) * kPairs;
            for (size_t sr = 0; sr < rows_per_chunk; ++sr) {
                const uint16_t* rp = row_ptr(small_k ? (s_id * rows_per_chunk + sr) : s_id);
                for (size_t i = 0; i < cols; i += 2) {
                    const unsigned pair = static_cast<unsigned>((kFields[rp[i]] >> 8) | ((kFields[rp[i + 1]] >> 8) << 5));
                    ++row[pair];
                }
            }
        }
    });
    std::vector<uint64_t> counts(kPairs, 0);
    for (const auto& c : counted) {
        for (unsigned s = 0; s < kShifts; ++s) {
            for (unsigned p = 0; p < kPairs; ++p) {
                if (const auto cnt = c[s * kPairs + p]; cnt != 0) {
                    counts[shifted_pair(p, static_cast<int>(s) - kMaxShift)] += cnt;
                }
            }
        }
    }
    const ExponentCode code = make_code(counts);
    std::vector<std::array<uint32_t, kPairs>> coded(kShifts);
    for (unsigned s = 0; s < kShifts; ++s) {
        for (unsigned p = 0; p < kPairs; ++p) {
            coded[s][p] = code.bits[shifted_pair(p, static_cast<int>(s) - kMaxShift) % kPairs];
        }
    }

    struct Part {
        std::vector<uint32_t> data;
        std::vector<uint16_t> lengths;
        std::vector<uint32_t> streams;
        unsigned longest = 0;
        unsigned shortest = std::numeric_limits<unsigned>::max();
        unsigned window = 0;
    };
    std::vector<Part> parts(kWorkers);
    const size_t units = chunks / 2;
    parallel_for(units, [&](size_t w, size_t first, size_t last) {
        Part& part = parts[w];
        part.data.reserve((last - first) * (kCodeWords + (kCodeWords * 3) / 8));
        std::array<uint32_t, 2 * kChunkK * 21 / 64 + 2> stream{};
        for (size_t u = first; u < last; ++u) {
            const size_t at = part.data.size();
            part.data.resize(at + kCodeWords);
            uint8_t* codes = reinterpret_cast<uint8_t*>(part.data.data() + at);
            for (size_t c = 2 * u; c < 2 * u + 2; ++c) {
                const size_t shift_idx = small_k ? c : (c / per_row);
                const uint16_t* src_full = small_k ? nullptr : (row_ptr(shift_idx) + (c % per_row) * kChunkK);
                const auto& bits_of = coded[shifts[shift_idx] + kMaxShift];
                uint64_t window = 0;
                unsigned held = 2;
                size_t words = 0;
                for (unsigned lane = 0; lane < kLanes; ++lane) {
                    const size_t begin = words * 32 + held;
                    const unsigned sr = small_k ? (lane / static_cast<unsigned>(lanes_per_row)) : 0u;
                    const unsigned sl = small_k ? (lane % static_cast<unsigned>(lanes_per_row)) : lane;
                    const uint16_t* src = small_k ? row_ptr(c * rows_per_chunk + sr) : src_full;
                    const size_t step_w = small_k ? (4u * lanes_per_row) : size_t{128};
                    for (unsigned s = 0; s < kSteps; ++s) {
                        const uint16_t* v = src + s * step_w + sl * 4u;
                        for (unsigned i = 0; i < 4; i += 2) {
                            const uint32_t a = kFields[v[i]];
                            const uint32_t b = kFields[v[i + 1]];
                            uint8_t* cb = codes + s * 128u + lane * 4u + i;
                            cb[0] = static_cast<uint8_t>(a);
                            cb[1] = static_cast<uint8_t>(b);
                            const uint32_t e = bits_of[(a >> 8) | ((b >> 8) << 5)];
                            window |= uint64_t{e & 0x3ffffffu} << held;
                            held += e >> 26;
                            if (held >= 32) {
                                stream[words++] = static_cast<uint32_t>(window);
                                window >>= 32;
                                held -= 32;
                            }
                        }
                    }
                    const auto length = static_cast<unsigned>(words * 32 + held - begin);
                    part.lengths.push_back(static_cast<uint16_t>(length));
                    part.longest = std::max(part.longest, length);
                    part.shortest = std::min(part.shortest, length);
                    part.window = std::max(part.window, static_cast<unsigned>((begin - 2) % 32) + 2 + length);
                }
                if (held != 0) stream[words++] = static_cast<uint32_t>(window);
                codes += kChunkK;
                const size_t code_at = static_cast<size_t>(codes - reinterpret_cast<uint8_t*>(part.data.data()));
                part.streams.push_back(static_cast<uint32_t>(part.data.size()));
                part.data.insert(part.data.end(), stream.begin(), stream.begin() + static_cast<ptrdiff_t>(words));
                codes = reinterpret_cast<uint8_t*>(part.data.data()) + code_at;
            }
        }
    });

    unsigned longest = 0, shortest = std::numeric_limits<unsigned>::max(), max_win = 0;
    size_t total_words = 0;
    for (const auto& p : parts) {
        if (p.lengths.empty()) continue;
        longest = std::max(longest, p.longest);
        shortest = std::min(shortest, p.shortest);
        max_win = std::max(max_win, p.window);
        total_words += p.data.size();
    }
    if (max_win > kStreamWords * 32 || longest - shortest > 255 ||
        total_words >= (size_t{1} << 26) ||
        static_cast<double>(total_words) * 32.0 > kMaxBits * static_cast<double>(m * cols)) {
        return false;
    }

    out->table = code.table;
    out->min_length = shortest;
    out->header_bytes = units * kHeaderBytes;
    out->data_words = total_words + kTailWords;
    out->headers.resize(out->header_bytes);
    out->data.resize(out->data_words);
    std::fill_n(out->data.begin() + static_cast<ptrdiff_t>(total_words), kTailWords, 0u);

    std::vector<size_t> starts(kWorkers, 0);
    for (size_t w = 1; w < kWorkers; ++w) starts[w] = starts[w - 1] + parts[w - 1].data.size();
    parallel_for(units, [&](size_t w, size_t first, size_t last) {
        const auto& part = parts[w];
        if (!part.data.empty()) {
            std::memcpy(out->data.data() + starts[w], part.data.data(), part.data.size() * sizeof(uint32_t));
        }
        for (size_t u = first; u < last; ++u) {
            uint8_t* hdr = out->headers.data() + u * kHeaderBytes;
            for (size_t h = 0; h < 2; ++h) {
                const size_t c = (u - first) * 2 + h;
                const size_t shift_idx = small_k ? (2 * u + h) : ((2 * u + h) / per_row);
                const auto pos = static_cast<uint32_t>(
                    (starts[w] + part.streams[c]) | (static_cast<size_t>(shifts[shift_idx] + 16) << 26));
                std::memcpy(hdr + 4 * h, &pos, 4);
                for (unsigned lane = 0; lane < kLanes; ++lane) {
                    hdr[8 + 2 * lane + h] = static_cast<uint8_t>(part.lengths[c * kLanes + lane] - shortest);
                }
            }
        }
    });
    return true;
}

} // namespace kfd_c11
