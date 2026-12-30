#include "kfd_pack.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Constants matching GGUF v2/v3 and kfd_internal.h CM64/MXFP4 layout
// ---------------------------------------------------------------------------

constexpr uint32_t kGgufMagicLe       = 0x46554747u; // "GGUF"
constexpr uint32_t kGgufDefaultAlign  = 32u;
constexpr uint32_t kGgmlTypeMxfp4     = 39u;
constexpr uint32_t kMxfp4BlockElems   = 32u;
constexpr uint32_t kMxfp4BlockBytes   = 17u; // 1B E8M0 scale + 16B packed 4-bit nibbles
constexpr uint32_t kMaxArrayDepth     = 16u;
constexpr uint32_t kMaxTensorDims     = 4u;
constexpr size_t   kMaxStringBytes    = 64u * 1024u * 1024u;
constexpr size_t   kMaxPreadChunk     = 64u * 1024u * 1024u;

constexpr bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return true;
    *out = a + b;
    return false;
}

constexpr bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return true;
    *out = a * b;
    return false;
}

constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
}

constexpr bool is_pow2_u64(uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

// ---------------------------------------------------------------------------
// CM64/E2/E3/RAW MXFP4 layout (matches src/kfd_internal.h cm64_* bit-for-bit)
// ---------------------------------------------------------------------------

inline uint32_t mxfp4_e2_words(uint32_t k) noexcept {
    const uint32_t kb = k >> 5;
    return (kb + 11u) / 12u;
}

inline uint32_t mxfp4_e3_words(uint32_t k) noexcept {
    const uint32_t kb = k >> 5;
    return (kb + 7u) >> 3;
}

inline bool cm64_e2_fits_isosize(uint32_t k) noexcept {
    const uint32_t stages = k >> 6;
    return mxfp4_e2_words(k) * 4u <= stages * 2u;
}

uint32_t cm64_check_em_slice(const uint8_t* src, uint32_t n, uint32_t k) noexcept {
    const size_t kb = static_cast<size_t>(k >> 5);
    const size_t rb = kb * kMxfp4BlockBytes;
    bool ok2 = (k >= 128u) && cm64_e2_fits_isosize(k);
    bool ok3 = ((k & 255u) == 0u);
    for (uint32_t r = 0u; r < n && (ok2 || ok3); ++r) {
        const uint8_t* sr = src + static_cast<size_t>(r) * rb;
        if (ok2) {
            for (size_t g0 = 0; g0 < kb; g0 += 12u) {
                const size_t ge = std::min(kb, g0 + 12u);
                uint8_t mn = 255u, mx = 0u;
                for (size_t j = g0; j < ge; ++j) {
                    const uint8_t e = sr[j * kMxfp4BlockBytes];
                    if (e < mn) mn = e;
                    if (e > mx) mx = e;
                }
                if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) > 3u) {
                    ok2 = false;
                    break;
                }
            }
        }
        if (ok3) {
            for (size_t g0 = 0; g0 < kb; g0 += 8u) {
                const size_t ge = std::min(kb, g0 + 8u);
                uint8_t mn = 255u, mx = 0u;
                for (size_t j = g0; j < ge; ++j) {
                    const uint8_t e = sr[j * kMxfp4BlockBytes];
                    if (e < mn) mn = e;
                    if (e > mx) mx = e;
                }
                if (static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn) > 7u) {
                    ok3 = false;
                    break;
                }
            }
        }
    }
    return ok2 ? 2u : (ok3 ? 3u : 0u);
}

void cm64_transform_mxfp4(const uint8_t* src,
                          uint8_t*       dst,
                          uint32_t       n,
                          uint32_t       k,
                          bool           to_cm,
                          uint8_t        cm_em) noexcept {
    const size_t stages      = static_cast<size_t>(k >> 6);
    const size_t kb          = stages * 2u;
    const size_t rb          = stages * 34u;
    const size_t q_st_stride = static_cast<size_t>(n) * 32u;
    const size_t q1_off      = static_cast<size_t>(n) * 16u;
    const size_t e_plane_off = stages * q_st_stride;
    const size_t e_st_stride = static_cast<size_t>(n) * 2u;
    const size_t e2_w        = mxfp4_e2_words(k);
    const size_t e3_w        = mxfp4_e3_words(k);
    const size_t e2_stride   = static_cast<size_t>(n) * 4u;

    if (to_cm) {
        if (cm_em == 2u || cm_em == 3u) {
            const size_t e_used = (cm_em == 2u ? e2_w : e3_w) * e2_stride;
            const size_t total  = static_cast<size_t>(n) * rb;
            if (e_plane_off + e_used < total) {
                std::memset(dst + e_plane_off + e_used, 0, total - (e_plane_off + e_used));
            }
        }
        for (uint32_t r = 0u; r < n; ++r) {
            const uint8_t* sr = src + static_cast<size_t>(r) * rb;
            const size_t r16  = static_cast<size_t>(r) * 16u;
            const size_t r2   = static_cast<size_t>(r) * 2u;
            const size_t r4   = static_cast<size_t>(r) * 4u;
            for (size_t st = 0; st < stages; ++st) {
                const uint8_t* sb0 = sr + st * 34u;
                const uint8_t* sb1 = sb0 + 17u;
                std::memcpy(dst + st * q_st_stride + r16,          sb0 + 1u, 16u);
                std::memcpy(dst + st * q_st_stride + q1_off + r16, sb1 + 1u, 16u);
                if (cm_em == 0u) {
                    uint8_t* ep = dst + e_plane_off + st * e_st_stride + r2;
                    ep[0] = sb0[0];
                    ep[1] = sb1[0];
                }
            }
            if (cm_em == 2u) {
                for (size_t gi = 0; gi < e2_w; ++gi) {
                    const size_t g0 = gi * 12u;
                    const size_t ge = std::min(kb, g0 + 12u);
                    uint8_t mn = 255u;
                    for (size_t j = g0; j < ge; ++j) {
                        const uint8_t e = sr[j * 17u];
                        if (e < mn) mn = e;
                    }
                    uint32_t pk = static_cast<uint32_t>(mn);
                    for (size_t j = g0; j < ge; ++j) {
                        const uint32_t d = static_cast<uint32_t>(sr[j * 17u]) - static_cast<uint32_t>(mn);
                        pk |= (d & 3u) << (8u + 2u * static_cast<uint32_t>(j - g0));
                    }
                    std::memcpy(dst + e_plane_off + gi * e2_stride + r4, &pk, 4u);
                }
            } else if (cm_em == 3u) {
                for (size_t gi = 0; gi < e3_w; ++gi) {
                    const size_t g0 = gi * 8u;
                    const size_t ge = std::min(kb, g0 + 8u);
                    uint8_t mn = 255u;
                    for (size_t j = g0; j < ge; ++j) {
                        const uint8_t e = sr[j * 17u];
                        if (e < mn) mn = e;
                    }
                    uint32_t pk = static_cast<uint32_t>(mn);
                    for (size_t j = g0; j < ge; ++j) {
                        const uint32_t d = static_cast<uint32_t>(sr[j * 17u]) - static_cast<uint32_t>(mn);
                        pk |= (d & 7u) << (8u + 3u * static_cast<uint32_t>(j - g0));
                    }
                    std::memcpy(dst + e_plane_off + gi * e2_stride + r4, &pk, 4u);
                }
            }
        }
    } else {
        for (uint32_t r = 0u; r < n; ++r) {
            uint8_t* dr      = dst + static_cast<size_t>(r) * rb;
            const size_t r16 = static_cast<size_t>(r) * 16u;
            const size_t r2  = static_cast<size_t>(r) * 2u;
            const size_t r4  = static_cast<size_t>(r) * 4u;
            for (size_t st = 0; st < stages; ++st) {
                uint8_t* db0 = dr + st * 34u;
                uint8_t* db1 = db0 + 17u;
                if (cm_em == 0u) {
                    const uint8_t* ep = src + e_plane_off + st * e_st_stride + r2;
                    db0[0] = ep[0];
                    db1[0] = ep[1];
                } else if (cm_em == 2u) {
                    const size_t b0 = st * 2u;
                    const size_t b1 = b0 + 1u;
                    uint32_t pk0 = 0u, pk1 = 0u;
                    std::memcpy(&pk0, src + e_plane_off + (b0 / 12u) * e2_stride + r4, 4u);
                    std::memcpy(&pk1, src + e_plane_off + (b1 / 12u) * e2_stride + r4, 4u);
                    db0[0] = static_cast<uint8_t>((pk0 & 0xffu) + ((pk0 >> (8u + 2u * (b0 % 12u))) & 3u));
                    db1[0] = static_cast<uint8_t>((pk1 & 0xffu) + ((pk1 >> (8u + 2u * (b1 % 12u))) & 3u));
                } else {
                    const size_t b0 = st * 2u;
                    const size_t b1 = b0 + 1u;
                    uint32_t pk0 = 0u, pk1 = 0u;
                    std::memcpy(&pk0, src + e_plane_off + (b0 >> 3) * e2_stride + r4, 4u);
                    std::memcpy(&pk1, src + e_plane_off + (b1 >> 3) * e2_stride + r4, 4u);
                    db0[0] = static_cast<uint8_t>((pk0 & 0xffu) + ((pk0 >> (8u + 3u * (b0 & 7u))) & 7u));
                    db1[0] = static_cast<uint8_t>((pk1 & 0xffu) + ((pk1 >> (8u + 3u * (b1 & 7u))) & 7u));
                }
                std::memcpy(db0 + 1u, src + st * q_st_stride + r16,          16u);
                std::memcpy(db1 + 1u, src + st * q_st_stride + q1_off + r16, 16u);
            }
        }
    }
}

kfd_v4::PackDType em_to_pack_dtype(uint8_t cm_em) noexcept {
    if (cm_em == 2u) return kfd_v4::PackDType::MXFP4_CM64_E2;
    if (cm_em == 3u) return kfd_v4::PackDType::MXFP4_CM64_E3;
    return kfd_v4::PackDType::MXFP4_CM64_RAW;
}

uint32_t choose_threads(uint32_t n_slices, size_t slice_bytes) noexcept {
    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t hw_t = std::max<uint32_t>(1u, std::min<uint32_t>(16u, hw == 0u ? 1u : hw));
    const uint32_t mem_t = static_cast<uint32_t>(
        std::max<size_t>(1u, (64ULL << 20) / std::max<size_t>(1u, slice_bytes)));
    return std::min<uint32_t>(hw_t, std::min<uint32_t>(n_slices, mem_t));
}

uint8_t detect_em_parallel(const uint8_t* base, uint32_t n, uint32_t k, uint32_t n_slices, size_t slice_bytes) {
    if (n_slices == 0u) return 0u;
    const uint32_t nt = choose_threads(n_slices, slice_bytes);
    std::atomic<uint32_t> best_a{2u};
    auto chk = [&](uint32_t s0, uint32_t s1) {
        for (uint32_t s = s0; s < s1; ++s) {
            uint32_t cur = best_a.load(std::memory_order_relaxed);
            if (cur == 0u) return;
            const uint32_t em = cm64_check_em_slice(base + static_cast<size_t>(s) * slice_bytes, n, k);
            if (em == 0u) {
                best_a.store(0u, std::memory_order_relaxed);
                return;
            }
            if (em == 3u && cur == 2u) {
                best_a.compare_exchange_strong(cur, 3u, std::memory_order_relaxed);
            }
        }
    };
    if (nt <= 1u) {
        chk(0u, n_slices);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(nt - 1u);
        const uint32_t ch = (n_slices + nt - 1u) / nt;
        for (uint32_t t = 1u; t < nt; ++t) {
            const uint32_t a = std::min(n_slices, t * ch);
            const uint32_t b = std::min(n_slices, (t + 1u) * ch);
            if (a < b) ws.emplace_back(chk, a, b);
        }
        chk(0u, std::min(n_slices, ch));
        for (auto& w : ws) w.join();
    }
    return static_cast<uint8_t>(best_a.load(std::memory_order_relaxed));
}

void transform_inplace_parallel(uint8_t* base,
                                uint32_t n,
                                uint32_t k,
                                uint32_t n_slices,
                                size_t   slice_bytes,
                                uint8_t  cm_em) {
    const uint32_t nt = choose_threads(n_slices, slice_bytes);
    auto work = [&](uint32_t s0, uint32_t s1) {
        std::vector<uint8_t> tmp(slice_bytes, 0u);
        for (uint32_t s = s0; s < s1; ++s) {
            uint8_t* sp = base + static_cast<size_t>(s) * slice_bytes;
            cm64_transform_mxfp4(sp, tmp.data(), n, k, true, cm_em);
            std::memcpy(sp, tmp.data(), slice_bytes);
        }
    };
    if (nt <= 1u) {
        work(0u, n_slices);
    } else {
        std::vector<std::thread> ws;
        ws.reserve(nt - 1u);
        const uint32_t ch = (n_slices + nt - 1u) / nt;
        for (uint32_t t = 1u; t < nt; ++t) {
            const uint32_t a = std::min(n_slices, t * ch);
            const uint32_t b = std::min(n_slices, (t + 1u) * ch);
            if (a < b) ws.emplace_back(work, a, b);
        }
        work(0u, std::min(n_slices, ch));
        for (auto& w : ws) w.join();
    }
}

// ---------------------------------------------------------------------------
// POSIX pread wrapper + bounds-checked GGUF v2/v3 parser
// ---------------------------------------------------------------------------

bool pread_all(int fd, void* dst, size_t len, uint64_t offset, std::string* err) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < len) {
        const size_t chunk = std::min(len - done, kMaxPreadChunk);
        const uint64_t pos = offset + static_cast<uint64_t>(done);
        if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
            if (err) *err = "file offset exceeds off_t range";
            return false;
        }
        const ssize_t n = ::pread(fd, out + done, chunk, static_cast<off_t>(pos));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "unexpected EOF while reading GGUF file";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

class FileReader {
public:
    FileReader(int fd, uint64_t file_size)
        : fd_(fd), file_size_(file_size), buf_(64u * 1024u) {}

    uint64_t tell() const noexcept { return pos_; }
    uint64_t size() const noexcept { return file_size_; }

    bool read_bytes(void* dst, size_t len, std::string* err) {
        uint64_t end = 0u;
        if (add_overflow_u64(pos_, static_cast<uint64_t>(len), &end) || end > file_size_) {
            if (err) *err = "GGUF read past end of file";
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < len) {
            const size_t avail = buf_len_ - buf_pos_;
            if (avail > 0u) {
                const size_t take = std::min(avail, len - done);
                std::memcpy(out + done, buf_.data() + buf_pos_, take);
                buf_pos_ += take;
                pos_     += take;
                done     += take;
                continue;
            }
            if (len - done >= buf_.size()) {
                if (!pread_all(fd_, out + done, len - done, pos_, err)) return false;
                pos_ += (len - done);
                done  = len;
                break;
            }
            const uint64_t rem = file_size_ - pos_;
            const size_t to_read = static_cast<size_t>(std::min<uint64_t>(rem, buf_.size()));
            if (!pread_all(fd_, buf_.data(), to_read, pos_, err)) return false;
            buf_pos_ = 0u;
            buf_len_ = to_read;
        }
        return true;
    }

    bool skip_bytes(uint64_t len, std::string* err) {
        uint64_t end = 0u;
        if (add_overflow_u64(pos_, len, &end) || end > file_size_) {
            if (err) *err = "GGUF skip past end of file";
            return false;
        }
        const uint64_t avail = static_cast<uint64_t>(buf_len_ - buf_pos_);
        if (len <= avail) {
            buf_pos_ += static_cast<size_t>(len);
        } else {
            buf_pos_ = 0u;
            buf_len_ = 0u;
        }
        pos_ = end;
        return true;
    }

    bool read_u32(uint32_t* out, std::string* err) { return read_bytes(out, sizeof(*out), err); }
    bool read_u64(uint64_t* out, std::string* err) { return read_bytes(out, sizeof(*out), err); }

    bool read_string(std::string* out, std::string* err) {
        uint64_t len = 0u;
        if (!read_u64(&len, err)) return false;
        if (len > kMaxStringBytes) {
            if (err) *err = "GGUF string exceeds maximum allowed length";
            return false;
        }
        uint64_t end = 0u;
        if (add_overflow_u64(pos_, len, &end) || end > file_size_) {
            if (err) *err = "GGUF string extends past end of file";
            return false;
        }
        out->resize(static_cast<size_t>(len));
        if (len > 0u && !read_bytes(out->data(), static_cast<size_t>(len), err)) return false;
        return true;
    }

    bool skip_string(std::string* err) {
        uint64_t len = 0u;
        if (!read_u64(&len, err)) return false;
        return skip_bytes(len, err);
    }

private:
    int                  fd_        = -1;
    uint64_t             file_size_ = 0u;
    uint64_t             pos_       = 0u;
    std::vector<uint8_t> buf_;
    size_t               buf_pos_   = 0u;
    size_t               buf_len_   = 0u;
};

enum GgufValueType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

uint64_t gguf_scalar_size(uint32_t vtype) noexcept {
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1u;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2u;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4u;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8u;
        default:                return 0u;
    }
}

bool skip_gguf_value(FileReader& fr, uint32_t vtype, uint32_t depth, std::string* err) {
    if (depth > kMaxArrayDepth) {
        if (err) *err = "GGUF metadata array nesting exceeds limit";
        return false;
    }
    const uint64_t ssz = gguf_scalar_size(vtype);
    if (ssz > 0u) return fr.skip_bytes(ssz, err);
    if (vtype == GGUF_TYPE_STRING) return fr.skip_string(err);
    if (vtype == GGUF_TYPE_ARRAY) {
        uint32_t elem_type = 0u;
        uint64_t count = 0u;
        if (!fr.read_u32(&elem_type, err) || !fr.read_u64(&count, err)) return false;
        const uint64_t esz = gguf_scalar_size(elem_type);
        if (esz > 0u) {
            uint64_t total = 0u;
            if (mul_overflow_u64(count, esz, &total)) {
                if (err) *err = "GGUF array byte size overflow";
                return false;
            }
            return fr.skip_bytes(total, err);
        }
        if (elem_type == GGUF_TYPE_STRING || elem_type == GGUF_TYPE_ARRAY) {
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(fr, elem_type, depth + 1u, err)) return false;
            }
            return true;
        }
        if (err) *err = "invalid GGUF array element type: " + std::to_string(elem_type);
        return false;
    }
    if (err) *err = "invalid GGUF metadata value type: " + std::to_string(vtype);
    return false;
}

struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims = 0u;
    uint64_t    ne[4]  = {1u, 1u, 1u, 1u};
    uint32_t    type   = 0u;
    uint64_t    offset = 0u;
};

struct GgufFile {
    uint32_t                    version     = 0u;
    uint64_t                    alignment   = kGgufDefaultAlign;
    uint64_t                    data_offset = 0u;
    uint64_t                    file_size   = 0u;
    std::vector<GgufTensorInfo> tensors;
};

bool parse_gguf_header(int fd, uint64_t file_size, GgufFile* out, std::string* err) {
    FileReader fr(fd, file_size);
    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint64_t tensor_count = 0u;
    uint64_t kv_count = 0u;
    if (!fr.read_u32(&magic, err) ||
        !fr.read_u32(&version, err) ||
        !fr.read_u64(&tensor_count, err) ||
        !fr.read_u64(&kv_count, err)) {
        return false;
    }
    if (magic != kGgufMagicLe) {
        if (err) *err = "invalid GGUF magic";
        return false;
    }
    if (version != 2u && version != 3u) {
        if (err) *err = "unsupported GGUF version: " + std::to_string(version) + " (expected 2 or 3)";
        return false;
    }
    if (tensor_count > (1u << 24)) {
        if (err) *err = "GGUF tensor_count exceeds sanity limit";
        return false;
    }

    uint64_t alignment = kGgufDefaultAlign;
    std::string key;
    for (uint64_t i = 0; i < kv_count; ++i) {
        if (!fr.read_string(&key, err)) return false;
        uint32_t vtype = 0u;
        if (!fr.read_u32(&vtype, err)) return false;
        if (key == "general.alignment" && vtype == GGUF_TYPE_UINT32) {
            uint32_t a = 0u;
            if (!fr.read_u32(&a, err)) return false;
            if (a == 0u || !is_pow2_u64(a)) {
                if (err) *err = "invalid general.alignment value: " + std::to_string(a);
                return false;
            }
            alignment = a;
        } else if (key == "general.alignment" && vtype == GGUF_TYPE_UINT64) {
            uint64_t a = 0u;
            if (!fr.read_u64(&a, err)) return false;
            if (a == 0u || !is_pow2_u64(a)) {
                if (err) *err = "invalid general.alignment value: " + std::to_string(a);
                return false;
            }
            alignment = a;
        } else {
            if (!skip_gguf_value(fr, vtype, 0u, err)) return false;
        }
    }

    std::vector<GgufTensorInfo> tensors;
    tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufTensorInfo ti{};
        if (!fr.read_string(&ti.name, err)) return false;
        if (!fr.read_u32(&ti.n_dims, err)) return false;
        if (ti.n_dims == 0u || ti.n_dims > kMaxTensorDims) {
            if (err) *err = "invalid n_dims for tensor '" + ti.name + "': " + std::to_string(ti.n_dims);
            return false;
        }
        for (uint32_t d = 0u; d < ti.n_dims; ++d) {
            if (!fr.read_u64(&ti.ne[d], err)) return false;
        }
        if (!fr.read_u32(&ti.type, err) || !fr.read_u64(&ti.offset, err)) return false;
        tensors.push_back(std::move(ti));
    }

    const uint64_t raw_off = fr.tell();
    const uint64_t data_off = align_up_u64(raw_off, alignment);
    if (data_off < raw_off || data_off > file_size) {
        if (err) *err = "GGUF tensor data offset exceeds file size";
        return false;
    }

    out->version     = version;
    out->alignment   = alignment;
    out->data_offset = data_off;
    out->file_size   = file_size;
    out->tensors     = std::move(tensors);
    return true;
}

bool compute_mxfp4_sizes(const GgufTensorInfo& ti,
                         uint32_t*             out_k,
                         uint32_t*             out_n,
                         uint32_t*             out_sl,
                         uint64_t*             out_slice_bytes,
                         uint64_t*             out_total_bytes) noexcept {
    if (ti.ne[0] > std::numeric_limits<uint32_t>::max() ||
        ti.ne[1] > std::numeric_limits<uint32_t>::max() ||
        ti.ne[2] > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const uint64_t kb = ti.ne[0] / kMxfp4BlockElems;
    uint64_t row_bytes = 0u;
    uint64_t slice_bytes = 0u;
    uint64_t total_bytes = 0u;
    if (mul_overflow_u64(kb, kMxfp4BlockBytes, &row_bytes) ||
        mul_overflow_u64(ti.ne[1], row_bytes, &slice_bytes) ||
        mul_overflow_u64(ti.ne[2], slice_bytes, &total_bytes)) {
        return false;
    }
    *out_k           = static_cast<uint32_t>(ti.ne[0]);
    *out_n           = static_cast<uint32_t>(ti.ne[1]);
    *out_sl          = static_cast<uint32_t>(ti.ne[2]);
    *out_slice_bytes = slice_bytes;
    *out_total_bytes = total_bytes;
    return true;
}

// ---------------------------------------------------------------------------
// Self-test: round-trip to_cm -> from_cm + em selection + edge cases
// ---------------------------------------------------------------------------

std::vector<uint8_t> make_synthetic_mxfp4(uint32_t n, uint32_t k, uint32_t seed, uint32_t max_span) {
    const size_t kb = static_cast<size_t>(k >> 5);
    const size_t rb = kb * kMxfp4BlockBytes;
    std::vector<uint8_t> buf(static_cast<size_t>(n) * rb);
    uint32_t x = seed;
    auto next_u32 = [&]() {
        x = x * 1664525u + 1013904223u;
        return x;
    };
    const uint32_t span_mod = max_span + 1u;
    for (uint32_t r = 0u; r < n; ++r) {
        uint8_t* sr = buf.data() + static_cast<size_t>(r) * rb;
        const uint8_t base_e = static_cast<uint8_t>(100u + (next_u32() % 20u));
        for (size_t j = 0; j < kb; ++j) {
            uint8_t* blk = sr + j * kMxfp4BlockBytes;
            // Align synthetic group shifts to LCM(12, 8) = 24 so E2 and E3 spans stay bounded.
            const uint8_t grp_base = static_cast<uint8_t>(base_e + ((j / 24u) & 3u));
            blk[0] = static_cast<uint8_t>(grp_base + (next_u32() % span_mod));
            for (size_t q = 0; q < 16u; ++q) {
                blk[1u + q] = static_cast<uint8_t>((next_u32() >> 16) & 0xFFu);
            }
        }
    }
    return buf;
}

int run_self_test() {
    struct Case {
        uint32_t    n;
        uint32_t    k;
        uint32_t    span;
        uint32_t    expected_em;
        const char* label;
    };
    const Case cases[] = {
        {256u, 256u,  3u, 2u, "E2 (k=256, span<=3)"},
        {256u, 384u,  3u, 2u, "E2 exact 12-blk group (k=384, span<=3)"},
        {256u, 512u,  3u, 2u, "E2 partial tail group (k=512, span<=3)"},
        {256u, 256u,  7u, 3u, "E3 (k=256, span<=7)"},
        {256u, 512u,  7u, 3u, "E3 (k=512, span<=7)"},
        {256u, 320u,  7u, 0u, "RAW fallback (k=320 not %256, span=7)"},
        {256u, 256u, 15u, 0u, "RAW (k=256, span<=15)"},
        {256u,  64u,  1u, 0u, "RAW guard (k=64 iso-size safety)"},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const Case& c = cases[i];
        std::vector<uint8_t> orig = make_synthetic_mxfp4(c.n, c.k, 0x1234u + static_cast<uint32_t>(i) * 97u, c.span);
        // Ensure row 0 hits the exact intended max_span without exceeding it within the group.
        if (c.span > 3u && c.k >= 256u) {
            const size_t kb = static_cast<size_t>(c.k >> 5);
            const size_t g_end = std::min<size_t>(kb, 8u);
            for (size_t j = 0; j < g_end; ++j) {
                orig[j * kMxfp4BlockBytes] = 100u;
            }
            orig[kMxfp4BlockBytes] = static_cast<uint8_t>(100u + c.span);
        }
        const uint32_t em = cm64_check_em_slice(orig.data(), c.n, c.k);
        if (em != c.expected_em) {
            std::fprintf(stderr, "self-test FAIL [%s]: got em=%u expected %u\n", c.label, em, c.expected_em);
            return 1;
        }

        std::vector<uint8_t> cm(orig.size(), 0xAAu);
        std::vector<uint8_t> rt(orig.size(), 0x55u);
        cm64_transform_mxfp4(orig.data(), cm.data(), c.n, c.k, true,  static_cast<uint8_t>(em));
        cm64_transform_mxfp4(cm.data(),   rt.data(), c.n, c.k, false, static_cast<uint8_t>(em));
        if (rt != orig) {
            std::fprintf(stderr, "self-test FAIL [%s]: round-trip mismatch\n", c.label);
            return 1;
        }

        // Verify tail bytes after packed E2/E3 plane are deterministically zeroed.
        if (em == 2u || em == 3u) {
            const size_t e_plane_off = static_cast<size_t>(c.k >> 6) * static_cast<size_t>(c.n) * 32u;
            const size_t e_words     = (em == 2u) ? mxfp4_e2_words(c.k) : mxfp4_e3_words(c.k);
            const size_t e_used      = e_words * static_cast<size_t>(c.n) * 4u;
            for (size_t b = e_plane_off + e_used; b < cm.size(); ++b) {
                if (cm[b] != 0u) {
                    std::fprintf(stderr, "self-test FAIL [%s]: non-zero tail byte at %zu\n", c.label, b);
                    return 1;
                }
            }
        }
        std::printf("  [PASS] %s -> %s (%zu B)\n",
                    c.label, kfd_v4::pack_dtype_name(em_to_pack_dtype(static_cast<uint8_t>(em))), orig.size());
    }

    // Verify parallel multi-slice detection downgrades E2 -> E3 -> RAW properly.
    {
        const uint32_t n = 256u, k = 256u, n_sl = 3u;
        const size_t s_bytes = static_cast<size_t>(n) * static_cast<size_t>(k >> 5) * kMxfp4BlockBytes;
        auto s0 = make_synthetic_mxfp4(n, k, 1u, 2u);
        auto s1 = make_synthetic_mxfp4(n, k, 2u, 6u);
        auto s2 = make_synthetic_mxfp4(n, k, 3u, 2u);
        for (size_t j = 0; j < 8u; ++j) s1[j * kMxfp4BlockBytes] = 100u;
        s1[kMxfp4BlockBytes] = 106u;
        std::vector<uint8_t> multi(n_sl * s_bytes);
        std::memcpy(multi.data() + 0 * s_bytes, s0.data(), s_bytes);
        std::memcpy(multi.data() + 1 * s_bytes, s1.data(), s_bytes);
        std::memcpy(multi.data() + 2 * s_bytes, s2.data(), s_bytes);
        const uint8_t em = detect_em_parallel(multi.data(), n, k, n_sl, s_bytes);
        if (em != 3u) {
            std::fprintf(stderr, "self-test FAIL [multi-slice E2->E3]: got %u expected 3\n", em);
            return 1;
        }
        std::vector<uint8_t> orig_multi = multi;
        transform_inplace_parallel(multi.data(), n, k, n_sl, s_bytes, em);
        std::vector<uint8_t> rt_multi(multi.size(), 0u);
        for (uint32_t s = 0u; s < n_sl; ++s) {
            cm64_transform_mxfp4(multi.data() + s * s_bytes, rt_multi.data() + s * s_bytes, n, k, false, em);
        }
        if (rt_multi != orig_multi) {
            std::fprintf(stderr, "self-test FAIL [multi-slice round-trip]: mismatch\n");
            return 1;
        }
        std::printf("  [PASS] multi-slice parallel E2->E3 downgrade + round-trip\n");
    }

    std::printf("kfd-pack-gguf --self-test: PASS\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Verification of generated KFDW sidecar
// ---------------------------------------------------------------------------

bool verify_pack_file(const std::string& path, size_t expected_tensors, std::string* err) {
    kfd_v4::KfdPackReader reader;
    if (!reader.open(path, err)) return false;

    const auto& hdr = reader.header();
    if (hdr.alignment != kfd_v4::kPackAlignment ||
        (hdr.table_offset % kfd_v4::kPackAlignment) != 0u ||
        (hdr.data_offset % kfd_v4::kPackAlignment) != 0u) {
        if (err) *err = "header alignment check failed";
        return false;
    }
    if (reader.tensor_count() != expected_tensors) {
        if (err) *err = "tensor count mismatch: got " + std::to_string(reader.tensor_count()) +
                        ", expected " + std::to_string(expected_tensors);
        return false;
    }
    for (size_t i = 0; i < reader.tensor_count(); ++i) {
        const auto* desc = reader.desc_at(i);
        if (!desc) {
            if (err) *err = "missing tensor descriptor at index " + std::to_string(i);
            return false;
        }
        if ((desc->data_offset % kfd_v4::kPackAlignment) != 0u) {
            if (err) *err = "tensor data_offset not 256 B-aligned: " + std::string(desc->name);
            return false;
        }
        const auto view = reader.find(desc->name);
        if (!view.has_value()) {
            if (err) *err = "failed to find tensor: " + std::string(desc->name);
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(view->ptr) % kfd_v4::kPackAlignment) != 0u) {
            if (err) *err = "mapped tensor pointer not 256 B-aligned: " + std::string(desc->name);
            return false;
        }
        if ((view->flags & kfd_v4::kFlagCm64) == 0u) {
            if (err) *err = "missing kFlagCm64 on tensor: " + std::string(desc->name);
            return false;
        }
        if (!reader.verify_payload_crc(desc->name, err)) return false;
    }
    return true;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage:\n"
                 "  %s <input.gguf> <output.kfdw> [--verify]\n"
                 "  %s <input.gguf> [--output.kfdw] --dry-run\n"
                 "  %s --self-test\n",
                 prog, prog, prog);
}

struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
};

} // namespace

int main(int argc, char** argv) {
    bool dry_run   = false;
    bool verify    = false;
    bool self_test = false;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else if (arg == "--verify") {
            verify = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (!arg.empty() && arg[0] == '-') {
            std::fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        } else {
            positional.emplace_back(arg);
        }
    }

    if (self_test) return run_self_test();

    if (dry_run) {
        if (positional.empty() || positional.size() > 2u) {
            print_usage(argv[0]);
            return 1;
        }
    } else {
        if (positional.size() != 2u) {
            print_usage(argv[0]);
            return 1;
        }
    }

    const std::string& input_path  = positional[0];
    const std::string  output_path = (positional.size() >= 2u) ? positional[1] : std::string{};

    const auto t_start = std::chrono::steady_clock::now();

    FdGuard in_fd{::open(input_path.c_str(), O_RDONLY | O_CLOEXEC)};
    if (in_fd.fd < 0) {
        std::fprintf(stderr, "error: failed to open '%s': %s\n", input_path.c_str(), std::strerror(errno));
        return 1;
    }

    struct stat st{};
    if (::fstat(in_fd.fd, &st) != 0) {
        std::fprintf(stderr, "error: fstat failed on '%s': %s\n", input_path.c_str(), std::strerror(errno));
        return 1;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        std::fprintf(stderr, "error: '%s' is not a regular file\n", input_path.c_str());
        return 1;
    }

    GgufFile gguf;
    std::string err;
    if (!parse_gguf_header(in_fd.fd, static_cast<uint64_t>(st.st_size), &gguf, &err)) {
        std::fprintf(stderr, "error: failed to parse GGUF header: %s\n", err.c_str());
        return 1;
    }

    kfd_v4::KfdPackWriter writer(kfd_v4::kArchIdGfx1151, 0u);
    if (!dry_run) {
        if (!writer.open(output_path, &err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    size_t count_e2         = 0u;
    size_t count_e3         = 0u;
    size_t count_raw        = 0u;
    size_t skipped_name     = 0u;
    size_t skipped_shape    = 0u;
    size_t skipped_dup      = 0u;
    uint64_t total_payload  = 0u;

    std::unordered_set<std::string> seen_names;
    std::vector<uint8_t> work_buf;

    for (const auto& ti : gguf.tensors) {
        if (ti.type != kGgmlTypeMxfp4) continue;

        const bool shape_ok = (ti.n_dims == 3u || ti.n_dims == 4u) &&
                              (ti.ne[3] == 1u) &&
                              (ti.ne[1] >= 256u) &&
                              ((ti.ne[1] % 32u) == 0u) &&
                              (ti.ne[0] > 0u) &&
                              ((ti.ne[0] % 64u) == 0u) &&
                              (ti.ne[2] > 1u);
        if (!shape_ok) {
            ++skipped_shape;
            continue;
        }
        if (ti.name.size() > kfd_v4::kMaxPackNameLen) {
            std::fprintf(stderr, "warn: skipping '%s' (name length %zu > %zu)\n",
                         ti.name.c_str(), ti.name.size(), kfd_v4::kMaxPackNameLen);
            ++skipped_name;
            continue;
        }
        if (!seen_names.insert(ti.name).second) {
            std::fprintf(stderr, "warn: skipping duplicate tensor '%s'\n", ti.name.c_str());
            ++skipped_dup;
            continue;
        }

        uint32_t k = 0u, n = 0u, n_sl = 0u;
        uint64_t slice_bytes = 0u, tensor_bytes = 0u;
        if (!compute_mxfp4_sizes(ti, &k, &n, &n_sl, &slice_bytes, &tensor_bytes)) {
            std::fprintf(stderr, "error: size overflow for tensor '%s'\n", ti.name.c_str());
            if (!dry_run) writer.abort();
            return 1;
        }
        uint64_t abs_off = 0u, abs_end = 0u;
        if (add_overflow_u64(gguf.data_offset, ti.offset, &abs_off) ||
            add_overflow_u64(abs_off, tensor_bytes, &abs_end) ||
            abs_end > gguf.file_size) {
            std::fprintf(stderr, "error: tensor '%s' payload out of bounds\n", ti.name.c_str());
            if (!dry_run) writer.abort();
            return 1;
        }

        uint8_t cm_em = 0u;
        if (dry_run) {
            // Stream one slice at a time to keep RAM minimal during dry-run.
            work_buf.resize(static_cast<size_t>(slice_bytes));
            uint8_t best = 2u;
            for (uint32_t s = 0u; s < n_sl && best != 0u; ++s) {
                const uint64_t s_off = abs_off + static_cast<uint64_t>(s) * slice_bytes;
                if (!pread_all(in_fd.fd, work_buf.data(), static_cast<size_t>(slice_bytes), s_off, &err)) {
                    std::fprintf(stderr, "error: reading '%s': %s\n", ti.name.c_str(), err.c_str());
                    return 1;
                }
                const uint32_t em = cm64_check_em_slice(work_buf.data(), n, k);
                if (em == 0u) best = 0u;
                else if (em == 3u && best == 2u) best = 3u;
            }
            cm_em = best;
        } else {
            work_buf.resize(static_cast<size_t>(tensor_bytes));
            if (!pread_all(in_fd.fd, work_buf.data(), static_cast<size_t>(tensor_bytes), abs_off, &err)) {
                std::fprintf(stderr, "error: reading '%s': %s\n", ti.name.c_str(), err.c_str());
                writer.abort();
                return 1;
            }
            cm_em = detect_em_parallel(work_buf.data(), n, k, n_sl, static_cast<size_t>(slice_bytes));
            transform_inplace_parallel(work_buf.data(), n, k, n_sl, static_cast<size_t>(slice_bytes), cm_em);

            const uint64_t ne4[4] = {ti.ne[0], ti.ne[1], ti.ne[2], 1u};
            const kfd_v4::PackDType dt = em_to_pack_dtype(cm_em);
            if (!writer.add_tensor(ti.name, ne4, dt, work_buf.data(),
                                   static_cast<size_t>(tensor_bytes), tensor_bytes,
                                   kfd_v4::kFlagCm64, &err)) {
                std::fprintf(stderr, "error: packing '%s': %s\n", ti.name.c_str(), err.c_str());
                writer.abort();
                return 1;
            }
        }

        if (cm_em == 2u)      ++count_e2;
        else if (cm_em == 3u) ++count_e3;
        else                  ++count_raw;
        total_payload += tensor_bytes;

        std::printf("  %s %s [%" PRIu64 ", %" PRIu64 ", %" PRIu64 "] %.2f MiB\n",
                    dry_run ? "[DRY]" : "[PACK]",
                    kfd_v4::pack_dtype_name(em_to_pack_dtype(cm_em)),
                    ti.ne[0], ti.ne[1], ti.ne[2],
                    static_cast<double>(tensor_bytes) / (1024.0 * 1024.0));
        std::printf("        %s\n", ti.name.c_str());
    }

    const size_t packed_total = count_e2 + count_e3 + count_raw;
    uint64_t final_bytes = total_payload;

    if (!dry_run) {
        if (!writer.finalize(&err)) {
            std::fprintf(stderr, "error: finalizing '%s': %s\n", output_path.c_str(), err.c_str());
            return 1;
        }
        struct stat out_st{};
        if (::stat(output_path.c_str(), &out_st) == 0 && out_st.st_size >= 0) {
            final_bytes = static_cast<uint64_t>(out_st.st_size);
        }
        if (verify) {
            if (!verify_pack_file(output_path, packed_total, &err)) {
                std::fprintf(stderr, "error: verification failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("verify: PASS (%zu tensors, CRC32 + 256 B alignment OK)\n", packed_total);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

    std::printf("%s summary: gguf=v%u align=%" PRIu64 " | packed=%zu (E2=%zu E3=%zu RAW=%zu) "
                "| skipped=%zu (name>55=%zu shape=%zu dup=%zu) | bytes=%" PRIu64 " (%.2f GiB) | time=%.2fs\n",
                dry_run ? "dry-run" : "pack",
                gguf.version,
                gguf.alignment,
                packed_total, count_e2, count_e3, count_raw,
                skipped_name + skipped_shape + skipped_dup,
                skipped_name, skipped_shape, skipped_dup,
                final_bytes,
                static_cast<double>(final_bytes) / (1024.0 * 1024.0 * 1024.0),
                elapsed_s);
    return 0;
}
