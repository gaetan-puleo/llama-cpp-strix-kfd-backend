#ifndef KFD_PACK_H
#define KFD_PACK_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "KFDW v1 pack format requires a little-endian host"
#endif

namespace kfd_v4 {

inline constexpr char     kPackMagic[4]    = {'K', 'F', 'D', 'W'};
inline constexpr uint32_t kPackVersion     = 1u;
inline constexpr uint64_t kPackAlignment   = 256u;
inline constexpr uint32_t kArchIdGfx1151   = 1151u;

inline constexpr uint32_t kFlagCm64        = 1u << 0;
inline constexpr uint32_t kFlagMallPin     = 1u << 1;
inline constexpr uint32_t kFlagCompressed  = 1u << 2;

enum class PackDType : uint32_t {
    F32            = 0,
    F16            = 1,
    BF16           = 2,
    I32            = 3,
    Q8_0           = 4,
    Q4_K           = 5,
    Q6_K           = 6,
    MXFP4          = 7,
    MXFP4_CM64_RAW = 8,
    MXFP4_CM64_E2  = 9,
    MXFP4_CM64_E3  = 10,
    ZIP3C_BF16     = 11,
};

struct PackHeader {
    char     magic[4];
    uint32_t version;
    uint32_t arch_id;
    uint32_t alignment;
    uint32_t flags;
    uint32_t tensor_count;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint32_t header_crc32;
    uint8_t  reserved[204];
};
static_assert(sizeof(PackHeader) == 256, "PackHeader must be exactly 256 bytes");

// Exact 128-byte descriptor (two entries per 256 B cache/page alignment unit).
// Note: ne[4] (u64) + 3*u64 + 4*u32 = 72 bytes, leaving 56 bytes for null-terminated name.
struct PackTensorDesc {
    char     name[56];
    uint64_t ne[4];
    uint64_t data_offset;
    uint64_t packed_bytes;
    uint64_t original_bytes;
    uint32_t dtype;
    uint32_t flags;
    uint32_t payload_crc32;
    uint32_t reserved;
};
static_assert(sizeof(PackTensorDesc) == 128, "PackTensorDesc must be exactly 128 bytes");

inline constexpr size_t kMaxPackNameLen = sizeof(PackTensorDesc::name) - 1u;

struct PackTensorView {
    const uint8_t* ptr            = nullptr;
    size_t         bytes          = 0;
    uint64_t       original_bytes = 0;
    uint64_t       ne[4]          = {1, 1, 1, 1};
    PackDType      dtype          = PackDType::F32;
    uint32_t       flags          = 0;
    uint32_t       crc32          = 0;
};

const char* pack_dtype_name(PackDType dt) noexcept;
bool        is_valid_pack_dtype(uint32_t raw) noexcept;
uint32_t    pack_crc32(const void* data, size_t len) noexcept;

// Streaming writer for KFDW v1 containers.
// Writes 256 B-aligned payloads directly to disk and emits the descriptor table
// + finalized header CRC32 on finalize(), keeping RAM usage O(tensor_count).
class KfdPackWriter {
public:
    explicit KfdPackWriter(uint32_t arch_id = kArchIdGfx1151, uint32_t flags = 0u);
    ~KfdPackWriter();

    KfdPackWriter(const KfdPackWriter&) = delete;
    KfdPackWriter& operator=(const KfdPackWriter&) = delete;
    KfdPackWriter(KfdPackWriter&& other) noexcept;
    KfdPackWriter& operator=(KfdPackWriter&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    bool add_tensor(std::string_view name,
                    const uint64_t   ne[4],
                    PackDType        dtype,
                    const void*      data,
                    size_t           packed_bytes,
                    uint64_t         original_bytes = 0u,
                    uint32_t         flags          = 0u,
                    std::string*     err            = nullptr);
    bool finalize(std::string* err = nullptr);
    void abort() noexcept;

    bool   is_open() const noexcept { return fd_ >= 0 && !finalized_; }
    size_t tensor_count() const noexcept { return descs_.size(); }

private:
    bool write_all(const void* data, size_t len, std::string* err) noexcept;
    bool write_zeros(size_t len, std::string* err) noexcept;

    uint32_t arch_id_   = kArchIdGfx1151;
    uint32_t flags_     = 0u;
    int      fd_        = -1;
    bool     finalized_ = false;
    uint64_t cursor_    = 0u;
    std::vector<PackTensorDesc>              descs_;
    std::unordered_map<std::string, size_t>  names_;
};

// Zero-copy mmap reader for KFDW v1 containers.
class KfdPackReader {
public:
    KfdPackReader() = default;
    ~KfdPackReader();

    KfdPackReader(const KfdPackReader&) = delete;
    KfdPackReader& operator=(const KfdPackReader&) = delete;
    KfdPackReader(KfdPackReader&& other) noexcept;
    KfdPackReader& operator=(KfdPackReader&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close() noexcept;

    bool              is_open() const noexcept { return base_ != nullptr; }
    const PackHeader& header() const noexcept { return header_; }
    size_t            tensor_count() const noexcept { return header_.tensor_count; }
    const PackTensorDesc* desc_at(size_t idx) const noexcept;

    std::optional<PackTensorView> find(std::string_view name) const noexcept;
    bool verify_payload_crc(std::string_view name, std::string* err = nullptr) const;
    bool madvise_willneed(std::string_view name) const noexcept;

private:
    int                   fd_    = -1;
    const uint8_t*        base_  = nullptr;
    size_t                size_  = 0u;
    PackHeader            header_{};
    const PackTensorDesc* table_ = nullptr;
    std::unordered_map<std::string_view, size_t> index_;
};

} // namespace kfd_v4

#endif // KFD_PACK_H
