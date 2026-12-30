#include "kfd_pack.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace kfd_v4 {

namespace {

constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
}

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

constexpr bool ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) noexcept {
    return a0 < b1 && b0 < a1;
}

void set_err(std::string* err, std::string msg) {
    if (err != nullptr) *err = std::move(msg);
}

std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        tbl[i] = c;
    }
    return tbl;
}

uint32_t crc32_update(uint32_t state, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTable = make_crc32_table();
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        state = kTable[(state ^ bytes[i]) & 0xFFu] ^ (state >> 8u);
    }
    return state;
}

uint32_t compute_header_crc32(const PackHeader& hdr, const PackTensorDesc* table, size_t count) noexcept {
    PackHeader tmp = hdr;
    tmp.header_crc32 = 0u;
    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_update(crc, &tmp, sizeof(tmp));
    if (count > 0u && table != nullptr) {
        crc = crc32_update(crc, table, count * sizeof(PackTensorDesc));
    }
    return crc ^ 0xFFFFFFFFu;
}

bool valid_desc_name(const char* name, size_t cap, std::string_view* out) noexcept {
    const void* nul = std::memchr(name, '\0', cap);
    if (nul == nullptr) return false;
    const size_t len = static_cast<size_t>(static_cast<const char*>(nul) - name);
    if (len == 0u) return false;
    *out = std::string_view(name, len);
    return true;
}

} // namespace

const char* pack_dtype_name(PackDType dt) noexcept {
    switch (dt) {
        case PackDType::F32:            return "F32";
        case PackDType::F16:            return "F16";
        case PackDType::BF16:           return "BF16";
        case PackDType::I32:            return "I32";
        case PackDType::Q8_0:           return "Q8_0";
        case PackDType::Q4_K:           return "Q4_K";
        case PackDType::Q6_K:           return "Q6_K";
        case PackDType::MXFP4:          return "MXFP4";
        case PackDType::MXFP4_CM64_RAW: return "MXFP4_CM64_RAW";
        case PackDType::MXFP4_CM64_E2:  return "MXFP4_CM64_E2";
        case PackDType::MXFP4_CM64_E3:  return "MXFP4_CM64_E3";
        case PackDType::ZIP3C_BF16:     return "ZIP3C_BF16";
    }
    return "UNKNOWN";
}

bool is_valid_pack_dtype(uint32_t raw) noexcept {
    return raw <= static_cast<uint32_t>(PackDType::ZIP3C_BF16);
}

uint32_t pack_crc32(const void* data, size_t len) noexcept {
    if (len == 0u || data == nullptr) return 0u;
    return crc32_update(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// KfdPackWriter
// ---------------------------------------------------------------------------

KfdPackWriter::KfdPackWriter(uint32_t arch_id, uint32_t flags)
    : arch_id_(arch_id), flags_(flags) {}

KfdPackWriter::~KfdPackWriter() {
    abort();
}

KfdPackWriter::KfdPackWriter(KfdPackWriter&& other) noexcept
    : arch_id_(other.arch_id_),
      flags_(other.flags_),
      fd_(other.fd_),
      finalized_(other.finalized_),
      cursor_(other.cursor_),
      descs_(std::move(other.descs_)),
      names_(std::move(other.names_)) {
    other.fd_        = -1;
    other.finalized_ = false;
    other.cursor_    = 0u;
}

KfdPackWriter& KfdPackWriter::operator=(KfdPackWriter&& other) noexcept {
    if (this != &other) {
        abort();
        arch_id_         = other.arch_id_;
        flags_           = other.flags_;
        fd_              = other.fd_;
        finalized_       = other.finalized_;
        cursor_          = other.cursor_;
        descs_           = std::move(other.descs_);
        names_           = std::move(other.names_);
        other.fd_        = -1;
        other.finalized_ = false;
        other.cursor_    = 0u;
    }
    return *this;
}

void KfdPackWriter::abort() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    finalized_ = false;
    cursor_    = 0u;
    descs_.clear();
    names_.clear();
}

bool KfdPackWriter::write_all(const void* data, size_t len, std::string* err) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t done = 0u;
    while (done < len) {
        const ssize_t n = ::write(fd_, ptr + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            set_err(err, std::string("write failed: ") + std::strerror(errno));
            return false;
        }
        if (n == 0) {
            set_err(err, "write returned 0 bytes unexpectedly");
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool KfdPackWriter::write_zeros(size_t len, std::string* err) noexcept {
    if (len == 0u) return true;
    static const uint8_t kZeros[kPackAlignment]{};
    while (len > 0u) {
        const size_t chunk = std::min(len, sizeof(kZeros));
        if (!write_all(kZeros, chunk, err)) return false;
        len -= chunk;
    }
    return true;
}

bool KfdPackWriter::open(const std::string& path, std::string* err) {
    abort();
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        set_err(err, "failed to open output file '" + path + "': " + std::strerror(errno));
        return false;
    }
    fd_ = fd;
    PackHeader placeholder{};
    if (!write_all(&placeholder, sizeof(placeholder), err)) {
        abort();
        return false;
    }
    cursor_ = sizeof(PackHeader);
    return true;
}

bool KfdPackWriter::add_tensor(std::string_view name,
                               const uint64_t   ne[4],
                               PackDType        dtype,
                               const void*      data,
                               size_t           packed_bytes,
                               uint64_t         original_bytes,
                               uint32_t         flags,
                               std::string*     err) {
    if (!is_open()) {
        set_err(err, "writer is not open or already finalized");
        return false;
    }
    if (name.empty()) {
        set_err(err, "tensor name must not be empty");
        return false;
    }
    if (name.size() > kMaxPackNameLen) {
        set_err(err, "tensor name exceeds maximum length (" + std::to_string(kMaxPackNameLen) + " bytes)");
        return false;
    }
    if (name.find('\0') != std::string_view::npos) {
        set_err(err, "tensor name contains embedded NUL byte");
        return false;
    }
    if (!is_valid_pack_dtype(static_cast<uint32_t>(dtype))) {
        set_err(err, "invalid tensor dtype");
        return false;
    }
    if (packed_bytes > 0u && data == nullptr) {
        set_err(err, "null data pointer with non-zero packed_bytes");
        return false;
    }
    if (descs_.size() >= std::numeric_limits<uint32_t>::max()) {
        set_err(err, "tensor count exceeds uint32_t limit");
        return false;
    }

    std::string key(name);
    if (names_.find(key) != names_.end()) {
        set_err(err, "duplicate tensor name '" + key + "'");
        return false;
    }

    const uint64_t aligned_off = align_up_u64(cursor_, kPackAlignment);
    if (aligned_off < cursor_) {
        set_err(err, "file offset overflow during alignment");
        return false;
    }
    uint64_t next_cursor = 0u;
    if (add_overflow_u64(aligned_off, static_cast<uint64_t>(packed_bytes), &next_cursor)) {
        set_err(err, "file offset overflow while adding tensor payload");
        return false;
    }

    const size_t pad = static_cast<size_t>(aligned_off - cursor_);
    if (!write_zeros(pad, err)) { abort(); return false; }
    if (packed_bytes > 0u && !write_all(data, packed_bytes, err)) { abort(); return false; }

    PackTensorDesc desc{};
    std::memcpy(desc.name, name.data(), name.size());
    desc.ne[0]          = ne ? ne[0] : 1u;
    desc.ne[1]          = ne ? ne[1] : 1u;
    desc.ne[2]          = ne ? ne[2] : 1u;
    desc.ne[3]          = ne ? ne[3] : 1u;
    desc.data_offset    = aligned_off;
    desc.packed_bytes   = static_cast<uint64_t>(packed_bytes);
    desc.original_bytes = (original_bytes == 0u) ? static_cast<uint64_t>(packed_bytes) : original_bytes;
    desc.dtype          = static_cast<uint32_t>(dtype);
    desc.flags          = flags;
    desc.payload_crc32  = pack_crc32(data, packed_bytes);
    desc.reserved       = 0u;

    names_.emplace(std::move(key), descs_.size());
    descs_.push_back(desc);
    cursor_ = next_cursor;
    return true;
}

bool KfdPackWriter::finalize(std::string* err) {
    if (!is_open()) {
        set_err(err, "writer is not open or already finalized");
        return false;
    }

    const uint64_t table_offset = align_up_u64(cursor_, kPackAlignment);
    if (table_offset < cursor_) {
        set_err(err, "file offset overflow before tensor table");
        return false;
    }
    uint64_t table_bytes = 0u;
    uint64_t total_bytes = 0u;
    if (mul_overflow_u64(static_cast<uint64_t>(descs_.size()), sizeof(PackTensorDesc), &table_bytes) ||
        add_overflow_u64(table_offset, table_bytes, &total_bytes)) {
        set_err(err, "file size overflow computing tensor table");
        return false;
    }

    if (!write_zeros(static_cast<size_t>(table_offset - cursor_), err)) {
        abort();
        return false;
    }
    if (!descs_.empty() && !write_all(descs_.data(), static_cast<size_t>(table_bytes), err)) {
        abort();
        return false;
    }

    PackHeader hdr{};
    std::memcpy(hdr.magic, kPackMagic, sizeof(kPackMagic));
    hdr.version      = kPackVersion;
    hdr.arch_id      = arch_id_;
    hdr.alignment    = static_cast<uint32_t>(kPackAlignment);
    hdr.flags        = flags_;
    hdr.tensor_count = static_cast<uint32_t>(descs_.size());
    hdr.table_offset = table_offset;
    hdr.data_offset  = sizeof(PackHeader);
    hdr.total_bytes  = total_bytes;
    hdr.header_crc32 = compute_header_crc32(hdr, descs_.data(), descs_.size());

    if (::lseek(fd_, 0, SEEK_SET) != 0) {
        set_err(err, std::string("lseek failed: ") + std::strerror(errno));
        abort();
        return false;
    }
    if (!write_all(&hdr, sizeof(hdr), err)) {
        abort();
        return false;
    }

    const int rc = ::close(fd_);
    fd_        = -1;
    finalized_ = true;
    cursor_    = total_bytes;
    if (rc != 0) {
        set_err(err, std::string("close failed: ") + std::strerror(errno));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// KfdPackReader
// ---------------------------------------------------------------------------

KfdPackReader::~KfdPackReader() {
    close();
}

KfdPackReader::KfdPackReader(KfdPackReader&& other) noexcept
    : fd_(other.fd_),
      base_(other.base_),
      size_(other.size_),
      header_(other.header_),
      table_(other.table_),
      index_(std::move(other.index_)) {
    other.fd_     = -1;
    other.base_   = nullptr;
    other.size_   = 0u;
    other.header_ = {};
    other.table_  = nullptr;
}

KfdPackReader& KfdPackReader::operator=(KfdPackReader&& other) noexcept {
    if (this != &other) {
        close();
        fd_           = other.fd_;
        base_         = other.base_;
        size_         = other.size_;
        header_       = other.header_;
        table_        = other.table_;
        index_        = std::move(other.index_);
        other.fd_     = -1;
        other.base_   = nullptr;
        other.size_   = 0u;
        other.header_ = {};
        other.table_  = nullptr;
    }
    return *this;
}

void KfdPackReader::close() noexcept {
    index_.clear();
    table_  = nullptr;
    header_ = {};
    if (base_ != nullptr) {
        ::munmap(const_cast<uint8_t*>(base_), size_);
        base_ = nullptr;
        size_ = 0u;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool KfdPackReader::open(const std::string& path, std::string* err) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(err, "failed to open pack file '" + path + "': " + std::strerror(errno));
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        set_err(err, std::string("fstat failed: ") + std::strerror(errno));
        ::close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        set_err(err, "pack path is not a regular file");
        ::close(fd);
        return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(PackHeader))) {
        set_err(err, "pack file is smaller than PackHeader");
        ::close(fd);
        return false;
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        set_err(err, std::string("mmap failed: ") + std::strerror(errno));
        ::close(fd);
        return false;
    }

    fd_   = fd;
    base_ = static_cast<const uint8_t*>(mapped);
    size_ = file_size;

    PackHeader hdr{};
    std::memcpy(&hdr, base_, sizeof(hdr));

    if (std::memcmp(hdr.magic, kPackMagic, sizeof(kPackMagic)) != 0) {
        set_err(err, "invalid KFDW magic");
        close();
        return false;
    }
    if (hdr.version != kPackVersion) {
        set_err(err, "unsupported KFDW version");
        close();
        return false;
    }
    if (hdr.alignment != kPackAlignment) {
        set_err(err, "unsupported KFDW alignment");
        close();
        return false;
    }
    if (hdr.total_bytes != static_cast<uint64_t>(file_size)) {
        set_err(err, "total_bytes does not match file size");
        close();
        return false;
    }
    if (hdr.table_offset < sizeof(PackHeader) || (hdr.table_offset % kPackAlignment) != 0u) {
        set_err(err, "invalid or unaligned table_offset");
        close();
        return false;
    }
    if (hdr.data_offset < sizeof(PackHeader) || (hdr.data_offset % kPackAlignment) != 0u ||
        hdr.data_offset > hdr.total_bytes) {
        set_err(err, "invalid or unaligned data_offset");
        close();
        return false;
    }

    uint64_t table_bytes = 0u;
    uint64_t table_end   = 0u;
    if (mul_overflow_u64(hdr.tensor_count, sizeof(PackTensorDesc), &table_bytes) ||
        add_overflow_u64(hdr.table_offset, table_bytes, &table_end) ||
        table_end > hdr.total_bytes) {
        set_err(err, "tensor descriptor table exceeds file bounds");
        close();
        return false;
    }

    const auto* table = reinterpret_cast<const PackTensorDesc*>(base_ + hdr.table_offset);
    if (compute_header_crc32(hdr, table, hdr.tensor_count) != hdr.header_crc32) {
        set_err(err, "header/table CRC32 mismatch");
        close();
        return false;
    }

    index_.reserve(hdr.tensor_count);
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(hdr.tensor_count);

    for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
        const PackTensorDesc& d = table[i];
        std::string_view name;
        if (!valid_desc_name(d.name, sizeof(d.name), &name)) {
            set_err(err, "invalid or unterminated tensor name at index " + std::to_string(i));
            close();
            return false;
        }
        if (!is_valid_pack_dtype(d.dtype)) {
            set_err(err, "invalid dtype for tensor '" + std::string(name) + "'");
            close();
            return false;
        }
        if ((d.data_offset % kPackAlignment) != 0u || d.data_offset < hdr.data_offset) {
            set_err(err, "unaligned or invalid data_offset for tensor '" + std::string(name) + "'");
            close();
            return false;
        }
        uint64_t end = 0u;
        if (add_overflow_u64(d.data_offset, d.packed_bytes, &end) || end > hdr.total_bytes) {
            set_err(err, "payload out of bounds for tensor '" + std::string(name) + "'");
            close();
            return false;
        }
        if (d.packed_bytes > 0u && ranges_overlap(d.data_offset, end, hdr.table_offset, table_end)) {
            set_err(err, "payload overlaps tensor table for '" + std::string(name) + "'");
            close();
            return false;
        }
        const auto* ptr = base_ + d.data_offset;
        if ((reinterpret_cast<uintptr_t>(ptr) % kPackAlignment) != 0u) {
            set_err(err, "mapped pointer is not 256 B-aligned for tensor '" + std::string(name) + "'");
            close();
            return false;
        }
        if (!index_.emplace(name, static_cast<size_t>(i)).second) {
            set_err(err, "duplicate tensor name '" + std::string(name) + "'");
            close();
            return false;
        }
        if (d.packed_bytes > 0u) {
            spans.emplace_back(d.data_offset, end);
        }
    }

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            set_err(err, "overlapping tensor payloads detected");
            close();
            return false;
        }
    }

    header_ = hdr;
    table_  = table;
    return true;
}

const PackTensorDesc* KfdPackReader::desc_at(size_t idx) const noexcept {
    if (table_ == nullptr || idx >= header_.tensor_count) return nullptr;
    return &table_[idx];
}

std::optional<PackTensorView> KfdPackReader::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    if (it == index_.end()) return std::nullopt;
    const PackTensorDesc& d = table_[it->second];
    PackTensorView view{};
    view.ptr            = base_ + d.data_offset;
    view.bytes          = static_cast<size_t>(d.packed_bytes);
    view.original_bytes = d.original_bytes;
    view.ne[0]          = d.ne[0];
    view.ne[1]          = d.ne[1];
    view.ne[2]          = d.ne[2];
    view.ne[3]          = d.ne[3];
    view.dtype          = static_cast<PackDType>(d.dtype);
    view.flags          = d.flags;
    view.crc32          = d.payload_crc32;
    return view;
}

bool KfdPackReader::verify_payload_crc(std::string_view name, std::string* err) const {
    const auto view = find(name);
    if (!view.has_value()) {
        set_err(err, "tensor not found: '" + std::string(name) + "'");
        return false;
    }
    const uint32_t actual = pack_crc32(view->ptr, view->bytes);
    if (actual != view->crc32) {
        set_err(err, "payload CRC32 mismatch for tensor '" + std::string(name) + "'");
        return false;
    }
    return true;
}

bool KfdPackReader::madvise_willneed(std::string_view name) const noexcept {
    const auto view = find(name);
    if (!view.has_value() || view->bytes == 0u) return false;
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) return false;
    const uintptr_t page_size = static_cast<uintptr_t>(ps);
    const uintptr_t start     = reinterpret_cast<uintptr_t>(view->ptr);
    const uintptr_t end       = start + view->bytes;
    const uintptr_t page_lo   = start & ~(page_size - 1u);
    const uintptr_t page_hi   = (end + (page_size - 1u)) & ~(page_size - 1u);
    return ::madvise(reinterpret_cast<void*>(page_lo), static_cast<size_t>(page_hi - page_lo), MADV_WILLNEED) == 0;
}

} // namespace kfd_v4
