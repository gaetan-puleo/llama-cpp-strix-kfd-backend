#include "../src/kfd_pack.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace kfd_v4;

namespace {

std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = static_cast<uint8_t>((x >> 16) ^ (i & 0xFFu));
    }
    return out;
}

struct TensorSpec {
    std::string          name;
    uint64_t             ne[4];
    PackDType            dtype;
    uint32_t             flags;
    uint64_t             original_bytes;
    std::vector<uint8_t> payload;
};

bool flip_byte_in_file(const std::string& path, off_t offset) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t b = 0;
    if (::pread(fd, &b, 1, offset) != 1) {
        ::close(fd);
        return false;
    }
    b ^= 0x01u;
    const bool ok = (::pwrite(fd, &b, 1, offset) == 1);
    ::close(fd);
    return ok;
}

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) ::unlink(path.c_str());
    }
};

} // namespace

int main() {
    static_assert(sizeof(PackHeader) == 256, "PackHeader must be 256 bytes");
    static_assert(sizeof(PackTensorDesc) == 128, "PackTensorDesc must be 128 bytes");

    char tmpl[] = "/tmp/test_kfd_pack_XXXXXX";
    const int tmp_fd = ::mkstemp(tmpl);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);
    TempFileGuard cleanup{tmpl};

    const std::vector<TensorSpec> specs = {
        {"blk.0.attn_qkv.weight",      {256, 256, 1, 1},  PackDType::Q8_0,          0u,                              69632u, make_pattern(3264u,  0x1111u)},
        {"blk.0.ffn_gate_exps.weight", {128, 256, 4, 1},  PackDType::MXFP4_CM64_E2, kFlagCm64,                       0u,     make_pattern(4096u,  0x2222u)},
        {"blk.0.ffn_down_exps.weight", {128, 256, 4, 1},  PackDType::MXFP4_CM64_E3, kFlagCm64 | kFlagMallPin,        0u,     make_pattern(2049u,  0x3333u)},
        {"blk.0.hc_proj.weight",       {64,  128, 1, 1},  PackDType::ZIP3C_BF16,    kFlagCompressed,                 16384u, make_pattern(1023u,  0x4444u)},
        {"blk.0.norm_scale.odd",       {13,  1,   1, 1},  PackDType::F32,           kFlagMallPin,                    13u,    make_pattern(13u,    0x5555u)},
        {"blk.0.zero_payload",         {0,   1,   1, 1},  PackDType::I32,           0u,                              0u,     {}},
    };

    // Write container and test error rejections.
    {
        KfdPackWriter writer(kArchIdGfx1151, 0u);
        std::string err;
        assert(writer.open(cleanup.path, &err));

        for (const auto& s : specs) {
            const bool ok = writer.add_tensor(
                s.name, s.ne, s.dtype,
                s.payload.empty() ? nullptr : s.payload.data(),
                s.payload.size(), s.original_bytes, s.flags, &err);
            assert(ok && err.empty());
        }

        // Duplicate name rejection.
        err.clear();
        const bool dup_ok = writer.add_tensor(
            specs[0].name, specs[0].ne, specs[0].dtype,
            specs[0].payload.data(), specs[0].payload.size(), 0u, 0u, &err);
        assert(!dup_ok && !err.empty());

        // Overlong name rejection.
        err.clear();
        const std::string too_long(kMaxPackNameLen + 1u, 'x');
        const uint64_t ne1[4] = {1, 1, 1, 1};
        const uint8_t byte = 0xABu;
        const bool long_ok = writer.add_tensor(too_long, ne1, PackDType::F32, &byte, 1u, 1u, 0u, &err);
        assert(!long_ok && !err.empty());

        // Empty name rejection.
        err.clear();
        assert(!writer.add_tensor("", ne1, PackDType::F32, &byte, 1u, 1u, 0u, &err) && !err.empty());

        // Finalize container.
        err.clear();
        assert(writer.finalize(&err));
        assert(!writer.is_open());
        assert(writer.tensor_count() == specs.size());
    }

    // Reopen with zero-copy mmap reader and verify every invariant.
    {
        KfdPackReader reader;
        std::string err;
        assert(reader.open(cleanup.path, &err));
        assert(reader.is_open());
        assert(reader.header().version == kPackVersion);
        assert(reader.header().arch_id == kArchIdGfx1151);
        assert(reader.header().alignment == kPackAlignment);
        assert(reader.tensor_count() == specs.size());
        assert((reader.header().table_offset % kPackAlignment) == 0u);
        assert((reader.header().data_offset % kPackAlignment) == 0u);

        struct stat st{};
        assert(::stat(cleanup.path.c_str(), &st) == 0);
        assert(reader.header().total_bytes == static_cast<uint64_t>(st.st_size));

        assert(!reader.find("missing").has_value());

        for (size_t i = 0; i < specs.size(); ++i) {
            const auto& s = specs[i];
            const auto view = reader.find(s.name);
            assert(view.has_value());
            assert((reinterpret_cast<uintptr_t>(view->ptr) % kPackAlignment) == 0u);
            assert(view->bytes == s.payload.size());
            const uint64_t expected_orig = (s.original_bytes == 0u) ? s.payload.size() : s.original_bytes;
            assert(view->original_bytes == expected_orig);
            assert(view->dtype == s.dtype);
            assert(view->flags == s.flags);
            for (int d = 0; d < 4; ++d) assert(view->ne[d] == s.ne[d]);
            if (!s.payload.empty()) {
                assert(std::memcmp(view->ptr, s.payload.data(), s.payload.size()) == 0);
                assert(reader.madvise_willneed(s.name));
            } else {
                assert(!reader.madvise_willneed(s.name));
            }
            err.clear();
            assert(reader.verify_payload_crc(s.name, &err));

            const PackTensorDesc* desc = reader.desc_at(i);
            assert(desc != nullptr);
            assert((desc->data_offset % kPackAlignment) == 0u);
        }
        assert(reader.desc_at(specs.size()) == nullptr);
        assert(!reader.verify_payload_crc("missing", &err));

        // Verify move semantics cleanly transfer ownership.
        KfdPackReader moved(std::move(reader));
        assert(!reader.is_open());
        assert(moved.is_open());
        assert(moved.find("blk.0.norm_scale.odd").has_value());
    }

    // Corrupt 1 byte inside payload and confirm verify_payload_crc detects it.
    {
        KfdPackReader r;
        assert(r.open(cleanup.path));
        const PackTensorDesc* d0 = r.desc_at(0);
        assert(d0 != nullptr);
        const off_t pay_off = static_cast<off_t>(d0->data_offset + 7u);
        r.close();

        assert(flip_byte_in_file(cleanup.path, pay_off));
        assert(r.open(cleanup.path)); // Header/table CRC still valid.
        std::string err;
        assert(!r.verify_payload_crc(specs[0].name, &err) && !err.empty());
        r.close();
        assert(flip_byte_in_file(cleanup.path, pay_off)); // Restore.
    }

    // Corrupt 1 byte in file header and confirm open() rejects it.
    {
        assert(flip_byte_in_file(cleanup.path, 8)); // arch_id byte inside header.
        KfdPackReader bad;
        std::string err;
        assert(!bad.open(cleanup.path, &err) && !err.empty());
        assert(!bad.is_open());
    }

    std::printf("test_kfd_pack: PASS (PackHeader=%zu B, PackTensorDesc=%zu B, tensors=%zu)\n",
                sizeof(PackHeader), sizeof(PackTensorDesc), specs.size());
    return 0;
}
