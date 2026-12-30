#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kfd_c11 {

inline constexpr uint32_t kChunkK = 2048;
inline constexpr unsigned kTableBits = 10;
inline constexpr uint32_t kCodeWords = 2 * kChunkK / 4; // 1024 u32 = 4096 B/unit
inline constexpr size_t kHeaderBytes = 72;
inline constexpr unsigned kStreamWords = 10;
inline constexpr size_t kTailWords = 64;
inline constexpr double kMaxBits = 11.1;
inline constexpr size_t kMinRows = 2048;
inline constexpr size_t kMinRowsSmallK = 256;

struct HostData {
    std::vector<uint32_t> table;     // 1024 u32 entries (4096 B)
    std::vector<uint8_t> headers;    // header_bytes bytes
    std::vector<uint32_t> data;      // data_words u32 words (incl. kTailWords zeroed)
    size_t header_bytes = 0;
    size_t data_words = 0;
    uint32_t min_length = 0;
};

// Encodes contiguous BF16 rows [n, k] (row stride nb1 bytes). k must be 256, 512, 1024, 2048,
// or 4096. For k < 2048, packs R = 2048/k consecutive rows per 2048-elem chunk (L = 32/R lanes/row,
// 1 shared shift/chunk, n >= kMinRowsSmallK and n % (2*R) == 0). For k >= 2048, n >= kMinRows.
// Total chunks must be even. Returns false if any value has |w| >= 64, any lane stream overflows
// kStreamWords * 32 bits, or avg bpw > kMaxBits.
bool encode_bf16(const uint8_t* base, uint32_t n, uint32_t k, size_t nb1, HostData* out);

} // namespace kfd_c11
