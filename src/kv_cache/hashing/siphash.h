// SPDX-License-Identifier: Apache-2.0
// kv_cache/hashing/siphash.h: SipHash-2-4, the pinned 64-bit hash behind the block hash (D30).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// SipHash-2-4 as specified by Aumasson and Bernstein, "SipHash: a fast short-input PRF" (2012),
// written here from the paper: 2 compression rounds per 8-byte word, 4 finalisation rounds,
// 64-bit output, message words read little-endian. The result depends only on the key and the
// bytes, never on the compiler, CPU or OS, which is what D30 asks of the block hash. Checked
// against the paper's test vectors in tests/unit/kv_cache/block_hash_test.cpp.

namespace ulie::kv {

struct SipKey {
    uint64_t k0 = 0;
    uint64_t k1 = 0;
};

[[nodiscard]] uint64_t siphash24(SipKey key, std::span<const std::byte> message) noexcept;

}  // namespace ulie::kv
