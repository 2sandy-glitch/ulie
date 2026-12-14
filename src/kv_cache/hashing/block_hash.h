// SPDX-License-Identifier: Apache-2.0
// kv_cache/hashing/block_hash.h: the deterministic, versioned prefix-cache block hash (D30).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ulie/status.h"

// One 64-bit key per FULL block, chained: a block's hash covers its parent's hash, so equal hashes
// mean equal prefixes (up to collisions, which the token compare in BlockKey rules out).
//
// Hash version 1 (kBlockHashVersion). The input is a byte string built in this fixed field order,
// every integer little-endian (D30: version, parent hash, block token ids, extra keys):
//
//   u32 hash_version        = 1
//   u64 parent_hash         kRootParent (0) for the first block of a sequence
//   u32 num_tokens          = block size
//   i32 token_ids[num_tokens]
//   u64 tenant_salt         0 = no tenant isolation
//   u32 adapter_id          0 = base model (slot reserved for LoRA, v0.2+)
//   u64 multimodal_key      0 = text only (slot reserved)
//
// and hashed with SipHash-2-4 (siphash.h) under the fixed key kBlockHashKey. Never std::hash.
// Changing the algorithm, the key, a field, the order or an encoding must bump kBlockHashVersion,
// and the test vectors in tests/unit/kv_cache/block_hash_test.cpp lock version 1.
//
// D30 places the tenant salt "in the first block". Version 1 writes the salt slot in every block:
// the first block is covered as D30 asks, and a later block of one tenant can never equal another
// tenant's block even if two parent hashes collided. Stricter, never weaker.

namespace ulie::kv {

using BlockHash = uint64_t;

inline constexpr uint32_t kBlockHashVersion = 1;
inline constexpr BlockHash kRootParent = 0;
// "ULIE-KV-HASH-V1!" read as two little-endian u64 words.
inline constexpr uint64_t kBlockHashKey0 = 0x2d564b2d45494c55ULL;
inline constexpr uint64_t kBlockHashKey1 = 0x2131562d48534148ULL;

// The extra keys of a sequence: the same for every block of it.
struct BlockHashExtras {
    uint64_t tenant_salt = 0;
    uint32_t adapter_id = 0;
    uint64_t multimodal_key = 0;

    friend bool operator==(const BlockHashExtras&, const BlockHashExtras&) = default;
};

// The exact bytes hashed for one block (version 1). Exposed so tests can lock the layout.
[[nodiscard]] std::vector<std::byte> block_hash_input_v1(BlockHash parent,
                                                         std::span<const int32_t> tokens,
                                                         const BlockHashExtras& extras);

// Hash of one block (version 1).
[[nodiscard]] BlockHash block_hash_v1(BlockHash parent, std::span<const int32_t> tokens,
                                      const BlockHashExtras& extras);

// Hashes of every full block of `tokens`, chained from kRootParent. A trailing partial block has
// no hash. block_size must be positive.
[[nodiscard]] Result<std::vector<BlockHash>> block_hash_chain(std::span<const int32_t> tokens,
                                                              int32_t block_size,
                                                              const BlockHashExtras& extras);

// What the pool stores next to a cached block so a hash hit can be confirmed (FR-K06): a hit is
// accepted only when the whole key compares equal, so a 64-bit collision is a miss, never wrong
// output.
struct BlockKey {
    BlockHash hash = 0;
    BlockHash parent = kRootParent;
    std::vector<int32_t> tokens;
    BlockHashExtras extras;

    friend bool operator==(const BlockKey&, const BlockKey&) = default;
};

// A BlockKey with its hash filled in by block_hash_v1.
[[nodiscard]] BlockKey make_block_key(BlockHash parent, std::span<const int32_t> tokens,
                                      const BlockHashExtras& extras);

}  // namespace ulie::kv
