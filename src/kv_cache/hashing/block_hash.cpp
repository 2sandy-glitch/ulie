// SPDX-License-Identifier: Apache-2.0
// block_hash.cpp: version-1 block hash input layout and the hash chain.

#include "kv_cache/hashing/block_hash.h"

#include <cstddef>
#include <string>
#include <type_traits>

#include "kv_cache/hashing/siphash.h"

namespace ulie::kv {
namespace {

template <class T>
void put_le(std::vector<std::byte>& out, T value) {
    using U = std::make_unsigned_t<T>;
    auto u = static_cast<U>(value);
    for (size_t i = 0; i < sizeof(U); ++i) {
        out.push_back(static_cast<std::byte>(u & 0xffU));
        u = static_cast<U>(u >> 8U);
    }
}

}  // namespace

std::vector<std::byte> block_hash_input_v1(BlockHash parent, std::span<const int32_t> tokens,
                                           const BlockHashExtras& extras) {
    std::vector<std::byte> out;
    out.reserve(4 + 8 + 4 + (4 * tokens.size()) + 8 + 4 + 8);
    put_le(out, kBlockHashVersion);
    put_le(out, parent);
    put_le(out, static_cast<uint32_t>(tokens.size()));
    for (const int32_t t : tokens) {
        put_le(out, t);
    }
    put_le(out, extras.tenant_salt);
    put_le(out, extras.adapter_id);
    put_le(out, extras.multimodal_key);
    return out;
}

BlockHash block_hash_v1(BlockHash parent, std::span<const int32_t> tokens,
                        const BlockHashExtras& extras) {
    return siphash24(SipKey{.k0 = kBlockHashKey0, .k1 = kBlockHashKey1},
                     block_hash_input_v1(parent, tokens, extras));
}

Result<std::vector<BlockHash>> block_hash_chain(std::span<const int32_t> tokens, int32_t block_size,
                                                const BlockHashExtras& extras) {
    if (block_size <= 0) {
        return Status::invalid_argument("block_size must be positive, got " +
                                        std::to_string(block_size));
    }
    const auto bs = static_cast<size_t>(block_size);
    std::vector<BlockHash> hashes;
    hashes.reserve(tokens.size() / bs);
    BlockHash parent = kRootParent;
    for (size_t start = 0; start + bs <= tokens.size(); start += bs) {
        parent = block_hash_v1(parent, tokens.subspan(start, bs), extras);
        hashes.push_back(parent);
    }
    return hashes;
}

BlockKey make_block_key(BlockHash parent, std::span<const int32_t> tokens,
                        const BlockHashExtras& extras) {
    return BlockKey{.hash = block_hash_v1(parent, tokens, extras),
                    .parent = parent,
                    .tokens = std::vector<int32_t>(tokens.begin(), tokens.end()),
                    .extras = extras};
}

}  // namespace ulie::kv
