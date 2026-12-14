// SPDX-License-Identifier: Apache-2.0
// block_hash_test.cpp: SipHash-2-4 paper vectors and the locked version-1 block hash vectors.

#include "kv_cache/hashing/block_hash.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "kv_cache/hashing/siphash.h"

namespace ulie::kv {
namespace {

std::vector<std::byte> counting_bytes(size_t n) {
    std::vector<std::byte> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<std::byte>(i);
    }
    return out;
}

std::vector<int32_t> iota_tokens(int32_t first, int32_t count) {
    std::vector<int32_t> out(static_cast<size_t>(count));
    std::iota(out.begin(), out.end(), first);
    return out;
}

// Key 00 01 .. 0f, message 00 01 .. (n-1): the vectors of the SipHash paper (Appendix A) and the
// reference implementation's vectors.h, read as little-endian u64.
TEST(SipHash24, MatchesReferenceVectors) {
    const SipKey key{.k0 = 0x0706050403020100ULL, .k1 = 0x0f0e0d0c0b0a0908ULL};

    struct Vec {
        size_t n;
        uint64_t want;
    };

    const Vec vectors[] = {
        {.n = 0, .want = 0x726fdb47dd0e0e31ULL},  {.n = 1, .want = 0x74f839c593dc67fdULL},
        {.n = 2, .want = 0x0d6c8009d9a94f5aULL},  {.n = 3, .want = 0x85676696d7fb7e2dULL},
        {.n = 8, .want = 0x93f5f5799a932462ULL},  {.n = 15, .want = 0xa129ca6149be45e5ULL},
        {.n = 63, .want = 0x958a324ceb064572ULL},
    };
    for (const Vec& v : vectors) {
        EXPECT_EQ(siphash24(key, counting_bytes(v.n)), v.want) << "length " << v.n;
    }
}

// The exact version-1 byte layout: u32 version, u64 parent, u32 count, i32 tokens, u64 salt,
// u32 adapter, u64 multimodal key, all little-endian.
TEST(BlockHash, InputLayoutIsLockedLittleEndian) {
    const std::vector<int32_t> tokens{1, -2};
    const auto bytes = block_hash_input_v1(
        0x1122334455667788ULL, tokens, {.tenant_salt = 3, .adapter_id = 4, .multimodal_key = 5});
    const uint8_t want[] = {
        0x01, 0x00, 0x00, 0x00,                          // version 1
        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,  // parent
        0x02, 0x00, 0x00, 0x00,                          // 2 tokens
        0x01, 0x00, 0x00, 0x00, 0xfe, 0xff, 0xff, 0xff,  // 1, -2
        0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // tenant salt
        0x04, 0x00, 0x00, 0x00,                          // adapter id
        0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // multimodal key
    };
    ASSERT_EQ(bytes.size(), sizeof(want));
    for (size_t i = 0; i < sizeof(want); ++i) {
        EXPECT_EQ(std::to_integer<uint8_t>(bytes[i]), want[i]) << "byte " << i;
    }
}

// Locked vectors for version 1, cross-checked with an independent Python SipHash-2-4. These must
// not change on any OS, CPU or compiler (ADR-0016 amendment D30). A change here means a new
// kBlockHashVersion.
TEST(BlockHash, LockedVersion1Vectors) {
    EXPECT_EQ(kBlockHashVersion, 1U);
    const auto first = iota_tokens(1, 16);
    const auto second = iota_tokens(17, 16);
    const BlockHash v1 = block_hash_v1(kRootParent, first, {});
    EXPECT_EQ(v1, 0x09363678ce420b60ULL);
    EXPECT_EQ(block_hash_v1(v1, second, {}), 0xc9ea0917767b1401ULL);
    EXPECT_EQ(
        block_hash_v1(kRootParent, first, {.tenant_salt = 0x0123456789abcdefULL, .adapter_id = 7}),
        0xe2c39c2c8d180686ULL);
    EXPECT_EQ(block_hash_v1(kRootParent, first, {.multimodal_key = 42}), 0x7ce73058c1250c9cULL);
    EXPECT_EQ(block_hash_v1(kRootParent, {}, {}), 0x4e883d2744a4427aULL);
    const std::vector<int32_t> edge{-1, 0, 2147483647, -2147483647 - 1};
    EXPECT_EQ(block_hash_v1(kRootParent, edge, {}), 0xd0a74ef582590095ULL);
}

TEST(BlockHash, DeterministicAcrossCalls) {
    const auto t = iota_tokens(100, 16);
    EXPECT_EQ(block_hash_v1(7, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}),
              block_hash_v1(7, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}));
}

TEST(BlockHash, EveryFieldChangesTheHash) {
    const auto t = iota_tokens(1, 16);
    const BlockHash base =
        block_hash_v1(5, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3});
    auto t2 = t;
    t2[15] = 99;
    EXPECT_NE(block_hash_v1(6, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}),
              base);  // parent
    EXPECT_NE(block_hash_v1(5, t2, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}),
              base);  // a token
    EXPECT_NE(block_hash_v1(5, t, {.tenant_salt = 9, .adapter_id = 2, .multimodal_key = 3}),
              base);  // tenant salt
    EXPECT_NE(block_hash_v1(5, t, {.tenant_salt = 1, .adapter_id = 9, .multimodal_key = 3}),
              base);  // adapter id
    EXPECT_NE(block_hash_v1(5, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 9}),
              base);  // multimodal key
}

TEST(BlockHash, VersionIsPartOfTheInput) {
    // A different version word gives a different hash for the same fields: the version is hashed,
    // not just a label.
    const auto t = iota_tokens(1, 16);
    auto bytes = block_hash_input_v1(kRootParent, t, {});
    const uint64_t v1 = siphash24({.k0 = kBlockHashKey0, .k1 = kBlockHashKey1}, bytes);
    EXPECT_EQ(v1, block_hash_v1(kRootParent, t, {}));
    bytes[0] = std::byte{2};
    EXPECT_NE(siphash24({.k0 = kBlockHashKey0, .k1 = kBlockHashKey1}, bytes), v1);
}

TEST(BlockHash, FieldOrderMatters) {
    // Same values, fields swapped: token order, and salt vs multimodal key.
    const std::vector<int32_t> ab{1, 2};
    const std::vector<int32_t> ba{2, 1};
    EXPECT_NE(block_hash_v1(kRootParent, ab, {}), block_hash_v1(kRootParent, ba, {}));
    EXPECT_NE(block_hash_v1(kRootParent, ab, {.tenant_salt = 7}),
              block_hash_v1(kRootParent, ab, {.multimodal_key = 7}));
    // Parent and salt hold the same kind of value; swapping them must change the hash.
    EXPECT_NE(block_hash_v1(11, ab, {.tenant_salt = 22}),
              block_hash_v1(22, ab, {.tenant_salt = 11}));
}

TEST(BlockHash, ChainCoversFullBlocksOnly) {
    const auto tokens = iota_tokens(1, 40);
    const auto chain = block_hash_chain(tokens, 16, {});
    ASSERT_TRUE(chain.ok());
    ASSERT_EQ(chain->size(), 2U);
    EXPECT_EQ((*chain)[0], 0x09363678ce420b60ULL);
    EXPECT_EQ((*chain)[1], 0xc9ea0917767b1401ULL);
    EXPECT_EQ(block_hash_chain(tokens, 0, {}).status().code(), ErrorCode::kInvalidArgument);
}

TEST(BlockHash, SamePrefixSameChainDifferentPrefixDifferentTail) {
    auto a = iota_tokens(1, 32);
    auto b = a;
    b[0] = 500;  // first block differs, so the second block's hash differs too
    const auto ha = block_hash_chain(a, 16, {}).value();
    const auto hb = block_hash_chain(b, 16, {}).value();
    EXPECT_NE(ha[0], hb[0]);
    EXPECT_NE(ha[1], hb[1]);
}

TEST(BlockHash, MakeBlockKeyFillsEveryField) {
    const auto t = iota_tokens(1, 4);
    const BlockKey k =
        make_block_key(3, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3});
    EXPECT_EQ(k.hash,
              block_hash_v1(3, t, {.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}));
    EXPECT_EQ(k.parent, 3U);
    EXPECT_EQ(k.tokens, t);
    EXPECT_EQ(k.extras, (BlockHashExtras{.tenant_salt = 1, .adapter_id = 2, .multimodal_key = 3}));
}

}  // namespace
}  // namespace ulie::kv
