// SPDX-License-Identifier: Apache-2.0
// block_pool_test.cpp: BlockPool allocation, ref counts, LRU lists, keys and error paths.

#include "kv_cache/blocks/block_pool.h"

#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

namespace ulie::kv {
namespace {

BlockPool make_pool(int32_t n, int32_t bs = 4) {
    return BlockPool::create({.num_blocks = n, .block_size = bs}).value();
}

BlockKey key_for(int32_t first, int32_t bs = 4, uint64_t salt = 0) {
    std::vector<int32_t> t(static_cast<size_t>(bs));
    std::iota(t.begin(), t.end(), first);
    return make_block_key(kRootParent, t, {.tenant_salt = salt});
}

std::vector<int32_t> refs_of(const BlockPool& p) {
    std::vector<int32_t> r;
    r.reserve(static_cast<size_t>(p.num_blocks()));
    for (BlockId b = 0; b < p.num_blocks(); ++b) {
        r.push_back(p.ref_count(b).value());
    }
    return r;
}

TEST(BlockPool, CreateChecksConfig) {
    EXPECT_EQ(BlockPool::create({.num_blocks = 0, .block_size = 16}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(BlockPool::create({.num_blocks = -3, .block_size = 16}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(BlockPool::create({.num_blocks = 4, .block_size = 0}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(BlockPool::create({.num_blocks = 4, .block_size = kMaxBlockSize + 1}).status().code(),
              ErrorCode::kInvalidArgument);
    const auto p = BlockPool::create({.num_blocks = 8, .block_size = kDefaultBlockSize});
    ASSERT_TRUE(p.ok());
    EXPECT_EQ(p->num_blocks(), 8);
    EXPECT_EQ(p->block_size(), 16);
    EXPECT_EQ(p->num_free(), 8);
    EXPECT_EQ(p->num_used(), 0);
    EXPECT_DOUBLE_EQ(p->usage(), 0.0);
    EXPECT_EQ(BlockPoolConfig{}.block_size, 16);
}

TEST(BlockPool, SizedFromBudget) {
    EXPECT_EQ(BlockPool::num_blocks_for_budget(1000, 100).value(), 10);
    EXPECT_EQ(BlockPool::num_blocks_for_budget(1099, 100).value(), 10);
    EXPECT_EQ(BlockPool::num_blocks_for_budget(99, 100).status().code(),
              ErrorCode::kResourceExhausted);
    EXPECT_EQ(BlockPool::num_blocks_for_budget(1000, 0).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(BlockPool::num_blocks_for_budget(UINT64_MAX, 1).value(), kMaxBlocks);
}

TEST(BlockPool, AllocateIsAllOrNothing) {
    auto p = make_pool(4);
    const auto a = p.allocate(3);
    ASSERT_TRUE(a.ok());
    EXPECT_EQ(*a, (std::vector<BlockId>{0, 1, 2}));
    EXPECT_EQ(p.allocate(2).status().code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(p.num_free(), 1);  // nothing taken by the failed call
    EXPECT_EQ(p.num_used(), 3);
    EXPECT_EQ(p.allocate(-1).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_TRUE(p.allocate(0).value().empty());
    EXPECT_DOUBLE_EQ(p.usage(), 0.75);
    EXPECT_TRUE(p.check_invariants(refs_of(p)).ok());
}

TEST(BlockPool, FreeListIsLru) {
    auto p = make_pool(4);
    const auto a = p.allocate(4).value();
    ASSERT_TRUE(p.dec_ref(2).ok());
    ASSERT_TRUE(p.dec_ref(0).ok());
    EXPECT_EQ(p.free_list(), (std::vector<BlockId>{2, 0}));
    EXPECT_EQ(p.allocate(1).value().front(), 2);  // freed first, reused first
}

TEST(BlockPool, RefCountsShareAndRelease) {
    auto p = make_pool(2);
    const BlockId b = p.allocate(1).value().front();
    ASSERT_TRUE(p.inc_ref(b).ok());
    ASSERT_TRUE(p.inc_ref(b).ok());
    EXPECT_EQ(p.ref_count(b).value(), 3);
    ASSERT_TRUE(p.dec_ref(b).ok());
    ASSERT_TRUE(p.dec_ref(b).ok());
    EXPECT_EQ(p.state(b).value(), BlockState::kUsed);
    ASSERT_TRUE(p.dec_ref(b).ok());
    EXPECT_EQ(p.state(b).value(), BlockState::kFree);
    EXPECT_EQ(p.num_free(), 2);
}

TEST(BlockPool, DoubleFreeAndUnderflowAreErrors) {
    auto p = make_pool(2);
    const BlockId b = p.allocate(1).value().front();
    ASSERT_TRUE(p.dec_ref(b).ok());
    const Status again = p.dec_ref(b);
    EXPECT_EQ(again.code(), ErrorCode::kInternal);
    EXPECT_NE(again.message().find("double free"), std::string_view::npos);
    EXPECT_EQ(p.dec_ref(1).code(), ErrorCode::kInternal);  // never allocated
    EXPECT_EQ(p.inc_ref(b).code(), ErrorCode::kInternal);  // free block cannot gain a holder
    EXPECT_EQ(p.num_free(), 2);
    EXPECT_TRUE(p.check_invariants(refs_of(p)).ok());
}

TEST(BlockPool, BadIdsAreErrors) {
    auto p = make_pool(2);
    EXPECT_EQ(p.inc_ref(kNullBlock).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(p.dec_ref(2).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(p.ref_count(-5).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(p.state(9).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(p.set_key(7, key_for(0)).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(p.key(-1), nullptr);
}

TEST(BlockPool, KeyedBlockBecomesEvictableAndCanBeRevived) {
    auto p = make_pool(3);
    const BlockId b = p.allocate(1).value().front();
    ASSERT_TRUE(p.set_key(b, key_for(10)).ok());
    ASSERT_TRUE(p.dec_ref(b).ok());
    EXPECT_EQ(p.state(b).value(), BlockState::kEvictable);
    EXPECT_EQ(p.num_evictable(), 1);
    EXPECT_EQ(p.num_available(), 3);
    EXPECT_EQ(p.lookup(key_for(10)), b);
    ASSERT_TRUE(p.inc_ref(b).ok());  // a prefix hit revives it
    EXPECT_EQ(p.state(b).value(), BlockState::kUsed);
    EXPECT_EQ(p.ref_count(b).value(), 1);
    EXPECT_EQ(p.num_evictable(), 0);
    EXPECT_TRUE(p.check_invariants(refs_of(p)).ok());
}

TEST(BlockPool, AllocateEvictsCachedBlocksInLruOrderAfterFreeOnes) {
    auto p = make_pool(3);
    const auto a = p.allocate(3).value();
    ASSERT_TRUE(p.set_key(a[0], key_for(0)).ok());
    ASSERT_TRUE(p.set_key(a[1], key_for(100)).ok());
    ASSERT_TRUE(p.dec_ref(a[1]).ok());                 // evictable first
    ASSERT_TRUE(p.dec_ref(a[0]).ok());                 // evictable second
    ASSERT_TRUE(p.dec_ref(a[2]).ok());                 // plain free
    EXPECT_EQ(p.allocate(1).value().front(), a[2]);    // free blocks go before cached ones
    EXPECT_EQ(p.allocate(1).value().front(), a[1]);    // then the oldest cached block
    EXPECT_FALSE(p.lookup(key_for(100)).has_value());  // its key went with it
    EXPECT_EQ(p.key(a[1]), nullptr);
    EXPECT_EQ(p.lookup(key_for(0)), a[0]);
    EXPECT_TRUE(p.check_invariants(refs_of(p)).ok());
}

TEST(BlockPool, CollisionIsAMiss) {
    auto p = make_pool(2);
    const BlockId b = p.allocate(1).value().front();
    ASSERT_TRUE(p.set_key(b, key_for(1)).ok());
    BlockKey forged = key_for(50);
    forged.hash = key_for(1).hash;  // same hash, different tokens: a forced collision
    EXPECT_FALSE(p.lookup(forged).has_value());
    BlockKey other_tenant = key_for(1);
    other_tenant.extras.tenant_salt = 9;  // same hash and tokens, other extras
    EXPECT_FALSE(p.lookup(other_tenant).has_value());
    BlockKey other_parent = key_for(1);
    other_parent.parent = 77;
    EXPECT_FALSE(p.lookup(other_parent).has_value());
}

TEST(BlockPool, SetKeyRules) {
    auto p = make_pool(3);
    const auto a = p.allocate(2).value();
    EXPECT_EQ(p.set_key(2, key_for(0)).code(), ErrorCode::kInvalidArgument);        // free block
    EXPECT_EQ(p.set_key(a[0], key_for(0, 3)).code(), ErrorCode::kInvalidArgument);  // not full
    ASSERT_TRUE(p.set_key(a[0], key_for(0)).ok());
    EXPECT_EQ(p.set_key(a[1], key_for(0)).code(), ErrorCode::kAlreadyExists);
    EXPECT_EQ(p.key(a[1]), nullptr);
    ASSERT_TRUE(p.set_key(a[0], key_for(8)).ok());  // re-keying drops the old hash
    EXPECT_FALSE(p.lookup(key_for(0)).has_value());
    EXPECT_TRUE(p.check_invariants(refs_of(p)).ok());
}

TEST(BlockPool, InvariantCheckerCatchesWrongHolderCounts) {
    auto p = make_pool(2);
    (void)p.allocate(1).value();
    std::vector<int32_t> wrong{0, 0};
    EXPECT_EQ(p.check_invariants(wrong).code(), ErrorCode::kInternal);
    EXPECT_EQ(p.check_invariants(std::vector<int32_t>{1}).code(), ErrorCode::kInternal);
}

}  // namespace
}  // namespace ulie::kv
