// SPDX-License-Identifier: Apache-2.0
// block_table_test.cpp: append, fork with copy-on-write, release order.

#include "kv_cache/blocks/block_table.h"

#include <vector>

#include <gtest/gtest.h>

namespace ulie::kv {
namespace {

TEST(BlockTable, AppendGrowsBlocksAsNeeded) {
    auto p = BlockPool::create({.num_blocks = 8, .block_size = 4}).value();
    BlockTable t;
    EXPECT_EQ(t.blocks_needed(p, 5), 2);
    const auto r = t.append_slots(p, 5);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r->new_blocks.size(), 2U);
    EXPECT_FALSE(r->copy.has_value());
    EXPECT_EQ(t.num_tokens(), 5);
    EXPECT_EQ(t.blocks_needed(p, 3), 0);  // slots 5..7 fit in block 2
    ASSERT_TRUE(t.append_slots(p, 3).ok());
    EXPECT_EQ(t.blocks().size(), 2U);
    EXPECT_EQ(t.blocks_needed(p, 1), 1);
    ASSERT_TRUE(t.append_slots(p, 0).ok());
    EXPECT_EQ(t.num_tokens(), 8);
}

TEST(BlockTable, AppendBeyondCapacityChangesNothing) {
    auto p = BlockPool::create({.num_blocks = 2, .block_size = 4}).value();
    BlockTable t;
    ASSERT_TRUE(t.append_slots(p, 6).ok());
    const auto before = t.blocks();
    EXPECT_EQ(t.append_slots(p, 3).status().code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(t.blocks(), before);
    EXPECT_EQ(t.num_tokens(), 6);
    EXPECT_EQ(p.num_free(), 0);
}

TEST(BlockTable, BadKIsInvalid) {
    auto p = BlockPool::create({.num_blocks = 2, .block_size = 4}).value();
    BlockTable t;
    EXPECT_EQ(t.blocks_needed(p, -1), -1);
    EXPECT_EQ(t.append_slots(p, -1).status().code(), ErrorCode::kInvalidArgument);
    ASSERT_TRUE(t.append_slots(p, 1).ok());
    EXPECT_EQ(t.blocks_needed(p, INT64_MAX), -1);  // num_tokens + k overflows
}

TEST(BlockTable, ForkSharesBlocksAndCopiesOnlyThePartialBlockOnWrite) {
    auto p = BlockPool::create({.num_blocks = 8, .block_size = 4}).value();
    BlockTable parent;
    ASSERT_TRUE(parent.append_slots(p, 6).ok());  // one full block, one with 2 of 4 slots
    auto child = parent.fork(p);
    ASSERT_TRUE(child.ok());
    EXPECT_EQ(child->blocks(), parent.blocks());
    EXPECT_EQ(p.ref_count(parent.blocks()[0]).value(), 2);
    EXPECT_EQ(p.ref_count(parent.blocks()[1]).value(), 2);
    EXPECT_TRUE(parent.needs_copy_before_write(p));
    EXPECT_EQ(parent.blocks_needed(p, 1), 1);  // the copy

    const BlockId shared_last = parent.blocks()[1];
    const auto r = parent.append_slots(p, 1);
    ASSERT_TRUE(r.ok());
    ASSERT_TRUE(r->copy.has_value());
    const BlockCopy copy = r->copy.value_or(BlockCopy{});
    EXPECT_EQ(copy.src, shared_last);
    EXPECT_NE(copy.dst, shared_last);
    EXPECT_EQ(r->copied_index, 1);
    EXPECT_EQ(parent.blocks()[1], copy.dst);
    EXPECT_EQ(parent.blocks()[0], child->blocks()[0]);  // the full block stays shared
    EXPECT_EQ(p.ref_count(shared_last).value(), 1);     // only the child holds it now
    EXPECT_EQ(p.ref_count(copy.dst).value(), 1);

    // The child is now the only holder of its last block: it writes in place.
    EXPECT_FALSE(child->needs_copy_before_write(p));
    const auto rc = child->append_slots(p, 1);
    ASSERT_TRUE(rc.ok());
    EXPECT_FALSE(rc->copy.has_value());
}

TEST(BlockTable, ForkAtBlockBoundaryNeedsNoCopy) {
    auto p = BlockPool::create({.num_blocks = 8, .block_size = 4}).value();
    BlockTable parent;
    ASSERT_TRUE(parent.append_slots(p, 8).ok());
    auto child = parent.fork(p).value();
    EXPECT_FALSE(parent.needs_copy_before_write(p));
    const auto r = parent.append_slots(p, 1);
    ASSERT_TRUE(r.ok());
    EXPECT_FALSE(r->copy.has_value());
    EXPECT_EQ(r->new_blocks.size(), 1U);
}

TEST(BlockTable, CopyOnWriteIsAllOrNothing) {
    auto p = BlockPool::create({.num_blocks = 2, .block_size = 4}).value();
    BlockTable parent;
    ASSERT_TRUE(parent.append_slots(p, 2).ok());
    auto child = parent.fork(p).value();
    ASSERT_TRUE(BlockTable().append_slots(p, 4).ok());  // take the last free block
    EXPECT_EQ(parent.append_slots(p, 1).status().code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(parent.blocks(), child.blocks());
    EXPECT_EQ(parent.num_tokens(), 2);
}

TEST(BlockTable, ReleaseFreesLastBlockFirst) {
    auto p = BlockPool::create({.num_blocks = 4, .block_size = 4}).value();
    BlockTable t;
    ASSERT_TRUE(t.append_slots(p, 12).ok());
    const auto ids = t.blocks();
    ASSERT_TRUE(t.release(p).ok());
    EXPECT_TRUE(t.blocks().empty());
    EXPECT_EQ(t.num_tokens(), 0);
    EXPECT_EQ(p.free_list(), (std::vector<BlockId>{3, ids[2], ids[1], ids[0]}));
}

TEST(BlockTable, ReleaseReportsDoubleFree) {
    auto p = BlockPool::create({.num_blocks = 4, .block_size = 4}).value();
    BlockTable t;
    ASSERT_TRUE(t.append_slots(p, 4).ok());
    BlockTable alias = t;  // a copy that took no ref: releasing both is a double free
    ASSERT_TRUE(t.release(p).ok());
    EXPECT_EQ(alias.release(p).code(), ErrorCode::kInternal);
}

}  // namespace
}  // namespace ulie::kv
