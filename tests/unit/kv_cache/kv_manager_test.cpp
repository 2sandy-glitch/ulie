// SPDX-License-Identifier: Apache-2.0
// kv_manager_test.cpp: the scheduler-facing interface (FR-S11), diffs, CSR export, prefix hits.

#include "kv_cache/kv_manager.h"

#include <numeric>
#include <vector>

#include <gtest/gtest.h>

namespace ulie::kv {
namespace {

std::vector<int32_t> iota_tokens(int32_t first, int32_t count) {
    std::vector<int32_t> out(static_cast<size_t>(count));
    std::iota(out.begin(), out.end(), first);
    return out;
}

TEST(KvManager, CanAllocateMatchesAllocateSlots) {
    auto m = KvManager::create({.num_blocks = 4, .block_size = 4}).value();
    EXPECT_TRUE(m.can_allocate(1, 16));
    EXPECT_FALSE(m.can_allocate(1, 17));
    EXPECT_FALSE(m.can_allocate(1, -1));
    ASSERT_TRUE(m.allocate_slots(1, 10).ok());
    EXPECT_TRUE(m.can_allocate(1, 6));
    EXPECT_FALSE(m.can_allocate(2, 9));
    EXPECT_EQ(m.allocate_slots(2, 9).status().code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(m.table(2), nullptr);           // a failed first call creates nothing
    EXPECT_TRUE(m.take_diffs().size() == 4);  // create + 3 appends, nothing from the failure
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, FreeAndDoubleFree) {
    auto m = KvManager::create({.num_blocks = 4, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(1, 8).ok());
    ASSERT_TRUE(m.free(1).ok());
    EXPECT_EQ(m.pool().num_free(), 4);
    EXPECT_EQ(m.free(1).code(), ErrorCode::kNotFound);
    EXPECT_EQ(m.num_requests(), 0U);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, ForkThenWriteCopiesOnce) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(1, 6).ok());
    ASSERT_TRUE(m.fork(1, 2).ok());
    EXPECT_EQ(m.fork(1, 2).code(), ErrorCode::kAlreadyExists);
    EXPECT_EQ(m.fork(9, 3).code(), ErrorCode::kNotFound);
    EXPECT_EQ(m.pool().num_used(), 2);  // prompt blocks counted once
    const auto copies = m.allocate_slots(2, 1);
    ASSERT_TRUE(copies.ok());
    ASSERT_EQ(copies->size(), 1U);
    EXPECT_EQ((*copies)[0].src, m.table(1)->blocks()[1]);
    EXPECT_EQ((*copies)[0].dst, m.table(2)->blocks()[1]);
    EXPECT_TRUE(m.allocate_slots(1, 1)->empty());  // parent now owns its block alone
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, DiffStreamRebuildsTables) {
    auto m = KvManager::create({.num_blocks = 16, .block_size = 4}).value();
    PageTableMirror mirror;
    auto sync = [&] {
        const auto d = m.take_diffs();
        ASSERT_TRUE(apply_diffs(d, mirror).ok());
        EXPECT_EQ(mirror, m.snapshot());
        EXPECT_TRUE(m.take_diffs().empty());
    };
    ASSERT_TRUE(m.allocate_slots(1, 5).ok());
    ASSERT_TRUE(m.allocate_slots(2, 3).ok());
    sync();
    ASSERT_TRUE(m.fork(1, 3).ok());
    ASSERT_TRUE(m.allocate_slots(3, 2).ok());  // copy-on-write: a kReplace diff
    sync();
    ASSERT_TRUE(m.free(2).ok());
    ASSERT_TRUE(m.allocate_slots(1, 9).ok());
    sync();
}

TEST(KvManager, ExportCsrForABatch) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(7, 5).ok());
    ASSERT_TRUE(m.allocate_slots(3, 4).ok());
    const std::vector<RequestId> batch{3, 7};
    const auto csr = m.export_csr(batch);
    ASSERT_TRUE(csr.ok());
    EXPECT_EQ(csr->indptr, (std::vector<int32_t>{0, 1, 3}));
    EXPECT_EQ(csr->indices, (std::vector<int32_t>{2, 0, 1}));
    EXPECT_EQ(csr->last_page_len, (std::vector<int32_t>{4, 1}));
    const std::vector<RequestId> bad{3, 99};
    EXPECT_EQ(m.export_csr(bad).status().code(), ErrorCode::kNotFound);
}

TEST(KvManager, PrefixHitNeedsRegisteredFullBlocksAndEqualTokens) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    const auto tokens = iota_tokens(1, 10);
    ASSERT_TRUE(m.allocate_slots(1, 10).ok());
    EXPECT_EQ(m.prefix_hit(tokens, {}), 0);
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());  // idempotent
    EXPECT_EQ(m.prefix_hit(tokens, {}), 8);  // two full blocks; the partial one is never cached
    auto other = tokens;
    other[5] = 999;
    EXPECT_EQ(m.prefix_hit(other, {}), 4);                    // second block differs
    EXPECT_EQ(m.prefix_hit(tokens, {.tenant_salt = 42}), 0);  // another tenant shares nothing
    EXPECT_EQ(m.prefix_hit(tokens, {.adapter_id = 3}), 0);    // another adapter shares nothing
    EXPECT_EQ(m.register_full_blocks(1, iota_tokens(0, 11), {}).code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(m.register_full_blocks(5, tokens, {}).code(), ErrorCode::kNotFound);

    // Freed: the keyed blocks stay cached (evictable) until a new allocation needs them.
    ASSERT_TRUE(m.free(1).ok());
    EXPECT_EQ(m.pool().num_evictable(), 2);
    EXPECT_EQ(m.prefix_hit(tokens, {}), 8);
    EXPECT_TRUE(m.check_invariants().ok());
    // Six free blocks go first; the seventh allocation evicts the tail of the prefix (FR-K08).
    ASSERT_TRUE(m.allocate_slots(2, int64_t{4} * 7).ok());
    EXPECT_EQ(m.pool().num_evictable(), 1);
    EXPECT_EQ(m.prefix_hit(tokens, {}), 4);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, InvalidK) {
    auto m = KvManager::create({.num_blocks = 2, .block_size = 4}).value();
    EXPECT_EQ(m.allocate_slots(1, -3).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(m.num_requests(), 0U);
}

}  // namespace
}  // namespace ulie::kv
