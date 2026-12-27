// SPDX-License-Identifier: Apache-2.0
// kv_manager_test.cpp: the scheduler-facing interface (FR-S11), diffs, CSR export, prefix hits.

#include "kv_cache/kv_manager.h"

#include <numeric>
#include <span>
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

// T31: a later request attaches the cached blocks of its prefix, sharing them.
TEST(KvManager, AttachPrefixSharesCachedBlocks) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    const auto tokens = iota_tokens(100, 10);  // 2 full blocks + 2 tokens
    ASSERT_TRUE(m.allocate_slots(1, 10).ok());
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());
    const std::vector<BlockId> cached(m.table(1)->blocks().begin(),
                                      m.table(1)->blocks().begin() + 2);
    (void)m.take_diffs();

    // While request 1 still runs: request 2 shares its two full blocks.
    const Result<int64_t> hit = m.attach_prefix(2, tokens, {}, 9);
    ASSERT_TRUE(hit.ok()) << hit.status().to_string();
    EXPECT_EQ(hit.value(), 8);
    EXPECT_EQ(m.table(2)->blocks(), cached);
    EXPECT_EQ(m.table(2)->num_tokens(), 8);
    EXPECT_EQ(m.pool().ref_count(cached[0]).value(), 2);
    EXPECT_EQ(m.take_diffs().size(), 3U);  // create + 2 appends
    EXPECT_TRUE(m.check_invariants().ok());

    // New tokens go into a new block: nothing shared is written.
    const auto copies = m.allocate_slots(2, 2);
    ASSERT_TRUE(copies.ok());
    EXPECT_TRUE(copies.value().empty());
    EXPECT_EQ(m.table(2)->blocks().size(), 3U);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, FreedBlocksStayCachedUntilReused) {
    auto m = KvManager::create({.num_blocks = 4, .block_size = 4}).value();
    const auto tokens = iota_tokens(7, 8);
    ASSERT_TRUE(m.allocate_slots(1, 8).ok());
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());
    ASSERT_TRUE(m.free(1).ok());
    EXPECT_EQ(m.pool().num_evictable(), 2);  // keys kept after the request ended

    // A later request revives them (ref 1, used again, key kept).
    EXPECT_EQ(m.attach_prefix(2, tokens, {}, 7).value(), 4);  // capped below 8: one block
    const BlockId b = m.table(2)->blocks()[0];
    EXPECT_EQ(m.pool().state(b).value(), BlockState::kUsed);
    EXPECT_NE(m.pool().key(b), nullptr);
    EXPECT_EQ(m.pool().num_evictable(), 1);
    ASSERT_TRUE(m.free(2).ok());

    // Filling the pool evicts them; then nothing is found.
    ASSERT_TRUE(m.allocate_slots(3, 16).ok());
    EXPECT_EQ(m.prefix_hit(tokens, {}), 0);
    EXPECT_EQ(m.attach_prefix(4, tokens, {}, 7).value(), 0);
    EXPECT_EQ(m.table(4), nullptr);  // no hit, no table
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, AttachPrefixStopsAtTheFirstMismatchAndRespectsTheCap) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    const auto tokens = iota_tokens(0, 12);
    ASSERT_TRUE(m.allocate_slots(1, 12).ok());
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());

    auto other = tokens;
    other[5] = 999;  // second block differs, so the third (its child) cannot match either
    EXPECT_EQ(m.attach_prefix(2, other, {}, 12).value(), 4);
    EXPECT_EQ(m.attach_prefix(3, tokens, {}, 3).value(), 0);   // cap below one block
    EXPECT_EQ(m.attach_prefix(4, tokens, {}, 11).value(), 8);  // whole blocks under the cap
    const BlockHashExtras tenant{.tenant_salt = 42};
    EXPECT_EQ(m.attach_prefix(5, tokens, tenant, 12).value(), 0);  // another tenant: no sharing
    EXPECT_EQ(m.attach_prefix(2, tokens, {}, 12).status().code(), ErrorCode::kAlreadyExists);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, IncrementalRegistrationKeysLikeOneCall) {
    // Registering block by block (as the scheduler does each step) gives the same keys as one
    // call over all tokens, including after an attach.
    const auto tokens = iota_tokens(3, 16);
    auto a = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    auto b = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(a.allocate_slots(1, 16).ok());
    ASSERT_TRUE(b.allocate_slots(1, 16).ok());
    ASSERT_TRUE(a.register_full_blocks(1, tokens, {}).ok());
    for (size_t n = 1; n <= tokens.size(); ++n) {
        ASSERT_TRUE(b.register_full_blocks(1, std::span(tokens).first(n), {}).ok());
    }
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_NE(b.pool().key(b.table(1)->blocks()[i]), nullptr);
        EXPECT_EQ(*a.pool().key(a.table(1)->blocks()[i]), *b.pool().key(b.table(1)->blocks()[i]));
    }
}

TEST(KvManager, AttachedRequestRegistersItsNewBlocksWithTheRightParent) {
    // Only the first 2 blocks are cached. A request attaches them, writes 2 more blocks and
    // registers: the new blocks must chain on the attached ones, so all 4 are then found.
    const auto tokens = iota_tokens(3, 16);
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(1, 8).ok());
    ASSERT_TRUE(m.register_full_blocks(1, std::span(tokens).first(8), {}).ok());
    ASSERT_TRUE(m.free(1).ok());
    EXPECT_EQ(m.prefix_hit(tokens, {}), 8);
    EXPECT_EQ(m.attach_prefix(2, tokens, {}, 15).value(), 8);
    ASSERT_TRUE(m.allocate_slots(2, 8).ok());
    ASSERT_TRUE(m.register_full_blocks(2, tokens, {}).ok());
    EXPECT_EQ(m.prefix_hit(tokens, {}), 16);
    EXPECT_TRUE(m.check_invariants().ok());
}

// Sliding window (T37): after a step, the next query (position num_tokens) needs keys from
// num_tokens - window + 1 on; blocks wholly before that are given back and their table slots
// become kNullBlock, so positions keep their blocks.
TEST(KvManager, FreeOutsideWindowReleasesWholeBlocksBeforeTheWindow) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(1, 13).ok());  // positions 0-12 in 4 blocks
    const std::vector<BlockId> before = m.table(1)->blocks();
    // Next query at 13 with window 6 sees keys 8..13: blocks 0 and 1 (keys 0-7) go.
    auto freed = m.free_outside_window(1, 6);
    ASSERT_TRUE(freed.ok()) << freed.status().to_string();
    EXPECT_EQ(*freed, 2);
    EXPECT_EQ(m.table(1)->blocks(),
              (std::vector<BlockId>{kNullBlock, kNullBlock, before[2], before[3]}));
    EXPECT_EQ(m.table(1)->num_tokens(), 13);
    EXPECT_EQ(m.pool().num_used(), 2);
    EXPECT_TRUE(m.check_invariants().ok()) << m.check_invariants().to_string();
    // Again: nothing more to free, and growing still works.
    EXPECT_EQ(*m.free_outside_window(1, 6), 0);
    ASSERT_TRUE(m.allocate_slots(1, 4).ok());    // positions 13-16
    EXPECT_EQ(*m.free_outside_window(1, 6), 1);  // next query 17 sees 12..: block 2 (8-11) goes
    EXPECT_TRUE(m.check_invariants().ok()) << m.check_invariants().to_string();
    ASSERT_TRUE(m.free(1).ok());
    EXPECT_EQ(m.pool().num_used(), 0);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, FreeOutsideWindowKeepsWhatTheWindowNeeds) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    ASSERT_TRUE(m.allocate_slots(1, 8).ok());
    EXPECT_EQ(*m.free_outside_window(1, 0), 0);  // 0: no window
    EXPECT_EQ(*m.free_outside_window(1, 9), 0);  // window covers everything
    EXPECT_EQ(*m.free_outside_window(1, 5), 1);  // next query 8 sees 4..8: block 0 goes
    EXPECT_EQ(*m.free_outside_window(1, 1), 1);  // sees only 8: block 1 (4-7) goes too
    EXPECT_EQ(m.free_outside_window(2, 4).status().code(), ErrorCode::kNotFound);
    EXPECT_EQ(m.free_outside_window(1, -1).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_TRUE(m.check_invariants().ok());
}

TEST(KvManager, WindowFreeingIsInTheDiffStreamAndCsr) {
    auto m = KvManager::create({.num_blocks = 8, .block_size = 4}).value();
    PageTableMirror mirror;
    ASSERT_TRUE(m.allocate_slots(1, 12).ok());
    ASSERT_TRUE(m.free_outside_window(1, 4).ok());  // next query 12 sees 9..: blocks 0, 1 go
    ASSERT_TRUE(apply_diffs(m.take_diffs(), mirror).ok());
    EXPECT_EQ(mirror, m.snapshot());
    const std::vector<RequestId> batch{1};
    const auto csr = m.export_csr(batch);
    ASSERT_TRUE(csr.ok()) << csr.status().to_string();
    EXPECT_EQ(csr->indices[0], kNullBlock);
    EXPECT_EQ(csr->indices[1], kNullBlock);
    EXPECT_NE(csr->indices[2], kNullBlock);
}

// Forked and prefix-registered tables keep working with freed slots: refs stay balanced, and
// registration keeps the hash chain (it hashes tokens, not block ids).
TEST(KvManager, WindowFreeingWorksWithForkAndRegistration) {
    auto m = KvManager::create({.num_blocks = 16, .block_size = 4}).value();
    const auto tokens = iota_tokens(100, 16);
    ASSERT_TRUE(m.allocate_slots(1, 16).ok());
    ASSERT_TRUE(m.register_full_blocks(1, std::span(tokens).first(4), {}).ok());
    ASSERT_TRUE(m.free_outside_window(1, 5).ok());  // next query 16 sees 12..: blocks 0-2 go
    ASSERT_TRUE(m.register_full_blocks(1, tokens, {}).ok());
    ASSERT_TRUE(m.fork(1, 2).ok());
    EXPECT_TRUE(m.check_invariants().ok()) << m.check_invariants().to_string();
    ASSERT_TRUE(m.allocate_slots(2, 1).ok());
    ASSERT_TRUE(m.free(1).ok());
    ASSERT_TRUE(m.free(2).ok());
    EXPECT_EQ(m.pool().num_used(), 0);
    EXPECT_TRUE(m.check_invariants().ok());
}

}  // namespace
}  // namespace ulie::kv
