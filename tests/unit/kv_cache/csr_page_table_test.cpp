// SPDX-License-Identifier: Apache-2.0
// csr_page_table_test.cpp: CSR export against a hand-built example and its error paths.

#include "kv_cache/page_table/csr_page_table.h"

#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace ulie::kv {
namespace {

TEST(CsrPageTable, MatchesHandBuiltExample) {
    // Block size 4. Request A: 6 tokens -> 2 blocks, last holds 2. B: 4 tokens -> 1 block, last
    // full (4). C: 0 tokens -> no blocks, last_page_len 0. D: 9 tokens -> 3 blocks, last holds 1.
    auto p = BlockPool::create({.num_blocks = 16, .block_size = 4}).value();
    BlockTable a;
    BlockTable b;
    const BlockTable c;
    BlockTable d;
    BlockTable spacer;
    ASSERT_TRUE(spacer.append_slots(p, 4).ok());  // id 0, so the ids below are shuffled
    ASSERT_TRUE(a.append_slots(p, 1).ok());       // id 1
    ASSERT_TRUE(d.append_slots(p, 5).ok());       // ids 2, 3
    ASSERT_TRUE(b.append_slots(p, 4).ok());       // id 4
    ASSERT_TRUE(a.append_slots(p, 5).ok());       // id 5
    ASSERT_TRUE(d.append_slots(p, 4).ok());       // id 6
    const std::vector<const BlockTable*> batch{&a, &b, &c, &d};
    const auto csr = build_csr(batch, 4);
    ASSERT_TRUE(csr.ok());
    EXPECT_EQ(csr->indptr, (std::vector<int32_t>{0, 2, 3, 3, 6}));
    EXPECT_EQ(csr->indices, (std::vector<int32_t>{1, 5, 4, 2, 3, 6}));
    EXPECT_EQ(csr->last_page_len, (std::vector<int32_t>{2, 4, 0, 1}));
}

TEST(CsrPageTable, EmptyBatch) {
    const auto csr = build_csr({}, 16);
    ASSERT_TRUE(csr.ok());
    EXPECT_EQ(csr->indptr, (std::vector<int32_t>{0}));
    EXPECT_TRUE(csr->indices.empty());
    EXPECT_TRUE(csr->last_page_len.empty());
}

TEST(CsrPageTable, Errors) {
    const BlockTable t;
    const std::vector<const BlockTable*> null_batch{nullptr};
    EXPECT_EQ(build_csr(null_batch, 4).status().code(), ErrorCode::kInvalidArgument);
    const std::vector<const BlockTable*> one{&t};
    EXPECT_EQ(build_csr(one, 0).status().code(), ErrorCode::kInvalidArgument);
}

TEST(CsrPageTable, OffsetOverflowIsAnError) {
    constexpr int32_t kMax = std::numeric_limits<int32_t>::max();
    EXPECT_EQ(detail::csr_advance(0, 5).value(), 5);
    EXPECT_EQ(detail::csr_advance(kMax - 1, 1).value(), kMax);
    EXPECT_EQ(detail::csr_advance(kMax, 1).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(detail::csr_advance(1, static_cast<size_t>(kMax)).status().code(),
              ErrorCode::kOutOfRange);
    EXPECT_EQ(detail::csr_advance(-1, 0).status().code(), ErrorCode::kOutOfRange);
}

}  // namespace
}  // namespace ulie::kv
