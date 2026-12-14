// SPDX-License-Identifier: Apache-2.0
// block_table_diff_test.cpp: replay of staged diffs and its error paths.

#include "kv_cache/blocks/block_table_diff.h"

#include <vector>

#include <gtest/gtest.h>

namespace ulie::kv {
namespace {

TEST(BlockTableDiff, ReplayBuildsTables) {
    const std::vector<BlockTableDiff> diffs{
        {DiffOp::kCreate, 1, -1, kNullBlock}, {DiffOp::kAppend, 1, 0, 4},
        {DiffOp::kAppend, 1, 1, 2},           {DiffOp::kCreate, 2, -1, kNullBlock},
        {DiffOp::kAppend, 2, 0, 4},           {DiffOp::kReplace, 1, 1, 7},
        {DiffOp::kCreate, 3, -1, kNullBlock}, {DiffOp::kDrop, 3, -1, kNullBlock},
    };
    PageTableMirror m;
    ASSERT_TRUE(apply_diffs(diffs, m).ok());
    EXPECT_EQ(m, (PageTableMirror{{1, {4, 7}}, {2, {4}}}));
}

TEST(BlockTableDiff, BadDiffsAreInternalErrors) {
    PageTableMirror m{{1, {0}}};
    const std::vector<BlockTableDiff> dup_create{{DiffOp::kCreate, 1, -1, kNullBlock}};
    EXPECT_EQ(apply_diffs(dup_create, m).code(), ErrorCode::kInternal);
    const std::vector<BlockTableDiff> unknown{{DiffOp::kAppend, 9, 0, 1}};
    EXPECT_EQ(apply_diffs(unknown, m).code(), ErrorCode::kInternal);
    const std::vector<BlockTableDiff> gap{{DiffOp::kAppend, 1, 3, 1}};
    EXPECT_EQ(apply_diffs(gap, m).code(), ErrorCode::kInternal);
    const std::vector<BlockTableDiff> past_end{{DiffOp::kReplace, 1, 1, 1}};
    EXPECT_EQ(apply_diffs(past_end, m).code(), ErrorCode::kInternal);
    const std::vector<BlockTableDiff> drop_unknown{{DiffOp::kDrop, 5, -1, kNullBlock}};
    EXPECT_EQ(apply_diffs(drop_unknown, m).code(), ErrorCode::kInternal);
    EXPECT_EQ(m, (PageTableMirror{{1, {0}}}));
}

}  // namespace
}  // namespace ulie::kv
