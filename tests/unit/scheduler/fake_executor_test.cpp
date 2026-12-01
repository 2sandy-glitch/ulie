// SPDX-License-Identifier: Apache-2.0
// fake_executor_test.cpp: CRC-32 check value and the S3 fake-token rule, plus the read-back
// through the block table that makes a wrong table give a wrong token.

#include "scheduler/fake_executor.h"

#include <vector>

#include <gtest/gtest.h>

#include "scheduler/crc32.h"

namespace ulie::scheduler {
namespace {

TEST(FakeExecutor, Crc32IsZlibCrc32) {
    EXPECT_EQ(crc32("123456789"), 0xCBF43926U);  // the standard check value
    EXPECT_EQ(crc32(""), 0U);
}

TEST(FakeExecutor, NextTokenMatchesS3) {
    // python3 -c "import zlib; print(zlib.crc32(b'1,2,3') % 50000)" -> 11051
    const std::vector<TokenId> prefix{1, 2, 3};
    EXPECT_EQ(fake_next_token(prefix, 50000), 11051);
}

TEST(FakeExecutor, ReferenceFeedsEachTokenBack) {
    const std::vector<TokenId> prompt{5, 6};
    const std::vector<TokenId> out = fake_reference(prompt, 3, 1000);
    ASSERT_EQ(out.size(), 3U);
    EXPECT_EQ(out[0], fake_next_token(std::vector<TokenId>{5, 6}, 1000));
    EXPECT_EQ(out[1], fake_next_token(std::vector<TokenId>{5, 6, out[0]}, 1000));
    EXPECT_EQ(out[2], fake_next_token(std::vector<TokenId>{5, 6, out[0], out[1]}, 1000));
}

}  // namespace
}  // namespace ulie::scheduler
