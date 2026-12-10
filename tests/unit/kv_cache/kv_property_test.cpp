// SPDX-License-Identifier: Apache-2.0
// kv_property_test.cpp: seeded random operation sequences with the full invariant check after
// every step (NFR-M07, ADR-0016 "How we check it").

#include <cstdint>
#include <random>

#include <gtest/gtest.h>

#include "kv_ops_driver.h"

namespace ulie::kv {
namespace {

struct Shape {
    int32_t num_blocks;
    int32_t block_size;
};

// Tiny pools force exhaustion, eviction and copy-on-write often; block size 1 and a larger pool
// cover the edges. std::mt19937 output is fixed by the standard, and only its raw output is used
// (no distributions), so the sequences are the same on every platform.
TEST(KvProperty, InvariantsHoldAfterEveryRandomStep) {
    const Shape shapes[] = {
        {.num_blocks = 1, .block_size = 1},   {.num_blocks = 3, .block_size = 4},
        {.num_blocks = 8, .block_size = 4},   {.num_blocks = 16, .block_size = 1},
        {.num_blocks = 32, .block_size = 16}, {.num_blocks = 64, .block_size = 3}};
    constexpr int kSeeds = 25;
    constexpr int kSteps = 400;
    uint64_t total_steps = 0;
    uint64_t total_copies = 0;
    for (const Shape& s : shapes) {
        for (int seed = 0; seed < kSeeds; ++seed) {
            std::mt19937 rng(static_cast<uint32_t>((seed * 7919) + s.num_blocks));
            testing::KvOpsDriver d(
                KvManager::create({.num_blocks = s.num_blocks, .block_size = s.block_size})
                    .value());
            for (int i = 0; i < kSteps; ++i) {
                const auto op = static_cast<uint8_t>(rng());
                const auto a = static_cast<uint32_t>(rng());
                const auto b = static_cast<uint32_t>(rng());
                const Status st = d.step(op, a, b);
                ASSERT_TRUE(st.ok()) << st.to_string() << " (pool " << s.num_blocks << "x"
                                     << s.block_size << ", seed " << seed << ", step " << i
                                     << ", op " << (op % testing::KvOpsDriver::kNumOps) << ")";
            }
            total_steps += d.steps();
            total_copies += d.copies();
        }
    }
    EXPECT_EQ(total_steps, 6U * kSeeds * kSteps);
    EXPECT_GT(total_copies, 0U);  // copy-on-write paths were exercised
}

}  // namespace
}  // namespace ulie::kv
