// SPDX-License-Identifier: Apache-2.0
// gguf_recipe_test.cpp: random changes to a small valid GGUF model, one file at a time through the
// whole load of a CPU model (gguf_recipe.h). gguf_model_fuzz runs the same driver for longer.

#include "gguf_recipe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"

namespace {

using ulie::loader::testing::TempDir;
using ulie::models::cpu::testing::RecipeEnd;
using ulie::models::cpu::testing::RecipeResult;
using ulie::models::cpu::testing::run_recipe;

TEST(GgufRecipe, TheUnchangedFileRuns) {
    const TempDir dir;
    const RecipeResult r = run_recipe({}, dir.path());
    EXPECT_EQ(r.end, RecipeEnd::kRan);
    EXPECT_EQ(r.broken, "");
}

// std::mt19937 gives the same numbers on every platform. A byte changes something in about 1 of 25
// cases, so a file has one or two changes on average.
TEST(GgufRecipe, EveryChangedFileIsRefusedCleanlyOrRuns) {
    constexpr int kFiles = 3000;
    const TempDir dir;
    std::mt19937 rng(9);
    std::array<int, 5> ends{};
    for (int i = 0; i < kFiles; ++i) {
        std::vector<uint8_t> recipe(80);
        for (uint8_t& b : recipe) {
            b = static_cast<uint8_t>(rng());
        }
        const RecipeResult r = run_recipe(recipe, dir.path());
        ASSERT_EQ(r.broken, "") << "file " << i << ", end " << static_cast<int>(r.end);
        ++ends.at(static_cast<std::size_t>(r.end));
    }
    for (const int files : ends) {  // every check refused some files, and some ran
        EXPECT_GT(files, 0);
    }
}

}  // namespace
