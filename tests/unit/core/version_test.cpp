// SPDX-License-Identifier: Apache-2.0
// version_test.cpp: ulie::version() must match the ULIE_VERSION_* macros.

#include "ulie/version.h"

#include <string>
#include <string_view>

#include <gtest/gtest.h>

namespace {

TEST(Version, MatchesMacros) {
    const std::string expected = std::to_string(ULIE_VERSION_MAJOR) + "." +
                                 std::to_string(ULIE_VERSION_MINOR) + "." +
                                 std::to_string(ULIE_VERSION_PATCH);
    EXPECT_EQ(ulie::version(), expected);
}

TEST(Version, MatchesVersionString) {
    EXPECT_EQ(ulie::version(), std::string_view(ULIE_VERSION_STRING));
}

TEST(Version, IsNotEmpty) {
    EXPECT_FALSE(ulie::version().empty());
}

}  // namespace
