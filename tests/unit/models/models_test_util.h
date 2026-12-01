// SPDX-License-Identifier: Apache-2.0
// models_test_util.h: reads the stored config samples and edits copies of them for the tests.
#pragma once

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace ulie::models::testing {

inline std::filesystem::path config_dir() {
    return std::filesystem::path(ULIE_SOURCE_DIR) / "tests/data/configs";
}

// The text of tests/data/configs/<name>; fails the test when missing.
inline std::string read_sample(std::string_view name) {
    const auto path = config_dir() / name;
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << "cannot read " << path;
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

inline nlohmann::json sample_json(std::string_view name) {
    return nlohmann::json::parse(read_sample(name));
}

}  // namespace ulie::models::testing
