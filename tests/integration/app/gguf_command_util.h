// SPDX-License-Identifier: Apache-2.0
// gguf_command_util.h: runs the ulie commands in this process on the tiny GGUF model and on its
// safetensors twin (tiny_gguf_util.h). Both hold the same weights, so they must answer alike.
#pragma once

#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "cli.h"
#include "loader_test_util.h"
#include "tiny_gguf_util.h"

namespace ulie::app::testing {

struct RunResult {
    int code = 0;
    std::string out;
    std::string err;
};

inline RunResult run(std::vector<std::string> args) {
    args.insert(args.begin(), {"--log-level", "error"});
    std::ostringstream out;
    std::ostringstream err;
    const int code = run_cli(args, {}, out, err);
    return {.code = code, .out = out.str(), .err = err.str()};
}

// A folder with tiny.gguf, the text files it needs in text/, and the twin in twin/.
class GgufCommandTest : public ::testing::Test {
protected:
    void write_files() const {
        tiny.write_gguf(dir / "tiny.gguf");
        std::filesystem::remove_all(dir / "text");
        tiny.write_text_files(dir / "text");
        std::filesystem::remove_all(dir / "twin");
        tiny.write_twin(dir / "twin");
    }

    [[nodiscard]] std::vector<std::string> gguf_flags() const {
        return {"--model", (dir / "tiny.gguf").string(), "--tokenizer", (dir / "text").string()};
    }

    [[nodiscard]] std::vector<std::string> twin_flags() const {
        return {"--model", (dir / "twin").string()};
    }

    models::cpu::testing::TinyGguf tiny;  // NOLINT(*-non-private-member-*): test fixture
    loader::testing::TempDir dir;         // NOLINT(*-non-private-member-*): test fixture
};

// The command must end with `code`, print nothing to stdout, and say every string of `says`.
inline void expect_refusal(const RunResult& r, int code, const std::vector<std::string>& says) {
    EXPECT_EQ(r.code, code) << r.err;
    EXPECT_EQ(r.out, "");
    for (const std::string& s : says) {
        EXPECT_NE(r.err.find(s), std::string::npos) << s << " is not in: " << r.err;
    }
}

// `first` followed by `more`.
inline std::vector<std::string> join(std::vector<std::string> first,
                                     const std::vector<std::string>& more) {
    first.insert(first.end(), more.begin(), more.end());
    return first;
}

}  // namespace ulie::app::testing
