// SPDX-License-Identifier: Apache-2.0
// selftest_test.cpp: `ulie selftest` and `ulie doctor --output` through run_cli() (T28): both
// write one results file that matches src/testkit/results.schema.json; selftest passes on this
// machine with the real kernels; bad flags and a missing golden give the documented exit codes.
// With HF weights present, the tiny-qwen3 golden runs on every device of the build.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "cli.h"
#include "commands.h"
#include "testkit/results.h"
#include "testkit/schema_check.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

json read(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream s;
    s << in.rdbuf();
    return json::parse(s.str());
}

int run(std::vector<std::string> args, std::string* out_text = nullptr) {
    args.insert(args.begin(), {"--log-level", "error"});
    std::ostringstream out;
    std::ostringstream err;
    const int code = ulie::app::run_cli(args, {}, out, err);
    if (out_text != nullptr) {
        *out_text = out.str() + err.str();
    }
    return code;
}

class SelftestCommand : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("ulie-selftest-" + ulie::testkit::new_run_id());
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    fs::path dir_;
};

TEST_F(SelftestCommand, DoctorThenSelftestFillOneFileThatMatchesTheSchema) {
    const fs::path file = dir_ / "results.json";
    ASSERT_EQ(run({"doctor", "--output", file.string(), "--label", "ci-machine"}),
              ulie::app::kExitOk);
    std::string text;
    ASSERT_EQ(run({"selftest", "--output", file.string()}, &text), ulie::app::kExitOk) << text;
    EXPECT_NE(text.find("PASS cpu  kernel.gemm"), std::string::npos) << text;
    const json r = read(file);
    EXPECT_EQ(ulie::testkit::schema_errors(read(ULIE_RESULTS_SCHEMA), r),
              std::vector<std::string>{});
    EXPECT_EQ(r["machine_label"], "ci-machine");
    ASSERT_FALSE(r["devices"].empty());
    EXPECT_EQ(r["devices"][0]["id"], "cpu");
    EXPECT_FALSE(r["devices"][0]["kernels"].empty());
    EXPECT_EQ(r["selftest"]["suite"], "quick");
    EXPECT_EQ(r["selftest"]["failed"], 0);
    EXPECT_GT(r["selftest"]["passed"].get<int>(), 0);
    EXPECT_TRUE(r["bench"].is_null());
}

TEST_F(SelftestCommand, BadFlagsAndMissingGoldensHaveTheirExitCodes) {
    EXPECT_EQ(run({"selftest", "--suite", "huge"}), ulie::app::kExitUsage);
    std::string text;
    EXPECT_EQ(run({"selftest", "--golden", (dir_ / "nothing").string()}, &text),
              ulie::app::kExitModelLoad);
    EXPECT_NE(text.find("no golden manifest"), std::string::npos) << text;
    std::ofstream(dir_ / "not-results.json") << "[1, 2]";
    EXPECT_EQ(run({"doctor", "--output", (dir_ / "not-results.json").string()}),
              ulie::app::kExitUsage);
}

// The golden subset with a real (tiny random) model: every device of this build gets the HF ids.
TEST_F(SelftestCommand, TinyQwen3GoldenPassesOnEveryDevice) {
    const fs::path golden = fs::path(ULIE_GOLDEN_DIR) / "tiny-qwen3";
    if (!fs::exists(golden / "manifest.json")) {
        GTEST_SKIP() << "no golden at " << golden;
    }
    std::string text;
    const int code = run({"selftest", "--golden", golden.string(), "--json"}, &text);
    if (code == ulie::app::kExitModelLoad && text.find("weights not found") != std::string::npos) {
        GTEST_SKIP() << "tiny-qwen3 weights are not in the Hugging Face cache";
    }
    ASSERT_EQ(code, ulie::app::kExitOk) << text;
    const json section = json::parse(text.substr(0, text.rfind('}') + 1));
    int golden_checks = 0;
    for (const json& c : section["checks"]) {
        if (c["name"].get<std::string>().rfind("golden.tiny-qwen3.", 0) == 0) {
            ++golden_checks;
            EXPECT_EQ(c["status"], "pass") << c.dump();
        }
    }
    EXPECT_GE(golden_checks, 2);  // two prompts per device in the quick suite
}

}  // namespace
