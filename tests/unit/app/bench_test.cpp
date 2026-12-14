// SPDX-License-Identifier: Apache-2.0
// bench_test.cpp: `ulie bench` through run_cli() (T29): bad flags and a missing golden give the
// documented exit codes; with the tiny-qwen3 weights in the HF cache, a short bench on this
// build's default device passes every correctness gate and writes a bench section that matches
// src/testkit/results.schema.json, with speeds and roofline % filled in.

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

class BenchCommand : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("ulie-bench-" + ulie::testkit::new_run_id());
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    fs::path dir_;
};

TEST_F(BenchCommand, BadFlagsAndAMissingGoldenHaveTheirExitCodes) {
    std::string text;
    EXPECT_EQ(run({"bench"}, &text), ulie::app::kExitUsage);
    EXPECT_NE(text.find("--golden DIR is required"), std::string::npos) << text;
    EXPECT_EQ(run({"bench", "--golden", dir_.string(), "--repetitions", "0"}),
              ulie::app::kExitUsage);
    EXPECT_EQ(run({"bench", "--golden", (dir_ / "nothing").string()}, &text),
              ulie::app::kExitModelLoad);
    EXPECT_NE(text.find("no golden manifest"), std::string::npos) << text;
}

TEST_F(BenchCommand, TinyQwen3BenchPassesItsGatesAndMatchesTheSchema) {
    const fs::path golden = fs::path(ULIE_GOLDEN_DIR) / "tiny-qwen3";
    if (!fs::exists(golden / "manifest.json")) {
        GTEST_SKIP() << "no golden at " << golden;
    }
    const fs::path file = dir_ / "results.json";
    std::string text;
    const int code = run({"bench", "--golden", golden.string(), "--repetitions", "1",
                          "--decode-tokens", "4", "--output", file.string()},
                         &text);
    if (code == ulie::app::kExitModelLoad) {
        GTEST_SKIP() << "tiny-qwen3 weights are not in the Hugging Face cache: " << text;
    }
    ASSERT_EQ(code, ulie::app::kExitOk) << text;
    const json r = read(file);
    EXPECT_EQ(ulie::testkit::schema_errors(read(ULIE_RESULTS_SCHEMA), r),
              std::vector<std::string>{});
    const json& b = r["bench"];
    EXPECT_GT(b["device_limits"]["measured_bandwidth_gbps"].get<double>(), 0.0);
    EXPECT_GT(b["device_limits"]["measured_tflops"].get<double>(), 0.0);
    std::vector<std::string> ids;
    for (const json& s : b["scenarios"]) {
        ids.push_back(s["id"].get<std::string>());
        EXPECT_EQ(s["correctness_gate"], "pass") << s.dump();
        EXPECT_FALSE(s["metrics"].empty()) << s.dump();
        for (const auto& [name, m] : s["metrics"].items()) {
            EXPECT_GT(m["median"].get<double>(), 0.0) << s["id"] << " " << name;
        }
        if (s["id"] != "serve-8") {
            EXPECT_GT(s["roofline_pct"].get<double>(), 0.0) << s.dump();
        }
    }
    EXPECT_EQ(ids, (std::vector<std::string>{"kernel.add", "kernel.silu_mul", "kernel.rms_norm",
                                             "decode-b1", "prefill-512", "serve-8"}));
}

}  // namespace
