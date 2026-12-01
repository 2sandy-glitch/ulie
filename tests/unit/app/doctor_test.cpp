// SPDX-License-Identifier: Apache-2.0
// doctor_test.cpp: `ulie doctor --json` through run_cli(): one JSON object with the build, OS,
// memory, backends and devices; the CPU is always there and usable; every op has a kernel; a
// forced kernel and a forced fallback show up per op.

#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "cli.h"
#include "commands.h"
#include "ulie/env.h"

namespace {

using nlohmann::json;

json run_doctor_json(const ulie::EnvVars& env, int* exit_code) {
    const std::vector<std::string> args = {"--log-level", "error", "doctor", "--json"};
    std::ostringstream out;
    std::ostringstream err;
    *exit_code = ulie::app::run_cli(args, env, out, err);
    return json::parse(out.str());  // throws (fails the test) if it is not JSON
}

const json& cpu_device(const json& report) {
    for (const json& d : report.at("devices")) {
        if (d.at("id") == "cpu") {
            return d;
        }
    }
    ADD_FAILURE() << "no cpu device";
    return report;
}

TEST(Doctor, JsonHasEverySection) {
    int code = -1;
    const json r = run_doctor_json({}, &code);
    EXPECT_EQ(code, ulie::app::kExitOk);
    EXPECT_EQ(r.at("schema_version"), 1);
    EXPECT_FALSE(r.at("ulie").at("version").get<std::string>().empty());
    EXPECT_EQ(r.at("ulie").at("backends_built").at(0), "cpu");
    EXPECT_FALSE(r.at("os").at("name").get<std::string>().empty());
    EXPECT_TRUE(r.at("memory").contains("total_bytes"));
    EXPECT_EQ(r.at("backends").at(0).at("backend"), "cpu");
    EXPECT_EQ(r.at("backends").at(0).at("devices"), 1);

    const json& cpu = cpu_device(r);
    EXPECT_EQ(cpu.at("verdict"), "usable");
    EXPECT_EQ(cpu.at("dtype"), "f32");
    EXPECT_EQ(cpu.at("caps").at("warp_size"), 1);
    EXPECT_FALSE(cpu.at("caps").at("simd_levels").get<std::string>().empty());
    ASSERT_EQ(cpu.at("kernels").size(), 10U);
    for (const json& k : cpu.at("kernels")) {
        EXPECT_FALSE(k.at("impl").is_null()) << k.dump();
        EXPECT_EQ(k.at("wanted"), "auto");
    }
}

TEST(Doctor, ForcedKernelsAreReported) {
    int code = -1;
    const json r =
        run_doctor_json({{"ULIE_FORCE_IMPL", "gemm:blocked,softmax:no_such_impl"}}, &code);
    EXPECT_EQ(code, ulie::app::kExitOk);
    const json& cpu = cpu_device(r);
    EXPECT_EQ(cpu.at("verdict"), "usable-with-fallbacks");
    for (const json& k : cpu.at("kernels")) {
        if (k.at("op") == "gemm") {
            EXPECT_EQ(k.at("impl"), "blocked");
            EXPECT_FALSE(k.at("fell_back").get<bool>());
        }
        if (k.at("op") == "softmax") {
            EXPECT_TRUE(k.at("fell_back").get<bool>());
            EXPECT_NE(k.at("reason").get<std::string>().find("does not exist"), std::string::npos);
        }
    }
}

TEST(Doctor, UnsupportedDtypeMakesTheCpuUnusable) {
    const std::vector<std::string> args = {"--log-level", "error",  "--dtype",
                                           "bf16",        "doctor", "--json"};
    std::ostringstream out;
    std::ostringstream err;
    const int code = ulie::app::run_cli(args, {}, out, err);
    const json r = json::parse(out.str());
    EXPECT_EQ(code, ulie::app::kExitUnsupported);
    const json& cpu = cpu_device(r);
    EXPECT_EQ(cpu.at("verdict"), "unusable");
    EXPECT_NE(cpu.at("verdict_reason").get<std::string>().find("dtype bf16 is not supported"),
              std::string::npos);
}

}  // namespace
