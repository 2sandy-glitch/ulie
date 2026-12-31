// SPDX-License-Identifier: Apache-2.0
// check_gguf_test.cpp: `ulie selftest` and `ulie bench` on a GGUF file (RFC-0009 section 8). The
// golden has the form of a llama.cpp reference: the ids, the file's name and its SHA-256. Its ids
// are those of the safetensors twin, so a file with one other weight must fail the check.

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_device.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/usable_memory.h"
#include "commands.h"
#include "engine/generate/greedy_generate.h"
#include "gguf_command_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "test_devices.h"
#include "testkit/schema_check.h"
#include "testkit/selftest.h"
#include "ulie/loader.h"

namespace {

using nlohmann::json;
using ulie::app::testing::expect_refusal;
using ulie::app::testing::join;
using ulie::app::testing::run;
using ulie::app::testing::RunResult;
using Strings = std::vector<std::string>;

json read(const std::filesystem::path& file) {
    std::ifstream in(file);
    return json::parse(in, nullptr, /*allow_exceptions=*/false);
}

class CheckGguf : public ulie::app::testing::GgufCommandTest {
protected:
    // The model files, and a golden for the GGUF file with the ids of the twin.
    void write_files() const {
        GgufCommandTest::write_files();
        const auto twin = ulie::models::cpu::LlamaCpuModel::load(dir / "twin", nullptr);
        ASSERT_TRUE(twin.ok()) << twin.status().to_string();
        json prompts = json::array();
        const std::array<std::pair<const char*, std::vector<int32_t>>, 3> inputs = {
            {{"short", {72}}, {"text", {84, 104, 101, 32, 99, 97, 116}}, {"end", {257, 10, 257}}}};
        ulie::engine::GreedyOptions options;
        options.max_new_tokens = 8;
        for (const auto& [id, input] : inputs) {
            const auto r = ulie::engine::greedy_generate(*twin, input, options);
            ASSERT_TRUE(r.ok()) << r.status().to_string();
            prompts.push_back({{"id", id},
                               {"input_ids", input},
                               {"generated_ids", r->tokens},
                               {"second_ids", std::vector<int32_t>(8, 0)},
                               {"top2_gaps", std::vector<float>(8, 1.0F)}});
        }
        write_golden({{"llama_cpp", "v1.2.0"},
                      {"repo", "tiny/gguf"},
                      {"revision", "0123abcd"},
                      {"file", "tiny.gguf"},
                      {"sha256", ulie::loader::sha256_file(dir / "tiny.gguf").value()},
                      {"command", "llama-server -m tiny.gguf"},
                      {"settings", {{"temperature", 0.0}, {"ignore_eos", true}}},
                      {"prompts", prompts}});
    }

    void write_golden(const json& manifest) const {
        std::filesystem::create_directories(dir / "golden");
        ulie::loader::testing::write_text(dir / "golden" / "manifest.json", manifest.dump());
    }

    // The same golden for a file with one other weight. Its hash is right, so the ids decide.
    void change_a_weight() {
        tiny.changed_weight = true;
        tiny.write_gguf(dir / "tiny.gguf");
        json manifest = read(dir / "golden" / "manifest.json");
        manifest["sha256"] = ulie::loader::sha256_file(dir / "tiny.gguf").value();
        write_golden(manifest);
    }

    // `ulie <command> --golden golden --model tiny.gguf <more>`.
    [[nodiscard]] RunResult check(const std::string& command, const Strings& more = {}) const {
        return run(join({command, "--golden", (dir / "golden").string(), "--model",
                         (dir / "tiny.gguf").string()},
                        more));
    }

    // The section of a results file that matches the schema.
    static json section(const std::filesystem::path& file, const char* name) {
        const json results = read(file);
        EXPECT_EQ(ulie::testkit::schema_errors(read(ULIE_RESULTS_SCHEMA), results), Strings{});
        return results.is_object() ? results.value(name, json()) : json();
    }

    void expect_weights(const json& weights) const {
        EXPECT_EQ(weights["format"], "gguf");
        EXPECT_EQ(weights["file"], "tiny.gguf");
        EXPECT_EQ(weights["sha256"], ulie::loader::sha256_file(dir / "tiny.gguf").value());
        EXPECT_EQ(weights["tensor_types"], (json{{"F32", 9}, {"Q8_0", 15}}));
    }
};

using SelftestGguf = CheckGguf;
using BenchGguf = CheckGguf;

TEST_F(SelftestGguf, PassesWithTheIdsOfTheTwin) {
    write_files();
    const std::string results = (dir / "results.json").string();
    const RunResult r = check("selftest", {"--suite", "full", "--output", results});
    EXPECT_EQ(r.code, ulie::app::kExitOk) << r.out << r.err;
    for (const char* prompt : {"short", "text", "end"}) {
        EXPECT_NE(r.out.find(std::string("PASS cpu  golden.golden.") + prompt + "  8/8 ids"),
                  std::string::npos)
            << r.out;
    }
    const json s = section(results, "selftest");
    EXPECT_EQ(s["model"], "tiny/gguf@0123abcd");
    ASSERT_EQ(s["weights"].size(), 1U);
    EXPECT_EQ(s["weights"][0]["model"], "tiny/gguf@0123abcd");
    expect_weights(s["weights"][0]);
}

TEST_F(SelftestGguf, OneChangedWeightFailsTheCheck) {
    write_files();
    change_a_weight();
    const RunResult r = check("selftest");
    EXPECT_EQ(r.code, ulie::app::kExitCheckFailed) << r.out << r.err;
    // The prompt and the first wrong token.
    EXPECT_NE(r.out.find("FAIL cpu  golden.golden.short  step "), std::string::npos) << r.out;
    EXPECT_NE(r.out.find(", llama.cpp gives "), std::string::npos) << r.out;
}

// The weights would load; the ids would be compared with those of another file.
TEST_F(SelftestGguf, RefusesAFileWithAnotherHash) {
    write_files();
    tiny.changed_weight = true;
    tiny.write_gguf(dir / "tiny.gguf");
    for (const char* command : {"selftest", "bench"}) {
        const RunResult r = check(command);
        EXPECT_EQ(r.code, ulie::app::kExitModelLoad) << r.out << r.err;
        EXPECT_NE((r.out + r.err).find("SHA-256 mismatch for " + (dir / "tiny.gguf").string()),
                  std::string::npos)
            << r.out << r.err;
    }
}

// Other weights give other tokens, so each format has goldens of its own.
TEST_F(SelftestGguf, AGoldenGoesWithItsFormat) {
    write_files();
    const std::string golden = (dir / "golden").string();
    const std::string twin = (dir / "twin").string();
    const auto expect = [](const RunResult& r, const std::string& says) {
        EXPECT_EQ(r.code, ulie::app::kExitModelLoad) << r.out << r.err;
        EXPECT_NE((r.out + r.err).find(says), std::string::npos)
            << says << " is not in: " << r.out << r.err;
    };
    for (const char* command : {"selftest", "bench"}) {
        expect(run({command, "--golden", golden, "--model", twin}),
               "is for the GGUF file tiny.gguf");
    }
    json manifest = read(dir / "golden" / "manifest.json");
    manifest.erase("file");
    manifest.erase("sha256");
    write_golden(manifest);
    for (const char* command : {"selftest", "bench"}) {
        expect(check(command), "is for the safetensors model tiny/gguf");
    }
    EXPECT_EQ(run({"selftest", "--golden", golden, "--model", twin}).code, ulie::app::kExitOk);
}

TEST_F(SelftestGguf, WithoutAModelItNamesTheFileToDownload) {
    write_files();
    const std::string golden = (dir / "golden").string();
    for (const char* command : {"selftest", "bench"}) {
        const RunResult r = run({command, "--golden", golden});
        EXPECT_EQ(r.code, ulie::app::kExitModelLoad) << r.out << r.err;
        for (const char* part : {"weights not found at ", "models--tiny--gguf",
                                 "`hf download tiny/gguf tiny.gguf --revision 0123abcd`"}) {
            EXPECT_NE((r.out + r.err).find(part), std::string::npos)
                << part << " is not in: " << r.out << r.err;
        }
    }
}

TEST_F(SelftestGguf, AModelNeedsOneGolden) {
    write_files();
    const std::string model = (dir / "tiny.gguf").string();
    const std::string golden = (dir / "golden").string();
    expect_refusal(run({"selftest", "--model", model}), ulie::app::kExitUsage,
                   {"--model", "--golden"});
    expect_refusal(run({"selftest", "--model", model, "--golden", golden, "--golden", golden}),
                   ulie::app::kExitUsage, {"--model", "--golden"});
}

// The references keep the name that says who made them.
TEST_F(SelftestGguf, TakesAManifestOfAnyName) {
    write_files();
    std::filesystem::rename(dir / "golden" / "manifest.json",
                            dir / "golden" / "llama_cpp_greedy.json");
    const RunResult r =
        run({"selftest", "--golden", (dir / "golden" / "llama_cpp_greedy.json").string(), "--model",
             (dir / "tiny.gguf").string()});
    EXPECT_EQ(r.code, ulie::app::kExitOk) << r.out << r.err;
    EXPECT_NE(r.out.find("PASS cpu  golden.golden.text"), std::string::npos) << r.out;
}

#if !defined(ULIE_WITH_CUDA) && !defined(ULIE_WITH_HIP)
// With a made-up GPU, so not in a GPU build, which would run its kernels.
TEST_F(SelftestGguf, IsSkippedOnAGpu) {
    write_files();
    std::vector<std::unique_ptr<ulie::ops::Device>> devices;
    devices.push_back(std::make_unique<ulie::cpu::CpuDevice>(
        ulie::cpu::cpu_device_caps(ulie::cpu::detect_cpu_features())));
    devices.push_back(
        std::make_unique<ulie_test::FakeDevice>("cuda:0", ulie_test::fake_cuda_caps(8, 6)));
    ulie::testkit::SelftestOptions options;
    options.goldens = {dir / "golden"};
    options.model = dir / "tiny.gguf";
    const auto outcome = ulie::testkit::run_selftest(devices, options);
    EXPECT_EQ(outcome.failed, 0);
    int skipped = 0;
    for (const ulie::testkit::Check& c : outcome.checks) {
        if (c.device == "cuda:0") {
            ++skipped;
            EXPECT_EQ(c.name, "golden.golden");
            EXPECT_EQ(c.status, "skipped");
            EXPECT_NE(c.detail.find("CPU only"), std::string::npos) << c.detail;
        }
    }
    EXPECT_EQ(skipped, 1);
}
#endif

TEST_F(BenchGguf, RunsWhenTheIdsOfTheTwinComeOut) {
    write_files();
    const std::string results = (dir / "results.json").string();
    const RunResult r =
        check("bench", {"--repetitions", "1", "--decode-tokens", "4", "--output", results});
    EXPECT_EQ(r.code, ulie::app::kExitOk) << r.out << r.err;
    const json b = section(results, "bench");
    EXPECT_EQ(b["model"], "tiny/gguf@0123abcd");
    EXPECT_EQ(b["dtype"], "f32");
    expect_weights(b["weights"]);
    ASSERT_EQ(b["scenarios"].size(), 6U);
    for (const json& s : b["scenarios"]) {
        EXPECT_EQ(s["correctness_gate"], "pass") << s.dump();
        EXPECT_EQ(s["device"], "cpu");
    }
}

TEST_F(BenchGguf, OneChangedWeightGivesNoSpeedOfTheModel) {
    write_files();
    change_a_weight();
    const RunResult r = check("bench", {"--repetitions", "1", "--decode-tokens", "4", "--json"});
    EXPECT_EQ(r.code, ulie::app::kExitCheckFailed) << r.out << r.err;
    const json b = json::parse(r.out, nullptr, /*allow_exceptions=*/false);
    ASSERT_TRUE(b.is_object()) << r.out;
    int failed = 0;
    for (const json& s : b["scenarios"]) {
        if (s["correctness_gate"] == "fail") {
            ++failed;
            EXPECT_TRUE(s["metrics"].empty()) << s.dump();
            EXPECT_NE(s["note"].get<std::string>().find("llama.cpp gives"), std::string::npos)
                << s.dump();
        }
    }
    EXPECT_EQ(failed, 3);  // decode-b1, prefill-512, serve-8
}

TEST_F(BenchGguf, FollowsTheDeviceRule) {
    write_files();
    for (const char* device : {"cuda:0", "hip:1"}) {
        expect_refusal(check("bench", {"--device", device}), ulie::app::kExitUnsupported,
                       {std::string("--device ") + device, "GGUF", "--device cpu"});
    }
}

TEST_F(BenchGguf, AModelThatDoesNotFitGivesExitCode5) {
    if (ulie::cpu::read_usable_memory().available == 0) {
        GTEST_SKIP() << "the free memory is unknown here";
    }
    write_files();
    // 1 KiB of KV cache for a token of the tiny model, and 8 users: 8 times the RAM.
    const uint64_t tokens =
        std::min<uint64_t>(ulie::cpu::read_host_memory().total / 1024, 2000000000);
    expect_refusal(check("bench", {"--decode-tokens", std::to_string(tokens)}),
                   ulie::app::kExitOutOfMemory, {"cpu: the model does not fit"});
}

}  // namespace
