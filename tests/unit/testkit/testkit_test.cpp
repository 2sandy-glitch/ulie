// SPDX-License-Identifier: Apache-2.0
// testkit_test.cpp: the test kit's parts (T28): the results file (new, merge, refuse, atomic
// write) and its schema, the schema checker itself, the CPU kernel grid (passes with the real
// kernels; planted wrong kernels fail), and the golden check's rules (exact on the CPU, near-ties
// only where allowed) with a scripted model, and the golden logit error from top-k files.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "testkit/bench.h"
#include "testkit/checks.h"
#include "testkit/cpu_checks.h"
#include "testkit/golden_check.h"
#include "testkit/results.h"
#include "testkit/schema_check.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::testkit::Check;

json load_schema() {
    std::ifstream in(ULIE_RESULTS_SCHEMA);
    std::stringstream s;
    s << in.rdbuf();
    return json::parse(s.str());
}

class TempDir {
public:
    TempDir() {
        path_ = fs::temp_directory_path() / ("ulie-testkit-" + ulie::testkit::new_run_id());
        fs::create_directories(path_);
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

TEST(Results, RunIdAndTimeHaveTheirFormats) {
    static const std::regex uuid(
        "^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$");
    static const std::regex iso(R"(^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$)");
    const std::string a = ulie::testkit::new_run_id();
    EXPECT_TRUE(std::regex_match(a, uuid)) << a;
    EXPECT_NE(a, ulie::testkit::new_run_id());
    EXPECT_TRUE(std::regex_match(ulie::testkit::utc_now(), iso));
}

TEST(Results, NewFileMatchesTheSchemaAndKeepsOtherSections) {
    TempDir dir;
    const fs::path file = dir.path() / "results.json";
    auto r = ulie::testkit::open_results(file, "test-machine", "");
    ASSERT_TRUE(r.ok()) << r.status().to_string();
    EXPECT_EQ((*r)["machine_label"], "test-machine");
    EXPECT_TRUE((*r)["selftest"].is_null());
    EXPECT_GE((*r)["cpu"]["threads"].get<int>(), 1);
    EXPECT_EQ(ulie::testkit::schema_errors(load_schema(), *r), std::vector<std::string>{});
    (*r)["selftest"] = {{"suite", "quick"},  {"model", nullptr}, {"passed", 1},
                        {"failed", 0},       {"skipped", 0},     {"checks", json::array()},
                        {"mutants", nullptr}};
    ASSERT_TRUE(ulie::testkit::write_results(file, *r).ok());
    EXPECT_FALSE(fs::exists(dir.path() / "results.json.tmp"));

    // A second command opens the same file: its run id and the selftest section stay; no label
    // keeps the old one.
    auto again = ulie::testkit::open_results(file, "", "");
    ASSERT_TRUE(again.ok());
    EXPECT_EQ((*again)["run_id"], (*r)["run_id"]);
    EXPECT_EQ((*again)["selftest"]["passed"], 1);
    EXPECT_EQ((*again)["machine_label"], "test-machine");
    EXPECT_EQ(ulie::testkit::schema_errors(load_schema(), *again), std::vector<std::string>{});
}

TEST(Results, RefusesAFileThatIsNotAResultsFile) {
    TempDir dir;
    const fs::path file = dir.path() / "other.json";
    std::ofstream(file) << R"({"hello": 1})";
    auto r = ulie::testkit::open_results(file, "", "");
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ulie::ErrorCode::kInvalidArgument);
}

TEST(SchemaCheck, FindsMissingFieldsWrongTypesAndBadValues) {
    const json schema = load_schema();
    TempDir dir;
    auto r = ulie::testkit::open_results(dir.path() / "r.json", "", "");
    ASSERT_TRUE(r.ok());
    json bad = *r;
    bad.erase("os");
    bad["cpu"]["cores"] = "six";
    bad["schema_version"] = 2;
    bad["devices"] = json::array({{{"id", "cpu"}, {"verdict", "great"}}});
    const std::vector<std::string> errors = ulie::testkit::schema_errors(schema, bad);
    auto has = [&](const std::string& part) {
        for (const std::string& e : errors) {
            if (e.find(part) != std::string::npos) {
                return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(has(": missing \"os\"")) << ::testing::PrintToString(errors);
    EXPECT_TRUE(has("/cpu/cores: must be of type"));
    EXPECT_TRUE(has("/schema_version: must be 1"));
    EXPECT_TRUE(has("/devices/0/verdict: must be one of"));
    EXPECT_TRUE(has("/devices/0: missing \"kernels\""));
}

const Check* find(const std::vector<Check>& checks, const std::string& prefix) {
    for (const Check& c : checks) {
        if (c.name.rfind(prefix, 0) == 0) {
            return &c;
        }
    }
    return nullptr;
}

TEST(CpuKernelChecks, TheRealKernelsPassEveryOp) {
    const auto kernels =
        ulie::cpu::select_cpu_kernels(ulie::cpu::detect_cpu_features(), "", nullptr);
    for (const bool full : {false, true}) {
        const std::vector<Check> checks = ulie::testkit::cpu_kernel_checks(kernels, full);
        ASSERT_EQ(checks.size(), 10U);  // one per op
        for (const Check& c : checks) {
            EXPECT_NE(c.status, "fail") << c.name << ": " << c.detail;
        }
        const Check* embedding = find(checks, "kernel.embedding");
        const Check* gemm = find(checks, "kernel.gemm");
        ASSERT_NE(embedding, nullptr);
        ASSERT_NE(gemm, nullptr);
        EXPECT_EQ(embedding->status, "skipped");
        EXPECT_EQ(gemm->status, "pass");
    }
}

// Planted bugs: a wrong add (one element off by a little), a GEMM that drops the last k term and
// an RMSNorm without its weight must each fail their check, and only theirs.
void bad_add(const float* a, const float* b, float* out, std::size_t n) {
    ulie::cpu::add_ref(a, b, out, n);
    out[n - 1] += 1e-3F;
}

void bad_gemm(const ulie::ops::GemmArgs& g) {
    ulie::ops::GemmArgs short_k = g;
    short_k.k = g.k - 1;
    ulie::cpu::gemm_ref(short_k);
}

void bad_rms_norm(const float* x, const float*, float* y, std::size_t rows, std::size_t n,
                  float eps) {
    const std::vector<float> ones(n, 1.0F);
    ulie::cpu::rms_norm_ref(x, ones.data(), y, rows, n, eps);
}

TEST(CpuKernelChecks, PlantedWrongKernelsFail) {
    auto kernels = ulie::cpu::select_cpu_kernels(ulie::cpu::detect_cpu_features(), "", nullptr);
    kernels.add = bad_add;
    kernels.gemm = bad_gemm;
    kernels.rms_norm = bad_rms_norm;
    const std::vector<Check> checks = ulie::testkit::cpu_kernel_checks(kernels, false);
    for (const Check& c : checks) {
        const bool planted = c.name.rfind("kernel.add", 0) == 0 ||
                             c.name.rfind("kernel.gemm", 0) == 0 ||
                             c.name.rfind("kernel.rms_norm", 0) == 0;
        EXPECT_EQ(c.status == "fail", planted) << c.name << ": " << c.detail;
    }
}

ulie::testkit::GoldenSet scripted_set() {
    ulie::testkit::GoldenSet set;
    set.model = "scripted";
    set.near_tie = 1e-3;
    set.prompts.push_back({.id = "a",
                           .input = {1, 2, 3},
                           .want = {4, 5, 6},
                           .gap = {0.5F, 1e-4F, 0.5F},
                           .topk_ids = {},
                           .topk_values = {},
                           .k = 0});
    return set;
}

// A "model" whose top token after a step of `n` cached tokens is script[n].
std::vector<Check> run_scripted(const std::vector<int32_t>& picks, bool near_ties,
                                const ulie::testkit::GoldenSet& set = scripted_set()) {
    std::size_t step = 0;
    std::vector<Check> checks;
    ulie::testkit::run_golden(
        set, 8, 10, 4,
        [&] {
            step = 0;
            return ulie::Status{};
        },
        [&](const ulie::models::cpu::PagedBatch& batch, std::span<float> logits) {
            EXPECT_EQ(batch.positions.front(), step == 0 ? 0 : static_cast<int32_t>(2 + step));
            std::fill(logits.begin(), logits.end(), 0.0F);
            logits[static_cast<std::size_t>(picks[step++])] = 1.0F;
            return ulie::Status{};
        },
        "test", near_ties, checks);
    return checks;
}

TEST(GoldenCheck, ExactIdsPass) {
    const auto checks = run_scripted({4, 5, 6}, false);
    ASSERT_EQ(checks.size(), 1U);
    EXPECT_EQ(checks[0].status, "pass") << checks[0].detail;
    EXPECT_EQ(checks[0].name, "golden.scripted.a");
    EXPECT_NE(checks[0].detail.find("3/3 ids"), std::string::npos) << checks[0].detail;
}

TEST(GoldenCheck, ANearTieDivergenceCountsOnlyUnderTheGpuRule) {
    const auto gpu = run_scripted({4, 7, 0}, true);  // step 1 has gap 1e-4 < 1e-3
    EXPECT_EQ(gpu[0].status, "pass") << gpu[0].detail;
    EXPECT_NE(gpu[0].detail.find("1 near-tie"), std::string::npos) << gpu[0].detail;
    const auto cpu = run_scripted({4, 7, 0}, false);
    EXPECT_EQ(cpu[0].status, "fail");
    EXPECT_NE(cpu[0].detail.find("step 1: got id 7"), std::string::npos) << cpu[0].detail;
}

TEST(GoldenCheck, ADivergenceThatIsNotANearTieFails) {
    const auto checks = run_scripted({9, 5, 6}, true);  // step 0 has gap 0.5
    EXPECT_EQ(checks[0].status, "fail");
    EXPECT_NE(checks[0].detail.find("not a near-tie"), std::string::npos) << checks[0].detail;
}

TEST(GoldenCheck, AWrongIdSaysWhoGaveTheRightOne) {
    const auto hf = run_scripted({4, 7, 0}, false);
    EXPECT_NE(hf[0].detail.find("got id 7, Hugging Face gives 5"), std::string::npos)
        << hf[0].detail;
    ulie::testkit::GoldenSet set = scripted_set();
    set.file = "scripted.gguf";
    const auto gguf = run_scripted({4, 7, 0}, false, set);
    EXPECT_NE(gguf[0].detail.find("got id 7, llama.cpp gives 5"), std::string::npos)
        << gguf[0].detail;
}

// Writes a safetensors file with topk_ids (i32) and topk_values (f32), both [steps, k].
void write_topk(const fs::path& file, const std::vector<int32_t>& ids,
                const std::vector<float>& values, std::size_t steps, std::size_t k) {
    const std::size_t id_bytes = ids.size() * sizeof(int32_t);
    const std::size_t value_bytes = values.size() * sizeof(float);
    const std::string shape = "[" + std::to_string(steps) + "," + std::to_string(k) + "]";
    std::string header = R"({"topk_ids":{"dtype":"I32","shape":)" + shape +
                         R"(,"data_offsets":[0,)" + std::to_string(id_bytes) +
                         R"(]},"topk_values":{"dtype":"F32","shape":)" + shape +
                         R"(,"data_offsets":[)" + std::to_string(id_bytes) + "," +
                         std::to_string(id_bytes + value_bytes) + "]}}";
    header.append((8 - (header.size() % 8)) % 8, ' ');
    const auto size = static_cast<uint64_t>(header.size());
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out << header;
    out.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(id_bytes));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(value_bytes));
}

TEST(GoldenCheck, ReportsTheLogitErrorAtTheGoldenTopKIds) {
    TempDir dir;
    fs::create_directories(dir.path() / "m");
    // Two steps, k = 2: step 0 wants id 4 (logit 1.0) then id 1 (0.5); step 1 wants id 5.
    write_topk(dir.path() / "m" / "p.safetensors", {4, 1, 5, 2}, {1.0F, 0.5F, 1.0F, 0.25F}, 2, 2);
    std::ofstream(dir.path() / "m" / "manifest.json") << R"({"model": "m", "repo": "org/name",
        "revision": "abc", "settings": {"near_tie_gap": 0.001},
        "prompts": [{"id": "p", "file": "p.safetensors", "input_ids": [1, 2],
                     "generated_ids": [4, 5], "top2_gaps": [0.5, 0.75]}]})";
    auto set = ulie::testkit::load_golden(dir.path() / "m");
    ASSERT_TRUE(set.ok()) << set.status().to_string();
    ASSERT_EQ(set->prompts[0].k, 2U);
    EXPECT_EQ(set->prompts[0].topk_ids, (std::vector<int32_t>{4, 1, 5, 2}));

    std::size_t step = 0;
    std::vector<Check> checks;
    ulie::testkit::run_golden(
        *set, 8, 10, 4, [&] { return ulie::Status{}; },
        [&](const ulie::models::cpu::PagedBatch& /*batch*/, std::span<float> logits) {
            std::fill(logits.begin(), logits.end(), 0.0F);
            logits[step == 0 ? 4 : 5] = 1.0F;
            logits[step == 0 ? 1 : 2] = step == 0 ? 0.5F : 0.0F;  // step 1 is off by 0.25
            ++step;
            return ulie::Status{};
        },
        "test", false, checks);
    ASSERT_EQ(checks.size(), 1U);
    EXPECT_EQ(checks[0].status, "pass") << checks[0].detail;
    ASSERT_TRUE(checks[0].max_error.has_value());
    EXPECT_FLOAT_EQ(static_cast<float>(*checks[0].max_error), 0.25F);
}

// The prompt of ReportsTheLogitErrorAtTheGoldenTopKIds (step 1 off by 0.25 at a golden top-k
// id, max |golden| 1.0) with a GPU logit limit of atol + rtol * 1.0 in tolerances.json.
std::vector<Check> run_with_gpu_limit(double rtol, double atol, bool gpu_rules) {
    TempDir dir;
    fs::create_directories(dir.path() / "m");
    std::ofstream(dir.path() / "tolerances.json")
        << R"({"gpu": {"near_tie_gap_abs": 0.001, "fp32": {"logits": {"rtol": )" << rtol
        << R"(, "atol": )" << atol << "}}}}";
    write_topk(dir.path() / "m" / "p.safetensors", {4, 1, 5, 2}, {1.0F, 0.5F, 1.0F, 0.25F}, 2, 2);
    std::ofstream(dir.path() / "m" / "manifest.json") << R"({"model": "m", "repo": "org/name",
        "revision": "abc", "settings": {"near_tie_gap": 0.001},
        "prompts": [{"id": "p", "file": "p.safetensors", "input_ids": [1, 2],
                     "generated_ids": [4, 5], "top2_gaps": [0.5, 0.75]}]})";
    auto set = ulie::testkit::load_golden(dir.path() / "m");
    EXPECT_TRUE(set.ok()) << set.status().to_string();
    if (!set.ok()) {
        return {};
    }
    EXPECT_TRUE(set->gpu_logits.has_value());
    std::size_t step = 0;
    std::vector<Check> checks;
    ulie::testkit::run_golden(
        *set, 8, 10, 4, [&] { return ulie::Status{}; },
        [&](const ulie::models::cpu::PagedBatch& /*batch*/, std::span<float> logits) {
            std::fill(logits.begin(), logits.end(), 0.0F);
            logits[step == 0 ? 4 : 5] = 1.0F;
            logits[step == 0 ? 1 : 2] = step == 0 ? 0.5F : 0.0F;
            ++step;
            return ulie::Status{};
        },
        "test", gpu_rules, checks);
    return checks;
}

TEST(GoldenCheck, GpuLogitsOverTheLimitFailOnlyUnderTheGpuRule) {
    // Limit 0.01 + 0.1 * 1.0 = 0.11 < 0.25: the GPU check fails, naming the step and ratio.
    const auto gpu = run_with_gpu_limit(0.1, 0.01, true);
    ASSERT_EQ(gpu.size(), 1U);
    EXPECT_EQ(gpu[0].status, "fail");
    EXPECT_NE(gpu[0].detail.find("at step 1"), std::string::npos) << gpu[0].detail;
    EXPECT_NE(gpu[0].detail.find("x the GPU FP32 limit"), std::string::npos) << gpu[0].detail;
    // The CPU rule stays ids-only.
    const auto cpu = run_with_gpu_limit(0.1, 0.01, false);
    ASSERT_EQ(cpu.size(), 1U);
    EXPECT_EQ(cpu[0].status, "pass") << cpu[0].detail;
    // Limit 0.01 + 0.3 * 1.0 = 0.31 >= 0.25: passes, and the ratio is in the detail.
    const auto within = run_with_gpu_limit(0.3, 0.01, true);
    ASSERT_EQ(within.size(), 1U);
    EXPECT_EQ(within[0].status, "pass") << within[0].detail;
    EXPECT_NE(within[0].detail.find("x the GPU FP32 limit"), std::string::npos) << within[0].detail;
}

TEST(GoldenCheck, AMissingOrMalformedTopKFileIsAnError) {
    TempDir dir;
    fs::create_directories(dir.path() / "m");
    std::ofstream(dir.path() / "m" / "manifest.json") << R"({"model": "m", "repo": "org/name",
        "revision": "abc", "settings": {},
        "prompts": [{"id": "p", "file": "p.safetensors", "input_ids": [1],
                     "generated_ids": [4, 5], "top2_gaps": [0.5, 0.5]}]})";
    EXPECT_EQ(ulie::testkit::load_golden(dir.path() / "m").status().code(),
              ulie::ErrorCode::kNotFound);
    write_topk(dir.path() / "m" / "p.safetensors", {4, 1}, {1.0F, 0.5F}, 1, 2);  // 1 step, not 2
    EXPECT_EQ(ulie::testkit::load_golden(dir.path() / "m").status().code(),
              ulie::ErrorCode::kParseError);
}

// The fields of a reference that llama.cpp made from a GGUF file (RFC-0009 section 8): the file
// and its hash, and neither a model name nor a near-tie gap.
TEST(GoldenCheck, ReadsTheReferenceOfAGgufFile) {
    TempDir dir;
    fs::create_directories(dir.path() / "small-q8");
    json manifest = {{"llama_cpp", "v1.2.0 (7b923e60af99239b876f33c192b736623ab573cf)"},
                     {"repo", "org/name-GGUF"},
                     {"revision", "abc"},
                     {"file", "small-Q8_0.gguf"},
                     {"sha256", std::string(64, 'a')},
                     {"command", "llama-server -m small-Q8_0.gguf"},
                     {"settings", {{"temperature", 0.0}, {"cache_type_k", "f32"}}},
                     {"prompts", json::array({{{"id", "p"},
                                               {"input_ids", {1, 2}},
                                               {"generated_ids", {3, 4}},
                                               {"second_ids", {5, 6}},
                                               {"top2_gaps", {0.5, 0.25}}}})}};
    const fs::path file = dir.path() / "small-q8" / "llama_cpp_greedy.json";
    const auto load = [&](const fs::path& golden) {
        std::ofstream(file) << manifest.dump();
        return ulie::testkit::load_golden(golden);
    };
    const auto set = load(file);  // a manifest of another name is given by its path
    ASSERT_TRUE(set.ok()) << set.status().to_string();
    EXPECT_EQ(set->model, "small-q8");
    EXPECT_EQ(set->repo, "org/name-GGUF");
    EXPECT_EQ(set->file, "small-Q8_0.gguf");
    EXPECT_EQ(set->sha256, std::string(64, 'a'));
    EXPECT_TRUE(set->is_gguf());
    ASSERT_EQ(set->prompts.size(), 1U);
    EXPECT_EQ(set->prompts[0].want, (std::vector<int32_t>{3, 4}));
    EXPECT_EQ(load(dir.path() / "small-q8").status().code(), ulie::ErrorCode::kNotFound)
        << "a folder needs a manifest.json";
    // One without the other cannot be checked.
    for (const char* key : {"file", "sha256"}) {
        const json saved = manifest;
        manifest.erase(key);
        EXPECT_EQ(load(file).status().code(), ulie::ErrorCode::kParseError) << "without " << key;
        manifest = saved;
    }
}

TEST(GoldenCheck, ReadsAManifestAndTheGpuTieGap) {
    TempDir dir;
    fs::create_directories(dir.path() / "m");
    std::ofstream(dir.path() / "tolerances.json") << R"({"gpu": {"near_tie_gap_abs": 0.002}})";
    std::ofstream(dir.path() / "m" / "manifest.json") << R"({"model": "m", "repo": "org/name",
        "revision": "abc", "settings": {"near_tie_gap": 0.001},
        "prompts": [{"id": "p", "input_ids": [1, 2], "generated_ids": [3], "top2_gaps": [0.5]}]})";
    auto set = ulie::testkit::load_golden(dir.path() / "m");
    ASSERT_TRUE(set.ok()) << set.status().to_string();
    EXPECT_EQ(set->near_tie, 0.002);
    ASSERT_EQ(set->prompts.size(), 1U);
    EXPECT_EQ(set->prompts[0].want, std::vector<int32_t>{3});
    EXPECT_FALSE(set->is_gguf());
    EXPECT_EQ(ulie::testkit::hf_snapshot(*set).filename(), "abc");
    EXPECT_EQ(ulie::testkit::hf_snapshot(*set).parent_path().parent_path().filename(),
              "models--org--name");
    EXPECT_EQ(ulie::testkit::load_golden(dir.path() / "missing").status().code(),
              ulie::ErrorCode::kNotFound);
}

// `ulie bench` notes when another program uses the GPU, because it makes the numbers slower.
TEST(BenchEnvironment, OtherLoadIsMoreThanHalfAGibibyteBesidesOurOwn) {
    constexpr uint64_t kMiB = uint64_t{1} << 20U;
    const auto other = [](uint64_t total, uint64_t free, uint64_t allocated) {
        return ulie::testkit::other_gpu_load(
            {.total = total * kMiB, .free = free * kMiB, .allocated = allocated * kMiB});
    };
    EXPECT_FALSE(other(6144, 6144, 0));
    EXPECT_FALSE(other(6144, 5632, 0));
    EXPECT_TRUE(other(6144, 5631, 0));
    EXPECT_FALSE(other(6144, 1632, 4000));  // 4,000 of the 4,512 MiB in use are ours
    EXPECT_TRUE(other(6144, 1631, 4000));
    // Memory shared with the host: a driver may report more free memory than the total.
    EXPECT_FALSE(other(6144, 6145, 0));
    EXPECT_FALSE(other(0, 6144, 100));
}

}  // namespace
