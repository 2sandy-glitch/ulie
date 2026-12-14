// SPDX-License-Identifier: Apache-2.0
// dispatch_test.cpp: CPU feature detection, the per-op dispatch table, ULIE_CPU_SIMD forcing and
// its fallback, and the log lines that record every choice.

#include <cstddef>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/env.h"
#include "ulie/log.h"

namespace {

using ulie::cpu::CpuFeatures;
using ulie::ops::OpKind;
using ulie::ops::SimdLevel;

class CapturedLog {
public:
    CapturedLog() {
        ulie::LogOptions options;
        options.level = ulie::LogLevel::kTrace;
        options.sink = [this](std::string_view line) {
            const std::scoped_lock lock(mutex_);
            lines_.push_back(nlohmann::json::parse(line));
        };
        logger_.configure(options);
    }

    ulie::Logger* logger() { return &logger_; }

    std::vector<nlohmann::json> with_msg(std::string_view msg) const {
        const std::scoped_lock lock(mutex_);
        std::vector<nlohmann::json> out;
        for (const nlohmann::json& j : lines_) {
            // A json vs std::string_view comparison is ambiguous on MSVC (C2666); compare strings.
            if (j.at("msg").get<std::string>() == msg) {
                out.push_back(j);
            }
        }
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::vector<nlohmann::json> lines_;
    ulie::Logger logger_;
};

std::string_view gemm_floor() {
    return ulie::cpu::blas_gemm() != nullptr ? "blas" : "blocked";
}

// RMSNorm through `table` equals the reference within the variant tolerance: proves the chosen
// function really runs on this CPU.
void expect_rms_norm_runs(const ulie::cpu::CpuKernels& table) {
    const auto x = ulie_test::random_vector(size_t{2} * 77, 41);
    const auto w = ulie_test::random_vector(77, 42);
    std::vector<float> want(x.size());
    std::vector<float> got(x.size());
    ulie::cpu::rms_norm_ref(x.data(), w.data(), want.data(), 2, 77, 1e-6F);
    table.rms_norm(x.data(), w.data(), got.data(), 2, 77, 1e-6F);
    EXPECT_TRUE(ulie_test::all_near(got, want, 1e-5, 1e-6));
}

TEST(CpuFeatures, DetectionIsConsistent) {
    const CpuFeatures f = ulie::cpu::detect_cpu_features();
    const ulie::ops::SimdSet set = f.simd_set();
    // Printed so the laptop and CI logs record what was found.
    std::cout << "arch=" << f.arch << " cpu_features=" << f.to_string()
              << " simd_levels=" << set.to_string()
              << " compiled_levels=" << ulie::cpu::compiled_simd_levels().to_string()
              << " blas=" << ulie::cpu::blas_name() << '\n';
    RecordProperty("cpu_features", f.to_string());
    EXPECT_TRUE(set.has(SimdLevel::kScalar));
    if (f.avx2 || f.fma) {
        EXPECT_TRUE(f.avx);  // both need the OS to save AVX state
    }
    if (set.has(SimdLevel::kAvx512)) {
        EXPECT_TRUE(set.has(SimdLevel::kAvx2));
    }
#if defined(__x86_64__) || defined(_M_X64)
    EXPECT_EQ(f.arch, "x86-64");
    EXPECT_FALSE(f.neon);
#elif defined(__aarch64__) || defined(_M_ARM64)
    EXPECT_EQ(f.arch, "arm64");
    EXPECT_TRUE(set.has(SimdLevel::kNeon));
#endif
}

TEST(CpuFeatures, SimdSetNeedsAllParts) {
    CpuFeatures f;
    f.avx = true;
    f.avx2 = true;  // no FMA: not the avx2 level
    EXPECT_FALSE(f.simd_set().has(SimdLevel::kAvx2));
    f.fma = true;
    EXPECT_TRUE(f.simd_set().has(SimdLevel::kAvx2));
    f.avx512f = true;
    EXPECT_TRUE(f.simd_set().has(SimdLevel::kAvx512));
    EXPECT_EQ(f.to_string(), "avx,avx2,fma,avx512f");
    EXPECT_EQ(CpuFeatures{}.to_string(), "none");
}

TEST(Dispatch, PlainCpuGetsScalarEverywhereAndLogsEachOp) {
    CapturedLog log;
    const ulie::cpu::CpuKernels table =
        ulie::cpu::select_cpu_kernels(CpuFeatures{}, "", log.logger());
    for (const OpKind op : ulie::ops::kAllOpKinds) {
        EXPECT_EQ(table.variant(op), op == OpKind::kGemm ? gemm_floor() : "scalar")
            << ulie::ops::op_kind_name(op);
    }
    EXPECT_EQ(table.rms_norm, &ulie::cpu::rms_norm_ref);

    const auto features = log.with_msg("cpu features");
    ASSERT_EQ(features.size(), 1U);
    EXPECT_EQ(features[0]["module"], "backend_cpu");
    EXPECT_EQ(features[0]["cpu_features"], "none");
    EXPECT_EQ(features[0]["simd_levels"], "scalar");

    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), ulie::ops::kAllOpKinds.size());
    for (const nlohmann::json& line : selected) {
        EXPECT_EQ(line["level"], "info");
        EXPECT_EQ(line["wanted"], "auto");
        EXPECT_TRUE(line.contains("cpu_features"));
    }
}

TEST(Dispatch, FakeAvx2CpuGetsAvx2Variants) {
    if (!ulie::cpu::compiled_simd_levels().has(SimdLevel::kAvx2)) {
        GTEST_SKIP() << "this build has no x86 SIMD kernels";
    }
    CpuFeatures f;
    f.arch = "x86-64";
    f.avx = f.avx2 = f.fma = true;
    const ulie::cpu::CpuKernels table = ulie::cpu::select_cpu_kernels(f, "", nullptr);
    for (const OpKind op : {OpKind::kRmsNorm, OpKind::kSiluMul, OpKind::kAdd, OpKind::kSoftmax,
                            OpKind::kDot, OpKind::kAxpy}) {
        EXPECT_EQ(table.variant(op), "avx2") << ulie::ops::op_kind_name(op);
    }
    for (const OpKind op : {OpKind::kEmbedding, OpKind::kRope, OpKind::kArgmax}) {
        EXPECT_EQ(table.variant(op), "scalar") << ulie::ops::op_kind_name(op);
    }
    EXPECT_EQ(table.variant(OpKind::kGemm), gemm_floor());
}

TEST(Dispatch, EnvRequestIsRead) {
    EXPECT_EQ(ulie::cpu::simd_request_from_env({}), "");
    const ulie::EnvVars env = {{"PATH", "/bin"}, {"ULIE_CPU_SIMD", "scalar"}};
    EXPECT_EQ(ulie::cpu::simd_request_from_env(env), "scalar");
}

// ULIE_CPU_SIMD forces each level through the environment. A level this CPU and build can run is
// used for every op that has it; any other level falls back, logs a warning and still runs.
class ForcedByEnv : public ::testing::TestWithParam<SimdLevel> {};

TEST_P(ForcedByEnv, ForcedLevelRunsOrFallsBack) {
    const SimdLevel level = GetParam();
    const ulie::EnvVars env = {{"ULIE_CPU_SIMD", std::string(ulie::ops::simd_level_name(level))}};
    CapturedLog log;
    const CpuFeatures features = ulie::cpu::detect_cpu_features();
    const ulie::cpu::CpuKernels table = ulie::cpu::select_cpu_kernels(
        features, ulie::cpu::simd_request_from_env(env), log.logger());
    expect_rms_norm_runs(table);

    std::string why;
    const bool runs = ulie_test::level_runs_here(level, &why);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), ulie::ops::kAllOpKinds.size());
    for (const nlohmann::json& line : selected) {
        // std::string vs std::string_view: json vs string_view is ambiguous on MSVC (C2666).
        EXPECT_EQ(line["wanted"].get<std::string>(), ulie::ops::simd_level_name(level));
    }
    if (runs) {
        EXPECT_EQ(table.variant(OpKind::kRmsNorm), ulie::ops::simd_level_name(level));
        EXPECT_EQ(table.variant(OpKind::kSoftmax), ulie::ops::simd_level_name(level));
        for (const nlohmann::json& line : selected) {
            EXPECT_EQ(line["level"], "info");
        }
    } else if (!features.simd_set().has(level)) {
        // The CPU lacks it: every op falls back to the best variant and warns.
        const ulie::cpu::CpuKernels best = ulie::cpu::select_cpu_kernels(features, "", nullptr);
        EXPECT_EQ(table.variants, best.variants);
        for (const nlohmann::json& line : selected) {
            EXPECT_EQ(line["level"], "warn");
        }
        GTEST_SKIP() << why << " (fallback checked)";
    } else {
        // The CPU has it but this build has no kernels for it (MSVC): scalar twins run.
        EXPECT_EQ(table.variant(OpKind::kRmsNorm), "scalar");
        GTEST_SKIP() << why << " (scalar twin checked)";
    }
}

INSTANTIATE_TEST_SUITE_P(Levels, ForcedByEnv, ::testing::ValuesIn(ulie_test::kAllLevels),
                         ulie_test::level_param_name);

TEST(Dispatch, UnknownRequestWarnsAndPicksBest) {
    CapturedLog log;
    const CpuFeatures features = ulie::cpu::detect_cpu_features();
    const ulie::cpu::CpuKernels table =
        ulie::cpu::select_cpu_kernels(features, "sse9", log.logger());
    const auto warnings =
        log.with_msg("unknown ULIE_CPU_SIMD value; choosing the best variant per op");
    ASSERT_EQ(warnings.size(), 1U);
    EXPECT_EQ(warnings[0]["level"], "warn");
    EXPECT_EQ(warnings[0]["value"], "sse9");
    const ulie::cpu::CpuKernels best = ulie::cpu::select_cpu_kernels(features, "auto", nullptr);
    EXPECT_EQ(table.variants, best.variants);
    expect_rms_norm_runs(table);
}

TEST(Dispatch, ProcessTableIsFilled) {
    const ulie::cpu::CpuKernels& table = ulie::cpu::cpu_kernels();
    EXPECT_EQ(&table, &ulie::cpu::cpu_kernels());  // built once
    EXPECT_NE(table.embedding, nullptr);
    EXPECT_NE(table.rms_norm, nullptr);
    EXPECT_NE(table.rope, nullptr);
    EXPECT_NE(table.silu_mul, nullptr);
    EXPECT_NE(table.add, nullptr);
    EXPECT_NE(table.softmax, nullptr);
    EXPECT_NE(table.gemm, nullptr);
    EXPECT_NE(table.dot, nullptr);
    EXPECT_NE(table.axpy, nullptr);
    EXPECT_NE(table.argmax, nullptr);
    for (const OpKind op : ulie::ops::kAllOpKinds) {
        EXPECT_FALSE(table.variant(op).empty()) << ulie::ops::op_kind_name(op);
        std::cout << ulie::ops::op_kind_name(op) << "=" << table.variant(op) << ' ';
    }
    std::cout << '\n';
    expect_rms_norm_runs(table);
}

}  // namespace
