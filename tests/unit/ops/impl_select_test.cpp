// SPDX-License-Identifier: Apache-2.0
// impl_select_test.cpp: the fallback chain walk with fake CPUs: best variant wins, skips are
// logged with a reason, a forced level is honoured, an unsupported forced level falls back and
// logs a warning, and a chain without a scalar floor is a programmer error.

#include "ops/impl_select.h"

#include <array>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/log.h"

namespace {

using ulie::ops::ImplCandidate;
using ulie::ops::OpKind;
using ulie::ops::SimdLevel;
using ulie::ops::SimdSet;

// A logger at trace level that keeps every line as parsed JSON.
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

constexpr std::array<ImplCandidate, 3> kX86Chain = {{
    {.name = "avx512", .needs = SimdLevel::kAvx512},
    {.name = "avx2", .needs = SimdLevel::kAvx2},
    {.name = "scalar", .needs = SimdLevel::kScalar},
}};

SimdSet avx2_cpu() {
    SimdSet set;
    set.add(SimdLevel::kAvx2);
    return set;
}

TEST(ImplSelect, BestSupportedVariantWinsAndSkipsAreLogged) {
    CapturedLog log;
    ulie::ops::SelectContext ctx;
    ctx.cpu = avx2_cpu();
    ctx.cpu_features = "avx,avx2,fma";
    ctx.logger = log.logger();
    const ulie::ops::ImplChoice choice = ulie::ops::select_impl(OpKind::kRmsNorm, kX86Chain, ctx);
    EXPECT_EQ(choice.index, 1U);
    EXPECT_EQ(choice.name, "avx2");
    EXPECT_FALSE(choice.fell_back);

    const auto skipped = log.with_msg("kernel skipped");
    ASSERT_EQ(skipped.size(), 1U);
    EXPECT_EQ(skipped[0]["level"], "debug");
    EXPECT_EQ(skipped[0]["op"], "rms_norm");
    EXPECT_EQ(skipped[0]["variant"], "avx512");
    EXPECT_EQ(skipped[0]["reason"], "cpu lacks avx512");

    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "info");
    EXPECT_EQ(selected[0]["module"], "ops");
    EXPECT_EQ(selected[0]["op"], "rms_norm");
    EXPECT_EQ(selected[0]["variant"], "avx2");
    EXPECT_EQ(selected[0]["wanted"], "auto");
    EXPECT_EQ(selected[0]["cpu_features"], "avx,avx2,fma");
}

TEST(ImplSelect, ScalarOnlyCpuGetsScalar) {
    const ulie::ops::SelectContext ctx;  // SimdSet() holds scalar only; no logger
    const auto choice = ulie::ops::select_impl(OpKind::kAdd, kX86Chain, ctx);
    EXPECT_EQ(choice.name, "scalar");
    EXPECT_EQ(choice.index, 2U);
}

TEST(ImplSelect, ForcedLevelIsHonoured) {
    SimdSet cpu = avx2_cpu();
    cpu.add(SimdLevel::kAvx512);
    ulie::ops::SelectContext ctx;
    ctx.cpu = cpu;

    ctx.forced = SimdLevel::kAvx2;
    EXPECT_EQ(ulie::ops::select_impl(OpKind::kAdd, kX86Chain, ctx).name, "avx2");
    ctx.forced = SimdLevel::kScalar;
    EXPECT_EQ(ulie::ops::select_impl(OpKind::kAdd, kX86Chain, ctx).name, "scalar");
    ctx.forced = SimdLevel::kAvx512;
    EXPECT_EQ(ulie::ops::select_impl(OpKind::kAdd, kX86Chain, ctx).name, "avx512");
}

TEST(ImplSelect, ForcedLevelWithoutVariantUsesScalarTwin) {
    CapturedLog log;
    SimdSet cpu = avx2_cpu();
    cpu.add(SimdLevel::kNeon);  // a fake CPU: only the chain matters here
    ulie::ops::SelectContext ctx;
    ctx.cpu = cpu;
    ctx.forced = SimdLevel::kNeon;
    ctx.logger = log.logger();
    const auto choice = ulie::ops::select_impl(OpKind::kSoftmax, kX86Chain, ctx);
    EXPECT_EQ(choice.name, "scalar");
    EXPECT_FALSE(choice.fell_back);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["wanted"], "neon");
    EXPECT_NE(selected[0]["reason"].get<std::string>().find("no neon variant"), std::string::npos);
}

TEST(ImplSelect, UnsupportedForcedLevelFallsBackAndWarns) {
    CapturedLog log;
    ulie::ops::SelectContext ctx;
    ctx.cpu = avx2_cpu();
    ctx.forced = SimdLevel::kAvx512;
    ctx.logger = log.logger();
    const auto choice = ulie::ops::select_impl(OpKind::kSiluMul, kX86Chain, ctx);
    EXPECT_EQ(choice.name, "avx2");
    EXPECT_TRUE(choice.fell_back);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "warn");
    EXPECT_EQ(selected[0]["wanted"], "avx512");
    EXPECT_EQ(selected[0]["variant"], "avx2");
    EXPECT_NE(selected[0]["reason"].get<std::string>().find("not supported by this CPU"),
              std::string::npos);
}

TEST(ImplSelect, LibraryEntryNeedingScalarStaysFirstWhenForced) {
    constexpr std::array<ImplCandidate, 2> kGemmChain = {{
        {.name = "blas", .needs = SimdLevel::kScalar},
        {.name = "blocked", .needs = SimdLevel::kScalar},
    }};
    ulie::ops::SelectContext ctx;
    ctx.cpu = avx2_cpu();
    ctx.forced = SimdLevel::kAvx2;
    EXPECT_EQ(ulie::ops::select_impl(OpKind::kGemm, kGemmChain, ctx).name, "blas");
}

TEST(ImplSelectDeathTest, ChainWithoutScalarFloorIsAProgrammerError) {
    constexpr std::array<ImplCandidate, 1> kNoFloor = {
        {{.name = "avx2", .needs = SimdLevel::kAvx2}}};
    const ulie::ops::SelectContext ctx;
    EXPECT_DEATH(static_cast<void>(ulie::ops::select_impl(OpKind::kAdd, kNoFloor, ctx)),
                 "last candidate");
}

}  // namespace
