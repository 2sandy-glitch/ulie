// SPDX-License-Identifier: Apache-2.0
// impl_select.cpp: the fallback chain walk and its log lines.

#include "impl_select.h"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "ulie/check.h"
#include "ulie/log.h"

namespace ulie::ops {

namespace {

constexpr std::string_view kModule = "ops";

void log_skip(const SelectContext& ctx, OpKind op, const ImplCandidate& candidate,
              const std::string& reason) {
    if (ctx.logger == nullptr) {
        return;
    }
    ctx.logger->debug(kModule, "kernel skipped",
                      {{"op", std::string(op_kind_name(op))},
                       {"variant", std::string(candidate.name)},
                       {"reason", reason}});
}

}  // namespace

ImplChoice select_impl(OpKind op, std::span<const ImplCandidate> chain, const SelectContext& ctx) {
    ULIE_CHECK(!chain.empty(), "select_impl: empty fallback chain");
    ULIE_CHECK(chain.back().needs == SimdLevel::kScalar,
               "select_impl: the last candidate of a chain must need only scalar code");

    const bool forced_ok = ctx.forced.has_value() && ctx.cpu.has(*ctx.forced);
    ImplChoice choice;
    choice.fell_back = ctx.forced.has_value() && !forced_ok;
    std::string reason = "best variant this CPU supports";

    for (size_t i = 0; i < chain.size(); ++i) {
        const ImplCandidate& candidate = chain[i];
        if (!ctx.cpu.has(candidate.needs)) {
            log_skip(ctx, op, candidate,
                     "cpu lacks " + std::string(simd_level_name(candidate.needs)));
            continue;
        }
        if (forced_ok && candidate.needs != SimdLevel::kScalar && candidate.needs != *ctx.forced) {
            log_skip(ctx, op, candidate, "forced to " + std::string(simd_level_name(*ctx.forced)));
            continue;
        }
        choice.index = i;
        choice.name = candidate.name;
        if (forced_ok) {
            reason = candidate.needs == *ctx.forced
                         ? "forced by ULIE_CPU_SIMD"
                         : "forced by ULIE_CPU_SIMD; op has no " +
                               std::string(simd_level_name(*ctx.forced)) + " variant";
        } else if (choice.fell_back) {
            reason = "requested " + std::string(simd_level_name(*ctx.forced)) +
                     " is not supported by this CPU; fell back to the best supported variant";
        }
        break;
    }

    if (ctx.logger != nullptr) {
        const std::string wanted =
            ctx.forced.has_value() ? std::string(simd_level_name(*ctx.forced)) : "auto";
        ctx.logger->log(choice.fell_back ? LogLevel::kWarn : LogLevel::kInfo, kModule,
                        "kernel selected",
                        {{"op", std::string(op_kind_name(op))},
                         {"variant", std::string(choice.name)},
                         {"wanted", wanted},
                         {"reason", reason},
                         {"cpu_features", std::string(ctx.cpu_features)}});
    }
    return choice;
}

}  // namespace ulie::ops
