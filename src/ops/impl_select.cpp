// SPDX-License-Identifier: Apache-2.0
// impl_select.cpp: T10's CPU-only walk, now a thin adapter over select_chain() (T19), so there is
// one fallback walk and one log format.

#include "impl_select.h"

#include <span>
#include <string>
#include <vector>

#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/check.h"
#include "ulie/dtype.h"

namespace ulie::ops {

ImplChoice select_impl(OpKind op, std::span<const ImplCandidate> chain, const SelectContext& ctx) {
    ULIE_CHECK(!chain.empty(), "select_impl: empty fallback chain");
    ULIE_CHECK(chain.back().needs == SimdLevel::kScalar,
               "select_impl: the last candidate of a chain must need only scalar code");

    std::vector<OpImpl> impls;
    impls.reserve(chain.size());
    for (const ImplCandidate& c : chain) {
        impls.push_back({.op = op,
                         .device = DeviceKind::kCpu,
                         .dtype = DType::kF32,
                         .name = c.name,
                         .needs = {.simd = c.needs}});
    }
    DeviceCaps caps;
    caps.simd = ctx.cpu;
    caps.cpu_features = std::string(ctx.cpu_features);
    const SelectOptions options{
        .forced_simd = ctx.forced, .forced_impls = {}, .logger = ctx.logger};
    // The scalar floor is always runnable, so the walk cannot fail here.
    const Selection s = select_chain(op, impls, caps, "cpu", options).value();
    return {.index = s.index, .name = s.impl, .fell_back = s.fell_back};
}

}  // namespace ulie::ops
