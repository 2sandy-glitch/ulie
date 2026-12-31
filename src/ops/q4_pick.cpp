// SPDX-License-Identifier: Apache-2.0
// q4_pick.cpp: the choice between the INT4 kernels of a GPU.

#include "q4_pick.h"

#include <cstddef>
#include <string_view>

#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::ops {

namespace {

// Rows up to which q4_direct is used. The value of the INT8 kernels (RFC-0007) until an
// architecture has a measured one: `ulie bench`, scenario kernel.gemm_q4.
constexpr std::size_t kDirectRows = 32;

}  // namespace

void add_q4_kernels(OpsRegistry& registry, DeviceKind device) {
    const auto add = [&](std::string_view name, int rank, const ImplNeeds& needs) {
        registry.add({.op = OpKind::kGemm,
                      .device = device,
                      .dtype = DType::kI4,
                      .name = name,
                      .rank = rank,
                      .needs = needs});
    };
    add(kQ4TensorCore, kRankTuned, kQ4TensorCoreNeeds);
    add(kQ4Widen, kRankGeneric, {});
    add(kQ4Direct, kRankGeneric, {});
}

Result<Q4Choice> choose_q4(const OpsRegistry& registry, const DeviceCaps& caps,
                           std::string_view device_id, const SelectOptions& options,
                           const Q4SwitchPoints& /*at*/) {
    ULIE_ASSIGN_OR_RETURN(const Selection s,
                          registry.select(OpKind::kGemm, DType::kI4, caps, device_id, options));
    const bool forced = s.wanted == s.impl;
    return Q4Choice{.direct_rows = forced ? 0 : kDirectRows, .many = s.impl};
}

}  // namespace ulie::ops
