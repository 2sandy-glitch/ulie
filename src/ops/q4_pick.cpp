// SPDX-License-Identifier: Apache-2.0
// q4_pick.cpp: the choice between the INT4 kernels of a GPU.

#include "q4_pick.h"

#include <string_view>

#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/status.h"

namespace ulie::ops {

Result<Q4Choice> choose_q4(const OpsRegistry& /*registry*/, const DeviceCaps& /*caps*/,
                           std::string_view /*device_id*/, const SelectOptions& /*options*/) {
    return Status::internal("choose_q4: not written yet");
}

}  // namespace ulie::ops
