// SPDX-License-Identifier: Apache-2.0
// ops/q4_pick.h: which kernel multiplies a batch with INT4 weights on a GPU (T47, T48, RFC-0008). A
// pure function of the number of rows, the device's caps and a switch point, so it is tested
// without a GPU.
#pragma once

#include <cstddef>
#include <string_view>

#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/status.h"

namespace ulie::ops {

// Registry names of the INT4 kernels. The first two run on every GPU.
inline constexpr std::string_view kQ4Direct = "q4_direct";  // reads the packed weights: few rows
inline constexpr std::string_view kQ4Widen = "q4_widen";    // widens them for the FP32 GEMM: many
inline constexpr std::string_view kQ4TensorCore = "q4_tensor_core";  // NVIDIA tensor cores: many

// What q4_tensor_core needs: tensor cores that multiply BF16, which NVIDIA GPUs have from compute
// capability 8.0. The number keeps AMD GPUs out, whose matrix units need a kernel of their own.
inline constexpr ImplNeeds kQ4TensorCoreNeeds{.min_cc = 80, .bf16 = true, .tensor_cores = true};

// Adds the INT4 kernels of a GPU backend to `registry`, the ones for many rows first.
void add_q4_kernels(OpsRegistry& registry, DeviceKind device);

// The INT4 kernels of one device.
struct Q4Choice {
    std::size_t direct_rows = 0;  // up to this many rows of activations use q4_direct
    std::string_view many;        // the kernel for more rows

    [[nodiscard]] std::string_view kernel(std::size_t rows) const noexcept {
        return rows <= direct_rows ? kQ4Direct : many;
    }
};

// Walks the kGemm + kI4 chain of `registry` for the kernel of many rows (OpsRegistry::select, which
// logs it) and adds the switch point of the device. A kernel forced with ULIE_FORCE_IMPL is used
// for every number of rows. kUnsupported when the registry has no INT4 kernel for the device.
Result<Q4Choice> choose_q4(const OpsRegistry& registry, const DeviceCaps& caps,
                           std::string_view device_id, const SelectOptions& options);

}  // namespace ulie::ops
