// SPDX-License-Identifier: Apache-2.0
// ops/q4_pick.h: which kernel multiplies a batch with INT4 weights on a GPU (T47, T48, RFC-0008). A
// pure function of the number of rows, the device's caps and a switch point, so it is tested
// without a GPU.
#pragma once

#include <cstddef>
#include <limits>
#include <string_view>

#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/status.h"

namespace ulie::ops {

// Registry names of the INT4 kernels. The first two run on every GPU.
inline constexpr std::string_view kQ4Direct = "q4_direct";  // reads the packed weights: few rows
inline constexpr std::string_view kQ4Widen = "q4_widen";    // widens them for the FP32 GEMM: many
inline constexpr std::string_view kQ4TensorCore = "q4_tensor_core";  // NVIDIA tensor cores: many
// Widens to BF16 for the 16-bit GEMM: the longest batches, once a measurement says from where.
inline constexpr std::string_view kQ4WidenBf16 = "q4_widen_bf16";

// What q4_tensor_core needs, and what makes q4_widen_bf16 worth it: tensor cores that multiply
// BF16, which NVIDIA GPUs have from compute capability 8.0. The number keeps AMD GPUs out, whose
// matrix units need a kernel of their own.
inline constexpr ImplNeeds kQ4TensorCoreNeeds{.min_cc = 80, .bf16 = true, .tensor_cores = true};

// Adds the INT4 kernels of a GPU backend to `registry`, the ones for many rows first.
void add_q4_kernels(OpsRegistry& registry, DeviceKind device);

inline constexpr std::size_t kQ4NoLimit = std::numeric_limits<std::size_t>::max();

// Where a device changes its kernel, in rows of activations. Each point is also a place where the
// last bits of a row can change.
struct Q4SwitchPoints {
    // Up to this many rows use q4_direct. 32 is the value of the INT8 kernels (RFC-0007), not a
    // measured one: `ulie bench`, scenario kernel.gemm_q4.
    std::size_t direct_rows = 32;
    // Up to this many use q4_tensor_core, more use q4_widen_bf16. Off until that scenario has run
    // on our GPUs.
    std::size_t tensor_core_rows = kQ4NoLimit;
};

// The INT4 kernels of one device.
struct Q4Choice {
    std::size_t direct_rows = 0;         // up to this many rows of activations use q4_direct
    std::string_view many;               // the kernel for more rows
    std::size_t many_rows = kQ4NoLimit;  // up to this many; above them q4_widen_bf16

    [[nodiscard]] std::string_view kernel(std::size_t rows) const noexcept {
        return rows <= direct_rows ? kQ4Direct : rows <= many_rows ? many : kQ4WidenBf16;
    }

    // Whether a step of 1 to max_rows rows can use the kernel `name`: is scratch memory needed?
    // Each range has its first row, or the last row of all, among the three.
    [[nodiscard]] bool uses(std::string_view name, std::size_t max_rows) const noexcept {
        return max_rows > 0 && (kernel(1) == name || kernel(max_rows) == name ||
                                (direct_rows < max_rows && kernel(direct_rows + 1) == name));
    }

    // Steps of more rows than this can use the kernel `name`: uses(name, n) is n > over(name).
    [[nodiscard]] std::size_t over(std::string_view name) const noexcept {
        for (const std::size_t rows : {std::size_t{0}, direct_rows, many_rows}) {
            if (rows != kQ4NoLimit && kernel(rows + 1) == name) {
                return rows;
            }
        }
        return kQ4NoLimit;
    }
};

// Walks the kGemm + kI4 chain of `registry` for the kernel of many rows (OpsRegistry::select, which
// logs it) and adds the switch points; the upper one counts only where that kernel is
// q4_tensor_core. A kernel forced with ULIE_FORCE_IMPL is used
// for every number of rows. kUnsupported when the registry has no INT4 kernel for the device.
Result<Q4Choice> choose_q4(const OpsRegistry& registry, const DeviceCaps& caps,
                           std::string_view device_id, const SelectOptions& options,
                           const Q4SwitchPoints& at = {});

}  // namespace ulie::ops
