// SPDX-License-Identifier: Apache-2.0
// weights_q4_tensor_core.cu: large batches times the packed INT4 weights of GPTQ and AWQ
// checkpoints on NVIDIA tensor cores (T48, RFC-0008). A stub: the kernel comes with the next
// commit.

#include <cstdint>
#include <span>

#include "gpu_ops.h"
#include "ops/device.h"
#include "ulie/status.h"

namespace ulie::gpu {

Status gemm_q4_tensor_core(ops::Device& device, const GemmQ4Args& /*g*/,
                           std::span<uint16_t> /*tiles*/, ops::Stream& /*stream*/) {
    return Status::unsupported(device.id() + ": gemm_q4_tensor_core is not written yet");
}

}  // namespace ulie::gpu
