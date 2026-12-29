// SPDX-License-Identifier: Apache-2.0
// weights_q4.cu: linear layers with the packed INT4 weights of GPTQ and AWQ checkpoints (T47,
// RFC-0008).

#include <cstddef>

#include "gpu_ops.h"
#include "ops/device.h"
#include "ulie/status.h"

namespace ulie::gpu {

Status gemm_q4_direct(ops::Device& /*device*/, const GemmQ4Args& /*g*/, ops::Stream& /*stream*/) {
    return Status::unsupported("gemm_q4_direct: not written yet");
}

Status gemm_q4_widen(ops::Device& /*device*/, const GemmQ4Args& /*g*/, const Q4WidenWork& /*work*/,
                     ops::Stream& /*stream*/) {
    return Status::unsupported("gemm_q4_widen: not written yet");
}

Status dequant_q4(ops::Device& /*device*/, const Q4Weights& /*w*/, size_t /*first_row*/,
                  size_t /*rows*/, float* /*out*/, ops::Stream& /*stream*/) {
    return Status::unsupported("dequant_q4: not written yet");
}

}  // namespace ulie::gpu
