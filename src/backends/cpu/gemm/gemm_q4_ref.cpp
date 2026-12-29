// SPDX-License-Identifier: Apache-2.0
// gemm_q4_ref.cpp: scalar references of the INT4 kernels. Not written yet.

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ops/gemm_q4_args.h"

namespace ulie::cpu {

void dequant_q4_ref(const ops::Q4Weights& /*w*/, size_t /*first_row*/, size_t /*rows*/,
                    float* /*out*/) {
}

void gemm_q4_ref(const ops::GemmQ4Args& /*g*/) {
}

}  // namespace ulie::cpu
