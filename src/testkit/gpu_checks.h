// SPDX-License-Identifier: Apache-2.0
// testkit/gpu_checks.h: the GPU kernel grid of `ulie selftest` (CUDA and HIP builds only). Calls
// the vendor-neutral GPU ops (gpu_ops.h); no vendor header here (D31).
#pragma once

#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "ops/device.h"
#include "testkit/checks.h"
#include "testkit/golden_check.h"

namespace ulie::testkit {

// Each GPU op against its CPU scalar reference, with the bounds of tests/unit/backend_gpu:
// embedding, add and rope exact; rms_norm (n + 8) ulp |want|; silu_mul 4 ulp |want|; both GEMMs
// (the vendor BLAS when it loaded, and the generic kernel) and the INT4 kernels the doubled
// length-k bound; q4_tensor_core and q4_widen_bf16 are skipped on a device without BF16 tensor
// cores. Attention is checked end to end by the golden checks. `full` uses larger sizes.
std::vector<Check> gpu_kernel_checks(ops::Device& device, bool full);

// The golden prompts on `device` with the FP32 GPU model built from `host` (the GPU rule: exact
// except at near-ties). A model that does not fit gives one failed check with the reason.
void gpu_golden_checks(const GoldenSet& set, const models::cpu::LlamaCpuModel& host,
                       ops::Device& device, std::size_t max_prompts, std::vector<Check>& checks);

}  // namespace ulie::testkit
