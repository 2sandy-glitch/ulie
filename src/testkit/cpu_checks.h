// SPDX-License-Identifier: Apache-2.0
// testkit/cpu_checks.h: the CPU kernel grid of `ulie selftest`.
#pragma once

#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "testkit/checks.h"

namespace ulie::testkit {

// Each kernel in `kernels` (the table the model would run) against its scalar reference over a
// small grid of sizes with odd tails, with the tolerances of tests/unit/backend_cpu/
// simd_variants_test.cpp and the doubled length-k bound for GEMM. Ops whose only CPU kernel is the
// scalar reference itself (embedding, rope, argmax) are reported as skipped with that reason.
// `full` uses larger sizes.
std::vector<Check> cpu_kernel_checks(const cpu::CpuKernels& kernels, bool full);

}  // namespace ulie::testkit
