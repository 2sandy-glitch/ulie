// SPDX-License-Identifier: Apache-2.0
// testkit/bench_cpu.h: the CPU probes of `ulie bench` (T29), one thread for copies and kernels as
// the CPU forward runs them; the GEMM uses whatever GEMM the model uses (BLAS threads included).
#pragma once

#include <string>

#include "backends/cpu/cpu_kernels.h"

namespace ulie::testkit {

// One measurement of memcpy bandwidth in GB/s (read + write bytes; 3 copies of 256 MiB).
double cpu_copy_bandwidth();

// One measurement of FP32 GEMM throughput in TFLOP/s on a 2048^3 product with `k.gemm`.
double cpu_gemm_tflops(const cpu::CpuKernels& k);

// One measurement of an op's bandwidth in GB/s on 64 Mi FP32 elements: "add", "silu_mul" (2 reads,
// 1 write per element) or "rms_norm" (rows of 4096: 1 read, 1 write).
double cpu_kernel_bandwidth(const cpu::CpuKernels& k, const std::string& op);

}  // namespace ulie::testkit
