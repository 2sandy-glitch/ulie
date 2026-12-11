// SPDX-License-Identifier: Apache-2.0
// testkit/bench_cpu.cpp: CPU probes for `ulie bench`.

#include "testkit/bench_cpu.h"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <functional>
#include <vector>

#include "ops/gemm_args.h"

namespace ulie::testkit {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

}  // namespace

double cpu_copy_bandwidth() {
    constexpr std::size_t kBytes = std::size_t{256} << 20;
    std::vector<char> src(kBytes, 1);
    std::vector<char> dst(kBytes, 0);
    std::memcpy(dst.data(), src.data(), kBytes);  // warm-up: pages touched
    const auto start = Clock::now();
    constexpr int kRuns = 3;
    for (int i = 0; i < kRuns; ++i) {
        std::memcpy(dst.data(), src.data(), kBytes);
    }
    const double seconds = seconds_since(start) / kRuns;
    return 2.0 * static_cast<double>(kBytes) / seconds / 1e9;
}

double cpu_gemm_tflops(const cpu::CpuKernels& k) {
    constexpr std::size_t kN = 2048;
    std::vector<float> a(kN * kN, 0.5F);
    std::vector<float> b(kN * kN, 0.5F);
    std::vector<float> c(kN * kN, 0.0F);
    const ops::GemmArgs g{.m = kN,
                          .n = kN,
                          .k = kN,
                          .alpha = 1.0F,
                          .a = a.data(),
                          .lda = kN,
                          .b = b.data(),
                          .ldb = kN,
                          .beta = 0.0F,
                          .c = c.data(),
                          .ldc = kN};
    k.gemm(g);  // warm-up (BLAS threads start)
    const auto start = Clock::now();
    constexpr int kRuns = 3;
    for (int i = 0; i < kRuns; ++i) {
        k.gemm(g);
    }
    const double seconds = seconds_since(start) / kRuns;
    return 2.0 * static_cast<double>(kN) * kN * kN / seconds / 1e12;
}

double cpu_kernel_bandwidth(const cpu::CpuKernels& k, const std::string& op) {
    constexpr std::size_t kCount = std::size_t{64} << 20;
    constexpr std::size_t kRow = 4096;
    std::vector<float> a(kCount, 0.5F);
    std::vector<float> b(kCount, 0.5F);
    std::vector<float> c(kCount, 0.0F);
    const std::function<void()> run =
        op == "add" ? std::function<void()>([&] { k.add(a.data(), b.data(), c.data(), kCount); })
        : op == "silu_mul"
            ? std::function<void()>([&] { k.silu_mul(a.data(), b.data(), c.data(), kCount); })
            : std::function<void()>(
                  [&] { k.rms_norm(a.data(), b.data(), c.data(), kCount / kRow, kRow, 1e-6F); });
    const double bytes = (op == "rms_norm" ? 2.0 : 3.0) * kCount * sizeof(float);
    run();
    const auto start = Clock::now();
    constexpr int kRuns = 3;
    for (int i = 0; i < kRuns; ++i) {
        run();
    }
    return bytes / (seconds_since(start) / kRuns) / 1e9;
}

}  // namespace ulie::testkit
