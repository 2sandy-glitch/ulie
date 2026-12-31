// SPDX-License-Identifier: Apache-2.0
// q4_pick_test.cpp: which INT4 kernel a GPU uses for how many rows (RFC-0008), as a table of fake
// devices and row counts, with the registry entries that the GPU backends add; and the log line of
// a device that cannot run the tensor-core kernel (T48).

#include "ops/q4_pick.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "test_devices.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ops::DeviceCaps;
using ulie::ops::DeviceKind;
using ulie::ops::ForcedImpl;
using ulie::ops::kQ4Direct;
using ulie::ops::kQ4NoLimit;
using ulie::ops::kQ4TensorCore;
using ulie::ops::kQ4Widen;
using ulie::ops::kQ4WidenBf16;
using ulie::ops::OpKind;
using ulie::ops::OpsRegistry;
using ulie::ops::Q4Choice;

// The INT4 entries of both GPU backends, as register_gpu_ops adds them.
OpsRegistry registry() {
    OpsRegistry reg;
    ulie::ops::add_q4_kernels(reg, DeviceKind::kCuda);
    ulie::ops::add_q4_kernels(reg, DeviceKind::kHip);
    return reg;
}

TEST(Q4Pick, KernelsPerDeviceAndRowCount) {
    struct Row {
        DeviceCaps caps;
        std::string_view many;
    };

    // Every CUDA target of ULIE and one AMD GPU of each warp size. Turing has tensor cores, but
    // not for BF16; the matrix units of AMD GPUs need a kernel of their own.
    const std::vector<Row> table = {
        {ulie_test::fake_cuda_caps(7, 5), ulie::ops::kQ4Widen},
        {ulie_test::fake_cuda_caps(8, 0), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_cuda_caps(8, 6), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_cuda_caps(8, 9), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_cuda_caps(9, 0), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_cuda_caps(10, 0), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_cuda_caps(12, 0), ulie::ops::kQ4TensorCore},
        {ulie_test::fake_hip_caps("gfx1100", 32), ulie::ops::kQ4Widen},
        {ulie_test::fake_hip_caps("gfx90a", 64), ulie::ops::kQ4Widen},
    };
    for (const Row& row : table) {
        SCOPED_TRACE(row.caps.arch);
        const auto pick = ulie::ops::choose_q4(registry(), row.caps, "gpu:0", {});
        ASSERT_TRUE(pick.ok()) << pick.status().to_string();
        ASSERT_GE(pick->direct_rows, 8U);  // q4_direct reads the weights once per 8 rows
        for (const std::size_t rows : {std::size_t{1}, std::size_t{8}, pick->direct_rows}) {
            EXPECT_EQ(pick->kernel(rows), ulie::ops::kQ4Direct) << rows << " rows";
        }
        for (const std::size_t rows : {pick->direct_rows + 1, std::size_t{512}}) {
            EXPECT_EQ(pick->kernel(rows), row.many) << rows << " rows";
        }
    }
}

// Three ranges on a GPU with BF16 tensor cores. The upper one is off until a measurement sets it.
TEST(Q4Pick, AnUpperSwitchPointGivesTheLongestBatchesToWidening) {
    const DeviceCaps ampere = ulie_test::fake_cuda_caps(8, 6);
    const auto plain = ulie::ops::choose_q4(registry(), ampere, "cuda:0", {});
    ASSERT_TRUE(plain.ok()) << plain.status().to_string();
    EXPECT_EQ(plain->kernel(std::size_t{1} << 20), ulie::ops::kQ4TensorCore);
    EXPECT_FALSE(plain->uses(ulie::ops::kQ4WidenBf16, std::size_t{1} << 20));

    const ulie::ops::Q4SwitchPoints at{.direct_rows = 32, .tensor_core_rows = 256};
    const auto pick = ulie::ops::choose_q4(registry(), ampere, "cuda:0", {}, at);
    ASSERT_TRUE(pick.ok()) << pick.status().to_string();
    EXPECT_EQ(pick->kernel(32), ulie::ops::kQ4Direct);
    EXPECT_EQ(pick->kernel(33), ulie::ops::kQ4TensorCore);
    EXPECT_EQ(pick->kernel(256), ulie::ops::kQ4TensorCore);
    EXPECT_EQ(pick->kernel(257), ulie::ops::kQ4WidenBf16);
    // What a model with steps of up to that many rows needs scratch memory for.
    EXPECT_FALSE(pick->uses(ulie::ops::kQ4TensorCore, 32));
    EXPECT_TRUE(pick->uses(ulie::ops::kQ4TensorCore, 33));
    EXPECT_FALSE(pick->uses(ulie::ops::kQ4WidenBf16, 256));
    EXPECT_TRUE(pick->uses(ulie::ops::kQ4WidenBf16, 257));
    EXPECT_TRUE(pick->uses(ulie::ops::kQ4TensorCore, 512));
    EXPECT_TRUE(pick->uses(ulie::ops::kQ4Direct, 512));

    // No middle range: the point is ignored where there is no tensor-core kernel, and a forced
    // kernel keeps every row count.
    const auto turing =
        ulie::ops::choose_q4(registry(), ulie_test::fake_cuda_caps(7, 5), "cuda:0", {}, at);
    ASSERT_TRUE(turing.ok()) << turing.status().to_string();
    EXPECT_EQ(turing->kernel(512), ulie::ops::kQ4Widen);
    const std::vector<ForcedImpl> forced = {
        {.op = OpKind::kGemm, .impl = std::string(ulie::ops::kQ4TensorCore)}};
    const auto one =
        ulie::ops::choose_q4(registry(), ampere, "cuda:0", {.forced_impls = forced}, at);
    ASSERT_TRUE(one.ok()) << one.status().to_string();
    EXPECT_EQ(one->kernel(512), ulie::ops::kQ4TensorCore);
}

// The memory plan asks from where on a kernel can run; uses() is the same question for one step.
TEST(Q4Pick, OverIsTheLimitOfUses) {
    const std::vector<Q4Choice> choices = {
        {.direct_rows = 32, .many = kQ4Widen},
        {.direct_rows = 32, .many = kQ4TensorCore},
        {.direct_rows = 32, .many = kQ4TensorCore, .many_rows = 256},
        {.direct_rows = 32, .many = kQ4TensorCore, .many_rows = 16},  // never reaches `many`
        {.direct_rows = 0, .many = kQ4Direct},                        // the rest: forced kernels
        {.direct_rows = 0, .many = kQ4Widen},
        {.direct_rows = 0, .many = kQ4TensorCore},
        {.direct_rows = 0, .many = kQ4WidenBf16},
    };
    for (const Q4Choice& c : choices) {
        for (const std::string_view name : {kQ4Direct, kQ4Widen, kQ4TensorCore, kQ4WidenBf16}) {
            for (const std::size_t rows : {1U, 16U, 17U, 32U, 33U, 256U, 257U, 4096U}) {
                EXPECT_EQ(rows > c.over(name), c.uses(name, rows))
                    << name << " in " << rows << " rows, direct up to " << c.direct_rows << ", "
                    << c.many << " up to " << c.many_rows;
            }
        }
    }
    EXPECT_EQ(choices[1].over(kQ4TensorCore), 32U);
    EXPECT_EQ(choices[1].over(kQ4Widen), kQ4NoLimit);
    EXPECT_EQ(choices[2].over(kQ4WidenBf16), 256U);
}

// The fallback is never silent: one line names the kernel that is used and why the better one is
// not.
TEST(Q4Pick, FallbackIsLoggedWithItsReason) {
    struct Row {
        DeviceCaps caps;
        std::string_view reason;
    };

    const std::vector<Row> table = {
        {ulie_test::fake_cuda_caps(7, 5), "needs compute capability 8.0, device has 7.5"},
        {ulie_test::fake_hip_caps("gfx1100", 32), "needs compute capability 8.0, device has none"},
        {ulie_test::fake_hip_caps("gfx942", 64), "needs compute capability 8.0, device has none"},
    };
    for (const Row& row : table) {
        SCOPED_TRACE(row.caps.arch);
        ulie_test::CapturedLog log;
        const auto pick =
            ulie::ops::choose_q4(registry(), row.caps, "gpu:0", {.logger = log.logger()});
        ASSERT_TRUE(pick.ok()) << pick.status().to_string();
        EXPECT_EQ(pick->many, ulie::ops::kQ4Widen);
        const auto selected = log.with_msg("kernel selected");
        ASSERT_EQ(selected.size(), 1U);
        EXPECT_EQ(selected[0]["level"], "info");
        EXPECT_EQ(selected[0]["op"], "gemm");
        EXPECT_EQ(selected[0]["dtype"], "i4");
        EXPECT_EQ(selected[0]["device"], "gpu:0");
        EXPECT_EQ(selected[0]["arch"], row.caps.arch);
        EXPECT_EQ(selected[0]["variant"], std::string(ulie::ops::kQ4Widen));
        EXPECT_EQ(selected[0]["skipped"],
                  std::string(ulie::ops::kQ4TensorCore) + ": " + std::string(row.reason));
    }
}

TEST(Q4Pick, ForcedKernelTakesEveryRowCount) {
    for (const std::string_view name : {ulie::ops::kQ4Direct, ulie::ops::kQ4Widen,
                                        ulie::ops::kQ4TensorCore, ulie::ops::kQ4WidenBf16}) {
        SCOPED_TRACE(name);
        const std::vector<ForcedImpl> forced = {{.op = OpKind::kGemm, .impl = std::string(name)}};
        const auto pick = ulie::ops::choose_q4(registry(), ulie_test::fake_cuda_caps(8, 6),
                                               "cuda:0", {.forced_impls = forced});
        ASSERT_TRUE(pick.ok()) << pick.status().to_string();
        for (const std::size_t rows : {1U, 32U, 33U, 512U}) {
            EXPECT_EQ(pick->kernel(rows), name) << rows << " rows";
        }
    }
}

// "gemm:generic" turns the vendor BLAS off; it says nothing about INT4 weights. A kernel that the
// device cannot run is not used either.
TEST(Q4Pick, ForcedKernelThatDoesNotApplyChangesNothing) {
    const DeviceCaps caps = ulie_test::fake_cuda_caps(7, 5);
    const auto plain = ulie::ops::choose_q4(registry(), caps, "cuda:0", {});
    ASSERT_TRUE(plain.ok()) << plain.status().to_string();
    for (const std::string_view name : {std::string_view("generic"), ulie::ops::kQ4TensorCore}) {
        SCOPED_TRACE(name);
        ulie_test::CapturedLog log;
        const std::vector<ForcedImpl> forced = {{.op = OpKind::kGemm, .impl = std::string(name)}};
        const auto pick = ulie::ops::choose_q4(registry(), caps, "cuda:0",
                                               {.forced_impls = forced, .logger = log.logger()});
        ASSERT_TRUE(pick.ok()) << pick.status().to_string();
        EXPECT_EQ(pick->direct_rows, plain->direct_rows);
        EXPECT_EQ(pick->many, plain->many);
        ASSERT_EQ(log.with_msg("kernel selected").size(), 1U);
        EXPECT_EQ(log.with_msg("kernel selected")[0]["level"], "warn");
    }
}

TEST(Q4Pick, NoKernelForTheDeviceIsUnsupported) {
    const auto pick =
        ulie::ops::choose_q4(OpsRegistry(), ulie_test::fake_cuda_caps(8, 6), "cuda:0", {});
    EXPECT_EQ(pick.status().code(), ulie::ErrorCode::kUnsupported);
}

}  // namespace
