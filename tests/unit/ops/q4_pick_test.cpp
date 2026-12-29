// SPDX-License-Identifier: Apache-2.0
// q4_pick_test.cpp: which INT4 kernel a GPU uses for how many rows (RFC-0008), as a table of fake
// devices and row counts, with the tensor-core kernel of T48 as a fake entry.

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
using ulie::ops::OpKind;
using ulie::ops::OpsRegistry;
using ulie::ops::Q4Choice;

constexpr std::string_view kTensorCore = "q4_tensor_core";

// The INT4 entries of the GPU backend, as register_gpu_ops adds them.
OpsRegistry registry(bool with_tensor_core) {
    OpsRegistry reg;
    for (const DeviceKind kind : {DeviceKind::kCuda, DeviceKind::kHip}) {
        for (const std::string_view name : {ulie::ops::kQ4Widen, ulie::ops::kQ4Direct}) {
            reg.add({.op = OpKind::kGemm, .device = kind, .dtype = DType::kI4, .name = name});
        }
    }
    if (with_tensor_core) {
        reg.add({.op = OpKind::kGemm,
                 .device = DeviceKind::kCuda,
                 .dtype = DType::kI4,
                 .name = kTensorCore,
                 .rank = ulie::ops::kRankTuned,
                 .needs = {.min_cc = 80, .bf16 = true, .tensor_cores = true}});
    }
    return reg;
}

TEST(Q4Pick, KernelsPerDeviceAndRowCount) {
    struct Row {
        DeviceCaps caps;
        bool with_tensor_core;
        std::string_view many;
    };

    const std::vector<Row> table = {
        {ulie_test::fake_cuda_caps(7, 5), false, ulie::ops::kQ4Widen},
        {ulie_test::fake_cuda_caps(8, 6), false, ulie::ops::kQ4Widen},
        {ulie_test::fake_hip_caps("gfx1100", 32), false, ulie::ops::kQ4Widen},
        {ulie_test::fake_hip_caps("gfx90a", 64), false, ulie::ops::kQ4Widen},
        {ulie_test::fake_cuda_caps(7, 5), true, ulie::ops::kQ4Widen},  // no BF16, below 8.0
        {ulie_test::fake_cuda_caps(8, 6), true, kTensorCore},
        {ulie_test::fake_hip_caps("gfx1100", 32), true, ulie::ops::kQ4Widen},
    };
    for (const Row& row : table) {
        SCOPED_TRACE(row.caps.arch + (row.with_tensor_core ? " with" : " without") +
                     " the tensor-core kernel");
        const auto pick =
            ulie::ops::choose_q4(registry(row.with_tensor_core), row.caps, "gpu:0", {});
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

TEST(Q4Pick, ForcedKernelTakesEveryRowCount) {
    for (const std::string_view name : {ulie::ops::kQ4Direct, ulie::ops::kQ4Widen, kTensorCore}) {
        SCOPED_TRACE(name);
        const std::vector<ForcedImpl> forced = {{.op = OpKind::kGemm, .impl = std::string(name)}};
        const auto pick = ulie::ops::choose_q4(registry(true), ulie_test::fake_cuda_caps(8, 6),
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
    const auto plain = ulie::ops::choose_q4(registry(true), caps, "cuda:0", {});
    ASSERT_TRUE(plain.ok()) << plain.status().to_string();
    for (const std::string_view name : {std::string_view("generic"), kTensorCore}) {
        SCOPED_TRACE(name);
        ulie_test::CapturedLog log;
        const std::vector<ForcedImpl> forced = {{.op = OpKind::kGemm, .impl = std::string(name)}};
        const auto pick = ulie::ops::choose_q4(registry(true), caps, "cuda:0",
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
