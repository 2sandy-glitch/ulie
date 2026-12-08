// SPDX-License-Identifier: Apache-2.0
// cpu_device_test.cpp: the CPU as a Device (caps, RAM, buffers), its registry entries for every
// op, and ULIE_FORCE_IMPL on the CPU table: a forced impl runs, an unsupported one falls back and
// warns, never crashing.

#include "backends/cpu/cpu_device.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "ops/device_registry.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ops/simd_level.h"
#include "test_devices.h"
#include "ulie/dtype.h"

namespace {

using ulie::ops::OpKind;
using ulie::ops::SimdLevel;
using ulie_test::CapturedLog;

TEST(CpuDevice, CapsDescribeThisMachine) {
    const ulie::cpu::CpuFeatures f = ulie::cpu::detect_cpu_features();
    const ulie::ops::DeviceCaps c = ulie::cpu::cpu_device_caps(f);
    std::cout << "cpu name=\"" << c.name << "\" arch=" << c.arch << " threads=" << c.compute_units
              << " ram=" << c.mem_total << " avail=" << c.mem_free << " simd=" << c.simd.to_string()
              << '\n';
    EXPECT_EQ(c.kind, ulie::ops::DeviceKind::kCpu);
    EXPECT_EQ(c.warp_size, 1U);
    EXPECT_EQ(c.arch, f.arch);
    EXPECT_EQ(c.cpu_features, f.to_string());
    EXPECT_TRUE(c.simd.has(SimdLevel::kScalar));
    EXPECT_TRUE(c.ulie_target);
    EXPECT_TRUE(c.code_for_device);
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
    EXPECT_GT(c.mem_total, 0U);
    EXPECT_GT(c.compute_units, 0U);
#endif
    EXPECT_LE(c.mem_free, c.mem_total);
}

TEST(CpuDevice, BuffersAreAlignedAndCounted) {
    ulie::cpu::CpuDevice dev(ulie::cpu::cpu_device_caps(ulie::cpu::detect_cpu_features()));
    EXPECT_EQ(dev.id(), "cpu");
    {
        auto buf = dev.alloc(1000);
        ASSERT_TRUE(buf.ok());
        EXPECT_EQ(reinterpret_cast<uintptr_t>(buf->data()) % 64, 0U);
        EXPECT_EQ(dev.memory_stats().allocated, 1000U);
        auto stream = dev.create_stream();
        auto event = dev.create_event();
        ASSERT_TRUE(stream.ok() && event.ok());
        EXPECT_TRUE((*event)->record(**stream).ok());
        EXPECT_TRUE((*stream)->synchronize().ok());
        EXPECT_TRUE(*(*event)->query());
    }
    EXPECT_EQ(dev.memory_stats().allocated, 0U);
    EXPECT_FALSE(dev.alloc(0).ok());
    EXPECT_TRUE(dev.last_error().ok());
}

TEST(CpuDevice, ProbeGivesOneCpu) {
    const std::array<ulie::ops::DeviceProbe, 1> probes = {ulie::cpu::device_probe()};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, nullptr);
    ASSERT_EQ(reg.devices().size(), 1U);
    EXPECT_EQ(reg.devices()[0]->id(), "cpu");
}

TEST(CpuOps, EveryOpHasAnF32ChainEndingInAGenericEntry) {
    ulie::ops::OpsRegistry reg;
    ulie::cpu::register_cpu_ops(reg);
    for (const OpKind op : ulie::ops::kAllOpKinds) {
        const auto chain = reg.chain(op, ulie::ops::DeviceKind::kCpu, ulie::DType::kF32);
        ASSERT_FALSE(chain.empty()) << ulie::ops::op_kind_name(op);
        EXPECT_EQ(chain.back().rank, ulie::ops::kRankGeneric) << ulie::ops::op_kind_name(op);
        EXPECT_EQ(chain.back().needs.simd, SimdLevel::kScalar);
        // A plain CPU (scalar only) can run every op.
        const auto s = reg.select(op, ulie::DType::kF32, ulie::ops::DeviceCaps(), "cpu", {});
        EXPECT_TRUE(s.ok()) << s.status().to_string();
    }
}

TEST(CpuOps, RegistryAndTableAgree) {
    ulie::ops::OpsRegistry reg;
    ulie::cpu::register_cpu_ops(reg);
    const ulie::cpu::CpuFeatures f = ulie::cpu::detect_cpu_features();
    const ulie::ops::DeviceCaps caps = ulie::cpu::cpu_device_caps(f);
    const ulie::cpu::CpuKernels table = ulie::cpu::select_cpu_kernels(f, "", nullptr);
    for (const OpKind op : ulie::ops::kAllOpKinds) {
        const auto s = reg.select(op, ulie::DType::kF32, caps, "cpu", {});
        ASSERT_TRUE(s.ok());
        EXPECT_EQ(s->impl, table.variant(op)) << ulie::ops::op_kind_name(op);
    }
}

TEST(CpuForceImpl, ForcedScalarAndBlockedRun) {
    CapturedLog log;
    const auto forced = ulie::ops::parse_force_impl("gemm:blocked,rms_norm:scalar");
    ASSERT_TRUE(forced.ok());
    const ulie::cpu::CpuKernels t = ulie::cpu::select_cpu_kernels(
        ulie::cpu::detect_cpu_features(),
        {.simd_request = "", .forced_impls = *forced, .logger = log.logger()});
    EXPECT_EQ(t.variant(OpKind::kGemm), "blocked");
    EXPECT_EQ(t.variant(OpKind::kRmsNorm), "scalar");
    EXPECT_EQ(t.gemm, &ulie::cpu::gemm_blocked);
    EXPECT_EQ(t.rms_norm, &ulie::cpu::rms_norm_ref);
    for (const nlohmann::json& line : log.with_msg("kernel selected")) {
        EXPECT_EQ(line["level"], "info");
        if (line["op"] == "gemm") {
            EXPECT_EQ(line["wanted"], "blocked");
            EXPECT_EQ(line["reason"], "forced by ULIE_FORCE_IMPL");
        }
    }
}

TEST(CpuForceImpl, UnsupportedOrUnknownForcedImplFallsBackAndWarns) {
    const ulie::cpu::CpuFeatures plain;  // a fake CPU with no SIMD at all
    CapturedLog log;
    const auto forced = ulie::ops::parse_force_impl("softmax:avx2,add:cuda_add");
    ASSERT_TRUE(forced.ok());
    const ulie::cpu::CpuKernels t = ulie::cpu::select_cpu_kernels(
        plain, {.simd_request = "", .forced_impls = *forced, .logger = log.logger()});
    EXPECT_EQ(t.variant(OpKind::kSoftmax), "scalar");
    EXPECT_EQ(t.variant(OpKind::kAdd), "scalar");
    int warnings = 0;
    for (const nlohmann::json& line : log.with_msg("kernel selected")) {
        if (line["op"] == "softmax" || line["op"] == "add") {
            EXPECT_EQ(line["level"], "warn");
            ++warnings;
        } else {
            EXPECT_EQ(line["level"], "info");
        }
    }
    EXPECT_EQ(warnings, 2);
}

TEST(CpuForceImpl, ForcedImplWinsOverForcedSimdForItsOp) {
    const auto forced = ulie::ops::parse_force_impl("dot:scalar");
    ASSERT_TRUE(forced.ok());
    const ulie::cpu::CpuKernels t = ulie::cpu::select_cpu_kernels(
        ulie::cpu::detect_cpu_features(),
        {.simd_request = "avx2", .forced_impls = *forced, .logger = nullptr});
    EXPECT_EQ(t.variant(OpKind::kDot), "scalar");
}

}  // namespace
