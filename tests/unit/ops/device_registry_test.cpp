// SPDX-License-Identifier: Apache-2.0
// device_registry_test.cpp: the registry keeps going when a backend has no driver, no GPU or an
// error (one log line each, never a crash); Buffer frees through its device (RAII, moves).

#include "ops/device_registry.h"

#include <array>
#include <memory>
#include <utility>

#include <gtest/gtest.h>

#include "ops/device.h"
#include "test_devices.h"
#include "ulie/status.h"

namespace {

using ulie::Result;
using ulie::Status;
using ulie::ops::DeviceProbe;
using ulie::ops::ProbeResult;
using ulie_test::CapturedLog;
using ulie_test::FakeDevice;

Result<ProbeResult> one_cpu() {
    ulie::ops::DeviceCaps caps;
    caps.mem_total = 1 << 20;
    ProbeResult r;
    r.devices.push_back(std::make_unique<FakeDevice>("cpu", caps));
    return r;
}

Result<ProbeResult> no_driver() {
    ProbeResult r;
    r.note = "no NVIDIA driver found";
    return r;
}

Result<ProbeResult> broken() {
    return Status::device_error("cudaGetDeviceCount failed: cudaErrorUnknown");
}

Result<ProbeResult> two_gpus() {
    ProbeResult r;
    r.devices.push_back(std::make_unique<FakeDevice>("cuda:0", ulie_test::fake_cuda_caps(8, 6)));
    r.devices.push_back(std::make_unique<FakeDevice>("cuda:1", ulie_test::fake_cuda_caps(7, 5)));
    return r;
}

TEST(DeviceRegistry, CpuOnlyWhenTheGpuBackendHasNoDriver) {
    CapturedLog log;
    const std::array<DeviceProbe, 2> probes = {
        {{.backend = "cpu", .probe = one_cpu}, {.backend = "cuda", .probe = no_driver}}};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, log.logger());
    ASSERT_EQ(reg.devices().size(), 1U);
    EXPECT_EQ(reg.devices()[0]->id(), "cpu");
    ASSERT_EQ(reg.backends().size(), 2U);
    EXPECT_TRUE(reg.backends()[1].available);
    EXPECT_EQ(reg.backends()[1].devices, 0U);
    EXPECT_EQ(reg.backends()[1].note, "no NVIDIA driver found");
    const auto lines = log.with_msg("backend has no devices");
    ASSERT_EQ(lines.size(), 1U);  // logged once
    EXPECT_EQ(lines[0]["backend"], "cuda");
    EXPECT_EQ(lines[0]["level"], "info");
}

TEST(DeviceRegistry, CpuOnlyWhenNoGpuBackendIsBuilt) {
    const std::array<DeviceProbe, 1> probes = {{{.backend = "cpu", .probe = one_cpu}}};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, nullptr);
    ASSERT_EQ(reg.devices().size(), 1U);
    EXPECT_NE(reg.find("cpu"), nullptr);
    EXPECT_EQ(reg.find("cuda:0"), nullptr);
}

TEST(DeviceRegistry, ProbeErrorIsLoggedAndSkipped) {
    CapturedLog log;
    const std::array<DeviceProbe, 3> probes = {{{.backend = "cpu", .probe = one_cpu},
                                                {.backend = "cuda", .probe = broken},
                                                {.backend = "hip", .probe = nullptr}}};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, log.logger());
    ASSERT_EQ(reg.devices().size(), 1U);
    EXPECT_FALSE(reg.backends()[1].available);
    EXPECT_NE(reg.backends()[1].note.find("cudaErrorUnknown"), std::string::npos);
    const auto warnings = log.with_msg("backend unavailable; continuing without it");
    ASSERT_EQ(warnings.size(), 2U);
    EXPECT_EQ(warnings[0]["level"], "warn");
}

TEST(DeviceRegistry, GpusAreListedAndLogged) {
    CapturedLog log;
    const std::array<DeviceProbe, 2> probes = {
        {{.backend = "cpu", .probe = one_cpu}, {.backend = "cuda", .probe = two_gpus}}};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, log.logger());
    ASSERT_EQ(reg.devices().size(), 3U);
    EXPECT_EQ(reg.find("cuda:1")->caps().arch, "sm_75");
    const auto found = log.with_msg("device found");
    ASSERT_EQ(found.size(), 3U);
    EXPECT_EQ(found[1]["arch"], "sm_86");
    EXPECT_EQ(found[1]["warp_size"], 32);
}

TEST(Buffer, FreesThroughItsDeviceAndMoves) {
    ulie::ops::DeviceCaps caps;
    caps.mem_total = 4096;
    FakeDevice dev("fake", caps);
    {
        auto a = dev.alloc(1000);
        ASSERT_TRUE(a.ok());
        EXPECT_EQ(dev.memory_stats().allocated, 1000U);
        ulie::ops::Buffer moved = std::move(*a);
        EXPECT_EQ(moved.size(), 1000U);
        EXPECT_EQ(moved.device(), &dev);
        EXPECT_TRUE(a->empty());  // NOLINT(bugprone-use-after-move): checking the moved-from state
        auto b = dev.alloc(4000);
        EXPECT_FALSE(b.ok());
        EXPECT_EQ(b.status().code(), ulie::ErrorCode::kResourceExhausted);
        moved.reset();
        EXPECT_EQ(dev.memory_stats().allocated, 0U);
        auto c = dev.alloc(2000);
        ASSERT_TRUE(c.ok());
    }
    EXPECT_EQ(dev.memory_stats().allocated, 0U);
}

}  // namespace
