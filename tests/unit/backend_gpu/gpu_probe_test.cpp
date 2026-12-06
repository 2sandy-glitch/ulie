// SPDX-License-Identifier: Apache-2.0
// gpu_probe_test.cpp: the real GPU probe of this build (CUDA or HIP). On a machine without a
// driver or GPU it must report zero devices with a one-line note and leave the CPU usable; on a
// machine with GPUs every device must have its caps filled.

#include <array>
#include <iostream>
#include <string>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_device.h"
#include "gpu_device.h"
#include "ops/device.h"
#include "ops/device_registry.h"
#include "test_devices.h"

namespace {

TEST(GpuProbe, ReportsDevicesOrAClearNoteWithoutCrashing) {
    ulie_test::CapturedLog log;
    const std::array<ulie::ops::DeviceProbe, 2> probes = {ulie::cpu::device_probe(),
                                                          ulie::gpu::device_probe()};
    const auto reg = ulie::ops::DeviceRegistry::create(probes, log.logger());
    ASSERT_GE(reg.devices().size(), 1U);
    EXPECT_EQ(reg.devices()[0]->id(), "cpu");
    ASSERT_EQ(reg.backends().size(), 2U);
    const ulie::ops::BackendReport& gpu = reg.backends()[1];
    std::cout << "backend=" << gpu.backend << " available=" << gpu.available
              << " devices=" << gpu.devices << " note=\"" << gpu.note << "\"\n";
    EXPECT_TRUE(gpu.backend == "cuda" || gpu.backend == "hip");
    if (gpu.devices == 0) {
        EXPECT_FALSE(gpu.note.empty());  // why there is no GPU, in one line
        EXPECT_EQ(gpu.note.find('\n'), std::string::npos);
        const size_t lines = log.with_msg("backend has no devices").size() +
                             log.with_msg("backend unavailable; continuing without it").size();
        EXPECT_EQ(lines, 1U);
        return;
    }
    for (size_t i = 1; i < reg.devices().size(); ++i) {
        const ulie::ops::DeviceCaps& c = reg.devices()[i]->caps();
        std::cout << reg.devices()[i]->id() << " " << c.name << " " << c.arch << " warp "
                  << c.warp_size << " mem " << c.mem_total << " note \"" << c.note << "\"\n";
        EXPECT_FALSE(c.arch.empty());
        EXPECT_TRUE(c.warp_size == 32 || c.warp_size == 64);
        EXPECT_GT(c.mem_total, 0U);
        EXPECT_GT(c.compute_units, 0U);
        EXPECT_FALSE(c.runtime_version.empty());
        EXPECT_TRUE(reg.devices()[i]->last_error().ok());
    }
}

TEST(GpuProbe, ProbeCanRunTwice) {
    const ulie::ops::DeviceProbe probe = ulie::gpu::device_probe();
    const auto a = probe.probe();
    const auto b = probe.probe();
    ASSERT_EQ(a.ok(), b.ok());
    if (a.ok()) {
        EXPECT_EQ(a->devices.size(), b->devices.size());
    }
}

}  // namespace
