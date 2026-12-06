// SPDX-License-Identifier: Apache-2.0
// gpu_arch_caps_test.cpp: the GPU arch tables give the documented flags for every ULIE target
// (sm_75 to sm_120, gfx90a to gfx1151) and safe flags for unknown parts; GpuProps map to DeviceCaps
// with warp-size, missing-code and untested-arch notes; driver versions are formatted.

#include "ops/gpu_arch_caps.h"

#include <string>

#include <gtest/gtest.h>

#include "ops/device.h"
#include "test_devices.h"

namespace {

using ulie::ops::DeviceKind;
using ulie::ops::GpuArchCaps;

struct CudaCase {
    int major;
    int minor;
    const char* family;
    bool fp16, bf16, int8_dot, fp8, tensor_cores, target;
};

class CudaTable : public ::testing::TestWithParam<CudaCase> {};

TEST_P(CudaTable, FlagsMatchTheDocumentedRow) {
    const CudaCase& c = GetParam();
    const GpuArchCaps caps = ulie::ops::cuda_arch_caps(c.major, c.minor);
    EXPECT_EQ(caps.family, c.family);
    EXPECT_EQ(caps.warp_size, 32U);
    EXPECT_EQ(caps.fp16, c.fp16);
    EXPECT_EQ(caps.bf16, c.bf16);
    EXPECT_EQ(caps.int8_dot, c.int8_dot);
    EXPECT_EQ(caps.fp8, c.fp8);
    EXPECT_EQ(caps.tensor_cores, c.tensor_cores);
    EXPECT_EQ(caps.ulie_target, c.target);
    EXPECT_TRUE(caps.known);
}

// sm_75: FP16 tensor cores, no BF16 math; sm_80+: BF16; sm_89+: FP8 (PTX ISA, CUDA guide).
INSTANTIATE_TEST_SUITE_P(
    Targets, CudaTable,
    ::testing::Values(CudaCase{7, 5, "Turing", true, false, true, false, true, true},
                      CudaCase{8, 0, "Ampere", true, true, true, false, true, true},
                      CudaCase{8, 6, "Ampere", true, true, true, false, true, true},
                      CudaCase{8, 7, "Ampere", true, true, true, false, true, false},
                      CudaCase{8, 9, "Ada", true, true, true, true, true, true},
                      CudaCase{9, 0, "Hopper", true, true, true, true, true, true},
                      CudaCase{10, 0, "Blackwell", true, true, true, true, true, true},
                      CudaCase{12, 0, "Blackwell", true, true, true, true, true, true},
                      CudaCase{12, 1, "Blackwell", true, true, true, true, true, false},
                      CudaCase{7, 0, "Volta", true, false, true, false, true, false},
                      CudaCase{6, 1, "Pascal", true, false, true, false, false, false}));

struct HipCase {
    const char* arch;
    const char* family;
    unsigned warp;
    bool bf16, int8_dot, fp8, matrix, target, known;
};

class HipTable : public ::testing::TestWithParam<HipCase> {};

TEST_P(HipTable, FlagsMatchTheDocumentedRow) {
    const HipCase& c = GetParam();
    const GpuArchCaps caps = ulie::ops::hip_arch_caps(c.arch);
    EXPECT_EQ(caps.family, c.family);
    EXPECT_EQ(caps.warp_size, c.warp);
    EXPECT_TRUE(caps.fp16);
    EXPECT_EQ(caps.bf16, c.bf16);
    EXPECT_EQ(caps.int8_dot, c.int8_dot);
    EXPECT_EQ(caps.fp8, c.fp8);
    EXPECT_EQ(caps.tensor_cores, c.matrix);
    EXPECT_EQ(caps.ulie_target, c.target);
    EXPECT_EQ(caps.known, c.known);
}

// gfx9 CDNA is wave64 with MFMA; gfx10+/11 RDNA is wave32; WMMA from RDNA3; FP8 on CDNA3 and RDNA4.
INSTANTIATE_TEST_SUITE_P(
    Targets, HipTable,
    ::testing::Values(
        HipCase{"gfx90a:sramecc+:xnack-", "CDNA2", 64, true, true, false, true, true, true},
        HipCase{"gfx942:sramecc+:xnack-", "CDNA3", 64, true, true, true, true, true, true},
        HipCase{"gfx1030", "RDNA2", 32, false, true, false, false, true, true},
        HipCase{"gfx1100", "RDNA3", 32, true, true, false, true, true, true},
        HipCase{"gfx1151", "RDNA3.5", 32, true, true, false, true, true, true},
        HipCase{"gfx1201", "RDNA4", 32, true, true, true, true, false, true},
        // Family fallbacks: warp size and FP16 only.
        HipCase{"gfx1036", "RDNA", 32, false, false, false, false, false, false},
        HipCase{"gfx1103", "RDNA3", 32, false, false, false, false, false, false},
        HipCase{"gfx902", "GCN5", 64, false, false, false, false, false, false}));

TEST(GpuArchCaps, UnknownArchHasNoFlags) {
    const GpuArchCaps caps = ulie::ops::hip_arch_caps("gfx803");
    EXPECT_FALSE(caps.known);
    EXPECT_FALSE(caps.fp16 || caps.bf16 || caps.fp8 || caps.tensor_cores || caps.ulie_target);
    EXPECT_EQ(ulie::ops::hip_base_arch("gfx942:sramecc+:xnack-"), "gfx942");
    EXPECT_EQ(ulie::ops::hip_base_arch("gfx1100"), "gfx1100");
}

TEST(GpuDeviceCaps, CudaPropsMapToCaps) {
    const ulie::ops::DeviceCaps c = ulie_test::fake_cuda_caps(8, 6);
    EXPECT_EQ(c.kind, DeviceKind::kCuda);
    EXPECT_EQ(c.vendor, "NVIDIA");
    EXPECT_EQ(c.arch, "sm_86");
    EXPECT_EQ(c.family, "Ampere");
    EXPECT_EQ(c.warp_size, 32U);
    EXPECT_EQ(c.compute_units, 40U);
    EXPECT_TRUE(c.bf16);
    EXPECT_FALSE(c.fp8);
    EXPECT_EQ(c.driver_version, "13.0");
    EXPECT_EQ(c.runtime_version, "13.5");
    EXPECT_TRUE(c.note.empty()) << c.note;
    EXPECT_EQ(ulie_test::fake_cuda_caps(12, 0).arch, "sm_120");
}

TEST(GpuDeviceCaps, WarpMismatchIsNoted) {
    // A wave64 CDNA part reporting 32 lanes (or the reverse) must not be used: kernels are
    // compiled with ULIE_WARP for the arch (D31).
    EXPECT_NE(ulie_test::fake_hip_caps("gfx942", 32).note.find("warp size 32"), std::string::npos);
    EXPECT_NE(ulie_test::fake_hip_caps("gfx1100", 64).note.find("warp size 64"), std::string::npos);
    const ulie::ops::DeviceCaps ok = ulie_test::fake_hip_caps("gfx942:sramecc+:xnack-", 64);
    EXPECT_TRUE(ok.note.empty()) << ok.note;
    EXPECT_TRUE(ok.warp_matches);
    EXPECT_FALSE(ulie_test::fake_hip_caps("gfx942", 32).warp_matches);
    EXPECT_EQ(ok.arch, "gfx942");
    EXPECT_EQ(ok.vendor, "AMD");
}

TEST(GpuDeviceCaps, MissingCodeAndUntestedArchAreNoted) {
    ulie::ops::GpuProps p;
    p.cc_major = 8;
    p.cc_minor = 6;
    p.warp_size = 32;
    p.code_for_device = false;
    EXPECT_NE(ulie::ops::gpu_device_caps(DeviceKind::kCuda, p).note.find("no code for sm_86"),
              std::string::npos);
    EXPECT_NE(ulie_test::fake_cuda_caps(7, 0).note.find("not in ULIE's tested target list"),
              std::string::npos);
}

TEST(GpuVersion, Formats) {
    EXPECT_EQ(ulie::ops::format_gpu_version(DeviceKind::kCuda, 13050), "13.5");
    EXPECT_EQ(ulie::ops::format_gpu_version(DeviceKind::kCuda, 12090), "12.9");
    EXPECT_EQ(ulie::ops::format_gpu_version(DeviceKind::kHip, 60443483), "6.4.43483");
    EXPECT_EQ(ulie::ops::format_gpu_version(DeviceKind::kCuda, 0), "");
}

}  // namespace
