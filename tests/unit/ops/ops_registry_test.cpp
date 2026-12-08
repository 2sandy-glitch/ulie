// SPDX-License-Identifier: Apache-2.0
// ops_registry_test.cpp: the fallback chain with fake devices: caps checks and their reasons, the
// best entry wins and every skip is logged, ULIE_FORCE_IMPL forces an entry, an unsupported or
// unknown forced entry falls back with a warning, and the dtype check at load refuses an explicit
// dtype the device cannot run (ADR-0005 amendment) while auto picks the best one.

#include "ops/ops_registry.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"
#include "test_devices.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ops::DeviceKind;
using ulie::ops::ForcedImpl;
using ulie::ops::OpImpl;
using ulie::ops::OpKind;
using ulie::ops::OpsRegistry;
using ulie::ops::SelectOptions;
using ulie_test::CapturedLog;
using ulie_test::FakeDevice;

// A GEMM chain as a GPU backend might register it: library, tensor-core kernel for BF16 parts
// with warp 32, a kernel needing 96 KiB shared memory, then the generic floor.
std::vector<OpImpl> gpu_gemm_chain(DType dtype) {
    return {
        {.op = OpKind::kGemm,
         .device = DeviceKind::kCuda,
         .dtype = dtype,
         .name = "library",
         .rank = ulie::ops::kRankFastPath,
         .needs = {.min_cc = 80}},
        {.op = OpKind::kGemm,
         .device = DeviceKind::kCuda,
         .dtype = dtype,
         .name = "mma_bf16",
         .rank = ulie::ops::kRankTuned,
         .needs = {.warp_size = 32, .bf16 = true, .tensor_cores = true}},
        {.op = OpKind::kGemm,
         .device = DeviceKind::kCuda,
         .dtype = dtype,
         .name = "big_tile",
         .rank = ulie::ops::kRankTuned,
         .needs = {.smem_per_block = 96 * 1024}},
        {.op = OpKind::kGemm,
         .device = DeviceKind::kCuda,
         .dtype = dtype,
         .name = "generic",
         .rank = ulie::ops::kRankGeneric},
    };
}

TEST(MissingCaps, ReasonsNameTheGap) {
    const ulie::ops::DeviceCaps t4 = ulie_test::fake_cuda_caps(7, 5);
    EXPECT_EQ(ulie::ops::missing_caps({.bf16 = true}, t4), "device lacks bf16");
    EXPECT_EQ(ulie::ops::missing_caps({.fp8 = true}, t4), "device lacks fp8");
    EXPECT_EQ(ulie::ops::missing_caps({.min_cc = 80}, t4),
              "needs compute capability 8.0, device has 7.5");
    EXPECT_EQ(ulie::ops::missing_caps({.warp_size = 64}, t4), "needs warp size 64, device has 32");
    EXPECT_EQ(ulie::ops::missing_caps({.smem_per_block = 128 * 1024}, t4),
              "needs 128 KiB shared memory per block, device has 99 KiB");
    EXPECT_EQ(ulie::ops::missing_caps({.simd = ulie::ops::SimdLevel::kAvx2}, t4), "cpu lacks avx2");
    EXPECT_EQ(ulie::ops::missing_caps({.fp16 = true, .tensor_cores = true}, t4), "");
    // A CUDA compute-capability need never matches an AMD device.
    EXPECT_EQ(ulie::ops::missing_caps({.min_cc = 80}, ulie_test::fake_hip_caps("gfx942", 64)),
              "needs compute capability 8.0, device has none");
}

TEST(SelectChain, WalksBestToWorstAndLogsEverySkip) {
    CapturedLog log;
    const std::vector<OpImpl> chain = gpu_gemm_chain(DType::kF16);
    const auto s = ulie::ops::select_chain(OpKind::kGemm, chain, ulie_test::fake_cuda_caps(7, 5),
                                           "cuda:0", {.logger = log.logger()});
    ASSERT_TRUE(s.ok()) << s.status().to_string();
    EXPECT_EQ(s->impl, "big_tile");
    EXPECT_EQ(s->index, 2U);
    EXPECT_FALSE(s->fell_back);
    ASSERT_EQ(s->skipped.size(), 2U);
    EXPECT_EQ(s->skipped[0].impl, "library");
    EXPECT_EQ(s->skipped[1].reason, "device lacks bf16");

    ASSERT_EQ(log.with_msg("kernel skipped").size(), 2U);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "info");
    EXPECT_EQ(selected[0]["op"], "gemm");
    EXPECT_EQ(selected[0]["device"], "cuda:0");
    EXPECT_EQ(selected[0]["dtype"], "f16");
    EXPECT_EQ(selected[0]["variant"], "big_tile");
    EXPECT_EQ(selected[0]["wanted"], "auto");
    EXPECT_EQ(selected[0]["arch"], "sm_75");
    EXPECT_EQ(selected[0]["skipped"],
              "library: needs compute capability 8.0, device has 7.5; mma_bf16: device lacks bf16");
}

TEST(SelectChain, NewerDeviceGetsTheFastPath) {
    const auto s = ulie::ops::select_chain(OpKind::kGemm, gpu_gemm_chain(DType::kBF16),
                                           ulie_test::fake_cuda_caps(8, 6), "cuda:0", {});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "library");
    EXPECT_TRUE(s->skipped.empty());
}

TEST(SelectChain, Wave64DeviceSkipsWarp32Kernel) {
    std::vector<OpImpl> chain = gpu_gemm_chain(DType::kBF16);
    for (OpImpl& impl : chain) {
        impl.device = DeviceKind::kHip;
    }
    const auto s = ulie::ops::select_chain(OpKind::kGemm, chain,
                                           ulie_test::fake_hip_caps("gfx942", 64), "hip:0", {});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "generic");  // 64 KiB of shared memory is below big_tile's 96 KiB
    ASSERT_EQ(s->skipped.size(), 3U);
    EXPECT_EQ(s->skipped[1].reason, "needs warp size 32, device has 64");
}

TEST(SelectChain, ForcedImplIsUsed) {
    CapturedLog log;
    const std::array<ForcedImpl, 1> forced = {{{.op = OpKind::kGemm, .impl = "generic"}}};
    const auto s = ulie::ops::select_chain(OpKind::kGemm, gpu_gemm_chain(DType::kBF16),
                                           ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                           {.forced_impls = forced, .logger = log.logger()});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "generic");
    EXPECT_FALSE(s->fell_back);
    EXPECT_EQ(s->skipped.size(), 3U);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "info");
    EXPECT_EQ(selected[0]["wanted"], "generic");
    EXPECT_EQ(selected[0]["reason"], "forced by ULIE_FORCE_IMPL");
}

TEST(SelectChain, ForcedImplOtherOpsAreUntouched) {
    const std::array<ForcedImpl, 1> forced = {{{.op = OpKind::kRmsNorm, .impl = "generic"}}};
    const auto s = ulie::ops::select_chain(OpKind::kGemm, gpu_gemm_chain(DType::kBF16),
                                           ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                           {.forced_impls = forced});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "library");
}

TEST(SelectChain, UnsupportedForcedImplFallsBackAndWarns) {
    CapturedLog log;
    const std::array<ForcedImpl, 1> forced = {{{.op = OpKind::kGemm, .impl = "mma_bf16"}}};
    const auto s = ulie::ops::select_chain(OpKind::kGemm, gpu_gemm_chain(DType::kF16),
                                           ulie_test::fake_cuda_caps(7, 5), "cuda:0",
                                           {.forced_impls = forced, .logger = log.logger()});
    ASSERT_TRUE(s.ok());  // never a crash or an error (D23)
    EXPECT_EQ(s->impl, "big_tile");
    EXPECT_TRUE(s->fell_back);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "warn");
    EXPECT_EQ(selected[0]["wanted"], "mma_bf16");
    EXPECT_NE(selected[0]["reason"].get<std::string>().find("device lacks bf16"),
              std::string::npos);
}

TEST(SelectChain, UnknownForcedImplFallsBackAndWarns) {
    CapturedLog log;
    const std::array<ForcedImpl, 1> forced = {{{.op = OpKind::kGemm, .impl = "nope"}}};
    const auto s = ulie::ops::select_chain(OpKind::kGemm, gpu_gemm_chain(DType::kBF16),
                                           ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                           {.forced_impls = forced, .logger = log.logger()});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "library");
    EXPECT_TRUE(s->fell_back);
    const auto selected = log.with_msg("kernel selected");
    ASSERT_EQ(selected.size(), 1U);
    EXPECT_EQ(selected[0]["level"], "warn");
    EXPECT_NE(selected[0]["reason"].get<std::string>().find(
                  "available: library, mma_bf16, big_tile, generic"),
              std::string::npos);
}

TEST(SelectChain, NoRunnableEntryIsUnsupportedNotACrash) {
    const std::vector<OpImpl> chain = {{.op = OpKind::kGemm,
                                        .device = DeviceKind::kCuda,
                                        .name = "fp8_only",
                                        .needs = {.fp8 = true}}};
    const auto s = ulie::ops::select_chain(OpKind::kGemm, chain, ulie_test::fake_cuda_caps(8, 6),
                                           "cuda:0", {});
    ASSERT_FALSE(s.ok());
    EXPECT_EQ(s.status().code(), ulie::ErrorCode::kUnsupported);
    EXPECT_NE(s.status().message().find("fp8_only: device lacks fp8"), std::string::npos);
}

TEST(OpsRegistry, ChainSortsByRankKeepingInsertionOrder) {
    OpsRegistry reg;
    reg.add({.op = OpKind::kAdd, .device = DeviceKind::kCuda, .name = "generic", .rank = 3});
    reg.add({.op = OpKind::kAdd, .device = DeviceKind::kCuda, .name = "tuned_a", .rank = 2});
    reg.add({.op = OpKind::kAdd, .device = DeviceKind::kCuda, .name = "tuned_b", .rank = 2});
    reg.add({.op = OpKind::kAdd, .device = DeviceKind::kCpu, .name = "scalar", .rank = 3});
    const auto chain = reg.chain(OpKind::kAdd, DeviceKind::kCuda, DType::kF32);
    ASSERT_EQ(chain.size(), 3U);
    EXPECT_EQ(chain[0].name, "tuned_a");
    EXPECT_EQ(chain[1].name, "tuned_b");
    EXPECT_EQ(chain[2].name, "generic");

    const FakeDevice gpu("cuda:1", ulie_test::fake_cuda_caps(8, 6));
    const auto s = reg.select(OpKind::kAdd, DType::kF32, gpu, {});
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->impl, "tuned_a");
    const auto none = reg.select(OpKind::kGemm, DType::kF32, gpu, {});
    ASSERT_FALSE(none.ok());
    EXPECT_NE(none.status().message().find("no f32 implementation of gemm is registered for cuda"),
              std::string::npos);
}

TEST(ForceImpl, Parses) {
    const auto none = ulie::ops::parse_force_impl("");
    ASSERT_TRUE(none.ok());
    EXPECT_TRUE(none->empty());
    const auto two = ulie::ops::parse_force_impl("gemm:blocked,rms_norm:scalar");
    ASSERT_TRUE(two.ok()) << two.status().to_string();
    ASSERT_EQ(two->size(), 2U);
    EXPECT_EQ((*two)[0].op, OpKind::kGemm);
    EXPECT_EQ((*two)[0].impl, "blocked");
    EXPECT_EQ((*two)[1].op, OpKind::kRmsNorm);
}

TEST(ForceImpl, RejectsBadText) {
    for (const char* bad : {"gemm", "gemm:", ":blocked", "matmul:x", "gemm:a,gemm:b", "gemm:a,"}) {
        const auto r = ulie::ops::parse_force_impl(bad);
        EXPECT_FALSE(r.ok()) << bad;
        EXPECT_EQ(r.status().code(), ulie::ErrorCode::kInvalidArgument) << bad;
    }
    EXPECT_NE(ulie::ops::parse_force_impl("matmul:x").status().message().find("ops are embedding"),
              std::string::npos);
}

// A registry with a GPU backend that has BF16 tensor-core and FP16 kernels for two ops, and a CPU
// that runs FP32 only.
OpsRegistry dtype_registry() {
    OpsRegistry reg;
    for (const OpKind op : {OpKind::kGemm, OpKind::kRmsNorm}) {
        reg.add({.op = op,
                 .device = DeviceKind::kCuda,
                 .dtype = DType::kBF16,
                 .name = "bf16",
                 .needs = {.bf16 = true}});
        reg.add({.op = op,
                 .device = DeviceKind::kCuda,
                 .dtype = DType::kF16,
                 .name = "f16",
                 .needs = {.fp16 = true}});
        reg.add({.op = op, .device = DeviceKind::kCpu, .dtype = DType::kF32, .name = "scalar"});
    }
    return reg;
}

constexpr std::array<OpKind, 2> kModelOps = {OpKind::kGemm, OpKind::kRmsNorm};

TEST(ResolveDtype, ExplicitBf16OnTuringFailsAtLoadWithAClearMessage) {
    const auto r = ulie::ops::resolve_dtype(dtype_registry(), ulie_test::fake_cuda_caps(7, 5),
                                            "cuda:0", DType::kBF16, kModelOps, nullptr);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ulie::ErrorCode::kUnsupported);
    EXPECT_EQ(r.status().message(),
              "dtype bf16 is not supported on cuda:0 (sm_75): the device has no BF16 support; "
              "this device runs f16 only. Use --dtype auto or --dtype f16.");
}

TEST(ResolveDtype, AutoPicksTheBestTheDeviceRunsAndLogsIt) {
    CapturedLog log;
    const OpsRegistry reg = dtype_registry();
    const auto t4 = ulie::ops::resolve_dtype(reg, ulie_test::fake_cuda_caps(7, 5), "cuda:0",
                                             std::nullopt, kModelOps, log.logger());
    ASSERT_TRUE(t4.ok());
    EXPECT_EQ(*t4, DType::kF16);
    const auto lines = log.with_msg("dtype selected");
    ASSERT_EQ(lines.size(), 1U);
    EXPECT_EQ(lines[0]["dtype"], "f16");
    EXPECT_EQ(lines[0]["requested"], "auto");
    EXPECT_NE(lines[0]["skipped"].get<std::string>().find("bf16: the device has no BF16"),
              std::string::npos);

    const auto a4000 = ulie::ops::resolve_dtype(reg, ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                                std::nullopt, kModelOps, nullptr);
    ASSERT_TRUE(a4000.ok());
    EXPECT_EQ(*a4000, DType::kBF16);
}

TEST(ResolveDtype, OpWithoutImplementationRefusesTheDtype) {
    OpsRegistry reg = dtype_registry();
    reg.add(
        {.op = OpKind::kSoftmax, .device = DeviceKind::kCuda, .dtype = DType::kF16, .name = "f16"});
    constexpr std::array<OpKind, 3> kOps = {OpKind::kGemm, OpKind::kRmsNorm, OpKind::kSoftmax};
    const auto r = ulie::ops::resolve_dtype(reg, ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                            DType::kBF16, kOps, nullptr);
    ASSERT_FALSE(r.ok());
    EXPECT_NE(r.status().message().find("op softmax has no bf16 implementation"),
              std::string::npos);
    const auto autod = ulie::ops::resolve_dtype(reg, ulie_test::fake_cuda_caps(8, 6), "cuda:0",
                                                std::nullopt, kOps, nullptr);
    ASSERT_TRUE(autod.ok());
    EXPECT_EQ(*autod, DType::kF16);  // bf16 lacks softmax: the next dtype that covers every op
}

TEST(ResolveDtype, CpuRunsF32Only) {
    ulie::ops::DeviceCaps cpu;
    const OpsRegistry reg = dtype_registry();
    const auto bad = ulie::ops::resolve_dtype(reg, cpu, "cpu", DType::kF16, kModelOps, nullptr);
    ASSERT_FALSE(bad.ok());
    EXPECT_NE(bad.status().message().find("this device runs f32 only"), std::string::npos);
    const auto autod = ulie::ops::resolve_dtype(reg, cpu, "cpu", std::nullopt, kModelOps, nullptr);
    ASSERT_TRUE(autod.ok());
    EXPECT_EQ(*autod, DType::kF32);
}

TEST(ResolveDtype, GpuWithoutKernelsRunsNothing) {
    const auto r = ulie::ops::resolve_dtype(OpsRegistry(), ulie_test::fake_cuda_caps(8, 6),
                                            "cuda:0", std::nullopt, kModelOps, nullptr);
    ASSERT_FALSE(r.ok());
    EXPECT_NE(r.status().message().find("no dtype runs on cuda:0 (sm_86)"), std::string::npos);
}

}  // namespace
