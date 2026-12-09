// SPDX-License-Identifier: Apache-2.0
// gpu_errors_test.cu: the GPU error classes (gpu_errors.h). No GPU needed: it checks the mapping
// from vendor error codes to classes and Status codes. Built as CUDA or HIP.

#include <string>

#include <gtest/gtest.h>

#include "gpu_errors.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::gpu::classify;
using ulie::gpu::GpuErrorClass;

TEST(GpuErrors, EveryClassHasItsStatusCode) {
    EXPECT_EQ(classify(cudaSuccess), GpuErrorClass::kOk);
    EXPECT_EQ(classify(cudaErrorNotReady), GpuErrorClass::kNotReady);
    EXPECT_EQ(classify(cudaErrorMemoryAllocation), GpuErrorClass::kOutOfMemory);
    EXPECT_EQ(classify(cudaErrorInsufficientDriver), GpuErrorClass::kNoDriver);
    EXPECT_EQ(classify(cudaErrorNoDevice), GpuErrorClass::kNoDevice);
    EXPECT_EQ(classify(cudaErrorInvalidDevice), GpuErrorClass::kNoDevice);
    EXPECT_EQ(classify(cudaErrorNoKernelImageForDevice), GpuErrorClass::kNoCodeForDevice);
    EXPECT_EQ(classify(cudaErrorInvalidDeviceFunction), GpuErrorClass::kNoCodeForDevice);
    EXPECT_EQ(classify(cudaErrorInvalidValue), GpuErrorClass::kBadLaunch);
    EXPECT_EQ(classify(cudaErrorInvalidConfiguration), GpuErrorClass::kBadLaunch);
    EXPECT_EQ(classify(cudaErrorLaunchOutOfResources), GpuErrorClass::kBadLaunch);
    EXPECT_EQ(classify(cudaErrorIllegalAddress), GpuErrorClass::kSticky);
    EXPECT_EQ(classify(cudaErrorLaunchFailure), GpuErrorClass::kSticky);
    EXPECT_EQ(classify(cudaErrorECCUncorrectable), GpuErrorClass::kSticky);

    using ulie::gpu::to_status;
    EXPECT_TRUE(to_status(cudaSuccess, "x").ok());
    EXPECT_TRUE(to_status(cudaErrorNotReady, "x").ok());
    EXPECT_EQ(to_status(cudaErrorMemoryAllocation, "x").code(), ErrorCode::kResourceExhausted);
    EXPECT_EQ(to_status(cudaErrorNoDevice, "x").code(), ErrorCode::kUnsupported);
    EXPECT_EQ(to_status(cudaErrorNoKernelImageForDevice, "x").code(), ErrorCode::kUnsupported);
    EXPECT_EQ(to_status(cudaErrorInvalidConfiguration, "x").code(), ErrorCode::kInternal);
    EXPECT_EQ(to_status(cudaErrorIllegalAddress, "x").code(), ErrorCode::kDeviceError);
}

TEST(GpuErrors, MessageNamesTheCallTheErrorAndTheClass) {
    const ulie::Status s = ulie::gpu::to_status(cudaErrorIllegalAddress, "cuda:0: cudaMemcpy");
    const std::string m(s.message());
    EXPECT_TRUE(m.starts_with("cuda:0: cudaMemcpy failed: ")) << m;
    EXPECT_TRUE((m.find("IllegalAddress") != std::string::npos)) << m;
    EXPECT_TRUE((m.find("[sticky]") != std::string::npos)) << m;
    EXPECT_FALSE((m.find('\n') != std::string::npos));
}

}  // namespace
