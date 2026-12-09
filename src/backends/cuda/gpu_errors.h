// SPDX-License-Identifier: Apache-2.0
// gpu_errors.h: the error classes of the GPU backend. Every CUDA or HIP error maps to one class,
// and every class to one Status code, so callers act on the class (retry smaller, drop the
// device, report a bug) and never on vendor error numbers. Include it only from src/backends/
// and GPU test sources.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

enum class GpuErrorClass : uint8_t {
    kOk = 0,
    kNotReady,         // async work still running (event or stream query); not a failure
    kOutOfMemory,      // device or pinned memory is full: free something or ask for less
    kNoDriver,         // no driver, or one older than the runtime this binary was built with
    kNoDevice,         // the driver sees no GPU, or the ordinal does not exist
    kNoCodeForDevice,  // the binary has no image for this arch and no PTX it can JIT
    kBadLaunch,        // launch configuration or arguments are wrong: a ULIE bug
    kSticky,           // the context is broken (illegal address, ECC, launch failure)
    kOther,
};

// The class of a vendor error code.
inline GpuErrorClass classify(cudaError_t e) noexcept {
    switch (e) {
        case cudaSuccess:
            return GpuErrorClass::kOk;
        case cudaErrorNotReady:
            return GpuErrorClass::kNotReady;
        case cudaErrorMemoryAllocation:
            return GpuErrorClass::kOutOfMemory;
        case cudaErrorInsufficientDriver:
            return GpuErrorClass::kNoDriver;
        case cudaErrorNoDevice:
        case cudaErrorInvalidDevice:
            return GpuErrorClass::kNoDevice;
        case cudaErrorNoKernelImageForDevice:
        case cudaErrorInvalidDeviceFunction:
            return GpuErrorClass::kNoCodeForDevice;
        case cudaErrorInvalidValue:
        case cudaErrorInvalidConfiguration:
        case cudaErrorLaunchOutOfResources:
            return GpuErrorClass::kBadLaunch;
        case cudaErrorIllegalAddress:
        case cudaErrorLaunchFailure:
        case cudaErrorECCUncorrectable:
            return GpuErrorClass::kSticky;
        default:
            return GpuErrorClass::kOther;
    }
}

// "out-of-memory", "sticky", ...: for log lines and test output.
inline std::string_view error_class_name(GpuErrorClass c) noexcept {
    switch (c) {
        case GpuErrorClass::kOk:
            return "ok";
        case GpuErrorClass::kNotReady:
            return "not-ready";
        case GpuErrorClass::kOutOfMemory:
            return "out-of-memory";
        case GpuErrorClass::kNoDriver:
            return "no-driver";
        case GpuErrorClass::kNoDevice:
            return "no-device";
        case GpuErrorClass::kNoCodeForDevice:
            return "no-code-for-device";
        case GpuErrorClass::kBadLaunch:
            return "bad-launch";
        case GpuErrorClass::kSticky:
            return "sticky";
        case GpuErrorClass::kOther:
            return "other";
    }
    return "other";
}

// "cudaErrorIllegalAddress: an illegal memory access was encountered".
inline std::string error_text(cudaError_t e) {
    return std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
}

// OK for success and not-ready; otherwise a Status whose code follows the class:
// out-of-memory -> kResourceExhausted, no driver / device / code -> kUnsupported,
// bad launch -> kInternal (a ULIE bug), sticky and other -> kDeviceError.
// The message is "<what> failed: <error name>: <text> [<class>]".
inline Status to_status(cudaError_t e, std::string_view what) {
    const GpuErrorClass c = classify(e);
    if (c == GpuErrorClass::kOk || c == GpuErrorClass::kNotReady) {
        return {};
    }
    std::string msg = std::string(what) + " failed: " + error_text(e) + " [" +
                      std::string(error_class_name(c)) + "]";
    switch (c) {
        case GpuErrorClass::kOutOfMemory:
            return Status::resource_exhausted(std::move(msg));
        case GpuErrorClass::kNoDriver:
        case GpuErrorClass::kNoDevice:
        case GpuErrorClass::kNoCodeForDevice:
            return Status::unsupported(std::move(msg));
        case GpuErrorClass::kBadLaunch:
            return Status::internal(std::move(msg));
        default:
            return Status::device_error(std::move(msg));
    }
}

}  // namespace ulie::gpu
