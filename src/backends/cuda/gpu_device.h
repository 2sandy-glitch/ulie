// SPDX-License-Identifier: Apache-2.0
// gpu_device.h: the GPU device probe of this backend (CUDA or HIP, whichever it was built as).
// No vendor headers, so the ulie program and tests may include it.
#pragma once

#include "ops/device_registry.h"

namespace ulie::gpu {

// The probe for DeviceRegistry: one GpuDevice per visible GPU. No driver, a driver older than the
// runtime, or no GPU is an OK result with zero devices and a one-line note; other driver errors
// are a kDeviceError status. Never aborts.
ops::DeviceProbe device_probe() noexcept;

// The vendor ordinal of a device made by this backend's probe; -1 for any other device.
int device_ordinal(const ops::Device& device) noexcept;

}  // namespace ulie::gpu
