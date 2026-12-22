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

// Makes `ordinal` the calling thread's current device, as cudaSetDevice / hipSetDevice does, but
// only calls the runtime when the thread's current device (as last set through this function)
// differs: on some drivers (WSL2) the call costs about 20 us, and every op used to make it, which
// made decode steps launch-bound (#130). Returns the vendor error code: 0 on success. Every
// device selection in src/backends/ goes through this function, so the cache stays true.
int use_device(int ordinal) noexcept;

}  // namespace ulie::gpu
