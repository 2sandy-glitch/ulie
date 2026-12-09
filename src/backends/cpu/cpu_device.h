// SPDX-License-Identifier: Apache-2.0
// backends/cpu/cpu_device.h: the CPU as an ops::Device: its DeviceCaps (from CpuFeatures, RAM and
// thread count), host buffers, a stream that runs work at once, events that are already done.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "ops/device.h"
#include "ops/device_registry.h"
#include "ulie/status.h"

namespace ulie::cpu {

struct CpuFeatures;

// Physical memory of this machine. 0 where the OS does not tell (free memory on macOS).
struct HostMemory {
    uint64_t total = 0;
    uint64_t available = 0;  // Linux MemAvailable; Windows ullAvailPhys
};

HostMemory read_host_memory();

// The CPU model name ("Intel(R) Core(TM) i5-9500 CPU @ 3.00GHz"); "" when the OS does not tell.
std::string read_cpu_model_name();

// DeviceCaps for this CPU: kind cpu, warp size 1, compute units = logical threads, RAM, SIMD
// levels and the feature string. FP16 means F16C (x86) or NEON (arm64) conversions; BF16, INT8
// dot and FP8 are reported false until their CPU kernels exist (no AVX512_BF16 or VNNI checks yet).
ops::DeviceCaps cpu_device_caps(const CpuFeatures& features);

class CpuDevice final : public ops::Device {
public:
    explicit CpuDevice(ops::DeviceCaps caps) : Device("cpu", std::move(caps)) {}

    // 64-byte aligned host memory.
    Result<ops::Buffer> alloc(size_t bytes) override;
    // Plain 64-byte aligned host memory, counted as pinned.
    Result<ops::Buffer> alloc_host(size_t bytes) override;
    Result<std::unique_ptr<ops::Stream>> create_stream() override;
    Result<std::unique_ptr<ops::Event>> create_event() override;
    [[nodiscard]] ops::MemoryStats memory_stats() const override;

    [[nodiscard]] Status last_error() const override { return {}; }

protected:
    void release(void* data, size_t size) noexcept override;
    void release_host(void* data, size_t size) noexcept override;
    Status copy_in(void* device_ptr, const void* host_ptr, size_t bytes,
                   ops::Stream* stream) override;
    Status copy_out(void* host_ptr, const void* device_ptr, size_t bytes,
                    ops::Stream* stream) override;

private:
    std::atomic<uint64_t> allocated_{0};
    std::atomic<uint64_t> pinned_{0};
};

// The CPU probe for DeviceRegistry: always one device, "cpu".
ops::DeviceProbe device_probe() noexcept;

}  // namespace ulie::cpu
