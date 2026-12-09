// SPDX-License-Identifier: Apache-2.0
// cpu_device.cpp: the CPU device: caps, RAM (per OS), host buffers, no-op streams and events.

#include "cpu_device.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>

#include "cpu_features.h"
#include "ops/device.h"
#include "ops/device_registry.h"
#include "ulie/status.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // NOLINT(cppcoreguidelines-macro-usage): keeps windows.h off std::min/max
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace ulie::cpu {

namespace {

constexpr std::align_val_t kAlignment{64};

class CpuStream final : public ops::Stream {
public:
    Status synchronize() override { return {}; }

    Status wait(ops::Event& /*event*/) override { return {}; }

    [[nodiscard]] void* native_handle() const noexcept override { return nullptr; }
};

class CpuEvent final : public ops::Event {
public:
    Status record(ops::Stream& /*stream*/) override { return {}; }

    Status synchronize() override { return {}; }

    Result<bool> query() override { return true; }
};

#ifdef __linux__
// "MemTotal:       16303404 kB" -> bytes; 0 when the key is absent.
uint64_t meminfo_bytes(const std::string& key) {
    std::ifstream in("/proc/meminfo");
    std::string name;
    uint64_t kib = 0;
    std::string unit;
    while (in >> name >> kib >> unit) {
        if (name == key + ":") {
            return kib * 1024;
        }
    }
    return 0;
}
#endif

}  // namespace

HostMemory read_host_memory() {
    HostMemory m;
#ifdef __linux__
    m.total = meminfo_bytes("MemTotal");
    m.available = meminfo_bytes("MemAvailable");
#elif defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        m.total = status.ullTotalPhys;
        m.available = status.ullAvailPhys;
    }
#elif defined(__APPLE__)
    uint64_t total = 0;
    size_t size = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &size, nullptr, 0) == 0) {
        m.total = total;
    }
#endif
    return m;
}

std::string read_cpu_model_name() {
#ifdef __linux__
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.starts_with("model name")) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos && colon + 2 <= line.size()) {
                return line.substr(colon + 2);
            }
        }
    }
    return {};
#elif defined(__APPLE__)
    char buf[256] = {};
    size_t size = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &size, nullptr, 0) == 0) {
        return std::string(buf);
    }
    return {};
#else
    return {};
#endif
}

ops::DeviceCaps cpu_device_caps(const CpuFeatures& features) {
    const HostMemory mem = read_host_memory();
    ops::DeviceCaps c;
    c.kind = ops::DeviceKind::kCpu;
    c.name = read_cpu_model_name();
    c.arch = std::string(features.arch);
    c.warp_size = 1;
    c.compute_units = std::thread::hardware_concurrency();
    c.mem_total = mem.total;
    c.mem_free = mem.available;
    c.fp16 = features.f16c || features.neon;
    c.ulie_target = true;
    c.code_for_device = true;
    c.simd = features.simd_set();
    c.cpu_features = features.to_string();
    return c;
}

Result<ops::Buffer> CpuDevice::alloc(size_t bytes) {
    if (bytes == 0) {
        return Status::invalid_argument("cpu alloc of 0 bytes");
    }
    void* data = ::operator new(bytes, kAlignment, std::nothrow);
    if (data == nullptr) {
        return Status::resource_exhausted("cpu alloc of " + std::to_string(bytes) +
                                          " bytes failed");
    }
    allocated_.fetch_add(bytes, std::memory_order_relaxed);
    return ops::Buffer(this, data, bytes);
}

void CpuDevice::release(void* data, size_t size) noexcept {
    ::operator delete(data, kAlignment);
    allocated_.fetch_sub(size, std::memory_order_relaxed);
}

Result<ops::Buffer> CpuDevice::alloc_host(size_t bytes) {
    if (bytes == 0) {
        return Status::invalid_argument("cpu alloc_host of 0 bytes");
    }
    void* data = ::operator new(bytes, kAlignment, std::nothrow);
    if (data == nullptr) {
        return Status::resource_exhausted("cpu alloc_host of " + std::to_string(bytes) +
                                          " bytes failed");
    }
    pinned_.fetch_add(bytes, std::memory_order_relaxed);
    return ops::Buffer(this, data, bytes, /*host_pinned=*/true);
}

void CpuDevice::release_host(void* data, size_t size) noexcept {
    ::operator delete(data, kAlignment);
    pinned_.fetch_sub(size, std::memory_order_relaxed);
}

// CPU "device" memory is host memory, and streams run at once: both copies are memcpy.
Status CpuDevice::copy_in(void* device_ptr, const void* host_ptr, size_t bytes,
                          ops::Stream* /*stream*/) {
    std::memcpy(device_ptr, host_ptr, bytes);
    return {};
}

Status CpuDevice::copy_out(void* host_ptr, const void* device_ptr, size_t bytes,
                           ops::Stream* /*stream*/) {
    std::memcpy(host_ptr, device_ptr, bytes);
    return {};
}

Result<std::unique_ptr<ops::Stream>> CpuDevice::create_stream() {
    return std::unique_ptr<ops::Stream>(std::make_unique<CpuStream>());
}

Result<std::unique_ptr<ops::Event>> CpuDevice::create_event() {
    return std::unique_ptr<ops::Event>(std::make_unique<CpuEvent>());
}

ops::MemoryStats CpuDevice::memory_stats() const {
    const HostMemory mem = read_host_memory();
    return {.total = mem.total,
            .free = mem.available,
            .allocated = allocated_.load(std::memory_order_relaxed),
            .pinned = pinned_.load(std::memory_order_relaxed)};
}

ops::DeviceProbe device_probe() noexcept {
    return {.backend = "cpu", .probe = []() -> Result<ops::ProbeResult> {
                ops::ProbeResult r;
                r.devices.push_back(
                    std::make_unique<CpuDevice>(cpu_device_caps(detect_cpu_features())));
                return r;
            }};
}

}  // namespace ulie::cpu
