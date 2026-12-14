// SPDX-License-Identifier: Apache-2.0
// test_devices.h: test helpers for the device layer: a log capture, a FakeDevice with chosen caps
// (heap memory, counted), and fake GPU caps built from the real arch tables.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ops/device.h"
#include "ops/gpu_arch_caps.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie_test {

// A logger at trace level that keeps every line as parsed JSON.
class CapturedLog {
public:
    CapturedLog() {
        ulie::LogOptions options;
        options.level = ulie::LogLevel::kTrace;
        options.sink = [this](std::string_view line) {
            const std::scoped_lock lock(mutex_);
            lines_.push_back(nlohmann::json::parse(line));
        };
        logger_.configure(options);
    }

    ulie::Logger* logger() { return &logger_; }

    std::vector<nlohmann::json> with_msg(std::string_view msg) const {
        const std::scoped_lock lock(mutex_);
        std::vector<nlohmann::json> out;
        for (const nlohmann::json& j : lines_) {
            // A json vs std::string_view comparison is ambiguous on MSVC (C2666); compare strings.
            if (j.at("msg").get<std::string>() == msg) {
                out.push_back(j);
            }
        }
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::vector<nlohmann::json> lines_;
    ulie::Logger logger_;
};

class FakeStream final : public ulie::ops::Stream {
public:
    ulie::Status synchronize() override { return {}; }

    ulie::Status wait(ulie::ops::Event& /*event*/) override { return {}; }

    [[nodiscard]] void* native_handle() const noexcept override { return nullptr; }
};

class FakeEvent final : public ulie::ops::Event {
public:
    ulie::Status record(ulie::ops::Stream& /*stream*/) override { return {}; }

    ulie::Status synchronize() override { return {}; }

    ulie::Result<bool> query() override { return true; }
};

// A device with any caps; memory comes from the heap and is counted.
class FakeDevice final : public ulie::ops::Device {
public:
    FakeDevice(std::string id, ulie::ops::DeviceCaps caps)
        : Device(std::move(id), std::move(caps)) {}

    ulie::Result<ulie::ops::Buffer> alloc(size_t bytes) override {
        if (bytes > caps().mem_total - allocated_) {
            return ulie::Status::resource_exhausted("fake device is full");
        }
        allocated_ += bytes;
        return ulie::ops::Buffer(this, std::malloc(bytes),
                                 bytes);  // NOLINT(*-no-malloc,*-owning-memory)
    }

    ulie::Result<ulie::ops::Buffer> alloc_host(size_t bytes) override {
        pinned_ += bytes;
        return ulie::ops::Buffer(this, std::malloc(bytes),
                                 bytes,  // NOLINT(*-no-malloc,*-owning-memory)
                                 /*host_pinned=*/true);
    }

    ulie::Result<std::unique_ptr<ulie::ops::Stream>> create_stream() override {
        return std::unique_ptr<ulie::ops::Stream>(std::make_unique<FakeStream>());
    }

    ulie::Result<std::unique_ptr<ulie::ops::Event>> create_event() override {
        return std::unique_ptr<ulie::ops::Event>(std::make_unique<FakeEvent>());
    }

    [[nodiscard]] ulie::ops::MemoryStats memory_stats() const override {
        return {.total = caps().mem_total,
                .free = caps().mem_total - allocated_,
                .allocated = allocated_,
                .pinned = pinned_};
    }

    [[nodiscard]] ulie::Status last_error() const override { return {}; }

protected:
    void release(void* data, size_t size) noexcept override {
        std::free(data);  // NOLINT(*-no-malloc,*-owning-memory)
        allocated_ -= size;
    }

    void release_host(void* data, size_t size) noexcept override {
        std::free(data);  // NOLINT(*-no-malloc,*-owning-memory)
        pinned_ -= size;
    }

    ulie::Status copy_in(void* device_ptr, const void* host_ptr, size_t bytes,
                         ulie::ops::Stream* /*stream*/) override {
        std::memcpy(device_ptr, host_ptr, bytes);
        return {};
    }

    ulie::Status copy_out(void* host_ptr, const void* device_ptr, size_t bytes,
                          ulie::ops::Stream* /*stream*/) override {
        std::memcpy(host_ptr, device_ptr, bytes);
        return {};
    }

private:
    uint64_t allocated_ = 0;
    uint64_t pinned_ = 0;
};

// Caps of a fake NVIDIA GPU with compute capability major.minor, through the real tables.
inline ulie::ops::DeviceCaps fake_cuda_caps(int major, int minor) {
    ulie::ops::GpuProps p;
    p.name = "fake";
    p.cc_major = major;
    p.cc_minor = minor;
    p.warp_size = 32;
    p.multiprocessors = 40;
    p.mem_total = uint64_t{16} << 30;
    p.mem_free = uint64_t{15} << 30;
    p.smem_per_block = 99 * 1024;
    p.driver_version = 13000;
    p.runtime_version = 13050;
    p.code_for_device = true;
    return ulie::ops::gpu_device_caps(ulie::ops::DeviceKind::kCuda, p);
}

// Caps of a fake AMD GPU with this gcnArchName and reported warp size.
inline ulie::ops::DeviceCaps fake_hip_caps(std::string arch, uint32_t warp_size) {
    ulie::ops::GpuProps p;
    p.name = "fake";
    p.gcn_arch_name = std::move(arch);
    p.warp_size = warp_size;
    p.multiprocessors = 60;
    p.mem_total = uint64_t{64} << 30;
    p.smem_per_block = 64 * 1024;
    p.code_for_device = true;
    return ulie::ops::gpu_device_caps(ulie::ops::DeviceKind::kHip, p);
}

}  // namespace ulie_test
