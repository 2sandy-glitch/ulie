// SPDX-License-Identifier: Apache-2.0
// gpu_device_test.cpp: Device API v2 (RFC-0002) on a real GPU: copies in both directions,
// synchronous and on a stream, from pageable and pinned host memory; a stream waiting for another
// through an event; pinned bytes counted. Skips on machines without a GPU.

#include "gpu_device.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ops/device.h"
#include "ops/device_registry.h"

namespace {

using ulie::ops::Buffer;
using ulie::ops::Device;

// The first GPU of this build, or null when there is none.
std::unique_ptr<Device> first_gpu() {
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return nullptr;
    }
    return std::move(r->devices.front());
}

std::vector<uint32_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint32_t> v(n);
    std::iota(v.begin(), v.end(), seed);
    return v;
}

TEST(GpuDevice, CopiesRoundTripSyncAndOnAStream) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    constexpr size_t kN = size_t{1} << 20;  // 4 MiB of uint32
    constexpr size_t kBytes = kN * sizeof(uint32_t);
    auto buf = dev->alloc(kBytes + 256);
    ASSERT_TRUE(buf.ok()) << buf.status().message();

    // Pageable host memory, no stream.
    const auto in = pattern(kN, 7);
    ASSERT_TRUE(dev->copy_to_device(*buf, 256, in.data(), kBytes, nullptr).ok());
    std::vector<uint32_t> out(kN, 0);
    ASSERT_TRUE(dev->copy_to_host(out.data(), *buf, 256, kBytes, nullptr).ok());
    EXPECT_EQ(in, out);

    // Pinned host memory, on a stream.
    auto up = dev->alloc_host(kBytes);
    auto down = dev->alloc_host(kBytes);
    ASSERT_TRUE(up.ok() && down.ok());
    auto* up_words = static_cast<uint32_t*>(up->data());
    const auto in2 = pattern(kN, 1000);
    std::copy(in2.begin(), in2.end(), up_words);
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    ASSERT_TRUE(dev->copy_to_device(*buf, 0, up->data(), kBytes, stream->get()).ok());
    ASSERT_TRUE(dev->copy_to_host(down->data(), *buf, 0, kBytes, stream->get()).ok());
    ASSERT_TRUE((*stream)->synchronize().ok());
    const auto* down_words = static_cast<const uint32_t*>(down->data());
    EXPECT_TRUE(std::equal(in2.begin(), in2.end(), down_words));
    EXPECT_TRUE(dev->last_error().ok());
}

TEST(GpuDevice, ComputeStreamWaitsForCopyStream) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    // Large enough that the upload is still running when the second stream is given its work.
    constexpr size_t kN = size_t{16} << 20;  // 64 MiB
    constexpr size_t kBytes = kN * sizeof(uint32_t);
    auto buf = dev->alloc(kBytes);
    auto up = dev->alloc_host(kBytes);
    auto down = dev->alloc_host(kBytes);
    ASSERT_TRUE(buf.ok() && up.ok() && down.ok());
    auto* up_words = static_cast<uint32_t*>(up->data());
    std::iota(up_words, up_words + kN, uint32_t{42});
    auto copy_stream = dev->create_stream();
    auto compute_stream = dev->create_stream();
    auto uploaded = dev->create_event();
    ASSERT_TRUE(copy_stream.ok() && compute_stream.ok() && uploaded.ok());

    ASSERT_TRUE(dev->copy_to_device(*buf, 0, up->data(), kBytes, copy_stream->get()).ok());
    ASSERT_TRUE((*uploaded)->record(**copy_stream).ok());
    ASSERT_TRUE((*compute_stream)->wait(**uploaded).ok());
    ASSERT_TRUE(dev->copy_to_host(down->data(), *buf, 0, kBytes, compute_stream->get()).ok());
    ASSERT_TRUE((*compute_stream)->synchronize().ok());

    const auto* down_words = static_cast<const uint32_t*>(down->data());
    EXPECT_TRUE(std::equal(up_words, up_words + kN, down_words));
    auto done = (*uploaded)->query();
    ASSERT_TRUE(done.ok());
    EXPECT_TRUE(*done);
}

TEST(GpuDevice, PinnedBytesAreCountedAndChecksApply) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    const uint64_t before = dev->memory_stats().pinned;
    {
        auto pinned = dev->alloc_host(1 << 20);
        ASSERT_TRUE(pinned.ok());
        EXPECT_TRUE(pinned->host_pinned());
        EXPECT_EQ(dev->memory_stats().pinned, before + (1 << 20));
        uint8_t byte = 0;
        // A pinned host buffer is not a copy target.
        EXPECT_EQ(dev->copy_to_device(*pinned, 0, &byte, 1, nullptr).code(),
                  ulie::ErrorCode::kInvalidArgument);
    }
    EXPECT_EQ(dev->memory_stats().pinned, before);
    auto buf = dev->alloc(16);
    ASSERT_TRUE(buf.ok());
    std::vector<uint8_t> host(32);
    EXPECT_EQ(dev->copy_to_device(*buf, 0, host.data(), 17, nullptr).code(),
              ulie::ErrorCode::kOutOfRange);
    EXPECT_TRUE(dev->last_error().ok());
}

}  // namespace

namespace {

// #130: use_device skips the runtime call when the thread is already on the device, refuses an
// ordinal that does not exist without forgetting the current one, and work still runs after it.
TEST(GpuUseDevice, CachesTheCurrentDeviceAndKeepsItAfterAFailure) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    const int ordinal = ulie::gpu::device_ordinal(*dev);
    ASSERT_GE(ordinal, 0);
    EXPECT_EQ(ulie::gpu::use_device(ordinal), 0);
    EXPECT_EQ(ulie::gpu::use_device(ordinal), 0);  // cached: no runtime call
    EXPECT_NE(ulie::gpu::use_device(4096), 0);      // no such device
    EXPECT_EQ(ulie::gpu::use_device(ordinal), 0);
    auto buf = dev->alloc(64);  // the device is still usable
    ASSERT_TRUE(buf.ok()) << buf.status().to_string();
    const std::vector<float> in(16, 1.5F);
    std::vector<float> out(16, 0.0F);
    ASSERT_TRUE(dev->copy_to_device(*buf, 0, in.data(), 64, nullptr).ok());
    ASSERT_TRUE(dev->copy_to_host(out.data(), *buf, 0, 64, nullptr).ok());
    EXPECT_EQ(out, in);
}

}  // namespace
