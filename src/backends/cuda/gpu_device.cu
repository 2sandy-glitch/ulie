// SPDX-License-Identifier: Apache-2.0
// gpu_device.cu: GpuDevice, the CUDA (or HIP, through vendor.h) implementation of ops::Device:
// discovery and caps, device memory, streams, events, sticky errors. One source, two builds (D31).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gpu_device.h"
#include "gpu_errors.h"
#include "ops/device.h"
#include "ops/device_registry.h"
#include "ops/gpu_arch_caps.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

#if defined(ULIE_HIP)
constexpr ops::DeviceKind kKind = ops::DeviceKind::kHip;
constexpr const char* kIdPrefix = "hip:";
#else
constexpr ops::DeviceKind kKind = ops::DeviceKind::kCuda;
constexpr const char* kIdPrefix = "cuda:";
#endif

// An empty kernel: cudaFuncGetAttributes on it tells whether this binary has an image (or PTX)
// the device can run.
__global__ void probe_kernel() {
}

class GpuDevice;

class GpuStream final : public ops::Stream {
public:
    GpuStream(GpuDevice* device, cudaStream_t stream) : device_(device), stream_(stream) {}

    ~GpuStream() override { static_cast<void>(cudaStreamDestroy(stream_)); }

    GpuStream(const GpuStream&) = delete;
    GpuStream& operator=(const GpuStream&) = delete;
    GpuStream(GpuStream&&) = delete;
    GpuStream& operator=(GpuStream&&) = delete;

    Status synchronize() override;
    Status wait(ops::Event& event) override;

    [[nodiscard]] void* native_handle() const noexcept override {
        return static_cast<void*>(stream_);
    }

private:
    GpuDevice* device_;
    cudaStream_t stream_;
};

class GpuEvent final : public ops::Event {
public:
    GpuEvent(GpuDevice* device, cudaEvent_t event) : device_(device), event_(event) {}

    ~GpuEvent() override { static_cast<void>(cudaEventDestroy(event_)); }

    GpuEvent(const GpuEvent&) = delete;
    GpuEvent& operator=(const GpuEvent&) = delete;
    GpuEvent(GpuEvent&&) = delete;
    GpuEvent& operator=(GpuEvent&&) = delete;

    Status record(ops::Stream& stream) override;
    Status synchronize() override;
    Result<bool> query() override;

    [[nodiscard]] cudaEvent_t handle() const noexcept { return event_; }

private:
    GpuDevice* device_;
    cudaEvent_t event_;
};

class GpuDevice final : public ops::Device {
public:
    GpuDevice(int ordinal, ops::DeviceCaps caps)
        : Device(kIdPrefix + std::to_string(ordinal), std::move(caps)), ordinal_(ordinal) {}

    Result<ops::Buffer> alloc(size_t bytes) override {
        if (bytes == 0) {
            return Status::invalid_argument(id() + ": alloc of 0 bytes");
        }
        ULIE_RETURN_IF_ERROR(
            check(static_cast<cudaError_t>(use_device(ordinal_)), "cudaSetDevice"));
        void* data = nullptr;
        const cudaError_t e = cudaMalloc(&data, bytes);
        if (e == cudaErrorMemoryAllocation) {
            static_cast<void>(cudaGetLastError());
            return Status::resource_exhausted(id() + ": device alloc of " + std::to_string(bytes) +
                                              " bytes failed (out of memory)");
        }
        ULIE_RETURN_IF_ERROR(check(e, "cudaMalloc"));
        allocated_ += bytes;
        return ops::Buffer(this, data, bytes);
    }

    Result<ops::Buffer> alloc_host(size_t bytes) override {
        if (bytes == 0) {
            return Status::invalid_argument(id() + ": alloc_host of 0 bytes");
        }
        ULIE_RETURN_IF_ERROR(
            check(static_cast<cudaError_t>(use_device(ordinal_)), "cudaSetDevice"));
        void* data = nullptr;
        ULIE_RETURN_IF_ERROR(check(cudaMallocHost(&data, bytes), "cudaMallocHost"));
        pinned_ += bytes;
        return ops::Buffer(this, data, bytes, /*host_pinned=*/true);
    }

    Result<std::unique_ptr<ops::Stream>> create_stream() override {
        ULIE_RETURN_IF_ERROR(
            check(static_cast<cudaError_t>(use_device(ordinal_)), "cudaSetDevice"));
        cudaStream_t stream = nullptr;
        ULIE_RETURN_IF_ERROR(
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate"));
        return std::unique_ptr<ops::Stream>(std::make_unique<GpuStream>(this, stream));
    }

    Result<std::unique_ptr<ops::Event>> create_event() override {
        ULIE_RETURN_IF_ERROR(
            check(static_cast<cudaError_t>(use_device(ordinal_)), "cudaSetDevice"));
        cudaEvent_t event = nullptr;
        ULIE_RETURN_IF_ERROR(
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate"));
        return std::unique_ptr<ops::Event>(std::make_unique<GpuEvent>(this, event));
    }

    [[nodiscard]] ops::MemoryStats memory_stats() const override {
        ops::MemoryStats m;
        m.total = caps().mem_total;
        m.allocated = allocated_;
        m.pinned = pinned_;
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (static_cast<cudaError_t>(use_device(ordinal_)) == cudaSuccess &&
            cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            m.free = free_bytes;
            m.total = total_bytes;
        } else {
            static_cast<void>(cudaGetLastError());
        }
        return m;
    }

    [[nodiscard]] int ordinal() const noexcept { return ordinal_; }

    [[nodiscard]] Status last_error() const override {
        const std::scoped_lock lock(mutex_);
        return sticky_;
    }

    // OK for success and not-ready; else a Status coded by the error class (gpu_errors.h) and
    // naming the call. A sticky error is remembered for last_error().
    Status check(cudaError_t e, const char* call) {
        if (e == cudaSuccess) {
            return {};
        }
        const GpuErrorClass c = classify(e);
        if (c == GpuErrorClass::kNotReady) {
            static_cast<void>(cudaGetLastError());
            return {};
        }
        Status status = to_status(e, id() + ": " + call);
        if (c == GpuErrorClass::kSticky) {
            const std::scoped_lock lock(mutex_);
            if (sticky_.ok()) {
                sticky_ = status;
            }
        } else {
            static_cast<void>(cudaGetLastError());  // clear a non-sticky error
        }
        return status;
    }

protected:
    void release(void* data, size_t size) noexcept override {
        if (static_cast<cudaError_t>(use_device(ordinal_)) == cudaSuccess) {
            static_cast<void>(cudaFree(data));
        }
        allocated_ -= size;
    }

    void release_host(void* data, size_t size) noexcept override {
        static_cast<void>(cudaFreeHost(data));
        pinned_ -= size;
    }

    Status copy_in(void* device_ptr, const void* host_ptr, size_t bytes,
                   ops::Stream* stream) override {
        return copy(device_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, stream);
    }

    Status copy_out(void* host_ptr, const void* device_ptr, size_t bytes,
                    ops::Stream* stream) override {
        return copy(host_ptr, device_ptr, bytes, cudaMemcpyDeviceToHost, stream);
    }

private:
    // Without a stream: done on return. Else queued on it (truly async only from pinned memory).
    Status copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                ops::Stream* stream) {
        ULIE_RETURN_IF_ERROR(
            check(static_cast<cudaError_t>(use_device(ordinal_)), "cudaSetDevice"));
        if (stream == nullptr) {
            // Not cudaMemcpy: from pageable memory it may return once the data is in the driver's
            // staging buffer, before it reaches the device, and ULIE's non-blocking streams do not
            // wait for it. Queue on the default stream and wait for that stream instead.
            ULIE_RETURN_IF_ERROR(
                check(cudaMemcpyAsync(dst, src, bytes, kind, nullptr), "cudaMemcpyAsync"));
            return check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        }
        auto* s = static_cast<cudaStream_t>(stream->native_handle());
        return check(cudaMemcpyAsync(dst, src, bytes, kind, s), "cudaMemcpyAsync");
    }

    int ordinal_;
    std::atomic<uint64_t> allocated_{0};
    std::atomic<uint64_t> pinned_{0};
    mutable std::mutex mutex_;
    Status sticky_;  // guarded by mutex_
};

Status GpuStream::synchronize() {
    return device_->check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
}

Status GpuStream::wait(ops::Event& event) {
    auto* gpu_event = dynamic_cast<GpuEvent*>(&event);
    if (gpu_event == nullptr) {
        return Status::invalid_argument("stream wait on an event of another backend");
    }
    return device_->check(cudaStreamWaitEvent(stream_, gpu_event->handle(), 0),
                          "cudaStreamWaitEvent");
}

Status GpuEvent::record(ops::Stream& stream) {
    return device_->check(
        cudaEventRecord(event_, static_cast<cudaStream_t>(stream.native_handle())),
        "cudaEventRecord");
}

Status GpuEvent::synchronize() {
    return device_->check(cudaEventSynchronize(event_), "cudaEventSynchronize");
}

Result<bool> GpuEvent::query() {
    const cudaError_t e = cudaEventQuery(event_);
    if (e == cudaErrorNotReady) {
        static_cast<void>(cudaGetLastError());
        return false;
    }
    ULIE_RETURN_IF_ERROR(device_->check(e, "cudaEventQuery"));
    return true;
}

// Reads one device's properties. Errors on the way leave fields at 0 rather than fail.
ops::GpuProps read_props(int ordinal, int driver_version, int runtime_version) {
    ops::GpuProps p;
    p.driver_version = driver_version;
    p.runtime_version = runtime_version;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, ordinal) == cudaSuccess) {
        p.name = prop.name;
        p.cc_major = prop.major;
        p.cc_minor = prop.minor;
#if defined(ULIE_HIP)
        p.gcn_arch_name = prop.gcnArchName;
        p.smem_per_block = prop.sharedMemPerBlock;
#else
        p.smem_per_block = prop.sharedMemPerBlockOptin;
#endif
        p.warp_size = static_cast<uint32_t>(prop.warpSize);
        p.multiprocessors = static_cast<uint32_t>(prop.multiProcessorCount);
        p.mem_total = prop.totalGlobalMem;
    }
    if (static_cast<cudaError_t>(use_device(ordinal)) == cudaSuccess) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            p.mem_free = free_bytes;
            p.mem_total = total_bytes;
        }
        cudaFuncAttributes attr{};
        p.code_for_device = cudaFuncGetAttributes(
                                &attr, reinterpret_cast<const void*>(&probe_kernel)) == cudaSuccess;
    }
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), ordinal) == cudaSuccess) {
        p.pci_bus_id = bus;
    }
    static_cast<void>(cudaGetLastError());
    return p;
}

Result<ops::ProbeResult> probe() {
    ops::ProbeResult result;
    int runtime_version = 0;
    static_cast<void>(cudaRuntimeGetVersion(&runtime_version));
    int driver_version = 0;
    static_cast<void>(cudaDriverGetVersion(&driver_version));
    const std::string runtime = ops::format_gpu_version(kKind, runtime_version);

    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    static_cast<void>(cudaGetLastError());
    if (e == cudaErrorInsufficientDriver) {
        result.note =
            std::string("no " ULIE_VENDOR_NAME " driver found, or it is older than the ") +
            ULIE_BACKEND_NAME + " " + runtime + " runtime this binary was built with (" +
            error_text(e) + ")";
        return result;
    }
    if (e == cudaErrorNoDevice) {
        result.note =
            std::string("the " ULIE_VENDOR_NAME " driver reports no GPU (") + error_text(e) + ")";
        return result;
    }
    if (e != cudaSuccess) {
        return Status::device_error(std::string(ULIE_BACKEND_NAME) +
                                    " cudaGetDeviceCount failed: " + error_text(e));
    }
    if (count == 0) {
        result.note = "the " ULIE_VENDOR_NAME " driver reports no GPU";
    }
    for (int i = 0; i < count; ++i) {
        result.devices.push_back(std::make_unique<GpuDevice>(
            i, ops::gpu_device_caps(kKind, read_props(i, driver_version, runtime_version))));
    }
    return result;
}

}  // namespace

int use_device(int ordinal) noexcept {
    static thread_local int current = -1;
    if (ordinal == current) {
        return 0;
    }
    const cudaError_t e = cudaSetDevice(ordinal);
    if (e == cudaSuccess) {
        current = ordinal;
    }
    return static_cast<int>(e);
}

int device_ordinal(const ops::Device& device) noexcept {
    const auto* gpu = dynamic_cast<const GpuDevice*>(&device);
    return gpu != nullptr ? gpu->ordinal() : -1;
}

ops::DeviceProbe device_probe() noexcept {
#if defined(ULIE_HIP)
    return {.backend = "hip", .probe = probe};
#else
    return {.backend = "cuda", .probe = probe};
#endif
}

}  // namespace ulie::gpu
