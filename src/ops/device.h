// SPDX-License-Identifier: Apache-2.0
// ops/device.h: layer 1 of the backend contract (ADR-0005): Device, DeviceCaps, Buffer, Stream,
// Event, MemoryStats. Vendor-neutral (D31): backends implement it under src/backends/.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "ops/simd_level.h"
#include "ulie/status.h"

namespace ulie::ops {

// Bumped when the Device interface changes in a way a backend must follow (ADR-0005).
inline constexpr int kDeviceApiVersion = 2;  // 2: copies, pinned host, Stream::wait (RFC-0002)

enum class DeviceKind : uint8_t {
    kCpu = 0,
    kCuda = 1,
    kHip = 2,
};

// "cpu", "cuda", "hip"; "unknown" for other values.
std::string_view device_kind_name(DeviceKind kind) noexcept;

// What a device can do, filled once by its backend at start-up (docs/design/README.md section
// 4.2). Nothing in ULIE reads a device or product name to decide behaviour; it reads these fields.
// Integer fields are 0 and strings empty when the backend could not read them.
struct DeviceCaps {
    DeviceKind kind = DeviceKind::kCpu;
    std::string vendor;  // "NVIDIA", "AMD"; CPU: "" (not read yet)
    std::string name;    // the device or CPU model name, for people only
    std::string arch;    // "sm_86", "gfx1100" (without the :feature suffixes), "x86-64", "arm64"
    std::string family;  // "Ampere", "RDNA3", "CDNA3"; "" when the arch table has no row
    int cc_major = 0;    // CUDA compute capability (HIP: the major/minor the runtime reports)
    int cc_minor = 0;
    uint32_t warp_size = 1;        // threads per warp or wavefront; 1 on CPU
    uint32_t compute_units = 0;    // SMs (NVIDIA), CUs (AMD), logical threads (CPU)
    uint64_t mem_total = 0;        // bytes of device memory (RAM on CPU)
    uint64_t mem_free = 0;         // bytes free when caps were read
    uint64_t smem_per_block = 0;   // largest shared memory per block in bytes; 0 on CPU
    bool fp16 = false;             // FP16 arithmetic (CPU: F16C or NEON conversions)
    bool bf16 = false;             // BF16 arithmetic
    bool int8_dot = false;         // INT8 dot product (dp4a / sdot / v_dot4)
    bool fp8 = false;              // FP8 (E4M3/E5M2) matrix maths
    bool tensor_cores = false;     // matrix units: tensor cores, MFMA or WMMA
    bool ulie_target = false;      // the arch is in ULIE's target list (D23); CPU: always true
    bool code_for_device = false;  // this binary holds code that runs on it; CPU: always true
    bool warp_matches = true;      // warp_size equals the ULIE_WARP compiled for this arch
    SimdSet simd;                  // CPU: levels it can run; GPU: scalar only
    std::string cpu_features;      // CPU: "avx,avx2,fma,f16c"; GPU: ""
    std::string driver_version;    // "13.0"; CPU: ""
    std::string runtime_version;   // the runtime this binary was built with; CPU: ""
    std::string pci_bus_id;        // "0000:01:00.0"; CPU: ""
    std::string note;              // why the device may not be usable (warp mismatch, ...)
};

// Memory as seen by one device.
struct MemoryStats {
    uint64_t total = 0;      // bytes
    uint64_t free = 0;       // bytes free now, as the OS or driver reports it
    uint64_t allocated = 0;  // bytes held by live device Buffers of this device
    uint64_t pinned = 0;     // bytes held by live pinned host Buffers (alloc_host)
};

class Device;

// Memory owned by one Buffer (RAII, move-only): device memory from Device::alloc, or pinned host
// memory from Device::alloc_host (host_pinned()). Freed through its device when destroyed; the
// device must outlive its buffers.
class Buffer {
public:
    Buffer() noexcept = default;

    Buffer(Device* device, void* data, size_t size, bool host_pinned = false) noexcept
        : device_(device), data_(data), size_(size), host_pinned_(host_pinned) {}

    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return data_; }

    [[nodiscard]] size_t size() const noexcept { return size_; }

    [[nodiscard]] Device* device() const noexcept { return device_; }

    // True for host memory from alloc_host: the CPU reads and writes it directly.
    [[nodiscard]] bool host_pinned() const noexcept { return host_pinned_; }

    [[nodiscard]] bool empty() const noexcept { return data_ == nullptr; }

    // Frees now; the Buffer becomes empty.
    void reset() noexcept;

private:
    Device* device_ = nullptr;
    void* data_ = nullptr;
    size_t size_ = 0;
    bool host_pinned_ = false;
};

class Event;

// An ordered queue of device work. On the CPU work runs at once, so synchronize() returns at once.
class Stream {
public:
    Stream() = default;
    virtual ~Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&&) = delete;
    Stream& operator=(Stream&&) = delete;

    // Waits until all work queued so far is done.
    virtual Status synchronize() = 0;

    // Work queued on this stream after the call starts only when `event` is complete (a compute
    // stream waiting for a copy stream, D29). The host does not block. CPU: nothing to wait for.
    virtual Status wait(Event& event) = 0;

    // The vendor handle (cudaStream_t, hipStream_t) for backend code; nullptr on the CPU.
    [[nodiscard]] virtual void* native_handle() const noexcept = 0;
};

// A marker in a stream. On the CPU it is complete as soon as it is recorded.
class Event {
public:
    Event() = default;
    virtual ~Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&&) = delete;
    Event& operator=(Event&&) = delete;

    // Marks the current end of `stream`.
    virtual Status record(Stream& stream) = 0;

    // Waits until the recorded work is done.
    virtual Status synchronize() = 0;

    // True when the recorded work is done (or nothing was recorded).
    [[nodiscard]] virtual Result<bool> query() = 0;
};

// One compute device. Created by a backend's probe (device_registry.h), never copied.
class Device {
public:
    Device(std::string id, DeviceCaps caps) : id_(std::move(id)), caps_(std::move(caps)) {}

    virtual ~Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;

    // "cpu", "cuda:0", "hip:1": the --device spelling.
    [[nodiscard]] const std::string& id() const noexcept { return id_; }

    [[nodiscard]] DeviceKind kind() const noexcept { return caps_.kind; }

    [[nodiscard]] const DeviceCaps& caps() const noexcept { return caps_; }

    // Device memory. kResourceExhausted when it does not fit; kInvalidArgument for 0 bytes.
    virtual Result<Buffer> alloc(size_t bytes) = 0;

    // Page-locked host memory for fast, asynchronous copies (CPU device: plain aligned memory).
    // kResourceExhausted when the OS will not pin that much; kInvalidArgument for 0 bytes.
    virtual Result<Buffer> alloc_host(size_t bytes) = 0;

    // Copies `bytes` from host memory into the device Buffer `dst` of this device, at `offset`.
    // stream == nullptr: returns when the copy is done. Otherwise queued on `stream`: `src` must
    // stay valid until the stream reaches the copy (use pinned memory for a real overlap).
    // kInvalidArgument for a buffer of another device or a pinned host buffer; kOutOfRange when
    // offset + bytes passes the end. 0 bytes is a no-op.
    Status copy_to_device(Buffer& dst, size_t offset, const void* src, size_t bytes,
                          Stream* stream);

    // The reverse: `bytes` from the device Buffer `src` at `offset` into host memory `dst`.
    Status copy_to_host(void* dst, const Buffer& src, size_t offset, size_t bytes, Stream* stream);

    virtual Result<std::unique_ptr<Stream>> create_stream() = 0;
    virtual Result<std::unique_ptr<Event>> create_event() = 0;

    // Total and free now, plus what live Buffers hold.
    [[nodiscard]] virtual MemoryStats memory_stats() const = 0;

    // The first sticky error (illegal address, ECC) seen on this device; OK when none. A sticky
    // error means the device cannot be used again in this process.
    [[nodiscard]] virtual Status last_error() const = 0;

protected:
    friend class Buffer;
    // Frees memory from alloc(). Called only by Buffer.
    virtual void release(void* data, size_t size) noexcept = 0;

    // Frees memory from alloc_host(). Called only by Buffer.
    virtual void release_host(void* data, size_t size) noexcept = 0;

    // The copies behind copy_to_device / copy_to_host, after the checks: device_ptr points
    // inside a device buffer of this device; host_ptr is any host memory.
    virtual Status copy_in(void* device_ptr, const void* host_ptr, size_t bytes,
                           Stream* stream) = 0;
    virtual Status copy_out(void* host_ptr, const void* device_ptr, size_t bytes,
                            Stream* stream) = 0;

private:
    std::string id_;
    DeviceCaps caps_;
};

}  // namespace ulie::ops
