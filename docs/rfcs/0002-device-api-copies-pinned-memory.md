# RFC-0002: Device API v2: copies, pinned host memory, stream waits

| Field | Value |
|---|---|
| State | Implemented |
| Author | Santhosh (drafted with an AI coding agent during T20) |
| Created | 2026-12-09 |
| Last updated | 2026-12-09 |
| Target release | v0.1.0 |
| Affects | ops (`src/ops/device.{h,cpp}`), backends/cpu, backends/cuda (and HIP), test fakes |
| Changes decisions | none (adds what [design README](../design/README.md) section 4 lists as "not built yet"); bumps `kDeviceApiVersion` 1 -> 2 |
| Pull request / tracking issue | Issue #28; T20 branch `feat/T20-cuda-hip-base` |

## Summary

The `Device` interface can allocate memory but cannot move data into or out of it. This RFC adds
host-to-device and device-to-host copies on a stream, page-locked (pinned) host buffers for fast
asynchronous copies, and a stream that waits on an event. `kv_layout()` is left to T23, where
the paged KV kernels need it.

## Motivation

T21 (vendor GEMM and the CPU-twin grid harness) must upload inputs, run a GPU op and read the
output back. T25 must upload weights. Today each would call `cudaMemcpy` directly, which is only
allowed in `src/backends/` (D31), so the engine and the harness cannot do it. D29 (graph-safe
forward) also needs a pinned staging ring and copies on a separate copy stream that the compute
stream waits for.

### Goals
- Copies in both directions, synchronous or queued on a stream, for any `Device`.
- Pinned host buffers, freed through the same RAII `Buffer`.
- A stream that waits on an event recorded on another stream (copy stream -> compute stream).

### Non-goals
- Device-to-device and peer copies (multi-GPU is v0.5, T59).
- `kv_layout()` (T23), memory pools or arenas inside the device (the KV pool and weights are
  allocated once at start-up, so plain `cudaMalloc` is enough for v0.1).
- Graph capture (v0.2).

## Proposal

New members of `ops::Device` (pure virtual unless noted):

```cpp
// Page-locked host memory (cudaMallocHost / hipHostMalloc). CPU device: plain aligned memory.
// kResourceExhausted when the OS refuses to pin that much.
virtual Result<Buffer> alloc_host(size_t bytes) = 0;

// Copies `bytes` between host memory and a device Buffer of this device, at `offset` inside it.
// stream == nullptr: returns when the copy is done. Otherwise queued on `stream`; the host
// memory must stay valid (and should be pinned) until the stream reaches that point.
// kOutOfRange when offset + bytes passes the buffer end; kInvalidArgument for a buffer of
// another device.
virtual Status copy_to_device(Buffer& dst, size_t offset, const void* src, size_t bytes,
                              Stream* stream) = 0;
virtual Status copy_to_host(void* dst, const Buffer& src, size_t offset, size_t bytes,
                            Stream* stream) = 0;
```

New member of `ops::Stream`:

```cpp
// Work queued on this stream after the call waits until `event` is complete. CPU: no-op.
virtual Status wait(Event& event) = 0;
```

`Buffer` gains `bool host_pinned() const` so `reset()` frees pinned memory through a new
protected `Device::release_host(void*, size_t)`; `memory_stats()` reports pinned bytes in a new
`MemoryStats::pinned` field.

## Design details

- CPU device: `alloc_host` is `alloc`; copies are `memcpy` (streams run at once on the CPU).
- GPU device: `cudaMallocHost` / `cudaFreeHost`; `cudaMemcpyAsync` on the stream's handle, or
  `cudaMemcpy` when `stream` is null; `cudaStreamWaitEvent`. Errors go through the T20 error
  classes (`gpu_errors.h`): out of memory -> `kResourceExhausted`, sticky -> `kDeviceError` and
  `last_error()`.
- Threading: unchanged. All calls come from the engine thread (D28), except `memory_stats()`.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | CPU, CUDA, HIP |
| What is the fallback on a device without that capability? | Every device can copy; pinning that fails returns `kResourceExhausted` and the caller may fall back to pageable memory with a log line |
| Any vendor calls? Only in `src/backends/`? | Yes, only in `src/backends/cuda/gpu_device.cu` through `vendor.h` |
| Any warp-size or lane-mask assumptions? | None |
| Windows, macOS, arm64 concerns? | None new; pinned memory limits differ per OS and are reported, not assumed |

## Test plan

| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `CpuDevice.CopiesRoundTrip`, `.CopyOutOfRangeFails` | unit | spec (bytes equal) | CPU CI |
| `GpuDevice.CopiesRoundTripSyncAndAsync` (pinned and pageable host memory) | unit | spec | A4000 |
| `GpuDevice.ComputeStreamWaitsForCopyStream` (a kernel on stream B reads what stream A copied, after `B.wait(event)`) | unit | spec | A4000 |
| `GpuDevice.PinnedBytesAreCounted` | unit | spec | A4000 |
| FakeDevice updated; the registry tests unchanged | unit | existing | CPU CI |

- Golden fixtures or tolerance changes needed? No.
- `ulie selftest` (T28) will use these copies for its round-trip check.

## Rollout and compatibility

Internal C++ interface only; no config key, no API or file format change. `kDeviceApiVersion`
goes from 1 to 2. Revert = revert the commit.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Async copy from pageable memory | Silently synchronous on CUDA, slower than expected | Documented; the staging ring (D29) uses `alloc_host` |
| Host memory freed before the stream reaches the copy | Corrupt data | Contract in the comment; tests synchronize; the staging ring tracks events |
| Too much pinned memory | OS slows down | Pinned bytes are counted in `memory_stats()`; the ring has a fixed size |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| Do nothing; let callers use vendor calls | No interface change | Breaks D31: engine and harness are outside `src/backends/` |
| A separate `Copier` object per backend | Smaller `Device` | A second interface to fake in tests for no gain |
| **Copies and pinned memory on `Device`** | One place, same RAII `Buffer`, same as llama.cpp's backend buffer copies | `Device` grows by three calls |

## Prior art

llama.cpp `ggml_backend_tensor_set/get` and `ggml_backend_buffer_type_alloc_buffer` with a host
buffer type for pinned memory; PyTorch `tensor.pin_memory()` with `non_blocking=True` copies and
`stream.wait_event()`; vLLM's pinned CPU swap space. ULIE copies the shape (copy calls on the
device, pinned memory as a buffer kind) and keeps it to raw bytes.

## Unresolved questions
- None blocking. The staging ring itself (sizes, number of slots) is decided in T25.

## Decision

| Field | Value |
|---|---|
| Outcome | Accepted |
| Date | 2026-12-09 |
| Reason | T21 and the engine cannot move data to or from a GPU without it, and vendor calls must stay in `src/backends/` (D31) |
| Recorded as | Issue #28; `kDeviceApiVersion` 2 |

## History
| Date | Change |
|---|---|
| 2026-12-09 | Draft opened in Review |
| 2026-12-09 | Accepted by Santhosh; implemented on `feat/T20-cuda-hip-base`. As built, the range and owner checks live once in `ops::Device` (non-virtual `copy_to_device` / `copy_to_host`) and backends implement protected `copy_in` / `copy_out`; `GpuStream::wait` takes only events of the GPU backend |
