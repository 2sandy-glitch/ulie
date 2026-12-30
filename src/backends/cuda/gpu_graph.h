// SPDX-License-Identifier: Apache-2.0
// gpu_graph.h: records a run of GPU ops once and replays it with one call (ST1): CUDA or HIP
// graphs through stream capture. No vendor headers here, so models/gpu can use it (D31).
//
// A graph freezes everything the host passes by value: pointers, sizes, grid shapes and scalars.
// What changes from one launch to the next must be read from device memory at a fixed address
// (D29); what cannot (batch size, number of split-KV ranges) needs a graph per value.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>

#include "ops/device.h"
#include "ulie/status.h"

namespace ulie::gpu {

class StepGraph {
public:
    StepGraph() = default;
    virtual ~StepGraph() = default;
    StepGraph(const StepGraph&) = delete;
    StepGraph& operator=(const StepGraph&) = delete;
    StepGraph(StepGraph&&) = delete;
    StepGraph& operator=(StepGraph&&) = delete;

    // Queues the whole graph on `stream`; done when the stream is synchronized. The graph must
    // outlive its queued launches.
    virtual Status launch(ops::Stream& stream) = 0;

    // Kernels, copies and any memory nodes the vendor BLAS added.
    [[nodiscard]] virtual std::size_t nodes() const noexcept = 0;
};

// Calls `queue_work` once with `stream` in capture mode: the ops and copies it queues on `stream`
// are recorded and do not run. `queue_work` must not wait for the stream. On an error (from
// queue_work, or a capture the vendor runtime refused) no graph exists and the stream is back in
// normal mode, so the caller can queue the same work eagerly.
Result<std::unique_ptr<StepGraph>> capture_graph(ops::Device& device, ops::Stream& stream,
                                                 const std::function<Status()>& queue_work);

}  // namespace ulie::gpu
