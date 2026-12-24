// SPDX-License-Identifier: Apache-2.0
// gpu_graph.cu: StepGraph over CUDA or HIP graphs (ST1). One source, two builds (D31).

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_graph.h"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

class CapturedGraph final : public StepGraph {
public:
    CapturedGraph(int ordinal, std::string id, cudaGraph_t graph)
        : ordinal_(ordinal), id_(std::move(id)), graph_(graph) {}

    ~CapturedGraph() override {
        static_cast<void>(use_device(ordinal_));
        if (exec_ != nullptr) {
            static_cast<void>(cudaGraphExecDestroy(exec_));
        }
        static_cast<void>(cudaGraphDestroy(graph_));
    }

    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&&) = delete;
    CapturedGraph& operator=(CapturedGraph&&) = delete;

    Status instantiate() {
        ULIE_RETURN_IF_ERROR(
            to_status(cudaGraphGetNodes(graph_, nullptr, &nodes_), id_ + ": cudaGraphGetNodes"));
        return to_status(cudaGraphInstantiateWithFlags(&exec_, graph_, 0),
                         id_ + ": cudaGraphInstantiateWithFlags");
    }

    Status launch(ops::Stream& stream) override {
        ULIE_RETURN_IF_ERROR(
            to_status(static_cast<cudaError_t>(use_device(ordinal_)), id_ + ": cudaSetDevice"));
        return to_status(cudaGraphLaunch(exec_, static_cast<cudaStream_t>(stream.native_handle())),
                         id_ + ": cudaGraphLaunch");
    }

    [[nodiscard]] std::size_t nodes() const noexcept override { return nodes_; }

private:
    int ordinal_;
    std::string id_;
    cudaGraph_t graph_;  // kept: memory nodes of the vendor BLAS belong to it
    cudaGraphExec_t exec_ = nullptr;
    std::size_t nodes_ = 0;
};

}  // namespace

Result<std::unique_ptr<StepGraph>> capture_graph(ops::Device& device, ops::Stream& stream,
                                                 const std::function<Status()>& queue_work) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": capture_graph needs a GPU device");
    }
    ULIE_RETURN_IF_ERROR(
        to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    auto* s = static_cast<cudaStream_t>(stream.native_handle());
    // Thread-local mode: work of other threads (another engine, a test) cannot break this capture.
    ULIE_RETURN_IF_ERROR(to_status(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal),
                                   device.id() + ": cudaStreamBeginCapture"));
    const Status queued = queue_work();
    // Always end the capture, or the stream stays unusable. A broken capture gives an error, a
    // null graph, or both.
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(s, &graph);
    std::unique_ptr<CapturedGraph> out;
    if (graph != nullptr) {
        out = std::make_unique<CapturedGraph>(ordinal, device.id(), graph);
    }
    static_cast<void>(cudaGetLastError());  // the failure is reported below, not by the next op
    ULIE_RETURN_IF_ERROR(queued);
    ULIE_RETURN_IF_ERROR(to_status(ended, device.id() + ": cudaStreamEndCapture"));
    if (out == nullptr) {
        return Status::internal(device.id() + ": graph capture was invalidated");
    }
    const Status ready = out->instantiate();
    if (!ready.ok()) {
        static_cast<void>(cudaGetLastError());
        return ready;
    }
    return std::unique_ptr<StepGraph>(std::move(out));
}

}  // namespace ulie::gpu
