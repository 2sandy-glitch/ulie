// SPDX-License-Identifier: Apache-2.0
// models/gpu/gpu_llama_model.h: GpuLlamaModel, the FP32 forward pass of a Llama-layout model
// (Qwen3, Qwen2/2.5, Llama 3) on one GPU (T25). The same operations in the same order as the CPU
// reference (models/cpu/decoder_layer.cpp), each one a GPU op of backends/cuda/gpu_ops.h, so this
// file holds no vendor code (D31) and builds for CUDA and HIP alike.
//
// Memory is taken once, at create(): the weights, the paged KV pool, the step workspace for
// limits.max_tokens tokens, and one block of step inputs at fixed device addresses (D29) that a
// single host-to-device copy from pinned memory fills each step. A step allocates nothing.
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "gpu_ops.h"  // backends/cuda: the vendor-neutral GPU ops
#include "models/cpu/decoder_layer.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "ops/device.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::gpu {

// The sizes every step must fit in; they fix the device memory taken at create().
struct GpuModelLimits {
    std::size_t max_tokens = 0;          // tokens per step (the scheduler's token budget)
    std::size_t max_seqs = 0;            // sequences per step, so logit rows per step
    std::size_t max_blocks_per_seq = 0;  // longest page-table row
    std::size_t num_blocks = 0;          // the paged KV pool, every layer
    std::size_t block_size = 0;          // tokens per KV block
};

class GpuLlamaModel {
public:
    // Copies the weights of `host` (already validated and widened to FP32) to `device` and takes
    // the KV pool and step buffers. `host` may be destroyed afterwards; `device` must outlive the
    // model. GEMM goes through the vendor BLAS when it loaded, else ULIE's generic kernel (logged).
    // Errors: kInvalidArgument (a zero limit, head_dim over ulie::gpu::kMaxPagedHeadDim), the
    // device's allocation and copy errors (kResourceExhausted when the GPU memory is too small).
    static Result<std::unique_ptr<GpuLlamaModel>> create(const cpu::LlamaCpuModel& host,
                                                         ops::Device& device,
                                                         const GpuModelLimits& limits,
                                                         Logger* logger);

    GpuLlamaModel(const GpuLlamaModel&) = delete;
    GpuLlamaModel& operator=(const GpuLlamaModel&) = delete;
    GpuLlamaModel(GpuLlamaModel&&) = delete;
    GpuLlamaModel& operator=(GpuLlamaModel&&) = delete;
    ~GpuLlamaModel();

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

    [[nodiscard]] const GpuModelLimits& limits() const noexcept { return limits_; }

    // "vendor" (cuBLAS / hipBLAS) or "generic".
    [[nodiscard]] std::string_view gemm_name() const noexcept {
        return vendor_gemm_ ? "vendor" : "generic";
    }

    [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }

    [[nodiscard]] std::size_t kv_bytes() const noexcept { return kv_bytes_; }

    // The same contract as cpu::LlamaCpuModel::forward_paged, with the KV pool inside the model:
    // writes every token's keys and values, runs paged attention through the page table and
    // writes the logits of batch.logit_tokens to `logits` (host memory, [logit_tokens, vocab]).
    // Waits for the GPU before returning. `trace` (optional, slow: copies to the host) sees the
    // embedding, every layer output and the final norm of all tokens.
    // Errors: kInvalidArgument (empty or mismatched batch, over the limits, wrong logits size),
    // kOutOfRange (a token id outside the vocabulary, a position past the sequence's blocks, a bad
    // block id or row, a logit token outside the batch), device errors from the ops.
    Status forward_paged(const cpu::PagedBatch& batch, std::span<float> logits,
                         const cpu::TraceFn* trace = nullptr);

private:
    GpuLlamaModel(ModelConfig config, cpu::LayerShape shape, ops::Device& device,
                  const GpuModelLimits& limits);

    // Byte offsets of the step inputs inside the staging block (host) and its device twin.
    struct InputLayout {
        std::size_t ids = 0;
        std::size_t positions = 0;
        std::size_t token_seq = 0;
        std::size_t logit_tokens = 0;
        std::size_t indptr = 0;
        std::size_t indices = 0;
        std::size_t slots = 0;
        std::size_t tiles = 0;
        std::size_t counters = 0;  // unsigned[3]: bad ids, bad slots, bad tokens
        std::size_t total = 0;
    };

    Status upload_weights(const cpu::LlamaCpuModel& host);
    Status allocate_step_buffers();
    Result<const float*> upload(const float* host, std::size_t floats);
    Result<float*> alloc_floats(std::size_t floats);
    Status stage_inputs(const cpu::PagedBatch& batch, std::size_t& n_tiles);
    Status linear(const float* x, std::size_t rows, std::size_t in, const float* weight,
                  const float* bias, std::size_t out, float* y);
    Status layer_forward(std::size_t layer, std::size_t n, std::size_t n_seqs, std::size_t n_tiles);
    Status trace_hidden(const cpu::TraceFn* trace, cpu::TracePoint point, int layer, std::size_t n);

    template <typename T>
    T* device_input(std::size_t offset) const {
        return reinterpret_cast<T*>(static_cast<std::byte*>(inputs_.data()) + offset);
    }

    template <typename T>
    T* host_input(std::size_t offset) const {
        return reinterpret_cast<T*>(static_cast<std::byte*>(staging_.data()) + offset);
    }

    ModelConfig config_;
    cpu::LayerShape shape_;
    ops::Device* device_;
    GpuModelLimits limits_;
    std::unique_ptr<ops::Stream> stream_;
    bool vendor_gemm_ = false;

    // Device copies of the weights; the pointers below point into them. Layer pointers reuse the
    // host struct (cpu::LayerWeights) with device addresses.
    std::vector<ops::Buffer> buffers_;
    std::vector<cpu::LayerWeights> layers_;
    const float* embed_ = nullptr;
    const float* final_norm_ = nullptr;
    const float* lm_head_ = nullptr;
    const float* inv_freq_ = nullptr;
    std::size_t weight_bytes_ = 0;

    std::vector<ulie::gpu::PagedKvView> kv_;  // one per layer
    std::size_t kv_bytes_ = 0;

    // Workspace for limits_.max_tokens tokens.
    std::size_t hidden_buffer_ = 0;  // index in buffers_ of hidden_
    std::size_t logits_buffer_ = 0;  // index in buffers_ of logits_
    float* hidden_ = nullptr;
    float* normed_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* attn_ = nullptr;
    float* proj_ = nullptr;
    float* gate_ = nullptr;
    float* up_ = nullptr;
    float* picked_ = nullptr;      // [max_seqs, hidden]: the rows whose logits are wanted
    float* logits_ = nullptr;      // [max_seqs, vocab]
    int32_t* zero_ids_ = nullptr;  // [max_tokens] zeros: a bias is copied into each output row
                                   // with the embedding op (row 0 of a one-row table)

    InputLayout layout_;
    ops::Buffer inputs_;             // device
    ops::Buffer staging_;            // pinned host, the same layout
    ops::Buffer host_logits_;        // pinned host, [max_seqs, vocab] then the counters
    std::size_t host_counters_ = 0;  // byte offset of the counters in host_logits_
    std::vector<float> trace_rows_;
};

}  // namespace ulie::models::gpu
