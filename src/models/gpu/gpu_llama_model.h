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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu_graph.h"  // backends/cuda: capture and replay of queued ops
#include "gpu_ops.h"    // backends/cuda: the vendor-neutral GPU ops
#include "models/cpu/decoder_layer.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "models/memory_plan_int4.h"
#include "models/pack_q4.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::gpu {

// Decode graphs (ST1): a decode step shape that comes back is captured as a CUDA or HIP graph and
// then replayed with one launch call instead of one per kernel.
enum class DecodeGraphs : std::uint8_t {
    kAuto,           // on with CUDA; off with HIP, where no replay has been tested on a card yet
    kOff,            // every step runs eagerly
    kOn,             // on with either backend
    kBrokenCapture,  // test switch: the captured step waits for its own stream, which capture
                     // forbids, so the fallback to eager steps runs
};

// The decode-graphs setting ("auto", "on" or "off"); kInvalidArgument for another word.
Result<DecodeGraphs> parse_decode_graphs(std::string_view setting);

// The gpu-kv-dtype setting ("f32" or "int8"); kInvalidArgument for another word.
Result<DType> parse_kv_dtype(std::string_view setting);

// NOLINTBEGIN(readability-redundant-member-init): {} for GCC's -Wmissing-field-initializers
// Kernel choices at create() (T27). The defaults pick the best kernel the device can run.
struct GpuKernelOptions {
    // force-impl entries (ops::parse_force_impl): "gemm:generic" switches the vendor BLAS off.
    // An entry the GPU cannot run, or does not have, falls back to the best kernel with a warning.
    std::span<const ops::ForcedImpl> forced_impls{};
    // false: decode-only steps also run the tiled prefill attention kernel (a test switch for the
    // attention fallback until attention is an ops-registry op).
    bool decode_kernel = true;
    // Storage of the projection, embedding and LM-head weights (#59, ST8): kF32 (the reference),
    // kBF16 or kF16 (models/weight_dtype.h resolves "auto"), or kI8 (T39): the projections in INT8
    // groups made at load time (models/quantize_q8.h), the embedding and LM head in 16 bits. Norms,
    // biases and activations stay FP32, and every GEMM sums in FP32. kI4 (T47): the projections of
    // a GPTQ or AWQ checkpoint as they are, the rest as with kI8; for load() only.
    DType weight_dtype = DType::kF32;
    // Split-KV decode attention (ST7, D48): a decode step whose longest context is over this many
    // keys splits each context into ranges of about this size, merged exactly. 0: never split
    // (every decode step runs the one-block-per-head kernel).
    std::size_t split_kv_chunk = 256;
    // Decode graphs (ST1). Needs decode_kernel; the output is the same bits either way.
    DecodeGraphs decode_graphs = DecodeGraphs::kAuto;
    // Storage of the KV cache (ST2, #70): kF32, or kI8 for int8 values and FP16 keys. int8
    // takes about 0.4 of the memory and changes the logits slightly.
    DType kv_dtype = DType::kF32;
};

// NOLINTEND(readability-redundant-member-init)

// The sizes every step must fit in; they fix the device memory taken at create().
struct GpuModelLimits {
    std::size_t max_tokens = 0;          // tokens per step (the scheduler's token budget)
    std::size_t max_seqs = 0;            // sequences per step, so logit rows per step
    std::size_t max_blocks_per_seq = 0;  // longest page-table row
    std::size_t num_blocks = 0;          // the paged KV pool, every layer
    std::size_t block_size = 0;          // tokens per KV block
};

// The weight storage type for the gpu-weight-dtype setting ("auto", "f32", "bf16", "f16", "int8",
// "int4") on `device` (models/weight_dtype.h), logged as "weights dtype selected" with the reason.
// `int4_checkpoint`: the projections are stored in INT4 (CheckpointConfig::int4). kInvalidArgument
// for another setting and for one that does not fit the checkpoint.
Result<DType> pick_weight_dtype(std::string_view setting, bool int4_checkpoint,
                                const ops::Device& device, Logger* logger);

class GpuLlamaModel {
public:
    // Copies the weights of `host` (already validated and widened to FP32) to `device` and takes
    // the KV pool and step buffers. `host` may be destroyed afterwards; `device` must outlive the
    // model. Each op's kernel is chosen once, here, by the ops registry's fallback chain with
    // `kernels.forced_impls` (one "kernel selected" line per op); the attention choice is logged
    // as "attention selected". A vendor GEMM that is registered but fails a 1x1x1 probe falls
    // back to the generic GEMM with a warning.
    // `logger` must outlive the model: a failed graph capture is logged when it happens.
    // Errors: kInvalidArgument (a zero limit, head_dim over ulie::gpu::kMaxPagedHeadDim),
    // kUnsupported (an op with no GPU kernel), the device's allocation and copy errors.
    // kResourceExhausted when the model does not fit: checked before anything is allocated
    // (models/memory_fit.h), with a message that says what would fit.
    static Result<std::unique_ptr<GpuLlamaModel>> create(const cpu::LlamaCpuModel& host,
                                                         ops::Device& device,
                                                         const GpuModelLimits& limits,
                                                         Logger* logger,
                                                         const GpuKernelOptions& kernels = {});

    // The same model from a checkpoint folder (config.json and safetensors), without a host model
    // to keep. With a 16-bit weight_dtype each tensor goes from its file dtype to the upload
    // buffer in chunks (ST9, #169), so the host never holds the FP32 weights; kF32 builds the
    // FP32 host copy, uploads it and frees it. The device weights equal create()'s bit for bit.
    // A GPTQ or AWQ checkpoint needs kI4, and kI4 needs such a checkpoint.
    // Errors: also those of load_checkpoint_config, WeightSource::open_safetensors,
    // validate_weights, unpack_int4 and pack_q4.
    static Result<std::unique_ptr<GpuLlamaModel>> load(const std::filesystem::path& model_dir,
                                                       ops::Device& device,
                                                       const GpuModelLimits& limits, Logger* logger,
                                                       const GpuKernelOptions& kernels = {});

    GpuLlamaModel(const GpuLlamaModel&) = delete;
    GpuLlamaModel& operator=(const GpuLlamaModel&) = delete;
    GpuLlamaModel(GpuLlamaModel&&) = delete;
    GpuLlamaModel& operator=(GpuLlamaModel&&) = delete;
    ~GpuLlamaModel();

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

    [[nodiscard]] const GpuModelLimits& limits() const noexcept { return limits_; }

    // The GEMM in use: the vendor library's registry name ("cublas", "hipblas") or "generic".
    // With 16-bit weights this is the 16-bit GEMM in use; with INT8 and INT4 weights the one of the
    // LM head.
    [[nodiscard]] std::string_view gemm_name() const noexcept {
        const bool vendor = weight_dtype_ == DType::kF32 ? vendor_gemm_ : vendor_gemm16_;
        return vendor ? vendor_gemm_name_ : std::string_view("generic");
    }

    // True when decode-only steps run the decode attention kernel; false when every step runs
    // the tiled prefill kernel.
    [[nodiscard]] bool decode_kernel() const noexcept { return decode_kernel_; }

    // The split-KV chunk in keys; 0 when split-KV is off.
    [[nodiscard]] std::size_t split_kv_chunk() const noexcept { return split_.chunk; }

    struct GraphStats {
        bool enabled = false;      // decode steps use graphs (false after a failed capture)
        std::size_t captured = 0;  // graphs captured since create()
        std::size_t launches = 0;  // steps run from a graph
    };

    [[nodiscard]] GraphStats graph_stats() const noexcept { return graph_stats_; }

    [[nodiscard]] std::size_t weight_bytes() const noexcept { return weight_bytes_; }

    // The storage type of the large weights: kF32, kBF16, kF16, kI8 or kI4
    // (GpuKernelOptions::weight_dtype).
    [[nodiscard]] DType weight_dtype() const noexcept { return weight_dtype_; }

    [[nodiscard]] std::size_t kv_bytes() const noexcept { return kv_bytes_; }

    // The storage type of the KV cache: kF32 or kI8 (GpuKernelOptions::kv_dtype).
    [[nodiscard]] DType kv_dtype() const noexcept { return kv_dtype_; }

    // Copies every layer's keys and values of KV block src into block dst (the copy-on-write copy,
    // kv::BlockCopy), queued before the next forward. kOutOfRange for an id outside the pool.
    Status copy_kv_block(int32_t src, int32_t dst);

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
        std::size_t split_len = 0;  // uint32 per layer: keys per split-KV range
        std::size_t counters = 0;   // unsigned[3]: bad ids, bad slots, bad tokens
        std::size_t total = 0;
    };

    // One large weight matrix on the device, in exactly one storage type.
    struct Weight {
        const float* f32 = nullptr;
        const uint16_t* half = nullptr;
        const int8_t* q8 = nullptr;
        const uint16_t* q8_scale = nullptr;
        ulie::gpu::Q4Weights q4{};
    };

    // Where the weights come from: the FP32 host model or the checkpoint, by Hugging Face name and
    // shape.
    struct HostTensor;
    using TensorReader = std::function<Result<HostTensor>(const std::string& name, std::size_t rows,
                                                          std::size_t cols)>;

    // `int4`: the layout of a GPTQ or AWQ checkpoint, for the memory plan.
    static Result<std::unique_ptr<GpuLlamaModel>> create_from(
        ModelConfig config, const TensorReader& read, std::string_view weights_from,
        ops::Device& device, const GpuModelLimits& limits, Logger* logger,
        const GpuKernelOptions& kernels, std::optional<Int4Layout> int4 = {});
    Status upload_weights(const TensorReader& read, std::span<const float> inv_freq);
    Status allocate_step_buffers();
    Result<const float*> upload(const HostTensor& t, std::size_t floats);
    Result<float*> alloc_floats(std::size_t floats);
    template <typename T>
    Result<T*> alloc_raw(std::size_t n);
    Status allocate_kv();
    Result<const uint16_t*> upload16(const HostTensor& t, std::size_t floats);
    Result<Weight> upload_q8(const HostTensor& t, std::size_t rows, std::size_t cols);
    Result<Weight> upload_q4(const PackedQ4& p);
    [[nodiscard]] bool has_half_projection() const noexcept;

    // Everything about a step that the host passes to the ops by value. Two decode steps with the
    // same shape queue exactly the same work, so one graph serves both.
    struct StepShape {
        std::size_t tokens = 0;
        std::size_t seqs = 0;
        std::size_t logit_rows = 0;
        std::size_t splits = 1;  // split-KV ranges per context
        std::size_t tiles = 0;   // prefill tiles; equal to tokens in a decode step
        bool operator==(const StepShape&) const = default;
    };

    struct CachedGraph {
        StepShape shape;
        std::unique_ptr<ulie::gpu::StepGraph> graph{};  // null: not captured yet
        std::size_t uses = 0;                           // steps of this shape before the capture
        std::size_t last_used = 0;                      // graph_clock_ at the last step
    };

    Status stage_inputs(const cpu::PagedBatch& batch, std::size_t& n_tiles);
    void select_decode_graphs(DecodeGraphs wanted, Logger* logger);
    Status select_q4(const ops::OpsRegistry& registry, const ops::SelectOptions& options);

    // The most keys any token of this step attends to in `layer`. Decides the split-KV ranges, on
    // the host and in the kernel, so both must use this one function.
    [[nodiscard]] std::size_t layer_keys(std::size_t layer) const noexcept {
        const std::size_t window = windows_[layer];
        return window > 0 ? std::min(max_visible_, window) : max_visible_;
    }

    [[nodiscard]] bool runs_decode_kernel(const StepShape& step) const noexcept;
    Status queue_step(const StepShape& step, const cpu::TraceFn* trace);
    bool queue_from_graph(const StepShape& step);
    Result<ulie::gpu::StepGraph*> graph_for(const StepShape& step);
    Status linear(const float* x, std::size_t rows, std::size_t in, const Weight& weight,
                  const float* bias, std::size_t out, float* y);
    Status gemm_f32(const float* x, std::size_t rows, std::size_t in, const float* weight,
                    std::size_t out, float beta, float* y, std::size_t ldy);
    Status linear_q8(const float* x, std::size_t rows, std::size_t in, const Weight& weight,
                     std::size_t out, float beta, float* y);
    Status linear_q4(const float* x, std::size_t rows, const ulie::gpu::Q4Weights& weight,
                     float beta, float* y);
    Status layer_forward(std::size_t layer, const StepShape& step);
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
    std::string vendor_gemm_name_;
    bool decode_kernel_ = true;

    // Device copies of the weights; the pointers below point into them. Layer pointers reuse the
    // host struct (cpu::LayerWeights) with device addresses.
    std::vector<ops::Buffer> buffers_;
    std::vector<cpu::LayerWeights> layers_;

    // The seven projections of each layer in the storage type; the matching pointers in layers_
    // stay null.
    struct Projections {
        Weight q, k, v, o, gate, up, down;
    };

    std::vector<Projections> projections_;
    DType weight_dtype_ = DType::kF32;
    DType half_dtype_ = DType::kBF16;  // the 16-bit type of embed_, lm_head_ (and projections)
    bool vendor_gemm16_ = false;       // 16-bit GEMM through the vendor GemmEx, else generic
    ops::Q4Choice q4_;                 // the INT4 kernels, by number of rows
    uint16_t* a16_ = nullptr;  // a16_values_: activations in 16 bits for GemmEx and INT4 kernels
    std::size_t a16_values_ = 0;
    float* wide_ = nullptr;  // wide_floats_: INT8 or INT4 rows widened for the FP32 GEMM
    std::size_t wide_floats_ = 0;
    Weight embed_;
    Weight lm_head_;
    const float* final_norm_ = nullptr;
    const float* inv_freq_ = nullptr;
    std::size_t weight_bytes_ = 0;

    std::vector<std::size_t> windows_;        // each layer's sliding window (T38); 0: none
    std::vector<ulie::gpu::PagedKvView> kv_;  // one per layer
    ulie::gpu::SplitKvWork split_;            // split-KV workspace; chunk 0: off
    std::size_t max_visible_ = 0;             // this step's longest context, in keys
    std::size_t kv_bytes_ = 0;
    DType kv_dtype_ = DType::kF32;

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

    // Declared last: graphs are destroyed before the buffers they point into.
    Logger* logger_ = nullptr;
    bool break_capture_ = false;  // DecodeGraphs::kBrokenCapture
    GraphStats graph_stats_;
    std::size_t graph_clock_ = 0;  // graph_for() calls
    std::vector<CachedGraph> graphs_;
};

}  // namespace ulie::models::gpu
