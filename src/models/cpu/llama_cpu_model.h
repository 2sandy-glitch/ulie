// SPDX-License-Identifier: Apache-2.0
// models/cpu/llama_cpu_model.h: LlamaCpuModel, the FP32 CPU forward pass of a Llama-layout model
// (Qwen3, Qwen2/2.5, Llama 3): embedding, N decoder layers, final RMSNorm, LM head.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/decoder_layer.h"
#include "models/cpu/weight_store.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// Where a traced activation comes from (the forward hooks of the golden files).
enum class TracePoint : uint8_t {
    kEmbedding = 0,    // output of embed_tokens
    kLayerOutput = 1,  // output of decoder layer `layer` (the residual stream)
    kFinalNorm = 2,    // output of the final RMSNorm
};

// Receives activations of every token of a forward step: rows is [n_tokens, hidden]. Debug and
// test hook; the pointer is valid only during the call. layer is -1 except for kLayerOutput.
using TraceFn = std::function<void(TracePoint point, int layer, std::span<const float> rows,
                                   std::size_t n_tokens)>;

class LlamaCpuModel {
public:
    // Reads config.json (models::load_model_config), opens the safetensors weights, validates
    // them and converts them to FP32. Logs one "model loaded" line (weights bytes, load time) to
    // `logger` (nullptr: silent). Errors as load_model_config, WeightSource::open_safetensors and
    // WeightStore::load.
    static Result<LlamaCpuModel> load(const std::filesystem::path& model_dir, Logger* logger);
    // The same with a given kernel table (tests run the blocked GEMM next to BLAS this way). The
    // table must outlive the model.
    static Result<LlamaCpuModel> load(const std::filesystem::path& model_dir, Logger* logger,
                                      const ulie::cpu::CpuKernels& kernels);

    // A model from parts (tests build tiny random models this way). kInvalidArgument for a config
    // the CPU path cannot run (odd head_dim, bad RoPE settings).
    static Result<LlamaCpuModel> from_parts(ModelConfig config, WeightStore weights,
                                            const ulie::cpu::CpuKernels& kernels);

    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }

    [[nodiscard]] const WeightStore& weights() const noexcept { return weights_; }

    [[nodiscard]] const ulie::cpu::CpuKernels& kernels() const noexcept { return *kernels_; }

    [[nodiscard]] std::span<const float> inv_freq() const noexcept { return inv_freq_; }

    [[nodiscard]] const LayerShape& layer_shape() const noexcept { return shape_; }

    // A KV cache for one sequence of up to `capacity` tokens.
    [[nodiscard]] ContiguousKvCache new_cache(std::size_t capacity) const;

    // Runs `ids` at positions cache.length() .. cache.length() + ids.size() - 1, appends their
    // keys and values to the cache, and writes the logits of the last token to `logits`
    // ([vocab_size]). One call for the prefill, then one per decoded token. `trace` (optional)
    // sees the embedding, every layer output and the final norm of all ids.
    // Errors: kInvalidArgument (empty ids, wrong logits size), kOutOfRange (a token id outside
    // the vocabulary, or the cache is full).
    Status forward(std::span<const int32_t> ids, ContiguousKvCache& cache, std::span<float> logits,
                   const TraceFn* trace = nullptr) const;

private:
    LlamaCpuModel(ModelConfig config, WeightStore weights, const ulie::cpu::CpuKernels& kernels,
                  LayerShape shape, std::vector<float> inv_freq);

    ModelConfig config_;
    WeightStore weights_;
    const ulie::cpu::CpuKernels* kernels_;
    LayerShape shape_;
    std::vector<float> inv_freq_;
};

}  // namespace ulie::models::cpu
