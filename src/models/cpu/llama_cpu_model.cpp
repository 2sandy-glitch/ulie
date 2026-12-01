// SPDX-License-Identifier: Apache-2.0
// llama_cpu_model.cpp: loading and the forward pass of LlamaCpuModel.

#include "models/cpu/llama_cpu_model.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/aligned_floats.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/decoder_layer.h"
#include "models/cpu/linear.h"
#include "models/cpu/weight_store.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

LlamaCpuModel::LlamaCpuModel(ModelConfig config, WeightStore weights,
                             const ulie::cpu::CpuKernels& kernels, LayerShape shape,
                             std::vector<float> inv_freq)
    : config_(std::move(config)),
      weights_(std::move(weights)),
      kernels_(&kernels),
      shape_(shape),
      inv_freq_(std::move(inv_freq)) {
}

Result<LlamaCpuModel> LlamaCpuModel::from_parts(ModelConfig config, WeightStore weights,
                                                const ulie::cpu::CpuKernels& kernels) {
    LayerShape shape;
    shape.hidden = static_cast<std::size_t>(config.hidden_size);
    shape.heads = static_cast<std::size_t>(config.num_attention_heads);
    shape.kv_heads = static_cast<std::size_t>(config.num_key_value_heads);
    shape.head_dim = static_cast<std::size_t>(config.head_dim);
    shape.intermediate = static_cast<std::size_t>(config.intermediate_size);
    // transformers keeps eps as a python float and adds it to a float32 tensor: float32.
    shape.rms_eps = static_cast<float>(config.rms_norm_eps);
    // scaling = head_dim ** -0.5 (python double), applied to float32 scores: float32.
    shape.attn_scale = static_cast<float>(std::pow(static_cast<double>(config.head_dim), -0.5));

    std::vector<float> inv_freq(shape.head_dim / 2);
    ulie::cpu::Llama3RopeScaling llama3;
    const ulie::cpu::Llama3RopeScaling* scaling = nullptr;
    if (config.rope_scaling.type == RopeScalingType::kLlama3) {
        llama3.factor = config.rope_scaling.factor;
        llama3.low_freq_factor = config.rope_scaling.low_freq_factor;
        llama3.high_freq_factor = config.rope_scaling.high_freq_factor;
        llama3.original_max_position_embeddings =
            static_cast<double>(config.rope_scaling.original_max_position_embeddings);
        scaling = &llama3;
    }
    ULIE_RETURN_IF_ERROR(
        ulie::cpu::rope_inv_freq(shape.head_dim, config.rope_theta, scaling, inv_freq.data()));
    if (weights.weights().layers.size() != static_cast<std::size_t>(config.num_hidden_layers)) {
        return Status::invalid_argument(
            "model: weights have " + std::to_string(weights.weights().layers.size()) +
            " layers, config has " + std::to_string(config.num_hidden_layers));
    }
    return LlamaCpuModel(std::move(config), std::move(weights), kernels, shape,
                         std::move(inv_freq));
}

Result<LlamaCpuModel> LlamaCpuModel::load(const std::filesystem::path& model_dir, Logger* logger) {
    return load(model_dir, logger, ulie::cpu::cpu_kernels());
}

Result<LlamaCpuModel> LlamaCpuModel::load(const std::filesystem::path& model_dir, Logger* logger,
                                          const ulie::cpu::CpuKernels& kernels) {
    const auto start = std::chrono::steady_clock::now();
    ULIE_ASSIGN_OR_RETURN(ModelConfig config, load_model_config(model_dir));
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<loader::WeightSource> source,
                          loader::WeightSource::open_safetensors(model_dir));
    ULIE_ASSIGN_OR_RETURN(WeightStore weights, WeightStore::load(config, *source));
    const std::size_t bytes = weights.bytes();
    ULIE_ASSIGN_OR_RETURN(LlamaCpuModel model,
                          from_parts(std::move(config), std::move(weights), kernels));
    if (logger != nullptr) {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        logger->info("models", "model loaded",
                     {{"architecture", model.config().architecture},
                      {"layers", model.config().num_hidden_layers},
                      {"dtype", std::string("f32")},
                      {"weights_bytes", static_cast<int64_t>(bytes)},
                      {"load_ms", ms.count()}});
    }
    return model;
}

ContiguousKvCache LlamaCpuModel::new_cache(std::size_t capacity) const {
    return {static_cast<std::size_t>(config_.num_hidden_layers), capacity, shape_.kv_heads,
            shape_.head_dim};
}

Status LlamaCpuModel::forward(std::span<const int32_t> ids, ContiguousKvCache& cache,
                              std::span<float> logits, const TraceFn* trace) const {
    const std::size_t n = ids.size();
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t hidden = shape_.hidden;
    if (n == 0) {
        return Status::invalid_argument("forward: no token ids");
    }
    if (logits.size() != vocab) {
        return Status::invalid_argument("forward: logits buffer has " +
                                        std::to_string(logits.size()) + " floats, vocab is " +
                                        std::to_string(vocab));
    }
    const std::size_t past = cache.length();
    if (n > cache.capacity() - past) {
        return Status::out_of_range("forward: " + std::to_string(n) + " tokens after " +
                                    std::to_string(past) + " do not fit in a KV cache of " +
                                    std::to_string(cache.capacity()));
    }
    std::vector<int32_t> positions(n);
    std::iota(positions.begin(), positions.end(), static_cast<int32_t>(past));

    const LlamaWeights& w = weights_.weights();
    const ulie::cpu::CpuKernels& k = *kernels_;
    AlignedFloats x(n * hidden);
    ULIE_RETURN_IF_ERROR(k.embedding(w.embed, vocab, hidden, ids.data(), n, x.data()));
    if (trace != nullptr) {
        (*trace)(TracePoint::kEmbedding, -1, x.span(), n);
    }
    LayerWorkspace ws(shape_, n);
    for (std::size_t layer = 0; layer < w.layers.size(); ++layer) {
        ULIE_RETURN_IF_ERROR(decoder_layer_forward(k, shape_, w.layers[layer], inv_freq_.data(),
                                                   positions.data(), n, layer, cache, x.data(),
                                                   ws));
        if (trace != nullptr) {
            (*trace)(TracePoint::kLayerOutput, static_cast<int>(layer), x.span(), n);
        }
    }
    ULIE_RETURN_IF_ERROR(cache.advance(n));
    // The final norm runs on every row (the golden hook sees all of them); the LM head only on the
    // last one, which is all generation needs.
    k.rms_norm(x.data(), w.final_norm, x.data(), n, hidden, shape_.rms_eps);
    if (trace != nullptr) {
        (*trace)(TracePoint::kFinalNorm, -1, x.span(), n);
    }
    linear(k, x.data() + ((n - 1) * hidden), 1, hidden, w.lm_head, nullptr, vocab, logits.data());
    return {};
}

}  // namespace ulie::models::cpu
