// SPDX-License-Identifier: Apache-2.0
// llama_cpu_model.cpp: loading and the forward pass of LlamaCpuModel.

#include "models/cpu/llama_cpu_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/attention_window.h"
#include "models/cpu/aligned_floats.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/decoder_layer.h"
#include "models/cpu/linear.h"
#include "models/cpu/weight_store.h"
#include "models/gguf_model.h"
#include "models/int4_checkpoint.h"
#include "models/int4_config.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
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
    windows_.resize(static_cast<std::size_t>(config_.num_hidden_layers));
    for (std::size_t i = 0; i < windows_.size(); ++i) {
        windows_[i] = static_cast<std::size_t>(attention_window(config_, static_cast<int64_t>(i)));
    }
}

std::size_t LlamaCpuModel::kv_free_window() const noexcept {
    return static_cast<std::size_t>(models::kv_free_window(config_));
}

LayerShape make_layer_shape(const ModelConfig& config) {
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
    return shape;
}

Result<std::vector<float>> make_inv_freq(const ModelConfig& config) {
    const auto head_dim = static_cast<std::size_t>(config.head_dim);
    std::vector<float> inv_freq(head_dim / 2);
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
        ulie::cpu::rope_inv_freq(head_dim, config.rope_theta, scaling, inv_freq.data()));
    return inv_freq;
}

Result<LlamaCpuModel> LlamaCpuModel::from_parts(ModelConfig config, WeightStore weights,
                                                const ulie::cpu::CpuKernels& kernels) {
    const LayerShape shape = make_layer_shape(config);
    ULIE_ASSIGN_OR_RETURN(std::vector<float> inv_freq, make_inv_freq(config));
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
    ULIE_ASSIGN_OR_RETURN(CheckpointConfig checkpoint, load_checkpoint_config(model_dir));
    ModelConfig& config = checkpoint.model;
    const Int4Config* int4 = checkpoint.int4 ? &*checkpoint.int4 : nullptr;
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<loader::WeightSource> source,
                          loader::WeightSource::open_safetensors(model_dir));
    // Out of memory while widening the weights to FP32 is a typed error, not a crash: the
    // partly loaded store is freed by the unwind before the error is built.
    const auto load_weights = [&]() -> Result<WeightStore> {
        try {
            return WeightStore::load(config, *source, int4, logger);
        } catch (const std::bad_alloc&) {
            std::size_t floats = 0;
            for (const ExpectedTensor& t : expected_weights(config)) {
                if (config.tie_word_embeddings && t.name == "lm_head.weight") {
                    continue;  // not loaded
                }
                floats += static_cast<std::size_t>(std::accumulate(
                    t.shape.begin(), t.shape.end(), int64_t{1}, std::multiplies<>()));
            }
            return Status::resource_exhausted("model load: out of memory: the FP32 weights of " +
                                              model_dir.string() + " need about " +
                                              std::to_string(floats * sizeof(float)) + " bytes");
        }
    };
    ULIE_ASSIGN_OR_RETURN(WeightStore weights, load_weights());
    const std::size_t bytes = weights.bytes();
    ULIE_ASSIGN_OR_RETURN(LlamaCpuModel model,
                          from_parts(std::move(config), std::move(weights), kernels));
    if (logger != nullptr) {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        logger->info(
            "models", "model loaded",
            {{"architecture", model.config().architecture},
             {"layers", model.config().num_hidden_layers},
             {"dtype", std::string("f32")},
             {"stored", std::string(int4 != nullptr ? int4_format_name(int4->format) : "float")},
             {"weights_bytes", static_cast<int64_t>(bytes)},
             {"load_ms", ms.count()}});
    }
    return model;
}

Result<OpenGguf> open_gguf_model(const std::filesystem::path& path) {
    Result<std::unique_ptr<loader::GgufFile>> file = loader::GgufFile::open(path);
    if (!file.ok()) {
        const Status& s = file.status();
        if (s.code() != ErrorCode::kUnsupported) {
            return s;
        }
        return Status::unsupported(std::string(s.message()) +
                                   "; ULIE runs little-endian GGUF version 3 files with the tensor "
                                   "types " +
                                   supported_gguf_types());
    }
    Result<ModelConfig> config = gguf_model_config(**file);
    if (!config.ok()) {
        return Status(config.status().code(),
                      path.string() + ": " + std::string(config.status().message()));
    }
    return OpenGguf{.file = std::move(file).value(), .config = std::move(config).value()};
}

Result<LlamaCpuModel> LlamaCpuModel::load_gguf(const std::filesystem::path& gguf_path,
                                               Logger* logger,
                                               const ulie::cpu::CpuKernels& kernels) {
    ULIE_ASSIGN_OR_RETURN(OpenGguf gguf, open_gguf_model(gguf_path));
    return load_gguf(*gguf.file, std::move(gguf.config), logger, kernels);
}

Result<LlamaCpuModel> LlamaCpuModel::load_gguf(const loader::GgufFile& file, ModelConfig config,
                                               Logger* logger,
                                               const ulie::cpu::CpuKernels& kernels) {
    const auto start = std::chrono::steady_clock::now();
    const auto load_weights = [&]() -> Result<WeightStore> {
        try {
            return WeightStore::load_gguf(config, file);
        } catch (const std::bad_alloc&) {
            return Status::resource_exhausted("model load: out of memory: the FP32 weights of " +
                                              file.path().string() + " need about " +
                                              std::to_string(f32_weight_bytes(config)) + " bytes");
        }
    };
    ULIE_ASSIGN_OR_RETURN(WeightStore weights, load_weights());
    const std::size_t bytes = weights.bytes();
    ULIE_ASSIGN_OR_RETURN(LlamaCpuModel model,
                          from_parts(std::move(config), std::move(weights), kernels));
    if (logger != nullptr) {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        logger->info("models", "model loaded",
                     {{"architecture", model.config().architecture},
                      {"layers", model.config().num_hidden_layers},
                      {"format", std::string("gguf")},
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
                                                   positions.data(), n, layer, cache, x.data(), ws,
                                                   windows_[layer]));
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

Result<ulie::cpu::CpuPagedKvCache> LlamaCpuModel::new_paged_cache(std::size_t num_blocks,
                                                                  std::size_t block_size) const {
    return ulie::cpu::CpuPagedKvCache::create(
        ulie::cpu::CpuKvLayout{.num_layers = static_cast<std::size_t>(config_.num_hidden_layers),
                               .num_blocks = num_blocks,
                               .block_size = block_size,
                               .kv_heads = shape_.kv_heads,
                               .head_dim = shape_.head_dim});
}

Status LlamaCpuModel::forward_paged(const PagedBatch& batch, ulie::cpu::CpuPagedKvCache& kv,
                                    std::span<float> logits, const TraceFn* trace) const {
    const std::size_t n = batch.token_ids.size();
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t hidden = shape_.hidden;
    if (n == 0) {
        return Status::invalid_argument("forward_paged: no tokens");
    }
    if (batch.positions.size() != n || batch.token_seq.size() != n || batch.indptr.empty()) {
        return Status::invalid_argument(
            "forward_paged: token_ids, positions and token_seq differ in length, or no indptr");
    }
    if (logits.size() != batch.logit_tokens.size() * vocab) {
        return Status::invalid_argument("forward_paged: logits buffer has " +
                                        std::to_string(logits.size()) + " floats for " +
                                        std::to_string(batch.logit_tokens.size()) + " rows");
    }
    const ulie::cpu::CpuKvLayout& layout = kv.layout();
    if (layout.num_layers != weights_.weights().layers.size() ||
        layout.kv_heads != shape_.kv_heads || layout.head_dim != shape_.head_dim) {
        return Status::invalid_argument("forward_paged: KV cache shape does not match the model");
    }
    const std::size_t n_seqs = batch.indptr.size() - 1;
    if (static_cast<std::size_t>(batch.indptr.back()) > batch.indices.size()) {
        return Status::invalid_argument("forward_paged: indptr points past indices");
    }
    // KV slot of every token, once per step: the same for every layer.
    std::vector<int64_t> slots(n);
    for (std::size_t t = 0; t < n; ++t) {
        const int32_t row = batch.token_seq[t];
        if (row < 0 || std::cmp_greater_equal(row, n_seqs)) {
            return Status::out_of_range("forward_paged: token " + std::to_string(t) +
                                        " names a bad page-table row");
        }
        const auto s = static_cast<std::size_t>(row);
        const int32_t begin = batch.indptr[s];
        const int32_t end = batch.indptr[s + 1];
        if (begin < 0 || end < begin) {
            return Status::invalid_argument("forward_paged: bad indptr");
        }
        const int32_t* blocks = batch.indices.data() + begin;
        const auto n_blocks = static_cast<std::size_t>(end - begin);
        ULIE_ASSIGN_OR_RETURN(
            slots[t], ulie::cpu::paged_slot(blocks, n_blocks, layout.num_blocks, layout.block_size,
                                            batch.positions[t]));
    }
    for (const int32_t row : batch.logit_tokens) {
        if (row < 0 || std::cmp_greater_equal(row, n)) {
            return Status::out_of_range("forward_paged: logit token outside the batch");
        }
    }

    const LlamaWeights& w = weights_.weights();
    const ulie::cpu::CpuKernels& k = *kernels_;
    AlignedFloats x(n * hidden);
    ULIE_RETURN_IF_ERROR(k.embedding(w.embed, vocab, hidden, batch.token_ids.data(), n, x.data()));
    if (trace != nullptr) {
        (*trace)(TracePoint::kEmbedding, -1, x.span(), n);
    }
    PagedLayerStep step;
    step.attention.n_tokens = n;
    step.attention.positions = batch.positions.data();
    step.attention.token_seq = batch.token_seq.data();
    step.attention.n_seqs = n_seqs;
    step.attention.indptr = batch.indptr.data();
    step.attention.indices = batch.indices.data();
    step.slots = slots.data();
    LayerWorkspace ws(shape_, n);
    for (std::size_t layer = 0; layer < w.layers.size(); ++layer) {
        ULIE_RETURN_IF_ERROR(decoder_layer_forward_paged(k, shape_, w.layers[layer],
                                                         inv_freq_.data(), step, kv.layer(layer),
                                                         x.data(), ws, windows_[layer]));
        if (trace != nullptr) {
            (*trace)(TracePoint::kLayerOutput, static_cast<int>(layer), x.span(), n);
        }
    }
    k.rms_norm(x.data(), w.final_norm, x.data(), n, hidden, shape_.rms_eps);
    if (trace != nullptr) {
        (*trace)(TracePoint::kFinalNorm, -1, x.span(), n);
    }
    // LM head over the wanted rows only, as one GEMM.
    const std::size_t rows = batch.logit_tokens.size();
    if (rows == 0) {
        return {};
    }
    AlignedFloats picked(rows * hidden);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto src = static_cast<std::size_t>(batch.logit_tokens[r]) * hidden;
        std::copy_n(x.data() + src, hidden, picked.data() + (r * hidden));
    }
    linear(k, picked.data(), rows, hidden, w.lm_head, nullptr, vocab, logits.data());
    return {};
}

}  // namespace ulie::models::cpu
