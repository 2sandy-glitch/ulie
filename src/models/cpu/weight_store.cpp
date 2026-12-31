// SPDX-License-Identifier: Apache-2.0
// weight_store.cpp: loading and widening a Llama-layout model's weights to FP32.

#include "models/cpu/weight_store.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/quant/gguf_dequant.h"
#include "models/gguf_model.h"
#include "models/int4_checkpoint.h"
#include "models/int4_weights.h"
#include "ulie/dtype.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/printable.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

namespace {

// Elements widened per chunk. The 16-bit source is first copied into an aligned buffer, because
// safetensors data may sit at an odd address.
constexpr std::size_t kChunk = 16384;

// At most this many problems are written into a GGUF load error; the rest are counted.
constexpr std::size_t kMaxListed = 20;

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return out + "]";
}

// A GGUF tensor has no outer dims of 1 (ulie/gguf.h), so a weight of shape [1, n] comes as [n].
bool same_gguf_shape(std::span<const int64_t> file, std::span<const int64_t> expected) {
    while (expected.size() > 1 && expected.front() == 1) {
        expected = expected.subspan(1);
    }
    return std::ranges::equal(file, expected);
}

std::string layer_name(int64_t layer, std::string_view suffix) {
    return "model.layers." + std::to_string(layer) + "." + std::string(suffix);
}

}  // namespace

std::string supported_gguf_types() {
    std::string names;
    for (uint32_t id = 0; id <= static_cast<uint32_t>(loader::GgmlType::kBF16); ++id) {
        if (ulie::cpu::dequant_block(id).elements != 0) {
            names += (names.empty() ? "" : ", ") + std::string(loader::ggml_type_name(id));
        }
    }
    return names;
}

uint64_t f32_weight_bytes(const ModelConfig& config) {
    uint64_t bytes = 0;
    for (const ExpectedTensor& t : expected_weights(config)) {
        if (config.tie_word_embeddings && t.name == "lm_head.weight") {
            continue;  // tied: the embedding table is the LM head
        }
        uint64_t values = 1;  // the config's caps keep the sum below 2^61
        for (const int64_t d : t.shape) {
            values *= static_cast<uint64_t>(d);
        }
        bytes += values * sizeof(float);
    }
    return bytes;
}

Status convert_tensor_to_f32(const loader::TensorInfo& info, std::span<const std::byte> bytes,
                             std::span<float> out) {
    const std::size_t elem = dtype_size(info.dtype);
    if (info.dtype != DType::kF32 && info.dtype != DType::kF16 && info.dtype != DType::kBF16) {
        return Status::unsupported(info.name + ": dtype " + std::string(dtype_name(info.dtype)) +
                                   " cannot be converted to f32");
    }
    if (bytes.size() != out.size() * elem) {
        return Status::invalid_argument(info.name + ": " + std::to_string(bytes.size()) +
                                        " bytes do not hold " + std::to_string(out.size()) +
                                        " elements of " + std::string(dtype_name(info.dtype)));
    }
    if (info.dtype == DType::kF32) {
        if (!bytes.empty()) {
            std::memcpy(out.data(), bytes.data(), bytes.size());
        }
        return {};
    }
    std::vector<uint16_t> chunk(std::min(kChunk, out.size()));
    for (std::size_t done = 0; done < out.size(); done += chunk.size()) {
        const std::size_t n = std::min(chunk.size(), out.size() - done);
        std::memcpy(chunk.data(), bytes.data() + (done * elem), n * elem);
        if (info.dtype == DType::kBF16) {
            ulie::cpu::convert_bf16_to_f32(chunk.data(), out.data() + done, n);
        } else {
            ulie::cpu::convert_f16_to_f32(chunk.data(), out.data() + done, n);
        }
    }
    return {};
}

Status convert_tensor_to_half(const loader::TensorInfo& info, std::span<const std::byte> bytes,
                              DType to, std::span<uint16_t> out) {
    if (to != DType::kBF16 && to != DType::kF16) {
        return Status::unsupported(info.name + ": " + std::string(dtype_name(to)) +
                                   " is not a 16-bit float type");
    }
    if (info.dtype == to) {  // the file's own bits
        if (bytes.size() != out.size_bytes()) {
            return Status::invalid_argument(info.name + ": " + std::to_string(bytes.size()) +
                                            " bytes do not hold " + std::to_string(out.size()) +
                                            " elements of " + std::string(dtype_name(to)));
        }
        if (!bytes.empty()) {
            std::memcpy(out.data(), bytes.data(), bytes.size());
        }
        return {};
    }
    const std::size_t elem = dtype_size(info.dtype);
    std::vector<float> wide(std::min(kChunk, out.size()));
    for (std::size_t done = 0; done < out.size(); done += wide.size()) {
        const std::size_t n = std::min(wide.size(), out.size() - done);
        // The last chunk takes all that is left, so a wrong total size is refused.
        const std::size_t at = std::min(done * elem, bytes.size());
        const bool last = done + n == out.size();
        const auto part =
            bytes.subspan(at, last ? std::dynamic_extent : std::min(n * elem, bytes.size() - at));
        ULIE_RETURN_IF_ERROR(convert_tensor_to_f32(info, part, std::span(wide).first(n)));
        for (std::size_t i = 0; i < n; ++i) {
            const float v = wide[i];
            const uint16_t h = to == DType::kBF16 ? f32_to_bf16_bits(v) : f32_to_f16_bits(v);
            if (to == DType::kF16 && std::isfinite(v) && (h & 0x7FFFU) == 0x7C00U) {
                return Status::out_of_range(info.name + ": weight value " + std::to_string(v) +
                                            " is outside the f16 range; use bf16 or f32");
            }
            out[done + i] = h;
        }
    }
    return {};
}

Result<WeightStore> WeightStore::load(const ModelConfig& config, const loader::WeightSource& source,
                                      const Int4Config* int4, Logger* logger) {
    ULIE_RETURN_IF_ERROR(int4 != nullptr ? validate_int4_weights(config, *int4, source, logger)
                                         : validate_weights(config, source));
    WeightStore store;
    for (const ExpectedTensor& expected : expected_weights(config)) {
        if (config.tie_word_embeddings && expected.name == "lm_head.weight") {
            continue;  // tied: the embedding table is the LM head
        }
        if (const std::string module =
                int4 != nullptr ? int4_module(expected.name, source) : std::string();
            !module.empty()) {
            const auto rows = static_cast<std::size_t>(expected.shape[0]);
            const auto cols = static_cast<std::size_t>(expected.shape[1]);
            ULIE_ASSIGN_OR_RETURN(const Int4Weights packed,
                                  unpack_int4(*int4, source, module, rows, cols));
            AlignedFloats buffer(rows * cols);
            ULIE_RETURN_IF_ERROR(dequantize_int4(packed, buffer.span()));
            store.bytes_ += rows * cols * sizeof(float);
            store.tensors_.emplace_back(expected.name, std::move(buffer));
            continue;
        }
        const loader::TensorInfo* info = source.find(expected.name);
        if (info == nullptr) {
            if (expected.required) {
                return Status::internal(expected.name + ": missing after validation");
            }
            continue;
        }
        std::size_t numel = 1;
        for (const int64_t d : info->shape) {
            numel *= static_cast<std::size_t>(d);
        }
        AlignedFloats buffer(numel);
        ULIE_RETURN_IF_ERROR(convert_tensor_to_f32(*info, source.bytes(*info), buffer.span()));
        source.release(*info);  // only the copy is read from now on
        store.bytes_ += numel * sizeof(float);
        store.tensors_.emplace_back(expected.name, std::move(buffer));
    }
    return finish(config, std::move(store));
}

Result<WeightStore> WeightStore::load_gguf(const ModelConfig& config,
                                           const loader::GgufFile& file) {
    struct Planned {
        const ExpectedTensor* expected;
        const loader::GgufTensorInfo* tensor;
    };

    const std::vector<ExpectedTensor> expected = expected_weights(config);
    std::vector<Planned> plan;
    std::vector<std::string> problems;
    std::set<std::string, std::less<>> used;
    bool unsupported = false;
    for (const ExpectedTensor& e : expected) {
        if (config.tie_word_embeddings && e.name == "lm_head.weight") {
            continue;  // tied: the embedding table is the LM head
        }
        const std::string name = gguf_tensor_name(e.name);
        const loader::GgufTensorInfo* t = name.empty() ? nullptr : file.find(name);
        if (t == nullptr) {
            if (e.required) {
                problems.push_back(name + " (" + e.name + "): missing");
            }
            continue;
        }
        used.insert(name);
        if (!same_gguf_shape(t->shape, e.shape)) {
            problems.push_back(name + ": shape " + shape_text(t->shape) + ", expected " +
                               shape_text(e.shape));
        } else if (ulie::cpu::dequant_block(static_cast<uint32_t>(t->type)).elements == 0) {
            unsupported = true;
            problems.push_back(name + ": type " +
                               std::string(loader::ggml_type_name(static_cast<uint32_t>(t->type))) +
                               " is not supported");
        } else {
            plan.push_back({.expected = &e, .tensor = t});
        }
    }
    for (const loader::GgufTensorInfo& t : file.tensors()) {
        if (!used.contains(t.name)) {
            problems.push_back(printable(t.name) + ": unexpected");
        }
    }
    if (!problems.empty()) {
        std::string message = "GGUF " + file.path().string() + ": " +
                              std::to_string(problems.size()) + " problem(s): ";
        const std::size_t shown = std::min(problems.size(), kMaxListed);
        for (std::size_t i = 0; i < shown; ++i) {
            message += (i == 0 ? "" : "; ") + problems[i];
        }
        if (shown < problems.size()) {
            message += "; and " + std::to_string(problems.size() - shown) + " more";
        }
        if (unsupported) {
            message += "; supported tensor types: " + supported_gguf_types();
        }
        return unsupported && problems.size() == 1 ? Status::unsupported(std::move(message))
                                                   : Status::invalid_argument(std::move(message));
    }

    WeightStore store;
    for (const Planned& p : plan) {
        std::size_t numel = 1;
        for (const int64_t d : p.expected->shape) {
            numel *= static_cast<std::size_t>(d);
        }
        AlignedFloats buffer(numel);
        const Status s = ulie::cpu::dequantize(static_cast<uint32_t>(p.tensor->type),
                                               file.bytes(*p.tensor), buffer.span());
        if (!s.ok()) {
            return Status(s.code(), p.tensor->name + ": " + std::string(s.message()));
        }
        file.release(*p.tensor);  // only the copy is read from now on
        store.bytes_ += numel * sizeof(float);
        store.tensors_.emplace_back(p.expected->name, std::move(buffer));
    }
    return finish(config, std::move(store));
}

Result<WeightStore> WeightStore::finish(const ModelConfig& config, WeightStore store) {
    std::ranges::sort(store.tensors_, {}, &std::pair<std::string, AlignedFloats>::first);

    auto need = [&store](const std::string& name) -> Result<const float*> {
        const float* p = store.find(name);
        if (p == nullptr) {
            return Status::internal(name + ": not loaded");
        }
        return p;
    };
    LlamaWeights& w = store.weights_;
    ULIE_ASSIGN_OR_RETURN(w.embed, need("model.embed_tokens.weight"));
    ULIE_ASSIGN_OR_RETURN(w.final_norm, need("model.norm.weight"));
    if (config.tie_word_embeddings) {
        w.lm_head = w.embed;
    } else {
        ULIE_ASSIGN_OR_RETURN(w.lm_head, need("lm_head.weight"));
    }
    w.layers.resize(static_cast<std::size_t>(config.num_hidden_layers));
    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        LayerWeights& l = w.layers[static_cast<std::size_t>(i)];
        ULIE_ASSIGN_OR_RETURN(l.input_norm, need(layer_name(i, "input_layernorm.weight")));
        ULIE_ASSIGN_OR_RETURN(l.q_proj, need(layer_name(i, "self_attn.q_proj.weight")));
        ULIE_ASSIGN_OR_RETURN(l.k_proj, need(layer_name(i, "self_attn.k_proj.weight")));
        ULIE_ASSIGN_OR_RETURN(l.v_proj, need(layer_name(i, "self_attn.v_proj.weight")));
        ULIE_ASSIGN_OR_RETURN(l.o_proj, need(layer_name(i, "self_attn.o_proj.weight")));
        if (config.attention_bias) {
            ULIE_ASSIGN_OR_RETURN(l.q_bias, need(layer_name(i, "self_attn.q_proj.bias")));
            ULIE_ASSIGN_OR_RETURN(l.k_bias, need(layer_name(i, "self_attn.k_proj.bias")));
            ULIE_ASSIGN_OR_RETURN(l.v_bias, need(layer_name(i, "self_attn.v_proj.bias")));
        }
        if (config.o_proj_bias) {
            ULIE_ASSIGN_OR_RETURN(l.o_bias, need(layer_name(i, "self_attn.o_proj.bias")));
        }
        if (config.qk_norm) {
            ULIE_ASSIGN_OR_RETURN(l.q_norm, need(layer_name(i, "self_attn.q_norm.weight")));
            ULIE_ASSIGN_OR_RETURN(l.k_norm, need(layer_name(i, "self_attn.k_norm.weight")));
        }
        ULIE_ASSIGN_OR_RETURN(l.post_norm, need(layer_name(i, "post_attention_layernorm.weight")));
        ULIE_ASSIGN_OR_RETURN(l.gate_proj, need(layer_name(i, "mlp.gate_proj.weight")));
        ULIE_ASSIGN_OR_RETURN(l.up_proj, need(layer_name(i, "mlp.up_proj.weight")));
        ULIE_ASSIGN_OR_RETURN(l.down_proj, need(layer_name(i, "mlp.down_proj.weight")));
    }
    return store;
}

const float* WeightStore::find(std::string_view name) const noexcept {
    const auto it = std::ranges::lower_bound(
        tensors_, name, {}, [](const auto& entry) { return std::string_view(entry.first); });
    return it != tensors_.end() && it->first == name ? it->second.data() : nullptr;
}

}  // namespace ulie::models::cpu
