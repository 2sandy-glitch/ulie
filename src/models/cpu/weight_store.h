// SPDX-License-Identifier: Apache-2.0
// models/cpu/weight_store.h: WeightStore, a Llama-layout model's weights converted to FP32 once at
// load time and held in owned, aligned buffers, plus LlamaWeights, the per-layer pointer view.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "models/cpu/aligned_floats.h"
#include "models/int4_config.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// One decoder layer's FP32 weights, as stored by Hugging Face: projections are [out, in]
// row-major. Optional tensors are nullptr when the config does not have them.
struct LayerWeights {
    const float* input_norm = nullptr;  // [hidden]
    const float* q_proj = nullptr;      // [heads * head_dim, hidden]
    const float* k_proj = nullptr;      // [kv_heads * head_dim, hidden]
    const float* v_proj = nullptr;      // [kv_heads * head_dim, hidden]
    const float* o_proj = nullptr;      // [hidden, heads * head_dim]
    const float* q_bias = nullptr;      // [heads * head_dim]     (attention_bias)
    const float* k_bias = nullptr;      // [kv_heads * head_dim]  (attention_bias)
    const float* v_bias = nullptr;      // [kv_heads * head_dim]  (attention_bias)
    const float* o_bias = nullptr;      // [hidden]               (o_proj_bias)
    const float* q_norm = nullptr;      // [head_dim]             (qk_norm)
    const float* k_norm = nullptr;      // [head_dim]             (qk_norm)
    const float* post_norm = nullptr;   // [hidden]
    const float* gate_proj = nullptr;   // [intermediate, hidden]
    const float* up_proj = nullptr;     // [intermediate, hidden]
    const float* down_proj = nullptr;   // [hidden, intermediate]
};

// The whole model. lm_head points at the embedding table when the embeddings are tied.
struct LlamaWeights {
    const float* embed = nullptr;  // [vocab, hidden]
    std::vector<LayerWeights> layers;
    const float* final_norm = nullptr;  // [hidden]
    const float* lm_head = nullptr;     // [vocab, hidden]
};

// "F32, F16, ...": the GGUF tensor types that load_gguf widens to FP32 (FR-M80, FR-M84).
std::string supported_gguf_types();

// Bytes the FP32 copies of the weights of this model take.
uint64_t f32_weight_bytes(const ModelConfig& config);

// Owns the FP32 copies. Movable; the pointers in weights() stay valid across moves.
class WeightStore {
public:
    // Validates `source` against `config` (models::validate_weights: names,
    // shapes, dtypes), then converts every tensor the forward pass reads to FP32:
    // F32 is copied, BF16 and F16 are widened exactly. A tied model reads its
    // embedding table as lm_head; a stored lm_head.weight is then not loaded.
    // Errors: kInvalidArgument listing every weight problem. With `int4`,
    // projections may be packed INT4 tensors (T46); they are widened to FP32 too.
    // validate_int4_weights then says in `logger` what it left out.
    static Result<WeightStore> load(const ModelConfig& config, const loader::WeightSource& source,
                                    const Int4Config* int4 = nullptr, Logger* logger = nullptr);

    // The same store from a llama.cpp GGUF file (T44): each tensor of expected_weights(config),
    // found under its GGUF name (gguf_tensor_name), is dequantised to FP32 once
    // (ulie::cpu::dequantize). Missing, misshapen, unsupported-type and unexpected tensors are all
    // listed in one kInvalidArgument (unsupported types: kUnsupported) before any memory is used.
    static Result<WeightStore> load_gguf(const ModelConfig& config, const loader::GgufFile& file);

    [[nodiscard]] const LlamaWeights& weights() const noexcept { return weights_; }

    // Bytes of FP32 data held.
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

    // The FP32 copy of a loaded tensor by its Hugging Face name, or nullptr.
    [[nodiscard]] const float* find(std::string_view name) const noexcept;

private:
    WeightStore() = default;

    // Sorts the tensors and points weights_ at them; shared by load and load_gguf.
    static Result<WeightStore> finish(const ModelConfig& config, WeightStore store);

    std::vector<std::pair<std::string, AlignedFloats>> tensors_;  // sorted by name
    LlamaWeights weights_;
    std::size_t bytes_ = 0;
};

// Copies one tensor's bytes to FP32. `bytes` may be unaligned (safetensors does not promise
// alignment). kUnsupported for a dtype other than F32, F16, BF16; kInvalidArgument when
// out.size() is not the tensor's element count.
Status convert_tensor_to_f32(const loader::TensorInfo& info, std::span<const std::byte> bytes,
                             std::span<float> out);

// Converts one tensor's bytes to 16-bit values of `to` (kBF16 or kF16), as widening to FP32 and
// rounding to nearest even would, without an FP32 copy (ST9). `bytes` may be unaligned and may be
// part of the tensor. kUnsupported for other dtypes, kInvalidArgument when `bytes` does not hold
// out.size() elements, kOutOfRange for a finite value that FP16 would turn into infinity.
Status convert_tensor_to_half(const loader::TensorInfo& info, std::span<const std::byte> bytes,
                              DType to, std::span<uint16_t> out);

}  // namespace ulie::models::cpu
