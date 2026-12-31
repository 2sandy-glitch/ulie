// SPDX-License-Identifier: Apache-2.0
// ulie/model_config.h: ModelConfig, the one normalised model description, and its readers.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/status.h"

// How ULIE reads a Hugging Face model description (docs/design/modules/models.md, FR-M20..M22):
// - config.json is read strictly (1 MiB cap, valid JSON, no duplicate keys) and turned into one
//   ModelConfig, whatever the architecture's key spellings are.
// - The architecture (config.json "architectures"[0]) must be in the registry
//   (ulie/model_registry.h); anything else is refused with the supported list.
// - Keys that change the maths and are not built yet (an unbuilt RoPE type, sliding window, a
//   non-SiLU activation, quantization) are refused naming the key. Keys that do not change the
//   maths are ignored and logged at debug level.
// - generation_config.json is optional. Its values are recorded, never applied: greedy golden runs
//   must not pick up a repetition penalty or sampling settings from it.

namespace ulie::models {

// Layer layout family; each family has one builder (T11).
enum class ArchFamily : uint8_t {
    kLlamaLayout = 0,  // RMSNorm, RoPE, GQA attention, SwiGLU MLP (Llama 3, Qwen2/2.5, Qwen3)
};

// "llama_layout"; "unknown" for other values.
std::string_view arch_family_name(ArchFamily family) noexcept;

enum class RopeScalingType : uint8_t {
    kNone = 0,    // plain RoPE ("default" or no rope_scaling)
    kLlama3 = 1,  // Llama 3.1+ frequency-band scaling
};

// "none", "llama3"; "unknown" for other values.
std::string_view rope_scaling_type_name(RopeScalingType type) noexcept;

// RoPE scaling settings. The fields after `type` are meaningful only for kLlama3.
struct RopeScaling {
    RopeScalingType type = RopeScalingType::kNone;
    double factor = 1.0;
    double low_freq_factor = 1.0;
    double high_freq_factor = 1.0;
    int64_t original_max_position_embeddings = 0;
};

// generation_config.json, recorded as found. Nothing here is applied by ULIE on its own: sampling
// settings come from the request, and greedy golden mode ignores all of them.
struct GenerationDefaults {
    bool present = false;  // the file existed and was read
    std::optional<int64_t> bos_token_id;
    std::vector<int64_t> eos_token_ids;  // an int or a list in the file
    std::optional<int64_t> pad_token_id;
    std::optional<bool> do_sample;
    std::optional<double> temperature;
    std::optional<int64_t> top_k;
    std::optional<double> top_p;
    std::optional<double> repetition_penalty;  // recorded only; never applied in greedy golden mode
    std::optional<int64_t> max_new_tokens;
};

// One normalised description of a supported model. All sizes are positive and consistent
// (heads % kv_heads == 0) once parse_model_config returns it.
struct ModelConfig {
    ArchFamily family = ArchFamily::kLlamaLayout;
    std::string architecture;  // config.json "architectures"[0], e.g. "Qwen3ForCausalLM"
    std::string model_type;    // config.json "model_type"; empty when absent

    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;  // default: num_attention_heads
    int64_t head_dim = 0;             // default: hidden_size / num_attention_heads
    int64_t max_position_embeddings = 0;

    double rms_norm_eps = 1e-6;
    double rope_theta = 10000.0;
    RopeScaling rope_scaling;

    bool tie_word_embeddings = false;
    bool attention_bias = false;  // bias on q_proj, k_proj, v_proj (Qwen2/2.5 always)
    bool o_proj_bias = false;     // bias on o_proj (Llama/Qwen3 "attention_bias": true)
    bool qk_norm = false;         // RMSNorm on q and k per head before RoPE (Qwen3)

    std::optional<DType> torch_dtype;  // "torch_dtype" or "dtype"; nullopt when absent

    std::optional<int64_t> bos_token_id;
    std::vector<int64_t> eos_token_ids;  // an int or a list in config.json
    std::optional<int64_t> pad_token_id;

    // Sliding window (T37 Qwen2/Qwen3, ST6 Mistral); per-layer windows: models/attention_window.h.
    bool use_sliding_window = false;
    std::optional<int64_t> sliding_window;
    std::optional<int64_t> max_window_layers;

    GenerationDefaults generation;  // filled by load_model_config

    // Ids that end generation: generation_config.json's eos list when it has one, else
    // config.json's.
    [[nodiscard]] std::span<const int64_t> stop_token_ids() const noexcept;
};

// Parses and normalises config.json text. Errors name the field:
//   kParseError   invalid JSON, over 1 MiB, duplicate key, or a field of the wrong type
//   kOutOfRange   a size that is zero, negative, too large or inconsistent
//   kUnsupported  unknown or planned architecture, unbuilt RoPE scaling, a sliding-window setting
//                 the architecture does not have, non-SiLU activation, quantization, MLP bias
Result<ModelConfig> parse_model_config(std::string_view config_json);

// Parses generation_config.json text. Unknown keys are ignored (debug log); wrong types are
// kParseError naming the field. The result has present = true.
Result<GenerationDefaults> parse_generation_config(std::string_view generation_json);

// Reads `dir`/generation_config.json. Without that file the result is empty (present = false).
// Errors start with the file path.
Result<GenerationDefaults> load_generation_config(const std::filesystem::path& dir);

// Reads `dir`/config.json (required) and `dir`/generation_config.json (optional) and returns the
// normalised config with `generation` filled. Errors start with the file path; a missing
// config.json is kNotFound.
Result<ModelConfig> load_model_config(const std::filesystem::path& dir);

}  // namespace ulie::models
