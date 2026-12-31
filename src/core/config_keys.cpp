// SPDX-License-Identifier: Apache-2.0
// config_keys.cpp: the config key table (one row per setting) and value validation.

#include "ulie/config_keys.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "ulie/config.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie {

namespace {

constexpr std::array<std::string_view, 5> kLogLevels = {"trace", "debug", "info", "warn", "error"};
constexpr std::array<std::string_view, 2> kLogFormats = {"json", "text"};
constexpr std::array<std::string_view, 4> kDTypes = {"auto", "f32", "f16", "bf16"};
constexpr std::array<std::string_view, 5> kCpuSimd = {"auto", "scalar", "avx2", "avx512", "neon"};
constexpr std::array<std::string_view, 2> kOnOff = {"on", "off"};
constexpr std::array<std::string_view, 3> kAutoOnOff = {"auto", "on", "off"};
constexpr std::array<std::string_view, 2> kKvDtypes = {"f32", "int8"};

// Parses all of `text` as a decimal integer. from_chars takes a [first, last) range, so the
// missing null terminator that bugprone-suspicious-stringview-data-usage warns about is fine.
bool parse_whole_int(std::string_view text, int64_t& value) noexcept {
    const char* first = text.data();
    const char* last = first + text.size();
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
    const auto [ptr, ec] = std::from_chars(first, last, value);
    return !text.empty() && ec == std::errc{} && ptr == last;
}

// For apply(): validate_config_value() has already checked the text.
int64_t to_int(std::string_view text) noexcept {
    int64_t value = 0;
    static_cast<void>(parse_whole_int(text, value));
    return value;
}

// ---- The table --------------------------------------------------------------------------------
// One row per key. `apply` receives text that already passed validate_config_value().
// Help text is shown by `ulie --help`; keep it short.
constexpr std::array<ConfigKeySpec, 34> kKeys{{
    {.name = "log-level",
     .env = "ULIE_LOG_LEVEL",
     .type = ConfigValueType::kEnum,
     .default_value = "info",
     .help = "Lowest log level written",
     .choices = kLogLevels,
     .apply = [](Config& c, std::string_view t) -> Status {
         ULIE_ASSIGN_OR_RETURN(c.log_level, parse_log_level(t));
         return {};
     },
     .render = [](const Config& c) { return std::string(log_level_name(c.log_level)); }},
    {.name = "log-format",
     .env = "ULIE_LOG_FORMAT",
     .type = ConfigValueType::kEnum,
     .default_value = "json",
     .help = "Log line format: json for machines (one object per line), text for people",
     .choices = kLogFormats,
     .apply = [](Config& c, std::string_view t) -> Status {
         ULIE_ASSIGN_OR_RETURN(c.log_format, parse_log_format(t));
         return {};
     },
     .render = [](const Config& c) { return std::string(log_format_name(c.log_format)); }},
    {.name = "host",
     .env = "ULIE_HOST",
     .type = ConfigValueType::kString,
     .default_value = "127.0.0.1",
     .help = "Address the server listens on",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.host = t;
         return {};
     },
     .render = [](const Config& c) { return c.host; }},
    {.name = "port",
     .env = "ULIE_PORT",
     .type = ConfigValueType::kInt,
     .default_value = "8000",
     .help = "HTTP port of the server; 0 picks a free port (the chosen one is printed)",
     .min_value = 0,
     .max_value = std::numeric_limits<uint16_t>::max(),
     .apply = [](Config& c, std::string_view t) -> Status {
         c.port = static_cast<uint16_t>(to_int(t));
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.port); }},
    {.name = "model",
     .env = "ULIE_MODEL",
     .type = ConfigValueType::kPath,
     .default_value = "",
     .help = "Model: a Hugging Face folder (safetensors, config, tokenizer) or a GGUF file (CPU)",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.model = t;
         return {};
     },
     .render = [](const Config& c) { return c.model; }},
    {.name = "tokenizer",
     .env = "ULIE_TOKENIZER",
     .type = ConfigValueType::kPath,
     .default_value = "",
     .help = "Folder with tokenizer.json for a GGUF model; empty: the folder of the GGUF file",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.tokenizer = t;
         return {};
     },
     .render = [](const Config& c) { return c.tokenizer; }},
    {.name = "dtype",
     .env = "ULIE_DTYPE",
     .type = ConfigValueType::kEnum,
     .default_value = "auto",
     .help = "Weight and compute type; auto picks the best the device supports",
     .choices = kDTypes,
     .apply = [](Config& c, std::string_view t) -> Status {
         if (t == "auto") {
             c.dtype.reset();
             return {};
         }
         ULIE_ASSIGN_OR_RETURN(c.dtype, parse_dtype(t));
         return {};
     },
     .render =
         [](const Config& c) {
             return c.dtype ? std::string(dtype_name(*c.dtype)) : std::string("auto");
         }},
    {.name = "cpu-simd",
     .env = "ULIE_CPU_SIMD",
     .type = ConfigValueType::kEnum,
     .default_value = "auto",
     .help = "CPU kernel SIMD level; auto picks the best this CPU runs (others are for testing)",
     .choices = kCpuSimd,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.cpu_simd = t;
         return {};
     },
     .render = [](const Config& c) { return c.cpu_simd; }},
    {.name = "force-impl",
     .env = "ULIE_FORCE_IMPL",
     .type = ConfigValueType::kString,
     .default_value = "",
     .help = "Force kernels per op for tests and A/B runs: op:impl[,op:impl] (e.g. gemm:blocked); "
             "one the device cannot run falls back with a warning",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.force_impl = t;
         return {};
     },
     .render = [](const Config& c) { return c.force_impl; }},
    {.name = "gpu-weight-dtype",
     .env = "ULIE_GPU_WEIGHT_DTYPE",
     .type = ConfigValueType::kString,
     .default_value = "auto",
     .help = "How a GPU stores the model's large weights: auto (bf16 where the GPU has bf16 maths, "
             "else f16, else f32; a GPTQ or AWQ checkpoint stays int4), f32, bf16, f16, int8 "
             "(quantised at load time, never picked by auto) or int4 (GPTQ and AWQ checkpoints "
             "only). Activations and the KV cache stay f32",
     .apply = [](Config& c, std::string_view t) -> Status {
         if (t != "auto" && t != "f32" && t != "bf16" && t != "f16" && t != "int8" && t != "int4") {
             return Status::invalid_argument("must be auto, f32, bf16, f16, int8 or int4; got \"" +
                                             std::string(t) + "\"");
         }
         c.gpu_weight_dtype = t;
         return {};
     },
     .render = [](const Config& c) { return c.gpu_weight_dtype; }},
    {.name = "device",
     .env = "ULIE_DEVICE",
     .type = ConfigValueType::kString,
     .default_value = "auto",
     .help = "Where the model runs: auto (the first GPU when this build has a GPU backend and one "
             "is present, else cpu), cpu, cuda:N or hip:N",
     .apply = [](Config& c, std::string_view t) -> Status {
         const auto numbered = [t](std::string_view prefix) {
             if (!t.starts_with(prefix) || t.size() == prefix.size() ||
                 t.size() > prefix.size() + 3) {
                 return false;
             }
             return std::all_of(t.begin() + static_cast<long>(prefix.size()), t.end(),
                                [](char ch) { return ch >= '0' && ch <= '9'; });
         };
         if (t != "auto" && t != "cpu" && !numbered("cuda:") && !numbered("hip:")) {
             return Status::invalid_argument("must be auto, cpu, cuda:N or hip:N; got \"" +
                                             std::string(t) + "\"");
         }
         c.device = t;
         return {};
     },
     .render = [](const Config& c) { return c.device; }},
    {.name = "max-num-seqs",
     .env = "ULIE_MAX_NUM_SEQS",
     .type = ConfigValueType::kInt,
     .default_value = "64",
     .help = "Most requests in one engine step",
     .min_value = 1,
     .max_value = 1 << 20,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_num_seqs = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_num_seqs); }},
    {.name = "max-num-batched-tokens",
     .env = "ULIE_MAX_NUM_BATCHED_TOKENS",
     .type = ConfigValueType::kInt,
     .default_value = "2048",
     .help = "Token budget per engine step",
     .min_value = 1,
     .max_value = 1 << 24,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_num_batched_tokens = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_num_batched_tokens); }},
    {.name = "split-kv-chunk",
     .env = "ULIE_SPLIT_KV_CHUNK",
     .type = ConfigValueType::kInt,
     .default_value = "256",
     .help = "GPU decode attention: split contexts longer than this many keys into ranges that run "
             "in parallel and merge exactly; 0 turns split-KV off",
     .min_value = 0,
     .max_value = 1 << 20,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.split_kv_chunk = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.split_kv_chunk); }},
    {.name = "decode-graphs",
     .env = "ULIE_DECODE_GRAPHS",
     .type = ConfigValueType::kEnum,
     .default_value = "auto",
     .help = "GPU decode steps: record each step shape once as a CUDA/HIP graph and replay it "
             "with one launch (on), or launch every kernel (off); auto is on with CUDA. Output is "
             "the same either way",
     .choices = kAutoOnOff,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.decode_graphs = t;
         return {};
     },
     .render = [](const Config& c) { return c.decode_graphs; }},
    {.name = "gpu-kv-dtype",
     .env = "ULIE_GPU_KV_DTYPE",
     .type = ConfigValueType::kEnum,
     .default_value = "f32",
     .help = "How a GPU stores the KV cache: f32, or int8 (int8 values and FP16 keys: about 2.6 "
             "times the tokens in the same memory; can change the output slightly). The CPU always "
             "uses f32",
     .choices = kKvDtypes,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.gpu_kv_dtype = t;
         return {};
     },
     .render = [](const Config& c) { return c.gpu_kv_dtype; }},
    {.name = "kv-cache-mib",
     .env = "ULIE_KV_CACHE_MIB",
     .type = ConfigValueType::kInt,
     .default_value = "2048",
     .help = "Memory for the KV cache in MiB; sets how many tokens the running requests can hold",
     .min_value = 1,
     .max_value = 1 << 20,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.kv_cache_mib = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.kv_cache_mib); }},
    {.name = "chunked-prefill",
     .env = "ULIE_CHUNKED_PREFILL",
     .type = ConfigValueType::kEnum,
     .default_value = "on",
     .help = "Split long prompts across engine steps (on); off needs max-num-batched-tokens to "
             "hold prompt plus max_tokens",
     .choices = kOnOff,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.chunked_prefill = t == "on";
         return {};
     },
     .render = [](const Config& c) { return std::string(c.chunked_prefill ? "on" : "off"); }},
    {.name = "prefix-caching",
     .env = "ULIE_PREFIX_CACHING",
     .type = ConfigValueType::kEnum,
     .default_value = "on",
     .help = "Reuse cached KV blocks for prompts that share a prefix (on); output is the same "
             "either way",
     .choices = kOnOff,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.prefix_caching = t == "on";
         return {};
     },
     .render = [](const Config& c) { return std::string(c.prefix_caching ? "on" : "off"); }},
    {.name = "api-key-file",
     .env = "ULIE_API_KEY_FILE",
     .type = ConfigValueType::kPath,
     .default_value = "",
     .help = "File holding the API key(s); the path is shown, the contents never are",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.api_key_file = t;
         return {};
     },
     .render = [](const Config& c) { return c.api_key_file; }},
    {.name = "api-key",
     .env = "ULIE_API_KEY",
     .type = ConfigValueType::kString,
     .default_value = "",
     .help = "Server API key (secret: environment only, never a flag or file value)",
     .secret = true,
     .env_only = true,
     .env_only_hint = "--api-key-file",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.api_key = t;
         return {};
     },
     .render = [](const Config& c) { return c.api_key; }},
    {.name = "served-model-name",
     .env = "ULIE_SERVED_MODEL_NAME",
     .type = ConfigValueType::kString,
     .default_value = "",
     .help = "Model name the API reports and requests must use; empty: repo id or folder name",
     .apply = [](Config& c, std::string_view t) -> Status {
         c.served_model_name = t;
         return {};
     },
     .render = [](const Config& c) { return c.served_model_name; }},
    {.name = "max-model-len",
     .env = "ULIE_MAX_MODEL_LEN",
     .type = ConfigValueType::kInt,
     .default_value = "0",
     .help = "Most tokens per sequence (prompt + output); 0: the model's limit",
     .min_value = 0,
     .max_value = 1 << 24,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_model_len = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_model_len); }},
    {.name = "max-body-bytes",
     .env = "ULIE_MAX_BODY_BYTES",
     .type = ConfigValueType::kInt,
     .default_value = "8388608",
     .help = "Largest HTTP request body; larger gets 413",
     .min_value = 1024,
     .max_value = 1 << 30,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_body_bytes = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_body_bytes); }},
    {.name = "max-queue",
     .env = "ULIE_MAX_QUEUE",
     .type = ConfigValueType::kInt,
     .default_value = "0",
     .help = "Most requests waiting for the engine; more get 503; 0: max-num-seqs",
     .min_value = 0,
     .max_value = 1 << 20,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_queue = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_queue); }},
    {.name = "admission-kv-percent",
     .env = "ULIE_ADMISSION_KV_PERCENT",
     .type = ConfigValueType::kInt,
     .default_value = "400",
     .help = "KV cache that accepted requests may ask for, in percent of the pool; more get 503; "
             "0 turns the check off",
     .min_value = 0,
     .max_value = 100000,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.admission_kv_percent = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.admission_kv_percent); }},
    {.name = "max-prompt-tokens",
     .env = "ULIE_MAX_PROMPT_TOKENS",
     .type = ConfigValueType::kInt,
     .default_value = "0",
     .help = "Most prompt tokens per request; 0: max-model-len",
     .min_value = 0,
     .max_value = 1 << 24,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_prompt_tokens = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_prompt_tokens); }},
    {.name = "max-output-tokens",
     .env = "ULIE_MAX_OUTPUT_TOKENS",
     .type = ConfigValueType::kInt,
     .default_value = "0",
     .help = "Largest max_tokens a request may ask for; 0: max-model-len",
     .min_value = 0,
     .max_value = 1 << 24,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_output_tokens = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_output_tokens); }},
    {.name = "max-stop-strings",
     .env = "ULIE_MAX_STOP_STRINGS",
     .type = ConfigValueType::kInt,
     .default_value = "8",
     .help = "Most stop strings per request",
     .min_value = 0,
     .max_value = 1024,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_stop_strings = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_stop_strings); }},
    {.name = "max-stop-len",
     .env = "ULIE_MAX_STOP_LEN",
     .type = ConfigValueType::kInt,
     .default_value = "256",
     .help = "Longest stop string in bytes",
     .min_value = 1,
     .max_value = 65536,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_stop_len = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_stop_len); }},
    {.name = "max-messages",
     .env = "ULIE_MAX_MESSAGES",
     .type = ConfigValueType::kInt,
     .default_value = "1024",
     .help = "Most chat messages per request",
     .min_value = 1,
     .max_value = 1 << 20,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_messages = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_messages); }},
    {.name = "max-n",
     .env = "ULIE_MAX_N",
     .type = ConfigValueType::kInt,
     .default_value = "8",
     .help = "Most answers (n) per request, also capped by max-num-seqs; 1 turns n > 1 off",
     .min_value = 1,
     .max_value = 128,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.max_n = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.max_n); }},
    {.name = "logprobs",
     .env = "ULIE_LOGPROBS",
     .type = ConfigValueType::kEnum,
     .default_value = "on",
     .help = "Answer requests for log-probabilities (on); off refuses them with 400",
     .choices = kOnOff,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.logprobs = t == "on";
         return {};
     },
     .render = [](const Config& c) { return std::string(c.logprobs ? "on" : "off"); }},
    {.name = "drain-timeout-s",
     .env = "ULIE_DRAIN_TIMEOUT_S",
     .type = ConfigValueType::kInt,
     .default_value = "30",
     .help = "Seconds ulie serve waits for running requests on SIGINT or SIGTERM",
     .min_value = 0,
     .max_value = 3600,
     .apply = [](Config& c, std::string_view t) -> Status {
         c.drain_timeout_s = to_int(t);
         return {};
     },
     .render = [](const Config& c) { return std::to_string(c.drain_timeout_s); }},
}};

size_t edit_distance(std::string_view a, std::string_view b) {
    std::vector<size_t> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) {
        row[j] = j;
    }
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t diagonal = row[0];
        row[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t above = row[j];
            const size_t cost = a[i - 1] == b[j - 1] ? 0 : 1;
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + cost});
            diagonal = above;
        }
    }
    return row[b.size()];
}

std::string join(std::span<const std::string_view> items) {
    std::string out;
    for (const std::string_view item : items) {
        if (!out.empty()) {
            out += ", ";
        }
        out += item;
    }
    return out;
}

}  // namespace

std::string_view config_value_type_name(ConfigValueType type) noexcept {
    switch (type) {
        case ConfigValueType::kString:
            return "string";
        case ConfigValueType::kPath:
            return "path";
        case ConfigValueType::kInt:
            return "int";
        case ConfigValueType::kEnum:
            return "enum";
    }
    return "unknown";
}

std::span<const ConfigKeySpec> config_keys() noexcept {
    return kKeys;
}

const ConfigKeySpec* find_config_key(std::string_view name) noexcept {
    for (const ConfigKeySpec& spec : kKeys) {
        if (spec.name == name) {
            return &spec;
        }
    }
    return nullptr;
}

const ConfigKeySpec* find_config_key_by_env(std::string_view env) noexcept {
    for (const ConfigKeySpec& spec : kKeys) {
        if (spec.env == env) {
            return &spec;
        }
    }
    return nullptr;
}

std::string_view nearest_config_key(std::string_view name) noexcept {
    // Close means at most a third of the name changed (and at least one edit allowed).
    const size_t limit = std::max<size_t>(1, name.size() / 3);
    std::string_view best;
    size_t best_distance = limit + 1;
    try {
        for (const ConfigKeySpec& spec : kKeys) {
            const size_t d = edit_distance(name, spec.name);
            if (d < best_distance) {
                best_distance = d;
                best = spec.name;
            }
        }
    } catch (...) {
        return {};  // allocation failure: no hint
    }
    return best;
}

Status validate_config_value(const ConfigKeySpec& spec, std::string_view text) {
    switch (spec.type) {
        case ConfigValueType::kString:
        case ConfigValueType::kPath:
            return {};
        case ConfigValueType::kInt: {
            int64_t value = 0;
            if (!parse_whole_int(text, value)) {
                return Status::invalid_argument("must be an integer, got \"" + std::string(text) +
                                                "\"");
            }
            if (value < spec.min_value || value > spec.max_value) {
                return Status::invalid_argument(
                    "must be between " + std::to_string(spec.min_value) + " and " +
                    std::to_string(spec.max_value) + ", got " + std::string(text));
            }
            return {};
        }
        case ConfigValueType::kEnum:
            if (std::ranges::find(spec.choices, text) != spec.choices.end()) {
                return {};
            }
            return Status::invalid_argument("must be one of " + join(spec.choices) + "; got \"" +
                                            std::string(text) + "\"");
    }
    return Status::internal("unknown config value type");
}

std::string_view displayed_config_value(const ConfigKeySpec& spec,
                                        std::string_view value) noexcept {
    return spec.secret && !value.empty() ? std::string_view("<redacted>") : value;
}

}  // namespace ulie
