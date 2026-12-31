// SPDX-License-Identifier: Apache-2.0
// ulie/config.h: the typed Config and load_config() (precedence default < file < env < flag).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/env.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie {

// Where a final value came from. Later sources win: default < file < env < flag.
enum class ConfigSource : uint8_t {
    kDefault = 0,
    kFile = 1,  // the TOML file named by --config or ULIE_CONFIG
    kEnv = 2,   // a ULIE_* environment variable
    kFlag = 3,  // a command-line flag
};

// "default", "file", "env", "flag".
std::string_view config_source_name(ConfigSource source) noexcept;

// The final value of one key, as text, and its source.
struct ConfigEntry {
    std::string key;
    std::string value;
    ConfigSource source = ConfigSource::kDefault;
};

// Every setting, typed. Fields are filled by load_config() from the key table defaults
// (src/core/config_keys.cpp is the one place defaults live); the initial values below only
// keep a default-constructed Config well defined.
struct Config {
    LogLevel log_level = LogLevel::kInfo;
    LogFormat log_format = LogFormat::kJson;
    std::string host;
    uint16_t port = 0;
    std::string model;           // model folder or GGUF file; empty: not set
    std::string tokenizer;       // folder with tokenizer.json for a GGUF file; empty: its own
    std::optional<DType> dtype;  // nullopt: "auto"
    std::string cpu_simd;        // "auto", "scalar", "avx2", "avx512" or "neon" (ULIE_CPU_SIMD)
    std::string force_impl;  // "op:impl[,op:impl]" (ULIE_FORCE_IMPL); checked by the ops registry
    std::string device;      // "auto", "cpu", "cuda:N" or "hip:N" (T25)
    std::string gpu_weight_dtype;  // "auto", "f32", "bf16", "f16", "int8" or "int4" (#59, T47)
    int64_t max_num_seqs = 0;
    int64_t max_num_batched_tokens = 0;
    std::string decode_graphs;      // "auto", "on" or "off": GPU decode steps as graphs (ST1)
    int64_t split_kv_chunk = 0;     // GPU split-KV decode attention range in keys; 0: off (ST7)
    std::string gpu_kv_dtype;       // "f32" or "int8": GPU KV cache storage (ST2)
    int64_t kv_cache_mib = 0;       // KV cache budget in MiB (the engine's block pool, CPU or GPU)
    bool chunked_prefill = true;    // split long prompts across steps (T30)
    bool prefix_caching = true;     // reuse cached KV blocks of shared prefixes (T31)
    std::string api_key_file;       // path only; the file is never read or printed here
    std::string api_key;            // secret: ULIE_API_KEY only, never a flag or file value (D18)
    std::string served_model_name;  // empty: the model's repo id or folder name
    int64_t max_model_len = 0;      // 0: the model's max_position_embeddings
    int64_t max_body_bytes = 0;
    int64_t max_queue = 0;             // 0: max_num_seqs
    int64_t admission_kv_percent = 0;  // KV budget of accepted requests; 0: off (T40)
    int64_t max_prompt_tokens = 0;     // 0: max_model_len
    int64_t max_output_tokens = 0;     // 0: max_model_len
    int64_t max_stop_strings = 0;
    int64_t max_stop_len = 0;
    int64_t max_messages = 0;
    int64_t max_n = 0;     // most answers per request; 1: n > 1 is off (ST3)
    bool logprobs = true;  // answer requests for log-probabilities (ST4)
    int64_t drain_timeout_s = 0;

    std::string config_file;           // the file that was read; empty: none
    std::vector<ConfigEntry> entries;  // one per key, in table order

    // The entry for `key`, or nullptr.
    [[nodiscard]] const ConfigEntry* entry(std::string_view key) const noexcept;
};

// A flag the command line set: key without the leading "--", and its text value.
struct ConfigFlag {
    std::string key;
    std::string value;
};

struct ConfigInputs {
    std::string config_file;        // from --config; empty: use ULIE_CONFIG from env, if set
    EnvVars env;                    // usually process_env(); tests pass their own
    std::vector<ConfigFlag> flags;  // flags in command-line order; a later one wins
};

// Builds the final Config: defaults, then the TOML file, then ULIE_* env vars, then flags.
// Errors (each names the key and the source):
//   kInvalidArgument  unknown key in the file, unknown ULIE_* env var, unknown flag key,
//                     or a value of the wrong type or out of range
//   kNotFound         the config file does not exist
//   kIoError          the config file exists but cannot be read
//   kParseError       the config file is not valid TOML for ULIE (sections, arrays, bad version)
// Env vars not starting with "ULIE_" are ignored. ULIE_CONFIG names the config file and is the
// only ULIE_* variable that is not a key.
Result<Config> load_config(const ConfigInputs& inputs);

// The final config as pretty JSON: {"config_file": path|null, "keys": {key: {"value", "source"}}}.
// Integers are JSON numbers; secret values are "<redacted>".
std::string config_to_json(const Config& config);

}  // namespace ulie
