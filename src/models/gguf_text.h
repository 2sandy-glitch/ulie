// SPDX-License-Identifier: Apache-2.0
// models/gguf_text.h: the text side of a GGUF model (RFC-0009). Its tokenizer comes from a folder
// of Hugging Face files, so the two must belong together; that folder also says which ids stop a
// text.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// The text of a token id in tokenizer.json, nullopt for an id it does not have.
using TokenText = std::function<std::optional<std::string>(int32_t id)>;

// ok when `file` was made with the same tokenizer: its list tokenizer.ggml.tokens has `vocab_size`
// entries (the rows of the embedding table), each id of tokenizer.json has the same text there, and
// each further id has the type "unused" (5) in tokenizer.ggml.token_type: converters pad the list.
// `tokenizer_size` is the number of ids in tokenizer.json. Errors are kInvalidArgument and name the
// first id that differs, or the key.
Status check_token_list(const loader::GgufFile& file, int64_t vocab_size, int32_t tokenizer_size,
                        const TokenText& text_of);

// Where the stop ids of a GGUF model came from.
struct StopIds {
    std::string_view source;             // "generation_config.json", "gguf" or "none"
    std::optional<int64_t> missing_eos;  // the file's eos id, when the ids in use lack it
};

// Sets the stop ids of `config`, a config from gguf_model_config: the eos list of
// `text_dir`/generation_config.json, as for a safetensors model; without one, the eos, eot and eom
// ids of the file stay. kInvalidArgument for a stop id outside the vocabulary; else the errors of
// load_generation_config.
Result<StopIds> read_stop_ids(const loader::GgufFile& file, const std::filesystem::path& text_dir,
                              ModelConfig& config);

}  // namespace ulie::models
