// SPDX-License-Identifier: Apache-2.0
// gguf_text.cpp: check_token_list and read_stop_ids.

#include "gguf_text.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/printable.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr const char* kTokensKey = "tokenizer.ggml.tokens";
constexpr const char* kTypesKey = "tokenizer.ggml.token_type";
constexpr const char* kEosKey = "tokenizer.ggml.eos_token_id";

// tokenizer.ggml.token_type of an id no text uses (the GGUF specification, docs/gguf.md in ggml).
constexpr int64_t kUnusedToken = 5;

std::string quoted(const std::string& text) {
    return "\"" + printable(text) + "\"";
}

Status different(const std::string& what) {
    return Status::invalid_argument(
        what +
        "; the GGUF file and tokenizer.json are not from the same model. --tokenizer must name the "
        "folder with the Hugging Face files of this model");
}

}  // namespace

Status check_token_list(const loader::GgufFile& file, int64_t vocab_size, int32_t tokenizer_size,
                        const TokenText& text_of) {
    const loader::GgufValue* value = file.find_value(kTokensKey);
    const auto* tokens = value != nullptr ? std::get_if<std::vector<std::string>>(value) : nullptr;
    if (tokens == nullptr) {
        return Status::invalid_argument(
            std::string("GGUF key ") + kTokensKey +
            (value == nullptr ? " is missing" : " is not a string list") +
            ": the tokens cannot be compared with tokenizer.json");
    }
    if (static_cast<int64_t>(tokens->size()) != vocab_size) {
        return Status::invalid_argument(
            std::string("GGUF key ") + kTokensKey + " has " + std::to_string(tokens->size()) +
            " entries, the embedding table has " + std::to_string(vocab_size) + " rows");
    }
    const loader::GgufValue* types_value = file.find_value(kTypesKey);
    const auto* types =
        types_value != nullptr ? std::get_if<std::vector<int64_t>>(types_value) : nullptr;
    if (types_value != nullptr && (types == nullptr || types->size() != tokens->size())) {
        return Status::invalid_argument(
            std::string("GGUF key ") + kTypesKey +
            (types == nullptr ? std::string(" is not a list of signed integers")
                              : " has " + std::to_string(types->size()) + " entries for " +
                                    std::to_string(tokens->size()) + " tokens"));
    }

    std::size_t shared = 0;
    for (std::size_t i = 0; i < tokens->size(); ++i) {
        const std::string& in_file = (*tokens)[i];
        const std::optional<std::string> text = text_of(static_cast<int32_t>(i));
        if (text.has_value()) {
            if (*text != in_file) {
                return different("token id " + std::to_string(i) + " is " + quoted(in_file) +
                                 " in the GGUF file and " + quoted(*text) + " in tokenizer.json");
            }
            ++shared;
        } else if (types == nullptr || (*types)[i] != kUnusedToken) {
            return different("token id " + std::to_string(i) + " is " + quoted(in_file) +
                             " in the GGUF file, not marked unused in " + kTypesKey +
                             ", and tokenizer.json does not have it");
        }
    }
    if (shared < static_cast<std::size_t>(tokenizer_size)) {
        const std::optional<std::string> next = text_of(static_cast<int32_t>(tokens->size()));
        return different(
            next.has_value()
                ? "token id " + std::to_string(tokens->size()) + " is " + quoted(*next) +
                      " in tokenizer.json, past the last id of the GGUF file"
                : "tokenizer.json has " + std::to_string(tokenizer_size) + " tokens, only " +
                      std::to_string(shared) + " of them are in the GGUF file");
    }
    return {};
}

Result<StopIds> read_stop_ids(const loader::GgufFile& file, const std::filesystem::path& text_dir,
                              ModelConfig& config) {
    ULIE_ASSIGN_OR_RETURN(config.generation, load_generation_config(text_dir));
    const std::span<const int64_t> ids = config.stop_token_ids();
    for (const int64_t id : ids) {
        if (id < 0 || id >= config.vocab_size) {
            return Status::invalid_argument("stop id " + std::to_string(id) +
                                            " is outside the vocabulary of " +
                                            std::to_string(config.vocab_size) + " tokens");
        }
    }
    StopIds out;
    out.source = !config.generation.eos_token_ids.empty() ? "generation_config.json"
                 : !ids.empty()                           ? "gguf"
                                                          : "none";
    if (const auto eos = file.get_uint(kEosKey);
        eos.ok() && std::ranges::find(ids, static_cast<int64_t>(*eos)) == ids.end()) {
        out.missing_eos = static_cast<int64_t>(*eos);
    }
    return out;
}

}  // namespace ulie::models
