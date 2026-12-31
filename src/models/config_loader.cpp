// SPDX-License-Identifier: Apache-2.0
// config_loader.cpp: load_model_config and load_generation_config, which read a model folder's
// config.json and generation_config.json.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "common/mapped_file.h"
#include "int4_checkpoint.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

namespace fs = std::filesystem;

constexpr uintmax_t kMaxJsonFileBytes = uintmax_t{1} << 20;

// The file's text, with its size checked before reading. Errors start with the path.
Result<std::string> read_small_file(const fs::path& path) {
    std::error_code ec;
    const uintmax_t size = fs::file_size(path, ec);
    if (ec) {
        return Status::not_found(path.string() + ": cannot read: " + ec.message());
    }
    if (size > kMaxJsonFileBytes) {
        return Status::parse_error(path.string() + ": file is " + std::to_string(size) +
                                   " bytes, over the " + std::to_string(kMaxJsonFileBytes) +
                                   "-byte limit");
    }
    ULIE_ASSIGN_OR_RETURN(const loader::detail::MappedFile file,
                          loader::detail::MappedFile::open(path, loader::MapMode::kRead));
    const auto bytes = file.bytes();
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

Status with_path(const fs::path& path, const Status& status) {
    return {status.code(), path.string() + ": " + std::string(status.message())};
}

// The engine compares stop ids with sampled ids as 32-bit numbers, so an id outside the vocabulary
// could stop at the wrong token. `source` is the file that the ids in use come from.
Status check_stop_ids(const fs::path& source, const ModelConfig& config) {
    for (const int64_t id : config.stop_token_ids()) {
        if (id < 0 || id >= config.vocab_size) {
            return Status::out_of_range(source.string() + ": eos_token_id " + std::to_string(id) +
                                        " is outside the vocabulary (0 to " +
                                        std::to_string(config.vocab_size - 1) + ")");
        }
    }
    return Status();
}

// Reads both files. `parse` turns the text of config.json into a T, and `model`
// finds the ModelConfig in it.
template <class T, class Parse, class Model>
Result<T> load_config(const fs::path& dir, const Parse& parse, const Model& model) {
    const fs::path config_path = dir / "config.json";
    std::error_code ec;
    if (!fs::is_regular_file(config_path, ec)) {
        return Status::not_found(config_path.string() +
                                 ": not found; a model folder needs config.json");
    }
    ULIE_ASSIGN_OR_RETURN(const std::string config_text, read_small_file(config_path));
    Result<T> config = parse(config_text);
    if (!config.ok()) {
        return with_path(config_path, config.status());
    }
    const fs::path generation_path = dir / "generation_config.json";
    ULIE_ASSIGN_OR_RETURN(model(*config).generation, load_generation_config(dir));
    const ModelConfig& checked = model(*config);
    const bool from_config = checked.generation.eos_token_ids.empty();
    ULIE_RETURN_IF_ERROR(check_stop_ids(from_config ? config_path : generation_path, checked));
    return config;
}

}  // namespace

Result<GenerationDefaults> load_generation_config(const fs::path& dir) {
    const fs::path path = dir / "generation_config.json";
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        return GenerationDefaults{};
    }
    ULIE_ASSIGN_OR_RETURN(const std::string text, read_small_file(path));
    Result<GenerationDefaults> generation = parse_generation_config(text);
    if (!generation.ok()) {
        return with_path(path, generation.status());
    }
    return generation;
}

Result<ModelConfig> load_model_config(const fs::path& dir) {
    return load_config<ModelConfig>(dir, parse_model_config,
                                    [](ModelConfig& c) -> ModelConfig& { return c; });
}

Result<CheckpointConfig> load_checkpoint_config(const fs::path& dir) {
    return load_config<CheckpointConfig>(
        dir, parse_checkpoint_config, [](CheckpointConfig& c) -> ModelConfig& { return c.model; });
}

}  // namespace ulie::models
