// SPDX-License-Identifier: Apache-2.0
// models/model_files.h: which files a --model path stands for: a Hugging Face folder with
// safetensors weights, or a llama.cpp GGUF file with a folder for its text (RFC-0009).
#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>

#include "ulie/status.h"

namespace ulie::models {

enum class WeightFormat : uint8_t {
    kSafetensors = 0,  // a folder: config.json, *.safetensors and the text files
    kGguf = 1,         // one GGUF file: weights and config
};

// "safetensors", "gguf".
std::string_view weight_format_name(WeightFormat format) noexcept;

struct ModelFiles {
    WeightFormat format = WeightFormat::kSafetensors;
    std::filesystem::path weights;   // the folder, or the GGUF file
    std::filesystem::path text_dir;  // tokenizer.json, the chat template, generation_config.json
};

// `model` is the --model path, `tokenizer` the --tokenizer folder (empty: not given). A folder is a
// safetensors model with its own text files. A file must start with the bytes "GGUF", whatever its
// name; its text files are in `tokenizer`, by default the folder in its path. Errors:
//   kInvalidArgument  --tokenizer with a safetensors folder (bad usage)
//   kUnsupported      a file of another format
//   kNotFound         no such .gguf file, or a folder that holds only GGUF files: the message lists
//                     them, because picking one would be a guess
// A missing folder is not an error here: the safetensors loader names what it lacks.
Result<ModelFiles> find_model_files(const std::filesystem::path& model,
                                    const std::filesystem::path& tokenizer);

// kNotFound when a GGUF model has no tokenizer.json: names the files it takes its text from and
// where to get them. For commands that read or write text; ok for a safetensors folder.
Status check_text_files(const ModelFiles& files);

}  // namespace ulie::models
