// SPDX-License-Identifier: Apache-2.0
// model_files.cpp: find_model_files and check_text_files.

#include "model_files.h"

#include <filesystem>
#include <string_view>

#include "ulie/status.h"

namespace ulie::models {

namespace fs = std::filesystem;

std::string_view weight_format_name(WeightFormat format) noexcept {
    return format == WeightFormat::kGguf ? "gguf" : "safetensors";
}

Result<ModelFiles> find_model_files(const fs::path& model, const fs::path& /*tokenizer*/) {
    return ModelFiles{.format = WeightFormat::kSafetensors, .weights = model, .text_dir = model};
}

Status check_text_files(const ModelFiles& /*files*/) {
    return {};
}

}  // namespace ulie::models
