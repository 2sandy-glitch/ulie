// SPDX-License-Identifier: Apache-2.0
// model_files.cpp: find_model_files and check_text_files.

#include "model_files.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "ulie/status.h"

namespace ulie::models {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kGgufMagic = "GGUF";
constexpr std::size_t kMaxListed = 10;  // GGUF files named in one message

bool has_gguf_extension(const fs::path& path) {
    std::string ext = path.extension().string();
    std::ranges::transform(ext, ext.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return ext == ".gguf";
}

Result<bool> starts_with_gguf(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        return Status::io_error(file.string() + ": cannot read");
    }
    std::array<char, kGgufMagic.size()> head{};
    in.read(head.data(), head.size());
    return in.gcount() == static_cast<std::streamsize>(head.size()) &&
           std::string_view(head.data(), head.size()) == kGgufMagic;
}

// "a.gguf, b.gguf" for the GGUF files (by name) directly in `dir`; empty when there is none.
std::string list_gguf_files(const fs::path& dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator();
         it.increment(ec)) {
        if (has_gguf_extension(it->path())) {
            names.push_back(it->path().filename().string());
        }
    }
    std::ranges::sort(names);
    std::string out;
    for (std::size_t i = 0; i < std::min(names.size(), kMaxListed); ++i) {
        out += (i == 0 ? "" : ", ") + names[i];
    }
    if (names.size() > kMaxListed) {
        out += " and " + std::to_string(names.size() - kMaxListed) + " more";
    }
    return out;
}

}  // namespace

std::string_view weight_format_name(WeightFormat format) noexcept {
    return format == WeightFormat::kGguf ? "gguf" : "safetensors";
}

Result<ModelFiles> find_model_files(const fs::path& model, const fs::path& tokenizer) {
    std::error_code ec;
    if (fs::is_regular_file(model, ec)) {
        ULIE_ASSIGN_OR_RETURN(const bool gguf, starts_with_gguf(model));
        if (!gguf) {
            return Status::unsupported(
                model.string() +
                ": not a GGUF file (it does not start with \"GGUF\"); --model takes a GGUF file or "
                "the folder of a safetensors model");
        }
        fs::path text_dir = tokenizer;
        if (text_dir.empty()) {
            text_dir = model.has_parent_path() ? model.parent_path() : fs::path(".");
        }
        return ModelFiles{.format = WeightFormat::kGguf, .weights = model, .text_dir = text_dir};
    }
    const bool is_dir = fs::is_directory(model, ec);
    if (!is_dir && has_gguf_extension(model)) {
        return Status::not_found(model.string() + ": no such file");
    }
    if (is_dir && !fs::exists(model / "config.json", ec)) {
        if (const std::string names = list_gguf_files(model); !names.empty()) {
            return Status::not_found(model.string() +
                                     ": no config.json, so this is not a safetensors model; name "
                                     "one of its GGUF files in --model: " +
                                     names);
        }
    }
    if (!tokenizer.empty()) {
        return Status::invalid_argument("--tokenizer goes with a GGUF file; the folder " +
                                        model.string() + " has its own tokenizer files");
    }
    return ModelFiles{.format = WeightFormat::kSafetensors, .weights = model, .text_dir = model};
}

Status check_text_files(const ModelFiles& files) {
    std::error_code ec;
    if (files.format != WeightFormat::kGguf ||
        fs::is_regular_file(files.text_dir / "tokenizer.json", ec)) {
        return {};
    }
    return Status::not_found(
        "no tokenizer.json in " + files.text_dir.string() +
        ". A GGUF model takes its text from the Hugging Face files of the same model: "
        "tokenizer.json, tokenizer_config.json and generation_config.json (about 11 MB). Get them "
        "from the repository of the original model, for example with `hf download OWNER/MODEL "
        "tokenizer.json tokenizer_config.json generation_config.json`, and give their folder with "
        "--tokenizer");
}

}  // namespace ulie::models
