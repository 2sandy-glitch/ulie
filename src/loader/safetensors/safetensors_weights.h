// SPDX-License-Identifier: Apache-2.0
// safetensors_weights.h: SafetensorsWeights, the WeightSource over one or more safetensors files.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "common/mapped_file.h"
#include "ulie/loader.h"
#include "ulie/status.h"
#include "ulie/tensor_view.h"

namespace ulie::loader::detail {

// Owns the mapped files and the merged, name-sorted tensor table. Built only by open().
class SafetensorsWeights final : public WeightSource {
public:
    // See WeightSource::open_safetensors for the accepted paths and the errors.
    static Result<std::unique_ptr<WeightSource>> open(const std::filesystem::path& path,
                                                      const OpenOptions& options);

    SafetensorsWeights(std::vector<std::filesystem::path> files, std::vector<MappedFile> maps,
                       std::vector<TensorInfo> tensors);

    [[nodiscard]] std::span<const TensorInfo> tensors() const noexcept override { return tensors_; }

    [[nodiscard]] const TensorInfo* find(std::string_view name) const noexcept override;
    [[nodiscard]] std::span<const std::byte> bytes(const TensorInfo& info) const noexcept override;
    void release(const TensorInfo& info) const noexcept override;
    [[nodiscard]] Result<TensorView> view(std::string_view name) const override;

    [[nodiscard]] std::span<const std::filesystem::path> files() const noexcept override {
        return files_;
    }

private:
    std::vector<std::filesystem::path> files_;
    std::vector<MappedFile> maps_;     // same order as files_
    std::vector<TensorInfo> tensors_;  // sorted by name, unique
};

}  // namespace ulie::loader::detail
