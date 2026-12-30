// SPDX-License-Identifier: Apache-2.0
// tools/quality/device_model.h: one model with one weight type on one device, and the walk over
// the scored positions of a text (T50). Another weight format needs a branch in load(); nothing
// else in this folder knows how weights are stored.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include <nlohmann/json.hpp>

#include "models/cpu/llama_cpu_model.h"
#include "reference_file.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::quality {

struct DeviceModelOptions {
    std::filesystem::path model;  // a folder with config.json and safetensors, or a GGUF file
    std::string model_id;         // "" : taken from the path (describe_model)
    std::string device = "cpu";   // "cpu", "cuda:N", "hip:N"; a GGUF file runs on the CPU only
    // kF32, kBF16, kF16 or kI8; kI4 for a GPTQ or AWQ checkpoint, and only for one; empty for a
    // GGUF file, which has a type for every tensor.
    std::optional<DType> weights = DType::kF32;
    std::size_t chunk_tokens = 0;  // longest sequence
    std::size_t batch = 0;         // most tokens, and most rows of logits, in one step
    // Kernels by name on either device, as ULIE_FORCE_IMPL ("gemm:generic"). "": the usual choice.
    std::string force_impl;
    Logger* logger = nullptr;
};

class DeviceModel {
public:
    // Errors: those of the loader and the model; kUnsupported for a device this build or machine
    // does not have; kInvalidArgument for a bad force_impl and for a weight type that the model
    // does not have.
    static Result<std::unique_ptr<DeviceModel>> load(const DeviceModelOptions& options);

    DeviceModel() = default;
    DeviceModel(const DeviceModel&) = delete;
    DeviceModel& operator=(const DeviceModel&) = delete;
    DeviceModel(DeviceModel&&) = delete;
    DeviceModel& operator=(DeviceModel&&) = delete;
    virtual ~DeviceModel() = default;

    [[nodiscard]] virtual const models::ModelConfig& config() const = 0;
    // As LlamaCpuModel::forward_paged, with the KV cache inside.
    virtual Status forward(const models::cpu::PagedBatch& batch, std::span<float> logits) = 0;

    // Model, weight type, device and kernels, for the reference file and the report.
    [[nodiscard]] const nlohmann::json& about() const { return about_; }

protected:
    nlohmann::json about_;
};

// {"id", "revision", "config_sha256", "tokenizer_sha256", "shape"}; for a GGUF file
// {"id", "revision", "file_sha256", "shape"}. id and revision come from a Hugging Face cache path;
// any other folder or file gives its own name only, never its path.
Result<nlohmann::json> describe_model(const std::filesystem::path& model, const std::string& id,
                                      const models::ModelConfig& config);

// The logits at one scored position, and the token that comes next in the text.
using RowFn = std::function<Status(std::span<const float> logits, int32_t next)>;

// Runs every chunk of `plan` as its own sequence, at most `batch` tokens per step, and hands over
// the scored rows in order. `on_chunk` (optional) is called after each chunk.
Status for_each_row(DeviceModel& model, const ChunkPlan& plan, std::size_t batch, const RowFn& row,
                    const std::function<void(std::size_t done)>& on_chunk = {});

}  // namespace ulie::quality
