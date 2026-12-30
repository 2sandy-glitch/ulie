// SPDX-License-Identifier: Apache-2.0
// tools/quality/rounded_weights.h: a checkpoint seen through a GPU weight type, for the CPU model
// (T50). The CPU computes in FP32 only, so it cannot run BF16, FP16 or INT8 weights; this gives it
// the FP32 values those types hold after rounding. What is left out is the rounding of activations
// to 16 bits that a vendor GEMM does on a GPU.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"
#include "ulie/tensor_view.h"

namespace ulie::quality {

// The rules of GpuLlamaModel: kBF16 and kF16 round the projections, the embedding and the LM head;
// kI8 stores the projections in INT8 groups and the other two in BF16; kI4 is for a GPTQ or AWQ
// checkpoint, whose packed tensors stay as they are, with everything large that is not packed in
// BF16. Norms and biases stay as they are. One reader at a time: bytes() of a rounded tensor is
// valid until the next call.
class RoundedWeights final : public loader::WeightSource {
public:
    static Result<std::unique_ptr<RoundedWeights>> create(
        std::unique_ptr<loader::WeightSource> file, DType dtype);

    [[nodiscard]] std::span<const loader::TensorInfo> tensors() const noexcept override {
        return infos_;
    }

    [[nodiscard]] const loader::TensorInfo* find(std::string_view name) const noexcept override;
    // Empty when the tensor cannot be rounded; error() then says why.
    [[nodiscard]] std::span<const std::byte> bytes(
        const loader::TensorInfo& info) const noexcept override;
    [[nodiscard]] Result<TensorView> view(std::string_view name) const override;

    [[nodiscard]] std::span<const std::filesystem::path> files() const noexcept override {
        return file_->files();
    }

    [[nodiscard]] const Status& error() const noexcept { return error_; }

private:
    RoundedWeights(std::unique_ptr<loader::WeightSource> file, DType dtype)
        : file_(std::move(file)), dtype_(dtype) {}

    [[nodiscard]] Status round(const loader::TensorInfo& stored) const;

    std::unique_ptr<loader::WeightSource> file_;
    DType dtype_;
    std::vector<loader::TensorInfo> infos_;  // as file_'s, with the rounded tensors in FP32
    mutable std::vector<float> values_;      // the last rounded tensor
    mutable Status error_;
};

}  // namespace ulie::quality
