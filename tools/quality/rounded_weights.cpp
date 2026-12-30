// SPDX-License-Identifier: Apache-2.0
// rounded_weights.cpp: rounds large weights to a GPU weight type and widens them back to FP32.

#include "rounded_weights.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/weight_store.h"
#include "models/quantize_q8.h"

namespace ulie::quality {

namespace {

bool is_projection(std::string_view name) {
    return name.ends_with("_proj.weight");
}

bool is_rounded(const loader::TensorInfo& t) {
    return t.shape.size() == 2 && (is_projection(t.name) || t.name == "model.embed_tokens.weight" ||
                                   t.name == "lm_head.weight");
}

std::size_t count(const loader::TensorInfo& t) {
    return static_cast<std::size_t>(t.nbytes) / dtype_size(t.dtype);
}

}  // namespace

Result<std::unique_ptr<RoundedWeights>> RoundedWeights::create(
    std::unique_ptr<loader::WeightSource> file, DType dtype) {
    if (dtype != DType::kBF16 && dtype != DType::kF16 && dtype != DType::kI8 &&
        dtype != DType::kI4) {
        return Status::unsupported("no rounding rule for weights in " +
                                   std::string(dtype_name(dtype)));
    }
    std::unique_ptr<RoundedWeights> w(new RoundedWeights(std::move(file), dtype));
    for (loader::TensorInfo t : w->file_->tensors()) {
        if (is_rounded(t)) {
            t.nbytes = count(t) * sizeof(float);
            t.dtype = DType::kF32;
        }
        w->infos_.push_back(std::move(t));
    }
    return w;
}

const loader::TensorInfo* RoundedWeights::find(std::string_view name) const noexcept {
    const auto it = std::ranges::lower_bound(
        infos_, name, {}, [](const loader::TensorInfo& t) { return std::string_view(t.name); });
    return it != infos_.end() && it->name == name ? &*it : nullptr;
}

Status RoundedWeights::round(const loader::TensorInfo& stored) const {
    const auto bytes = file_->bytes(stored);
    values_.resize(count(stored));
    if (dtype_ != DType::kI8 || !is_projection(stored.name)) {
        const DType half = dtype_ == DType::kF16 ? DType::kF16 : DType::kBF16;
        std::vector<uint16_t> bits(values_.size());
        ULIE_RETURN_IF_ERROR(models::cpu::convert_tensor_to_half(stored, bytes, half, bits));
        const auto widen =
            half == DType::kF16 ? ulie::cpu::convert_f16_to_f32 : ulie::cpu::convert_bf16_to_f32;
        widen(bits.data(), values_.data(), bits.size());
        return {};
    }
    ULIE_RETURN_IF_ERROR(models::cpu::convert_tensor_to_f32(stored, bytes, values_));
    const auto cols = static_cast<std::size_t>(stored.shape[1]);
    const std::size_t stride = models::q8_stride(cols);
    std::vector<int8_t> q(stride);
    std::vector<uint16_t> scales(stride / models::kQ8GroupSize);
    for (std::size_t at = 0; at < values_.size(); at += cols) {
        const auto row = std::span(values_).subspan(at, cols);
        if (const Status s = models::quantize_q8(row, 1, cols, q, scales); !s.ok()) {
            return {s.code(), stored.name + ": " + std::string(s.message())};
        }
        for (std::size_t c = 0; c < cols; ++c) {
            row[c] = static_cast<float>(q[c]) * f16_bits_to_f32(scales[c / models::kQ8GroupSize]);
        }
    }
    return {};
}

std::span<const std::byte> RoundedWeights::bytes(const loader::TensorInfo& info) const noexcept {
    const loader::TensorInfo* stored = file_->find(info.name);
    if (stored == nullptr) {
        return {};
    }
    if (!is_rounded(*stored)) {
        return file_->bytes(*stored);
    }
    try {
        error_ = round(*stored);
        file_->release(*stored);
    } catch (const std::exception&) {
        error_ = Status::resource_exhausted(info.name + ": out of memory while rounding");
    }
    return error_.ok() ? std::as_bytes(std::span(values_)) : std::span<const std::byte>{};
}

Result<TensorView> RoundedWeights::view(std::string_view name) const {
    return Status::unsupported(std::string(name) + ": rounded weights have no tensor view");
}

}  // namespace ulie::quality
