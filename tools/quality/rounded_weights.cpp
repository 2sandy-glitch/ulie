// SPDX-License-Identifier: Apache-2.0
// Not written yet: the tests come first (T50).
// Gives the stored values back unrounded.
#include "rounded_weights.h"

#include <utility>

namespace ulie::quality {

Result<std::unique_ptr<RoundedWeights>> RoundedWeights::create(
    std::unique_ptr<loader::WeightSource> file, DType dtype) {
    return std::unique_ptr<RoundedWeights>(new RoundedWeights(std::move(file), dtype));
}

const loader::TensorInfo* RoundedWeights::find(std::string_view name) const noexcept {
    return file_->find(name);
}

std::span<const std::byte> RoundedWeights::bytes(const loader::TensorInfo& info) const noexcept {
    return file_->bytes(info);
}

Result<TensorView> RoundedWeights::view(std::string_view name) const {
    return file_->view(name);
}

}  // namespace ulie::quality
