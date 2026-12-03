// SPDX-License-Identifier: Apache-2.0
// ulie/tensor_view.h: TensorView, a non-owning, heap-free view of tensor memory on any device.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie {

// Largest supported rank. Shapes live in fixed arrays of this size, so a view never allocates.
inline constexpr int kMaxRank = 8;

// Device id of host (CPU) memory. GPU devices are 0, 1, ...
inline constexpr int kHostDevice = -1;

// A view of tensor memory: data pointer, dtype, device, shape and strides. It never owns or frees
// the memory, and never reads or writes it; whoever made the memory keeps it alive.
//
// Units: shape and strides are counted in elements, not bytes. Strides are >= 0.
// Invariants, checked by the factories and kept by every view op (so the accessors cannot fail):
// - rank <= kMaxRank, every dim >= 0, dtype valid, device >= kHostDevice;
// - numel, the byte size, and the largest element offset all fit in int64_t;
// - data is non-null when numel > 0.
// All operations report bad input through Result/Status; none throws and none has undefined
// behaviour for any argument values.
class TensorView {
public:
    // An empty rank-0 view with no data. Useful as a placeholder; check data() before use.
    TensorView() noexcept = default;

    // A row-major (C order) view: the last dim has stride 1.
    // Errors: kInvalidArgument for rank > kMaxRank, a negative dim, an unknown dtype, a device
    // below kHostDevice, or null data with numel > 0; kOutOfRange when sizes overflow int64_t.
    static Result<TensorView> make_contiguous(void* data, DType dtype,
                                              std::span<const int64_t> shape,
                                              int device = kHostDevice);

    static Result<TensorView> make_contiguous(void* data, DType dtype,
                                              std::initializer_list<int64_t> shape,
                                              int device = kHostDevice) {
        return make_contiguous(data, dtype, std::span<const int64_t>(shape.begin(), shape.size()),
                               device);
    }

    // A view with explicit strides (in elements, each >= 0; one per dim).
    // Errors as make_contiguous, plus kInvalidArgument for a stride count that differs from the
    // rank or a negative stride, and kOutOfRange when the largest offset overflows.
    static Result<TensorView> make_strided(void* data, DType dtype, std::span<const int64_t> shape,
                                           std::span<const int64_t> strides,
                                           int device = kHostDevice);

    [[nodiscard]] void* data() const noexcept { return data_; }

    [[nodiscard]] DType dtype() const noexcept { return dtype_; }

    [[nodiscard]] int device() const noexcept { return device_; }

    [[nodiscard]] int rank() const noexcept { return rank_; }

    [[nodiscard]] std::span<const int64_t> shape() const noexcept {
        return {shape_.data(), static_cast<size_t>(rank_)};
    }

    [[nodiscard]] std::span<const int64_t> strides() const noexcept {
        return {strides_.data(), static_cast<size_t>(rank_)};
    }

    // Number of elements: the product of the shape; 1 for rank 0.
    [[nodiscard]] int64_t numel() const noexcept { return numel_; }

    // Bytes covered by numel() elements laid out densely: numel() * dtype_size(dtype()).
    [[nodiscard]] size_t nbytes() const noexcept {
        return static_cast<size_t>(numel_) * dtype_size(dtype_);
    }

    // True for row-major dense layout. Dims of size 1 may have any stride, and a view with no
    // elements is contiguous (the same rule as PyTorch's is_contiguous).
    [[nodiscard]] bool is_contiguous() const noexcept;

    // Elements [start, end) of dim `dim`; same rank. Needs 0 <= dim < rank and
    // 0 <= start <= end <= shape[dim], else kOutOfRange. Step 1; negative indices not accepted.
    [[nodiscard]] Result<TensorView> slice(int dim, int64_t start, int64_t end) const;

    // Element `index` of dim `dim`, with that dim removed (rank - 1). Needs 0 <= dim < rank and
    // 0 <= index < shape[dim], else kOutOfRange.
    [[nodiscard]] Result<TensorView> select(int dim, int64_t index) const;

    // Same data with dims d0 and d1 swapped. kOutOfRange for a dim outside [0, rank).
    [[nodiscard]] Result<TensorView> transpose(int d0, int d1) const;

    // Same data with a new row-major shape. Only for contiguous views (kUnsupported otherwise;
    // copy first). kInvalidArgument when the element count differs, a dim is negative, or the
    // new rank is above kMaxRank. No -1 placeholder dim.
    [[nodiscard]] Result<TensorView> reshape(std::span<const int64_t> new_shape) const;

    [[nodiscard]] Result<TensorView> reshape(std::initializer_list<int64_t> new_shape) const {
        return reshape(std::span<const int64_t>(new_shape.begin(), new_shape.size()));
    }

private:
    void* data_ = nullptr;
    std::array<int64_t, kMaxRank> shape_{};
    std::array<int64_t, kMaxRank> strides_{};
    int64_t numel_ = 1;
    int device_ = kHostDevice;
    DType dtype_ = DType::kF32;
    uint8_t rank_ = 0;
};

}  // namespace ulie
