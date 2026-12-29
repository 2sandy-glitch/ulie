// SPDX-License-Identifier: Apache-2.0
// tensor_view.cpp: TensorView factories (all checks live here) and the view operations.

#include "ulie/tensor_view.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "checked_math.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie {

namespace {

using core::checked_add;
using core::checked_mul;

Status check_rank(size_t rank) {
    if (rank > static_cast<size_t>(kMaxRank)) {
        return Status::invalid_argument("tensor rank " + std::to_string(rank) +
                                        " is above the maximum of " + std::to_string(kMaxRank));
    }
    return {};
}

Status check_dim_index(int dim, int rank, const char* op) {
    if (dim < 0 || dim >= rank) {
        return Status::out_of_range(std::string(op) + ": dim " + std::to_string(dim) +
                                    " is outside [0, " + std::to_string(rank) + ")");
    }
    return {};
}

// `data` moved forward by `elements` elements of `elem_size` bytes. Callers pass an offset that
// lies inside the view, which the factories proved fits in int64_t (in bytes too). A null
// pointer (allowed only for views with no elements) is left as is.
void* offset_data(void* data, int64_t elements, size_t elem_size) noexcept {
    if (data == nullptr || elements == 0) {
        return data;
    }
    const auto bytes = static_cast<std::ptrdiff_t>(elements * static_cast<int64_t>(elem_size));
    return static_cast<std::byte*>(data) + bytes;
}

}  // namespace

Result<TensorView> TensorView::make_contiguous(void* data, DType dtype,
                                               std::span<const int64_t> shape, int device) {
    ULIE_RETURN_IF_ERROR(check_rank(shape.size()));
    std::array<int64_t, kMaxRank> strides{};
    int64_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] < 0) {
            return Status::invalid_argument("tensor dim " + std::to_string(i) + " is negative (" +
                                            std::to_string(shape[i]) + ")");
        }
        strides[i] = stride;
        // Like PyTorch, a zero dim counts as 1 here, so strides stay meaningful for empty views.
        const auto next = checked_mul(stride, std::max<int64_t>(shape[i], 1));
        if (!next) {
            return Status::out_of_range("tensor strides overflow int64 for this shape");
        }
        stride = *next;
    }
    return make_strided(data, dtype, shape, std::span<const int64_t>(strides.data(), shape.size()),
                        device);
}

Result<TensorView> TensorView::make_strided(void* data, DType dtype, std::span<const int64_t> shape,
                                            std::span<const int64_t> strides, int device) {
    ULIE_RETURN_IF_ERROR(check_rank(shape.size()));
    if (strides.size() != shape.size()) {
        return Status::invalid_argument("tensor has " + std::to_string(shape.size()) +
                                        " dims but " + std::to_string(strides.size()) + " strides");
    }
    if (!is_valid_dtype(dtype)) {
        return Status::invalid_argument("a tensor cannot have the dtype " +
                                        std::string(dtype_name(dtype)) + " (value " +
                                        std::to_string(static_cast<int>(dtype)) + ")");
    }
    if (device < kHostDevice) {
        return Status::invalid_argument("device id " + std::to_string(device) +
                                        " is invalid; use -1 for host or a GPU index >= 0");
    }
    const auto elem_size = static_cast<int64_t>(dtype_size(dtype));

    int64_t numel = 1;
    int64_t max_offset = 0;  // offset of the last element, over dims with at least one element
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < 0) {
            return Status::invalid_argument("tensor dim " + std::to_string(i) + " is negative (" +
                                            std::to_string(shape[i]) + ")");
        }
        if (strides[i] < 0) {
            return Status::invalid_argument("tensor stride " + std::to_string(i) +
                                            " is negative (" + std::to_string(strides[i]) + ")");
        }
        const auto n = checked_mul(numel, shape[i]);
        if (!n) {
            return Status::out_of_range("tensor element count overflows int64");
        }
        numel = *n;
        if (shape[i] > 0) {
            const auto span = checked_mul(shape[i] - 1, strides[i]);
            const auto end = span ? checked_add(max_offset, *span) : std::nullopt;
            if (!end) {
                return Status::out_of_range("tensor element offsets overflow int64");
            }
            max_offset = *end;
        }
    }
    if (!checked_mul(numel, elem_size)) {
        return Status::out_of_range("tensor size in bytes overflows int64");
    }
    const auto last = checked_add<int64_t>(max_offset, 1);
    if (!last || !checked_mul(*last, elem_size)) {
        return Status::out_of_range("tensor byte offsets overflow int64");
    }
    if (data == nullptr && numel > 0) {
        return Status::invalid_argument("tensor with " + std::to_string(numel) +
                                        " elements has a null data pointer");
    }

    TensorView v;
    v.data_ = data;
    v.dtype_ = dtype;
    v.device_ = device;
    v.rank_ = static_cast<uint8_t>(shape.size());
    std::ranges::copy(shape, v.shape_.begin());
    std::ranges::copy(strides, v.strides_.begin());
    v.numel_ = numel;
    return v;
}

bool TensorView::is_contiguous() const noexcept {
    if (numel_ == 0) {
        return true;
    }
    int64_t expected = 1;
    for (int i = rank_ - 1; i >= 0; --i) {
        const auto d = static_cast<size_t>(i);
        if (shape_[d] == 1) {
            continue;
        }
        if (strides_[d] != expected) {
            return false;
        }
        expected *= shape_[d];  // a partial product of numel_, so it cannot overflow
    }
    return true;
}

Result<TensorView> TensorView::slice(int dim, int64_t start, int64_t end) const {
    ULIE_RETURN_IF_ERROR(check_dim_index(dim, rank_, "slice"));
    const auto d = static_cast<size_t>(dim);
    if (start < 0 || start > end || end > shape_[d]) {
        return Status::out_of_range("slice: range [" + std::to_string(start) + ", " +
                                    std::to_string(end) + ") is not inside [0, " +
                                    std::to_string(shape_[d]) + "] of dim " + std::to_string(dim));
    }
    std::array<int64_t, kMaxRank> shape = shape_;
    shape[d] = end - start;
    // An empty result keeps the pointer: start may equal shape[d], one past the last element.
    void* data =
        shape[d] == 0 ? data_ : offset_data(data_, start * strides_[d], dtype_size(dtype_));
    return make_strided(data, dtype_, std::span<const int64_t>(shape.data(), rank_), strides(),
                        device_);
}

Result<TensorView> TensorView::select(int dim, int64_t index) const {
    ULIE_RETURN_IF_ERROR(check_dim_index(dim, rank_, "select"));
    const auto d = static_cast<size_t>(dim);
    if (index < 0 || index >= shape_[d]) {
        return Status::out_of_range("select: index " + std::to_string(index) + " is outside [0, " +
                                    std::to_string(shape_[d]) + ") of dim " + std::to_string(dim));
    }
    std::array<int64_t, kMaxRank> shape{};
    std::array<int64_t, kMaxRank> strides{};
    size_t out = 0;
    for (size_t i = 0; i < rank_; ++i) {
        if (i != d) {
            shape[out] = shape_[i];
            strides[out] = strides_[i];
            ++out;
        }
    }
    void* data = offset_data(data_, index * strides_[d], dtype_size(dtype_));
    return make_strided(data, dtype_, std::span<const int64_t>(shape.data(), out),
                        std::span<const int64_t>(strides.data(), out), device_);
}

Result<TensorView> TensorView::transpose(int d0, int d1) const {
    ULIE_RETURN_IF_ERROR(check_dim_index(d0, rank_, "transpose"));
    ULIE_RETURN_IF_ERROR(check_dim_index(d1, rank_, "transpose"));
    TensorView v = *this;  // swapping two dims keeps every invariant
    std::swap(v.shape_[static_cast<size_t>(d0)], v.shape_[static_cast<size_t>(d1)]);
    std::swap(v.strides_[static_cast<size_t>(d0)], v.strides_[static_cast<size_t>(d1)]);
    return v;
}

Result<TensorView> TensorView::reshape(std::span<const int64_t> new_shape) const {
    ULIE_RETURN_IF_ERROR(check_rank(new_shape.size()));
    if (!is_contiguous()) {
        return Status::unsupported("reshape needs a contiguous view; copy the tensor first");
    }
    int64_t count = 1;
    for (const int64_t dim : new_shape) {
        if (dim < 0) {
            return Status::invalid_argument("reshape: dim " + std::to_string(dim) + " is negative");
        }
        const auto next = checked_mul(count, dim);
        if (!next) {
            return Status::invalid_argument("reshape: new shape element count overflows int64");
        }
        count = *next;
    }
    if (count != numel_) {
        return Status::invalid_argument("reshape: new shape has " + std::to_string(count) +
                                        " elements but the view has " + std::to_string(numel_));
    }
    return make_contiguous(data_, dtype_, new_shape, device_);
}

}  // namespace ulie
