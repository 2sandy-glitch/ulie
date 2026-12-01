// SPDX-License-Identifier: Apache-2.0
// models/cpu/aligned_floats.h: AlignedFloats, an owned, 64-byte aligned float array.
#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <span>

namespace ulie::models::cpu {

// An owned float array whose first element sits on a 64-byte boundary (one cache line, one
// AVX-512 register), zero-filled. Movable, not copyable. Pointers into it stay valid when the
// object is moved.
class AlignedFloats {
public:
    static constexpr std::size_t kAlignment = 64;

    AlignedFloats() = default;
    // n floats, all 0. Throws std::bad_alloc like any allocation.
    explicit AlignedFloats(std::size_t n);

    [[nodiscard]] float* data() noexcept { return data_.get(); }

    [[nodiscard]] const float* data() const noexcept { return data_.get(); }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] std::span<float> span() noexcept { return {data_.get(), size_}; }

    [[nodiscard]] std::span<const float> span() const noexcept { return {data_.get(), size_}; }

private:
    struct Free {
        void operator()(float* p) const noexcept {
            ::operator delete(p, std::align_val_t{kAlignment});
        }
    };

    std::unique_ptr<float, Free> data_;
    std::size_t size_ = 0;
};

}  // namespace ulie::models::cpu
