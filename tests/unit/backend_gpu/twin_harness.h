// SPDX-License-Identifier: Apache-2.0
// twin_harness.h: compares a GPU op with its CPU twin (T21). Device buffers are filled with a
// poison NaN before the op runs, with guard zones on both sides, so a kernel that leaves an output
// unwritten, reads memory it should not, or writes outside its output is caught. Uses only the
// vendor-neutral Device API (RFC-0002), so it serves CUDA and HIP alike.
#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ops/device.h"
#include "ulie/status.h"

namespace ulie_test {

// A quiet NaN with a payload no arithmetic produces: an element still holding it was never written.
inline constexpr uint32_t kPoisonBits = 0x7FC0DEADU;

inline float poison() {
    return std::bit_cast<float>(kPoisonBits);
}

inline bool is_poison(float v) {
    return std::bit_cast<uint32_t>(v) == kPoisonBits;
}

// n floats of device memory between two guard zones of `guard` floats. The whole allocation starts
// as poison; data() points at element 0 of the body.
struct PoisonedArray {
    ulie::ops::Buffer buffer;
    size_t n = 0;
    size_t guard = 0;

    [[nodiscard]] float* data() const { return static_cast<float*>(buffer.data()) + guard; }
};

inline ulie::Result<PoisonedArray> alloc_poisoned(ulie::ops::Device& device, size_t n,
                                                  size_t guard = 64) {
    const size_t total = n + 2 * guard;
    ULIE_ASSIGN_OR_RETURN(ulie::ops::Buffer buffer, device.alloc(total * sizeof(float)));
    const std::vector<float> fill(total, poison());
    ULIE_RETURN_IF_ERROR(
        device.copy_to_device(buffer, 0, fill.data(), total * sizeof(float), nullptr));
    return PoisonedArray{.buffer = std::move(buffer), .n = n, .guard = guard};
}

// Writes `values` (exactly n floats) into the body.
inline ulie::Status upload(ulie::ops::Device& device, PoisonedArray& array,
                           std::span<const float> values) {
    if (values.size() != array.n) {
        return ulie::Status::invalid_argument("upload size differs from the array");
    }
    return device.copy_to_device(array.buffer, array.guard * sizeof(float), values.data(),
                                 values.size_bytes(), nullptr);
}

// The body, after checking that both guard zones still hold poison. Error text names the first
// guard element that changed.
inline ulie::Result<std::vector<float>> download_checked(ulie::ops::Device& device,
                                                         const PoisonedArray& array) {
    const size_t total = array.n + 2 * array.guard;
    std::vector<float> all(total);
    ULIE_RETURN_IF_ERROR(
        device.copy_to_host(all.data(), array.buffer, 0, total * sizeof(float), nullptr));
    for (size_t i = 0; i < total; ++i) {
        const bool in_guard = i < array.guard || i >= array.guard + array.n;
        if (in_guard && !is_poison(all[i])) {
            const long offset = static_cast<long>(i) - static_cast<long>(array.guard);
            return ulie::Status::internal("write outside the array at element " +
                                          std::to_string(offset));
        }
    }
    return std::vector<float>(all.begin() + static_cast<long>(array.guard),
                              all.begin() + static_cast<long>(array.guard + array.n));
}

// First element where `got` is poison, NaN while `want` is not, or further than bound[i] from
// want[i]; "" when every element passes. `skip(i)` marks elements not compared (padding).
template <typename Skip>
std::string first_mismatch(std::span<const float> got, std::span<const float> want,
                           std::span<const float> bound, Skip skip) {
    for (size_t i = 0; i < got.size(); ++i) {
        if (skip(i)) {
            continue;
        }
        const float g = got[i];
        const float w = want[i];
        std::string why;
        if (is_poison(g)) {
            why = "never written (still poison)";
        } else if (std::isnan(g) != std::isnan(w)) {
            why = "NaN mismatch";
        } else if (!std::isnan(g) && std::fabs(g - w) > bound[i]) {
            why = "error " + std::to_string(std::fabs(g - w)) + " over bound " +
                  std::to_string(bound[i]);
        }
        if (!why.empty()) {
            return "element " + std::to_string(i) + ": got " + std::to_string(g) + ", want " +
                   std::to_string(w) + ": " + why;
        }
    }
    return {};
}

}  // namespace ulie_test
