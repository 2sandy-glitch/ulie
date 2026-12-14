// SPDX-License-Identifier: Apache-2.0
// softmax_ref.cpp: numerically stable softmax scalar reference (row max subtracted, sum in double).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

void softmax_ref(float* x, size_t n, size_t valid, const float* mask) {
    ULIE_CHECK(valid <= n, "softmax: valid > n");
    ULIE_CHECK(n == 0 || x != nullptr, "softmax: null buffer");
    if (mask != nullptr) {
        for (size_t i = 0; i < valid; ++i) {
            x[i] += mask[i];
        }
    }
    float max_value = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < valid; ++i) {
        max_value = std::max(max_value, x[i]);
    }
    if (valid == 0 || max_value == -std::numeric_limits<float>::infinity()) {
        std::fill(x, x + n, 0.0F);
        return;
    }
    double sum = 0.0;
    for (size_t i = 0; i < valid; ++i) {
        x[i] = std::exp(x[i] - max_value);
        sum += static_cast<double>(x[i]);
    }
    const auto inv_sum = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < valid; ++i) {
        x[i] *= inv_sum;
    }
    std::fill(x + valid, x + n, 0.0F);
}

}  // namespace ulie::cpu
