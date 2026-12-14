// SPDX-License-Identifier: Apache-2.0
// dot_axpy_ref.cpp: dot product (sum in double) and axpy scalar references.

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

float dot_ref(const float* a, const float* b, size_t n) {
    ULIE_CHECK(n == 0 || (a != nullptr && b != nullptr), "dot: null buffer");
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(sum);
}

void axpy_ref(float alpha, const float* x, float* y, size_t n) {
    ULIE_CHECK(n == 0 || (x != nullptr && y != nullptr), "axpy: null buffer");
    for (size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

}  // namespace ulie::cpu
