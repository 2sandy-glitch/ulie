// SPDX-License-Identifier: Apache-2.0
// add_ref.cpp: residual add scalar reference.

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

void add_ref(const float* a, const float* b, float* out, size_t n) {
    ULIE_CHECK(n == 0 || (a != nullptr && b != nullptr && out != nullptr), "add: null buffer");
    for (size_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

}  // namespace ulie::cpu
