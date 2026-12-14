// SPDX-License-Identifier: Apache-2.0
// silu_mul_ref.cpp: SwiGLU activation scalar reference, silu(gate) * up.

#include <cmath>
#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

void silu_mul_ref(const float* gate, const float* up, float* out, size_t n) {
    ULIE_CHECK(n == 0 || (gate != nullptr && up != nullptr && out != nullptr),
               "silu_mul: null buffer");
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0F + std::exp(-g))) * up[i];
    }
}

}  // namespace ulie::cpu
