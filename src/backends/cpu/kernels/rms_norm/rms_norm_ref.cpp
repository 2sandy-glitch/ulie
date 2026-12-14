// SPDX-License-Identifier: Apache-2.0
// rms_norm_ref.cpp: RMSNorm scalar reference. Sum of squares in double, so it is the accurate side
// of every comparison; scaling follows Hugging Face LlamaRMSNorm: (x * inv_rms) * w in float.

#include <cmath>
#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu {

void rms_norm_ref(const float* x, const float* w, float* y, size_t rows, size_t n, float eps) {
    ULIE_CHECK(rows == 0 || n == 0 || (x != nullptr && w != nullptr && y != nullptr),
               "rms_norm: null buffer");
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + (r * n);
        float* yr = y + (r * n);
        double sum_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const auto mean = static_cast<float>(sum_sq / static_cast<double>(n));
        const float inv_rms = 1.0F / std::sqrt(mean + eps);
        for (size_t i = 0; i < n; ++i) {
            yr[i] = (xr[i] * inv_rms) * w[i];
        }
    }
}

}  // namespace ulie::cpu
