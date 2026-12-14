// SPDX-License-Identifier: Apache-2.0
// convert_ref.cpp: BF16 and FP16 rows to FP32 (used when weights are loaded, not per token).

#include <cstddef>
#include <cstdint>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/dtype.h"

namespace ulie::cpu {

void convert_bf16_to_f32(const uint16_t* in, float* out, size_t n) {
    ULIE_CHECK(n == 0 || (in != nullptr && out != nullptr), "convert_bf16_to_f32: null buffer");
    for (size_t i = 0; i < n; ++i) {
        out[i] = bf16_bits_to_f32(in[i]);
    }
}

void convert_f16_to_f32(const uint16_t* in, float* out, size_t n) {
    ULIE_CHECK(n == 0 || (in != nullptr && out != nullptr), "convert_f16_to_f32: null buffer");
    for (size_t i = 0; i < n; ++i) {
        out[i] = f16_bits_to_f32(in[i]);
    }
}

}  // namespace ulie::cpu
