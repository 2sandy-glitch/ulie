// SPDX-License-Identifier: Apache-2.0
// paged_kv_int8.cpp: the CPU twin of the int8 KV kernels (ST2). Scalar on purpose: it is the
// reference the GPU must equal byte for byte (kernels/kv_int8.cuh).

#include "backends/cpu/attention/paged_kv_int8.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "ulie/check.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::cpu {

float quantize_kv_row(const float* x, std::size_t n, int8_t* q) {
    float big = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
        const float a = std::isnan(x[i]) ? std::numeric_limits<float>::infinity() : std::fabs(x[i]);
        big = std::max(big, a);
    }
    const float scale = big / 127.0F;
    const bool usable = scale > 0.0F && std::isfinite(scale);
    for (std::size_t i = 0; i < n; ++i) {
        // nearbyint: halves to even, as the GPU's rint. The clamp matters only for denormal scales.
        q[i] = usable
                   ? static_cast<int8_t>(std::clamp(std::nearbyint(x[i] / scale), -127.0F, 127.0F))
                   : int8_t{0};
    }
    return scale;
}

Status paged_kv_write_int8(const PagedKvInt8Layer& layer, const int64_t* slots, std::size_t n,
                           const float* k, const float* v) {
    if (n == 0) {
        return {};
    }
    ULIE_CHECK(slots != nullptr && k != nullptr && v != nullptr && layer.k != nullptr &&
                   layer.v != nullptr && layer.v_scale != nullptr,
               "paged KV write int8: null buffer");
    const std::size_t d = layer.head_dim;
    const auto total = static_cast<int64_t>(layer.num_blocks * layer.block_size);
    for (std::size_t t = 0; t < n; ++t) {
        if (slots[t] < 0 || slots[t] >= total) {
            return Status::out_of_range("paged KV write: slot " + std::to_string(slots[t]) +
                                        " outside the layer");
        }
        for (std::size_t g = 0; g < layer.kv_heads; ++g) {
            const std::size_t from = ((t * layer.kv_heads) + g) * d;
            const std::size_t to = (static_cast<std::size_t>(slots[t]) * layer.kv_heads) + g;
            for (std::size_t i = 0; i < d; ++i) {
                layer.k[(to * d) + i] = f32_to_f16_bits(k[from + i]);
            }
            layer.v_scale[to] = quantize_kv_row(v + from, d, layer.v + (to * d));
        }
    }
    return {};
}

void dequantize_kv(const PagedKvInt8Layer& layer, float* k, float* v) {
    const std::size_t rows = layer.num_blocks * layer.block_size * layer.kv_heads;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t i = r * layer.head_dim; i < (r + 1) * layer.head_dim; ++i) {
            k[i] = f16_bits_to_f32(layer.k[i]);
            v[i] = static_cast<float>(layer.v[i]) * layer.v_scale[r];
        }
    }
}

}  // namespace ulie::cpu
