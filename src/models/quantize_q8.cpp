// SPDX-License-Identifier: Apache-2.0
// quantize_q8.cpp: FP32 rows to INT8 groups with FP16 scales (#50, T39).

#include "quantize_q8.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::models {

Status quantize_q8(std::span<const float> x, std::size_t rows, std::size_t cols,
                   std::span<int8_t> q, std::span<uint16_t> scales) {
    const std::size_t stride = q8_stride(cols);
    if (x.size() != rows * cols || q.size() != rows * stride ||
        scales.size() != rows * (stride / kQ8GroupSize)) {
        return Status::invalid_argument("quantize_q8: buffer sizes do not match " +
                                        std::to_string(rows) + " x " + std::to_string(cols));
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c0 = 0; c0 < stride; c0 += kQ8GroupSize) {
            std::array<float, kQ8GroupSize> v{};  // a short last group is padded with zeros
            const std::size_t n = std::min(kQ8GroupSize, cols - c0);
            std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(r * cols + c0), n, v.begin());
            float top = 0.0F;
            bool finite = true;
            for (const float f : v) {
                const float a = std::fabs(f);
                finite = finite && a <= 3.4028234663852886e38F;  // false for NaN and infinity
                top = std::max(top, a);
            }
            const uint16_t bits = f32_to_f16_bits(top / 127.0F);
            const float scale = f16_bits_to_f32(bits);
            if (!finite || !std::isfinite(scale)) {
                return Status::out_of_range(
                    "quantize_q8: a value in row " + std::to_string(r) +
                    " is not finite or too large for int8 weights; use bf16 or f32");
            }
            scales[(r * stride + c0) / kQ8GroupSize] = bits;
            int8_t* out = q.data() + r * stride + c0;
            const float inv = scale > 0.0F ? 1.0F / scale : 0.0F;
            for (std::size_t i = 0; i < kQ8GroupSize; ++i) {
                // Half away from zero, as GGUF; plain arithmetic, so the loop vectorises. Clamped,
                // because a scale rounded down can give a little over 127.
                const float s = v[i] * inv;
                const float t = std::clamp(s + (s >= 0.0F ? 0.5F : -0.5F), -127.0F, 127.0F);
                out[i] = static_cast<int8_t>(static_cast<int32_t>(t));
            }
        }
    }
    return {};
}

}  // namespace ulie::models
