// SPDX-License-Identifier: Apache-2.0
// rope_ref.cpp: rotary position embedding (half-rotation layout) and its inverse frequencies,
// including Llama 3 scaling. Follows Hugging Face transformers' rotate_half / apply_rotary_pos_emb
// and _compute_default_rope_parameters / _compute_llama3_parameters.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "cpu_kernels.h"
#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::cpu {

Status rope_inv_freq(size_t head_dim, double theta, const Llama3RopeScaling* scaling,
                     float* inv_freq) {
    if (head_dim == 0 || head_dim % 2 != 0) {
        return Status::invalid_argument("rope: head_dim must be even and non-zero");
    }
    if (!(theta > 0.0)) {
        return Status::invalid_argument("rope: rope_theta must be > 0");
    }
    if (scaling != nullptr &&
        (!(scaling->factor > 0.0) || !(scaling->original_max_position_embeddings > 0.0) ||
         !(scaling->low_freq_factor < scaling->high_freq_factor))) {
        return Status::invalid_argument(
            "rope: llama3 scaling needs factor > 0, original_max_position_embeddings > 0 and "
            "low_freq_factor < high_freq_factor");
    }
    ULIE_CHECK(inv_freq != nullptr, "rope_inv_freq: null output");
    const size_t half = head_dim / 2;
    const auto dim = static_cast<double>(head_dim);
    for (size_t i = 0; i < half; ++i) {
        double f = 1.0 / std::pow(theta, static_cast<double>(2 * i) / dim);
        if (scaling != nullptr) {
            const double old_len = scaling->original_max_position_embeddings;
            const double low_freq_wavelen = old_len / scaling->low_freq_factor;
            const double high_freq_wavelen = old_len / scaling->high_freq_factor;
            const double wavelen = 2.0 * std::numbers::pi / f;
            if (wavelen > low_freq_wavelen) {
                f /= scaling->factor;  // long wavelength: interpolate
            } else if (!(wavelen < high_freq_wavelen)) {
                // Between the two: blend the scaled and unscaled frequency.
                const double smooth = (old_len / wavelen - scaling->low_freq_factor) /
                                      (scaling->high_freq_factor - scaling->low_freq_factor);
                f = ((1.0 - smooth) * f / scaling->factor) + (smooth * f);
            }  // short wavelength: unchanged
        }
        inv_freq[i] = static_cast<float>(f);
    }
    return {};
}

void rope_ref(float* x, size_t n_tokens, size_t n_heads, size_t head_dim, const int32_t* positions,
              const float* inv_freq) {
    ULIE_CHECK(head_dim % 2 == 0, "rope: head_dim must be even");
    if (n_tokens == 0 || n_heads == 0 || head_dim == 0) {
        return;
    }
    ULIE_CHECK(x != nullptr && positions != nullptr && inv_freq != nullptr, "rope: null buffer");
    const size_t half = head_dim / 2;
    for (size_t t = 0; t < n_tokens; ++t) {
        const auto pos = static_cast<float>(positions[t]);
        for (size_t i = 0; i < half; ++i) {
            // The angle is a float product, as in HF (position_ids.float() @ inv_freq); cos and
            // sin are then taken in double and rounded once.
            const float angle = pos * inv_freq[i];
            const auto c = static_cast<float>(std::cos(static_cast<double>(angle)));
            const auto s = static_cast<float>(std::sin(static_cast<double>(angle)));
            for (size_t h = 0; h < n_heads; ++h) {
                float* head = x + ((t * n_heads + h) * head_dim);
                const float x0 = head[i];
                const float x1 = head[i + half];
                head[i] = (x0 * c) - (x1 * s);
                head[i + half] = (x1 * c) + (x0 * s);
            }
        }
    }
}

}  // namespace ulie::cpu
