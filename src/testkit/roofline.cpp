// SPDX-License-Identifier: Apache-2.0
// testkit/roofline.cpp: byte and FLOP counts from the model shape; summaries.

#include "testkit/roofline.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ulie::testkit {

ModelShape model_shape(const models::ModelConfig& config) {
    return ModelShape{.vocab = static_cast<double>(config.vocab_size),
                      .hidden = static_cast<double>(config.hidden_size),
                      .intermediate = static_cast<double>(config.intermediate_size),
                      .layers = static_cast<double>(config.num_hidden_layers),
                      .heads = static_cast<double>(config.num_attention_heads),
                      .kv_heads = static_cast<double>(config.num_key_value_heads),
                      .head_dim = static_cast<double>(config.head_dim)};
}

double layer_linear_params(const ModelShape& s) {
    const double q = s.hidden * s.heads * s.head_dim;
    const double kv = 2.0 * s.hidden * s.kv_heads * s.head_dim;
    const double o = s.heads * s.head_dim * s.hidden;
    const double mlp = 3.0 * s.hidden * s.intermediate;
    return q + kv + o + mlp;
}

double int4_weight_bytes(double group, bool symmetric) {
    return 0.5 + ((symmetric ? 2.0 : 3.0) / group);
}

double decode_bytes_per_token(const ModelShape& s, double context, const WeightBytes& weights,
                              double kv_bytes) {
    const double projections = s.layers * layer_linear_params(s);
    const double lm_head = s.vocab * s.hidden;
    const double norms = ((2.0 * s.layers) + 1.0) * s.hidden;
    const double embedding_row = s.hidden;
    const double kv_per_token = 2.0 * s.layers * s.kv_heads * s.head_dim;  // K and V, all layers
    return (weights.projections * projections) +
           (weights.tables * (lm_head + norms + embedding_row)) +
           (kv_bytes * kv_per_token * (context + 1.0));
}

double prefill_flops(const ModelShape& s, double tokens) {
    const double linear = 2.0 * tokens * s.layers * layer_linear_params(s);
    // Token i (1-based) attends to i keys: QK^T and PV, 2 FLOPs per multiply-add each.
    const double attended = tokens * (tokens + 1.0) / 2.0;
    const double attention = 4.0 * s.layers * s.heads * s.head_dim * attended;
    const double lm_head = 2.0 * s.vocab * s.hidden;
    return linear + attention + lm_head;
}

Summary summarize(std::span<const double> values) {
    if (values.empty()) {
        return {};
    }
    std::vector<double> v(values.begin(), values.end());
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    const double median = n % 2 == 1 ? v[n / 2] : (v[(n / 2) - 1] + v[n / 2]) / 2.0;
    return Summary{.median = median, .min = v.front(), .max = v.back()};
}

double percentile(std::span<const double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::vector<double> v(values.begin(), values.end());
    std::sort(v.begin(), v.end());
    const double rank =
        std::ceil(std::clamp(p, 0.0, 100.0) / 100.0 * static_cast<double>(v.size()));
    const auto index = static_cast<std::size_t>(std::max(rank, 1.0)) - 1;
    return v[std::min(index, v.size() - 1)];
}

}  // namespace ulie::testkit
