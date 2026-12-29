// SPDX-License-Identifier: Apache-2.0
// testkit/roofline.h: the model-shape arithmetic behind `ulie bench` roofline % (T29,
// docs/developer-guide/benchmarking.md section 2), and the median/min/max and percentile summaries
// of repeated measurements. Pure functions, no device.
#pragma once

#include <cstdint>
#include <span>

#include "ulie/model_config.h"

namespace ulie::testkit {

// The sizes the byte and FLOP counts need, from config.json.
struct ModelShape {
    double vocab = 0;
    double hidden = 0;
    double intermediate = 0;
    double layers = 0;
    double heads = 0;
    double kv_heads = 0;
    double head_dim = 0;
};

ModelShape model_shape(const models::ModelConfig& config);

// Weights of the linear layers of one decoder layer: q, k, v, o and the gate, up and down
// projections (biases and norms are under 0.1% and left out).
double layer_linear_params(const ModelShape& s);

// Bytes per weight on the device.
struct WeightBytes {
    double projections = 4.0;  // the linear layers
    double tables = 4.0;       // LM head, embedding and norms: 16 bits in INT8 and INT4 models
};

// Bytes per projection weight in INT4 (RFC-0008): the code, and per group a 16-bit scale and,
// unless the weights are symmetric, a zero-point byte.
double int4_weight_bytes(double group, bool symmetric);

// Bytes one batch-1 decode step reads and writes at `context` cached tokens: every linear weight
// of every layer and the LM head (vocab x hidden) once, the norm weights, one embedding row, the
// cached K and V of every layer, and the new token's K and V. `kv_bytes` per cached number (4 for
// FP32). The memory-bound limit is measured bandwidth / this.
double decode_bytes_per_token(const ModelShape& s, double context, const WeightBytes& weights,
                              double kv_bytes = 4.0);

// FLOPs of one prefill of `tokens` tokens: 2 per multiply-add of every linear layer for every
// token, causal attention (QK^T and PV over 1..tokens keys), and the LM head for the last token
// only (the one whose logits are wanted). Sliding windows are not taken into account.
double prefill_flops(const ModelShape& s, double tokens);

struct Summary {
    double median = 0;
    double min = 0;
    double max = 0;
};

// Median (mean of the middle two for an even count), min and max. All 0 for no values.
Summary summarize(std::span<const double> values);

// Nearest-rank percentile, p in [0, 100]. 0 for no values.
double percentile(std::span<const double> values, double p);

}  // namespace ulie::testkit
