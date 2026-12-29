// SPDX-License-Identifier: Apache-2.0
// weight_check.h: the tensor check shared by float and INT4 checkpoints.
#pragma once

#include <span>
#include <string_view>

#include "ulie/loader.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace ulie::models::detail {

struct TensorRule {
    ExpectedTensor tensor;
    bool integer = false;  // i32 (packed codes); otherwise f32, f16 or bf16
};

// Checks names, shapes and dtypes of `weights` against `rules`.
WeightReport check_tensor_rules(std::span<const TensorRule> rules,
                                const loader::WeightSource& weights);

// OK, or kInvalidArgument whose message lists every problem of the report.
Status report_status(const WeightReport& report, std::string_view architecture);

}  // namespace ulie::models::detail
