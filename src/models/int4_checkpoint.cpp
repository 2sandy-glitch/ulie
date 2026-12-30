// SPDX-License-Identifier: Apache-2.0
// int4_checkpoint.cpp: the tensor check and the layout of INT4 checkpoints.

#include "int4_checkpoint.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "int4_config.h"
#include "int4_weights.h"
#include "memory_plan_int4.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"
#include "weight_check.h"

namespace ulie::models {

std::string int4_module(std::string_view name, const loader::WeightSource& source) {
    constexpr std::string_view kWeight = ".weight";
    if (!name.ends_with("_proj.weight") || source.find(name) != nullptr) {
        return {};
    }
    return std::string(name.substr(0, name.size() - kWeight.size()));
}

Status validate_int4_weights(const ModelConfig& model, const Int4Config& int4,
                             const loader::WeightSource& source) {
    std::vector<detail::TensorRule> rules;
    for (ExpectedTensor& e : expected_weights(model)) {
        const std::string module = int4_module(e.name, source);
        if (module.empty()) {
            rules.push_back({.tensor = std::move(e)});
            continue;
        }
        ULIE_ASSIGN_OR_RETURN(std::vector<Int4TensorShape> packed,
                              int4_tensor_shapes(int4, module, static_cast<std::size_t>(e.shape[0]),
                                                 static_cast<std::size_t>(e.shape[1])));
        for (Int4TensorShape& t : packed) {
            rules.push_back({.tensor = {.name = std::move(t.name),
                                        .shape = std::move(t.shape),
                                        .required = t.required},
                             .integer = t.integer});
        }
    }
    return detail::report_status(detail::check_tensor_rules(rules, source), model.architecture);
}

Int4Layout int4_layout(const ModelConfig& model, const Int4Config& int4,
                       const loader::WeightSource& source) {
    Int4Layout layout{.group_size = static_cast<std::size_t>(int4.group_size),
                      .symmetric = int4.symmetric};
    for (ExpectedTensor& e : expected_weights(model)) {
        if (e.name.ends_with("_proj.weight") && int4_module(e.name, source).empty()) {
            layout.floats.push_back(std::move(e.name));
        }
    }
    return layout;
}

}  // namespace ulie::models
