// SPDX-License-Identifier: Apache-2.0
// int4_checkpoint.cpp: the tensor check and the layout of INT4 checkpoints.

#include "int4_checkpoint.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "int4_config.h"
#include "int4_weights.h"
#include "memory_plan_int4.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"
#include "weight_check.h"

namespace ulie::models {

namespace {

// The first of these floats that is neither 0 nor -0. The bytes of a value are in little-endian
// order in the file, so the sign is in the last one.
std::optional<std::size_t> first_nonzero(std::span<const std::byte> bytes, DType dtype) {
    const std::size_t size = dtype_size(dtype);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const std::byte mask = i % size == size - 1 ? std::byte{0x7F} : std::byte{0xFF};
        if ((bytes[i] & mask) != std::byte{0}) {
            return i / size;
        }
    }
    return std::nullopt;
}

}  // namespace

std::string int4_module(std::string_view name, const loader::WeightSource& source) {
    constexpr std::string_view kWeight = ".weight";
    if (!name.ends_with("_proj.weight") || source.find(name) != nullptr) {
        return {};
    }
    return std::string(name.substr(0, name.size() - kWeight.size()));
}

Status validate_int4_weights(const ModelConfig& model, const Int4Config& int4,
                             const loader::WeightSource& source, Logger* logger) {
    const std::vector<ExpectedTensor> expected = expected_weights(model);
    std::set<std::string_view> names;
    for (const ExpectedTensor& e : expected) {
        names.insert(e.name);
    }
    std::vector<detail::TensorRule> rules;
    std::vector<std::string> extra;  // biases of packed projections that have none in the model
    for (const ExpectedTensor& e : expected) {
        const std::string module = int4_module(e.name, source);
        if (module.empty()) {
            rules.push_back({.tensor = e});
            continue;
        }
        if (std::string bias = module + ".bias";
            !names.contains(bias) && source.find(bias) != nullptr) {
            rules.push_back({.tensor = {.name = bias, .shape = {e.shape[0]}, .required = false}});
            extra.push_back(std::move(bias));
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
    WeightReport report = detail::check_tensor_rules(rules, source);
    for (const std::string& name : extra) {
        const loader::TensorInfo& info = *source.find(name);
        if (const auto at = first_nonzero(source.bytes(info), info.dtype)) {
            report.unexpected.push_back(name + ": value " + std::to_string(*at) +
                                        " is not 0; only a bias of zeros is ignored");
        }
    }
    std::ranges::sort(report.unexpected);
    ULIE_RETURN_IF_ERROR(detail::report_status(report, model.architecture));
    if (logger != nullptr && !extra.empty()) {
        logger->info("models", "zero bias tensors ignored",
                     {{"tensors", static_cast<int64_t>(extra.size())}});
    }
    return {};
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
