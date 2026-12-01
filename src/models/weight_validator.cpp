// SPDX-License-Identifier: Apache-2.0
// weight_validator.cpp: check_weights / validate_weights, which list every weight problem at once.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

std::string shape_text(std::span<const int64_t> shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        out += (i != 0 ? ", " : "") + std::to_string(shape[i]);
    }
    return out + "]";
}

bool is_float_weight(DType d) {
    return d == DType::kF32 || d == DType::kF16 || d == DType::kBF16;
}

void append_section(std::string& msg, std::string_view title,
                    const std::vector<std::string>& items) {
    if (items.empty()) {
        return;
    }
    msg += "\n  " + std::string(title) + " (" + std::to_string(items.size()) + "):";
    for (const std::string& item : items) {
        msg += "\n    " + item;
    }
}

}  // namespace

WeightReport check_weights(const ModelConfig& config, const loader::WeightSource& weights) {
    WeightReport report;
    const std::vector<ExpectedTensor> expected = expected_weights(config);
    std::unordered_set<std::string_view> known;
    known.reserve(expected.size());
    for (const ExpectedTensor& e : expected) {
        known.insert(e.name);
        const loader::TensorInfo* t = weights.find(e.name);
        if (t == nullptr) {
            if (e.required) {
                report.missing.push_back(e.name);
            }
            continue;
        }
        if (t->shape != e.shape) {
            report.wrong_shape.push_back(e.name + ": shape " + shape_text(t->shape) +
                                         ", expected " + shape_text(e.shape));
        }
        if (!is_float_weight(t->dtype)) {
            report.wrong_dtype.push_back(e.name + ": " + std::string(dtype_name(t->dtype)) +
                                         ", expected f32, f16 or bf16");
        }
    }
    // tensors() is sorted by name, so the unexpected list is sorted too.
    for (const loader::TensorInfo& t : weights.tensors()) {
        if (!known.contains(t.name) && !is_ignorable_weight(t.name)) {
            report.unexpected.push_back(t.name);
        }
    }
    return report;
}

Status validate_weights(const ModelConfig& config, const loader::WeightSource& weights) {
    const WeightReport r = check_weights(config, weights);
    if (r.ok()) {
        return {};
    }
    const size_t count =
        r.missing.size() + r.wrong_shape.size() + r.wrong_dtype.size() + r.unexpected.size();
    std::string msg = "weights do not match " + config.architecture +
                      " config.json: " + std::to_string(count) +
                      (count == 1 ? " problem" : " problems");
    append_section(msg, "missing", r.missing);
    append_section(msg, "wrong shape", r.wrong_shape);
    append_section(msg, "wrong dtype", r.wrong_dtype);
    append_section(msg, "unexpected (not used by this architecture)", r.unexpected);
    return Status::invalid_argument(std::move(msg));
}

}  // namespace ulie::models
