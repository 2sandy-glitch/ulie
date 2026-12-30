// SPDX-License-Identifier: Apache-2.0
// int4_config_reader.cpp: read_int4_config, a strict reader of GPTQ and AWQ quantization settings.

#include "int4_config_reader.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "config_fields.h"
#include "int4_config.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

using detail::ConfigFields;

std::string lower(std::string text) {
    for (char& c : text) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return text;
}

// A setting that different tools write under different names: its value and the name found.
template <class T>
struct Named {
    std::string_view key;
    std::optional<T> value;
};

// Merges `next` into `found`. Two names with different values are an error.
template <class T>
Status merge(const ConfigFields& f, Named<T>& found, std::string_view key, std::optional<T> next) {
    if (!next) {
        return {};
    }
    if (found.value && *found.value != *next) {
        return Status::parse_error(f.field(found.key) + " and \"" + std::string(key) +
                                   "\" have different values");
    }
    if (!found.value) {
        found = {.key = key, .value = std::move(next)};
    }
    return {};
}

// An integer that may be written under a second, older name.
Result<int64_t> required_int(ConfigFields& f, std::string_view key, std::string_view alias) {
    Named<int64_t> found;
    for (const std::string_view k : {key, alias}) {
        ULIE_ASSIGN_OR_RETURN(std::optional<int64_t> v, f.optional_int(k));
        ULIE_RETURN_IF_ERROR(merge(f, found, k, v));
    }
    if (!found.value) {
        return Status::parse_error(f.field(key) + " is missing");
    }
    return *found.value;
}

Result<Int4Format> read_format(ConfigFields& f, bool gptq) {
    Named<std::string> found;
    for (const std::string_view k : {"version", "checkpoint_format", "format"}) {
        if (gptq && k == "version") {
            continue;  // an AWQ key
        }
        ULIE_ASSIGN_OR_RETURN(std::optional<std::string> v, f.optional_string(k));
        if (v) {
            v = lower(std::move(*v));
        }
        ULIE_RETURN_IF_ERROR(merge(f, found, k, std::move(v)));
    }
    if (!found.value) {
        if (gptq) {
            return Int4Format::kGptqV1;  // files from before the key existed
        }
        return Status::parse_error(f.field("version") + " is missing");
    }
    if (gptq && *found.value == "gptq") {
        return Int4Format::kGptqV1;
    }
    if (gptq && *found.value == "gptq_v2") {
        return Int4Format::kGptqV2;
    }
    if (!gptq && *found.value == "gemm") {
        return Int4Format::kAwqGemm;
    }
    return Status::unsupported(f.field(found.key) + " is \"" + *found.value + "\"; ULIE reads " +
                               (gptq ? "gptq and gptq_v2" : "gemm"));
}

// Settings that change the weights or the layout in a way that is not built.
Status refuse_other_layouts(ConfigFields& f) {
    for (const std::string_view key : {"is_marlin_format", "lm_head"}) {
        ULIE_ASSIGN_OR_RETURN(const std::optional<bool> on, f.optional_bool(key));
        if (on.value_or(false)) {
            return Status::unsupported(f.field(key) + " is true; that layout is not supported");
        }
    }
    // Different settings per layer, rotated weights, quantised activations, an extra adapter.
    for (const std::string_view key : {"dynamic", "rotation", "activation", "adapter"}) {
        const nlohmann::json* v = f.raw(key);
        if (v != nullptr && !(v->is_structured() && v->empty())) {
            return Status::unsupported(f.field(key) + " is set; it is not supported");
        }
    }
    return {};
}

}  // namespace

std::string_view int4_format_name(Int4Format format) noexcept {
    switch (format) {
        case Int4Format::kGptqV1:
            return "gptq";
        case Int4Format::kGptqV2:
            return "gptq_v2";
        case Int4Format::kAwqGemm:
            return "awq gemm";
    }
    return "unknown";
}

Result<Int4Config> read_int4_config(const nlohmann::json& quantization_config) {
    if (!quantization_config.is_object()) {
        return Status::parse_error("config.json field \"quantization_config\" must be an object");
    }
    ConfigFields f(quantization_config, "config.json quantization_config");

    ULIE_ASSIGN_OR_RETURN(const std::optional<std::string> method,
                          f.optional_string("quant_method"));
    if (!method) {
        return Status::parse_error(f.field("quant_method") + " is missing");
    }
    const bool gptq = *method == "gptq";
    if (!gptq && *method != "awq") {
        return Status::unsupported(f.field("quant_method") + " is \"" + *method +
                                   "\"; supported: gptq, awq");
    }
    ULIE_ASSIGN_OR_RETURN(const std::optional<std::string> method2, f.optional_string("method"));
    if (method2 && *method2 != *method) {
        return Status::unsupported(f.field("method") + " is \"" + *method2 +
                                   "\", but quant_method is \"" + *method + "\"");
    }

    ULIE_ASSIGN_OR_RETURN(const int64_t bits, required_int(f, "bits", "w_bit"));
    if (bits != 4) {
        return Status::unsupported(f.field("bits") + " is " + std::to_string(bits) +
                                   "; only 4 is supported");
    }
    Int4Config c;
    ULIE_ASSIGN_OR_RETURN(c.format, read_format(f, gptq));
    ULIE_RETURN_IF_ERROR(refuse_other_layouts(f));

    ULIE_ASSIGN_OR_RETURN(const int64_t group, required_int(f, "group_size", "q_group_size"));
    if (group != -1 && group < 1) {
        return Status::out_of_range(f.field("group_size") + " is " + std::to_string(group) +
                                    "; it must be at least 1, or -1 for whole rows");
    }
    c.group_size = group == -1 ? 0 : group;

    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> sym, f.optional_bool("sym"));
    c.symmetric = sym.value_or(false);
    if (gptq) {
        ULIE_ASSIGN_OR_RETURN(const std::optional<bool> desc_act, f.optional_bool("desc_act"));
        c.natural_order = desc_act.has_value() && !*desc_act;
    } else {
        ULIE_ASSIGN_OR_RETURN(const std::optional<bool> zeros, f.optional_bool("zero_point"));
        if (zeros.has_value() && !*zeros) {
            return Status::unsupported(f.field("zero_point") +
                                       " is false; AWQ weights without zero points are not "
                                       "supported");
        }
    }
    f.log_unused();
    return c;
}

}  // namespace ulie::models
