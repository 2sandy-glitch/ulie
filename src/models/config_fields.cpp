// SPDX-License-Identifier: Apache-2.0
// config_fields.cpp: typed, field-naming reads of one JSON object.

#include "config_fields.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::models::detail {

namespace {

using nlohmann::json;

constexpr size_t kMaxShownValue = 60;

// The value as JSON, cut short so a huge value cannot flood the message.
std::string shown(const json& value) {
    std::string text = value.dump(-1, ' ', /*ensure_ascii=*/true, json::error_handler_t::replace);
    if (text.size() > kMaxShownValue) {
        text.resize(kMaxShownValue);
        text += "...";
    }
    return text;
}

bool is_int(const json& v) {
    if (v.is_number_unsigned()) {
        return v.get<uint64_t>() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    }
    return v.is_number_integer();
}

}  // namespace

ConfigFields::ConfigFields(const json& object, std::string where)
    : object_(&object), where_(std::move(where)) {
}

std::string ConfigFields::field(std::string_view key) const {
    return where_ + " field \"" + std::string(key) + "\"";
}

Status ConfigFields::type_error(std::string_view key, std::string_view what) const {
    const json* v = nullptr;
    if (const auto it = object_->find(std::string(key)); it != object_->end()) {
        v = &*it;
    }
    std::string msg = field(key) + " must be " + std::string(what);
    if (v != nullptr) {
        msg += ", got " + shown(*v);
    }
    return Status::parse_error(std::move(msg));
}

bool ConfigFields::present(std::string_view key) const {
    return object_->contains(std::string(key));
}

const json* ConfigFields::raw(std::string_view key) {
    used_.emplace(key);
    const auto it = object_->find(std::string(key));
    if (it == object_->end() || it->is_null()) {
        return nullptr;
    }
    return &*it;
}

Result<std::optional<int64_t>> ConfigFields::optional_int(std::string_view key) {
    const json* v = raw(key);
    if (v == nullptr) {
        return std::optional<int64_t>{};
    }
    if (!is_int(*v)) {
        return type_error(key, "an integer");
    }
    return std::optional<int64_t>{v->get<int64_t>()};
}

Result<std::optional<double>> ConfigFields::optional_number(std::string_view key) {
    const json* v = raw(key);
    if (v == nullptr) {
        return std::optional<double>{};
    }
    if (!v->is_number()) {
        return type_error(key, "a number");
    }
    return std::optional<double>{v->get<double>()};
}

Result<std::optional<bool>> ConfigFields::optional_bool(std::string_view key) {
    const json* v = raw(key);
    if (v == nullptr) {
        return std::optional<bool>{};
    }
    if (!v->is_boolean()) {
        return type_error(key, "true or false");
    }
    return std::optional<bool>{v->get<bool>()};
}

Result<std::optional<std::string>> ConfigFields::optional_string(std::string_view key) {
    const json* v = raw(key);
    if (v == nullptr) {
        return std::optional<std::string>{};
    }
    if (!v->is_string()) {
        return type_error(key, "a string");
    }
    return std::optional<std::string>{v->get<std::string>()};
}

Result<int64_t> ConfigFields::required_int(std::string_view key) {
    ULIE_ASSIGN_OR_RETURN(const std::optional<int64_t> v, optional_int(key));
    if (!v) {
        return Status::parse_error(field(key) + " is missing");
    }
    return *v;
}

Result<double> ConfigFields::required_number(std::string_view key) {
    ULIE_ASSIGN_OR_RETURN(const std::optional<double> v, optional_number(key));
    if (!v) {
        return Status::parse_error(field(key) + " is missing");
    }
    return *v;
}

Result<std::vector<int64_t>> ConfigFields::int_or_int_list(std::string_view key) {
    const json* v = raw(key);
    std::vector<int64_t> out;
    if (v == nullptr) {
        return out;
    }
    if (is_int(*v)) {
        out.push_back(v->get<int64_t>());
        return out;
    }
    if (!v->is_array()) {
        return type_error(key, "an integer or a list of integers");
    }
    for (const json& item : *v) {
        if (!is_int(item)) {
            return type_error(key, "an integer or a list of integers");
        }
        out.push_back(item.get<int64_t>());
    }
    return out;
}

void ConfigFields::log_unused() const {
    Logger& log = global_logger();
    if (!log.enabled(LogLevel::kDebug)) {
        return;
    }
    for (const auto& [key, value] : object_->items()) {
        if (!used_.contains(key)) {
            log.debug("models", "config key ignored", {{"file", where_}, {"key", key}});
        }
    }
}

}  // namespace ulie::models::detail
