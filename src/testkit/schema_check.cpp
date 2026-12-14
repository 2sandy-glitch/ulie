// SPDX-License-Identifier: Apache-2.0
// testkit/schema_check.cpp: the subset of JSON Schema the results file needs.

#include "testkit/schema_check.h"

#include <cmath>
#include <string>

namespace ulie::testkit {

namespace {

using nlohmann::json;

bool has_type(const json& v, const std::string& type) {
    if (type == "object") {
        return v.is_object();
    }
    if (type == "array") {
        return v.is_array();
    }
    if (type == "string") {
        return v.is_string();
    }
    if (type == "boolean") {
        return v.is_boolean();
    }
    if (type == "null") {
        return v.is_null();
    }
    if (type == "number") {
        return v.is_number();
    }
    if (type == "integer") {
        return v.is_number_integer() ||
               (v.is_number_float() && std::floor(v.get<double>()) == v.get<double>());
    }
    return false;
}

void check(const json& schema, const json& doc, const std::string& at,
           std::vector<std::string>& errors) {
    if (!schema.is_object()) {
        return;
    }
    if (schema.contains("const") && doc != schema["const"]) {
        errors.push_back(at + ": must be " + schema["const"].dump());
    }
    if (schema.contains("enum")) {
        bool found = false;
        for (const json& e : schema["enum"]) {
            found = found || doc == e;
        }
        if (!found) {
            errors.push_back(at + ": must be one of " + schema["enum"].dump());
        }
    }
    if (schema.contains("type")) {
        const json& t = schema["type"];
        bool ok = false;
        if (t.is_string()) {
            ok = has_type(doc, t.get<std::string>());
        } else {
            for (const json& one : t) {
                ok = ok || has_type(doc, one.get<std::string>());
            }
        }
        if (!ok) {
            errors.push_back(at + ": must be of type " + t.dump());
            return;
        }
    }
    if (doc.is_object()) {
        if (schema.contains("required")) {
            for (const json& r : schema["required"]) {
                if (!doc.contains(r.get<std::string>())) {
                    errors.push_back(at + ": missing \"" + r.get<std::string>() + "\"");
                }
            }
        }
        for (const auto& [key, value] : doc.items()) {
            const std::string child = at + "/" + key;
            if (schema.contains("properties") && schema["properties"].contains(key)) {
                check(schema["properties"][key], value, child, errors);
            } else if (schema.contains("additionalProperties")) {
                check(schema["additionalProperties"], value, child, errors);
            }
        }
    }
    if (doc.is_array() && schema.contains("items")) {
        for (std::size_t i = 0; i < doc.size(); ++i) {
            check(schema["items"], doc[i], at + "/" + std::to_string(i), errors);
        }
    }
}

}  // namespace

std::vector<std::string> schema_errors(const json& schema, const json& doc) {
    std::vector<std::string> errors;
    check(schema, doc, "", errors);
    return errors;
}

}  // namespace ulie::testkit
