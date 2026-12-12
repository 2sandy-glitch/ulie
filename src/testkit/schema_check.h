// SPDX-License-Identifier: Apache-2.0
// testkit/schema_check.h: a small JSON Schema checker for the results file. It supports only the
// keywords results.schema.json uses: type (one or a list; "integer" is a whole number), required,
// properties, items, additionalProperties (a schema), enum and const. Unknown keywords are
// ignored, as JSON Schema says; unknown fields in the document are allowed (readers ignore them).
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ulie::testkit {

// Every place `doc` breaks `schema`, as "<json pointer>: <why>"; empty when it conforms.
std::vector<std::string> schema_errors(const nlohmann::json& schema, const nlohmann::json& doc);

}  // namespace ulie::testkit
