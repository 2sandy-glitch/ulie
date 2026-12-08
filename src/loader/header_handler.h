// SPDX-License-Identifier: Apache-2.0
// header_handler.h: HeaderHandler, the nlohmann::json SAX handler for a safetensors header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

// One tensor entry as written in the header, before layout checks.
struct RawTensor {
    std::string name;
    DType dtype = DType::kF32;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
    uint64_t nbytes = 0;  // product(shape) * dtype size, overflow-checked
};

// Validates the header schema while the JSON streams through, so a hostile header never becomes
// a large DOM and parsing stops at the first problem. Holds the first error in error().
// The SAX method names and signatures are fixed by nlohmann::json::sax_parse.
class HeaderHandler {
public:
    using Json = nlohmann::json;

    bool null();
    bool boolean(bool value);
    bool number_integer(Json::number_integer_t value);
    bool number_unsigned(Json::number_unsigned_t value);
    bool number_float(Json::number_float_t value, const Json::string_t& text);
    bool string(Json::string_t& value);
    bool binary(Json::binary_t& value);
    bool start_object(std::size_t elements);
    bool key(Json::string_t& value);
    bool end_object();
    bool start_array(std::size_t elements);
    bool end_array();
    bool parse_error(std::size_t position, const std::string& last_token,
                     const nlohmann::detail::exception& ex);

    [[nodiscard]] const Status& error() const noexcept { return error_; }

    [[nodiscard]] std::vector<RawTensor>& tensors() noexcept { return tensors_; }

    [[nodiscard]] std::map<std::string, std::string>& metadata() noexcept { return metadata_; }

private:
    // Where the parser is in the expected schema.
    enum class Where : uint8_t {
        kTop,       // before the root object
        kRoot,      // inside the root object
        kMetadata,  // inside "__metadata__"
        kTensor,    // inside one tensor entry
        kShape,     // inside its "shape" array
        kOffsets,   // inside its "data_offsets" array
        kDone,      // after the root object
    };

    enum class Field : uint8_t { kNone, kDtype, kShape, kOffsets };

    bool fail(ErrorCode code, std::string message);
    bool fail_value(const char* what);  // a value of the wrong type for the current place
    bool finish_tensor();
    [[nodiscard]] std::string tensor_prefix() const;

    Where where_ = Where::kTop;
    Field field_ = Field::kNone;
    std::string key_;  // last key in the root or metadata object
    bool seen_metadata_ = false;
    std::unordered_set<std::string> names_;
    std::vector<RawTensor> tensors_;
    std::map<std::string, std::string> metadata_;

    // The tensor being read.
    RawTensor current_;
    bool has_dtype_ = false;
    bool has_shape_ = false;
    bool has_offsets_ = false;
    std::vector<uint64_t> offsets_;

    Status error_;
};

}  // namespace ulie::loader::detail
