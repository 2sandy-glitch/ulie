// SPDX-License-Identifier: Apache-2.0
// header_handler.cpp: schema checks for each SAX event of a safetensors header.

#include "common/header_handler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "checked_math.h"
#include "safetensors/safetensors_parser.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

namespace {

constexpr std::string_view kMetadataKey = "__metadata__";
constexpr size_t kMaxNameInMessage = 160;

struct DtypeName {
    std::string_view name;
    DType dtype;
};

// The allow-list (ADR-0010). Names are exact and upper-case, as the format defines them.
constexpr std::array<DtypeName, 5> kAllowedDtypes = {{
    {.name = "F32", .dtype = DType::kF32},
    {.name = "F16", .dtype = DType::kF16},
    {.name = "BF16", .dtype = DType::kBF16},
    {.name = "I32", .dtype = DType::kI32},
    {.name = "I8", .dtype = DType::kI8},
}};

// Valid safetensors dtypes that ULIE does not load (yet). Named so the error can say so.
constexpr std::array<std::string_view, 15> kKnownUnsupportedDtypes = {
    "F64",     "I64",     "U64",     "U32",     "I16",     "U16", "U8", "BOOL",
    "F8_E4M3", "F8_E5M2", "F8_E8M0", "F6_E2M3", "F6_E3M2", "F4",  "C64"};

// A name for an error message: quoted, and shortened if a hostile header made it huge.
std::string quote_name(std::string_view name) {
    if (name.size() > kMaxNameInMessage) {
        return "'" + std::string(name.substr(0, kMaxNameInMessage)) + "...'";
    }
    return "'" + std::string(name) + "'";
}

std::string shape_text(const std::vector<int64_t>& shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        out += (i != 0 ? ", " : "") + std::to_string(shape[i]);
    }
    return out + "]";
}

// "F32", "BF16", ...: the safetensors spelling of a ULIE dtype.
std::string safetensors_name(DType dtype) {
    for (const DtypeName& d : kAllowedDtypes) {
        if (d.dtype == dtype) {
            return std::string(d.name);
        }
    }
    return "?";
}

}  // namespace

std::string HeaderHandler::tensor_prefix() const {
    return "tensor " + quote_name(current_.name) + ": ";
}

bool HeaderHandler::fail(ErrorCode code, std::string message) {
    if (error_.ok()) {
        error_ = Status(code, std::move(message));
    }
    return false;
}

bool HeaderHandler::fail_value(const char* /*what*/) {
    switch (where_) {
        case Where::kTop:
        case Where::kDone:
            return fail(ErrorCode::kParseError, "header must be a JSON object starting with '{'");
        case Where::kRoot:
            if (key_ == kMetadataKey) {
                return fail(ErrorCode::kParseError, "__metadata__ must be an object of strings");
            }
            return fail(ErrorCode::kParseError,
                        "tensor " + quote_name(key_) +
                            ": entry must be a JSON object with dtype, shape and data_offsets");
        case Where::kMetadata:
            return fail(ErrorCode::kParseError,
                        "__metadata__: value of \"" + key_ + "\" must be a string");
        case Where::kTensor:
            if (field_ == Field::kDtype) {
                return fail(ErrorCode::kParseError, tensor_prefix() + "dtype must be a string");
            }
            if (field_ == Field::kShape) {
                return fail(ErrorCode::kParseError, tensor_prefix() + "shape must be an array");
            }
            break;
        case Where::kShape:
            return fail(ErrorCode::kParseError,
                        tensor_prefix() + "shape dims must be non-negative integers");
        case Where::kOffsets:
            break;
    }
    return fail(ErrorCode::kParseError,
                tensor_prefix() + "data_offsets must be [begin, end] with non-negative integers");
}

bool HeaderHandler::null() {
    return fail_value("null");
}

bool HeaderHandler::boolean(bool /*value*/) {
    return fail_value("boolean");
}

bool HeaderHandler::number_integer(Json::number_integer_t /*value*/) {
    // nlohmann reports non-negative integers through number_unsigned, so this is a negative one.
    return fail_value("negative integer");
}

bool HeaderHandler::number_float(Json::number_float_t /*value*/, const Json::string_t& /*text*/) {
    return fail_value("number with a fraction or exponent");
}

bool HeaderHandler::binary(Json::binary_t& /*value*/) {
    return fail_value("binary");
}

bool HeaderHandler::number_unsigned(Json::number_unsigned_t value) {
    if (where_ == Where::kShape) {
        if (current_.shape.size() >= static_cast<size_t>(kMaxRank)) {
            return fail(ErrorCode::kOutOfRange, tensor_prefix() + "shape has more than " +
                                                    std::to_string(kMaxRank) + " dims");
        }
        if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return fail(ErrorCode::kOutOfRange,
                        tensor_prefix() + "shape dim " + std::to_string(value) + " is too large");
        }
        current_.shape.push_back(static_cast<int64_t>(value));
        return true;
    }
    if (where_ == Where::kOffsets && offsets_.size() < 2) {
        offsets_.push_back(value);
        return true;
    }
    return fail_value("integer");
}

bool HeaderHandler::string(Json::string_t& value) {
    if (where_ == Where::kMetadata) {
        metadata_.emplace(key_, std::move(value));
        return true;
    }
    if (where_ != Where::kTensor || field_ != Field::kDtype) {
        return fail_value("string");
    }
    for (const DtypeName& d : kAllowedDtypes) {
        if (value == d.name) {
            current_.dtype = d.dtype;
            return true;
        }
    }
    for (const std::string_view name : kKnownUnsupportedDtypes) {
        if (value == name) {
            return fail(ErrorCode::kUnsupported,
                        tensor_prefix() + "dtype " + value +
                            " is not supported (ULIE loads F32, F16, BF16, I32 and I8)");
        }
    }
    const std::string shown =
        value.size() > kMaxNameInMessage ? value.substr(0, kMaxNameInMessage) : value;
    return fail(ErrorCode::kParseError, tensor_prefix() + "unknown dtype \"" + shown + "\"");
}

bool HeaderHandler::start_object(std::size_t /*elements*/) {
    if (where_ == Where::kTop) {
        where_ = Where::kRoot;
        return true;
    }
    if (where_ != Where::kRoot) {
        return fail_value("object");
    }
    if (key_ == kMetadataKey) {
        where_ = Where::kMetadata;
        return true;
    }
    current_ = RawTensor{};
    current_.name = key_;
    has_dtype_ = has_shape_ = has_offsets_ = false;
    offsets_.clear();
    field_ = Field::kNone;
    where_ = Where::kTensor;
    return true;
}

bool HeaderHandler::key(Json::string_t& value) {
    switch (where_) {
        case Where::kRoot:
            if (value == kMetadataKey) {
                if (seen_metadata_) {
                    return fail(ErrorCode::kParseError, "duplicate __metadata__");
                }
                seen_metadata_ = true;
            } else {
                if (names_.size() >= kMaxTensorCount) {
                    return fail(
                        ErrorCode::kOutOfRange,
                        "more than " + std::to_string(kMaxTensorCount) + " tensors in one file");
                }
                if (!names_.insert(value).second) {
                    return fail(ErrorCode::kParseError,
                                "duplicate tensor name " + quote_name(value));
                }
            }
            key_ = std::move(value);
            return true;
        case Where::kMetadata:
            if (metadata_.contains(value)) {
                return fail(ErrorCode::kParseError,
                            "__metadata__: duplicate key \"" + value + "\"");
            }
            key_ = std::move(value);
            return true;
        case Where::kTensor: {
            bool* seen = nullptr;
            if (value == "dtype") {
                field_ = Field::kDtype;
                seen = &has_dtype_;
            } else if (value == "shape") {
                field_ = Field::kShape;
                seen = &has_shape_;
            } else if (value == "data_offsets") {
                field_ = Field::kOffsets;
                seen = &has_offsets_;
            } else {
                return fail(ErrorCode::kParseError,
                            tensor_prefix() + "unknown field \"" + value.substr(0, 64) + "\"");
            }
            if (*seen) {
                return fail(ErrorCode::kParseError,
                            tensor_prefix() + "duplicate field \"" + value + "\"");
            }
            *seen = true;
            return true;
        }
        default:
            return fail(ErrorCode::kInternal, "safetensors header: key in an unexpected place");
    }
}

bool HeaderHandler::end_object() {
    switch (where_) {
        case Where::kMetadata:
            where_ = Where::kRoot;
            return true;
        case Where::kTensor:
            return finish_tensor();
        case Where::kRoot:
            where_ = Where::kDone;
            return true;
        default:
            return fail(ErrorCode::kInternal, "safetensors header: unbalanced object");
    }
}

bool HeaderHandler::start_array(std::size_t /*elements*/) {
    if (where_ == Where::kTensor && field_ == Field::kShape) {
        where_ = Where::kShape;
        return true;
    }
    if (where_ == Where::kTensor && field_ == Field::kOffsets) {
        where_ = Where::kOffsets;
        return true;
    }
    return fail_value("array");
}

bool HeaderHandler::end_array() {
    if (where_ == Where::kShape) {
        where_ = Where::kTensor;
        return true;
    }
    if (where_ == Where::kOffsets && offsets_.size() == 2) {
        where_ = Where::kTensor;
        return true;
    }
    return fail_value("array end");
}

bool HeaderHandler::parse_error(std::size_t position, const std::string& /*last_token*/,
                                const nlohmann::detail::exception& ex) {
    return fail(ErrorCode::kParseError,
                "invalid JSON near byte " + std::to_string(position) + ": " + ex.what());
}

bool HeaderHandler::finish_tensor() {
    if (!has_dtype_) {
        return fail(ErrorCode::kParseError, tensor_prefix() + "missing dtype");
    }
    if (!has_shape_) {
        return fail(ErrorCode::kParseError, tensor_prefix() + "missing shape");
    }
    if (!has_offsets_) {
        return fail(ErrorCode::kParseError, tensor_prefix() + "missing data_offsets");
    }
    current_.begin = offsets_[0];
    current_.end = offsets_[1];
    if (current_.begin > current_.end) {
        return fail(ErrorCode::kOutOfRange, tensor_prefix() + "data_offsets begin " +
                                                std::to_string(current_.begin) + " is after end " +
                                                std::to_string(current_.end));
    }
    // Checked arithmetic (ADR-0020): numel in int64, bytes in uint64.
    int64_t numel = 1;
    for (const int64_t dim : current_.shape) {
        const std::optional<int64_t> next = core::checked_mul(numel, dim);
        if (!next) {
            return fail(ErrorCode::kOutOfRange,
                        tensor_prefix() + "shape " + shape_text(current_.shape) + " overflows");
        }
        numel = *next;
    }
    const std::optional<uint64_t> nbytes =
        core::checked_mul(static_cast<uint64_t>(numel), uint64_t{dtype_size(current_.dtype)});
    if (!nbytes) {
        return fail(ErrorCode::kOutOfRange, tensor_prefix() + "byte size of shape " +
                                                shape_text(current_.shape) + " x " +
                                                safetensors_name(current_.dtype) + " overflows");
    }
    current_.nbytes = *nbytes;
    if (current_.nbytes != current_.end - current_.begin) {
        return fail(ErrorCode::kParseError,
                    tensor_prefix() + "shape " + shape_text(current_.shape) + " x " +
                        safetensors_name(current_.dtype) + " is " +
                        std::to_string(current_.nbytes) + " bytes but data_offsets cover " +
                        std::to_string(current_.end - current_.begin));
    }
    tensors_.push_back(std::move(current_));
    current_ = RawTensor{};
    where_ = Where::kRoot;
    field_ = Field::kNone;
    return true;
}

}  // namespace ulie::loader::detail
