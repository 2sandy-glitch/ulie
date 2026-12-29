// SPDX-License-Identifier: Apache-2.0
// dtype.cpp: DType names and parse_dtype.

#include "ulie/dtype.h"

#include <array>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie {

namespace {

struct DTypeAlias {
    std::string_view name;  // lower case
    DType dtype;
};

constexpr std::array<DTypeAlias, 10> kAliases{{
    {.name = "f32", .dtype = DType::kF32},
    {.name = "f16", .dtype = DType::kF16},
    {.name = "bf16", .dtype = DType::kBF16},
    {.name = "i32", .dtype = DType::kI32},
    {.name = "i8", .dtype = DType::kI8},
    {.name = "float32", .dtype = DType::kF32},
    {.name = "float16", .dtype = DType::kF16},
    {.name = "bfloat16", .dtype = DType::kBF16},
    {.name = "int32", .dtype = DType::kI32},
    {.name = "int8", .dtype = DType::kI8},
}};

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool equals_ignore_case(std::string_view text, std::string_view lower) noexcept {
    if (text.size() != lower.size()) {
        return false;
    }
    for (size_t i = 0; i < text.size(); ++i) {
        if (ascii_lower(text[i]) != lower[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::string_view dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::kF32:
            return "f32";
        case DType::kF16:
            return "f16";
        case DType::kBF16:
            return "bf16";
        case DType::kI32:
            return "i32";
        case DType::kI8:
            return "i8";
        case DType::kI4:
            break;  // not written yet
    }
    return "unknown";
}

Result<DType> parse_dtype(std::string_view text) {
    for (const DTypeAlias& alias : kAliases) {
        if (equals_ignore_case(text, alias.name)) {
            return alias.dtype;
        }
    }
    return Status::parse_error("unknown dtype \"" + std::string(text) +
                               "\"; expected one of f32, f16, bf16, i32, i8");
}

}  // namespace ulie
