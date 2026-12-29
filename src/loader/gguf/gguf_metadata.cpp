// SPDX-License-Identifier: Apache-2.0
// gguf_metadata.cpp: the GGUF key-value section. A value is a u32 type and the value: a scalar,
// a string (u64 length and bytes) or an array (u32 item type, u64 count, items).

#include "gguf/gguf_metadata.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "gguf/gguf_cursor.h"
#include "gguf/gguf_parser.h"
#include "ulie/gguf.h"
#include "ulie/status.h"

namespace ulie::loader::detail {

namespace {

// GGUF metadata value types.
enum ValueType : uint32_t {
    kU8 = 0,
    kI8 = 1,
    kU16 = 2,
    kI16 = 3,
    kU32 = 4,
    kI32 = 5,
    kF32 = 6,
    kBool = 7,
    kString = 8,
    kArray = 9,
    kU64 = 10,
    kI64 = 11,
    kF64 = 12,
};

// Bytes of one scalar item; 0 for string and array (variable) and unknown types.
uint64_t scalar_bytes(uint32_t type) {
    switch (type) {
        case kU8:
        case kI8:
        case kBool:
            return 1;
        case kU16:
        case kI16:
            return 2;
        case kU32:
        case kI32:
        case kF32:
            return 4;
        case kU64:
        case kI64:
        case kF64:
            return 8;
        default:
            return 0;
    }
}

bool is_unsigned(uint32_t t) {
    return t == kU8 || t == kU16 || t == kU32 || t == kU64;
}

bool is_signed(uint32_t t) {
    return t == kI8 || t == kI16 || t == kI32 || t == kI64;
}

bool is_float(uint32_t t) {
    return t == kF32 || t == kF64;
}

template <class T>
Result<T> scalar(Cursor& c, const char* what) {
    return c.read<T>(what);
}

// Reads one scalar of `type` into the matching GgufValue alternative.
Result<GgufValue> read_scalar(Cursor& c, uint32_t type) {
    switch (type) {
        case kU8: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<uint8_t>(c, "u8"));
            return GgufValue{uint64_t{v}};
        }
        case kU16: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<uint16_t>(c, "u16"));
            return GgufValue{uint64_t{v}};
        }
        case kU32: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<uint32_t>(c, "u32"));
            return GgufValue{uint64_t{v}};
        }
        case kU64: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<uint64_t>(c, "u64"));
            return GgufValue{v};
        }
        case kI8: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<int8_t>(c, "i8"));
            return GgufValue{int64_t{v}};
        }
        case kI16: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<int16_t>(c, "i16"));
            return GgufValue{int64_t{v}};
        }
        case kI32: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<int32_t>(c, "i32"));
            return GgufValue{int64_t{v}};
        }
        case kI64: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<int64_t>(c, "i64"));
            return GgufValue{v};
        }
        case kF32: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<float>(c, "f32"));
            return GgufValue{static_cast<double>(v)};
        }
        case kF64: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<double>(c, "f64"));
            return GgufValue{v};
        }
        case kBool: {
            ULIE_ASSIGN_OR_RETURN(const auto v, scalar<uint8_t>(c, "bool"));
            if (v > 1) {
                return Status::parse_error("bool value " + std::to_string(v) + " is not 0 or 1");
            }
            return GgufValue{v == 1};
        }
        case kString: {
            ULIE_ASSIGN_OR_RETURN(std::string s, c.read_string("string", kGgufMaxStringBytes));
            return GgufValue{std::move(s)};
        }
        default:
            return Status::unsupported("unknown metadata value type " + std::to_string(type));
    }
}

// Appends item `v` (from read_scalar) to the array alternative `out` already holds.
void append_item(GgufValue& out, GgufValue&& v) {
    std::visit(
        [&out](auto&& item) {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, uint64_t> || std::is_same_v<T, int64_t> ||
                          std::is_same_v<T, double> || std::is_same_v<T, bool> ||
                          std::is_same_v<T, std::string>) {
                std::get<std::vector<T>>(out).push_back(std::forward<decltype(item)>(item));
            }
        },
        std::move(v));
}

Result<GgufValue> read_array(Cursor& c) {
    ULIE_ASSIGN_OR_RETURN(const uint32_t item_type, c.read<uint32_t>("array item type"));
    ULIE_ASSIGN_OR_RETURN(const uint64_t count, c.read<uint64_t>("array count"));
    if (item_type == kArray) {
        return Status::unsupported("nested arrays are not supported");
    }
    if (count > kGgufMaxArrayItems) {
        return Status::out_of_range("array of " + std::to_string(count) +
                                    " items is over the cap of " +
                                    std::to_string(kGgufMaxArrayItems));
    }
    // The smallest encoding of each item (a string is at least its 8-byte length), so a lying
    // count fails here instead of reserving memory for items the file cannot hold.
    const uint64_t min_item = item_type == kString ? 8 : scalar_bytes(item_type);
    if (min_item == 0) {
        return Status::unsupported("unknown array item type " + std::to_string(item_type));
    }
    if (count > c.left() / min_item) {
        return c.truncated("array items");
    }
    GgufValue out;
    if (is_unsigned(item_type)) {
        out = std::vector<uint64_t>{};
    } else if (is_signed(item_type)) {
        out = std::vector<int64_t>{};
    } else if (is_float(item_type)) {
        out = std::vector<double>{};
    } else if (item_type == kBool) {
        out = std::vector<bool>{};
    } else {
        out = std::vector<std::string>{};
    }
    std::visit(
        [count](auto& v) {
            if constexpr (requires { v.reserve(size_t{}); }) {
                v.reserve(static_cast<size_t>(count));
            }
        },
        out);
    for (uint64_t i = 0; i < count; ++i) {
        ULIE_ASSIGN_OR_RETURN(GgufValue item, read_scalar(c, item_type));
        append_item(out, std::move(item));
    }
    return out;
}

// Printable ASCII, as the GGUF spec asks of keys.
bool valid_key(const std::string& key) {
    return !key.empty() && std::ranges::all_of(key, [](char ch) {
        const auto u = static_cast<unsigned char>(ch);
        return u >= 0x20 && u <= 0x7E;
    });
}

}  // namespace

Status read_gguf_metadata(Cursor& c, uint64_t count, GgufHeader& h) {
    std::set<std::string> seen;  // not a hash table: see read_tensor_index
    h.metadata.reserve(static_cast<size_t>(std::min<uint64_t>(count, c.left() / 13)));
    for (uint64_t i = 0; i < count; ++i) {
        ULIE_ASSIGN_OR_RETURN(std::string key, c.read_string("metadata key", kGgufMaxKeyBytes));
        if (!valid_key(key)) {
            return Status::parse_error("metadata key " + std::to_string(i) +
                                       " is empty or not printable ASCII");
        }
        if (!seen.insert(key).second) {
            return Status::parse_error("duplicate metadata key '" + key + "'");
        }
        ULIE_ASSIGN_OR_RETURN(const uint32_t type, c.read<uint32_t>("metadata value type"));
        Result<GgufValue> value = type == kArray ? read_array(c) : read_scalar(c, type);
        if (!value.ok()) {
            return Status(value.status().code(),
                          "metadata '" + key + "': " + std::string(value.status().message()));
        }
        if (key == "general.alignment") {
            if (type != kU32) {
                return Status::parse_error("general.alignment must be a u32");
            }
            const uint64_t a = std::get<uint64_t>(*value);
            if (a == 0 || !std::has_single_bit(a) || a > (uint64_t{1} << 20U)) {
                return Status::out_of_range("general.alignment " + std::to_string(a) +
                                            " is not a power of two up to 1 MiB");
            }
            h.alignment = a;
        }
        h.metadata.push_back({std::move(key), std::move(value).value()});
    }
    return {};
}

}  // namespace ulie::loader::detail
