// SPDX-License-Identifier: Apache-2.0
// gguf_parser_compare.h: the first difference between what the C++ and the safe-Rust GGUF header
// parsers (RFC-0004) return for the same file. Used by the unit tests and by gguf_diff_fuzz, so
// both hold the parsers to the same rule. It goes away with the C++ parser (#151).
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "gguf/gguf_parser.h"
#include "ulie/gguf.h"
#include "ulie/status.h"

namespace ulie::loader::testing {

// The same number by its bits (0.0 is not -0.0), or two NaNs. A NaN's own bits are not compared:
// Rust leaves them open when an f32 is widened.
inline bool same_number(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}

inline bool same_value(const GgufValue& a, const GgufValue& b) {
    if (a.index() != b.index()) {
        return false;
    }
    if (const auto* x = std::get_if<double>(&a); x != nullptr) {
        return same_number(*x, std::get<double>(b));
    }
    if (const auto* x = std::get_if<std::vector<double>>(&a); x != nullptr) {
        return std::ranges::equal(*x, std::get<std::vector<double>>(b), same_number);
    }
    return a == b;
}

// Empty when the two results agree: the same error code and message, or for an accepted file the
// same header, field by field. A message that is not printable ASCII is not compared: it quotes a
// name from the file, and the Rust parser replaces bytes that are not UTF-8.
inline std::string parser_difference(const Result<detail::GgufHeader>& cpp,
                                     const Result<detail::GgufHeader>& rust) {
    const Status cpp_status = cpp.status();
    const Status rust_status = rust.status();
    const bool comparable =
        std::ranges::all_of(cpp_status.message(), [](char c) { return c >= 0x20 && c <= 0x7E; });
    if (cpp_status.code() != rust_status.code() ||
        (comparable && cpp_status.message() != rust_status.message())) {
        return "C++ " + cpp_status.to_string() + " / Rust " + rust_status.to_string();
    }
    if (!cpp.ok()) {
        return {};
    }
    const detail::GgufHeader& a = *cpp;
    const detail::GgufHeader& b = *rust;
    if (a.version != b.version || a.alignment != b.alignment || a.data_offset != b.data_offset) {
        return "version, alignment or data offset";
    }
    if (a.metadata.size() != b.metadata.size() || a.tensors.size() != b.tensors.size()) {
        return "number of metadata entries or tensors";
    }
    for (size_t i = 0; i < a.metadata.size(); ++i) {
        if (a.metadata[i].key != b.metadata[i].key ||
            !same_value(a.metadata[i].value, b.metadata[i].value)) {
            return "metadata entry " + std::to_string(i) + " '" + a.metadata[i].key + "'";
        }
    }
    for (size_t i = 0; i < a.tensors.size(); ++i) {
        const GgufTensorInfo& x = a.tensors[i];
        const GgufTensorInfo& y = b.tensors[i];
        if (x.name != y.name || x.type != y.type || x.shape != y.shape || x.offset != y.offset ||
            x.nbytes != y.nbytes) {
            return "tensor " + std::to_string(i) + " '" + x.name + "'";
        }
    }
    return {};
}

}  // namespace ulie::loader::testing
