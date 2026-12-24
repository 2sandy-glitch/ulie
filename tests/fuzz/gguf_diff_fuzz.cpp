// SPDX-License-Identifier: Apache-2.0
// gguf_diff_fuzz.cpp: differential libFuzzer target for the two GGUF header parsers (RFC-0004).
// Each input goes to parse_gguf_cpp and parse_gguf_rust; they must agree on accept/reject, the
// error code and, on success, every field of the header. Any difference aborts. (Messages are
// compared in the unit tests: two tensors at the same offset may be reported in either order.)

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>

#include "gguf/gguf_parser.h"

namespace {

using ulie::loader::detail::GgufHeader;

bool same(const GgufHeader& a, const GgufHeader& b) {
    if (a.version != b.version || a.alignment != b.alignment || a.data_offset != b.data_offset ||
        a.metadata.size() != b.metadata.size() || a.tensors.size() != b.tensors.size()) {
        return false;
    }
    for (size_t i = 0; i < a.metadata.size(); ++i) {
        if (a.metadata[i].key != b.metadata[i].key ||
            !(a.metadata[i].value == b.metadata[i].value)) {
            return false;
        }
    }
    for (size_t i = 0; i < a.tensors.size(); ++i) {
        const auto& x = a.tensors[i];
        const auto& y = b.tensors[i];
        if (x.name != y.name || x.type != y.type || x.shape != y.shape || x.offset != y.offset ||
            x.nbytes != y.nbytes) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::span<const std::byte> file(reinterpret_cast<const std::byte*>(data),  // NOLINT
                                          size);
    const auto a = ulie::loader::detail::parse_gguf_cpp(file);
    const auto b = ulie::loader::detail::parse_gguf_rust(file);
    if (a.ok() != b.ok()) {
        std::abort();
    }
    if (!a.ok()) {
        if (a.status().code() != b.status().code()) {
            std::abort();
        }
        return 0;
    }
    if (!same(*a, *b)) {
        std::abort();
    }
    return 0;
}
