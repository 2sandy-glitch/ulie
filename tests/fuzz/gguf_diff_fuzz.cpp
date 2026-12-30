// SPDX-License-Identifier: Apache-2.0
// gguf_diff_fuzz.cpp: differential libFuzzer target for the two GGUF header parsers (RFC-0004).
// Each input goes to parse_gguf_cpp and parse_gguf_rust; they must agree on the error code and
// message or on every field of the header (gguf_parser_compare.h). Any difference is printed and
// aborts.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>

#include "gguf/gguf_parser.h"
#include "gguf_parser_compare.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::span<const std::byte> file(reinterpret_cast<const std::byte*>(data),  // NOLINT
                                          size);
    const std::string difference = ulie::loader::testing::parser_difference(
        ulie::loader::detail::parse_gguf_cpp(file), ulie::loader::detail::parse_gguf_rust(file));
    if (!difference.empty()) {
        std::fprintf(stderr, "the GGUF parsers differ: %s\n", difference.c_str());
        std::abort();
    }
    return 0;
}
